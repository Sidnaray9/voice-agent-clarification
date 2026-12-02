"""Restaurant agent: dialogue manager first, then an LLM that calls tools.

The dialogue manager speaks whenever something is missing or uncertain. Only
when every search constraint is confirmed does the turn reach the LLM, which
receives the confirmed constraints (not the raw transcript) and replies with
one JSON action per hop.
"""

from __future__ import annotations

import json
from typing import Callable, List, Mapping, Optional

from .llm import parse_json_reply
from .manager import DialogueManager
from .tools import RestaurantTools

SYSTEM_PROMPT = """You are a restaurant booking assistant. Reply with exactly one JSON object.

Actions:
{"action": "search_restaurants", "args": {"area": "...", "food": "...", "pricerange": "...", "limit": 5}}
{"action": "book_restaurant", "args": {"restaurant_id": "...", "day": "...", "time": "HH:MM", "people": 2, "name": "..."}}
{"action": "cancel_booking", "args": {"reference": "..."}}
{"action": "final", "response": "..."}

Rules:
- Use the CONFIRMED CONSTRAINTS below as search arguments. Do not change them.
- Never invent restaurants, ids or booking references.
- Only book when restaurant_id, day, time, people and name are all known; otherwise ask for what is missing with a final action.
- Keep replies short: they may be read aloud."""


class RestaurantAgent:
    def __init__(self, llm: Callable[[List[dict]], str],
                 tools: Optional[RestaurantTools] = None,
                 manager: Optional[DialogueManager] = None, max_hops: int = 4):
        self.llm = llm
        self.tools = tools or RestaurantTools()
        self.dm = manager or DialogueManager()
        self.history: List[dict] = []
        self.max_hops = max_hops

    def _context(self) -> str:
        s = self.dm.state
        return ("CONFIRMED CONSTRAINTS: " + json.dumps(s.constraints)
                + "\nKNOWN BOOKING DETAILS: " + json.dumps(s.booking))

    def turn(self, user_text: str, word_confidence: Optional[Mapping[str, float]] = None) -> dict:
        trace = []
        dm = self.dm.handle(user_text, word_confidence)
        trace.append({"stage": "dialogue_manager", "move": dm.move.kind,
                      "slot": dm.move.slot, "notes": dm.notes,
                      "state": self.dm.state.snapshot()})
        self.history.append({"role": "user", "content": user_text})

        if not dm.needs_llm:
            self.history.append({"role": "assistant", "content": dm.response})
            return {"reply": dm.response, "trace": trace}

        messages = ([{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + self._context()}]
                    + self.history[-10:])
        reply = "Sorry, I could not complete that request."
        for hop in range(1, self.max_hops + 1):
            raw = self.llm(messages)
            trace.append({"stage": "llm", "hop": hop, "raw": raw})
            try:
                obj = parse_json_reply(raw)
            except ValueError:
                reply = "Sorry, something went wrong on my side."
                break
            action = obj.get("action")
            if action == "final":
                reply = str(obj.get("response", "")).strip() or reply
                break
            args = dict(obj.get("args") or {})
            if action == "search_restaurants":
                # The dialogue manager owns the constraints, not the LLM.
                args.update({k: v for k, v in self.dm.state.constraints.items() if v})
            result = self.tools.call(action, args)
            trace.append({"stage": "tool", "action": action, "args": args, "result": result})
            if action == "search_restaurants":
                self.dm.state.last_results = result.get("results", [])
                reply = self.tools.describe_results(result)
                break
            if action == "book_restaurant":
                reply = self.tools.describe_booking(result)
                break
            if action == "cancel_booking":
                reply = ("Your booking is cancelled." if result.get("ok")
                         else f"Sorry, I couldn't cancel it: {result.get('error')}.")
                break
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": "TOOL RESULT: " + json.dumps(result)})

        self.history.append({"role": "assistant", "content": reply})
        return {"reply": reply, "trace": trace}
