"""Deterministic dialogue manager that runs before the LLM on every turn.

It decides whether the system must clarify or ask for something before any
search or booking tool is called, and it keeps the dialogue state safe:

* exact and whole-word matches are committed straight away;
* fuzzy matches are held as pending;
* a pending value is committed only when the user's next turn accepts it,
  either explicitly ("yes") or, for implicit clarification, by answering
  the follow-up question without objecting;
* "no" or a different value for the same slot discards it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional

from .nlu import SLOTS, ParsedTurn, extract_booking_details, parse_turn
from .policy import EXPLICIT, IMPLICIT, NONE, Move, decide_move
from .responses import explicit as explicit_text
from .responses import realise
from .state import DialogueState, Pending

RELIABLE = {"mapped", "substring"}
YES = re.compile(r"^\s*(yes|yeah|yep|yup|correct|right|that's right|that is right|sure)\b")
NO = re.compile(r"^\s*(no|nope|wrong|not really|incorrect|that's wrong)\b")


@dataclass
class DMResult:
    move: Move
    response: Optional[str]          # None means: hand over to the LLM
    parsed: Optional[ParsedTurn] = None
    notes: list = field(default_factory=list)

    @property
    def needs_llm(self) -> bool:
        return self.response is None


class DialogueManager:
    def __init__(self, state: Optional[DialogueState] = None):
        self.state = state or DialogueState()

    def reset(self) -> None:
        self.state = DialogueState()

    # ------------------------------------------------------------------ #
    def _resolve_pending(self, text: str, parsed: ParsedTurn, notes: list) -> Optional[Move]:
        """Settle a pending value using the new turn. May return a move."""
        pending = self.state.pending
        if pending is None:
            return None
        self.state.pending = None
        corrected = parsed[pending.slot]
        gave_reliable_value = corrected.status in RELIABLE

        if NO.match(text):
            notes.append(f"pending {pending.slot}={pending.value} rejected")
            if not gave_reliable_value:
                return Move(EXPLICIT, pending.slot, "rejected")
            return None

        if YES.match(text) and pending.value is not None:
            self.state.commit(pending.slot, pending.value)
            notes.append(f"pending {pending.slot}={pending.value} confirmed")
            return None

        if gave_reliable_value:
            notes.append(f"pending {pending.slot} replaced by {corrected.value}")
            return None

        if pending.kind == IMPLICIT and pending.value is not None:
            # The user answered the next question without objecting: accept.
            self.state.commit(pending.slot, pending.value)
            notes.append(f"pending {pending.slot}={pending.value} accepted implicitly")
        else:
            notes.append(f"pending {pending.slot} dropped")
        return None

    def _commit_reliable(self, parsed: ParsedTurn) -> None:
        for slot in SLOTS:
            h = parsed[slot]
            if h.status in RELIABLE and h.value is not None:
                self.state.commit(slot, h.value)
        for key, value in extract_booking_details(parsed.text).items():
            if value is not None:
                self.state.booking[key] = value

    # ------------------------------------------------------------------ #
    def handle(self, text: str, word_confidence: Optional[Mapping[str, float]] = None) -> DMResult:
        notes: list = []
        parsed = parse_turn(text, word_confidence)

        forced = self._resolve_pending(text, parsed, notes)
        self._commit_reliable(parsed)
        if forced is not None:
            self.state.pending = Pending(forced.slot, None, EXPLICIT)
            return DMResult(forced, explicit_text(forced.slot, None), parsed, notes)

        move = decide_move(self.state, parsed)
        if move.kind == NONE:
            return DMResult(move, None, parsed, notes)
        if move.kind in (EXPLICIT, IMPLICIT):
            self.state.pending = Pending(move.slot, move.value, move.kind, move.confidence)
        return DMResult(move, realise(move), parsed, notes)
