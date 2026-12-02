"""Restaurant search and booking tools exposed to the LLM.

The data is a small synthetic table (data/restaurants.json). Bookings live in
memory for the length of a session.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "restaurants.json"


class RestaurantTools:
    def __init__(self, db_path: Path = DEFAULT_DB):
        self.restaurants: List[dict] = json.loads(Path(db_path).read_text())
        self.bookings: Dict[str, dict] = {}

    def _by_id(self, restaurant_id: str) -> Optional[dict]:
        return next((r for r in self.restaurants if r["id"] == restaurant_id), None)

    def search(self, area=None, food=None, pricerange=None, name=None, limit=5) -> dict:
        wanted = {"area": area, "food": food, "pricerange": pricerange}
        hits = [
            r for r in self.restaurants
            if all(v is None or r[k] == str(v).strip().lower() for k, v in wanted.items())
            and (not name or str(name).lower() in r["name"].lower())
        ]
        limit = max(1, min(int(limit or 5), 10))
        return {"ok": True, "count": len(hits), "results": hits[:limit]}

    def book(self, restaurant_id, day, time, people, name) -> dict:
        if self._by_id(restaurant_id) is None:
            return {"ok": False, "error": f"unknown restaurant_id {restaurant_id}"}
        try:
            people = int(people)
        except (TypeError, ValueError):
            return {"ok": False, "error": "people must be a whole number"}
        if not 1 <= people <= 20:
            return {"ok": False, "error": "people must be between 1 and 20"}
        for field, value in (("day", day), ("time", time), ("name", name)):
            if not str(value or "").strip():
                return {"ok": False, "error": f"{field} is required"}
        ref = "BK-" + uuid.uuid4().hex[:6].upper()
        self.bookings[ref] = {"reference": ref, "restaurant_id": restaurant_id,
                              "day": str(day).strip(), "time": str(time).strip(),
                              "people": people, "name": str(name).strip()}
        return {"ok": True, "booking": self.bookings[ref]}

    def cancel(self, reference) -> dict:
        booking = self.bookings.pop(str(reference), None)
        if booking is None:
            return {"ok": False, "error": "unknown booking reference"}
        return {"ok": True, "cancelled": booking}

    def call(self, action: str, args: dict) -> dict:
        handlers = {"search_restaurants": self.search,
                    "book_restaurant": self.book,
                    "cancel_booking": self.cancel}
        if action not in handlers:
            return {"ok": False, "error": f"unknown action {action}"}
        try:
            return handlers[action](**(args or {}))
        except TypeError as exc:
            return {"ok": False, "error": f"bad arguments: {exc}"}

    # Plain-text summaries, so the reply does not depend on the LLM wording.
    def describe_results(self, result: dict) -> str:
        if not result.get("ok"):
            return "Sorry, the search failed."
        if result["count"] == 0:
            return ("I couldn't find a match. You could try a different area, "
                    "type of food or price range.")
        lines = [f"{r['name']} ({r['id']}): {r['food']}, {r['pricerange']}, "
                 f"{r['area']}, {r['address']}" for r in result["results"]]
        return "I found:\n" + "\n".join(lines) + "\nWhich one would you like to book?"

    def describe_booking(self, result: dict) -> str:
        if not result.get("ok"):
            return f"Sorry, I couldn't make the booking: {result.get('error')}."
        b = result["booking"]
        r = self._by_id(b["restaurant_id"])
        return (f"Booked {r['name']} ({r['address']}) for {b['people']} on {b['day']} "
                f"at {b['time']}, under {b['name']}. Reference {b['reference']}.")
