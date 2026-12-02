"""Natural-language realisation of dialogue moves."""

from __future__ import annotations

from typing import Optional

from .nlu import CANONICAL_VALUES
from .policy import EXPLICIT, FOLLOW_UP, IMPLICIT, Move

LABELS = {"area": "area", "food": "food", "pricerange": "price range"}

QUESTIONS = {
    "area": "What area are you looking for?",
    "food": "What kind of food would you like?",
    "pricerange": "What price range would you like?",
}


def options_text(slot: str) -> str:
    values = CANONICAL_VALUES[slot]
    return ", ".join(values[:-1]) + f" or {values[-1]}"


def follow_up(slot: str) -> str:
    return QUESTIONS.get(slot, "Could you tell me a bit more?")


def explicit(slot: str, value: Optional[str]) -> str:
    label = LABELS[slot]
    if value:
        return (f"I think you said {value} for the {label}. Is that right? "
                f"The options are {options_text(slot)}.")
    return f"I didn't catch the {label}. Please choose from {options_text(slot)}."


def implicit(slot: str, value: str, next_slot: Optional[str]) -> str:
    """Ask the next question while echoing the assumed value back."""
    if next_slot == "area":
        if slot == "food":
            return f"OK, {value} food. In what area?"
        return f"OK, {value}. In what area?"
    if next_slot == "food":
        if slot == "area":
            return f"OK, in the {value}. What kind of food would you like?"
        return f"OK, {value}. What kind of food would you like?"
    if next_slot == "pricerange":
        if slot == "food":
            return f"OK, {value} food. What price range would you like?"
        if slot == "area":
            return f"OK, in the {value}. What price range would you like?"
        return "OK. What price range would you like?"
    return f"OK, {value}. Let me look that up, tell me if that's wrong."


def realise(move: Move) -> str:
    if move.kind == FOLLOW_UP:
        return follow_up(move.slot)
    if move.kind == EXPLICIT:
        return explicit(move.slot, move.value)
    if move.kind == IMPLICIT:
        return implicit(move.slot, move.value, move.next_slot)
    raise ValueError(f"No wording for move {move.kind!r}")
