"""Clarification policy: choose the next dialogue move from slot hypotheses.

Moves, in priority order:

1. explicit clarification   a slot was mentioned with an unsupported value,
                            or a value was recognised with low confidence
2. implicit clarification   a value was recognised with medium confidence;
                            carry it forward while asking the next question
3. follow-up                a required slot is still empty
4. none                     everything needed is known, hand over to the LLM

The thresholds are plain confidence bands. There is no word-specific
adjustment: an earlier version lowered confidence whenever the user
misspelled "restaurant", which only helped the cases it was written for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .nlu import SLOTS, ParsedTurn
from .state import DialogueState

LOW_CONFIDENCE = 0.84     # below this: ask the user to confirm explicitly
MEDIUM_CONFIDENCE = 0.94  # below this (and >= LOW): confirm implicitly

FOLLOW_UP = "follow_up"
EXPLICIT = "explicit"
IMPLICIT = "implicit"
NONE = "none"


@dataclass
class Move:
    kind: str
    slot: Optional[str] = None
    reason: str = ""
    value: Optional[str] = None
    confidence: float = 0.0
    next_slot: Optional[str] = None


def decide_move(
    state: DialogueState,
    parsed: ParsedTurn,
    low: float = LOW_CONFIDENCE,
    medium: float = MEDIUM_CONFIDENCE,
) -> Move:
    for slot in SLOTS:
        h = parsed[slot]
        if h.status == "unknown" and h.mentioned:
            return Move(EXPLICIT, slot, "unsupported_value")

    for slot in SLOTS:
        h = parsed[slot]
        if h.status == "fuzzy" and h.confidence < low:
            return Move(EXPLICIT, slot, "low_confidence", h.value, h.confidence)

    for slot in SLOTS:
        h = parsed[slot]
        if h.status == "fuzzy" and low <= h.confidence < medium:
            return Move(IMPLICIT, slot, "medium_confidence", h.value, h.confidence,
                        next_slot=state.next_empty_slot(exclude=slot))

    missing = state.next_empty_slot()
    if missing is not None:
        return Move(FOLLOW_UP, missing, "missing_slot")
    return Move(NONE, reason="ready")
