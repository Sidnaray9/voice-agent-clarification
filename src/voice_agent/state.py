"""Dialogue state with an explicit pending area for unconfirmed values.

Only reliable values (exact or whole-word matches, or values the user has
confirmed) are written into `constraints`. A value recognised with medium or
low confidence is held in `pending` until the user's next turn accepts it,
so a misheard word never reaches the search tool unconfirmed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .nlu import SLOTS


@dataclass
class Pending:
    slot: str
    value: Optional[str]
    kind: str            # "explicit" or "implicit"
    confidence: float = 0.0


@dataclass
class DialogueState:
    constraints: Dict[str, Optional[str]] = field(
        default_factory=lambda: {s: None for s in SLOTS}
    )
    booking: Dict[str, object] = field(
        default_factory=lambda: {"restaurant_id": None, "day": None, "time": None,
                                 "people": None, "name": None}
    )
    pending: Optional[Pending] = None
    last_results: list = field(default_factory=list)

    def next_empty_slot(self, exclude: Optional[str] = None) -> Optional[str]:
        for slot in SLOTS:
            if slot == exclude:
                continue
            if self.pending is not None and self.pending.slot == slot:
                continue
            if self.constraints[slot] is None:
                return slot
        return None

    def commit(self, slot: str, value: str) -> None:
        self.constraints[slot] = value

    def snapshot(self) -> dict:
        return {
            "constraints": dict(self.constraints),
            "pending": None if self.pending is None else dict(self.pending.__dict__),
        }
