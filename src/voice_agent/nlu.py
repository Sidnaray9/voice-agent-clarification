"""Slot extraction with confidence scores for noisy (ASR-like) user turns.

Each slot hypothesis has a status:

    missing    the user did not mention the slot
    mapped     the whole input is a known surface form
    substring  a known surface form appears as a whole word or phrase
    fuzzy      a span is close to a known surface form but not equal to it
    unknown    the slot looks mentioned, but no safe canonical value was found

`unknown` is kept apart from `missing` on purpose: "I want asian food" names
the food slot with a value the system does not support, which calls for a
different move than not mentioning food at all.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

SLOTS = ("area", "food", "pricerange")

# Surface form -> canonical value.
SURFACE_FORMS: Dict[str, Dict[str, str]] = {
    "area": {
        "centre": "centre", "center": "centre", "city centre": "centre",
        "city center": "centre", "downtown": "centre", "central": "centre",
        "north": "north", "south": "south", "east": "east", "west": "west",
        "riverside": "riverside", "river side": "riverside",
    },
    "food": {
        "chinese": "chinese", "italian": "italian", "indian": "indian",
        "japanese": "japanese", "vegetarian": "vegetarian", "veggie": "vegetarian",
        "british": "british", "english": "british",
    },
    "pricerange": {
        "cheap": "cheap", "inexpensive": "cheap", "budget": "cheap",
        "low": "cheap", "low priced": "cheap", "moderate": "moderate",
        "medium": "moderate", "moderately priced": "moderate",
        "expensive": "expensive", "pricey": "expensive", "high": "expensive",
        "high end": "expensive",
    },
}

# Words that signal the user is talking about a slot even when the value is
# outside the ontology (used to separate `unknown` from `missing`). Matched as
# substrings, so "seaside" counts as an area mention through "side".
MENTION_CUES: Dict[str, List[str]] = {
    "area": ["area", "location", "part of town", "part", "side", "district"],
    "food": ["food", "cuisine", "eat", "meal", "asian", "oriental"],
    "pricerange": ["price", "priced", "cost", "mid", "midscale", "premium", "high end"],
}

CANONICAL_VALUES: Dict[str, List[str]] = {
    slot: sorted(set(forms.values())) for slot, forms in SURFACE_FORMS.items()
}

# Words that never carry a slot value; spans made only of these are not
# fuzzy-matched (otherwise "the" could match "east").
FILLER_WORDS = {
    "i", "im", "am", "want", "wants", "would", "like", "looking", "look", "find",
    "me", "a", "an", "the", "in", "at", "for", "to", "of", "some", "something",
    "somewhere", "place", "restaurant", "food", "meal", "please", "book",
}

FUZZY_CUTOFF = 0.72      # minimum similarity for a fuzzy hypothesis
SHORT_SPAN_CHARS = 4     # spans this short are fragments ("cent"), trust less
SHORT_SPAN_CAP = 0.83    # confidence cap for short fragments
FUZZY_CAP = 0.93         # fuzzy matches never reach exact-match confidence
SUBSTRING_CONFIDENCE = 0.98


@dataclass
class SlotHypothesis:
    slot: str
    status: str
    value: Optional[str] = None
    confidence: float = 0.0
    matched_text: Optional[str] = None
    similarity: Optional[float] = None
    mentioned: bool = False

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ParsedTurn:
    text: str
    slots: Dict[str, SlotHypothesis] = field(default_factory=dict)

    def __getitem__(self, slot: str) -> SlotHypothesis:
        return self.slots[slot]


def _tokens(text: str) -> List[str]:
    return [t for t in re.sub(r"[^a-z0-9\s]", " ", text.lower()).split() if t]


def _candidate_spans(tokens: Sequence[str], max_len: int = 3) -> List[str]:
    spans = []
    for n in range(1, max_len + 1):
        for i in range(len(tokens) - n + 1):
            window = tokens[i:i + n]
            if all(t in FILLER_WORDS for t in window):
                continue
            spans.append(" ".join(window))
    return spans


def fuzzy_confidence(span: str, similarity: float) -> float:
    """Map string similarity to a confidence score.

    Fragments of four characters or fewer ("cent") stay below the
    explicit-clarification threshold. Longer, ASR-like misspellings
    ("senter", "chainese") land in the medium band.
    """
    if len(span.replace(" ", "")) <= SHORT_SPAN_CHARS:
        return min(similarity, SHORT_SPAN_CAP)
    return min(FUZZY_CAP, max(similarity, 0.75 + 0.22 * similarity))


def normalise_slot(
    text: Optional[str],
    slot: str,
    word_confidence: Optional[Mapping[str, float]] = None,
) -> SlotHypothesis:
    """Turn free text into one slot hypothesis.

    `word_confidence` optionally maps lower-cased words to ASR word
    probabilities (for example from Whisper with word timestamps). When given,
    the confidence of the matched span is capped by the lowest probability of
    its words, so an acoustically uncertain word cannot be accepted silently
    even if it happens to spell a valid value.
    """
    forms = SURFACE_FORMS[slot]
    if text is None or not str(text).strip():
        return SlotHypothesis(slot, "missing")
    lowered = str(text).strip().lower()

    def _cap(span: str, conf: float) -> float:
        if not word_confidence:
            return conf
        probs = [word_confidence[w] for w in span.split() if w in word_confidence]
        return min([conf] + probs)

    if lowered in forms:
        return SlotHypothesis(slot, "mapped", forms[lowered], _cap(lowered, 1.0),
                              matched_text=lowered, mentioned=True)

    # Whole-word phrase match, longest phrase first ("city centre" before "centre").
    for form in sorted(forms, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(form)}(?!\w)", lowered):
            return SlotHypothesis(slot, "substring", forms[form],
                                  _cap(form, SUBSTRING_CONFIDENCE),
                                  matched_text=form, mentioned=True)

    best = None
    for span in _candidate_spans(_tokens(lowered)):
        for form, canonical in forms.items():
            sim = difflib.SequenceMatcher(None, span, form).ratio()
            if best is None or sim > best[0]:
                best = (sim, span, canonical)

    if best and best[0] >= FUZZY_CUTOFF:
        sim, span, canonical = best
        conf = _cap(span, fuzzy_confidence(span, sim))
        return SlotHypothesis(slot, "fuzzy", canonical, round(conf, 3),
                              matched_text=span, similarity=round(sim, 3),
                              mentioned=True)

    if any(cue in lowered for cue in MENTION_CUES[slot]):
        return SlotHypothesis(slot, "unknown", mentioned=True)
    return SlotHypothesis(slot, "missing")


def parse_turn(
    text: str, word_confidence: Optional[Mapping[str, float]] = None
) -> ParsedTurn:
    return ParsedTurn(
        text=text,
        slots={s: normalise_slot(text, s, word_confidence) for s in SLOTS},
    )


WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday", "today", "tomorrow"]


def extract_booking_details(text: str) -> Dict[str, object]:
    """Pull day, time and party size out of a booking request, if present."""
    lowered = text.lower()
    people = None
    m = re.search(r"\bfor (\d+)\b", lowered) or re.search(r"\b(\d+) (?:people|guests)\b", lowered)
    if m:
        people = int(m.group(1))
    time = None
    m = re.search(r"\b(\d{1,2}:\d{2})\b", lowered)
    if m:
        time = m.group(1)
    else:
        m = re.search(r"\bat (\d{1,2})\b", lowered)
        if m:
            time = f"{int(m.group(1)):02d}:00"
    day = next((d for d in WEEKDAYS if re.search(rf"\b{d}\b", lowered)), None)
    return {"day": day, "time": time, "people": people}
