import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_agent import DialogueManager  # noqa: E402
from voice_agent.agent import RestaurantAgent  # noqa: E402
from voice_agent.nlu import normalise_slot, parse_turn  # noqa: E402
from voice_agent.tools import RestaurantTools  # noqa: E402


# --- slot normalisation -------------------------------------------------
def test_exact_and_substring_matches_are_high_confidence():
    assert normalise_slot("centre", "area").status == "mapped"
    h = normalise_slot("i want food in the city centre", "area")
    assert (h.status, h.value, h.matched_text) == ("substring", "centre", "city centre")


def test_misspelling_is_medium_confidence_fragment_is_low():
    assert normalise_slot("in the senter", "area").confidence == 0.93
    assert normalise_slot("in the cent", "area").confidence < 0.84


def test_unknown_is_separate_from_missing():
    assert parse_turn("I want asian food.")["food"].status == "unknown"
    assert parse_turn("I want a cheap place.")["food"].status == "missing"


def test_asr_word_confidence_caps_slot_confidence():
    h = normalise_slot("i want chinese food", "food", word_confidence={"chinese": 0.41})
    assert h.status == "substring" and h.confidence == 0.41


# --- policy and safe state ----------------------------------------------
def test_implicit_value_is_pending_not_committed():
    dm = DialogueManager()
    r = dm.handle("I want chainese food.")
    assert r.move.kind == "implicit"
    assert dm.state.constraints["food"] is None
    assert dm.state.pending.value == "chinese"


def test_implicit_value_accepted_when_user_answers_next_question():
    dm = DialogueManager()
    dm.handle("I want chainese food.")
    r = dm.handle("centre")
    assert dm.state.constraints == {"area": "centre", "food": "chinese", "pricerange": None}
    assert r.move.kind == "follow_up" and r.move.slot == "pricerange"


def test_implicit_value_discarded_on_no():
    dm = DialogueManager()
    dm.handle("I want chainese food.")
    r = dm.handle("no")
    assert dm.state.constraints["food"] is None
    assert r.move.kind == "explicit" and r.move.slot == "food"


def test_correction_replaces_pending_value():
    dm = DialogueManager()
    dm.handle("I want chainese food.")
    dm.handle("no, italian")
    assert dm.state.constraints["food"] == "italian"


def test_explicit_needs_confirmation():
    dm = DialogueManager()
    r = dm.handle("I want a cheap Chinese restaurant in the cent.")
    assert r.move.kind == "explicit" and dm.state.constraints["area"] is None
    dm.handle("yes")
    assert dm.state.constraints["area"] == "centre"


def test_no_word_specific_penalty():
    # Same slot evidence as "Find me something in the senter." -> same move.
    a = DialogueManager().handle("Find me something in the senter.")
    b = DialogueManager().handle("i want a restarant in the senter")
    assert a.move.kind == b.move.kind == "implicit"


def test_ready_turn_goes_to_llm():
    r = DialogueManager().handle("I want a cheap Chinese restaurant in the centre.")
    assert r.needs_llm


# --- tools and agent ------------------------------------------------------
def test_search_and_book():
    tools = RestaurantTools()
    res = tools.search(area="centre", food="chinese", pricerange="cheap")
    assert res["count"] == 1
    booking = tools.book(res["results"][0]["id"], "friday", "19:00", 2, "Alex")
    assert booking["ok"] and tools.cancel(booking["booking"]["reference"])["ok"]


def test_agent_uses_confirmed_constraints_not_llm_arguments():
    def fake_llm(messages):
        return json.dumps({"action": "search_restaurants",
                           "args": {"area": "north", "food": "pizza"}})

    agent = RestaurantAgent(llm=fake_llm)
    out = agent.turn("I want a cheap Chinese restaurant in the centre.")
    tool_call = next(t for t in out["trace"] if t["stage"] == "tool")
    assert tool_call["args"]["area"] == "centre" and tool_call["args"]["food"] == "chinese"
    assert "Lantern Dumpling Bar" in out["reply"]


def test_agent_does_not_call_llm_while_clarifying():
    def failing_llm(messages):
        raise AssertionError("LLM should not be called")

    out = RestaurantAgent(llm=failing_llm).turn("I want oriental food downtown.")
    assert out["reply"].startswith("I didn't catch the food")
