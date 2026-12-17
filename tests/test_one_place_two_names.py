"""One place under two names is a repeat.

Live: "Basilica Square" on day 2 and "Szent István Square" on day 6 are one square, and in
another plan "Great Market Hall" (day 3) and "Central Market Hall" (day 6) one building.
Comparing the names finds neither. Nor can the reviewer be asked outright: on those two plans
it named the square's pair in 3 of 12 tries, and made others up.
"""
import copy
import json
from unittest.mock import patch

import pytest
from test_continue_repeats_and_checkin import _continue, _option
from test_day_and_place_checks import PASS, _done, _plan, _run
from test_departure_continue_daytrip import WEEK, _item

from agent import places
from agent.schemas import validate_draft_plan, validate_verdict

HALL, CENTRAL = "Great Market Hall", "Central Market Hall"
SAME = ("The sources indicate that Great Market Hall and Central Market Hall refer to the same "
        "place in Budapest. Both names are used interchangeably.")
TWO = "Great Market Hall and Central Market Hall are two different places in Budapest."
UNCLEAR = "The sources indicate that there are two notable Szent István Squares."
TITLES = {HALL: "Nagyvásárcsarnok", CENTRAL: "Központi Vásárcsarnok"}        # as given, live
QUESTION = f"Are {HALL} and {CENTRAL} in Budapest the same place, or two different places?"


def _d(n, *venues):
    return {"day": n, "title": f"Day {n}", "town": "Budapest", "items": [
        _item(f"{11 + 2 * k}:00", f"Visit {v}", 90, v, 5) for k, v in enumerate(venues)]}


def _week(day3=HALL, day6=CENTRAL):
    return _plan(_d(1, "Buda Castle"), _d(2, "Széchenyi Thermal Bath"), _d(3, day3),
                 _d(4, "Gellért Hill"), _d(5, "Margaret Island"), _d(6, day6),
                 _d(7, "Hungarian State Opera House"))


def _confirm(mod, plan, answer=None, where=None, prof=WEEK, names=None):
    """What _confirm_same_places finds, the searches it made and the places it looked up."""
    searched, looked_up = [], []

    def tool(name, i):
        if name == "search_tool":
            searched.append(i["query"])
            return {"ok": True, "answer": answer(i["query"]) if callable(answer) else answer}
        looked_up.append(i["query"])
        at = (where or {}).get(i["query"])
        return ({"status": "match", "place": {"name": i["query"], "lat": at[0], "lon": at[1]}}
                if at else {"status": "no_match"})
    with patch.object(mod, "run_tool", tool):
        plan = {**validate_draft_plan(plan), "local_names": names or {}}
        found = mod._confirm_same_places(plan, prof, {}, set())
    return found, searched, looked_up


# --- What counts as evidence -----------------------------------------------------------------
def test_the_web_decides_whether_two_names_are_one_place(patched_agent):
    mod = patched_agent.module
    found, searched, looked_up = _confirm(mod, _week(), SAME, names=TITLES)
    assert searched == [QUESTION] and len(set(found.values())) == 1 and set(found) == {HALL,
                                                                                       CENTRAL}
    assert "Központi Vásárcsarnok" in looked_up          # tried by its local name too
    plan = {**_week(), "local_names": found}
    assert mod._duplicate_stops(plan, WEEK) == [
        (f"Day 6: 'Visit {CENTRAL}' repeats {HALL} from day 3 under another name — keep it on "
         "one day and choose another stop here.")]
    for answer in (TWO, UNCLEAR, "", None):
        assert _confirm(mod, _week(), answer)[0] == {}, answer


OFFICIAL = {venue: f"The official local name of {venue} in Budapest is {rest}" for venue, rest in (
    ("Basilica Square", "Szent István tér."),
    ("Szent István Square", '"Szent István tér." It honours the first king.'),
    ("Erzsébet Square", '"Erzsébet tér." It lies next to Deák Ferenc tér.'),
    ("Deák Ferenc Square", "Deák Ferenc tér."))}


def test_official_names_settle_it_when_the_first_answer_does_not(patched_agent):
    """The square: the first answer went on about another Szent István Square, in Esztergom,
    worded now as unclear, now as two places."""
    mod = patched_agent.module
    square = _week("Basilica Square", "Szent István Square")

    def answer(said):
        return lambda q: next((a for v, a in OFFICIAL.items() if f"name of {v} in" in q), said)
    for first in (UNCLEAR, "They are two different places, one of them in Esztergom."):
        found, searched, _ = _confirm(mod, square, answer(first))
        assert set(found) == {"Basilica Square", "Szent István Square"}
        assert searched[1:] == [f"What is the official local name of {v} in Budapest?"
                                for v in ("Basilica Square", "Szent István Square")]
    # Adjacent squares, with names of their own — and a search that fails decides nothing.
    neighbours = _week("Erzsébet Square", "Deák Ferenc Square")
    assert _confirm(mod, neighbours, answer(UNCLEAR))[0] == {}
    assert _confirm(mod, square, None)[0] == {}
    # Known to be far apart on the map: not even asked.
    far = {"Basilica Square": (47.5008, 19.0540), "Szent István Square": (47.5060, 19.0600)}
    assert _confirm(mod, square, SAME, far)[:2] == ({}, [])


def test_only_pairs_that_could_be_one_place_are_asked_about(patched_agent):
    mod = patched_agent.module
    for a, b in ((HALL, "Vörösmarty Square"),                        # a market and a square
                 ("St. Stephen's Basilica", "Basilica Square"),      # the church and its square
                 ("City Park", "City Park Ice Rink"), (HALL, HALL)):  # part of it; a plain repeat
        assert _confirm(mod, _week(a, b), SAME)[:2] == ({}, []), (a, b)
    # A Christmas market at a place is not a second visit to it, under any name.
    wish = dict(WEEK, priorities=["visit Christmas markets"])
    plan = _week()
    plan["days"][5]["items"][0]["name"] = f"Christmas Market at {CENTRAL}"
    assert _confirm(mod, plan, SAME, prof=wish)[:2] == ({}, [])


@pytest.mark.parametrize("a, b, one", [
    ("Szent István tér", "Szent István tér (Budapest)", True), ("Colosseo", "Colosseo", True),
    ("Szent István tér", "Szent István-bazilika", False), ("", "", False),
    ("Budapest", "Budapest", False)])                                # the town says nothing
def test_local_titles(a, b, one):
    assert places.same_title(a, b, places.town_words("Budapest")) is one


def test_the_reviewer_is_asked_for_local_names_and_they_are_kept(patched_agent):
    mod = patched_agent.module
    seen = []
    reply = dict(PASS, local_names={HALL: "Nagyvásárcsarnok", "": "x", CENTRAL: ""})
    with patch.object(mod, "_chat_json", lambda m, **k: (seen.append(m), reply)[1]):
        verdict = mod._reflect(WEEK, _week(), [], run_id="t")
    asked = json.loads(seen[0][1]["content"].split("Stops to give local_names for: ")[1])
    assert asked[:3] == ["Buda Castle", "Széchenyi Thermal Bath", HALL] and CENTRAL in asked
    assert "Wikipedia article in the local language" in seen[0][0]["content"]
    assert verdict["local_names"] == {HALL: "Nagyvásárcsarnok"}
    assert validate_verdict({"local_names": "none"})["local_names"] == {}
    # A title that would merge two places the map has far apart, or a church and a square.
    plan = mod._learn_names(_week(), {HALL: "X", CENTRAL: "X", "Buda Castle": "X"}, WEEK,
                            {HALL: (47.48, 19.05), CENTRAL: (47.51, 19.05)})
    assert plan["local_names"] == {HALL: "X"}


# --- Replaced like any other repeat -------------------------------------------------------------
def _live_tools(mod, answers):
    real = mod.run_tool           # the helper's fake

    def tool(name, i):
        if name == "search_tool":
            return {"ok": True, "answer": next((a for q, a in answers.items()
                                                if q in i["query"]), None)}
        return real(name, i)
    return tool


def test_a_new_plan_is_delivered_without_the_second_name(patched_agent):
    mod = patched_agent.module
    options = {"slots": [{"slot": 1, "options": [
        dict(_option("Hungarian Food Hall"), local_title="Nagyvásárcsarnok"),    # it again
        _option("Memento Park")]}]}
    critic = dict(PASS, local_names=TITLES)
    ask = mod._confirm_same_places
    answers = {QUESTION: SAME}

    def confirm(*a, **k):
        with patch.object(mod, "run_tool", _live_tools(mod, answers)):
            return ask(*a, **k)
    with patch.object(mod, "_confirm_same_places", confirm):
        out, prompts, _ = _run(
            mod, WEEK, planner=lambda n, p: options if '"slots"' in p else _done(_week()),
            critic=lambda n, p: copy.deepcopy(critic))
    saved = out["state"]["plan"]
    assert [i["venue"] for i in saved["days"][5]["items"]] == ["Memento Park"]
    assert (f"Day 6: Memento Park replaces {CENTRAL}, which is already on day 3 as {HALL}."
            in out["response"])
    assert "open_issues" not in saved
    assert not any("Defects to fix" in p for p in prompts["planner"])      # only the slot
    # Saved with the plan: an edit that brings the second name back is caught.
    edited, _ = mod._apply_patch(saved, {"days": [_d(6, CENTRAL)]})
    assert any("under another name" in i for i in
               mod._reverify_open_issues(saved, edited, WEEK)["open_issues"])


def test_continue_finds_it_too_and_reports_it_when_nothing_fits(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_week(), "open_issues": ["Day 4 feels empty."]})
    critic = dict(PASS, local_names=TITLES)
    saved, _, calls, _ = _continue(mod, plan, [["Memento Park"]], critic=critic,
                                   answers={QUESTION: SAME})
    assert calls == ["rewrite", "review", "suggest"]
    assert [i["venue"] for i in saved["days"][5]["items"]] == ["Memento Park"]
    saved, response, _, _ = _continue(mod, plan, [[HALL]], critic=critic,
                                      answers={QUESTION: SAME})
    [issue] = saved["open_issues"]
    assert "under another name" in issue and issue in response
    # And when the search says they are two places, both stay.
    saved, _, calls, _ = _continue(mod, plan, [["Memento Park"]], critic=critic,
                                   answers={QUESTION: TWO})
    assert "open_issues" not in saved and "suggest" not in calls


@pytest.mark.parametrize("answer, shut", [
    (("The Museum of Applied Arts in Budapest has been closed since 2017 for reconstruction. "
      "It was due to reopen in 2026."), True),
    ("The House of Terror Museum is temporarily closed to visitors for technical reasons.", True),
    (("The Budapest History Museum is open every day from 10:00 to 18:00. One room, the Gothic "
      "Hall, is temporarily closed."), False),
    ("The Museum of Trade is closed on Mondays and open Tuesday to Sunday.", False),
    ("The Hungarian State Opera House is closed for the day on 2026-12-17.", False),     # live
    ("St. Stephen's Basilica is open to visitors on weekdays. It is closed for mass.", False)])
def test_whether_a_place_is_shut_is_read_from_the_first_sentence(patched_agent, answer, shut):
    mod = patched_agent.module
    with patch.object(mod, "run_tool", lambda *a: {"ok": True, "answer": answer}):
        assert bool(mod._reported_shut("A Museum", "Budapest")) is shut
