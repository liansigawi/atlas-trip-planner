"""The live sequence: a Budapest plan, then "continue" twice with no other request.

Day 5 had the Museum of Fine Arts, already on day 2. The first "continue" replaced it with
House of Terror, already on day 3; the second with the National Museum, already on day 1.
Each also reported day 1's "Free time before check-in" (13:30; the check-in itself was at
15:15) as an early check-in, and went on doing so once it had been renamed "Luggage drop and
free time before check-in".
"""
import copy
import json
import time
from unittest.mock import patch

import pytest
from test_day_and_place_checks import PASS, _done, _plan, _run
from test_departure_continue_daytrip import WEEK, _item

from agent import audit, places
from agent.schemas import validate_draft_plan

TU_SU = "Tu-Su 10:00-18:00"
FINE_ARTS, TERROR, NATIONAL = ("Museum of Fine Arts", "House of Terror Museum",
                               "Hungarian National Museum")
GALLERY = "Hungarian National Gallery"                 # a new place, not the National Museum
HOURS = {FINE_ARTS: TU_SU, TERROR: TU_SU, NATIONAL: TU_SU}
REPEAT = ("Day 5: 'Visit Museum of Fine Arts' repeats Museum of Fine Arts from day 2 — keep it "
          "on one day and choose another stop here.")
FALSE_ALARM = ("Day 1: 'Luggage drop and free time before check-in' at 13:30 assumes an early "
               "check-in. Hotels usually check guests in from 14:00-15:00; unless the traveller "
               "arranged it, make this a luggage drop.")


def _stop(time_, venue, minutes=90, name=None):
    return _item(time_, name or f"Visit {venue}", minutes, venue, 10)


def _d(n, *items):
    return {"day": n, "title": f"Day {n}", "town": "Budapest", "items": list(items)}


def _budapest(day5=FINE_ARTS, before_check_in="Free time before check-in"):
    """The itinerary from the run, with what matters here of each day."""
    return _plan(
        _d(1, _item("10:00", "Luggage drop at hotel", 15, "Budapest"),
           _item("10:30", "Brunch in the city center", 90, "Váci Street", 15),
           _stop("12:00", NATIONAL), _item("13:30", before_check_in, 105, "Budapest"),
           _item("15:15", "Check-in at hotel", 15, "Budapest")),
        _d(2, _stop("11:00", "Buda Castle", 120), _stop("13:30", FINE_ARTS, 120)),
        _d(3, _stop("10:00", "Great Market Hall"), _stop("12:00", TERROR)),
        _d(4, _stop("10:00", "Matthias Church",
                    name="Visit Matthias Church and Fisherman's Bastion")),
        _d(5, _stop("13:00", "Dohány Street Synagogue"), _stop("14:30", day5)),
        _d(6, _stop("11:00", "Margaret Island", 120)),
        _d(7, _stop("11:00", "Heroes' Square", 60)))


def _saved(plan, *issues):
    return validate_draft_plan({**plan, "opening_hours": HOURS, "open_issues": list(issues)})


def _option(venue, name=None):
    return {"name": name or f"Visit {venue}", "venue": venue, "cost_eur": 8, "note": "Worth it."}


def _continue(mod, plan, rounds, maps=None, sources=None, rewrite=None, critic=PASS,
              answers=None):
    """One "continue". `rounds` are the places suggested for each slot, per round; `rewrite`
    the plan a full repair returns. Returns (plan, response, calls, what was suggested to)."""
    calls, asked = [], []

    def fake_json(msgs, **kw):
        system, user = msgs[0]["content"], msgs[-1]["content"]
        if "Reflection Layer" in system:
            calls.append("review")
            return copy.deepcopy(critic)
        if '"slots"' in system:
            calls.append("suggest")
            asked.append(json.loads(user))
            places_ = rounds[min(len(asked), len(rounds)) - 1]
            return {"slots": [{"slot": s["slot"], "options": [
                o if isinstance(o, dict) else _option(o) for o in places_]}
                for s in asked[-1]["slots"]]}
        calls.append("rewrite")
        return _done(copy.deepcopy(rewrite or plan))

    def fake_tool(tool, i):
        if tool == "search_tool":                          # {part of the question: its answer}
            return {"ok": True, "answer": next((a for q, a in (answers or {}).items()
                                                if q in i["query"]), None)}
        found = (maps or {}).get(i["query"], {"name": i["query"], "open_hours": "Mo-Su 10:00-18:00"})
        if not found:
            return {"ok": True, "status": "no_match", "query": i["query"], "near": i["near"]}
        return {"ok": True, "status": "match", "query": i["query"], "near": i["near"],
                "place": {"lat": 47.5, "lon": 19.05, "open_hours": None, **found}}

    with patch.object(mod, "_chat_json", fake_json), patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "venue_status_sources", lambda v, t="": (sources or {}).get(v, [])), \
         patch.object(mod, "_prices_for", lambda *a: None), \
         patch.object(mod, "_safe_geocode", lambda x: None):
        saved, response = mod._resume_fix(WEEK, copy.deepcopy(plan), list(plan["open_issues"]),
                                          [], "t", time.monotonic() + 300)
    return saved, response, calls, asked


def _day5(plan):
    return [i["venue"] for i in plan["days"][4]["items"]]


# --- A replacement is checked against the full itinerary ------------------------------------
def test_the_live_sequence_ends_after_one_continue(patched_agent):
    """The model suggests the very places it chose live; only the one not in the plan goes in."""
    mod = patched_agent.module
    plan = _saved(_budapest(), REPEAT)
    saved, response, calls, asked = _continue(mod, plan, [[TERROR, NATIONAL, GALLERY]])
    assert _day5(saved) == ["Dohány Street Synagogue", GALLERY]
    assert "open_issues" not in saved and "caveats" not in response
    assert (f"Day 5: {GALLERY} replaces {FINE_ARTS}, which is already on day 2." in response)
    # Only the slot is filled: no rewrite, no second review, and no other day touched.
    assert calls == ["suggest"]
    assert [d for d in saved["days"] if d["day"] != 5] == [d for d in plan["days"]
                                                           if d["day"] != 5]
    slot = saved["days"][4]["items"][1]
    assert (slot["time"], slot["duration_min"]) == ("14:30", 90)
    # The model is shown every day's stops, to choose outside them.
    assert asked[0]["itinerary"]["day 3"] == ["Great Market Hall", TERROR]
    assert saved["total_cost_eur"] == sum(i["cost_eur"] for d in saved["days"]
                                          for i in d["items"])


def test_the_whole_itinerary_counts_labels_and_other_names_included(patched_agent):
    mod = patched_agent.module
    plan = _saved(_budapest(), REPEAT)
    where = {TERROR: "day 3", NATIONAL: "day 1", "House of Terror": "day 3",
             "Fisherman's Bastion": "day 4",                    # only day 4's label names it
             "Matthias Church": "day 4", "Dohány Street Synagogue": "day 5",  # the same day
             FINE_ARTS: "day 2"}
    slot = plan["days"][4]["items"][1]
    for venue, day in where.items():
        assert mod._already_in_plan(venue, plan, WEEK, skip=slot).startswith(day), venue
    for venue in (GALLERY, "Memento Park", "Gellért Baths"):
        assert mod._already_in_plan(venue, plan, WEEK, skip=slot) == "", venue
    # The map knows "Great Synagogue" by the name day 5 already has.
    saved, _, _, _ = _continue(mod, plan, [["Great Synagogue", "Memento Park"]],
                               maps={"Great Synagogue": {"name": "Dohány Street Synagogue"}})
    assert _day5(saved)[1] == "Memento Park"


def test_a_suggestion_that_does_not_hold_up_is_refused_and_not_asked_for_again(patched_agent):
    mod = patched_agent.module
    plan = _saved(_budapest(), REPEAT)
    shut = [{"url": "https://example.org/arts", "title": "Museum of Applied Arts",
             "content": "The Museum of Applied Arts. The building has been closed since 2017."}]
    first = ["Nowhere Museum", "Evening Museum", "Museum of Applied Arts",
             _option("Memento Park", "Visit the House of Hungarian Art Nouveau"), TERROR]
    saved, _, calls, asked = _continue(
        mod, plan, [first, [GALLERY]], sources={"Museum of Applied Arts": shut},
        maps={"Nowhere Museum": None,
              "Evening Museum": {"name": "Evening Museum", "open_hours": "Mo-Su 17:00-22:00"},
              # Live: the map still lists hours for a museum closed since 2017.
              "Museum of Applied Arts": {"name": "Museum of Applied Arts", "open_hours": TU_SU}})
    assert _day5(saved)[1] == GALLERY and calls == ["suggest", "suggest"]
    refused = asked[1]["refused"]
    assert refused["Nowhere Museum"] == "not confirmed on the map"
    assert refused["Evening Museum"] == "not open in that slot"
    assert refused["Museum of Applied Arts"].startswith("reported closed")
    assert refused["Memento Park"].startswith("labelled as another place")
    assert refused[TERROR] == f"already on day 3 ({TERROR})"


def test_when_nothing_holds_up_the_stop_stays_and_stays_reported(patched_agent):
    """Never a different repeat: the traveller is told about the one that is really there."""
    mod = patched_agent.module
    plan = _saved(_budapest(), REPEAT)
    saved, response, calls, _ = _continue(mod, plan, [[TERROR, NATIONAL]])
    assert _day5(saved)[1] == FINE_ARTS
    assert saved["open_issues"] == [REPEAT] and REPEAT in response
    assert calls.count("rewrite") == 1                  # the full repair still gets its try


def test_a_rewrite_that_brings_in_a_repeat_is_corrected(patched_agent):
    """Something else is outstanding, so the plan is rewritten — with House of Terror twice."""
    mod = patched_agent.module
    plan = _saved(_budapest(day5="Memento Park"), "Day 6 feels empty.")
    saved, _, calls, _ = _continue(mod, plan, [[NATIONAL, GALLERY]],
                                   rewrite=_budapest(day5=TERROR))
    assert calls == ["rewrite", "suggest", "review"]
    assert _day5(saved)[1] == GALLERY and "open_issues" not in saved


def test_two_repeats_are_not_given_the_same_place(patched_agent):
    mod = patched_agent.module
    plan = _budapest()
    plan["days"][5]["items"] = [_stop("11:00", TERROR)]
    plan = _saved(plan, *mod._duplicate_stops(plan, WEEK))
    saved, _, _, _ = _continue(mod, plan, [[GALLERY, "Memento Park"]])
    assert _day5(saved)[1] == GALLERY
    assert [i["venue"] for i in saved["days"][5]["items"]] == ["Memento Park"]
    assert mod._duplicate_stops(saved, WEEK) == []


def test_a_first_plan_is_delivered_without_the_repeat(patched_agent):
    """The initial reply had it too: each draft is corrected before the review sees it."""
    mod = patched_agent.module
    suggestions = {"slots": [{"slot": 1, "options": [_option(TERROR), _option(GALLERY)]}]}
    out, prompts, looked_up = _run(
        mod, WEEK, critic=lambda n, p: PASS,
        planner=lambda n, p: suggestions if '"slots"' in p else _done(_budapest()))
    saved = out["state"]["plan"]
    assert _day5(saved)[1] == GALLERY and "repeats" not in out["response"]
    assert "repeats" not in prompts["critic"][0]
    assert {"query": GALLERY, "near": "Budapest"} in looked_up


def test_the_repair_is_told_the_hours_are_not_a_list_of_replacements(patched_agent):
    """The cause: the only museums it was shown were the ones already in the plan."""
    mod = patched_agent.module
    seen = []
    with patch.object(mod, "_chat_json", lambda m, **k: (seen.append(m[-1]["content"]),
                                                         _done(_budapest()))[1]):
        mod._plan(WEEK, [], draft=_budapest(), feedback={
            "issues": [REPEAT], "fixes": [],
            "opening_hours": mod._hours_for_fix(_budapest(), WEEK, HOURS)})
    assert "a place the plan has on no day" in seen[0]


@pytest.mark.parametrize("a, b, same", [
    ("House of Terror", TERROR, True), ("Széchenyi Baths", "Széchenyi Thermal Bath", True),
    ("Museum of Fine Arts, Budapest", FINE_ARTS, True),
    (GALLERY, NATIONAL, False), (f"{GALLERY}, Budapest", NATIONAL, False),
    ("Dohány Street", "Dohány Street Synagogue", False), ("Gellért Baths", "Gellért Hill", False),
    ("Buda Castle", "Buda Castle Labyrinth", False),
    ("St. Stephen's Basilica", "St. Stephen's Basilica Christmas Market", False)])
def test_one_place_under_two_names_and_two_places_with_like_names(a, b, same):
    towns = places.town_words("Budapest")
    assert places.same_stop(a, b, towns) is same and places.same_stop(b, a, towns) is same


def test_a_note_about_a_stop_a_rewrite_took_away_is_not_shown(patched_agent):
    mod = patched_agent.module
    notes = [f"Day 5: {GALLERY} replaces {FINE_ARTS}, which is already on day 2.",
             "Day 6: Memento Park replaces House of Terror, which is already on day 3.",
             f"{TERROR} is on day 3 only: it is closed on day 4 (Mon 20 Dec).",
             "Taxis are scarce on 24 December."]
    assert mod._current_notes(notes, _budapest(day5=GALLERY)) == [notes[0], notes[2], notes[3]]


# --- The early check-in question is about the check-in itself ---------------------------------
@pytest.mark.parametrize("name", [
    "Free time before check-in", "Luggage drop and free time before check-in",      # live
    "Luggage drop or relaxed exploration before check-in",                          # live
    "Free time before hotel check-in", "Relax until the hotel's 15:00 check-in",
    "Luggage drop (check-in from 15:00)", "Luggage drop, check-in later",
    "Luggage drop, no check-in yet", "Lunch while waiting for check-in",
    "Airport check-in", "Check-in for the flight home"])
def test_something_timed_around_the_check_in_is_not_the_check_in(name):
    plan = _plan(_d(1, _item("13:30", name, 60, "Budapest"),
                    _item("15:15", "Check-in at hotel", 15, "Budapest")))
    assert audit.check_checkin(plan, WEEK) == []


@pytest.mark.parametrize("name", [
    "Check-in at hotel", "Check-in and rest at accommodation", "Early check-in at hotel",
    "Luggage drop and check-in", "Checking into the hotel", "Airport transfer and check-in",
    "Luggage drop before check-in, then check in", "Return to hotel for check-in"])
def test_a_check_in_planned_for_the_morning_is_still_questioned(name):
    plan = _plan(_d(1, _item("10:00", name, 30, "Budapest")))
    [question] = audit.check_checkin(plan, WEEK)
    assert question.startswith(f"Day 1: '{name}' at 10:00 assumes an early check-in.")
    assert audit.check_checkin(plan, dict(WEEK, details=["Early check-in arranged"])) == []


def test_continue_drops_the_false_alarm_it_had_saved(patched_agent):
    """The plan as it was after the second "continue", warnings included."""
    mod = patched_agent.module
    name = "Luggage drop and free time before check-in"
    repeat = REPEAT.replace(FINE_ARTS, NATIONAL).replace("from day 2", "from day 1")
    plan = _saved(_budapest(day5=NATIONAL, before_check_in=name), repeat, FALSE_ALARM)
    saved, response, calls, _ = _continue(mod, plan, [[GALLERY]])
    assert "open_issues" not in saved and "early check-in" not in response
    assert saved["days"][0] == plan["days"][0] and calls == ["suggest"]   # nothing renamed
    # With only the false alarm outstanding there is nothing to do at all.
    plan = _saved(_budapest(day5=GALLERY, before_check_in=name), FALSE_ALARM)
    saved, _, calls, _ = _continue(mod, plan, [[]])
    assert calls == [] and "open_issues" not in saved and saved["days"] == plan["days"]


def test_the_false_alarm_does_not_come_back_through_the_review_or_an_edit(patched_agent):
    mod = patched_agent.module
    critic = {"verdict": "FAIL", "be_aware": [], "fixes": [], "must_fix": [
        "Day 1: free time before check-in at 13:30 implies an early check-in."]}
    with patch.object(mod, "_chat_json", lambda *a, **k: copy.deepcopy(critic)):
        assert mod._reflect(WEEK, _budapest(day5=GALLERY), [], run_id="t")["verdict"] == "PASS"
    old = _saved(_budapest(day5=GALLERY), FALSE_ALARM, "Day 3 feels rushed.")
    edited, _ = mod._apply_patch(old, {"days": [_d(6, _stop("11:00", "Memento Park"))]})
    assert mod._reverify_open_issues(old, edited, WEEK)["open_issues"] == ["Day 3 feels rushed."]


def test_a_real_early_check_in_is_reported_from_the_first_reply_on(patched_agent):
    """It was dropped from the first reply and only surfaced on "continue"."""
    mod = patched_agent.module
    plan = _budapest(day5=GALLERY)
    plan["days"][0]["items"][0]["name"] = "Check-in at hotel"
    [question] = audit.check_checkin(plan, WEEK)
    critic = {"verdict": "FAIL", "must_fix": [question], "be_aware": [], "fixes": []}
    out, _, _ = _run(mod, WEEK, planner=lambda n, p: _done(plan),
                     critic=lambda n, p: copy.deepcopy(critic))
    assert question in out["state"]["plan"]["open_issues"] and question in out["response"]
    # And "continue" still sends it to the repair.
    fixed = _budapest(day5=GALLERY)
    saved, _, calls, _ = _continue(mod, _saved(plan, question), [[]], rewrite=fixed)
    assert calls[0] == "rewrite" and "open_issues" not in saved


# --- The whole sequence, through the entry point ------------------------------------------------
def test_continue_twice_fixes_the_repeat_then_changes_nothing(patched_agent, scripted_chat):
    """Live, with nothing left to fix, the second "continue" went to the plan editor, which
    made up a change: day 5 became a trip to Szentendre."""
    mod = patched_agent.module
    plan = _saved(_budapest(), REPEAT, FALSE_ALARM)
    intake = {"profile": WEEK, "confirmed": True, "question": "", "intent": "revise"}
    modules = []

    def chat(messages, **kw):
        system = messages[0]["content"]
        if '"slots"' in system:
            return json.dumps({"slots": [{"slot": 1, "options": [_option(TERROR),
                                                                 _option(GALLERY)]}]})
        modules.append("editor" if "Plan Editor" in system else "other")
        return scripted_chat(intake=intake)(messages, **kw)
    patched_agent.install(chat)
    hit = {"ok": True, "status": "match", "near": "Budapest", "query": GALLERY,
           "place": {"name": GALLERY, "lat": 47.5, "lon": 19.04, "open_hours": TU_SU}}
    with patch.object(mod, "run_tool", lambda *a: hit), \
         patch.object(mod, "venue_status_sources", lambda *a: []):
        first = mod.run_agent("User: continue", state={"profile": WEEK, "plan": plan})
        second = mod.run_agent("User: continue", state=first["state"])
    assert first["branch"] == second["branch"] == "resume"
    assert _day5(first["state"]["plan"])[1] == GALLERY
    assert "open_issues" not in first["state"]["plan"]
    assert second["state"]["plan"]["days"] == first["state"]["plan"]["days"]
    assert mod.NOTHING_OUTSTANDING in second["response"] and GALLERY in second["response"]
    assert "editor" not in modules
