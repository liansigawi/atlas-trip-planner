"""Things done at the lodging, and days beyond the trip (fixtures/budapest_lodging_edit.json).

Live, after an edit, day 1 had free time at 10:00 on top of the 10:00-10:15 luggage drop at
the lodging, and day 7's transfer left at 09:00 for a 14:00 flight, after breakfast at the
lodging at 07:30. Both items name the lodging, and the schedule audit read every item that
names the lodging as the traveller going to bed: a night's stay, taking no time. So the gap
after the luggage drop was taken to start at 10:00, and the overlap check, reading it the
same way, saw nothing wrong; and the transfer was held to 90 minutes after a breakfast taken
to end at 07:30.

In another run the planner returned a seven-day trip as sixteen days, the last nine empty,
and the itinerary showed "Day 8" to "Day 16" with nothing under them.
"""
import copy
import json
import os

from test_day_and_place_checks import PASS, _day, _done, _plan, _run

from agent import agent as A
from agent import audit, schemas

with open(os.path.join(os.path.dirname(__file__), "fixtures", "budapest_lodging_edit.json"),
          encoding="utf-8") as _f:
    FIXTURE = json.load(_f)
PROFILE = FIXTURE["profile"]
WEEK = {"destination": "Budapest", "days": 7, "group": "couple", "budget": "mid-range"}


def _saved():
    return copy.deepcopy(FIXTURE["plan"])


def _item(time_, minutes, name, venue="Budapest"):
    return {"time": time_, "name": name, "venue": venue, "venue_from": "",
            "duration_min": minutes, "cost_eur": 0, "note": ""}


# --- Things done at the lodging take their time -----------------------------------------------
def test_what_is_done_at_the_lodging_takes_its_time_and_the_night_does_not():
    plan = _saved()
    drop, breakfast = plan["days"][0]["items"][1], plan["days"][6]["items"][0]
    assert drop["name"] == "Luggage drop at lodging" and audit._duration_of(drop) == 15
    assert breakfast["name"].startswith("Breakfast at lodging") and audit._duration_of(breakfast) == 45
    for night in (_item("22:00", 480, "Lodging overnight"), _item("21:30", 30, "Return to lodging"),
                  _item("23:00", 480, "Sleep at the hotel"), _item("20:30", 600, "Hotel")):
        assert audit.is_overnight(night), night["name"]


def test_the_overlap_check_sees_free_time_on_top_of_the_luggage_drop():
    assert audit.check_schedule(_saved(), PROFILE)[:1] == [
        "Day 1: 'Luggage drop at lodging' runs to 10:15 but 'Free time' starts at 10:00."]


def test_free_time_made_for_a_gap_starts_after_the_luggage_drop():
    """Day 1 before the edit had lunch at 12:00; the edit moved it to 13:00, and the gap it
    left is given over to free time — from 10:15, when the luggage drop ends."""
    edited = _saved()
    day1 = [i for i in edited["days"][0]["items"] if i["name"] != "Free time"]
    edited["days"][0]["items"] = day1
    before = copy.deepcopy(edited)
    before["days"][0]["items"][2] = dict(day1[2], time="12:00")
    filled = A._fill_gaps(before, edited, PROFILE)["days"][0]["items"]
    assert [(i["time"], i["duration_min"], i["name"]) for i in filled][:4] == [
        ("09:00", 45, "Transfer from Budapest Airport to lodging"),
        ("10:00", 15, "Luggage drop at lodging"), ("10:15", 165, "Free time"),
        ("13:00", 60, "Lunch in Vörösmarty Square area")]
    assert not [d for d in audit.check_schedule({"days": [{"day": 1, "items": filled}]})
                if " runs to " in d]


def test_free_time_the_filler_makes_must_pass_the_overlap_check():
    """However a gap is measured, a block of free time that would overlap something is not
    put in. Here a coffee is listed inside a three-hour castle visit: measured from the end of
    the coffee, the gap before lunch would be filled from 09:45, over the rest of the visit."""
    day = [_item("09:00", 180, "Visit Buda Castle"), _item("09:30", 15, "Coffee at the castle"),
           _item("13:00", 60, "Lunch")]
    before = schemas.validate_draft_plan({"days": [{"day": 1, "items": day[:1] + day[2:]}]})
    edited = schemas.validate_draft_plan({"days": [{"day": 1, "items": copy.deepcopy(day)}]})
    filled = A._fill_gaps(before, edited, {})["days"][0]["items"]
    assert [i["name"] for i in filled] == ["Visit Buda Castle", "Coffee at the castle", "Lunch"]
    assert not [d for d in audit.check_schedule({"days": [{"day": 1, "items": filled}]})
                if "'Free time'" in d]


def test_the_airport_transfer_waits_for_breakfast_at_the_lodging_to_end():
    """Breakfast at the lodging 07:30-08:15: the transfer no longer leaves at 09:00, 90
    minutes after a breakfast taken to end at 07:30, arriving 4 h 15 min early. After
    08:15 there is free time, and it leaves at 10:15 to arrive three hours ahead."""
    plan = _saved()
    laid, arrival = audit.fit_departure(plan, PROFILE)
    assert [(i["time"], i["duration_min"], i["name"][:20]) for i in laid["days"][6]["items"]] == [
        ("07:30", 45, "Breakfast at lodging"), ("08:15", 120, "Free time"),
        ("10:15", 45, "Transfer from lodgin")]
    assert audit._hhmm(arrival) == "11:00"


# --- Days beyond the trip -------------------------------------------------------------------
def test_empty_days_after_the_last_day_asked_for_are_taken_out(patched_agent):
    week = _plan(*[_day(n, f"Stop {n}") for n in range(1, 8)])
    week["days"] += [{"day": n, "title": "", "items": []} for n in range(8, 17)]
    out, _, _ = _run(patched_agent.module, WEEK, planner=lambda n, p: _done(week),
                     critic=lambda n, p: PASS)
    plan = out["state"]["plan"]
    assert [d["day"] for d in plan["days"]] == list(range(1, 8))
    assert "partial" not in plan
    assert "## Day 7" in out["response"] and "Day 8" not in out["response"]


def test_an_empty_day_within_the_trip_is_still_flagged(patched_agent):
    week = _plan(*[_day(n, f"Stop {n}") if n != 3 else {"day": 3, "title": "", "items": []}
                   for n in range(1, 8)])
    week["days"] += [{"day": n, "title": "", "items": []} for n in range(8, 17)]
    out, _, _ = _run(patched_agent.module, WEEK, planner=lambda n, p: _done(week),
                     critic=lambda n, p: PASS)
    plan = out["state"]["plan"]
    assert [d["day"] for d in plan["days"]] == list(range(1, 8))   # day 3 kept, 8-16 gone
    assert plan["partial"] is True and plan["missing_days"] == [3]
    assert any(i.startswith("Day 3: missing") for i in plan["open_issues"])
    assert "**Partial itinerary — day 3 is missing.**" in out["response"]


def test_a_day_beyond_the_trip_that_has_activities_is_kept_and_reported():
    plan = _plan(*[_day(n, f"Stop {n}") for n in range(1, 9)])
    assert A._drop_extra_days(plan, WEEK) == [] and len(plan["days"]) == 8
    assert "Day 8: outside the 7-day trip." in audit.check_days(plan, WEEK)
