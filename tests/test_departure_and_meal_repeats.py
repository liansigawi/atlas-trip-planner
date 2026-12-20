"""The airport transfer three hours ahead, and one place to eat on two days, on a copy of the
saved Budapest itinerary (fixtures/budapest_lodging_edit.json).

Live, day 7 had breakfast at the lodging until 08:15 and the transfer at 09:00 for the 14:00
flight, arriving at 09:45, while the transfer's note said "arrive 3 hours before flight". The
departure step held the transfer to 90 minutes after the item before it; and the note was the
planner's, never rewritten when code moved the transfer.

The same itinerary had lunch at the Great Market Hall on day 2 and "Lunch at Central Market
Hall" on day 5 — the same hall — and nothing checked meals for repeats.
"""
import copy
import json
import os
from unittest.mock import patch

from test_day_and_place_checks import PASS, _done, _run
from test_one_place_two_names import CENTRAL, HALL, QUESTION, SAME, TITLES

from agent import agent as A
from agent import audit, schemas

with open(os.path.join(os.path.dirname(__file__), "fixtures", "budapest_lodging_edit.json"),
          encoding="utf-8") as _f:
    FIXTURE = json.load(_f)
PROFILE = FIXTURE["profile"]
ARRIVE = "Arrive by 11:00, 3 h before the 14:00 international flight."
EDIT = "Please schedule the Christmas markets at 16:30 or later and lunches at 13:00 or later."
MARK = "Agent: [delivered an itinerary — the current plan is supplied separately]"
RULES = [{"what": "lunch", "not_before": "13:00", "not_after": "", "preferred": False},
         {"what": "Christmas market", "not_before": "16:30", "not_after": "", "preferred": False}]


def _copy():
    """A copy of the saved itinerary: the saved one is never touched."""
    return copy.deepcopy(FIXTURE["plan"])


def _item(time_, minutes, name, venue="Budapest", note=""):
    return {"time": time_, "name": name, "venue": venue, "venue_from": "",
            "duration_min": minutes, "cost_eur": 0, "note": note}


def _rows(day):
    return [(i["time"], i["duration_min"], i["name"]) for i in day["items"]]


# --- The airport transfer ---------------------------------------------------------------------
def test_the_saved_day_7_arrives_three_hours_before_the_flight_and_says_so():
    plan, arrival = audit.fit_departure(_copy(), PROFILE)
    assert audit._hhmm(arrival) == "11:00"
    assert _rows(plan["days"][6]) == [
        (("07:30", 45, "Breakfast at lodging or nearby café")), ("08:15", 120, "Free time"),
        ("10:15", 45, "Transfer from lodging to Budapest Airport")]
    notes = []
    A._sync_departure(plan, PROFILE, notes)
    assert plan["days"][6]["items"][-1]["note"] == f"Public transport ticket ~€1.25. {ARRIVE}"


def test_an_edit_lays_out_the_departure_and_shows_the_arrival_it_has(patched_agent, monkeypatch):
    """The edit itself changes nothing (every lunch and market already fits); day 7 is laid
    out back from the flight, day 5's second lunch at the hall goes elsewhere, and day 1's
    free time no longer sits on the luggage drop."""
    plan = _copy()
    mod = patched_agent.module

    def chat(messages, **kw):
        if "Conversational Intake" in messages[0]["content"]:
            return json.dumps({"profile": PROFILE, "confirmed": True, "question": "",
                               "intent": "revise"})
        return json.dumps({"thought": "fits", "rules": RULES, "only_times": True, "days": [],
                           "summary": "", "tips": [], "unresolved": []})
    patched_agent.install(chat)
    monkeypatch.setattr(mod, "geocode_place", lambda name: {
        "lat": 47.49835, "lon": 19.04045, "name": "Budapest", "timezone": "Europe/Budapest"})
    out = mod.run_agent(f"User: {PROFILE['request']}\n{MARK}\nUser: {EDIT}",
                        state={"profile": PROFILE, "plan": plan})
    after = out["state"]["plan"]
    assert plan == FIXTURE["plan"]                      # the copy given in, untouched
    assert _rows(after["days"][6])[1:] == [("08:15", 120, "Free time"),
                                           ("10:15", 45, "Transfer from lodging to Budapest Airport")]
    assert after["days"][6]["items"][-1]["note"].endswith(ARRIVE)
    assert ARRIVE in out["response"] and "arrive 3 hours before flight" not in out["response"]
    # Day 1 too: its free time, made at 10:00 over the luggage drop, now starts at 10:15.
    assert "**Updated days 1, 5 and 7.**" in out["response"]
    assert ("10:15", 165, "Free time") in _rows(after["days"][0])
    assert ("Day 5: Lunch at Central Market Hall would have been Great Market Hall again, as on "
            "day 2; it is now lunch near Széchenyi Thermal Bath.") in out["response"]


def test_when_three_hours_cannot_be_met_the_note_says_what_it_is():
    """A morning too full to leave earlier: the transfer arrives at 11:30, two and a half
    hours ahead, and that is what the note and the "leave for" line say."""
    plan = schemas.validate_draft_plan({"days": [{"day": 7, "items": [
        _item("08:00", 150, "Visit Buda Castle", "Buda Castle"),
        _item("10:45", 45, "Transfer to Budapest Airport", "Budapest Airport",
              "Taxi, arrive 3 hours before flight.")]}]})
    notes = [("Day 7: leave for Budapest Airport at 10:15 (about 45 min) to arrive by 11:00, "
              "3 h before the 14:00 international flight.")]
    A._sync_departure(plan, PROFILE, notes)
    assert plan["days"][0]["items"][-1]["note"] == (
        "Taxi. Arrive by 11:30, 2 h 30 min before the 14:00 international flight.")
    assert notes == [("Day 7: leave for Budapest Airport at 10:45 (about 45 min) to arrive by "
                      "11:30, 2 h 30 min before the 14:00 international flight.")]


def test_only_what_the_note_claimed_about_the_arrival_is_replaced():
    words = "Arrive by 11:00, 3 h before the 14:00 international flight"
    for note, kept in (
            ("Public transport ticket ~€1.25, arrive 3 hours before flight.",
             "Public transport ticket ~€1.25."),
            ("Taxi or airport shuttle, allow 3 hours before flight.", "Taxi or airport shuttle."),
            ("Taxi to catch 14:00 international flight, arrive by 11:00.",
             "Taxi to catch 14:00 international flight."),
            ("Shuttle to airport for international flight; arrive by 11:00",
             "Shuttle to airport for international flight."),
            ("Taxi to the airport. Allow 2-3 hours before departure for check-in.",
             "Taxi to the airport."),
            ("Book a taxi the night before.", "Book a taxi the night before."),
            ("", "")):
        assert A._with_arrival(note, words) == f"{kept} {words}.".strip()
    # Shown again, it says the same: the sentence it added is replaced, not repeated.
    once = A._with_arrival("Taxi, arrive 3 hours before flight.", words)
    assert A._with_arrival(once, words) == once


# --- One place to eat on two days -------------------------------------------------------------
def test_the_saved_plan_has_lunch_at_the_great_market_hall_once():
    plan = _copy()
    assert A._meal_repeat_defects(plan, PROFILE) == [
        ("Day 5: 'Lunch at Central Market Hall' is at Great Market Hall again, after day 2 — "
         "choose another place to eat here.")]
    notes = []
    fixed = A._reject_repeated_meals(plan, PROFILE, notes)
    assert fixed["days"][1] == plan["days"][1]                       # day 2 keeps it
    lunch = fixed["days"][4]["items"][2]
    assert (lunch["time"], lunch["name"], lunch["venue"]) == (
        "14:00", "Lunch near Széchenyi Thermal Bath", "Széchenyi Thermal Bath")
    assert lunch["note"] == "Somewhere near Széchenyi Thermal Bath: Great Market Hall is already on day 2."
    assert A._meal_repeat_defects(fixed, PROFILE) == []
    assert plan == FIXTURE["plan"]                                   # the copy, untouched


def _two_lunches(day2, day5, label2=None, label5=None, names=None):
    def day(n, venue, label, stop):
        return {"day": n, "town": "Budapest", "items": [
            _item("10:00", 120, f"Visit {stop}", stop),
            _item("13:00", 60, label or f"Lunch at {venue}", venue)]}
    return schemas.validate_draft_plan({
        "days": [day(2, day2, label2, "Hungarian National Museum"),
                 day(5, day5, label5, "Széchenyi Thermal Bath")],
        "local_names": names or {}})


def test_the_hall_under_its_other_name_is_the_same_hall():
    # Its label names the other: venue "Central Market Hall", "Lunch at Great Market Hall".
    plan = _two_lunches(HALL, CENTRAL, label5=f"Lunch at {HALL}")
    assert [d[0]["day"] for d in A._repeated_meals(plan, PROFILE)] == [5]
    # One local name for both.
    plan = _two_lunches(HALL, CENTRAL, names={HALL: "Nagyvásárcsarnok",
                                              CENTRAL: "Nagyvásárcsarnok"})
    assert [d[0]["day"] for d in A._repeated_meals(plan, PROFILE)] == [5]
    # Two local names, as the reviewer gave them live: the web is asked, and says they are one.
    plan = _two_lunches(HALL, CENTRAL, names=dict(TITLES))
    assert A._repeated_meals(plan, PROFILE) == []
    asked = []

    def tool(name, i):
        asked.append(i["query"])
        return ({"ok": True, "answer": SAME} if name == "search_tool"
                else {"status": "match", "place": {"name": i["query"], "lat": 47.487,
                                                   "lon": 19.058}})
    with patch.object(A, "run_tool", tool):
        one = A._confirm_same_places(plan, PROFILE, {}, set())
    assert QUESTION in asked and one[HALL] == one[CENTRAL]
    plan = {**plan, "local_names": {**plan["local_names"], **one}}
    assert [d[0]["day"] for d in A._repeated_meals(plan, PROFILE)] == [5]
    # And the reviewer is asked for the local names of places to eat, not only of stops.
    assert HALL in A._stops_to_name(plan, PROFILE)


def test_a_return_they_asked_for_is_kept():
    plan = _two_lunches(HALL, HALL)
    asked = {**PROFILE, "request": PROFILE["request"] + "\nWe'd love lunch at the Great Market "
                                                       "Hall twice."}
    assert A._repeated_meals(plan, asked) == []
    # Asked in a later message, it counts too (every message the traveller wrote is read).
    words = A._with_words(PROFILE, f"User: {PROFILE['request']}\n{MARK}\nUser: Could we go "
                                   "back to the Great Market Hall for lunch on day 5?")
    assert A._repeated_meals(plan, words) == []
    # Mentioning it without asking to return is not asking.
    once = {**PROFILE, "request": PROFILE["request"] + "\nWe love the Great Market Hall."}
    assert [d[0]["day"] for d in A._repeated_meals(plan, once)] == [5]


def test_only_specific_places_to_eat_count():
    for generic in ("Hungarian restaurant", "Central Budapest", "Jewish Quarter", "Óbuda",
                    "Belváros-Lipótváros", "local bakery", "Vörösmarty Square"):
        assert A._repeated_meals(_two_lunches(generic, generic), PROFILE) == [], generic
    left_open = _two_lunches("Café Csiga", "Central Budapest",
                             label5="Cozy café visit at Café Csiga or similar")
    assert A._repeated_meals(left_open, PROFILE) == []
    # Named in the label though the venue is a district: "Cozy café visit at Café Csiga".
    named = _two_lunches("Jewish Quarter", "Central Budapest",
                         label2="Cozy café visit at Café Csiga",
                         label5="Cozy café visit at Café Csiga")
    assert A._meal_repeat_defects(named, PROFILE) == [
        ("Day 5: 'Cozy café visit at Café Csiga' is at Café Csiga again, after day 2 — "
         "choose another café here.")]


def test_a_meal_where_an_earlier_day_visits_is_a_repeat_and_the_same_day_is_not():
    plan = schemas.validate_draft_plan({"days": [
        {"day": 3, "town": "Budapest", "items": [_item("10:00", 90, f"Visit {HALL}", HALL),
                                                 _item("12:00", 60, f"Lunch at {HALL}", HALL)]},
        {"day": 5, "town": "Budapest", "items": [_item("13:00", 60, f"Lunch at {HALL}", HALL)]},
        {"day": 6, "town": "Szentendre", "items": [
            _item("13:00", 60, "Lunch at Great Market Hall", HALL)]}]})
    # Day 3's lunch is where day 3 already is; day 5's is a second day; day 6 is another town.
    assert [(d["day"], n) for d, _, (_, n) in A._repeated_meals(plan, PROFILE)] == [(5, 3)]


def test_a_plan_is_delivered_with_the_second_lunch_elsewhere(patched_agent):
    week = {"destination": "Budapest", "days": 3, "group": "couple", "budget": "mid-range"}
    days = [{"day": n, "title": f"Day {n}", "items": [
        _item("10:00", 90, f"Visit {stop}", stop),
        _item("12:30", 60, "Lunch at New York Café", "New York Café")]}
        for n, stop in ((1, "Buda Castle"), (2, "Hungarian National Museum"),
                        (3, "Széchenyi Thermal Bath"))]
    out, _, _ = _run(patched_agent.module, week,
                     planner=lambda n, p: _done({"days": days, "total_cost_eur": 0}),
                     critic=lambda n, p: PASS)
    lunches = [d["items"][1]["name"] for d in out["state"]["plan"]["days"]]
    assert lunches == ["Lunch at New York Café", "Lunch near Hungarian National Museum",
                       "Lunch near Széchenyi Thermal Bath"]
    assert "open_issues" not in out["state"]["plan"]
    assert "it is now lunch near Hungarian National Museum" in out["response"]


def test_free_time_made_before_the_overlap_check_is_cut_around_the_luggage_drop():
    """The saved day 1: free time at 10:00 over the 10:00-10:15 luggage drop, made before the
    check counted the luggage drop. A later edit, which reports only what it makes, left it."""
    plan = _copy()
    trimmed = A._trim_free_time(plan)
    assert _rows(trimmed["days"][0])[:4] == [
        ("09:00", 45, "Transfer from Budapest Airport to lodging"),
        ("10:00", 15, "Luggage drop at lodging"), ("10:15", 165, "Free time"),
        ("13:00", 60, "Lunch in Vörösmarty Square area")]
    assert not [d for d in audit.check_schedule(trimmed, PROFILE) if " runs to " in d]
    assert trimmed["days"][1:] == plan["days"][1:]
    # Cut in two around an activity in its middle; a scrap under half an hour is left out.
    day = {"days": [{"day": 1, "items": [_item("10:00", 240, "Free time"),
                                         _item("11:00", 60, "Coffee at Gerbeaud"),
                                         _item("13:40", 60, "Lunch")]}]}
    assert _rows(A._trim_free_time(day)["days"][0]) == [
        ("10:00", 60, "Free time"), ("11:00", 60, "Coffee at Gerbeaud"),
        ("12:00", 100, "Free time"), ("13:40", 60, "Lunch")]
