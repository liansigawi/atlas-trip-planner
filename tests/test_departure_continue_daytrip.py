"""Three faults from the December reruns.

1. The airport taxi arrived at 13:00 for a 14:00 flight. Sent back to fix it, the planner
   moved it by minutes, not to the two hours the plan asks for.
2. A "continue" replaced a museum's closing day with three stops in Szentendre and saved
   them unchecked: the open-air museum went onto a Monday with its hours never looked at.
3. That same repair turned day 4 into the Szentendre trip, and the optional suggestion
   below the plan still offered Szentendre "instead of day 4".
"""
import json
import time
from unittest.mock import patch

from test_day_and_place_checks import PASS, _day, _done, _plan, _run

from agent import audit
from agent.schemas import validate_draft_plan

AIRPORT = "Budapest Airport"
WEEK = {"destination": "Budapest", "days": 7, "group": "couple", "budget": "mid-range",
        "when": "December 17-23, 2027"}          # day 4 is Monday 20 December
# The two-hour rule, as for a domestic flight: these tests are about laying the day out
# backward. The international rule (3 h, at least 2 h 30 min) has tests of its own.
FLIGHT = dict(WEEK, end_point=AIRPORT, end_time="December 23 2:00 p.m.", end_flight="domestic")
NO_MATCH = {"ok": True, "status": "no_match", "near": "Szentendre", "place": None}
SZENTENDRE = {"town": "Szentendre", "instead_of_day": 4,
              "stops": ["Szentendre Main Square", "Hungarian Open Air Museum"],
              "note": "A riverside old town; 40 min by HÉV suburban train (~€3)."}


def _item(time_, name, minutes, venue="", cost=0, **extra):
    return {"time": time_, "name": name, "venue": venue or name, "venue_from": "",
            "duration_min": minutes, "cost_eur": cost, "note": "x", **extra}


def _last_day(*items, n=7):
    return {"day": n, "title": "Departure", "items": list(items)}


def _times(day):
    return [(i["time"], i["duration_min"]) for i in day["items"]]


# --- 1. The last day, laid out back from the flight ---------------------------------------
DECEMBER_LAST_DAY = _last_day(                         # as the live run planned it
    _item("09:00", "Breakfast near hotel", 60, "District V", 12),
    _item("10:00", "Last minute shopping or stroll", 90, "Váci Street", 0),
    _item("11:30", "Transfer to Budapest Airport", 90, AIRPORT, 30))


def _week_ending(last):
    return _plan(*[_day(n, "Great Market Hall") for n in range(1, 7)], last)


def test_the_last_day_is_laid_out_back_from_the_flight():
    plan = _week_ending(DECEMBER_LAST_DAY)
    assert "Only 60 min between the last activity and the 14:00 departure — too tight." \
        in audit.check_schedule(plan, FLIGHT)
    fitted, arrival = audit.fit_departure(plan, FLIGHT)
    assert arrival == 12 * 60                                   # 14:00 less two hours
    # 240 minutes do not fit 09:00-12:00, even shortened; the day starts at 08:00 instead.
    assert _times(fitted["days"][-1]) == [("08:00", 60), ("09:00", 90), ("10:30", 90)]
    assert not [d for d in audit.check_schedule(fitted, FLIGHT) if "departure" in d]
    assert fitted["days"][:-1] == plan["days"][:-1]             # only the last day moves


def test_only_what_overlaps_is_moved():
    last = _last_day(_item("09:30", "Museum", 90),             # ends 11:00: left alone
                     _item("12:00", "Taxi to the airport", 60, AIRPORT, 30))
    fitted, arrival = audit.fit_departure(_week_ending(last), FLIGHT)
    assert arrival == 12 * 60
    assert _times(fitted["days"][-1]) == [("09:30", 90), ("11:00", 60)]


def test_stops_are_shortened_before_the_day_starts_before_eight():
    last = _last_day(_item("08:00", "Breakfast", 60, "District V"),
                     _item("09:00", "Museum", 120),
                     _item("11:00", "Taxi to the airport", 60, AIRPORT, 30))
    profile = dict(FLIGHT, end_time="December 23 1:00 p.m.")   # must arrive by 11:00
    fitted, arrival = audit.fit_departure(_week_ending(last), profile)
    assert arrival == 11 * 60
    assert _times(fitted["days"][-1]) == [("08:00", 40), ("08:40", 80), ("10:00", 60)]


def test_stops_are_shortened_before_the_day_is_made_to_start_earlier():
    """Day 7 as the live planner wrote it: every item had a venue_from, the market visit and
    breakfast included. Only the transfer is a journey; the others may be shortened, so the
    day keeps its 09:00 start rather than moving to 08:45."""
    last = _last_day(
        _item("09:00", "Visit Christmas Market at Erzsébet Square", 90, "Erzsébet Square",
              venue_from="Budapest"),
        _item("10:30", "Coffee and light breakfast at nearby café", 60, "Erzsébet Square", 6,
              venue_from="Erzsébet Square"),
        _item("12:00", "Transfer from hotel to Budapest Airport", 45, AIRPORT, 15,
              venue_from="Budapest"))
    fitted, arrival = audit.fit_departure(_week_ending(last), FLIGHT)
    assert arrival == 12 * 60
    assert _times(fitted["days"][-1]) == [("09:00", 60), ("10:30", 40), ("11:15", 45)]


def test_an_empty_day_after_the_last_does_not_hide_the_departure():
    """Live, a 7-day draft ended with an empty day 8; the departure check read day 8."""
    plan = _week_ending(DECEMBER_LAST_DAY)
    plan["days"].append({"day": 8, "title": "", "items": []})
    assert "Only 60 min between the last activity and the 14:00 departure — too tight." \
        in audit.check_schedule(plan, FLIGHT)
    fitted, arrival = audit.fit_departure(plan, FLIGHT)
    assert arrival == 12 * 60 and fitted["days"][6]["items"][-1]["time"] == "10:30"
    assert fitted["days"][7] == plan["days"][7]


def test_a_day_that_cannot_fit_is_left_alone_and_still_reported():
    last = _last_day(_item("08:00", "Breakfast", 60, "District V"),
                     _item("09:00", "Taxi to the airport", 60, AIRPORT, 30))
    profile = dict(FLIGHT, end_time="December 23 11:00")       # would need a 07:20 start
    plan = _week_ending(last)
    assert audit.fit_departure(plan, profile) == (plan, None)
    assert ("Only 60 min between the last activity and the 11:00 departure — too tight."
            in audit.check_schedule(plan, profile))
    # A "Flight home, 14:00" item is not part of the day and is never moved.
    flight = _last_day(*DECEMBER_LAST_DAY["items"], _item("14:00", "Flight home", 120, AIRPORT))
    assert audit.fit_departure(_week_ending(flight), FLIGHT)[1] is None


def test_the_planning_run_reaches_the_airport_two_hours_before_the_flight(patched_agent):
    mod = patched_agent.module
    plan = _week_ending(DECEMBER_LAST_DAY)
    out, _, _ = _run(mod, FLIGHT, planner=lambda n, p: _done(plan), critic=lambda n, p: PASS)
    last = out["state"]["plan"]["days"][-1]
    assert last["items"][-1]["time"] == "10:30"                 # 10:30 + 90 min = 12:00
    assert "too tight" not in out["response"]
    assert ("Day 7: leave for Budapest Airport at 10:30 (about 90 min) to arrive by 12:00, "
            "2 h before the 14:00 domestic flight.") in out["response"]


def test_when_the_day_cannot_fit_the_warning_stays(patched_agent):
    mod = patched_agent.module
    profile = dict(FLIGHT, end_time="December 23 11:00")
    plan = _week_ending(_last_day(_item("08:00", "Breakfast", 60, "District V"),
                                  _item("09:00", "Taxi to the airport", 60, AIRPORT, 30)))
    out, _, _ = _run(mod, profile, planner=lambda n, p: _done(plan),
                     critic=lambda n, p: PASS)
    warning = "Only 60 min between the last activity and the 11:00 departure — too tight."
    assert warning in out["state"]["plan"]["open_issues"] and warning in out["response"]


# --- 2 and 3. "Continue" checks the stops it adds; the trip it schedules is not offered ---
HOT = "Tu-Su 10:00-18:00"
SKANZEN = "Tu-Su 09:00-17:00"
MONDAY_DEFECT = ("Day 4: on Monday, 'House of Terror' is scheduled but House of Terror is "
                 f"closed on Mondays ({HOT}).")
SKANZEN_DEFECT = ("Day 4: on Monday, 'Hungarian Open Air Museum' is scheduled but Hungarian "
                  f"Open Air Museum is closed on Mondays ({SKANZEN}).")


def _saved_week():
    """The plan as saved: House of Terror on Monday, one stop already marked unconfirmed,
    and Szentendre suggested for day 4."""
    days = {n: _day(n, "Great Market Hall") for n in range(1, 8)}
    days[2] = _day(2, "Fény Street Market")
    days[2]["items"][0]["unconfirmed"] = True
    days[4] = _day(4, "Vajdahunyad Castle", "House of Terror")
    return validate_draft_plan({**_plan(*[days[n] for n in range(1, 8)]),
                                "opening_hours": {"House of Terror": HOT},
                                "open_issues": [MONDAY_DEFECT], "day_trip": SZENTENDRE})


def _szentendre_day():
    """What the fix wrote, live: day 4 became the suggested trip."""
    return {"day": 4, "title": "Day trip to Szentendre", "items": [
        _item("09:30", "Suburban train to Szentendre", 40, "Szentendre", 3),
        _item("10:30", "Szentendre Main Square", 90),
        _item("12:00", "Hungarian Open Air Museum", 120, cost=10),
        _item("16:00", "Train back to Budapest", 40, "Budapest", 3)]}


def _continue(mod, plan, fixed_days, profile=WEEK, maps=None, sources=None, critic=PASS):
    fixed = {**plan, "days": fixed_days}
    fixed.pop("day_trip", None)              # the fix rewrote the plan without the suggestion
    looked_up, searched, prompts = [], [], []

    def fake_json(msgs, **kw):
        prompts.append(msgs[-1]["content"])
        if "Reflection Layer" in msgs[0]["content"]:
            return critic
        return _done(fixed)

    def fake_tool(tool, tool_input):
        if tool == "search_tool":
            return {"ok": True}
        looked_up.append((tool_input["query"], tool_input["near"]))
        default = {"ok": True, "status": "match", "query": tool_input["query"],
                   "near": tool_input["near"],
                   "place": {"name": tool_input["query"], "lat": 47.67, "lon": 19.07,
                             "open_hours": None}}
        return (maps or {}).get(tool_input["query"], default)

    with patch.object(mod, "_chat_json", fake_json), \
         patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "venue_status_sources",
                      lambda venue, town="": (searched.append(venue),
                                              (sources or {}).get(venue, []))[1]), \
         patch.object(mod, "places_at", lambda *a, **k: []), \
         patch.object(mod, "_prices_for", lambda *a: None), \
         patch.object(mod, "_safe_geocode", lambda x: None):
        saved, response = mod._resume_fix(profile, plan, list(plan["open_issues"]), [], "t",
                                          time.monotonic() + 300)
    return saved, response, looked_up, searched, prompts


SKANZEN_MAPS = {
    "Hungarian Open Air Museum": {
        "ok": True, "status": "match", "query": "Hungarian Open Air Museum",
        "near": "Szentendre",
        "place": {"name": "Hungarian Open Air Museum", "lat": 47.68, "lon": 19.05,
                  "open_hours": SKANZEN}},
    "Szentendre Main Square": dict(NO_MATCH, query="Szentendre Main Square")}


def test_continue_checks_the_stops_its_fix_added_before_saving(patched_agent):
    mod = patched_agent.module
    plan = _saved_week()
    days = [d for d in plan["days"] if d["day"] != 4] + [_szentendre_day()]
    days.sort(key=lambda d: d["day"])
    saved, response, looked_up, searched, _ = _continue(
        mod, plan, days, maps=SKANZEN_MAPS,
        sources={"Szentendre Main Square": [{"url": "https://example.org/sq", "title": "Sq",
                                             "content": "Szentendre Main Square is the "
                                                        "heart of the old town."}]})

    # Only the new stops were looked up, around the day's own town.
    # (Great Market Hall only for where it is: there is another market in the plan.)
    assert sorted(x for x in looked_up if x[0] != "Great Market Hall") == [
                                 ("Hungarian Open Air Museum", "Szentendre"),
                                 ("Szentendre Main Square", "Szentendre")]
    # Web sources only for the new stop no lookup confirmed; Fény was judged when planned.
    assert searched == ["Szentendre Main Square"]

    # Its hours were found and checked against the day it is on.
    assert saved["opening_hours"]["Hungarian Open Air Museum"] == SKANZEN
    assert SKANZEN_DEFECT in saved["open_issues"] and SKANZEN_DEFECT in response
    assert MONDAY_DEFECT not in saved["open_issues"]            # House of Terror is gone

    items = {i["venue"]: i for d in saved["days"] for i in d["items"]}
    assert items["Szentendre Main Square"].get("unconfirmed") is True      # new, not found
    assert items["Fény Street Market"].get("unconfirmed") is True          # kept from before
    assert not items["Hungarian Open Air Museum"].get("unconfirmed")
    assert not items["Great Market Hall"].get("unconfirmed")

    # Szentendre appears once: as day 4, not also as the optional suggestion.
    assert "day_trip" not in saved
    assert saved["days"][3]["town"] == "Szentendre"
    assert "Optional day trip" not in response
    assert response.count("## Day 4 (Mon 20 Dec) — Day trip to Szentendre") == 1


def test_continue_leaves_out_a_new_stop_a_source_says_has_closed(patched_agent):
    mod = patched_agent.module
    plan = _saved_week()
    new_day = _day(4, "Vajdahunyad Castle", "Hold Street Market")
    source = {"url": "https://lightart.example.org/history", "title": "The building",
              "content": "The Hold Street market hall closed in 2021 and now houses the "
                         "Light Art Museum, which opened in 2022."}
    critic = dict(PASS, closed=[{"venue": "Hold Street Market", "url": source["url"],
                                 "quote": "closed in 2021 and now houses the Light Art "
                                          "Museum", "now": "Light Art Museum"}])
    days = sorted([d for d in plan["days"] if d["day"] != 4] + [new_day],
                  key=lambda d: d["day"])
    saved, response, _, _, prompts = _continue(
        mod, plan, days, critic=critic,
        maps={"Hold Street Market": dict(NO_MATCH, query="Hold Street Market",
                                         near="Budapest")},
        sources={"Hold Street Market": [source]})
    assert "Light Art Museum" in prompts[-1]                    # the reviewer saw the source
    venues = {i["venue"] for d in saved["days"] for i in d["items"]}
    assert "Hold Street Market" not in venues
    assert "Left out Hold Street Market" in response


def test_continue_also_times_the_last_day_back_from_the_flight(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_week_ending(DECEMBER_LAST_DAY),
                                "open_issues": ["Day 3 feels rushed."]})
    saved, response, _, _, _ = _continue(mod, plan, plan["days"], profile=FLIGHT)
    assert saved["days"][-1]["items"][-1]["time"] == "10:30"
    assert "too tight" not in response


def test_a_scheduled_day_trip_is_recognised_and_takes_its_town(patched_agent):
    mod = patched_agent.module
    base = _plan(*[_day(n, "Great Market Hall") for n in range(1, 8)])

    def plan_with(day4):
        days = [d for d in base["days"] if d["day"] != 4] + [day4]
        return {**base, "days": sorted(days, key=lambda d: d["day"]),
                "day_trip": dict(SZENTENDRE)}

    # Not scheduled: kept.
    plan = plan_with(_day(4, "Hungarian National Museum"))
    assert mod._absorb_day_trip(plan, WEEK) is None and plan["day_trip"]["town"] == "Szentendre"
    # One of its stops, a place named after its town, or a day in its town: scheduled.
    for day4 in (_day(4, "Hungarian Open Air Museum"), _day(4, "Szentendre Main Square"),
                 _day(4, "Marzipan Museum", town="Szentendre")):
        plan = plan_with(day4)
        assert mod._absorb_day_trip(plan, WEEK) == 4
        assert "day_trip" not in plan and plan["days"][3]["town"] == "Szentendre"


def test_a_repair_that_schedules_the_day_trip_does_not_offer_it_again(patched_agent):
    mod = patched_agent.module
    first = {**_saved_week(), "days": _saved_week()["days"]}
    first.pop("open_issues")
    first.pop("opening_hours")
    fixed = {**first, "days": sorted([d for d in first["days"] if d["day"] != 4]
                                     + [_szentendre_day()], key=lambda d: d["day"])}
    fixed.pop("day_trip")
    maps = {"House of Terror": {"ok": True, "status": "match", "query": "House of Terror",
                                "near": "Budapest",
                                "place": {"name": "House of Terror", "lat": 47.507,
                                          "lon": 19.065, "open_hours": HOT}}}
    with patch.object(mod, "_safe_geocode", lambda x: {"lat": 47.67, "lon": 19.07}):
        out, _, looked_up = _run(mod, WEEK, planner=lambda n, p: _done(first if n == 1 else fixed),
                                 critic=lambda n, p: PASS, maps=maps)
    saved = out["state"]["plan"]
    assert "day_trip" not in saved and "Optional day trip" not in out["response"]
    assert saved["days"][3]["town"] == "Szentendre"
    assert {"query": "Hungarian Open Air Museum", "near": "Szentendre"} in looked_up


def test_an_edit_that_schedules_the_day_trip_does_not_offer_it_again(patched_agent,
                                                                      scripted_chat):
    mod = patched_agent.module
    plan = validate_draft_plan({**_plan(*[_day(n, "Great Market Hall") for n in range(1, 8)]),
                                "day_trip": SZENTENDRE})
    intake = {"profile": WEEK, "confirmed": True, "question": "", "intent": "revise"}
    editor = {"days": [_szentendre_day()], "summary": "Day 4 is now the Szentendre trip."}
    patched_agent.install(scripted_chat(intake=intake, editor_reply=json.dumps(editor)))
    out = mod.run_agent("User: make day 4 the Szentendre day trip",
                        state={"profile": WEEK, "plan": plan})
    assert out["branch"] == "revise"
    saved = out["state"]["plan"]
    assert "day_trip" not in saved and "Optional day trip" not in out["response"]
    assert saved["days"][3]["town"] == "Szentendre"
    # The other days are as they were.
    assert [d for d in saved["days"] if d["day"] != 4] == \
           [d for d in plan["days"] if d["day"] != 4]
    assert json.loads(json.dumps(saved)) == saved
