"""Two faults from the December reruns.

1. Intake wrote the 14:00 flight home as "December 23 2:00 p.m.". The trip-end check read it
   as 02:00, told the traveller the last day ran "past the 02:00 departure", and missed the
   real problem: the airport taxi left at 12:00.
2. House of Terror (closed on Mondays) was scheduled on a Monday. The fix pass was told so,
   wrote "rescheduled from Monday" in the note, and left the visit on Monday.
"""
import json
import time
from unittest.mock import patch

from test_day_and_place_checks import PASS, _day, _done, _plan, _run

from agent import audit
from agent.schemas import validate_draft_plan

HOT = "Tu-Su 10:00-18:00"            # House of Terror, as the map returned it live
MARKET_HOURS = "Mo-Fr 06:00-18:00; Sa 06:00-16:00; Su 10:00-16:00"
MONDAY_DEFECT = ("Day 4: on Monday, 'House of Terror' is scheduled but House of Terror is "
                 f"closed on Mondays ({HOT}).")
# The December trip by its dates alone: Day 1 is Friday 17 December, day 4 Monday 20.
WEEK = {"destination": "Budapest", "days": 7, "group": "couple", "budget": "mid-range",
        "when": "December 17-23, 2027"}


# A different stop each day: the same one all week is now a defect of its own.
STOPS = {1: "Great Market Hall", 2: "Fisherman's Bastion", 3: "Gellért Hill",
         5: "St. Stephen's Basilica", 6: "Hungarian Parliament Building",
         7: "Dohány Street Synagogue"}


def _week(**extra):
    """Seven days; House of Terror on day 4 at 11:00 unless moved."""
    days = {n: _day(n, STOPS[n]) for n in STOPS}
    days[4] = _day(4, "Vajdahunyad Castle", "House of Terror")
    days.update(extra)
    return _plan(*[days[n] for n in range(1, 8)])


# --- 1. Flight times ----------------------------------------------------------------------
def test_a_pm_flight_time_is_the_same_time_as_its_24_hour_form():
    assert audit._clock_in("December 23 2:00 p.m.") == audit._clock_in("14:00") == 14 * 60
    assert audit._clock_in("December 23, 2027 14:00") == 14 * 60
    assert audit._clock_in("December 17 8:00 a.m.") == 8 * 60
    assert audit._clock_in("17.12.2027") is None            # a date, not 17:12


def test_the_departure_check_reads_a_pm_flight_correctly():
    """The case from the run: taxi to the airport 12:00-13:00, flight 14:00."""
    last = _day(7)
    last["items"] = [
        {"time": "09:00", "name": "Breakfast", "venue": "District V", "duration_min": 60,
         "cost_eur": 12},
        {"time": "12:00", "name": "Taxi to the airport", "venue": "Budapest Airport",
         "duration_min": 60, "cost_eur": 30}]
    plan = _plan(*[_day(n, "Great Market Hall") for n in range(1, 7)], last)
    found = {}
    for written in ("December 23 2:00 p.m.", "December 23, 2027 14:00"):
        profile = dict(WEEK, start_time="December 17 8:00 a.m.", end_time=written,
                       end_point="Budapest Airport")
        found[written] = [d for d in audit.check_schedule(plan, profile)
                          if "flight" in d or "departure" in d or "begin" in d]
    # A flight home of unstated type is planned as international (3 h, at least 2 h 30 min).
    assert found["December 23 2:00 p.m."] == found["December 23, 2027 14:00"] == [
        ("Only 60 min between reaching Budapest Airport and the 14:00 international flight — "
         "allow at least 2 h 30 min (aim for 3 h).")]

    last["items"][1]["time"] = "13:30"                      # reaches the airport at 14:30
    profile = dict(WEEK, end_time="December 23 2:00 p.m.", end_point="Budapest Airport")
    assert ("The last day runs to 14:30, past the 14:00 departure."
            in audit.check_schedule(plan, profile))


# --- 2. A stop on a day it is closed ------------------------------------------------------
def test_the_fix_is_given_each_stops_hours_on_each_trip_day(patched_agent):
    mod = patched_agent.module
    plan = _week()
    seen = {"House of Terror": HOT, "great market hall": MARKET_HOURS,
            "Vajdahunyad Castle": "Mo-Su sunrise-sunset",             # beyond simple reading
            "Somewhere Else": "Mo-Su 09:00-17:00"}                      # not in the plan
    hours = {h["venue"]: h for h in mod._hours_for_fix(plan, WEEK, seen)}
    assert set(hours) == {"House of Terror", "Great Market Hall", "Vajdahunyad Castle"}
    assert hours["House of Terror"]["by_trip_day"] == {
        "1": "10:00-18:00", "2": "10:00-18:00", "3": "10:00-18:00", "4": "closed",
        "5": "10:00-18:00", "6": "10:00-18:00", "7": "10:00-18:00"}
    assert hours["Great Market Hall"]["by_trip_day"]["2"] == "06:00-16:00"      # Saturday
    assert hours["Vajdahunyad Castle"] == {"venue": "Vajdahunyad Castle",
                                           "hours": "Mo-Su sunrise-sunset"}
    # Without dates there are no trip days to give, only the hours.
    undated = mod._hours_for_fix(plan, dict(WEEK, when=""), seen)
    assert {"venue": "House of Terror", "hours": HOT} in undated


def _closed_monday_run(mod, fixed_plan, **kw):
    maps = {"House of Terror": {
        "ok": True, "status": "match", "query": "House of Terror", "near": "Budapest",
        "place": {"name": "House of Terror", "lat": 47.507, "lon": 19.065,
                  "open_hours": HOT}}}
    drafts = {1: _week(), 2: fixed_plan}
    return _run(mod, WEEK, planner=lambda n, p: _done(drafts[min(n, 2)]),
                critic=lambda n, p: PASS, maps=maps, **kw)


def test_a_fix_that_moves_the_stop_to_an_open_day_clears_the_warning(patched_agent):
    mod = patched_agent.module
    moved = _week()
    moved["days"][3] = _day(4, "Vajdahunyad Castle", "Széchenyi Thermal Bath")
    moved["days"][4] = _day(5, STOPS[5], "House of Terror")    # Tuesday, 11:00
    out, prompts, _ = _closed_monday_run(mod, moved)

    fix = prompts["planner"][1]
    assert MONDAY_DEFECT in fix
    given = json.loads(fix.split("Defects to fix:\n")[1].split("\n\nCurrent plan:")[0])
    [hot] = [h for h in given["opening_hours"] if h["venue"] == "House of Terror"]
    assert hot["by_trip_day"]["4"] == "closed" and hot["by_trip_day"]["5"] == "10:00-18:00"
    assert "move it to a day and time it is open" in fix
    assert "replace it with a similar place open then" in fix
    assert "re-checked against the hours, the note is not" in fix

    saved = out["state"]["plan"]
    assert "open_issues" not in saved and MONDAY_DEFECT not in out["response"]
    assert saved["opening_hours"] == {"House of Terror": HOT}


def test_a_fix_that_only_says_it_moved_the_stop_keeps_the_warning(patched_agent):
    """The case from the run: the note changed, the day did not."""
    mod = patched_agent.module
    said = _week()
    said["days"][3]["items"][1]["note"] = "Rescheduled from Monday to fit opening hours."
    out, _, _ = _closed_monday_run(mod, said)
    assert MONDAY_DEFECT in out["state"]["plan"]["open_issues"]
    assert MONDAY_DEFECT in out["response"]


def test_the_saved_plan_is_rechecked_when_time_runs_out_after_the_fix(patched_agent):
    """No review after the fix: the plan is still checked before it is saved."""
    mod = patched_agent.module
    state = {"fixed": False}
    said = _week()

    def planner(n, prompt):
        if n >= 2:
            state["fixed"] = True
        return _done(said if n >= 2 else _week())

    maps = {"House of Terror": {
        "ok": True, "status": "match", "query": "House of Terror", "near": "Budapest",
        "place": {"name": "House of Terror", "lat": 47.507, "lon": 19.065, "open_hours": HOT}}}
    with patch.object(mod, "_expired", lambda deadline, reserve=0: state["fixed"]):
        out, _, _ = _run(mod, WEEK, planner=planner, critic=lambda n, p: PASS, maps=maps)
    assert state["fixed"]
    assert out["state"]["plan"]["open_issues"] == [MONDAY_DEFECT]
    assert MONDAY_DEFECT in out["response"]


def test_saved_hours_recheck_an_edit_and_the_other_days_stay_the_same(patched_agent):
    mod = patched_agent.module
    old = validate_draft_plan({**_week(), "opening_hours": {"House of Terror": HOT},
                               "open_issues": [MONDAY_DEFECT]})
    assert validate_draft_plan(json.loads(json.dumps(old)))["opening_hours"] == {
        "House of Terror": HOT}

    # An edit to day 2: the day-4 warning stays, and every other day is unchanged.
    patch_day2 = {"days": [{"day": 2, "items": [
        {"time": "10:00", "name": "Christmas market", "venue": "Vörösmarty Square",
         "duration_min": 120, "cost_eur": 0}]}]}
    edited, changed = mod._apply_patch(old, patch_day2)
    edited = mod._reverify_open_issues(old, edited, WEEK)
    assert changed == [2] and edited["open_issues"] == [MONDAY_DEFECT]
    assert edited["opening_hours"] == {"House of Terror": HOT}
    assert [d for d in edited["days"] if d["day"] != 2] == \
           [d for d in old["days"] if d["day"] != 2]

    # An edit that moves the visit to Tuesday clears it.
    move = {"days": [_day(4, "Vajdahunyad Castle"), _day(5, STOPS[5], "House of Terror")]}
    fixed, _ = mod._apply_patch(old, move)
    assert "open_issues" not in mod._reverify_open_issues(old, fixed, WEEK)

    # An edit that puts it back on Monday is caught, though no lookup ran this turn — and,
    # with the Tuesday visit still there, so is the repeat.
    back, _ = mod._apply_patch(fixed, {"days": [_week()["days"][3]]})
    assert mod._reverify_open_issues(fixed, back, WEEK)["open_issues"] == [
        MONDAY_DEFECT, ("Day 5: 'House of Terror' repeats House of Terror from day 4 — keep "
                        "it on one day and choose another stop here.")]


def test_continue_rechecks_against_the_saved_hours(patched_agent):
    """A "continue" whose fix leaves the stop on Monday keeps the warning, even when the
    review passes; the fix is given the hours by trip day."""
    mod = patched_agent.module
    plan = validate_draft_plan({**_week(), "opening_hours": {"House of Terror": HOT},
                                "open_issues": [MONDAY_DEFECT]})
    prompts = []

    def fake(msgs, **kw):
        prompts.append(msgs[-1]["content"])
        return PASS if "Reflection Layer" in msgs[0]["content"] else _done(_week())

    with patch.object(mod, "_chat_json", fake), \
         patch.object(mod, "_prices_for", lambda *a: None), \
         patch.object(mod, "_safe_geocode", lambda x: None):
        fixed, response = mod._resume_fix(WEEK, plan, [MONDAY_DEFECT], [], "t",
                                          time.monotonic() + 300)
    assert '"4": "closed"' in prompts[0]
    assert fixed["open_issues"] == [MONDAY_DEFECT] and MONDAY_DEFECT in response
    assert fixed["opening_hours"] == {"House of Terror": HOT}
