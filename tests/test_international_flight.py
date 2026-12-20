"""The international-flight rule: reach the airport 3 hours before departure, never less than
2 h 30 min. The transfer starts at that arrival time minus its travel time. A flight home of
unstated type is planned as international, and the confirmation card says so.
"""
import copy
import json
from unittest.mock import patch

from test_day_and_place_checks import PASS, _day, _done, _plan, _run
from test_departure_continue_daytrip import AIRPORT, WEEK, _item, _last_day, _times

from agent import audit
from agent.schemas import compact_profile, validate_profile

INTERNATIONAL = dict(WEEK, end_point=AIRPORT, end_time="December 23 2:00 p.m.",
                     end_flight="international")
WARNING = ("Only 135 min between reaching Budapest Airport and the 14:00 international flight "
           "— allow at least 2 h 30 min (aim for 3 h).")


def _ending(last):
    """Six days with a different stop each, then a copy of `last` (tests change its times)."""
    return _plan(*[_day(n, f"Stop {n} Gallery") for n in range(1, 7)], copy.deepcopy(last))


def _arrival(plan):
    items = [i for i in plan["days"][-1]["items"] if audit._minutes(i["time"]) is not None]
    return audit._hhmm(max(audit._minutes(i["time"]) + i["duration_min"] for i in items))


LATE = _last_day(                                   # reaches the airport at 11:45
    _item("09:00", "Breakfast near hotel", 60, "District V", 12),
    _item("11:00", "Taxi to the airport", 45, AIRPORT, 30))


# --- The rule ----------------------------------------------------------------------------
def test_the_buffer_depends_on_the_kind_of_departure():
    rule = audit.departure_rule
    assert rule(INTERNATIONAL) == (180, 150, "international", False)
    assert rule(dict(INTERNATIONAL, end_flight="domestic")) == (120, 120, "domestic", False)
    assert rule(dict(INTERNATIONAL, end_flight="")) == (180, 150, "international", True)
    assert rule(dict(WEEK, end_point="Budapest Keleti railway station")) == (120, 120, "", False)
    assert rule(WEEK) == (0, 0, "", False)                      # no end point: no buffer
    assert validate_profile({"end_flight": "an international flight"})["end_flight"] == \
        "international"
    assert compact_profile(validate_profile(INTERNATIONAL))["end_flight"] == "international"


# --- Validation: a 14:00 international flight ---------------------------------------------
def test_an_1145_arrival_for_a_1400_international_flight_is_a_warning():
    plan = _ending(LATE)
    assert [d for d in audit.check_schedule(plan, INTERNATIONAL) if "flight" in d] == [WARNING]
    # 11:15 (2 h 45 min) meets the minimum: no warning, though the target is 11:00.
    plan["days"][-1]["items"][1]["time"] = "10:30"
    assert not [d for d in audit.check_schedule(plan, INTERNATIONAL) if "flight" in d]
    # Two hours would do for a domestic flight.
    plan["days"][-1]["items"][1]["time"] = "11:15"              # 12:00
    assert not [d for d in audit.check_schedule(plan, dict(INTERNATIONAL,
                                                            end_flight="domestic"))
                if "departure" in d or "flight" in d]


# --- Scheduling ----------------------------------------------------------------------------
def test_the_target_arrival_is_1100_and_the_transfer_starts_its_travel_time_before():
    fitted, arrival = audit.fit_departure(_ending(LATE), INTERNATIONAL)
    assert audit._hhmm(arrival) == "11:00"                      # 14:00 less 3 h
    # 11:00 less the 45-min travel time; breakfast already ended by then and stays.
    assert _times(fitted["days"][-1]) == [("09:00", 60), ("10:15", 45)]
    assert not [d for d in audit.check_schedule(fitted, INTERNATIONAL) if "flight" in d]


def test_when_the_target_cannot_be_met_the_minimum_is():
    """A train back from a day away arrives too late for 11:00; 11:30 can still be met."""
    last = _last_day(
        _item("08:00", "Train to Budapest Keleti", 150, "Budapest Keleti", 20,
              venue_from="Vienna"),
        _item("10:45", "Taxi to the airport", 50, AIRPORT, 30))
    fitted, arrival = audit.fit_departure(_ending(last), INTERNATIONAL)
    assert audit._hhmm(arrival) == "11:30"                      # 14:00 less 2 h 30 min
    assert _times(fitted["days"][-1]) == [("08:00", 150), ("10:40", 50)]
    assert not [d for d in audit.check_schedule(fitted, INTERNATIONAL) if "flight" in d]


def test_a_day_that_meets_neither_is_left_alone_and_warned_about():
    last = _last_day(_item("08:00", "Train to Budapest Keleti", 180, "Budapest Keleti", 20,
                           venue_from="Vienna"),
                     _item("11:00", "Taxi to the airport", 45, AIRPORT, 30))
    plan = _ending(last)
    assert audit.fit_departure(plan, INTERNATIONAL) == (plan, None)
    assert WARNING in audit.check_schedule(plan, INTERNATIONAL)


def test_a_transfer_that_leaves_far_too_early_is_moved_later():
    """Live: the first draft's day 7 was only the taxi, leaving at 07:30 for a 14:00 flight."""
    alone = _last_day(_item("07:30", "Transfer from hotel to Budapest Airport", 45, AIRPORT, 30))
    fitted, arrival = audit.fit_departure(_ending(alone), INTERNATIONAL)
    assert audit._hhmm(arrival) == "11:00" and _times(fitted["days"][-1]) == [("10:15", 45)]
    # A long wait after breakfast becomes free time, so it still arrives three hours ahead:
    # it used to be held to 90 minutes after breakfast instead, arriving at 10:15.
    after_breakfast = _last_day(_item("07:00", "Breakfast near hotel", 60, "District V", 12),
                                _item("08:00", "Taxi to the airport", 45, AIRPORT, 30))
    fitted, arrival = audit.fit_departure(_ending(after_breakfast), INTERNATIONAL)
    assert _times(fitted["days"][-1]) == [("07:00", 60), ("08:00", 135), ("10:15", 45)]
    assert fitted["days"][-1]["items"][1]["name"] == "Free time"
    assert audit._hhmm(arrival) == "11:00"
    assert not [d for d in audit.check_schedule(fitted, INTERNATIONAL) if "unaccounted" in d]
    # A day that does not end with the transfer is left alone.
    museum = _last_day(_item("08:00", "Visit Hungarian National Museum", 60,
                             "Hungarian National Museum"))
    plan = _ending(museum)
    assert audit.fit_departure(plan, INTERNATIONAL) == (plan, None)


def test_a_domestic_flight_keeps_two_hours():
    domestic = dict(INTERNATIONAL, end_flight="domestic")
    # 11:45 is earlier than the domestic target: the taxi leaves later, to arrive at 12:00.
    fitted, arrival = audit.fit_departure(_ending(LATE), domestic)
    assert audit._hhmm(arrival) == "12:00"
    assert _times(fitted["days"][-1]) == [("09:00", 60), ("11:15", 45)]
    plan = _ending(LATE)
    plan["days"][-1]["items"][1]["time"] = "11:45"              # now 12:30: earlier, too
    fitted, arrival = audit.fit_departure(plan, domestic)
    assert audit._hhmm(arrival) == "12:00"


# --- Planning --------------------------------------------------------------------------------
def test_the_planner_and_the_reviewer_are_given_the_arrival_time(patched_agent):
    mod = patched_agent.module
    line = ("The last day ends with an international flight from Budapest Airport at 14:00. "
            "Arrive there by 11:00, 3 h before departure, and never after 11:30. Make the "
            "transfer there the last item, starting at that arrival time minus its travel "
            "time; nothing after it.")
    assert line in mod._trip_context(INTERNATIONAL)
    assert "(taken to be international: its type was not given)" in mod._trip_context(
        dict(INTERNATIONAL, end_flight=""))
    domestic = mod._trip_context(dict(INTERNATIONAL, end_flight="domestic"))
    assert "a domestic flight from Budapest Airport at 14:00. Arrive there by 12:00, 2 h " \
           "before departure. Make" in domestic
    seen = {}

    def fake(msgs, **kw):
        seen["user"] = msgs[-1]["content"]
        return PASS
    with patch.object(mod, "_chat_json", fake):
        mod._reflect(INTERNATIONAL, _ending(LATE), [], run_id="t")
    assert line in seen["user"] and "checked in code: say nothing about it" in seen["user"]


def test_the_reviews_own_remarks_on_a_departure_the_code_passes_are_dropped(patched_agent):
    """Live, the review listed a transfer arriving exactly 3 h early as "tight — leave
    earlier", and as "meets the 3-hour rule", in must_fix."""
    mod = patched_agent.module
    on_time = audit.fit_departure(_ending(LATE), INTERNATIONAL)[0]
    remarks = [("Day 7: Transfer to airport at 10:15 for 14:00 flight is tight; recommend an "
                "earlier transfer."),
               "Day 7 transfer arrives at 11:00, which meets the 3-hour pre-flight rule.",
               "Day 3: the afternoon is unbalanced."]
    critic = {"verdict": "FAIL", "must_fix": remarks, "be_aware": [], "fixes": []}
    with patch.object(mod, "_chat_json", lambda *a, **k: json.loads(json.dumps(critic))):
        v = mod._reflect(INTERNATIONAL, on_time, [], run_id="t")
    assert v["must_fix"] == ["Day 3: the afternoon is unbalanced."]
    critic["must_fix"] = remarks[:2]
    with patch.object(mod, "_chat_json", lambda *a, **k: json.loads(json.dumps(critic))):
        assert mod._reflect(INTERNATIONAL, on_time, [], run_id="t")["verdict"] == "PASS"
    # When the code check fails, the departure stays a defect, the review's remarks too.
    late = _ending(LATE)
    with patch.object(mod, "_chat_json", lambda *a, **k: json.loads(json.dumps(critic))):
        v = mod._reflect(INTERNATIONAL, late, [], run_id="t",
                         found=audit.check_schedule(late, INTERNATIONAL))
    assert WARNING in v["must_fix"] and remarks[0] in v["must_fix"]


def test_the_planning_run_arrives_three_hours_before(patched_agent):
    mod = patched_agent.module
    out, _, _ = _run(mod, INTERNATIONAL, planner=lambda n, p: _done(_ending(LATE)),
                     critic=lambda n, p: PASS)
    assert _arrival(out["state"]["plan"]) == "11:00"
    assert ("Day 7: leave for Budapest Airport at 10:15 (about 45 min) to arrive by 11:00, "
            "3 h before the 14:00 international flight.") in out["response"]
    assert "Only " not in out["response"]


def test_when_it_cannot_arrive_in_time_the_warning_stays(patched_agent):
    mod = patched_agent.module
    last = _last_day(_item("08:00", "Train to Budapest Keleti", 180, "Budapest Keleti", 20,
                           venue_from="Vienna"),
                     _item("11:00", "Taxi to the airport", 45, AIRPORT, 30))
    out, _, _ = _run(mod, INTERNATIONAL, planner=lambda n, p: _done(_ending(last)),
                     critic=lambda n, p: PASS)
    assert WARNING in out["state"]["plan"]["open_issues"] and WARNING in out["response"]


# --- The confirmation card -----------------------------------------------------------------
def _card(mod, profile):
    intake = {"profile": profile, "confirmed": False, "question": ""}
    with patch.object(mod, "_chat_json", lambda *a, **k: json.loads(json.dumps(intake))):
        out = mod._profile("User: ...")
    return out["profile"], mod._confirmation_message(validate_profile(out["profile"]))


def test_an_unstated_flight_type_is_an_assumption_on_the_card(patched_agent):
    mod = patched_agent.module
    profile, card = _card(mod, dict(INTERNATIONAL, end_flight=""))
    note = ("Your flight home is taken to be international, so the plan reaches Budapest "
            "Airport by 11:00, 3 h before the 14:00 departure (never less than 2 h 30 min). "
            "Tell me if it is domestic.")
    assert note in profile["assumptions"] and note in card
    # Said to be domestic on the next turn: the assumption goes.
    profile, card = _card(mod, dict(profile, end_flight="domestic"))
    assert not [a for a in profile["assumptions"] if "international" in a]
    assert "- **End point:** Budapest Airport — domestic flight" in card


def test_a_stated_international_flight_is_shown_not_assumed(patched_agent):
    mod = patched_agent.module
    _, card = _card(mod, INTERNATIONAL)
    assert "- **End point:** Budapest Airport — international flight" in card
    assert "taken to be international" not in card
    # A train home is no flight: no assumption either.
    _, card = _card(mod, dict(WEEK, end_point="Budapest Keleti railway station",
                              end_time="December 23 2:00 p.m."))
    assert "taken to be international" not in card and "flight" not in card
