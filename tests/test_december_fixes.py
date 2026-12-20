"""Fixes from a live December request: 7 days in Budapest, landing 08:00 on 17 December and
flying home at 14:00 on 23 December. It came back with six days, no dates, a 10:00 hotel
check-in, a Saturday market visit past closing time, the same tips twice, and no thought of
a day trip.
"""
import datetime
import json
from unittest.mock import patch

from test_day_and_place_checks import PASS, _day, _done, _plan, _run

from agent import audit, dates, places
from agent.schemas import validate_draft_plan

TODAY = datetime.date(2026, 12, 16)
DECEMBER = {"destination": "Budapest", "days": 7, "group": "couple", "budget": "mid-range",
            "start_point": "Budapest Ferenc Liszt International Airport",
            "start_time": "December 17, 2027 08:00",
            "end_point": "Budapest Ferenc Liszt International Airport",
            "end_time": "December 23, 2027 14:00"}
MARKET_HOURS = "Mo-Fr 06:00-18:00; Sa 06:00-16:00; Su 10:00-16:00"   # Great Market Hall, live


# --- 1. Days counted from the dates -------------------------------------------------------
def test_dates_are_read_the_way_travellers_write_them():
    def read(text):
        return dates.parse_date(text, today=TODAY)

    assert read("December 17, 2027 08:00") == datetime.date(2027, 12, 17)
    assert read("17 December 2027, 8:00 a.m.") == datetime.date(2027, 12, 17)
    assert read("2027-12-17 08:00") == datetime.date(2027, 12, 17)
    assert read("17.12.2027 08:00") == datetime.date(2027, 12, 17)
    assert read("12/17/2027 8am") == datetime.date(2027, 12, 17)    # 17 cannot be a month
    assert read("17/12 08:00") == datetime.date(2026, 12, 17)       # next time it comes
    assert read("08:00") is None and read("") is None
    assert dates.clock("2:00 p.m.") == 14 * 60 and dates.clock("17.12.2027 08:00") == 8 * 60


def test_the_december_trip_is_seven_days():
    assert dates.span_days(DECEMBER, TODAY) == 7
    assert dates.span_days({"when": "December 17-23, 2027"}, TODAY) == 7
    assert dates.span_days({"start_time": "28/12 10:00", "end_time": "3/1 18:00"}, TODAY) == 7


def test_intake_counts_days_from_the_dates_and_says_so(patched_agent):
    """The model recorded the trip as 6 days; the calendar says 7, and the card explains."""
    mod = patched_agent.module
    intake = {"profile": {**DECEMBER, "days": 6}, "confirmed": False, "question": ""}
    with patch.object(mod, "_chat_json", lambda *a, **k: intake):
        out = mod._profile("User: We land December 17 ...")
    assert out["profile"]["days"] == 7 and out["missing"] == []
    note = "Fri 17 Dec to Thu 23 Dec is 7 days, counting the arrival and departure days."
    # The prompt does not say whether the flight home is international: that is assumed too.
    assert out["profile"]["assumptions"][0] == note and len(out["profile"]["assumptions"]) == 2
    assert note in mod._confirmation_message(mod.schemas.validate_profile(out["profile"]))
    # Dates but no number of days: nothing to ask.
    intake["profile"]["days"] = None
    with patch.object(mod, "_chat_json", lambda *a, **k: intake):
        assert mod._profile("User: ...")["profile"]["days"] == 7


def test_days_are_left_alone_when_the_dates_agree_or_are_missing(patched_agent):
    mod = patched_agent.module
    assert mod._days_from_dates(dict(DECEMBER)) == DECEMBER
    loose = {"destination": "Budapest", "days": 4, "when": "December"}
    assert mod._days_from_dates(loose) == loose


# --- 2. Each day's date, and that weekday's opening hours --------------------------------
def test_each_day_shows_its_date(patched_agent):
    mod = patched_agent.module
    plan = _plan(*[_day(n, "Great Market Hall") for n in range(1, 8)])
    text = mod._render_plan(DECEMBER, plan)
    assert "## Day 1 (Fri 17 Dec) — Day 1" in text
    assert "## Day 2 (Sat 18 Dec) — Day 2" in text
    assert "## Day 7 (Thu 23 Dec) — Day 7" in text


def test_the_planner_and_the_reviewer_are_given_the_dates(patched_agent):
    mod = patched_agent.module
    context = mod._trip_context(DECEMBER)
    assert "Day 1 = Friday 17 December 2027" in context
    assert "Day 2 = Saturday 18 December 2027" in context
    seen = {}

    def fake(msgs, **kw):
        seen["user"] = msgs[-1]["content"]
        return PASS
    with patch.object(mod, "_chat_json", fake):
        mod._reflect(DECEMBER, _plan(_day(1, "Great Market Hall")), [], run_id="t")
    assert "Day 2 = Saturday 18 December 2027" in seen["user"]
    assert "is a must_fix, not a be_aware" in seen["user"]


def test_a_saturday_visit_past_closing_time_is_caught():
    """The case from the run: Central Market Hall, Saturday 15:00-16:30, closes at 16:00."""
    plan = _plan(*[_day(n) for n in range(1, 8)])
    for n in (1, 2):
        plan["days"][n - 1]["items"] = [{"time": "15:00", "name": "Visit Central Market Hall",
                                         "venue": "Great Market Hall", "duration_min": 90}]
    found = audit.check_opening_hours(plan, {"Great Market Hall": MARKET_HOURS}, DECEMBER)
    assert found == [("Day 2: on Saturday, 'Visit Central Market Hall' is 15:00-16:30 but "
                      "Great Market Hall is open 06:00-16:00 on Saturdays.")]   # Friday is fine
    # Without dates, any day's hours would do — as before.
    assert audit.check_opening_hours(plan, {"Great Market Hall": MARKET_HOURS}) == []


def test_a_day_the_place_is_closed_is_caught_and_unreadable_hours_are_not_guessed():
    assert audit.hours_on("Tu-Su 10:00-18:00", 0) == []                  # closed Mondays
    assert audit.hours_on("Mo-Sa 10:00-18:00; Su off", 6) == []
    assert audit.hours_on("Mo-Fr 09:00-17:00; PH off", 4) == [(540, 1020)]
    assert audit.hours_on("Dec 24 off; Mo-Su 10:00-20:00", 2) is None     # month rules
    plan = _plan(*[_day(n) for n in range(1, 8)])
    plan["days"][3]["items"] = [{"time": "11:00", "name": "Museum of Fine Arts",
                                 "venue": "Museum of Fine Arts", "duration_min": 120}]
    found = audit.check_opening_hours(plan, {"Museum of Fine Arts": "Tu-Su 10:00-18:00"},
                                      DECEMBER)
    assert found == [("Day 4: on Monday, 'Museum of Fine Arts' is scheduled but Museum of "
                      "Fine Arts is closed on Mondays (Tu-Su 10:00-18:00).")]


# --- 3. A hostel named after the market is not the market --------------------------------
def test_a_hotel_or_restaurant_name_does_not_confirm_a_market():
    centre = {"lat": 47.49835, "lon": 19.04045}

    def judge(query, name, category=None):
        hit = {"name": name, "result_type": "amenity", "category": category,
               "city": "Budapest", "lat": 47.487, "lon": 19.058}
        return places.judge(hit, query, town="Budapest", centre=centre,
                            towns=places.town_words("Budapest"))

    # Live, this record had no category, so only its name says what it is.
    assert judge("Central Market Hall", "Central Market Hall Zen Hostel") == (False, "a hotel")
    assert judge("Great Market Hall", "Great Market Hall Bistro") == (False,
                                                                      "a restaurant or bar")
    assert judge("Central Market Hall", "Central Market Hall", "commercial.marketplace")[0]
    assert judge("New York Café", "New York Café", "catering.cafe")[0]       # asked for


# --- 4. A morning arrival and the hotel check-in -----------------------------------------
def test_a_morning_arrival_tells_the_planner_about_landing_and_check_in(patched_agent):
    mod = patched_agent.module
    context = mod._trip_context(DECEMBER)
    # Live, "allow an hour before the transfer" gave a day 1 with no transfer at all.
    assert ("Day 1 begins at Budapest Ferenc Liszt International Airport at 08:00. Make the "
            "transfer from there its own first item, starting about an hour after landing"
            in context)
    assert "plan a luggage drop at the lodging, not a check-in" in context
    afternoon = dict(DECEMBER, start_time="December 17, 2027 3:00 p.m.")
    assert "Day 1 begins" not in mod._trip_context(afternoon)


def test_an_early_check_in_goes_to_the_reviewer_as_a_question():
    plan = _plan(_day(1))
    plan["days"][0]["items"] = [
        {"time": "10:00", "name": "Check-in and rest at accommodation", "duration_min": 120},
        {"time": "15:00", "name": "Check in at the hotel", "duration_min": 30}]
    [question] = audit.check_checkin(plan, DECEMBER)
    assert question.startswith("Day 1: 'Check-in and rest at accommodation' at 10:00 assumes "
                               "an early check-in.")
    arranged = dict(DECEMBER, details=["Early check-in arranged with the hotel"])
    assert audit.check_checkin(plan, arranged) == []


# --- 5. Only the last review's tips --------------------------------------------------------
def test_only_the_last_reviews_tips_are_shown(patched_agent):
    """Two reviews read two versions of the plan; showing both lists repeated the advice."""
    mod = patched_agent.module
    profile = dict(DECEMBER, days=2, start_time="", end_time="")
    first = {"verdict": "FAIL", "must_fix": ["Day 1 has no dinner."], "be_aware": [
        "Dress warmly for outdoor markets.", "Taxi costs may vary; pre-book the airport ride."],
        "fixes": []}
    last = dict(PASS, be_aware=["Dress warmly and in layers for outdoor market visits.",
                                "Book museum tickets ahead in December."])
    plan = _plan(_day(1, "Great Market Hall"), _day(2, "Gellért Hill"))
    out, _, _ = _run(mod, profile, planner=lambda n, p: _done(plan),
                     critic=lambda n, p: first if n == 1 else last)
    assert out["state"]["plan"]["advice"] == last["be_aware"]
    assert "pre-book the airport ride" not in out["response"]


def test_a_last_review_with_no_tips_keeps_the_earlier_ones(patched_agent):
    mod = patched_agent.module
    profile = dict(DECEMBER, days=2, start_time="", end_time="")
    first = {"verdict": "FAIL", "must_fix": ["Day 1 has no dinner."],
             "be_aware": ["Dress warmly for outdoor markets."], "fixes": []}
    plan = _plan(_day(1, "Great Market Hall"), _day(2, "Gellért Hill"))
    out, _, _ = _run(mod, profile, planner=lambda n, p: _done(plan),
                     critic=lambda n, p: first if n == 1 else PASS)
    assert out["state"]["plan"]["advice"] == ["Dress warmly for outdoor markets."]


# --- 6. An optional day trip, suggested, not scheduled -------------------------------------
SZENTENDRE = {"town": "Szentendre", "instead_of_day": 4,
              "stops": ["Szentendre Christmas Market", "Szentendre Main Square"],
              "note": "A riverside old town with a small Christmas market; 40 min by HÉV "
                      "suburban train (~€3)."}


def test_the_planner_is_asked_for_a_day_trip_only_on_a_long_trip(patched_agent):
    mod = patched_agent.module
    ask = mod._day_trip_request(DECEMBER)
    assert "must ALSO include ONE optional day trip" in ask
    assert "Do not schedule it in the days unless the traveller asked for one" in ask
    assert mod._day_trip_request(dict(DECEMBER, days=4)) == ""


def test_the_day_trip_ask_comes_last_and_is_repeated_while_researching(patched_agent):
    """Live, placed among the other context and never repeated, it was ignored."""
    mod = patched_agent.module
    seen = []
    turns = [{"thought": "look", "tool": "maps_tool", "tool_input": {"query": "x"}},
             _done(_plan(*[_day(n, "Great Market Hall") for n in range(1, 8)]))]

    def fake(msgs, **kw):
        seen.append(msgs[-1]["content"])
        return turns[len(seen) - 1]
    with patch.object(mod, "_chat_json", fake), \
         patch.object(mod, "run_tool", lambda t, i: {"ok": True, "status": "no_match"}):
        mod._plan(DECEMBER, [], run_id="t", forecast=[{"date": "17/12", "rain_pct": 20}])
    first = seen[0]
    assert first.rindex("must ALSO include ONE optional day trip") > first.index("Forecast")
    assert seen[1].endswith("The final draft_plan must include day_trip.")


def test_the_day_trip_is_checked_around_its_own_town(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_plan(*[_day(n, "Great Market Hall") for n in range(1, 8)]),
                                "day_trip": SZENTENDRE})
    sent = []

    def fake_tool(tool, tool_input):
        sent.append((tool_input["query"], tool_input["near"]))
        status = "match" if tool_input["query"] == "Szentendre Main Square" else "no_match"
        return {"ok": True, "status": status, "query": tool_input["query"]}

    szentendre = {"lat": 47.669, "lon": 19.075, "name": "Szentendre", "country": "Hungary"}
    with patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "_safe_geocode", lambda name: szentendre):
        out = mod._check_day_trip(plan, DECEMBER, {"lat": 47.498, "lon": 19.040})
    assert sorted(sent) == [("Szentendre Christmas Market", "Szentendre"),
                            ("Szentendre Main Square", "Szentendre")]
    assert out["day_trip"]["unconfirmed"] == ["Szentendre Christmas Market"]

    text = mod._render_plan(DECEMBER, out)
    section = text.split("## Optional day trip — Szentendre")[1]
    assert section.startswith("\n_Not in the plan above: it could replace day 4 (Mon 20 Dec)")
    assert "Szentendre+Christmas+Market" in section and "40 min by HÉV" in section
    assert "- [Szentendre Christmas Market](" in section
    assert section.count("_not confirmed on the map_") == 1
    assert text.index("**Total:") < text.index("## Optional day trip")       # not in the cost


def test_a_day_trip_that_is_not_one_is_dropped(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_plan(_day(1, "A")), "day_trip": SZENTENDRE})
    budapest = {"lat": 47.498, "lon": 19.040}
    cases = [(None, SZENTENDRE),                                                # not found
             ({"lat": 47.498, "lon": 19.040}, dict(SZENTENDRE, town="Budapest"))]  # itself
    for where, trip in cases:
        with patch.object(mod, "_safe_geocode", lambda name, w=where: w):
            assert "day_trip" not in mod._check_day_trip({**plan, "day_trip": trip},
                                                         DECEMBER, budapest)
    with patch.object(mod, "_safe_geocode", lambda name: {"lat": 52.23, "lon": 21.01}), \
         patch.object(mod, "run_tool", lambda t, i: {"status": "match"}):
        assert "day_trip" not in mod._check_day_trip(                           # Warsaw
            {**plan, "day_trip": dict(SZENTENDRE, town="Warsaw")}, DECEMBER, budapest)


def test_the_day_trip_survives_saving_a_fix_and_an_edit(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_plan(_day(1, "A"), _day(2, "B")), "day_trip": SZENTENDRE})
    assert validate_draft_plan(json.loads(json.dumps(plan)))["day_trip"]["town"] == "Szentendre"
    edited, _ = mod._apply_patch(plan, {"days": [{"day": 1, "items": [
        {"time": "10:00", "name": "C", "venue": "C", "duration_min": 60, "cost_eur": 5}]}]})
    assert edited["day_trip"] == plan["day_trip"]

    # The fix rewrites the days and forgets the suggestion: it is kept anyway.
    profile = dict(DECEMBER, days=5, start_time="", end_time="")
    drafts = {1: {**_plan(*[_day(n, "Great Market Hall") for n in range(1, 4)]),
                  "day_trip": SZENTENDRE},
              2: _plan(*[_day(n, "Great Market Hall") for n in range(1, 6)])}
    with patch.object(mod, "_safe_geocode", lambda name: {"lat": 47.669, "lon": 19.075}):
        out, prompts, _ = _run(mod, profile, planner=lambda n, p: _done(drafts[min(n, 2)]),
                               critic=lambda n, p: PASS)
    assert "ONE optional day trip" in prompts["planner"][0]
    assert "ONE optional day trip" not in prompts["planner"][1]              # the fix
    assert out["state"]["plan"]["day_trip"]["town"] == "Szentendre"
    assert "## Optional day trip — Szentendre" in out["response"]
