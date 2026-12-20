"""A trip-wide edit on the 7-day Budapest itinerary (fixtures/budapest_trip_wide_edit.json).

The traveller wrote, word for word, the EDIT below. Live, the editor changed days 1 and 2 only.
It moved day 2's lunch from 13:30 to 14:00, which already met the request, and left the
Basilica Christmas market at 09:30 on day 4 and lunch at Karaván at 12:00 on day 5 without a
word about either. The next turn fixed day 1 and nothing else. In three more live runs of the
same edit: one changed day 2 only, one put day 4's market at 13:00 and its lunch at 16:30, and
one added a second Basilica market at 18:30 on day 2, called closed by the church's hours.

The model is scripted here to do what it did live; what is tested is what code does with it.
"""
import copy
import datetime
import json
import os

import pytest

from agent import audit, dates, schemas

EDIT = ("I noticed that lunch is scheduled quite early; could it be moved to no earlier than "
        "1:00 PM? Also, I’d suggest—if possible—scheduling the Christmas markets for later in "
        "the day, after sunset, so there will be lights and a nice atmosphere.")
MARK = "Agent: [delivered an itinerary — the current plan is supplied separately]"
CONVERSATION = ("User: 7 days in Budapest, December 17 to 23, 2027, for my husband and me.\n"
                f"{MARK}\nUser: {EDIT}")

with open(os.path.join(os.path.dirname(__file__), "fixtures", "budapest_trip_wide_edit.json"),
          encoding="utf-8") as _f:
    FIXTURE = json.load(_f)
PROFILE = FIXTURE["profile"]
BUDAPEST = {"lat": 47.49835, "lon": 19.04045, "name": "Budapest", "country": "Hungary",
            "timezone": "Europe/Budapest"}
# What the request says about timing, as the editor is asked to return it.
RULES = [{"what": "lunch", "not_before": "13:00", "not_after": "", "preferred": False},
         {"what": "Christmas markets", "not_before": "sunset", "not_after": "",
          "preferred": True}]
INTAKE = {"profile": PROFILE, "confirmed": True, "question": "", "intent": "revise"}

BASILICA = "Visit St Stephen's Basilica Christmas Market (Christmas market)"
KARAVAN = "Lunch at Karaván Street Food Court (food market)"
DAY4_MARKET = (f"Day 4: '{BASILICA}' starts at 09:30, before sunset (15:55), but you asked for "
               "Christmas markets after sunset where possible.")
DAY5_LUNCH = f"Day 5: '{KARAVAN}' starts at 12:00, but you asked for lunch no earlier than 13:00."


def _itinerary():
    """The itinerary the edit was made to: days 3-7 as saved, days 1 and 2 as before it."""
    plan = copy.deepcopy(FIXTURE["plan"])
    plan["days"][:2] = copy.deepcopy(FIXTURE["days_before_edit"])
    return plan


def _items(plan, n):
    return copy.deepcopy(plan["days"][n - 1]["items"])


def _at(items, part, time_, drop=False):
    """`items` with the one whose name contains `part` at `time_` (or left out), in order."""
    out = []
    for item in items:
        if part in item["name"]:
            if drop:
                continue
            item = dict(item, time=time_)
        out.append(item)
    return sorted(out, key=lambda i: i["time"])


def _reply(plan, days, unresolved=(), rules=RULES):
    """An editor reply changing `days` ({day: items})."""
    return {"thought": "scripted", "summary": "Moved lunches and markets.", "tips": [],
            "days": [{"day": n, "title": plan["days"][n - 1]["title"], "items": items}
                     for n, items in days.items()],
            "rules": rules, "only_times": True, "unresolved": list(unresolved)}


def _first_pass(plan):
    """What the editor did live: days 1 and 2 only, day 2's lunch and coffee pushed later."""
    day1 = _at(_at(_at(_items(plan, 1), "Lunch", "13:00"), "Vörösmarty", "15:30"),
               "Rest at the hotel", "", drop=True)
    day2 = _at(_at(_at(_items(plan, 2), "Coffee", "12:30"), "Lunch", "14:00"),
               "Free time", "16:00")
    return _reply(plan, {1: day1, 2: day2})


def _install(patched_agent, monkeypatch, replies):
    """Scripted model: intake says "revise"; the editor gives `replies` in turn. Returns the
    list of (module, user message) calls."""
    mod = patched_agent.module
    calls = []

    def chat(messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "Conversational Intake" in system:
            calls.append(("intake", user))
            return json.dumps(INTAKE)
        if "Plan Editor" in system:
            calls.append(("editor", user))
            n = sum(1 for c in calls if c[0] == "editor")
            return json.dumps(replies[min(n, len(replies)) - 1])
        calls.append(("other", system[:60]))
        return "{}"
    patched_agent.install(chat)
    monkeypatch.setattr(mod, "geocode_place", lambda name: dict(BUDAPEST))
    monkeypatch.setattr(mod, "run_tool", lambda tool, i: {
        "ok": True, "status": "match", "query": i.get("query"), "near": i.get("near"),
        "place": {"name": i.get("query"), "lat": 47.5, "lon": 19.05, "open_hours": None}})
    monkeypatch.setattr(mod, "venue_status_sources", lambda *a, **k: [])
    return calls


def _without_departure_note(days):
    """The days with the airport transfer's note left out: it is rewritten, whenever the
    itinerary is shown, to say the arrival the schedule gives (agent._sync_departure)."""
    return [dict(d, items=[{k: v for k, v in i.items() if k != "note"}
                           if "Airport" in (i.get("venue") or "") else i for i in d["items"]])
            for d in days]


def _times(plan, n):
    return [(i["time"], i["name"]) for i in plan["days"][n - 1]["items"]]


# --- The edit, through the entry point ------------------------------------------------------
def test_the_edit_is_checked_on_every_day_and_what_already_fit_stays(patched_agent,
                                                                     monkeypatch):
    """The editor does what it did live, days 1 and 2 only; code does the rest, every day."""
    before = _itinerary()
    plan = _itinerary()
    calls = _install(patched_agent, monkeypatch, [_first_pass(plan)])

    out = patched_agent.module.run_agent(CONVERSATION,
                                         state={"profile": PROFILE, "plan": before})
    after = out["state"]["plan"]

    assert out["branch"] == "revise"
    editor = [user for module, user in calls if module == "editor"]
    assert [m for m, _ in calls] == ["intake", "editor"]   # nothing left for a second pass
    assert "day 4 (Mon 20 Dec) 15:55" in editor[0]          # given each day's sunset
    # Day 2 met the request: its lunch is back at 13:30 and its coffee at 12:00.
    assert after["days"][1] == before["days"][1]
    # Day 3's lunch at 13:00 meets "no earlier than 13:00" and was never touched.
    assert after["days"][2] == before["days"][2]
    # Day 1's market, left at 15:30 by the editor, and days 4 and 5, which it never looked
    # at: each moved to the nearest time its own wish allows, on the quarter hour.
    assert ("16:00", "Visit Vörösmarty Square Christmas Market (Christmas market)") in \
        _times(after, 1)
    assert ("13:00", "Lunch") in _times(after, 1)
    assert _times(after, 4) == [("11:30", "Coffee at New York Café (cozy café)"),
                                ("13:00", "Lunch at a local bistro"),
                                ("15:00", "Free time or shopping"), ("16:00", BASILICA),
                                ("18:30", "Dinner at a mid-range restaurant")]
    assert after["days"][3]["items"][2]["duration_min"] == 60    # free time cut to fit it
    # The 13:00 lunch runs to 14:30, so the coffee after it is pushed back that far, no more.
    assert _times(after, 5)[:3] == [("10:00", "Visit Dohány Street Synagogue"),
                                    ("13:00", KARAVAN),
                                    ("14:30", "Coffee break at a local café")]
    assert _without_departure_note(after["days"][5:]) == _without_departure_note(before["days"][5:])
    # Nothing outstanding, and the market at 16:00 on a Monday is not called closed by the
    # church's hours (Mo-Fr 09:00-17:00): it is on the square outside.
    assert "open_issues" not in after
    assert "caveats" not in out["response"].lower() and "09:00-17:00" not in out["response"]
    assert "**Updated days 1, 4 and 5.**" in out["response"]
    # Kept with the plan for the next edit and for "continue".
    assert after["time_rules"] == schemas.time_rules(RULES)
    assert after["sunset"]["1"] == "15:54" and after["sunset"]["4"] == "15:55"


def _booked_day4(plan):
    """Day 4 with its afternoon booked (shopping on Váci Street, 15:00-18:00) instead of free:
    code finds no time within the hour after sunset, and no swap keeps the market after it, so
    the editor has to rearrange the day."""
    plan["days"][3]["items"][3] = dict(plan["days"][3]["items"][3], duration_min=180,
                                       name="Shopping on Váci Street", venue="Váci Street")
    return plan


def test_a_change_left_undone_is_named_with_why_and_continue_does_it(patched_agent,
                                                                     monkeypatch):
    plan = _booked_day4(_itinerary())
    why = {"day": 4, "name": "Visit St Stephen's Basilica Christmas Market",
           "reason": "I kept it in the morning, when it is quieter"}
    # On "continue" the editor is asked about day 4 only, and swaps the market and shopping.
    day4 = _at(_at(_at(_items(plan, 4), "Basilica", "16:00"), "Shopping", "09:00"),
               "Coffee", "12:00")
    calls = _install(patched_agent, monkeypatch,
                     [_first_pass(plan), _reply(plan, {}, unresolved=[why]),
                      _reply(plan, {4: day4}, rules=[])])

    out = patched_agent.module.run_agent(CONVERSATION,
                                         state={"profile": PROFILE,
                                                "plan": _booked_day4(_itinerary())})
    edited = out["state"]["plan"]
    asked = [u for m, u in calls if m == "editor"][1].split("do not yet meet")[1]
    assert DAY4_MARKET in asked.split("Conversation")[0]
    # Which activity, when, and why it is flagged; and that "continue" will work on it.
    assert edited["open_issues"] == [DAY4_MARKET]
    assert DAY4_MARKET in out["response"] and "Reply **continue**" in out["response"]
    assert ("Day 4: Visit St Stephen's Basilica Christmas Market — I kept it in the morning, "
            "when it is quieter.") in out["response"]

    seen = len(calls)
    nxt = patched_agent.module.run_agent(f"{CONVERSATION}\n{MARK}\nUser: continue",
                                         state=out["state"])
    fixed = nxt["state"]["plan"]
    assert nxt["branch"] == "resume"
    modules = [m for m, _ in calls[seen:]]
    assert modules.count("editor") == 1 and "other" not in modules   # no re-plan, no review
    assert DAY4_MARKET in next(u for m, u in calls[seen:] if m == "editor")
    # The shopping met the request at 15:00, so it keeps that time rather than the morning
    # the editor gave it; the market goes to the first time after it, pushing dinner back.
    assert _times(fixed, 4)[2:] == [("15:00", "Shopping on Váci Street"), ("18:00", BASILICA),
                                    ("20:00", "Dinner at a mid-range restaurant")]
    assert "open_issues" not in fixed and "caveats" not in nxt["response"].lower()
    assert [d for d in fixed["days"] if d["day"] != 4] == \
           [d for d in edited["days"] if d["day"] != 4]


def test_a_market_copied_or_replaced_by_the_editor_is_put_back(patched_agent, monkeypatch):
    """Live: the editor copied the Basilica market onto day 2's evening; told day 4's was then
    a repeat, it put "Budapest Christmas Fair at Basilica Park" on day 4 instead and dropped
    day 4's café and lunch, and returned all seven days."""
    before = _booked_day4(_itinerary())
    plan = _booked_day4(_itinerary())
    copied = dict(plan["days"][3]["items"][0], time="16:00")
    day1 = _at(_at(_at(_items(plan, 1), "Rest at the hotel", "", drop=True), "Lunch", "13:00"),
               "Vörösmarty", "16:00")
    day2 = _at(_items(plan, 2), "Free time", "", drop=True) + [copied]
    day5 = _at(_at(_items(plan, 5), "Karaván", "13:00"), "Coffee break", "14:45")
    invented = dict(copied, name="Visit Budapest Christmas Fair at Basilica Park",
                    venue="Basilica Park")
    day4 = [invented, _items(plan, 4)[-1]]
    day3 = _at(_items(plan, 3), "Lunch", "14:00")
    calls = _install(patched_agent, monkeypatch, [
        _reply(plan, {1: day1, 2: sorted(day2, key=lambda i: i["time"]), 5: day5}),
        _reply(plan, {n: (day4 if n == 4 else day3 if n == 3 else _items(plan, n))
                      for n in range(1, 8)})])

    out = patched_agent.module.run_agent(CONVERSATION,
                                         state={"profile": PROFILE, "plan": before})
    after = out["state"]["plan"]
    assert [m for m, _ in calls].count("editor") == 2
    assert after["days"][1] == before["days"][1]           # no copy, its free time back
    assert after["days"][2] == before["days"][2]           # not asked about: not changed
    # Day 4 as it was: the invented market off, its café, lunch and shopping back.
    assert after["days"][3] == before["days"][3]
    # Still at 09:30, so it is named as not done, and "continue" is offered for it.
    assert after["open_issues"] == [DAY4_MARKET]
    assert "Reply **continue**" in out["response"]


def test_putting_an_activity_back_must_not_make_any_new_clash():
    """Live: free time put back at 15:30 on day 2 ran into a market at 16:00, because the
    count of defects stayed the same (it no longer ran into dinner)."""
    from agent import agent as A
    before = schemas.validate_draft_plan({**_itinerary(), "time_rules": RULES})
    day2 = before["days"][1]["items"]                       # free time 15:30-17:30
    market = {"time": "16:00", "name": "Evening walk", "venue": "Danube Promenade",
              "venue_from": "", "duration_min": 90, "cost_eur": 0, "note": ""}
    after = copy.deepcopy(before)
    after["days"][1]["items"] = [day2[0], day2[1], day2[2], market,
                                 dict(day2[3], time="17:30"), day2[4]]   # into dinner at 18:30
    kept = A._keep_in_place(before, after, PROFILE)
    assert kept["days"][1]["items"] == after["days"][1]["items"]


def test_free_time_the_edit_added_gives_way_to_what_already_fit():
    """Live, on the saved itinerary: the editor moved day 1's market from 16:00 to 15:54 and
    day 2's lunch from 14:00 to 14:45, both already fine, and filled in with free time of its
    own, which then stood in the way of putting them back."""
    from agent import agent as A
    saved = schemas.validate_draft_plan({**copy.deepcopy(FIXTURE["plan"]), "time_rules": RULES,
                                         "sunset": {"1": "15:54", "2": "15:54"}})

    def filler(time_, minutes, name, venue):
        return {"time": time_, "name": name, "venue": venue, "venue_from": "",
                "duration_min": minutes, "cost_eur": 0, "note": "Take it easy."}
    after = copy.deepcopy(saved)
    d1, d2 = after["days"][0]["items"], after["days"][1]["items"]
    after["days"][0]["items"] = [d1[0], d1[1], d1[2], dict(d1[3], time="15:54"),
                                 filler("17:54", 90, "Free time or early rest",
                                        "hotel neighbourhood"), dict(d1[4], time="19:24")]
    after["days"][1]["items"] = [d2[0], filler("12:00", 90, "Free time or light walk",
                                               "city centre"),
                                 dict(d2[1], time="13:30"), dict(d2[2], time="14:45"),
                                 dict(d2[3], time="16:30"), d2[4]]
    kept = A._keep_in_place(saved, A._same_activities(saved, after), PROFILE)
    assert kept["days"][:2] == saved["days"][:2]


def test_a_day_that_already_fit_goes_back_whole():
    """Live: the first pass rewrote day 3, which already fit (lunch at 13:00, no market), with
    the thermal bath at 18:00 and dinner at 20:30. Neither could go back alone: the bath at
    15:30 left a gap before the late dinner."""
    from agent import agent as A
    saved = schemas.validate_draft_plan({**copy.deepcopy(FIXTURE["plan"]), "time_rules": RULES})
    after = copy.deepcopy(saved)
    museum, lunch, bath, dinner = after["days"][2]["items"]
    after["days"][2]["items"] = [museum, lunch,
                                 {"time": "14:30", "name": "Free time in city centre",
                                  "venue": "city centre", "venue_from": "", "duration_min": 210,
                                  "cost_eur": 0, "note": "Wander."},
                                 dict(bath, time="18:00"), dict(dinner, time="20:30")]
    kept = A._keep_in_place(saved, A._same_activities(saved, after), PROFILE)
    assert kept["days"][2] == saved["days"][2]


def test_a_reason_that_only_restates_the_request_is_not_shown(patched_agent, monkeypatch):
    """Live, the second pass left day 5's lunch at 12:00 and gave as its reason "Needs to be
    moved to 13:00 or later to meet lunch timing rule"."""
    plan = _booked_day4(copy.deepcopy(FIXTURE["plan"]))
    noise = {"day": 4, "name": BASILICA,
             "reason": "Needs to be moved to 15:55 or later to meet the Christmas market rule"}
    _install(patched_agent, monkeypatch, [_reply(plan, {}), _reply(plan, {}, unresolved=[noise])])
    out = patched_agent.module.run_agent(CONVERSATION, state={"profile": PROFILE, "plan": plan})
    assert out["state"]["plan"]["open_issues"] == [DAY4_MARKET]
    assert DAY4_MARKET in out["response"] and "market rule" not in out["response"]


def test_the_saved_itinerary_gets_days_4_and_5_fixed(patched_agent, monkeypatch):
    """The itinerary as saved after the live turns, with the same edit sent again. The editor
    does nothing, as in a live run that changed only day 2: code moves day 4's market and day
    5's lunch, and nothing else."""
    plan = copy.deepcopy(FIXTURE["plan"])
    calls = _install(patched_agent, monkeypatch, [_reply(plan, {})])
    out = patched_agent.module.run_agent(CONVERSATION, state={"profile": PROFILE, "plan": plan})
    after = out["state"]["plan"]
    assert [m for m, _ in calls] == ["intake", "editor"]
    assert _without_departure_note([d for d in after["days"] if d["day"] not in (4, 5)]) == \
        _without_departure_note([d for d in plan["days"] if d["day"] not in (4, 5)])
    assert ("16:00", BASILICA) in _times(after, 4) and ("13:00", KARAVAN) in _times(after, 5)
    assert "open_issues" not in after
    assert "**Updated days 4 and 5.**" in out["response"]


def test_an_edit_with_nothing_to_change_says_so(patched_agent, monkeypatch):
    plan = copy.deepcopy(FIXTURE["plan"])
    plan["days"][3]["items"] = _at(_at(_items(plan, 4), "Basilica", "16:00"), "Free time",
                                   "09:30")
    plan["days"][4]["items"] = _at(_at(_items(plan, 5), "Karaván", "13:00"), "Coffee break",
                                   "14:45")
    calls = _install(patched_agent, monkeypatch, [_reply(plan, {})])
    out = patched_agent.module.run_agent(CONVERSATION, state={"profile": PROFILE, "plan": plan})
    assert [m for m, _ in calls] == ["intake", "editor"]
    assert "Nothing needed to change" in out["response"]
    assert "could not apply" not in out["response"]
    assert _without_departure_note(out["state"]["plan"]["days"]) == \
        _without_departure_note(plan["days"])


# --- "continue" however it is typed -----------------------------------------------------------
@pytest.mark.parametrize("said", ["continue", "Continue.", "contniue", "continu", "go ahead",
                                  "yes"])
def test_continue_reaches_the_fix_when_there_is_something_to_fix(patched_agent, monkeypatch,
                                                                 said):
    """Live, the turn after the edit reached the editor instead, which re-applied the request
    to day 1 only."""
    plan = schemas.validate_draft_plan({**copy.deepcopy(FIXTURE["plan"]), "time_rules": RULES,
                                        "sunset": {"4": "15:55", "5": "15:55"},
                                        "open_issues": [DAY4_MARKET, DAY5_LUNCH]})
    day4 = _at(_at(_items(plan, 4), "Basilica", "16:00"), "Free time", "09:30")
    day5 = _at(_at(_items(plan, 5), "Karaván", "13:00"), "Coffee break", "14:45")
    _install(patched_agent, monkeypatch, [_reply(plan, {4: day4, 5: day5}, rules=[])])
    out = patched_agent.module.run_agent(f"{CONVERSATION}\n{MARK}\nUser: {said}",
                                         state={"profile": PROFILE, "plan": plan})
    assert out["branch"] == "resume" and "open_issues" not in out["state"]["plan"]


def test_a_bare_yes_is_not_a_continue_when_nothing_is_outstanding(patched_agent, monkeypatch):
    plan = copy.deepcopy(FIXTURE["plan"])
    _install(patched_agent, monkeypatch, [_reply(plan, {})])
    out = patched_agent.module.run_agent(f"{CONVERSATION}\n{MARK}\nUser: yes",
                                         state={"profile": PROFILE, "plan": plan})
    assert out["branch"] == "revise"


# --- The checks on their own ------------------------------------------------------------------
def _sunsets():
    on = dates.day_dates(PROFILE)
    return {n: dates.sunset(d, BUDAPEST["lat"], BUDAPEST["lon"], BUDAPEST["timezone"])
            for n, d in on.items()}


def test_sunset_in_budapest_that_week():
    sun = _sunsets()
    assert audit._hhmm(sun[1]) == "15:54" and audit._hhmm(sun[7]) == "15:56"
    # Summer time is on the local clock too; no timezone, no sunset.
    assert audit._hhmm(dates.sunset(datetime.date(2027, 6, 21), 47.49835, 19.04045,
                                    "Europe/Budapest")) == "20:44"
    assert dates.sunset(datetime.date(2027, 12, 20), 47.5, 19.0, "") is None
    assert dates.sunset(datetime.date(2027, 12, 20), 78.2, 15.6, "Arctic/Longyearbyen") is None


def test_13_00_is_allowed_and_sunset_is_the_minute_it_sets():
    rules = schemas.time_rules(RULES)
    sun = _sunsets()
    lunch = {"time": "13:00", "name": "Lunch", "venue": "city centre", "duration_min": 90}
    market = {"time": "15:54", "name": "Vörösmarty Square Christmas Market",
              "venue": "Vörösmarty square", "duration_min": 120}
    assert audit.meets_rules(lunch, 1, rules, sun)
    assert not audit.meets_rules(dict(lunch, time="12:59"), 1, rules, sun)
    assert audit.meets_rules(market, 1, rules, sun)
    assert not audit.meets_rules(dict(market, time="15:53"), 1, rules, sun)
    # The food market is not a Christmas market, and a note about lunch is not a lunch.
    assert audit.meets_rules({"time": "10:00", "name": "Lunch at Central Market Hall (food "
                              "market)", "venue": "Central Market Hall"}, 1, rules[1:], sun)
    assert audit.meets_rules({"time": "10:00", "name": "Free time", "venue": "hotel",
                              "note": "Rest before lunch."}, 1, rules, sun)


def test_a_day_that_cannot_fit_it_is_explained_not_sent_back():
    """Day 7 ends with the 10:15 transfer for the 14:00 flight: a market there cannot be
    after sunset, so it is said once, with why, and is not an open issue."""
    plan = schemas.validate_draft_plan(FIXTURE["plan"])
    plan["days"][6]["items"].insert(1, {"time": "09:00", "name": "Christmas market stroll",
                                        "venue": "Vörösmarty square", "venue_from": "",
                                        "duration_min": 60, "cost_eur": 0, "note": ""})
    found, impossible = audit.time_rule_findings(plan, schemas.time_rules(RULES), _sunsets(),
                                                 plan["opening_hours"], PROFILE)
    assert found == [DAY4_MARKET, DAY5_LUNCH]
    assert impossible == [("Day 7: 'Christmas market stroll' stays at 09:00 — you asked for "
                           "Christmas markets after sunset where possible, but you leave for "
                           "Budapest Airport at 10:15.")]


def test_a_christmas_market_is_not_held_to_the_churchs_hours():
    """Live: "Day 2: on Saturday, 'Visit St Stephen's Basilica Christmas Market' is
    18:30-20:00 but St. Stephen's Basilica is open 09:00-13:00 on Saturdays." """
    plan = schemas.validate_draft_plan(FIXTURE["plan"])
    hours = plan["opening_hours"]
    market = {"time": "18:30", "name": BASILICA, "venue": "St. Stephen's Basilica",
              "venue_from": "", "duration_min": 90, "cost_eur": 0, "note": ""}
    church = dict(market, name="Visit St. Stephen's Basilica")
    plan["days"][1]["items"].append(market)
    assert audit.check_opening_hours(plan, hours, PROFILE) == []
    plan["days"][1]["items"][-1] = church
    assert audit.check_opening_hours(plan, hours, PROFILE) == [
        ("Day 2: on Saturday, 'Visit St. Stephen's Basilica' is 18:30-20:00 but St. Stephen's "
         "Basilica is open 09:00-13:00 on Saturdays.")]


def test_timing_rules_are_read_and_merged():
    assert schemas.time_rules([
        {"what": "lunch", "not_before": "1:00 PM"},
        {"what": "Christmas markets", "not_before": "after sunset", "preferred": "true"},
        {"what": "dinner", "not_before": "1"},               # not a time of day
        {"what": "", "not_before": "13:00"}]) == [
        {"what": "lunch", "not_before": "13:00", "not_after": "", "preferred": False},
        {"what": "Christmas markets", "not_before": "sunset", "not_after": "",
         "preferred": True}]
    from agent import agent as A
    rules = schemas.time_rules(RULES)
    later = schemas.time_rules([{"what": "Lunch", "not_before": "12:30"},
                                {"what": "Christmas market", "not_before": ""}], keep_empty=True)
    assert A._merge_rules(rules, later) == [later[0]]       # replaced, and lifted
    assert A._merge_rules(rules, []) == rules               # an edit about something else
