"""What the traveller asked for reaches the plan, and is checked in it.

Live: "We want to visit Christmas markets, enjoy good food, and spend time in cozy cafés" was
summarised by intake as style "food, culture" in 9 of 10 tries. The planner and the reviewer
saw only the summary, and a December week in Budapest came back with two food markets and no
Christmas market.
"""
import copy
import json
import time
from unittest.mock import patch

import pytest
from test_continue_repeats_and_checkin import _continue
from test_day_and_place_checks import PASS, _done, _plan, _run
from test_departure_continue_daytrip import WEEK, _item

from agent import audit, places
from agent.schemas import compact_profile, validate_draft_plan, validate_profile

REQUEST = ("My husband and I are planning a trip to Budapest from December 17 to 23, 2027.\n"
           "We want to visit Christmas markets, enjoy good food, and spend time in cozy cafés.")
WISHES = ["visit Christmas markets", "enjoy good food", "spend time in cozy cafés"]
ASKED = dict(WEEK, priorities=WISHES, request=REQUEST)
MISSING = ('You asked for "visit Christmas markets", but nothing in the itinerary is scheduled '
           "for it.")
TOWNS = places.town_words("Budapest")


def _d(n, *items):
    return {"day": n, "title": f"Day {n}", "town": "Budapest", "items": list(items)}


def _stop(time_, name, venue):
    return _item(time_, name, 90, venue, 5)


def _week(day3=None):
    """Seven days with food markets, cafés and meals — and no Christmas market."""
    sights = ["Great Market Hall", "Buda Castle", "Matthias Church", "Gellért Hill",
              "Margaret Island", "Vajdahunyad Castle", "Heroes' Square"]
    days = [_d(n, _stop("11:00", f"Visit {v}", v), _item("12:30", "Lunch", 60, "District V", 15),
               _item("14:00", "Coffee in a cozy café", 60, "District VII", 6))
            for n, v in enumerate(sights, 1)]
    if day3:
        days[2]["items"][0] = day3
    return _plan(*days)


MARKET = _stop("11:00", "Visit the Christmas market at St. Stephen's Basilica",
               "St. Stephen's Basilica")


# --- The traveller's own words ---------------------------------------------------------------
def test_every_line_the_traveller_wrote_is_kept(patched_agent):
    mod = patched_agent.module
    card = "Agent: **Here's your trip so far**\n\n- **Days:** 7\n\nDoes this look right?"
    talk = f"User: {REQUEST}\n{card}\nUser: We also love thermal baths.\n{card}\nUser: yes"
    assert mod._traveller_words(talk) == REQUEST + "\nWe also love thermal baths."
    # An earlier trip in the same conversation is not part of this one.
    earlier = ("User: 3 days in Kyoto, temples.\nAgent: [delivered an itinerary — the current "
               "plan is supplied separately]\nUser: continue\n")
    assert mod._traveller_words(earlier + talk).startswith("My husband and I")
    assert mod._traveller_words("") == ""


def test_intake_is_told_to_keep_requests_and_the_card_shows_them(patched_agent):
    mod = patched_agent.module
    seen = []

    def fake(msgs, **kw):
        seen.append(msgs[0]["content"])
        return {"profile": ASKED, "confirmed": False, "question": ""}
    with patch.object(mod, "_chat_json", fake):
        prof = validate_profile(mod._profile(f"User: {REQUEST}")["profile"])
    assert "EVERY place or experience the traveller asks for" in seen[0]
    assert "Never reduce such a request to a style word alone" in seen[0]
    card = mod._confirmation_message(prof)
    assert ("- **You asked for:** visit Christmas markets, enjoy good food, spend time in cozy "
            "cafés") in card


def test_planner_reviewer_and_replacements_get_the_request(patched_agent):
    mod = patched_agent.module
    assert validate_profile(ASKED)["request"] == REQUEST        # survives being stored
    assert "request" not in compact_profile(ASKED)              # introduced where it is used
    context = mod._trip_context(ASKED)
    assert REQUEST in context and "in their own words" in context
    assert "They asked for each of these: visit Christmas markets; enjoy good food" in context
    assert mod._trip_context(WEEK).count("asked for") == 0
    seen = []
    with patch.object(mod, "_chat_json", lambda m, **k: (seen.append(m[-1]["content"]), PASS)[1]):
        mod._reflect(ASKED, _week(MARKET), [], run_id="t")
        mod._suggest_replacements(_week(), ASKED, [], {}, [])
    assert REQUEST in seen[0] and "leaves out or contradicts" in seen[0]
    assert json.loads(seen[1])["their_request"] == REQUEST


# --- The check -------------------------------------------------------------------------------
@pytest.mark.parametrize("wish, name, venue, note, served", [
    ("visit Christmas markets", "Visit Great Market Hall", "Great Market Hall", "", False),
    ("visit Christmas markets", "Dinner", "District V", "Near the Christmas market.", False),
    ("visit Christmas markets", "Christmas Market at Vörösmarty Square", "Vörösmarty Square", "",
     True),
    ("visit Christmas markets", "Explore the Advent market", "Óbuda", "", True),
    ("spend time in cozy cafés", "Free time", "Jewish Quarter", "Relax in a café.", True),
    ("enjoy good food", "Dinner", "District V", "", True),
    ("eat well", "Visit Buda Castle", "Buda Castle", "", False),
    ("a Danube river cruise", "Evening Danube cruise", "Danube", "", True),
    ("soak in thermal baths", "Relax at Széchenyi Baths", "Széchenyi Thermal Bath", "", True),
    ("see some churches", "Visit St. Stephen's Basilica", "St. Stephen's Basilica", "", True),
    ("hear live fado", "Fado night in Alfama", "Alfama", "", True),
    ("hear live fado", "Dinner", "Alfama", "", False),
    ("visit Buda Castle and the Fisherman's Bastion", "Visit Buda Castle", "Buda Castle", "",
     False),
    ("relaxed sightseeing days", "Dinner", "District V", "", True)])    # nothing to check
def test_whether_an_item_is_what_was_asked_for(wish, name, venue, note, served):
    plan = {"days": [{"day": 1, "items": [{"name": name, "venue": venue, "note": note}]}]}
    assert (audit.check_requests(plan, [wish], TOWNS) == []) is served


def test_the_live_itinerary_is_caught(patched_agent):
    assert patched_agent.module._missing_requests(_week(), ASKED) == [MISSING]
    assert patched_agent.module._missing_requests(_week(MARKET), ASKED) == []


def test_a_repeated_stops_slot_goes_to_a_missing_request_first(patched_agent):
    """Live, a plan with both was rewritten whole to fit the market in, leaving a gap."""
    mod = patched_agent.module
    plan = _week()
    plan["days"][4]["items"][0] = _stop("11:00", "Visit Buda Castle", "Buda Castle")
    issues = mod._duplicate_stops(plan, ASKED) + [MISSING]
    plan = validate_draft_plan({**plan, "open_issues": issues})
    # As the model names it. A seasonal market is not on the map; the square it is held in is.
    market = {"name": "Visit the Christmas market at Vörösmarty Square", "cost_eur": 0,
              "venue": "Vörösmarty Square Christmas Market", "note": "Stalls and mulled wine."}
    assert mod._held_at("Great Market Hall", ASKED) == "Great Market Hall"
    with patch.dict(WEEK, ASKED):
        saved, _, calls, asked = _continue(
            mod, plan, [[market, "Memento Park"]],
            maps={"Vörösmarty Square Christmas Market": None})
    assert asked[0]["not_scheduled_yet"] == ["visit Christmas markets"]
    assert saved["days"][4]["items"][0]["name"] == market["name"]
    assert saved["days"][4]["items"][0]["venue"] == "Vörösmarty Square"
    assert calls == ["suggest"] and "open_issues" not in saved          # no rewrite needed
    assert [d for d in saved["days"] if d["day"] != 5] == [d for d in plan["days"]
                                                           if d["day"] != 5]


# --- Through planning, "continue" and edits -----------------------------------------------------
def test_a_plan_without_it_goes_to_the_repair(patched_agent):
    mod = patched_agent.module
    out, prompts, _ = _run(
        mod, ASKED, critic=lambda n, p: PASS,
        planner=lambda n, p: _done(_week(MARKET) if "Defects to fix" in p else _week()))
    repair = next(p for p in prompts["planner"] if "Defects to fix" in p)
    assert json.dumps(MISSING)[1:-1] in repair and "labelled plainly as that" in repair
    saved = out["state"]["plan"]
    assert "open_issues" not in saved and "You asked for" not in out["response"]


def test_when_the_repair_does_not_add_it_the_traveller_is_told(patched_agent):
    mod = patched_agent.module
    out, _, _ = _run(mod, ASKED, planner=lambda n, p: _done(_week()), critic=lambda n, p: PASS)
    assert out["state"]["plan"]["open_issues"] == [MISSING] and MISSING in out["response"]
    # "continue" then puts it in, with the request still at hand.
    plan = out["state"]["plan"]
    prompts = []
    with patch.object(mod, "_prices_for", lambda *a: None), \
         patch.object(mod, "_safe_geocode", lambda x: None), \
         patch.object(mod, "run_tool", lambda *a: {"status": "error"}), \
         patch.object(mod, "venue_status_sources", lambda *a: []), \
         patch.object(mod, "_chat_json", lambda m, **k: (
             prompts.append(m[-1]["content"]),
             PASS if "Reflection Layer" in m[0]["content"] else _done(_week(MARKET)))[1]):
        saved, response = mod._resume_fix(ASKED, plan, [MISSING], [], "t",
                                          time.monotonic() + 300)
    assert REQUEST in prompts[0] and "open_issues" not in saved and MISSING not in response


def test_a_repair_that_loses_it_is_reported_but_an_edit_is_the_travellers(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan({**_week(MARKET), "open_issues": ["Day 6 feels empty."]})
    with patch.dict(WEEK, ASKED):            # _continue runs with WEEK
        saved, _, _, _ = _continue(mod, plan, [[]], rewrite=_week())
        assert MISSING in saved["open_issues"]
    # They take the market out themselves: no warning now, nor on the next "continue".
    edited, _ = mod._apply_patch(plan, {"days": [_week()["days"][2]]})
    edited = mod._reverify_open_issues(plan, edited, ASKED)
    assert edited["open_issues"] == ["Day 6 feels empty."]
    with patch.dict(WEEK, ASKED):
        saved, _, _, _ = _continue(mod, edited, [[]], rewrite=_week())
        assert "open_issues" not in saved
    # And an edit that adds it settles the warning.
    old = validate_draft_plan({**_week(), "open_issues": [MISSING]})
    added, _ = mod._apply_patch(old, {"days": [_week(MARKET)["days"][2]]})
    assert "open_issues" not in mod._reverify_open_issues(old, added, ASKED)


def test_the_christmas_market_at_a_sight_is_not_a_repeat_of_the_sight(patched_agent):
    """Both are at the basilica; replacing the second would take the Christmas market out."""
    mod = patched_agent.module
    plan = _week(MARKET)
    plan["days"][0]["items"][0] = _stop("11:00", "Visit St. Stephen's Basilica",
                                        "St. Stephen's Basilica")
    assert mod._duplicate_stops(plan, ASKED) == []
    again = copy.deepcopy(plan)
    again["days"][4]["items"][0] = dict(MARKET)                 # the same market twice is one
    assert [d[:5] for d in mod._duplicate_stops(again, ASKED)] == ["Day 5"]


def test_the_request_is_saved_with_the_trip(patched_agent, scripted_chat):
    mod = patched_agent.module
    intake = {"profile": dict(WEEK, days=2, when="", priorities=["temples"]), "confirmed": True,
              "question": "", "intent": "replace"}
    patched_agent.install(scripted_chat(intake=intake))
    out = mod.run_agent(f"User: {REQUEST}\nAgent: Does this look right?\nUser: yes")
    assert out["branch"] == "plan" and out["state"]["profile"]["request"] == REQUEST
