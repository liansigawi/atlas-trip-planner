"""The itinerary on screen is the saved plan. Regression tests from the live Budapest run.

On 2026-12-15 a model wrote the itinerary text from the saved plan on every turn, and three
things went wrong. Each is pinned here against the plan that run actually saved
(tests/fixtures/budapest_run.json):

  1. Day 1 had a 17:00-19:00 gap that the critic flagged, yet the same reply showed
     "17:00-19:00 free time", a block the saved plan never contained.
  2. After day 2 was edited, the warning about that day 1 gap disappeared, though the gap
     was still in the saved plan.
  3. Day 3 was identical in the saved data before and after the edit, but its admission
     wording changed from "museum entry fees apply" to "museum entry included".
"""
import copy
import json
import os
import re

import pytest

from agent import agent as A

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "budapest_run.json")
TRANSCRIPT = ("User: 3 days in Budapest\nAgent: [delivered an itinerary — the current plan is "
              "supplied separately]\nUser: Day 2 feels rushed, please make it slower.")

# What the model formatter did in the live run, replayed: it rendered the plan's places but
# added a free-time block the plan does not have and reworded day 3's admission note. Every
# pipeline test below is wired to it, so the tests fail if model-written text ever reaches
# the screen again — with the code renderer it is never called.
REPLAYED_FORMATTER = (
    "# 3-day itinerary — Budapest\n\n"
    "## Day 1 — Local Markets and Danube Promenade\n"
    "- **10:00** — Hold Street Market\n- **15:00** — Danube Promenade\n"
    "- **17:00** — Free time to relax or explore more on your own before dinner.\n"
    "- **19:00** — Dinner in city center\n\n"
    "## Day 2 — Markets and Scenic Views from Buda\n- **10:00** — Fény Street Market\n\n"
    "## Day 3 — Markets and Castle District Exploration\n"
    "- **13:00** — Buda Castle and Matthias Church\n"
    "  - Explore castle grounds and visit Matthias Church; museum entry included.\n")


@pytest.fixture
def run():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def _days(text):
    """{day number: that day's rendered section}, without the trip total that follows the
    last day (it changes whenever any day's cost does)."""
    body = re.split(r"(?m)^(?:\*\*Total:|_Costs were not worked out)", text)[0]
    parts = re.split(r"(?m)^## Day (\d+)", body)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _revise(patched_agent, scripted_chat, run, patch, advice=None):
    """Run the real revise branch on the saved Budapest plan, with a scripted editor."""
    intake = {"profile": run["profile"], "confirmed": True, "question": "", "intent": "revise"}
    patched_agent.install(scripted_chat(intake=intake, editor_reply=json.dumps(patch),
                                        formatter_reply=REPLAYED_FORMATTER))
    plan = copy.deepcopy(run["plan_before_edit"])
    if advice:
        plan["advice"] = list(advice)
    state = {"profile": run["profile"], "plan": plan}
    out = patched_agent.module.run_agent(TRANSCRIPT, state=state)
    assert out["branch"] == "revise"
    return out


def _first_display(patched_agent, scripted_chat, run):
    """What the itinerary turn displayed: _deliver is the tail of the planning branch."""
    patched_agent.install(scripted_chat(formatter_reply=REPLAYED_FORMATTER))
    return A._deliver(run["profile"], copy.deepcopy(run["plan_before_edit"]), [], "t", None, [])


# ---- 1. Only what the plan contains is shown ---------------------------------------
def test_a_gap_is_not_shown_as_free_time(patched_agent, scripted_chat, run):
    day1 = _days(_first_display(patched_agent, scripted_chat, run))[1]
    assert "free time" not in day1.lower()
    # The promenade ends at 17:00 and dinner is at 19:00. Nothing is scheduled in between,
    # so nothing is shown at 17:00.
    assert "**17:00**" not in day1


def test_every_item_is_shown_with_its_saved_values(patched_agent, scripted_chat, run):
    plan = run["plan_before_edit"]
    text = _first_display(patched_agent, scripted_chat, run)
    for day in plan["days"]:
        section = _days(text)[day["day"]]
        for it in day["items"]:
            assert f"**{it['time']}**" in section
            assert it["name"] in section
            assert A._escape_tildes(it["note"]) in section, f"note reworded: {it['name']}"
            assert f"{it['duration_min']} min · €{it['cost_eur']} per person" in section
    assert A._place_url("Lehel Market", "Budapest") in text        # map links come along


def test_free_time_is_shown_when_the_plan_contains_it(run):
    plan = copy.deepcopy(run["plan_before_edit"])
    plan["days"][0]["items"].insert(4, {
        "time": "17:00", "name": "Free time", "venue": "", "venue_from": "",
        "duration_min": 120, "cost_eur": 0, "note": "Rest at the hotel before dinner."})
    assert "**17:00** — Free time" in _days(A._render_plan(run["profile"], plan))[1]


# ---- 2. Open issues stay on screen until they are resolved -------------------------
def test_the_day_1_gap_is_still_flagged_after_day_2_is_edited(patched_agent, scripted_chat,
                                                              run):
    gap = run["plan_before_edit"]["open_issues"][0]
    out = _revise(patched_agent, scripted_chat, run, run["day2_patch"])

    response = out["response"]
    assert gap in response, "the day 1 warning disappeared after an edit to day 2"
    assert response.index(gap) < response.index("## Day 1")       # in the banner above
    assert "Reply **continue**" in response
    assert out["state"]["plan"]["open_issues"] == [gap]           # and still on record
    assert "**Updated day 2.** The other days are unchanged." in response


def test_an_edit_that_fills_the_gap_clears_the_warning(patched_agent, scripted_chat, run):
    day1 = copy.deepcopy(run["plan_before_edit"]["days"][0])
    day1["items"].insert(4, {
        "time": "17:00", "name": "Free time", "venue": "", "venue_from": "",
        "duration_min": 120, "cost_eur": 0, "note": "Rest at the hotel before dinner."})
    out = _revise(patched_agent, scripted_chat, run,
                  {"thought": "fill the gap", "summary": "Added free time.", "days": [day1]})

    assert "open_issues" not in out["state"]["plan"]
    assert "unaccounted" not in out["response"]
    assert "**17:00** — Free time" in _days(out["response"])[1]


def test_a_gap_the_edit_creates_is_flagged(patched_agent, scripted_chat, run):
    """Recomputed, so honesty runs both ways: an edit can add a defect as well as fix one."""
    day2 = copy.deepcopy(run["day2_patch"]["days"][0])
    day2["items"][1]["time"] = "15:00"           # market ends 12:00 -> a 180 min hole
    out = _revise(patched_agent, scripted_chat, run,
                  {"thought": "x", "summary": "x", "days": [day2]})
    issues = out["state"]["plan"]["open_issues"]
    assert run["plan_before_edit"]["open_issues"][0] in issues        # day 1: still there
    assert any(i.startswith("Day 2: 180 min unaccounted") for i in issues)


# ---- 3. A day nobody edited reads exactly as it did --------------------------------
def test_untouched_days_display_identically_after_an_edit(patched_agent, scripted_chat, run):
    first = _first_display(patched_agent, scripted_chat, run)
    after = _revise(patched_agent, scripted_chat, run, run["day2_patch"])["response"]
    before_days, after_days = _days(first), _days(after)

    # The admission wording that drifted from "fees apply" to "included" is the saved note,
    # on both turns.
    for days in (before_days, after_days):
        assert "museum entry \\~€8 each" in days[3]
        assert "included" not in days[3]
    assert before_days[1] == after_days[1]
    assert before_days[3] == after_days[3]
    assert before_days[2] != after_days[2]


# ---- 4. "Good to know" tips are saved with the plan and re-checked after an edit ---
# The day 2 edit keeps the market, the hill, the bastion and dinner, and removes the coffee
# break below Gellért Hill.
TIPS = [
    "April weather in Budapest is changeable; pack a light rain jacket.",        # general
    "Buda Castle grounds are free to walk, but the museums inside are ticketed.",  # day 3
    "Fisherman's Bastion's upper terraces charge a small fee in the daytime.",   # day 2
    "Gellért Hill has few cafés, so the coffee break below the hill is where to "
    "refill water.",                                                             # day 2
    "Fisherman's Bastion and Buda Castle are a five-minute walk apart.",         # days 2+3
]


def _banner(response):
    return response[:response.index("# 3-day itinerary")]


def test_tips_are_saved_with_a_new_plan(patched_agent, scripted_chat):
    tip = "Book the thermal baths ahead at weekends."
    base = scripted_chat()

    def chat(messages, **kw):
        if "Reflection Layer" in messages[0]["content"]:
            return json.dumps({"verdict": "PASS", "must_fix": [], "be_aware": [tip],
                               "fixes": []})
        return base(messages, **kw)

    patched_agent.install(chat)
    out = patched_agent.module.run_agent("User: 2 days in Kyoto\nUser: yes")
    assert out["state"]["plan"]["advice"] == [tip]
    assert "Good to know" in out["response"] and tip in out["response"]


def test_tips_stay_visible_after_the_day_2_edit(patched_agent, scripted_chat, run):
    """The live run lost every tip on the first edit: they were never saved with the plan."""
    patch = dict(run["day2_patch"], tips=[{"id": 2, "verdict": "keep"},
                                          {"id": 3, "verdict": "drop"}])
    out = _revise(patched_agent, scripted_chat, run, patch, advice=TIPS)

    saved = out["state"]["plan"]["advice"]
    assert saved == [TIPS[0], TIPS[1], TIPS[2], TIPS[4]]
    for tip in saved:
        assert tip in _banner(out["response"]), f"tip not shown after the edit: {tip}"
    # The tip about the removed coffee break was re-checked and no longer applies.
    assert TIPS[3] not in out["response"]


def test_only_tips_about_changed_activities_are_rechecked(patched_agent, scripted_chat, run):
    """A verdict about a day the edit did not reach is ignored, including a tip that is
    about a changed day AND an untouched one: it still applies to the untouched day."""
    patch = dict(run["day2_patch"], tips=[{"id": i, "verdict": "drop"} for i in range(5)])
    saved = _revise(patched_agent, scripted_chat, run, patch,
                    advice=TIPS)["state"]["plan"]["advice"]
    assert saved == [TIPS[0], TIPS[1], TIPS[4]]


def test_a_tip_about_a_removed_activity_is_dropped_without_a_verdict(patched_agent,
                                                                     scripted_chat, run):
    day2 = copy.deepcopy(run["day2_patch"]["days"][0])
    day2["items"] = [it for it in day2["items"] if it["venue"] != "Fisherman's Bastion"]
    saved = _revise(patched_agent, scripted_chat, run,
                    {"thought": "x", "summary": "x", "days": [day2]},
                    advice=TIPS)["state"]["plan"]["advice"]
    assert TIPS[2] not in saved          # its only activity is gone, so it cannot apply
    assert TIPS[3] in saved              # no verdict, and Gellért Hill is still in the plan
    assert TIPS[4] in saved              # no verdict, and Buda Castle is still in the plan


def test_a_tip_half_about_a_removed_activity_follows_the_editor(patched_agent,
                                                                scripted_chat, run):
    """From the live check: with the Bastion gone, "the Bastion and Buda Castle are a
    five-minute walk apart" no longer makes sense, though Buda Castle (day 3) was untouched.
    Seen live: the editor dropped it, and the untouched-day protection used to overrule it."""
    day2 = copy.deepcopy(run["day2_patch"]["days"][0])
    day2["items"] = [it for it in day2["items"] if it["venue"] != "Fisherman's Bastion"]
    saved = _revise(patched_agent, scripted_chat, run,
                    {"thought": "x", "summary": "x", "days": [day2],
                     "tips": [{"id": 4, "verdict": "drop"}, {"id": 1, "verdict": "drop"}]},
                    advice=TIPS)["state"]["plan"]["advice"]
    assert TIPS[4] not in saved
    assert TIPS[1] in saved              # only about untouched day 3: never re-checked


def test_a_tip_the_editor_corrects_is_replaced(patched_agent, scripted_chat, run):
    fixed = "Fisherman's Bastion's upper terraces are free after 19:00."
    patch = dict(run["day2_patch"], tips=[{"id": 2, "verdict": "rewrite", "text": fixed}])
    out = _revise(patched_agent, scripted_chat, run, patch, advice=TIPS)
    assert fixed in out["state"]["plan"]["advice"] and fixed in _banner(out["response"])
    assert TIPS[2] not in out["state"]["plan"]["advice"]


def test_tips_are_matched_to_activities_by_place_name(run):
    plan, links = run["plan_before_edit"], A._tip_links
    assert links(TIPS[0], plan, "Budapest") == set()                 # the city is not a place
    assert {d for d, _ in links(TIPS[3], plan, "Budapest")} == {2}   # accents ignored
    assert {d for d, _ in links(TIPS[4], plan, "Budapest")} == {2, 3}
    curly = "Fisherman’s Bastion is busiest at sunset."
    assert {d for d, _ in links(curly, plan, "Budapest")} == {2}
    assert links("Have lunch before noon.", plan, "Budapest") == set()   # meals are generic


# ---- The model formatter is still available, off by default ------------------------
def test_the_model_formatter_runs_only_when_switched_on(patched_agent, scripted_chat,
                                                        monkeypatch):
    patched_agent.install(scripted_chat())
    out = patched_agent.module.run_agent("User: 2 days in Kyoto\nUser: yes")
    assert "Output Formatter" not in [s["module"] for s in out["steps"]]

    monkeypatch.setattr(A, "ITINERARY_RENDERER", "llm")
    patched_agent.install(scripted_chat(formatter_reply="# Itinerary\n- **09:00** — Visit\n"))
    out = patched_agent.module.run_agent("User: 2 days in Kyoto\nUser: yes")
    assert "Output Formatter" in [s["module"] for s in out["steps"]]
