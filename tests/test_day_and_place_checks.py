"""Checks made in code after the planner's draft: the days, and the stops it did not look up.

Observed in live Budapest runs: a 3-day trip delivered with day 1 only, passed by the review;
and "Hold Street Market" (closed; the building now houses the Light Art Museum) put in day 3
straight from a web page, never looked up, never marked.
"""
import json
from unittest.mock import patch

from agent import audit, places
from agent.schemas import validate_draft_plan

THREE_DAYS = {"destination": "Budapest", "days": 3, "group": "couple", "budget": "mid-range"}


def _day(n, *names, town=None):
    items = [{"time": f"{9 + 2 * i:02d}:00", "name": name, "venue": name, "venue_from": "",
              "duration_min": 90, "cost_eur": 5, "note": "x"} for i, name in enumerate(names)]
    day = {"day": n, "title": f"Day {n}", "items": items}
    if town:
        day["town"] = town
    return day


def _plan(*days):
    return {"days": list(days),
            "total_cost_eur": sum(i["cost_eur"] for d in days for i in d["items"])}


# --- Every requested day, exactly once ----------------------------------------------------
def test_a_missing_day_is_caught():
    plan = _plan(_day(1, "Great Market Hall"))
    assert audit.check_days(plan, THREE_DAYS) == [
        "Day 2: missing — the trip has 3 days and the itinerary has no activities for day 2.",
        "Day 3: missing — the trip has 3 days and the itinerary has no activities for day 3."]
    assert audit.missing_days(plan, THREE_DAYS) == [2, 3]


def test_a_duplicated_day_is_caught():
    plan = _plan(_day(1, "A"), _day(2, "B"), _day(2, "C"), _day(3, "D"))
    assert audit.check_days(plan, THREE_DAYS) == [
        "Day 2: appears 2 times — each day must appear once."]
    assert audit.missing_days(plan, THREE_DAYS) == []


def test_an_empty_day_counts_as_missing_and_an_extra_day_is_caught():
    plan = _plan(_day(1, "A"), _day(2), _day(3, "C"), _day(4, "D"))
    assert audit.check_days(plan, THREE_DAYS) == [
        "Day 2: missing — the trip has 3 days and the itinerary has no activities for day 2.",
        "Day 4: outside the 3-day trip."]


def test_a_complete_plan_has_no_day_defects():
    assert audit.check_days(_plan(_day(1, "A"), _day(2, "B"), _day(3, "C")), THREE_DAYS) == []


def test_the_partial_label_is_shown_and_saved(patched_agent):
    mod = patched_agent.module
    plan = _plan(_day(1, "Great Market Hall"))
    assert mod._flag_partial(plan, THREE_DAYS) == [2, 3]
    assert plan["partial"] is True and plan["missing_days"] == [2, 3]
    text = mod._render_plan(THREE_DAYS, plan)
    assert text.splitlines()[2] == "**Partial itinerary — days 2 and 3 are missing.**"
    # Stored and reloaded, it still says so.
    assert validate_draft_plan(json.loads(json.dumps(plan)))["missing_days"] == [2, 3]
    # Once the days are there, the flag goes.
    whole = _plan(_day(1, "A"), _day(2, "B"), _day(3, "C"), )
    whole.update(partial=True, missing_days=[2, 3])
    assert mod._flag_partial(whole, THREE_DAYS) == []
    assert "partial" not in whole and "Partial" not in mod._render_plan(THREE_DAYS, whole)


# --- Through the pipeline -----------------------------------------------------------------
def _run(mod, profile, planner, critic, maps=None, sources=None):
    """One planning turn with scripted model replies and scripted lookups.

    `planner(n, prompt)` and `critic(n, prompt)` return each call's JSON; `maps` maps a
    venue to the maps_tool reply for it (default: a match); `sources` maps a venue to the
    web sources found on it.
    """
    calls = {"planner": 0, "critic": 0}
    prompts = {"planner": [], "critic": []}

    def fake_json(msgs, **kw):
        role = "critic" if "Reflection Layer" in msgs[0]["content"] else "planner"
        calls[role] += 1
        prompts[role].append(msgs[-1]["content"])
        return (critic if role == "critic" else planner)(calls[role], msgs[-1]["content"])

    def fake_tool(tool, tool_input):
        venue = tool_input.get("query")
        default = {"ok": True, "status": "match", "query": venue,
                   "near": tool_input.get("near"),
                   "place": {"name": venue, "lat": 47.5, "lon": 19.05, "open_hours": None}}
        return (maps or {}).get(venue, default)

    looked_up = []
    with patch.object(mod, "_chat_json", fake_json), \
         patch.object(mod, "run_tool", lambda t, i: (
             {"ok": True} if t == "search_tool"           # a search that finds nothing
             else (looked_up.append(dict(i)), fake_tool(t, i))[1])), \
         patch.object(mod, "venue_status_sources",
                      lambda venue, town="": (sources or {}).get(venue, [])), \
         patch.object(mod, "_safe_geocode", lambda x: {"lat": 47.5, "lon": 19.04}), \
         patch.object(mod, "_forecast_for", lambda *a: None), \
         patch.object(mod, "_prices_for", lambda *a: None), \
         patch.object(mod, "_apply_travel_times", lambda p, pr, c, r=None: (p, 0)), \
         patch.object(mod, "_profile", lambda *a, **k: {
             "profile": profile, "missing": [], "confirmed": True, "question": "",
             "intent": "replace"}):
        out = mod._run_turn("User: x\nAgent: Does this look right?\nUser: yes", [])
    return out, prompts, looked_up


def _done(plan):
    return {"thought": "done", "done": True, "draft_plan": plan}


PASS = {"verdict": "PASS", "must_fix": [], "be_aware": [], "fixes": []}


def test_a_missing_day_goes_to_the_fix_and_a_plan_still_missing_it_is_labelled_partial(
        patched_agent):
    """The run that delivered day 1 of 3: the review is told, the fix is asked to add the
    days, and when it does not, the itinerary says it is partial."""
    one_day = _plan(_day(1, "Great Market Hall"))
    out, prompts, _ = _run(patched_agent.module, THREE_DAYS,
                           planner=lambda n, p: _done(one_day),
                           critic=lambda n, p: PASS)

    assert "Day 2: missing" in prompts["critic"][0].split("VERIFIED defects")[1]
    assert "Day 2: missing" in prompts["planner"][1]                 # the fix was asked
    plan = out["state"]["plan"]
    assert plan["partial"] is True and plan["missing_days"] == [2, 3]
    assert any(i.startswith("Day 2: missing") for i in plan["open_issues"])
    assert "**Partial itinerary — days 2 and 3 are missing.**" in out["response"]


def test_a_fix_that_adds_the_missing_days_clears_the_flag(patched_agent):
    drafts = {1: _plan(_day(1, "Great Market Hall")),
              2: _plan(_day(1, "Great Market Hall"), _day(2, "Gellért Hill"),
                       _day(3, "Fisherman's Bastion"))}
    out, _, _ = _run(patched_agent.module, THREE_DAYS,
                     planner=lambda n, p: _done(drafts[min(n, 2)]),
                     critic=lambda n, p: PASS)
    plan = out["state"]["plan"]
    assert "partial" not in plan and "open_issues" not in plan
    assert "Partial itinerary" not in out["response"]


def test_a_partial_plan_is_still_labelled_after_an_edit(patched_agent, scripted_chat):
    """The editor cannot add days, so an edited partial plan is still partial."""
    mod = patched_agent.module
    profile = dict(THREE_DAYS, destination="Kyoto")
    plan = _plan(_day(1, "Fushimi Inari Taisha"), _day(2, "Kyoto National Museum"))
    intake = {"profile": profile, "confirmed": True, "question": "", "intent": "revise"}
    patched_agent.install(scripted_chat(intake=intake))
    out = mod.run_agent("User: make day 2 lighter", state={"profile": profile, "plan": plan})
    assert out["branch"] == "revise"
    assert out["state"]["plan"]["missing_days"] == [3]
    assert "**Partial itinerary — day 3 is missing.**" in out["response"]


# --- Each day's town ----------------------------------------------------------------------
def test_each_days_town_is_saved_and_survives_an_edit(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan(_plan(_day(1, "Great Market Hall", town="Budapest"),
                                     _day(2, "Eger Castle", town="Eger")))
    assert plan["days"][1]["town"] == "Eger"

    # The editor changes day 2 and does not repeat its town: it is kept.
    edited, _ = mod._apply_patch(plan, {"days": [{"day": 2, "items": [
        {"time": "10:00", "name": "Eger Castle", "venue": "Eger Castle", "duration_min": 120,
         "cost_eur": 8}]}]})
    assert edited["days"][1]["town"] == "Eger"
    # The editor moves the day somewhere else: the new town wins.
    moved, _ = mod._apply_patch(plan, {"days": [{"day": 2, "town": "Szentendre", "items": [
        {"time": "10:00", "name": "Skanzen", "venue": "Skanzen", "duration_min": 120,
         "cost_eur": 8}]}]})
    assert moved["days"][1]["town"] == "Szentendre"


# --- After the draft: the stops that still need a lookup ----------------------------------
def test_only_main_stops_that_still_need_a_lookup_are_checked_around_their_days_town(
        patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan(_plan(
        _day(1, "Great Market Hall", "Hold Street Market", "Hunyadi Square Market",
             "Lunch", "Jewish Quarter"),
        _day(2, "Train to Eger", "Eger Castle", town="Eger"),
        _day(3, "Basilica of Eger", "Eger Lyceum")))
    lookups = [  # what the planner looked up itself
        {"query": "Great Market Hall", "near": "Budapest", "status": "match",
         "name": "Great Market Hall"},
        {"query": "Hold Street Market", "near": "Budapest", "status": "no_match", "name": ""},
        {"query": "Basilica of Eger", "near": "Eger", "status": "match",
         "name": "Basilica of Eger"}]
    sent = []

    def fake_tool(tool, tool_input):
        sent.append((tool_input["query"], tool_input["near"]))
        return {"ok": True, "status": "no_match", "query": tool_input["query"]}

    with patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "venue_status_sources", lambda v, t="": []):
        mod._check_places(plan, THREE_DAYS, lookups, {})

    # Not the planner's own lookups, not the lunch, not the neighbourhood, not the train.
    # Day 2 is labelled Eger; day 3 is not, but the planner looked one of its stops up
    # around Eger, so that is its town too.
    assert sorted(sent) == [("Eger Castle", "Eger"), ("Eger Lyceum", "Eger"),
                            ("Hunyadi Square Market", "Budapest")]
    assert [lk["query"] for lk in lookups if lk.get("by") == "check"] == [q for q, _ in sent]


def test_a_stop_the_check_could_not_confirm_is_marked_and_searched_for(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan(_plan(_day(1, "Fény Street Market", "Gellért Hill")))
    lookups, evidence, searched = [], {}, []

    def fake_tool(tool, tool_input):
        status = "no_match" if tool_input["query"] == "Fény Street Market" else "match"
        return {"ok": True, "status": status, "query": tool_input["query"],
                "place": {"name": tool_input["query"]} if status == "match" else None}

    with patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "venue_status_sources",
                      lambda v, t="": searched.append(v) or [{"url": "u", "title": "t",
                                                               "content": "c"}]):
        mod._check_places(plan, {"destination": "Budapest", "days": 1}, lookups, evidence)

    assert searched == ["Fény Street Market"]               # sources only for the failure
    _, flagged = mod._mark_unconfirmed(plan, lookups, {"destination": "Budapest"})
    assert flagged == ["Fény Street Market"]


# --- Closed or changed use: only on a quote that holds up ---------------------------------
SOURCE = {"url": "https://lightart.example.org/history", "title": "The building",
          "content": "The Hold Street market hall closed in 2021 and now houses the Light "
                     "Art Museum, which opened in 2022."}
EVIDENCE = {"hold street market": {"venue": "Hold Street Market", "town": "Budapest",
                                   "sources": [SOURCE,
                                               {"url": "https://www.youtube.com/watch?v=1",
                                                "title": "Hold Street Market closed",
                                                "content": "Hold Street Market has "
                                                           "permanently closed."},
                                               {"url": "https://example.org/markets",
                                                "title": "Markets",
                                                "content": "Lehel Market is closed on "
                                                           "Sundays. Hold Street Market is "
                                                           "temporarily closed for "
                                                           "renovation."}]}}


def _claim(quote, url=SOURCE["url"], venue="Hold Street Market"):
    return {"venue": venue, "url": url, "quote": quote}


def test_a_closure_quoted_from_its_source_is_accepted(patched_agent):
    mod = patched_agent.module
    ok = mod._verified_closures([_claim("closed in 2021 and now houses the Light Art "
                                        "Museum")], EVIDENCE, "Budapest")
    assert [c["venue"] for c in ok] == ["Hold Street Market"]


def test_a_closure_claim_that_does_not_hold_up_removes_nothing(patched_agent):
    mod = patched_agent.module
    refused = [
        _claim("The market hall was demolished in 2019"),                 # not in the source
        _claim("Hold Street Market has permanently closed",
               url="https://www.youtube.com/watch?v=1"),                  # anyone can post
        _claim("Hold Street Market is temporarily closed for renovation",
               url="https://example.org/markets"),                        # not permanent
        _claim("closed in 2021 and now houses the Light Art Museum",
               url="https://elsewhere.example.org"),                      # not a source shown
        _claim("The Hold Street market hall closed in 2021",
               venue="Fény Street Market"),                               # no sources for it
    ]
    assert mod._verified_closures(refused, EVIDENCE, "Budapest") == []


def test_a_closed_stop_and_the_journey_to_it_are_removed(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan(_plan(_day(1, "Great Market Hall", "Walk to Hold Street Market",
                                          "Hold Street Market", "Gellért Hill")))
    walk = plan["days"][0]["items"][1]          # a journey's venue is where it ends
    walk.update(venue="Hold Street Market", venue_from="Great Market Hall")
    plan["days"][0]["items"][3]["venue_from"] = "Hold Street Market"
    out = mod._remove_closed(plan, [{"venue": "Hold Street Market", "town": "Budapest"}],
                             "Budapest")
    names = [i["name"] for i in out["days"][0]["items"]]
    assert names == ["Great Market Hall", "Gellért Hill"]
    assert out["days"][0]["items"][1]["venue_from"] == ""
    assert out["total_cost_eur"] == 10


# --- Not confirmed versus closed, end to end ------------------------------------------------
TWO_DAYS = {"destination": "Budapest", "days": 2, "group": "couple", "budget": "mid-range"}
MARKETS = _plan(_day(1, "Great Market Hall", "Hold Street Market", "Gellért Hill"),
                _day(2, "Fény Street Market", "Fisherman's Bastion"))
NO_MATCH = {"ok": True, "status": "no_match", "next": "NOT confirmed."}


def _critic_judging(n, prompt):
    """Passes the plan, and reports Hold Street Market closed when shown its sources."""
    verdict = dict(PASS)
    if "could not be confirmed as operating" in prompt:
        verdict["closed"] = [_claim("closed in 2021 and now houses the Light Art Museum")]
    return verdict


def test_an_unconfirmed_stop_is_kept_and_marked_and_a_closed_one_is_left_out(patched_agent):
    mod = patched_agent.module
    sources = {"Hold Street Market": [SOURCE],
               "Fény Street Market": [{"url": "https://example.org/feny", "title": "Fény",
                                       "content": "Fény Street Market sells fresh produce "
                                                  "six days a week."}]}
    out, prompts, looked_up = _run(
        mod, TWO_DAYS, planner=lambda n, p: _done(MARKETS), critic=_critic_judging,
        maps={"Hold Street Market": dict(NO_MATCH, query="Hold Street Market"),
              "Fény Street Market": dict(NO_MATCH, query="Fény Street Market")},
        sources=sources)

    # Every main stop was looked up after the draft, around its day's town.
    assert sorted(i["query"] for i in looked_up) == sorted(
        ["Great Market Hall", "Hold Street Market", "Gellért Hill", "Fény Street Market",
         "Fisherman's Bastion"])
    # The reviewer was shown both unconfirmed stops with their sources.
    assert "Light Art Museum" in prompts["critic"][0] and "six days a week" in prompts["critic"][0]

    plan = out["state"]["plan"]
    items = {i["venue"]: i for d in plan["days"] for i in d["items"]}
    assert "Hold Street Market" not in items                     # a source says it closed
    assert items["Fény Street Market"].get("unconfirmed") is True   # kept, marked
    assert not items["Great Market Hall"].get("unconfirmed")

    text = out["response"]
    assert "Hold Street Market](" not in text
    assert ("Left out Hold Street Market: The building (lightart.example.org) says it has "
            "closed or changed use.") in text
    fény = text.split("Fény Street Market](")[1].split("\n- ")[0]
    assert mod.UNCONFIRMED_LINE in fény


def test_a_fix_cannot_bring_a_closed_stop_back(patched_agent):
    """Hold Street Market was day 2's only stop. Leaving it out empties the day, which goes
    to the fix; the fix puts it straight back, and it is taken out again. The day is still
    missing, and the itinerary says so."""
    mod = patched_agent.module
    plan = _plan(_day(1, "Great Market Hall"), _day(2, "Hold Street Market"))
    out, prompts, _ = _run(
        mod, TWO_DAYS, planner=lambda n, p: _done(plan), critic=_critic_judging,
        maps={"Hold Street Market": dict(NO_MATCH, query="Hold Street Market")},
        sources={"Hold Street Market": [SOURCE]})

    assert "closed_do_not_add_back" in prompts["planner"][1]
    assert "Day 2: missing" in prompts["planner"][1]
    venues = [i["venue"] for d in out["state"]["plan"]["days"] for i in d["items"]]
    assert "Hold Street Market" not in venues
    assert out["state"]["plan"]["missing_days"] == [2]
    assert "**Partial itinerary — day 2 is missing.**" in out["response"]


# --- A local name from the sources, and what operates at the address ----------------------
# Shapes taken from the live sources and map results for these two venues (2026-12-16).
LEHEL_SOURCE = {"url": "https://www.budapesttourism.org/shopping-in-budapest",
                "title": "Shopping in Budapest",
                "content": "### Lehel Market (Lehel Csarnok) Near Lehel tér metro station, this "
                           "market occupies a distinctive ship-shaped building."}
HOLD_SOURCE = {"url": "https://travelhungarynow.com/budapest-central-market",
               "title": "Budapest Central Market and hidden Gems Beyond",
               "content": "Hold Street Market (Belvárosi Piac) was once a popular downtown food "
                          "market. However, it is no longer operating as a traditional market. "
                          "The historic building now houses the Light Art Museum."}


def _match(name, street, number, lat, lon, category):
    return {"ok": True, "status": "match", "query": name,
            "place": {"name": name, "street": f"{street} {number}".strip(),
                      "housenumber": number, "address": f"{name}, Budapest, {street} {number}",
                      "lat": lat, "lon": lon, "category": category, "open_hours": None}}


def _poi(name, category, street, number):
    return {"name": name, "categories": [category], "street": street, "housenumber": number}


MAP = {"Lehel Market": dict(NO_MATCH, query="Lehel Market"),
       "Lehel Csarnok": _match("Lehel Csarnok", "Váci út", "9-15", 47.5185, 19.0601,
                               "commercial.marketplace"),
       "Hold Street Market": dict(NO_MATCH, query="Hold Street Market"),
       "Belvárosi Piac": _match("Belvárosi Piac", "Hold utca", "13", 47.5036, 19.0507,
                                "building.commercial"),
       "Dunakorzó": _match("Dunakorzó", "", "", 47.4955, 19.0490, "")}
# What the map lists within 40 m, as Geoapify answered live: the stalls inside Lehel's hall;
# the museum at Hold utca 13 and a shop next door; hotels along the promenade.
AT = {(47.5185, 19.0601): [_poi("Csirke Csibész", "catering.fast_food", "Váci út", "9-15"),
                           _poi("Erste Bank", "service.financial", "Váci út", "9-15")],
      (47.5036, 19.0507): [_poi("Light Art Museum", "entertainment.museum", "Hold utca", "13"),
                           _poi("III. Köz-ért szociális bolt", "commercial.convenience",
                                "Vadász utca", "24")],
      (47.4955, 19.0490): [_poi("InterContinental", "accommodation.hotel",
                                "Apáczai Csere János utca", "12-14")]}


def _check(mod, venues, sources):
    """_check_places over one Budapest day of `venues`, with the canned map and sources."""
    plan = validate_draft_plan(_plan(_day(1, *venues)))
    lookups, evidence, sent = [], {}, []

    def fake_tool(tool, tool_input):
        sent.append(tool_input["query"])
        return MAP.get(tool_input["query"], dict(NO_MATCH, query=tool_input["query"]))

    with patch.object(mod, "run_tool", fake_tool), \
         patch.object(mod, "venue_status_sources", lambda v, t="": sources.get(v, [])), \
         patch.object(mod, "places_at", lambda lat, lon, radius_m=40: AT.get((lat, lon), [])):
        mod._check_places(plan, {"destination": "Budapest", "days": 1}, lookups, evidence)
    return plan, lookups, evidence, sent


def test_local_names_are_taken_from_beside_the_venue():
    texts = [LEHEL_SOURCE["content"], HOLD_SOURCE["content"],
             ("The promenade (Dunakorzó in Hungarian, locals say korzó) runs along the river. "
              "Danube Promenade (Dunakorzó in Hungarian) is best at dusk."),
             ("Fény Street Market (Fény utcai piac) is on the Buda side. Light Art Museum (LAM) "
              "opened in 2022. Great Market Hall (06:00-18:00) is busy.")]
    assert places.local_names("Lehel Market", texts) == ["Lehel Csarnok"]
    assert places.local_names("Hold Street Market", texts) == ["Belvárosi Piac"]
    assert places.local_names("Danube Promenade", texts) == ["Dunakorzó"]
    # Not another market's name from the same page, not an abbreviation, not opening hours.
    assert places.local_names("Lehel Market", texts[3:]) == []
    assert places.local_names("Light Art Museum", texts) == []
    assert places.local_names("Great Market Hall", texts) == []
    # Live: another English name, and one that belongs to a different market.
    assert places.local_names("Fény Street Market", [
        "Fény Street Market, also known as Downtown Market, is a multilevel hall."]) == []


def test_a_promenade_confirmed_by_its_local_name_gets_no_address_check(patched_agent):
    """Dunakorzó is a street on the map, with no single address. Live, the hotels along it
    were read as something else operating there."""
    mod = patched_agent.module
    source = {"url": "https://example.org/korzo", "title": "Danube Promenade",
              "content": "Danube Promenade (Dunakorzó in Hungarian) runs from the Chain Bridge."}
    plan, lookups, evidence, sent = _check(mod, ["Danube Promenade"],
                                           {"Danube Promenade": [source]})
    assert sent == ["Danube Promenade", "Dunakorzó"]
    assert mod._lookup_state("Danube Promenade", lookups, "Budapest") == "confirmed"
    assert "address" not in evidence["danube promenade"]
    marked, flagged = mod._mark_unconfirmed(plan, lookups, {"destination": "Budapest"},
                                            evidence)
    assert flagged == [] and "address_note" not in marked["days"][0]["items"][0]


def test_a_failed_stop_is_retried_once_under_its_local_name(patched_agent):
    """Lehel Market is not on the map under its English name; its source names it Lehel
    Csarnok, which is — a working market hall, so the stop is confirmed and nobody is asked
    whether it closed."""
    mod = patched_agent.module
    plan, lookups, evidence, sent = _check(mod, ["Lehel Market"],
                                           {"Lehel Market": [LEHEL_SOURCE]})
    assert sent == ["Lehel Market", "Lehel Csarnok"]                 # once, no more
    assert mod._lookup_state("Lehel Market", lookups, "Budapest") == "confirmed"
    assert evidence["lehel market"]["address"] == {"label": "Váci út 9-15", "operating": True,
                                                   "others": []}
    assert mod._closure_candidates(plan, evidence, set()) == []
    _, flagged = mod._mark_unconfirmed(plan, lookups, {"destination": "Budapest"}, evidence)
    assert flagged == []


def test_without_a_local_name_there_is_no_retry_and_the_stop_stays_marked(patched_agent):
    mod = patched_agent.module
    plain_source = {"url": "https://example.org/m", "title": "Markets",
                    "content": "Lehel Market sells produce six days a week."}
    plan, lookups, _, sent = _check(mod, ["Lehel Market"], {"Lehel Market": [plain_source]})
    assert sent == ["Lehel Market"]
    _, flagged = mod._mark_unconfirmed(plan, lookups, {"destination": "Budapest"})
    assert flagged == ["Lehel Market"]


def test_what_operates_at_hold_street_markets_address_is_checked(patched_agent):
    """Its Hungarian name finds the building, still called Belvárosi Piac; at that address
    the map lists the Light Art Museum and no market. The reviewer is told so."""
    mod = patched_agent.module
    plan, _, evidence, sent = _check(mod, ["Hold Street Market"],
                                     {"Hold Street Market": [HOLD_SOURCE]})
    assert sent == ["Hold Street Market", "Belvárosi Piac"]
    assert evidence["hold street market"]["address"] == {
        "label": "Hold utca 13", "operating": False, "others": ["Light Art Museum"]}
    [candidate] = mod._closure_candidates(plan, evidence, set())
    assert candidate["map_at_its_address"] == ("At Hold utca 13 the map now lists Light Art "
                                               "Museum, and nothing of this stop's kind.")

    claim = {"venue": "Hold Street Market", "url": HOLD_SOURCE["url"], "now": "Light Art Museum",
             "quote": "it is no longer operating as a traditional market"}
    [closure] = mod._verified_closures([claim], evidence, "Budapest")
    assert mod._closure_note(closure) == (
        "Left out Hold Street Market: Budapest Central Market and hidden Gems Beyond "
        "(travelhungarynow.com) says it has closed or changed use. The map now lists Light Art "
        "Museum at Hold utca 13.")


def test_without_a_confirming_source_the_stop_stays_with_a_note_on_its_address(patched_agent):
    """The map alone does not remove a stop: it is kept, and the traveller is told what the
    map lists there now."""
    mod = patched_agent.module
    plan, lookups, evidence, _ = _check(mod, ["Hold Street Market"],
                                        {"Hold Street Market": [HOLD_SOURCE]})
    marked, flagged = mod._mark_unconfirmed(plan, lookups, {"destination": "Budapest"},
                                            evidence)
    item = marked["days"][0]["items"][0]
    assert flagged == [] and "unconfirmed" not in item             # the place is on the map
    assert item["address_note"] == ("The map now lists Light Art Museum at Hold utca 13 — "
                                    "check that this stop still operates before you go.")
    text = mod._render_plan({"destination": "Budapest", "days": 1}, marked)
    assert f"  - _{item['address_note']}_" in text
    # Kept when saved, and through an edit of its day.
    saved = validate_draft_plan(json.loads(json.dumps(marked)))
    edited, _ = mod._apply_patch(saved, {"days": [{"day": 1, "items": [
        {"time": "10:00", "name": "Hold Street Market", "venue": "Hold Street Market",
         "duration_min": 60, "cost_eur": 0}]}]})
    assert edited["days"][0]["items"][0]["address_note"] == item["address_note"]


def test_a_replacement_needs_a_different_kind_of_place(patched_agent):
    """Live, a source said Lehel's "modern architecture replaced the old market": a new
    building, still a market. And a market whose restaurant closed has not closed."""
    mod = patched_agent.module
    source = {"url": "https://example.org/lehel", "title": "Lehel",
              "content": "Lehel Market operates today with modern architecture that replaced "
                         "the old market. The market's iconic restaurant, Lehel Íze, closed in "
                         "2023. The Lehel Market is housed in a ship-shaped market hall."}
    evidence = {"lehel market": {"venue": "Lehel Market", "town": "Budapest",
                                 "sources": [source]}}
    claims = [
        {"venue": "Lehel Market", "url": source["url"], "now": "Lehel Market",
         "quote": "modern architecture that replaced the old market"},
        {"venue": "Lehel Market", "url": source["url"], "now": "a ship-shaped market hall",
         "quote": "The Lehel Market is housed in a ship-shaped market hall"},
    ]
    assert mod._verified_closures(claims, evidence, "Budapest") == []
    # The restaurant closing reads as permanent, but the map lists a market at the address.
    evidence["lehel market"]["address"] = {"label": "Váci út 9-15", "operating": True,
                                           "others": []}
    restaurant = {"venue": "Lehel Market", "url": source["url"], "now": "",
                  "quote": "Lehel Íze, closed in 2023"}
    assert mod._verified_closures([restaurant], evidence, "Budapest") == []


def test_a_replacement_the_map_confirms_is_accepted_without_the_word_closed(patched_agent):
    mod = patched_agent.module
    source = {"url": "https://example.org/lam", "title": "Light Art Museum",
              "content": "The Light Art Museum is housed in the historic Hold Street Market "
                         "Hall, open daily."}
    evidence = {"hold street market": {
        "venue": "Hold Street Market", "town": "Budapest", "sources": [source],
        "address": {"label": "Hold utca 13", "operating": False,
                    "others": ["Light Art Museum"]}}}
    claim = {"venue": "Hold Street Market", "url": source["url"], "now": "Light Art Museum",
             "quote": "The Light Art Museum is housed in the historic Hold Street Market Hall"}
    [ok] = mod._verified_closures([claim], evidence, "Budapest")
    assert ok["change"] == "replaced" and ok["now_on_map"] == "Light Art Museum"


def test_hold_street_market_is_left_out_and_lehel_market_kept_end_to_end(patched_agent):
    mod = patched_agent.module
    plan = _plan(_day(1, "Great Market Hall", "Hold Street Market", "Gellért Hill"),
                 _day(2, "Lehel Market", "Fisherman's Bastion"))

    def critic(n, prompt):
        verdict = dict(PASS)
        if "could not be confirmed as operating" in prompt:
            verdict["closed"] = [{"venue": "Hold Street Market", "url": HOLD_SOURCE["url"],
                                  "now": "Light Art Museum",
                                  "quote": "it is no longer operating as a traditional market"}]
        return verdict

    with patch.object(mod, "places_at", lambda lat, lon, radius_m=40: AT.get((lat, lon), [])):
        out, prompts, looked_up = _run(
            mod, TWO_DAYS, planner=lambda n, p: _done(plan), critic=critic, maps=MAP,
            sources={"Hold Street Market": [HOLD_SOURCE], "Lehel Market": [LEHEL_SOURCE]})

    queries = [i["query"] for i in looked_up]
    assert "Belvárosi Piac" in queries and "Lehel Csarnok" in queries
    # Only Hold Street Market went to the reviewer; Lehel's market operates at its address.
    review = prompts["critic"][0]
    assert "Hold utca 13 the map now lists Light Art Museum" in review
    assert "Lehel Csarnok) Near Lehel" not in review
    items = {i["venue"]: i for d in out["state"]["plan"]["days"] for i in d["items"]}
    assert "Hold Street Market" not in items
    assert not items["Lehel Market"].get("unconfirmed")
    assert "The map now lists Light Art Museum at Hold utca 13." in out["response"]


def test_a_match_for_another_castle_does_not_confirm_the_citadella(patched_agent):
    """Live: "Citadella" failed its lookup, but the match for "Buda Castle" was counted as
    confirming it, because its only word means a castle. It went unmarked and unchecked."""
    mod = patched_agent.module
    lookups = [{"query": "Buda Castle", "near": "Budapest", "status": "match",
                "name": "Buda Castle"},
               {"query": "Citadella", "near": "Budapest", "status": "no_match", "name": ""}]
    assert mod._lookup_state("Citadella", lookups, "Budapest") == "failed"
    # A stop with a word of its own is still confirmed under its local name.
    assert mod._lookup_state("Hunyadi Square Market", [
        {"query": "Hunyadi téri vásárcsarnok", "near": "Budapest", "status": "match",
         "name": "Hunyadi téri vásárcsarnok"}], "Budapest") == "confirmed"
