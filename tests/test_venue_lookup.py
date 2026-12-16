"""Venue lookups: a map result counts only when it is the place asked for, in its own town.

In the Budapest run a lookup for Hold Street Market (closed; the building is now the Light
Art Museum) returned a pub in New Zealand and a street in Texas, and the market stayed in
the itinerary as if checked. Hunyadi Square Market, which exists, came back as the city of
Budapest itself. Every Geoapify response below was captured live for that run
(fixtures/geoapify_budapest.json); nothing here touches the network.
"""
import json
import pathlib

import pytest

from agent import places, tools
from agent.tools import ToolError

FIX = json.loads((pathlib.Path(__file__).parent / "fixtures" / "geoapify_budapest.json")
                 .read_text(encoding="utf-8"))
TOWNS = FIX["towns"]


@pytest.fixture
def geoapify(monkeypatch):
    """maps_tool against the captured responses, chosen by the text it searches for.

    `answer(text=fixture_name, ...)` says what Geoapify returns for each text; anything else
    returns nothing. `requests` records every call, so a test can check what was sent.
    """
    monkeypatch.setattr(tools, "GEOAPIFY_KEY", "test-key")
    monkeypatch.setattr(tools, "_TOWNS", {})
    monkeypatch.setattr(tools, "_geocode", lambda place: TOWNS.get(place.split(",")[0].strip()))
    replies, sent = {}, []

    def fake_get(url, params):
        if "place-details" in url:
            sent.append({"details": params["id"]})
            return {"features": [{"properties": {"opening_hours": "Mo-Fr 06:00-18:00"}}]}
        sent.append(params)
        return {"results": FIX["results"].get(replies.get(params["text"]), [])}

    monkeypatch.setattr(tools, "_http_get", fake_get)

    class Geoapify:
        requests = sent

        def answer(self, **by_text):
            replies.clear()
            replies.update({k.replace("_", " "): v for k, v in by_text.items()})
            return self

        def __call__(self, replies_by_text, query, near):
            replies.clear()
            replies.update(replies_by_text)
            return tools.maps_tool(query=query, near=near)

    return Geoapify()


def _why(out):
    return {r["name"]: r["why"] for r in out.get("rejected", [])}


# --- The cases from the Budapest run -----------------------------------------------------
def test_the_pub_and_the_street_do_not_confirm_hold_street_market(geoapify):
    """The request maps_tool used to send returned these two. Neither is the market: one is a
    pub in Napier, New Zealand, the other a street in Killeen, Texas."""
    out = geoapify({"Hold Street Market": "hold_today"}, "Hold Street Market", "Budapest")

    assert out["ok"] is True and out["status"] == "no_match"
    assert "place" not in out
    why = _why(out)
    assert "Napier" in why["Market St"] and "Killeen" in why["Hold Street"]
    # Nothing belonging to the wrong places reaches the planner, and no details were fetched.
    assert "open_hours" not in json.dumps(out) and '"lat"' not in json.dumps(out)
    assert not any("details" in r for r in geoapify.requests)
    # The result says what the planner can do next.
    for option in ("local-language name", "search_tool", "another stop", "leave it out"):
        assert option in out["next"]


def test_hold_street_market_is_not_found_in_budapest_at_all(geoapify):
    """Restricted to Budapest, which is the request sent now, Geoapify has nothing for it."""
    out = geoapify({"Hold Street Market": "hold_around_budapest"}, "Hold Street Market",
                   "Budapest")
    assert out["status"] == "no_match"
    assert out["searched"] == "no results within 30 km of Budapest"


def test_the_city_and_a_street_do_not_confirm_hunyadi_square_market(geoapify):
    """What the old request returned for a market that does exist."""
    out = geoapify({"Hunyadi Square Market": "hunyadi_today"}, "Hunyadi Square Market",
                   "Budapest")
    assert out["status"] == "no_match"
    assert _why(out) == {"Budapest": "the whole city, not this place",
                         "Hunyadi utca": "a street, not a market"}


def test_the_hungarian_name_confirms_hunyadi_square_market(geoapify):
    """Searched under its Hungarian name, the market hall is found and confirmed."""
    out = geoapify({"Hunyadi téri vásárcsarnok": "hunyadi_hu_around_budapest"},
                   "Hunyadi téri vásárcsarnok", "Budapest")
    assert out["status"] == "match"
    assert out["place"]["name"] == "Hunyadi téri vásárcsarnok"
    assert out["use_as_venue"] == "Hunyadi téri vásárcsarnok"
    assert out["place"]["open_hours"] == "Mo-Fr 06:00-18:00"     # details for the match only
    assert "not that it is open or still operating" in out["note"]


def test_the_hungarian_result_answers_the_english_query(geoapify):
    """Searched in English, the right result comes back under its Hungarian name. "téri" is
    "square" and "vásárcsarnok" a market hall; the synagogue on the same square and the
    square itself are passed over."""
    out = geoapify({"Hunyadi Square Market": "hunyadi_around_budapest"},
                   "Hunyadi Square Market", "Budapest")
    assert out["status"] == "match"
    assert out["place"]["name"] == "Hunyadi téri vásárcsarnok"


def test_eger_castle_on_a_day_trip_is_looked_up_around_eger(geoapify):
    out = geoapify({"Eger Castle": "eger_around_eger"}, "Eger Castle", "Eger")

    assert out["status"] == "match" and out["place"]["name"] == "Castle of Eger"
    sent = geoapify.requests[0]
    eger = TOWNS["Eger"]
    assert sent["text"] == "Eger Castle"
    assert sent["filter"] == f"circle:{eger['lon']},{eger['lat']},30000"


def test_eger_castle_searched_around_budapest_is_not_confirmed(geoapify):
    """Around Budapest the same words find a bookshop and streets ("egér" means mouse). The
    planner is told to look it up in its own town."""
    out = geoapify({"Eger Castle": "eger_around_budapest"}, "Eger Castle", "Budapest")
    assert out["status"] == "no_match"
    assert _why(out)["Két Egér Könyvesbolt"] == "a shop"
    assert _why(out)["Egér út"] == "a street, not a castle"
    assert "near set to that town" in out["next"]


# --- A usable match ----------------------------------------------------------------------
def test_a_hotel_with_a_similar_name_does_not_confirm_the_danube_promenade(geoapify):
    out = geoapify({"Danube Promenade": "danube_prom_around_budapest"}, "Danube Promenade",
                   "Budapest")
    assert out["status"] == "no_match"
    why = _why(out)
    assert why["Promenade City Hotel"] == "a hotel"
    assert why["Novotel Budapest Danube"] == "not a promenade"


def test_a_promenade_in_another_town_is_not_the_one_asked_for(geoapify):
    """A 30 km search around Budapest also covers Szentendre, whose "Duna korzó" matches the
    words but is not in Budapest."""
    out = geoapify({"Duna-korzó": "dunakorzo_around_budapest"}, "Duna-korzó", "Budapest")
    assert out["status"] == "no_match"
    assert _why(out)["Duna korzó"] == "in Szentendre, 18 km from Budapest"


@pytest.mark.parametrize("query, fixture", [
    ("Great Market Hall", "great_market_around_budapest"),
    ("Gellért Hill", "gellert_around_budapest"),
    ("Fisherman's Bastion", "bastion_around_budapest"),
    ("Hungarian Parliament Building", "parliament_around_budapest"),
    ("Matthias Church", "matthias_around_budapest"),
    ("Széchenyi Thermal Bath", "szechenyi_around_budapest"),
])
def test_well_known_places_are_still_confirmed(geoapify, query, fixture):
    """The checks must not be so strict that the places that were always found stop being."""
    assert geoapify({query: fixture}, query, "Budapest")["status"] == "match"


def test_the_city_is_sent_once(geoapify):
    """The planner writes "Gellért Hill Budapest" and the city used to be appended again."""
    out = geoapify({"Gellért Hill": "gellert_around_budapest"}, "Gellért Hill Budapest",
                   "Budapest")
    assert geoapify.requests[0]["text"] == "Gellért Hill"
    assert out["status"] == "match"
    # A town that is part of the name stays.
    assert places.strip_town("Budapest History Museum", ["Budapest"]) == "Budapest History Museum"
    assert places.strip_town("Castle of Eger", ["Eger"]) == "Castle of Eger"
    assert places.strip_town("Hunyadi Square Market, Budapest, Hungary",
                             ["Budapest", "Hungary"]) == "Hunyadi Square Market"


def test_looking_up_the_town_itself_says_to_look_up_its_places(geoapify):
    """Observed in a live rerun: the planner looked up "Budapest", read the no_match as
    "nothing can be confirmed", and then checked none of its stops."""
    out = geoapify({}, "Budapest", "Budapest")
    assert out["ok"] is False and out["error_type"] == "bad_input"
    assert "town itself" in out["note"] and "each main stop" in out["note"]
    assert geoapify.requests == []                    # no request spent on it


def test_a_service_error_is_neither_a_match_nor_a_no_match(geoapify, monkeypatch):
    def down(url, params):
        raise ToolError("timeout", "Upstream request timed out")
    monkeypatch.setattr(tools, "_http_get", down)
    out = tools.maps_tool(query="Great Market Hall", near="Budapest")
    assert out["ok"] is False and out["status"] == "error" and out["error_type"] == "timeout"
    assert "neither confirmed nor ruled out" in out["note"]


# --- What the planner does with the outcome ----------------------------------------------
PROFILE = {"destination": "Budapest", "days": 2, "group": "couple", "budget": "mid-range"}

DRAFT = {"days": [
    {"day": 1, "title": "Markets", "items": [
        {"time": "09:30", "name": "Great Market Hall", "venue": "Great Market Hall",
         "duration_min": 90, "cost_eur": 0, "note": "Paprika and pastries upstairs."},
        {"time": "11:15", "name": "Hold Street Market", "venue": "Hold Street Market",
         "duration_min": 60, "cost_eur": 10, "note": "A smaller local market."},
        {"time": "12:30", "name": "Lunch near Szabadság tér", "venue": "Szabadság tér",
         "duration_min": 60, "cost_eur": 18, "note": "Hungarian bistro."},
        {"time": "14:00", "name": "Gellért Hill viewpoint", "venue": "Gellért Hill",
         "duration_min": 90, "cost_eur": 0, "note": "Views over the river."}]},
    {"day": 2, "title": "Day trip to Eger", "items": [
        {"time": "09:00", "name": "Train to Eger", "venue_from": "Keleti pályaudvar",
         "venue": "Eger", "duration_min": 120, "cost_eur": 12, "note": "Direct train."},
        {"time": "11:30", "name": "Eger Castle", "venue": "Eger Castle",
         "duration_min": 120, "cost_eur": 8, "note": "Walk the ramparts."}]}],
    "total_cost_eur": 48}


def _run_planner(patched_agent, lookups_made):
    """Run the ReAct loop: one maps_tool call per entry, then finalize with DRAFT."""
    from unittest.mock import patch
    mod = patched_agent.module
    turns = [{"thought": "check", "tool": "maps_tool", "tool_input": ti} for ti in lookups_made]
    turns.append({"thought": "done", "done": True, "draft_plan": DRAFT})
    seen, lookups = [], []

    def fake_json(msgs, **kw):
        seen.append(msgs[-1]["content"])
        return turns[len(seen) - 1]

    with patch.object(mod, "_chat_json", fake_json):
        plan = mod._plan(PROFILE, [], run_id="t", lookups=lookups,
                         hours_seen={}, coords_seen={})
    return plan, lookups, seen


def _bullet(text, name):
    """The lines of the itinerary bullet whose title contains `name`."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("- ") and name in ln)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("- ")),
               len(lines))
    return "\n".join(lines[start:end])


def test_a_main_stop_kept_without_a_match_is_marked_in_the_itinerary(patched_agent, geoapify):
    geoapify.answer(Hold_Street_Market="hold_around_budapest",
                    Great_Market_Hall="great_market_around_budapest",
                    Eger_Castle="eger_around_eger")
    plan, lookups, _ = _run_planner(patched_agent, [
        {"query": "Hold Street Market"},                      # near filled in: Budapest
        {"query": "Great Market Hall Budapest"},
        {"query": "Eger Castle", "near": "Eger"}])           # the day trip's own town
    mod = patched_agent.module

    assert [lk["status"] for lk in lookups] == ["no_match", "match", "match"]
    marked, flagged = mod._mark_unconfirmed(plan, lookups, PROFILE)
    assert flagged == ["Hold Street Market"]
    text = mod._render_plan(PROFILE, marked)
    assert mod.UNCONFIRMED_LINE in _bullet(text, "Hold Street Market")
    for confirmed_or_unchecked in ("Great Market Hall", "Eger Castle",   # matched
                                   "Gellért Hill",                       # never looked up
                                   "Lunch", "Train to Eger"):            # not a main stop
        assert mod.UNCONFIRMED_LINE not in _bullet(text, confirmed_or_unchecked)


def test_a_stop_confirmed_under_its_local_name_is_not_marked(patched_agent, geoapify):
    """The planner retried under the Hungarian name and kept the English one as the venue."""
    mod = patched_agent.module
    lookups = [{"query": "Hunyadi Square Market", "near": "Budapest", "status": "no_match",
                "name": ""},
               {"query": "Hunyadi téri vásárcsarnok", "near": "Budapest", "status": "match",
                "name": "Hunyadi téri vásárcsarnok"}]
    plan = {"days": [{"day": 1, "items": [{"time": "10:00", "name": "Hunyadi Square Market",
                                           "venue": "Hunyadi Square Market",
                                           "duration_min": 60, "cost_eur": 0}]}]}
    _, flagged = mod._mark_unconfirmed(plan, lookups, PROFILE)
    assert flagged == []


def test_a_stop_whose_lookup_failed_with_an_error_is_not_presented_as_checked(patched_agent):
    mod = patched_agent.module
    lookups = [{"query": "Great Market Hall", "near": "Budapest", "status": "error",
                "name": ""}]
    _, flagged = mod._mark_unconfirmed(DRAFT, lookups, PROFILE)
    assert flagged == ["Great Market Hall"]


def test_a_no_match_is_not_counted_as_a_failing_tool(patched_agent, geoapify):
    """Three lookups that found nothing are information, not an outage: the planner must not
    be told to stop researching because of them."""
    geoapify.answer()
    _, lookups, seen = _run_planner(patched_agent, [{"query": "Hold Street Market"},
                                                    {"query": "Fény Street Market"},
                                                    {"query": "Lehel Market"}])
    assert [lk["status"] for lk in lookups] == ["no_match"] * 3
    assert not any("stop researching" in s for s in seen)


def test_the_mark_survives_saving_and_an_edit_but_not_a_replacement(patched_agent):
    from agent.schemas import validate_draft_plan
    mod = patched_agent.module
    marked, _ = mod._mark_unconfirmed(DRAFT, [{"query": "Hold Street Market",
                                               "near": "Budapest", "status": "no_match",
                                               "name": ""}], PROFILE)
    saved = validate_draft_plan(json.loads(json.dumps(marked)))
    assert saved["days"][0]["items"][1]["unconfirmed"] is True

    # The editor rewrites day 1 around the same stop: still unconfirmed.
    day1 = [dict(i) for i in DRAFT["days"][0]["items"]]
    day1[1] = {**day1[1], "time": "11:30", "note": "Slower pace."}
    edited, _ = mod._apply_patch(saved, {"days": [{"day": 1, "items": day1}]})
    assert edited["days"][0]["items"][1].get("unconfirmed") is True

    # The editor replaces it with a confirmed stop: the new one does not inherit the mark.
    day1[1] = {**day1[1], "name": "Hunyadi Square Market", "venue": "Hunyadi téri vásárcsarnok"}
    replaced, _ = mod._apply_patch(saved, {"days": [{"day": 1, "items": day1}]})
    assert not any(i.get("unconfirmed") for d in replaced["days"] for i in d["items"])
