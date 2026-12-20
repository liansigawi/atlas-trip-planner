"""Two cutoffs in one edit, and one Christmas market under two names
(fixtures/budapest_cutoffs_edit.json).

The traveller asked, word for word, for EDIT below: 16:30 is the earliest start for the
Christmas markets, 13:00 for lunch. Live, the editor moved every market to 16:30 or later, and
put day 1's lunch at 16:30 after six hours of free time and day 6's at 18:30, each note saying
it was "after 16:30". Both lunches were after 13:00, so the check let them through.

The same itinerary had the Christmas market at Basilica Square on day 2 and at St. Stephen's
Basilica on day 4: one market, on the square before the church. It was there before the edit:
while the plan was made, the repeat check found day 4's "Szent István Square" was day 2's
square under its Hungarian name, and replaced it with "St. Stephen's Basilica" — the market on
that same square, under the church's name. Neither the repeat check nor the replacement saw it.
"""
import copy
import json
import os

from agent import agent as A
from agent import audit, dates, schemas

EDIT = ("I would like the Christmas markets to be after 16:30, and for lunch not to be before "
        "13:00.")
MARK = "Agent: [delivered an itinerary — the current plan is supplied separately]"

with open(os.path.join(os.path.dirname(__file__), "fixtures", "budapest_cutoffs_edit.json"),
          encoding="utf-8") as _f:
    FIXTURE = json.load(_f)
PROFILE = FIXTURE["profile"]
CONVERSATION = f"User: {PROFILE['request']}\n{MARK}\nUser: {EDIT}"
BUDAPEST = {"lat": 47.49835, "lon": 19.04045, "name": "Budapest", "country": "Hungary",
            "timezone": "Europe/Budapest"}
# The rules the live editor returned for the edit.
RULES = [{"what": "lunch", "not_before": "13:00", "not_after": "", "preferred": False},
         {"what": "Christmas market", "not_before": "16:30", "not_after": "", "preferred": True}]
INTAKE = {"profile": PROFILE, "confirmed": True, "question": "", "intent": "revise"}


def _plan():
    return copy.deepcopy(FIXTURE["plan"])


def _items(plan, n):
    return copy.deepcopy(plan["days"][n - 1]["items"])


def _moved(items, **times):
    """`items` with those whose name starts with a key's words at that time; `None` drops it.
    Keys: lunch, market, cafe, dinner, free, free2 (the second free time of the day)."""
    out, seen_free = [], 0
    for item in items:
        name = item["name"].lower()
        key = ("lunch" if name.startswith("lunch") else
               "market" if "christmas market" in name else
               "cafe" if "café" in name else
               "dinner" if name.startswith("dinner") else None)
        if name.startswith("free time"):
            seen_free += 1
            key = "free" if seen_free == 1 else "free2"
        if key in times:
            change = times[key]
            if change is None:
                continue
            item = dict(item, **change) if isinstance(change, dict) else dict(item, time=change)
        out.append(item)
    return sorted(out, key=lambda i: i["time"])


def _reply(plan, days):
    return {"thought": "scripted", "summary": "Moved markets and lunches.", "tips": [],
            "days": [{"day": n, "title": plan["days"][n - 1]["title"], "items": items}
                     for n, items in days.items()],
            "rules": RULES, "only_times": True, "unresolved": []}


def _as_live(plan):
    """What the live editor did, on this itinerary: every market to 16:30 or later; days 1 and
    6 with lunch at the markets' cutoff, as in the traveller's run, the others right."""
    after_cutoff = "Try traditional Hungarian dishes, scheduled after 16:30 as requested."
    return _reply(plan, {
        1: _moved(_items(plan, 1), free={"duration_min": 375},
                  lunch={"time": "16:30", "note": after_cutoff}, market="18:00", cafe="19:30",
                  free2="21:00"),
        2: _moved(_items(plan, 2), lunch="13:00", cafe="15:00", market="16:30", dinner="18:30"),
        3: _items(plan, 3),
        4: _moved(_items(plan, 4), lunch="13:00", market="16:30", cafe="18:00",
                  dinner="19:30"),
        5: _moved(_items(plan, 5), lunch="13:30", market="16:30", cafe="18:00",
                  dinner="19:30"),
        6: _moved(_items(plan, 6), cafe="14:00", market="16:30", free="21:00", dinner=None,
                  lunch={"time": "18:30", "note": "Local restaurant, now scheduled after 16:30."}),
        7: _items(plan, 7)})


def _install(patched_agent, monkeypatch, replies):
    mod = patched_agent.module
    calls = []

    def chat(messages, **kw):
        system = messages[0]["content"]
        if "Conversational Intake" in system:
            calls.append("intake")
            return json.dumps(INTAKE)
        if "Plan Editor" in system:
            calls.append("editor")
            return json.dumps(replies[min(calls.count("editor"), len(replies)) - 1])
        calls.append("other")
        return "{}"
    patched_agent.install(chat)
    monkeypatch.setattr(mod, "geocode_place", lambda name: dict(BUDAPEST))
    return calls


def _starts(plan, word):
    """{day: [start, ...]} of the items whose name has `word`."""
    return {d["day"]: [i["time"] for i in d["items"] if word in i["name"].lower()]
            for d in plan["days"]}


def _activities(day):
    return sorted(i["name"] for i in day["items"] if not A._is_free_time(i))


# --- The edit, through the entry point ------------------------------------------------------
def test_each_cutoff_moves_only_its_own_activity(patched_agent, monkeypatch):
    before = _plan()
    calls = _install(patched_agent, monkeypatch, [_as_live(_plan())])
    out = patched_agent.module.run_agent(CONVERSATION, state={"profile": PROFILE, "plan": before})
    after = out["state"]["plan"]

    assert out["branch"] == "revise" and calls == ["intake", "editor"]
    assert after["time_rules"] == schemas.time_rules(RULES)
    # Not just "every lunch at 13:00 or later", which 16:30 and 18:30 were: a lunch that met
    # the request keeps its time, and one that did not starts within the hour after 13:00.
    old, new = _starts(before, "lunch"), _starts(after, "lunch")
    for n, times in old.items():
        for was, now in zip(times, new[n]):
            if audit._minutes(was) >= 13 * 60:
                assert now == was, f"day {n}: lunch at {was} met the request, now {now}"
            else:
                assert "13:00" <= now <= "14:00", f"day {n}: lunch from {was} to {now}"
    assert new[1] == ["13:30"] and new[6] == ["13:00"]
    assert not any("16:30" in i["note"] for d in after["days"] for i in d["items"]
                   if "lunch" in i["name"].lower())
    # Every market was before 16:30, so each goes to 16:30, or within the hour after.
    for n, times in _starts(after, "christmas market").items():
        assert all("16:30" <= t <= "17:30" for t in times), (n, times)
    # Each day keeps its activities: day 6's dinner, dropped by the editor, is back.
    # Lunch at Karaván Street Food Court was on day 3 and day 5: the second goes elsewhere.
    expected = [_activities(d) for d in before["days"]]
    expected[4] = sorted(["Lunch near Hungarian National Gallery" if a.startswith("Lunch at Kara")
                          else a for a in expected[4]])
    assert [_activities(d) for d in after["days"]] == expected
    assert [d["day"] for d in after["days"] for i in d["items"] if "Karaván" in i["name"]] == [3]
    assert ("19:00", "Dinner at mid-range restaurant") in \
        [(i["time"], i["name"]) for i in after["days"][5]["items"]]
    # Day 1: lunch back at 13:30, its café at 15:30, the market at 16:30 — no six hours of
    # free time before a lunch at 16:30.
    assert [(i["time"], i["name"][:24]) for i in after["days"][0]["items"]
            if not A._is_free_time(i)][2:] == [("13:30", "Lunch at Local Hungarian"),
                                                ("15:30", "Cozy café visit at Gerbe"),
                                                ("16:30", "Visit Christmas Market a")]
    assert not any(i["duration_min"] > 240 for d in after["days"] for i in d["items"])
    # Nothing new outstanding: the plan's own overlap on day 3, from before the edit, is all.
    assert after["open_issues"] == before["open_issues"] == [
        ("Day 3: 'Lunch at Karaván Street Food Court' runs to 14:30 but 'Relax at Széchenyi "
         "Thermal Bath' starts at 14:00.")]


def test_a_lunch_is_moved_by_its_own_cutoff_only():
    rules = schemas.time_rules(RULES)
    lunch = {"time": "12:00", "name": "Lunch near Castle District", "venue": "Castle District"}
    market = {"time": "10:00", "name": "Visit Christmas Market at Gozsdu Courtyard",
              "venue": "Gozsdu Courtyard"}
    assert audit._hhmm(A._rule_target(lunch, 6, rules, {})) == "13:00"
    assert audit._hhmm(A._rule_target(market, 6, rules, {})) == "16:30"
    # On the quarter hour: a market asked for after sunset (15:54) goes to 16:00.
    sunset = [dict(RULES[1], not_before="sunset")]
    assert audit._hhmm(A._rule_target(market, 1, schemas.time_rules(sunset),
                                      {1: 15 * 60 + 54})) == "16:00"


# --- How code makes room --------------------------------------------------------------------
def _item(time_, minutes, name, venue="Budapest"):
    return {"time": time_, "name": name, "venue": venue, "venue_from": "",
            "duration_min": minutes, "cost_eur": 0, "note": ""}


def test_free_time_is_cut_around_what_is_put_in_it_and_what_follows_is_pushed_back():
    free = _item("10:00", 360, "Free time")
    lunch = _item("17:00", 90, "Lunch at a bistro")
    cafe, dinner = _item("14:00", 60, "Coffee at Gerbeaud"), _item("19:00", 90, "Dinner")
    placed = A._placed([free, cafe, lunch, dinner], lunch, dict(lunch), 13 * 60)
    assert [(i["time"], i["duration_min"], i["name"]) for i in placed] == [
        ("10:00", 180, "Free time"), ("13:00", 90, "Lunch at a bistro"),
        ("14:30", 60, "Coffee at Gerbeaud"), ("15:30", 30, "Free time"),
        ("19:00", 90, "Dinner")]
    # Put back where it was, nothing but free time gives way.
    assert A._placed([free, cafe, lunch, dinner], lunch, dict(lunch), 13 * 60, push=False) is None
    # And a journey never moves: it meets a flight or a check-in.
    train = _item("14:00", 40, "Train to Szentendre")
    assert A._placed([free, train, lunch], lunch, dict(lunch), 13 * 60) is None


def test_a_gap_left_behind_becomes_free_time():
    before = schemas.validate_draft_plan({"days": [{"day": 1, "items": [
        _item("10:00", 120, "Visit Buda Castle"), _item("12:30", 90, "Lunch"),
        _item("14:00", 60, "Coffee"), _item("15:00", 90, "Visit Christmas Market"),
        _item("17:00", 120, "Free time in city center")]}]})
    after = copy.deepcopy(before)
    after["days"][0]["items"] = [_item("10:00", 120, "Visit Buda Castle"),
                                 _item("13:00", 90, "Lunch"), _item("14:30", 60, "Coffee"),
                                 _item("16:30", 90, "Visit Christmas Market"),
                                 _item("21:00", 120, "Free time in city center")]
    filled = A._fill_gaps(before, after, PROFILE)["days"][0]["items"]
    # The free time the editor moved to 21:00 moves up to 18:00, as long as it was; 15:30-16:30
    # is an hour, not a gap.
    assert [(i["time"], i["duration_min"], i["name"]) for i in filled][-2:] == [
        ("16:30", 90, "Visit Christmas Market"), ("18:00", 120, "Free time in city center")]
    # Between two activities, free time runs on into the gap before it.
    after["days"][0]["items"].append(_item("23:30", 30, "Night walk"))
    filled = A._fill_gaps(before, after, PROFILE)["days"][0]["items"]
    assert [(i["time"], i["duration_min"]) for i in filled][-2:] == [("18:00", 300),
                                                                    ("23:30", 30)]


def test_a_second_pass_that_adds_a_clash_to_a_day_is_not_kept():
    before = _plan()
    worse = copy.deepcopy(before)
    worse["days"][1]["items"][1] = dict(worse["days"][1]["items"][1], time="11:00")  # into museum
    kept = A._no_worse_days(before, worse, PROFILE)
    assert kept["days"][1] == before["days"][1]


# --- One market, two names --------------------------------------------------------------------
def test_the_market_on_the_square_and_at_the_church_is_one_market():
    saved = copy.deepcopy(FIXTURE["saved_after_edit"])
    assert A._duplicate_stops(saved, PROFILE) == [
        ("Day 4: 'Visit Christmas Market at St. Stephen's Basilica' repeats Basilica Square from "
         "day 2 under another name — keep it on one day and choose another stop here.")]
    # A visit to the church itself is not a second visit to the market on its square.
    saved["days"][3]["items"][-1] = dict(saved["days"][3]["items"][-1],
                                         name="Visit St. Stephen's Basilica and its dome")
    assert A._duplicate_stops(saved, PROFILE) == []


def test_markets_on_squares_of_one_name_in_two_towns_are_two():
    plan = schemas.validate_draft_plan({"days": [
        {"day": 2, "town": "Budapest", "items": [
            _item("16:30", 90, "Visit Óbuda Christmas Market", "Óbuda Main Square")]},
        {"day": 5, "town": "Szentendre", "items": [
            _item("15:00", 90, "Visit Szentendre Christmas Market", "Szentendre Main Square")]}],
        "local_names": {"Óbuda Main Square": "Fő tér", "Szentendre Main Square": "Fő tér"}})
    assert A._duplicate_stops(plan, PROFILE) == []


def test_the_replacement_that_brought_the_market_back_is_refused(monkeypatch):
    """What happened while the plan was made, replayed: day 4's market on Szent István Square
    is day 2's on Basilica Square; the first suggestion, the market at St. Stephen's Basilica,
    is the same one again."""
    plan = schemas.validate_draft_plan({"days": [
        {"day": 2, "town": "Budapest", "items": [
            _item("14:00", 90, "Visit Christmas Market at Basilica Square", "Basilica Square")]},
        {"day": 4, "town": "Budapest", "items": [
            _item("10:00", 120, "Visit Buda Castle", "Buda Castle"),
            _item("14:00", 90, "Visit Christmas Market at Szent István Square",
                  "Szent István Square")]}],
        "local_names": {"Basilica Square": "Szent István tér",
                        "Szent István Square": "Szent István tér"}})
    [(day, item, _)] = A._repeats(plan, PROFILE)
    options = [{"name": "Visit Christmas Market at St. Stephen's Basilica",
                "venue": "St. Stephen's Basilica", "local_title": "Szent István-bazilika",
                "cost_eur": 0, "note": "Lights and stalls."},
               {"name": "Visit Christmas Market at Gozsdu Courtyard", "venue": "Gozsdu Courtyard",
                "local_title": "Gozsdu udvar", "cost_eur": 0, "note": "A smaller market."}]
    monkeypatch.setattr(A, "run_tool", lambda tool, i: (
        {"ok": True} if tool == "search_tool" else
        {"ok": True, "status": "match", "query": i["query"], "near": i["near"],
         "place": {"name": i["query"], "lat": 47.5, "lon": 19.05, "open_hours": None}}))
    refused = {}
    new, _, _ = A._accepted_replacement(options, plan, PROFILE, day, item, [], refused)
    assert new["venue"] == "Gozsdu Courtyard"
    assert refused["St. Stephen's Basilica"] == "already on day 2 (Basilica Square)"
    # A visit to the church, not a market, would not have been the same thing.
    assert A._already_in_plan("St. Stephen's Basilica", plan, PROFILE, "Budapest", skip=item,
                              title="Szent István-bazilika") == ""


def test_sunsets_are_still_worked_out_for_the_trip():
    on = dates.day_dates(PROFILE)
    assert dates.sunset(on[4], BUDAPEST["lat"], BUDAPEST["lon"], BUDAPEST["timezone"]) == 955


# --- An editor reply cut off at its limit -----------------------------------------------------
def test_a_reply_cut_off_at_the_limit_keeps_its_rules_and_finished_days(patched_agent,
                                                                        monkeypatch):
    """Live, the editor rewrote all seven days of a fuller plan and was cut off at 2400 tokens,
    in day 7; asked again, it wrote the same and was cut off at the same place, so the
    traveller was told "I could not apply that change"."""
    plan = _plan()
    whole = json.dumps({"thought": "Moved markets and lunches.", "rules": RULES,
                        "only_times": True,
                        "days": _as_live(plan)["days"][:6] + [
                            {"day": 7, "title": "Departure", "items": _items(plan, 7)}]})
    cut = whole[:whole.index('"day": 7') + 40]           # part way into day 7
    salvaged = A._salvaged_edit(cut)
    assert salvaged["rules"] == RULES and salvaged["only_times"] is True
    assert [d["day"] for d in salvaged["days"]] == [1, 2, 3, 4, 5, 6]

    calls = []

    def chat(messages, **kw):
        system = messages[0]["content"]
        calls.append("editor" if "Plan Editor" in system else "intake")
        return json.dumps(INTAKE) if "Conversational Intake" in system else cut
    patched_agent.install(chat)
    monkeypatch.setattr(patched_agent.module, "geocode_place", lambda name: dict(BUDAPEST))
    out = patched_agent.module.run_agent(CONVERSATION, state={"profile": PROFILE, "plan": plan})
    after = out["state"]["plan"]
    assert calls == ["intake", "editor"]                  # no second try to be cut off again
    assert "could not apply" not in out["response"]
    assert _starts(after, "lunch")[6] == ["13:00"]
    assert _starts(after, "")[7] == _starts(plan, "")[7]           # day 7 as it was
    assert all("16:30" <= t <= "17:30" for ts in _starts(after, "christmas market").values()
               for t in ts)


def test_two_markets_on_one_day_both_go_after_the_cutoff():
    """Live, day 3 had two markets: the second could not go to 17:00, where the first already
    was, because the one already there was taken to come first and nothing was pushed."""
    first = _item("17:00", 120, "Visit Óbuda Christmas Market")
    second = _item("14:00", 90, "Walk along Danube and visit Erzsébet Square Christmas Market")
    dinner = _item("19:00", 90, "Dinner at a local restaurant")
    placed = A._placed([second, first, dinner], second, dict(second), 17 * 60)
    assert [(i["time"], i["name"][:10]) for i in placed] == [
        ("17:00", "Walk along"), ("18:30", "Visit Óbud"), ("20:30", "Dinner at ")]


def test_what_already_fit_takes_back_its_slot_from_what_the_edit_moved_there():
    """Live (page run 5): the market at Basilica Square was at 16:30 already; the editor gave
    16:30 to the Vörösmarty market, moved from 11:00, and pushed the Basilica one to 21:00."""
    def day(*items):
        return schemas.validate_draft_plan({"days": [{"day": 1, "items": list(items)}],
                                            "time_rules": RULES})
    before = day(_item("11:00", 90, "Visit Christmas Market at Vörösmarty Square"),
                 _item("13:00", 90, "Lunch at a mid-range restaurant"),
                 _item("15:00", 60, "Relax at a cozy café"),
                 _item("16:30", 90, "Visit Christmas Market at Basilica Square"),
                 _item("18:30", 90, "Dinner at a local bistro"))
    edited = day(_item("13:00", 90, "Lunch at a mid-range restaurant"),
                 _item("15:00", 60, "Relax at a cozy café"),
                 _item("16:30", 90, "Visit Christmas Market at Vörösmarty Square"),
                 _item("18:30", 90, "Dinner at a local bistro"),
                 _item("21:00", 90, "Visit Christmas Market at Basilica Square"))
    # A day of its own, not the last day of a trip with a flight to catch.
    free_day = {**PROFILE, "start_time": "", "end_time": "", "end_point": ""}
    kept = A._keep_in_place(before, edited, free_day)["days"][0]["items"]
    assert [(i["time"], i["name"]) for i in kept] == [
        ("13:00", "Lunch at a mid-range restaurant"), ("15:00", "Relax at a cozy café"),
        ("16:30", "Visit Christmas Market at Basilica Square"),
        ("18:00", "Visit Christmas Market at Vörösmarty Square"),
        ("19:30", "Dinner at a local bistro")]


def test_nothing_is_pushed_back_more_than_ninety_minutes():
    """Live (page run 6): the editor moved day 1's café from 16:00 to 20:30 and dinner from
    17:30 to 22:00, and the day ran fourteen hours."""
    market = _item("12:00", 120, "Visit Christmas Market at Vörösmarty Square")
    cafe, dinner = _item("16:00", 60, "Coffee at Gerbeaud"), _item("17:00", 90, "Dinner")
    # At 16:00 for two hours, the café would go to 18:00: two hours later, too far.
    assert A._placed([market, cafe, dinner], market, dict(market), 16 * 60) is None
    # For an hour and a half, it goes to 17:30 and dinner to 18:30: ninety minutes each.
    short = dict(market, duration_min=90)
    assert [(i["time"], i["name"][:6]) for i in
            A._placed([short, cafe, dinner], short, dict(short), 16 * 60)] == [
        ("16:00", "Visit "), ("17:30", "Coffee"), ("18:30", "Dinner")]


def test_a_market_put_at_the_cutoff_on_top_of_a_cafe_moves_on_past_it():
    """Live (page run 12): the editor put day 2's market at 16:30, the earliest it could be,
    over the café from 16:00 to 17:00; code took 16:30 to be near enough and left it there."""
    free_day = {**PROFILE, "start_time": "", "end_time": "", "end_point": ""}

    def day(*items):
        return schemas.validate_draft_plan({"days": [{"day": 2, "items": list(items)}],
                                            "time_rules": RULES})
    before = day(_item("12:30", 75, "Lunch at a local bistro"),
                 _item("14:00", 90, "Visit Christmas Market at Basilica Square"),
                 _item("16:00", 60, "Cozy café visit at Café Csiga"),
                 _item("18:00", 90, "Dinner at mid-range restaurant"))
    edited = day(_item("13:00", 75, "Lunch at a local bistro"),
                 _item("16:00", 60, "Cozy café visit at Café Csiga"),
                 _item("16:30", 90, "Visit Christmas Market at Basilica Square"),
                 _item("18:00", 90, "Dinner at mid-range restaurant"))
    kept = A._settle_timing(before, edited, free_day)["days"][0]["items"]
    assert [(i["time"], i["name"]) for i in kept if not A._is_free_time(i)] == [
        ("13:00", "Lunch at a local bistro"), ("16:00", "Cozy café visit at Café Csiga"),
        ("17:00", "Visit Christmas Market at Basilica Square"),
        ("18:30", "Dinner at mid-range restaurant")]
    assert not [d for d in audit.check_schedule({"days": [{"day": 2, "items": kept}]})
                if " runs to " in d]
