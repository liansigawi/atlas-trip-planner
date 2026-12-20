"""A stop on two days, and a stop on a day it is closed, handled in code.

From the December runs: told museums were closed on Monday, the repair step fixed it in 4 of
8 live attempts. Otherwise it swapped in another museum closed on Mondays, or copied stops
onto other days: the National Museum ended up on days 1, 4 and 5, and nothing in the code
noticed the repeats.
"""
from test_day_and_place_checks import PASS, _done, _plan, _run
from test_departure_continue_daytrip import WEEK, _item

TU_SU = "Tu-Su 10:00-18:00"                                   # the three museums, live
BATH = "Mo-Th 07:00-20:00; Fr 07:00-22:00; Sa,Su 08:00-20:00"  # Széchenyi, live
NM, HOT, MOFA, BATHS = ("Hungarian National Museum", "House of Terror Museum",
                        "Museum of Fine Arts", "Széchenyi Thermal Bath")
HOURS = {NM: TU_SU, HOT: TU_SU, MOFA: TU_SU, BATHS: BATH}


def _d(n, *items, town=None):
    day = {"day": n, "title": f"Day {n}", "items": list(items)}
    if town:
        day["town"] = town
    return day


def _stop(time_, venue, minutes=90):
    return _item(time_, f"Visit {venue}", minutes, venue, 10)


def _meal(time_, area):
    return _item(time_, "Lunch", 90, area, 15)


def _week(**days):
    """Seven days, each with its own stop, unless replaced."""
    base = {n: _d(n, _stop("11:00", f"Stop {n} Gallery"), _meal("13:00", "District 7"))
            for n in range(1, 8)}
    base.update({int(k[1:]): v for k, v in days.items()})
    return _plan(*[base[n] for n in range(1, 8)])


def _where(plan, venue):
    return [(d["day"], i["time"]) for d in plan["days"] for i in d["items"]
            if i["venue"] == venue]


# --- A stop on more than one day ---------------------------------------------------------
def test_a_stop_repeated_on_later_days_is_reported_on_each(patched_agent):
    """The live plan after "continue": the National Museum on days 1, 4 and 5."""
    mod = patched_agent.module
    plan = _week(d1=_d(1, _stop("11:00", NM), _meal("13:00", "District 7")),
                 d3=_d(3, _stop("16:30", HOT)),
                 d4=_d(4, _stop("09:30", MOFA), _stop("15:30", NM), _stop("17:30", HOT)),
                 d5=_d(5, _stop("14:30", "Hungarian National Museum, Budapest"),
                       _meal("13:00", "District 7")))
    assert mod._duplicate_stops(plan, WEEK) == [
        (f"Day 4: 'Visit {NM}' repeats {NM} from day 1 — keep it on one day and choose another "
         "stop here."),
        (f"Day 4: 'Visit {HOT}' repeats {HOT} from day 3 — keep it on one day and choose "
         "another stop here."),
        (f"Day 5: 'Visit Hungarian National Museum, Budapest' repeats {NM} from day 1 — keep it "
         "on one day and choose another stop here.")]
    # Lunch in District 7 on every day is not a repeat: meals point at an area by design.


def test_the_hotel_stations_and_journeys_are_not_repeats(patched_agent):
    """Live: "Return to Budapest" at the couple's hotel was reported as repeating day 1."""
    mod = patched_agent.module
    plan = _week(
        d1=_d(1, _item("10:00", "Luggage drop at hotel", 15, "Hotel Palazzo Zichy"),
              _stop("11:00", "Stop 1 Gallery"), _item("15:00", "Check in", 30,
                                                      "Hotel Palazzo Zichy")),
        d2=_d(2, _item("09:00", "Train to Szentendre", 40, "Budapest Nyugati Station", 4),
              _stop("11:00", "Stop 2 Gallery"),
              _item("16:30", "Return to Budapest", 40, "Hotel Palazzo Zichy", 4)),
        d5=_d(5, _item("09:00", "Train to Eger", 120, "Budapest Nyugati Station", 12),
              _stop("11:00", "Stop 5 Gallery")))
    assert mod._duplicate_stops(plan, WEEK) == []


def test_a_repeat_is_a_computed_defect_and_goes_to_the_repair(patched_agent):
    mod = patched_agent.module
    plan = _week(d2=_d(2, _stop("11:00", "Stop 1 Gallery")))
    [defect] = [d for d in mod._computed_defects(plan, WEEK) if "repeats" in d]
    assert defect.startswith("Day 2: 'Visit Stop 1 Gallery' repeats Stop 1 Gallery from day 1")
    assert mod._is_computed_defect(defect)
    fixed = _week()
    # Its slot is offered other places first; here the planner has none, so the repair is told.
    out, prompts, _ = _run(
        mod, WEEK, critic=lambda n, p: PASS,
        planner=lambda n, p: ({"slots": []} if '"slots"' in p
                              else _done(fixed if "Defects to fix" in p else plan)))
    assert any("Defects to fix" in p and defect in p for p in prompts["planner"])
    assert "repeats" not in out["response"]                     # and fixed it
    # A repair that leaves it keeps the warning.
    out, _, _ = _run(mod, WEEK, planner=lambda n, p: _done(plan), critic=lambda n, p: PASS)
    assert defect in out["state"]["plan"]["open_issues"] and defect in out["response"]


# --- A stop on a day it is closed, moved in code -----------------------------------------
def test_a_copy_on_its_closed_day_is_dropped_when_it_is_also_on_an_open_day(patched_agent):
    mod = patched_agent.module
    plan = _week(d1=_d(1, _stop("11:00", NM)),
                 d4=_d(4, _stop("11:00", NM), _meal("13:00", "District 7")))
    notes = []
    moved = mod._move_closed_stops(plan, WEEK, HOURS, notes)
    assert _where(moved, NM) == [(1, "11:00")]
    assert notes == [f"{NM} is on day 1 only: it is closed on day 4 (Mon 20 Dec)."]
    assert not mod._computed_defects(moved, WEEK, HOURS)


def test_a_stop_closed_on_its_day_swaps_with_one_open_in_its_slot(patched_agent):
    """Museum of Fine Arts on Monday; the baths, open on Mondays, on Sunday."""
    mod = patched_agent.module
    plan = _week(d3=_d(3, _stop("11:00", BATHS, 120), _meal("13:00", "District 7")),
                 d4=_d(4, _stop("11:00", MOFA), _meal("13:00", "District 7")))
    notes = []
    moved = mod._move_closed_stops(plan, WEEK, HOURS, notes)
    assert _where(moved, MOFA) == [(3, "11:00")] and _where(moved, BATHS) == [(4, "11:00")]
    assert [i["duration_min"] for i in moved["days"][2]["items"]] == [90, 90]   # own lengths
    assert notes == [(f"{MOFA} is on day 3 (Sun 19 Dec) rather than day 4 (Mon 20 Dec), when "
                      f"it is closed; {BATHS} took its place.")]
    assert not mod._computed_defects(moved, WEEK, HOURS)
    assert moved["days"][5] == plan["days"][5]                  # nothing else moves


def test_no_swap_without_known_open_hours_room_or_the_same_town(patched_agent):
    mod = patched_agent.module
    monday = _d(4, _stop("11:00", MOFA), _meal("13:00", "District 7"))
    cases = {
        "partner's hours unknown": _d(3, _stop("11:00", "Stop 3 Gallery")),
        "partner closed on Monday too": _d(3, _stop("11:00", HOT)),
        "museum closed in the partner's slot": _d(3, _stop("18:00", BATHS, 60)),
        "no room for the museum's 90 min": _d(3, _stop("11:00", BATHS, 45),
                                              _stop("12:00", "Stop 3 Gallery")),
        "partner in another town": _d(3, _stop("11:00", BATHS), town="Szentendre"),
    }
    for why, sunday in cases.items():
        plan = _week(d3=sunday, d4=monday)
        hours = {**HOURS, "Stop 3 Gallery": None}
        assert mod._move_closed_stops(plan, WEEK, hours) is plan, why


def test_the_planning_run_moves_a_closed_day_stop_without_a_repair(patched_agent):
    mod = patched_agent.module
    plan = _week(d3=_d(3, _stop("11:00", BATHS), _meal("13:00", "District 7")),
                 d4=_d(4, _stop("11:00", MOFA), _meal("13:00", "District 7")))
    maps = {v: {"ok": True, "status": "match", "query": v, "near": "Budapest",
                "place": {"name": v, "lat": 47.5, "lon": 19.05, "open_hours": h}}
            for v, h in HOURS.items()}
    out, prompts, _ = _run(mod, WEEK, planner=lambda n, p: _done(plan),
                           critic=lambda n, p: PASS, maps=maps)
    assert len(prompts["planner"]) == 1                         # no repair was needed
    assert "closed on Mondays" not in prompts["critic"][0]
    saved = out["state"]["plan"]
    assert _where(saved, MOFA) == [(3, "11:00")] and "open_issues" not in saved
    assert f"{MOFA} is on day 3 (Sun 19 Dec) rather than day 4" in out["response"]


def test_the_live_monday_is_untangled(patched_agent):
    """Day 4 as "continue" left it, live: three museums closed on Mondays, two of them also
    on other days. The copies go; the Museum of Fine Arts swaps with the baths."""
    mod = patched_agent.module
    plan = _week(d1=_d(1, _stop("11:00", NM), _meal("13:00", "District 7")),
                 d3=_d(3, _stop("11:00", BATHS), _stop("16:30", HOT)),
                 d4=_d(4, _stop("09:30", MOFA), _item("12:00", "Lunch", 90, "District 5", 15),
                       _stop("15:30", NM), _stop("17:30", HOT), _meal("19:30", "District 6")),
                 d5=_d(5, _stop("11:00", "Hungarian State Opera House", 60)))
    notes = []
    moved = mod._move_closed_stops(plan, WEEK, HOURS, notes)
    assert _where(moved, NM) == [(1, "11:00")] and _where(moved, HOT) == [(3, "16:30")]
    assert _where(moved, MOFA) == [(3, "11:00")] and _where(moved, BATHS) == [(4, "09:30")]
    assert not [d for d in mod._computed_defects(moved, WEEK, HOURS)
                if "closed" in d or "repeats" in d]
    assert len(notes) == 3
