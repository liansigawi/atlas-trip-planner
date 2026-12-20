"""Two faults from the December "continue" run.

1. The open-air museum's hours came back as "Apr 01-Nov 05 Tu-Su 09:00-17:00": closed for
   the winter and on Mondays. The check did not read date ranges, treated the hours as
   unknown, and the visit on Monday 20 December went unreported.
2. On the Szentendre day, the map links searched for "Open-Air Ethnographic Museum Budapest"
   and "Marzipan Museum Budapest": every link used the trip's destination.
"""
import datetime
import urllib.parse

from test_day_and_place_checks import _day, _plan
from test_departure_continue_daytrip import WEEK, _continue, _item

from agent import audit
from agent.schemas import validate_draft_plan

SKANZEN = "Apr 01-Nov 05 Tu-Su 09:00-17:00"                  # as the map returned it, live
DOHANY = ("Mar-Sep Su-Th 10:00-20:00;\nMar-Oct Fr 10:00-16:00;\nNov-Feb Su-Th 10:00-16:00;\n"
          "Nov-Feb Fr 10:00-14:00;\nMar-Apr Su-Th 10:00-16:00;\nOct Su-Th 10:00-16:00;\n"
          "Jan 01-04,Mar 01-Apr 27,Oct 01-26 10:00-17:30;")    # Dohány Street Synagogue, live


def _on(spec, y, m, d):
    date = datetime.date(y, m, d)
    return audit.hours_on(spec, date.weekday(), date)


# --- 1. Seasonal hours --------------------------------------------------------------------
def test_hours_for_some_months_or_dates_are_read_against_the_date():
    assert _on(SKANZEN, 2027, 12, 20) == []                     # December: closed for winter
    assert _on(SKANZEN, 2027, 6, 15) == [(540, 1020)]           # a Tuesday in season
    assert _on(SKANZEN, 2027, 6, 14) == []                      # a Monday in season
    assert _on(DOHANY, 2027, 12, 22) == [(600, 960)]            # Wednesday, Nov-Feb Su-Th
    assert _on(DOHANY, 2027, 12, 17) == [(600, 840)]            # Friday, Nov-Feb Fr
    assert _on(DOHANY, 2027, 12, 18) == []                      # Saturday: no rule
    assert _on(DOHANY, 2028, 1, 1) == [(600, 1050)]             # "Jan 01-04" comes last
    assert _on("Oct 15-Mar 15 Mo-Fr 09:00-16:00", 2028, 1, 10) == [(540, 960)]  # over New Year
    # Later rules override earlier ones, as in OpenStreetMap.
    assert _on("Mo-Su 10:00-20:00; Dec 24 off", 2027, 12, 24) == []
    assert _on("Mo-Su 10:00-20:00; Dec 24-26 10:00-14:00", 2027, 12, 25) == [(600, 840)]


def test_without_a_date_or_beyond_reading_the_hours_stay_unknown():
    assert audit.hours_on(SKANZEN, 0) is None                   # no date to read them by
    assert _on("Mar-Sep sunrise-sunset", 2027, 6, 15) is None
    assert _on("week 01-10 Mo-Fr 09:00-17:00", 2027, 1, 4) is None
    assert audit.hours_on("Tu-Su 10:00-18:00", 0) == []         # weekday rules as before


def test_a_visit_on_a_date_the_place_is_closed_is_caught():
    """The December trip: day 4 is Monday 20 December, day 6 Wednesday 22, day 2 Saturday 18."""
    plan = _plan(*[_day(n) for n in range(1, 8)])
    plan["days"][3]["items"] = [_item("13:00", "Visit Open-Air Ethnographic Museum", 90,
                                      "Open-Air Ethnographic Museum")]
    plan["days"][5]["items"] = [_item("09:00", "Visit Dohány Street Synagogue", 120,
                                      "Dohány Street Synagogue")]
    plan["days"][1]["items"] = [_item("11:00", "Visit Dohány Street Synagogue", 90,
                                      "Dohány Street Synagogue")]
    hours = {"Open-Air Ethnographic Museum": SKANZEN, "Dohány Street Synagogue": DOHANY}
    assert audit.check_opening_hours(plan, hours, WEEK) == [
        ("Day 2: on Saturday 18 December, 'Visit Dohány Street Synagogue' is scheduled but "
         "Dohány Street Synagogue is closed that day."),
        ("Day 4: on Monday 20 December, 'Visit Open-Air Ethnographic Museum' is scheduled but "
         "Open-Air Ethnographic Museum is closed that day (Apr 01-Nov 05 Tu-Su 09:00-17:00)."),
        ("Day 6: on Wednesday 22 December, 'Visit Dohány Street Synagogue' is 09:00-11:00 but "
         "Dohány Street Synagogue is open 10:00-16:00 that day.")]


def test_the_repair_step_sees_seasonal_closures_by_trip_day(patched_agent):
    mod = patched_agent.module
    plan = _plan(*[_day(n, "Open-Air Ethnographic Museum") for n in range(1, 8)])
    [entry] = mod._hours_for_fix(plan, WEEK, {"Open-Air Ethnographic Museum": SKANZEN})
    assert set(entry["by_trip_day"].values()) == {"closed"}     # all of 17-23 December


def test_continue_reports_a_new_stop_closed_for_the_season(patched_agent):
    """The live case: "continue" put the open-air museum on Monday 20 December."""
    mod = patched_agent.module
    defect = ("Day 4: on Monday, 'House of Terror' is scheduled but House of Terror is closed "
              "on Mondays (Tu-Su 10:00-18:00).")
    days = {n: _day(n, "Great Market Hall") for n in range(1, 8)}
    days[4] = _day(4, "Vajdahunyad Castle", "House of Terror")
    plan = validate_draft_plan({**_plan(*[days[n] for n in range(1, 8)]),
                                "opening_hours": {"House of Terror": "Tu-Su 10:00-18:00"},
                                "open_issues": [defect]})
    days[4] = {"day": 4, "title": "Day trip to Szentendre", "town": "Szentendre", "items": [
        _item("09:30", "Train to Szentendre", 40, "Szentendre", 3),
        _item("13:00", "Visit Open-Air Ethnographic Museum", 90, "Open-Air Ethnographic Museum")]}
    maps = {"Open-Air Ethnographic Museum": {
        "ok": True, "status": "match", "query": "Open-Air Ethnographic Museum",
        "near": "Szentendre",
        "place": {"name": "Open-Air Ethnographic Museum", "lat": 47.68, "lon": 19.05,
                  "open_hours": SKANZEN}}}
    saved, response, _, _, _ = _continue(mod, plan, [days[n] for n in range(1, 8)], maps=maps)
    closed = ("Day 4: on Monday 20 December, 'Visit Open-Air Ethnographic Museum' is scheduled "
              "but Open-Air Ethnographic Museum is closed that day (Apr 01-Nov 05 Tu-Su "
              "09:00-17:00).")
    assert closed in saved["open_issues"] and closed in response


# --- 2. Each item linked in the town it is in ---------------------------------------------
SZENTENDRE_DAY = {"day": 4, "title": "Day Trip to Szentendre", "town": "Szentendre", "items": [
    _item("09:00", "Travel to Szentendre", 40, "Szentendre Main Square", 8,
          venue_from="Budapest"),
    _item("09:45", "Visit Szentendre Main Square", 60, "Szentendre Main Square"),
    _item("10:45", "Visit Marzipan Museum", 60, "Marzipan Museum", 10),
    _item("13:00", "Visit Open-Air Ethnographic Museum", 90, "Open-Air Ethnographic Museum", 10),
    _item("14:30", "Return to Budapest", 40, "Budapest", 4),
    _item("19:00", "Visit Hungarian Parliament Building", 60, "Hungarian Parliament Building")]}


def _links(mod, day, destination="Budapest"):
    out = []
    for it in mod._with_map_links({"days": [day]}, destination)["days"][0]["items"]:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(it["map_url"]).query)
        out.append((q["origin"][0], q["destination"][0]) if it["is_leg"] else q["query"][0])
    return out


def test_a_day_trip_day_is_linked_in_the_town_each_item_is_in(patched_agent):
    """Day 4 as "continue" wrote it, live (stops abridged)."""
    mod = patched_agent.module
    assert _links(mod, SZENTENDRE_DAY) == [
        ("Budapest", "Szentendre Main Square"),      # the journey: from Budapest
        "Szentendre Main Square",
        "Marzipan Museum Szentendre",                # was "Marzipan Museum Budapest"
        "Open-Air Ethnographic Museum Szentendre",   # was "... Budapest"
        "Budapest",
        "Hungarian Parliament Building Budapest"]    # back in Budapest after the return


def test_a_return_journey_named_by_its_name_brings_the_links_back(patched_agent):
    """Live: the return train's venue was "City Center", and only its name said Budapest."""
    mod = patched_agent.module
    day = {"day": 4, "town": "Szentendre", "items": [
        _item("09:00", "Travel to Szentendre", 40, "Szentendre Main Square", 8,
              venue_from="City Center"),
        _item("10:00", "Visit Marzipan Museum", 60, "Marzipan Museum", 10),
        _item("14:30", "Return to Budapest", 40, "City Center", 4),
        _item("19:00", "Dinner", 90, "City Center", 20),
        _item("21:00", "Train back from Budapest to Szentendre", 40, "HÉV station", 4)]}
    assert mod._item_towns(day, "Budapest") == (
        "Budapest", ["Szentendre", "Szentendre", "Budapest", "Budapest", "Szentendre"])
    assert _links(mod, day)[:4] == [("City Center Budapest", "Szentendre Main Square"),
                                    "Marzipan Museum Szentendre", "City Center Budapest",
                                    "City Center Budapest"]


def test_a_train_given_its_departure_station_as_venue(patched_agent):
    """Live: "Train to Szentendre" had the venue and start "Budapest Nyugati Station", and
    was linked as directions from "Budapest Nyugati Station Szentendre"."""
    mod = patched_agent.module
    day = {"day": 4, "town": "Szentendre", "items": [
        _item("09:00", "Train to Szentendre", 60, "Budapest Nyugati Station", 4,
              venue_from="Budapest Nyugati Station"),
        _item("12:30", "Visit Marzipan Museum", 60, "Marzipan Museum", 10),
        _item("18:00", "Train back to Budapest", 60, "Szentendre", 4, venue_from="Szentendre"),
        _item("19:30", "Visit Hungarian Parliament Building", 60,
              "Hungarian Parliament Building")]}
    assert mod._item_towns(day, "Budapest") == (
        "Budapest", ["Szentendre", "Szentendre", "Budapest", "Budapest"])
    assert _links(mod, day) == [
        ("Budapest Nyugati Station", "Budapest Nyugati Station"),   # as written, not garbled
        "Marzipan Museum Szentendre", "Szentendre", "Hungarian Parliament Building Budapest"]


def test_a_day_based_in_another_town_and_a_day_at_home(patched_agent):
    mod = patched_agent.module
    eger = {"day": 2, "town": "Eger", "items": [_item("10:00", "Eger Castle", 120),
                                                _item("13:00", "Minaret", 30)]}
    assert _links(mod, eger) == ["Eger Castle", "Minaret Eger"]
    home = _day(1, "Great Market Hall", "Fisherman's Bastion")
    assert _links(mod, home) == ["Great Market Hall Budapest", "Fisherman's Bastion Budapest"]
    assert _links(mod, dict(home, town="Budapest, Hungary")) == _links(mod, home)


def test_the_rendered_day_trip_day_links_to_szentendre(patched_agent):
    mod = patched_agent.module
    plan = validate_draft_plan(_plan(*[_day(n, "Great Market Hall") for n in range(1, 4)],
                                     SZENTENDRE_DAY))
    text = mod._render_plan(dict(WEEK, days=4), plan)
    assert "query=Open-Air+Ethnographic+Museum+Szentendre" in text
    assert "Ethnographic+Museum+Budapest" not in text
    assert "origin=Budapest&destination=Szentendre+Main+Square)" in text
