"""Deterministic checks over a draft itinerary.

Everything here is arithmetic or table lookup — no LLM call, no network. The Reflection
Layer is a model asked to judge a plan, and models check clock arithmetic unreliably: a day
whose items overlap by 20 minutes, or that ends at 01:40, is something a critic notices
only sometimes. Computing those defects here and handing the critic a concrete list is both
more reliable and cheaper, because the critic then spends its attention on judgement — is
this day too packed, does it match their interests — rather than re-deriving sums.

Nothing here rewrites the plan. Every check reports and lets the critic decide — including
the cost checks, which used to impose per-person food-price floors and no longer do: the
floor overwrote costs that had been researched correctly.
"""
import math
import re

# --- Meal venues -----------------------------------------------------------------------
# Meals point at an AREA rather than a named restaurant. A restaurant recalled from model
# memory cannot be verified — it may have closed or been renamed — and a map pin presents it
# as fact. An area is real by construction; the character of the place goes in the note.
_MEAL_WORDS = ("breakfast", "brunch", "lunch", "dinner", "supper", "coffee", "cafe",
               "café", "drinks", "snack", "meal")

# Words that mark a venue as a specific business rather than a district.
_BUSINESS_MARKERS = ("restaurant", "bistro", "trattoria", "osteria", "brasserie", "grill",
                     "bar ", "pub", "hospoda", "kavárna", "cafe", "café", "steakhouse",
                     "pizzeria", "bakery", "deli", "&", "'s")


def is_meal(name):
    n = (name or "").lower()
    return any(w in n for w in _MEAL_WORDS)


# Open-ended blocks: the traveller chooses what to do, so there is no single place to pin.
_FLEXIBLE_WORDS = ("free time", "free afternoon", "free morning", "free evening", "flexible",
                   "downtime", "at leisure", "leisure time", "rest", "buffer", "your choice",
                   "optional", "shopping", "wander", "explore as you like", "unstructured")


def is_flexible(name):
    n = (name or "").lower()
    return any(w in n for w in _FLEXIBLE_WORDS)


# Items whose value is the journey rather than the place.
#
# Narrowed deliberately. "back to", "return to" and "depart" also describe ordinary stops
# ("head back to the square for dinner"), so they turned sightseeing into routes. What is
# left names a mode of travel or an explicit transfer.
_TRANSFER_HINTS = ("transfer", "travel to", "walk to", "tram to", "metro to", "train to",
                   "bus to", "taxi to", "drive to", "ride to", "transit to", "journey to",
                   "to the airport", "to airport", "to the station", "to the hotel")


def is_transfer(name):
    n = (name or "").strip().lower()
    return any(h in n for h in _TRANSFER_HINTS)


def looks_like_a_business(venue):
    """Heuristic: does this venue name an establishment rather than an area?"""
    v = (venue or "").strip().lower()
    if not v:
        return False
    if any(m in v for m in _BUSINESS_MARKERS):
        return True
    return bool(re.match(r"^(u |the )\w", v))


# --- Food costs ------------------------------------------------------------------------
# --- Schedule arithmetic ----------------------------------------------------------------
_TIME = re.compile(r"^\s*(\d{1,2})[:.](\d{2})\s*$")


def _minutes(time_str):
    """"09:30" -> 570. None when unparseable, so callers skip rather than guess."""
    m = _TIME.match(time_str or "")
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return h * 60 + mi if 0 <= h < 24 and 0 <= mi < 60 else None


def _hhmm(total):
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


# Sleeping is not an activity. A planner that writes "Lodging overnight, 22:00, 480 min"
# has described going to bed, but the schedule arithmetic below reads it as an eight-hour
# engagement — so the day "ends at 06:00 the next morning" and "runs 22h end to end", and
# every night of the trip becomes two defects the planner is then sent off to fix. It
# cannot fix them, because nothing is wrong. Their duration is dropped here instead: the
# item still anchors the end of the day, it just does not stretch it.
_OVERNIGHT_WORDS = ("overnight", "lodging", "night at", "check out", "check-out",
                    "sleep", "bed for the night")


def is_overnight(item):
    """True when an item is the traveller going to bed rather than doing something."""
    name = (item.get("name") or "").lower()
    if any(w in name for w in _OVERNIGHT_WORDS):
        return True
    # Unnamed but unmistakable: six hours or more starting in the evening. Six, not four —
    # a long dinner and a bar afterwards is a real late night and must still be reported.
    start, dur = _minutes(item.get("time")), int(item.get("duration_min") or 0)
    return start is not None and start >= 20 * 60 and dur >= 360


def _duration_of(item):
    """Scheduled minutes an item actually occupies. Overnight stays occupy none."""
    return 0 if is_overnight(item) else max(0, int(item.get("duration_min") or 0))


def check_schedule(plan, profile=None):
    """Report concrete timing defects as short, traveller-readable strings.

    Deliberately conservative: an item with an unparseable time is skipped rather than
    guessed at. A false "these overlap" is worse than a missed one, because it sends the
    planner off to rewrite a day that was fine.
    """
    profile = profile or {}
    problems = []
    for day in plan.get("days", []):
        n = day.get("day")
        timed = []
        for it in day.get("items", []):
            start = _minutes(it.get("time"))
            if start is None:
                continue
            timed.append((start, start + _duration_of(it), it.get("name") or "item"))

        for i in range(1, len(timed)):
            prev_start, prev_end, prev_name = timed[i - 1]
            start, _, name = timed[i]
            if start < prev_start:
                problems.append(f"Day {n}: '{name}' is scheduled before '{prev_name}' "
                                "but listed after it.")
            elif start < prev_end:
                problems.append(f"Day {n}: '{prev_name}' runs to {_hhmm(prev_end)} but "
                                f"'{name}' starts at {_hhmm(start)}.")

        if timed:
            last_end = max(e for _, e, _ in timed)
            first_start = min(s for s, _, _ in timed)
            if last_end > 24 * 60:
                problems.append(f"Day {n} ends at {_hhmm(last_end)} the next morning.")
            elif last_end > 23 * 60 + 30:
                problems.append(f"Day {n} ends very late ({_hhmm(last_end)}).")
            if last_end - first_start > 14 * 60:
                problems.append(f"Day {n} runs {(last_end - first_start) // 60}h end to end — "
                                "too long for one day.")

    problems.extend(_check_free_but_priced(plan))
    problems.extend(_check_gaps(plan))
    problems.extend(_check_trip_anchors(plan, profile))
    return problems


def check_days(plan, profile=None):
    """Every requested day exactly once. Returns defects, one per day at fault.

    Observed: a 3-day Budapest trip came back with day 1 only, and the review passed it —
    nothing compared the days in the plan with the days asked for. A day with no activities
    counts as missing. Each defect starts "Day N:", so it is re-verified like the timing
    defects after a fix.
    """
    total = int((profile or {}).get("days") or 0)
    if total < 1:
        return []
    counts = {}
    for day in plan.get("days", []):
        if day.get("items"):
            counts[day.get("day")] = counts.get(day.get("day"), 0) + 1
    problems = []
    for n in range(1, total + 1):
        if not counts.get(n):
            problems.append(f"Day {n}: missing — the trip has {total} days and the itinerary "
                            f"has no activities for day {n}.")
        elif counts[n] > 1:
            problems.append(f"Day {n}: appears {counts[n]} times — each day must appear once.")
    for n in sorted(k for k in counts if isinstance(k, int) and not 1 <= k <= total):
        problems.append(f"Day {n}: outside the {total}-day trip.")
    return problems


def missing_days(plan, profile=None):
    """Requested day numbers the plan has no activities for."""
    total = int((profile or {}).get("days") or 0)
    present = {d.get("day") for d in plan.get("days", []) if d.get("items")}
    return [n for n in range(1, total + 1) if n not in present]


def _clock_in(text):
    """Pull a clock time out of "20/8 18:30" or "December 23 2:00 p.m.". None when there is
    no time of day.

    Observed: intake wrote a 14:00 flight as "December 23 2:00 p.m.", the a.m./p.m. was
    ignored, and the traveller was told the last day ran "past the 02:00 departure" — while
    a real problem, a taxi leaving at 12:00, went unreported. dates.clock reads a.m./p.m.
    and does not take "17.12.2027" for 17:12.
    """
    from . import dates
    return dates.clock(text)


def _last_day(days):
    """The last day with anything in it, by day number. Live, a 7-day draft came back with
    an empty day 8 after day 7; read as the last day, it hid day 7's departure from the
    check."""
    full = [d for d in days if d.get("items")]
    return max(full, key=lambda d: d.get("day") or 0) if full else None


def _check_trip_anchors(plan, profile):
    """The stated start and end of the trip are hard constraints, not preferences."""
    out = []
    days = plan.get("days") or []
    if not days:
        return out

    start_clock = _clock_in(profile.get("start_time"))
    if start_clock is not None:
        starts = [m for m in (_minutes(i.get("time")) for i in days[0].get("items", []))
                  if m is not None]
        if starts and min(starts) < start_clock:
            out.append(f"Day 1 starts at {_hhmm(min(starts))} but the trip does not begin "
                       f"until {_hhmm(start_clock)}.")

    end_clock = _clock_in(profile.get("end_time"))
    last = _last_day(days)
    if end_clock is not None and last:
        ends = [(_minutes(i.get("time")) or 0) + int(i.get("duration_min") or 0)
                for i in last.get("items", []) if _minutes(i.get("time")) is not None]
        if ends and max(ends) > end_clock:
            out.append(f"The last day runs to {_hhmm(max(ends))}, past the "
                       f"{_hhmm(end_clock)} departure.")
        elif ends and profile.get("end_point") \
                and end_clock - max(ends) < DEPARTURE_BUFFER_MIN:
            out.append(f"Only {end_clock - max(ends)} min between the last activity and the "
                       f"{_hhmm(end_clock)} departure — too tight.")
    return out


# Time between reaching the end point (an airport, a station) and departing. The planner is
# asked for 2-3h, and less than this is reported as too tight.
DEPARTURE_BUFFER_MIN = 120
# Earliest the last day may be made to start when it is laid out back from the departure.
_EARLIEST_LAST_DAY = 8 * 60


def _lay_back(spans, latest, floor):
    """(start, duration) spans laid out backward from `latest`: each ends by the time the
    next one starts and moves no earlier than that needs. None when the first would start
    before `floor`."""
    out, cursor = [], latest
    for start, dur in reversed(spans):
        end = min(start + dur, cursor)
        start = end - dur
        if start < floor:
            return None
        out.append((start, dur))
        cursor = start
    return out[::-1]


def fit_departure(plan, profile):
    """Lay the last day out backward from the departure, so it reaches the end point with
    the buffer to spare. Returns (plan, arrival) — arrival in minutes after midnight when the
    day was moved, else None and the plan unchanged.

    Observed: told to leave 2-3h, the planner had the airport taxi arrive at 13:00 for a
    14:00 flight; sent back to fix it, it made that 13:00 → 12:00 → 13:00 again across runs.
    Arithmetic, so done here: the last item ends at departure minus the buffer, and each
    earlier one ends by the time the next starts — moved earlier, keeping its length, only as
    far as that needs. If that would start the day earlier than it starts now, stops other
    than journeys are shortened to two-thirds (30 min at least) first; if it still cannot
    fit, the day may start at 08:00. A day that does not fit even so is left as it was, and
    the check above still reports it.
    """
    profile = profile or {}
    end_clock = _clock_in(profile.get("end_time"))
    days = plan.get("days") or []
    last = _last_day(days)
    if end_clock is None or last is None:
        return plan, None
    latest = end_clock - (DEPARTURE_BUFFER_MIN if profile.get("end_point") else 0)
    timed = [(i, _minutes(it.get("time")), _duration_of(it), it)
             for i, it in enumerate(last.get("items", [])) if _minutes(it.get("time")) is not None]
    if not timed or max(s + d for _, s, d, _ in timed) <= latest:
        return plan, None
    starts = [s for _, s, _, _ in timed]
    # An item at or after the departure ("Flight home, 14:00") is not part of the day, and a
    # day listed out of order is the schedule check's to report; neither is rearranged.
    if starts != sorted(starts) or max(starts) >= end_clock:
        return plan, None
    full = [(s, d) for _, s, d, _ in timed]
    # A journey keeps its length, by the rule the map links use: it has a starting point and
    # its name says it is one. The planner fills venue_from loosely — live, a market visit and
    # breakfast had one — so venue_from alone would leave nothing to shorten.
    def keeps_length(n, it):
        return n == len(timed) - 1 or bool(it.get("venue_from") and is_transfer(it.get("name")))

    short = [(s, d if keeps_length(n, it) else min(d, max(30, round(d * 2 / 3))))
             for n, (_, s, d, it) in enumerate(timed)]
    first, early = starts[0], min(starts[0], _EARLIEST_LAST_DAY)
    for floor, spans in ((first, full), (first, short), (early, full), (early, short)):
        laid = _lay_back(spans, latest, floor)
        if laid:
            break
    else:
        return plan, None
    items = list(last.get("items", []))
    for (i, _, _, it), (start, dur) in zip(timed, laid):
        moved = {**it, "time": _hhmm(start)}
        if not is_overnight(it):
            moved["duration_min"] = dur
        items[i] = moved
    return ({**plan, "days": [{**d, "items": items} if d is last else d for d in days]},
            max(s + d for s, d in laid))


# --- Opening hours ----------------------------------------------------------------------
def _parse_osm_hours(spec):
    """(open, close) minute spans for a simple OSM opening_hours string.

    Handles the common shapes ("Mo-Su 09:00-17:00", "09:00-17:00", "24/7") and gives up on
    anything more exotic. Giving up returns None, which callers treat as UNKNOWN — never as
    closed, because a wrong "this is shut" would move a stop that was perfectly fine.
    """
    s = (spec or "").strip().lower()
    if not s:
        return None
    if "24/7" in s:
        return [(0, 24 * 60)]
    spans = re.findall(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})", s)
    if not spans:
        return None
    out = []
    for h1, m1, h2, m2 in spans:
        start, end = int(h1) * 60 + int(m1), int(h2) * 60 + int(m2)
        if end <= start:
            end += 24 * 60                     # crosses midnight
        out.append((start, end))
    return out or None


# Hotels check guests in mid-afternoon. Earlier than this, a "check-in" is an assumption.
_CHECKIN_FROM_MIN = 14 * 60
_CHECKIN_WORDS = re.compile(r"\bcheck[\s-]?in\b", re.IGNORECASE)
_EARLY_ARRANGED = re.compile(r"early\s+check[\s-]?in", re.IGNORECASE)


def check_checkin(plan, profile=None):
    """Questions for the reviewer about a hotel check-in planned before mid-afternoon.

    Observed: a flight landing at 08:00 became "Check-in and rest at accommodation, 10:00".
    Not a defect — the traveller may have arranged it — so this goes down the weaker
    channel, as a question, and not at all when they said early check-in is arranged.
    """
    details = " ".join((profile or {}).get("details") or [])
    if _EARLY_ARRANGED.search(details):
        return []
    out = []
    for day in plan.get("days", []):
        for it in day.get("items", []):
            start = _minutes(it.get("time"))
            if start is not None and start < _CHECKIN_FROM_MIN \
                    and _CHECKIN_WORDS.search(it.get("name") or ""):
                out.append(f"Day {day.get('day')}: '{it.get('name')}' at {_hhmm(start)} assumes "
                           "an early check-in. Hotels usually check guests in from 14:00-15:00; "
                           "unless the traveller arranged it, make this a luggage drop.")
    return out


_WEEKDAY_CODES = ("mo", "tu", "we", "th", "fr", "sa", "su")
_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_DAY_CODE = r"(?:mo|tu|we|th|fr|sa|su)"
_DAY_SELECTOR = re.compile(r"^(" + _DAY_CODE + r"(?:\s*-\s*" + _DAY_CODE + r")?(?:\s*,\s*"
                           + _DAY_CODE + r"(?:\s*-\s*" + _DAY_CODE + r")?)*)\s+(.+)$")
_TIMES_ONLY = re.compile(r"^[\d:\-,\s]+$")


def _weekdays(selector):
    """{0..6} for an OSM day selector like "mo-fr", "sa,su", "fr-mo" (wraps)."""
    out = set()
    for part in selector.split(","):
        ends = [_WEEKDAY_CODES.index(x.strip()) for x in part.split("-")]
        first, last = ends[0], ends[-1]
        out.update(range(first, last + 1) if first <= last
                   else list(range(first, 7)) + list(range(last + 1)))
    return out


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
# One date range of an OSM rule: "mar-sep", "apr 01-nov 05", "jan 01-04", "dec 24", "nov".
_DATE_RANGE = (rf"{_MON}(?:\s*\d{{1,2}})?"
               rf"(?:\s*-\s*(?:{_MON}(?:\s*\d{{1,2}})?|\d{{1,2}}))?")
_DATE_SELECTOR = re.compile(rf"^({_DATE_RANGE}(?:\s*,\s*{_DATE_RANGE})*)\s+(.+)$")
_ONE_RANGE = re.compile(rf"^({_MON})(?:\s*(\d{{1,2}}))?"
                        rf"(?:\s*-\s*(?:({_MON})(?:\s*(\d{{1,2}}))?|(\d{{1,2}})))?$")


def _date_ranges(selector):
    """[((month, day), (month, day))] for "jan 01-04,mar 01-apr 27"; None if unreadable.
    A month alone is the whole month: "mar-sep" runs from 1 March to the end of September."""
    out = []
    for part in selector.split(","):
        m = _ONE_RANGE.match(part.strip())
        if not m:
            return None
        mon1, day1, mon2, day2, day_only = m.groups()
        start = (_MONTHS.index(mon1) + 1, int(day1) if day1 else 1)
        if mon2:
            end = (_MONTHS.index(mon2) + 1, int(day2) if day2 else 31)
        elif day_only:
            end = (start[0], int(day_only))
        else:
            end = (start[0], start[1] if day1 else 31)
        out.append((start, end))
    return out


def _in_dates(date, ranges):
    """Whether a date falls in any of the ranges; "nov-feb" runs over the new year."""
    x = (date.month, date.day)
    return any(a <= x <= b if a <= b else (x >= a or x <= b) for a, b in ranges)


def has_dates(spec):
    """Whether an opening_hours spec has rules for some dates or months only."""
    return any(_DATE_SELECTOR.match(r.strip()) for r in (spec or "").lower().split(";"))


def hours_on(spec, weekday, date=None):
    """(open, close) spans on a weekday (0 = Monday); [] when the spec says it is closed
    that day; None when the spec is beyond simple reading — callers then fall back to the
    weekday-blind check rather than guess.

    "Mo-Fr 06:00-18:00; Sa 06:00-16:00; Su 10:00-16:00" on a Saturday is 06:00-16:00. Later
    rules override earlier ones, as in OpenStreetMap. Public-holiday rules ("PH off") are
    skipped: the dates checked here are not known to be holidays.

    Rules for some dates or months ("Apr 01-Nov 05 Tu-Su 09:00-17:00", "Nov-Feb Fr
    10:00-14:00", "Dec 24 off") are read when `date` is given and make the spec unreadable
    when it is not. Observed: the open-air museum's "Apr 01-Nov 05 Tu-Su 09:00-17:00" was
    treated as unknown, and a visit on Monday 20 December — closed for the winter, and on
    Mondays — went unreported. A date no rule covers is closed, as a weekday is.
    """
    s = (spec or "").strip().lower()
    if not s:
        return None
    if "24/7" in s:
        return [(0, 24 * 60)]
    found = None
    for rule in (r.strip() for r in s.split(";")):
        if not rule or rule.startswith("ph"):
            continue
        in_dates = True
        dated = _DATE_SELECTOR.match(rule)
        if dated:
            ranges = _date_ranges(dated.group(1))
            if date is None or ranges is None:
                return None
            in_dates, rule = _in_dates(date, ranges), dated.group(2).strip()
        m = _DAY_SELECTOR.match(rule)
        if m:
            days, times = _weekdays(m.group(1)), m.group(2).strip()
        elif rule in ("off", "closed") or _TIMES_ONLY.match(rule):
            days, times = set(range(7)), rule
        else:
            return None
        if not in_dates or weekday not in days:
            continue
        if times in ("off", "closed"):
            found = []
            continue
        spans = _parse_osm_hours(times)
        if not spans or not _TIMES_ONLY.match(times):
            return None
        found = spans
    return found if found is not None else []


def check_opening_hours(plan, hours_by_venue, profile=None):
    """Flag items scheduled outside hours a real lookup actually returned.

    `hours_by_venue` holds only venues we have hours for. Anything absent is unknown and is
    not checked: the point is to use facts we have, not to invent the ones we lack.

    When the trip's dates are known, each day is checked against its own weekday's hours.
    Without them any of the week's hours would do, which is how a Saturday visit to a
    market running to 16:30 passed — it would have fitted a weekday.
    """
    from . import dates
    problems = []
    on = dates.day_dates(profile) if profile else {}
    lookup = {k.strip().lower(): v for k, v in (hours_by_venue or {}).items() if v}
    for day in plan.get("days", []):
        n = day.get("day")
        weekday = on[n].weekday() if n in on else None
        for it in day.get("items", []):
            spec = lookup.get((it.get("venue") or "").strip().lower())
            start = _minutes(it.get("time"))
            if not spec or start is None:
                continue
            end = start + max(0, int(it.get("duration_min") or 0))
            spans = hours_on(spec, weekday, on[n]) if weekday is not None else None
            if spans is not None:
                name = _WEEKDAY_NAMES[weekday]
                # Hours that change with the season hold for that date, not for every such
                # weekday, and the message says so.
                dated = has_dates(spec)
                when = f"{name} {on[n].day} {on[n]:%B}" if dated else name
                shown = " ".join(spec.split())
                if spans == []:
                    problems.append(
                        f"Day {n}: on {when}, '{it.get('name')}' is scheduled but "
                        f"{it.get('venue')} is closed "
                        + (("that day" + (f" ({shown})" if len(shown) <= 80 else ""))
                           if dated else f"on {name}s ({shown})") + ".")
                elif not any(o <= start and end <= c for o, c in spans):
                    hours = ", ".join(f"{_hhmm(o)}-{_hhmm(c)}" for o, c in spans)
                    problems.append(f"Day {n}: on {when}, '{it.get('name')}' is "
                                    f"{_hhmm(start)}-{_hhmm(end)} but {it.get('venue')} is "
                                    f"open {hours} " + ("that day." if dated
                                                        else f"on {name}s."))
                continue
            spans = _parse_osm_hours(spec)
            if spans and not any(o <= start and end <= c for o, c in spans):
                problems.append(f"Day {n}: '{it.get('name')}' is "
                                f"{_hhmm(start)}-{_hhmm(end)} but {it.get('venue')} "
                                f"opens {spec}.")
    return problems


# --- Salvage ------------------------------------------------------------------------------
# Fallback times for a day assembled without the planner. Deliberately plain: this runs when
# the model could not finish, so the aim is a usable shape, not a clever one.
def km_between(a_lat, a_lon, b_lat, b_lon):
    """Great-circle distance in km. Used to reject a lookup that landed in another region."""
    r_lat1, r_lat2 = math.radians(a_lat), math.radians(b_lat)
    d_lat, d_lon = math.radians(b_lat - a_lat), math.radians(b_lon - a_lon)
    h = (math.sin(d_lat / 2) ** 2
         + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(d_lon / 2) ** 2)
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


_SALVAGE_SLOTS = [("09:00", 120), ("11:30", 90), ("13:30", 60), ("15:00", 120),
                  ("17:30", 90), ("19:30", 90)]


def salvage_plan(profile, venues):
    """Build a real itinerary from places already looked up, when the planner cannot finish.

    The alternative is a page of "Explore <city> (self-guided)", which throws away everything
    the run learned — the venues it found, their addresses and opening hours. Spreading those
    across the days gives the traveller something they can actually use, and the caveat above
    it says plainly that it was assembled without the planner.

    Returns None when there is nothing real to place, so the caller keeps its own fallback.
    """
    named = [v for v in dict.fromkeys(venues or []) if v and v.strip()]
    if not named:
        return None

    days_count = max(1, int(profile.get("days") or 1))
    dest = profile.get("destination") or "town"

    # Round-robin, not consecutive chunks. Chunking gave every day `ceil(n/days)` venues and
    # broke out of the loop on the first empty chunk, so eight venues over five days filled
    # four days and DROPPED day 5 — a five-day trip delivered as a four-day itinerary, which
    # the Plan Editor then refuses to repair because adding a day is not an edit it allows.
    # Dealing round-robin spreads the shortfall across the days instead of off the end.
    buckets = [[] for _ in range(days_count)]
    for i, venue in enumerate(named[:days_count * len(_SALVAGE_SLOTS)]):
        buckets[i % days_count].append(venue)

    days = []
    for index, chunk in enumerate(buckets):
        # cost_missing, not a price of zero. Salvage knows the names of places and nothing
        # else; presenting that as free is a claim about money the run never checked.
        items = [{"time": time_str, "name": venue, "venue": venue,
                  "duration_min": minutes, "cost_eur": 0, "cost_missing": True,
                  "note": "Times are a suggestion — check opening hours before you go."}
                 for venue, (time_str, minutes) in zip(chunk, _SALVAGE_SLOTS)]
        if not items:
            # Fewer venues than days. An empty day renders as "(No items planned.)", which
            # reads as a bug; say what the day is instead.
            items = [{"time": "09:00", "name": f"Explore {dest} (self-guided)",
                      "venue": dest, "duration_min": 240, "cost_eur": 0,
                      "cost_missing": True,
                      "note": "The planner ran out of time before filling this day."}]
        days.append({"day": index + 1, "title": f"Day {index + 1} in {dest}",
                     "items": items})
    if not days:
        return None
    return {"days": days, "total_cost_eur": 0, "salvaged": True}


# A note naming a price on an item that costs nothing is the plan contradicting itself:
# "taxi or Leonardo Express" at EUR0, or a coffee described as EUR1.50 inside a free walking
# block. Flagged rather than corrected — only the planner knows which option it meant, and
# inventing a number here would be the same guess in a different place.
_PRICE_IN_TEXT = re.compile(
    r"(?:EUR|€)\s?\d|\d+\s?(?:EUR|€)|\bcosts? depends\b|\bfare\b|\bticket price\b", re.I)


def _check_free_but_priced(plan):
    out = []
    for day in plan.get("days", []):
        for it in day.get("items", []):
            if int(it.get("cost_eur") or 0) > 0:
                continue
            if _PRICE_IN_TEXT.search(it.get("note") or ""):
                out.append(f"Day {day.get('day')}: '{it.get('name')}' is priced at EUR0 but its "
                           "note mentions a cost — choose one option and put its price in "
                           "cost_eur.")
    return out


# --- Cost plausibility --------------------------------------------------------------------
# Live local prices are fetched once per run and handed to the planner, but nothing
# downstream proves the planner used them: EUR0 is a legal cost, so a plan that ignored the
# price block entirely still validates. A dinner costed at EUR0 with a note that says
# nothing about a price is the shape that produces — the check above only fires when the
# note contradicts the number, so a silently free meal passes it.
#
# These are reported apart from check_schedule because they are SUSPICIONS, not defects.
# A EUR0 dinner is usually a missing price and occasionally a meal the hotel includes, and
# only the note and the plan around it distinguish the two — which is a judgement, so the
# critic makes it. An earlier version imposed deterministic price floors here instead; it
# overwrote costs the planner had researched correctly, and is deliberately not coming back.
_COST_EXPLAINED = re.compile(
    r"\b(included|complimentary|free|no charge|covered|prepaid|paid for|"
    r"byo|bring your own|self[- ]catered)\b", re.I)

# Below this many items a EUR0 total is a short plan rather than an uncosted one.
_MIN_ITEMS_FOR_TOTAL = 4


# Rough per-person ceiling for a single meal, by budget tier, in EUR. Deliberately generous:
# this is a smell test for a price that contradicts the stated tier, not a price list, and it
# is reported to the critic as a question rather than asserted as a defect. Per-person price
# FLOORS were tried here once and removed — they overwrote costs that had been researched
# correctly. A ceiling is the opposite case and does not rewrite anything.
_MEAL_CEILING_EUR = {"low": 20, "mid-range": 45, "luxury": 250}


def check_costs(plan, profile=None):
    """Report costs that look like the live price data never reached the itinerary.

    Returns traveller-readable strings for the critic to judge. Nothing here rewrites the
    plan, and nothing here is asserted as fact.
    """
    out = []
    items = priced = 0
    tier = (profile or {}).get("budget")
    ceiling = _MEAL_CEILING_EUR.get(tier)
    for day in plan.get("days", []):
        for it in day.get("items", []):
            items += 1
            cost = int(it.get("cost_eur") or 0)
            name = it.get("name") or "item"
            if cost > 0:
                priced += 1
                if ceiling and cost > ceiling and is_meal(name) and not is_flexible(name):
                    out.append(f"'{name}' on day {day.get('day')} is EUR{cost} per person, "
                               f"which reads as well above {tier} for this destination. "
                               "Check it against the local prices given, or say in the note "
                               "what makes it cost that.")
                continue
            note = it.get("note") or ""
            if it.get("cost_missing"):
                # Recorded at validation: the planner returned no usable number for this
                # item at all. That is a fact rather than a guess about one, so it needs
                # none of the name and note heuristics the case below relies on.
                out.append(f"'{name}' on day {day.get('day')} was never priced — the "
                           "planner returned no cost for it. Price it from the local "
                           "prices given, or state in the note why it costs nothing.")
                continue
            if not is_meal(name) or is_flexible(name):
                continue
            if _COST_EXPLAINED.search(note):
                continue      # the note accounts for the zero; there is nothing to judge
            if _PRICE_IN_TEXT.search(note):
                continue      # already reported as a verified defect by the check above
            # Phrased without a "Day N:" prefix on purpose: that prefix marks a defect this
            # module computed, and the orchestrator re-derives those before delivery to
            # confirm they are still present. This one cannot be re-derived that way.
            out.append(f"'{name}' on day {day.get('day')} is priced at EUR0, and its note "
                       "does not say what makes a meal there free. Confirm the price, or "
                       "say in the note why it costs nothing.")
    if items >= _MIN_ITEMS_FOR_TOTAL and priced == 0:
        out.append(f"Nothing in this itinerary is costed — all {items} items are EUR0. The "
                   "traveller cannot budget from this; price it from local prices.")
    return out


# A long silent gap reads as a planning hole rather than deliberate free time.
_MAX_GAP_MIN = 90


def _check_gaps(plan):
    out = []
    for day in plan.get("days", []):
        items = [i for i in day.get("items", []) if _minutes(i.get("time")) is not None]
        for previous, nxt in zip(items, items[1:]):
            end = _minutes(previous.get("time")) + _duration_of(previous)
            gap = _minutes(nxt.get("time")) - end
            if gap > _MAX_GAP_MIN:
                out.append(f"Day {day.get('day')}: {gap} min unaccounted between "
                           f"'{previous.get('name')}' and '{nxt.get('name')}' — fill it or "
                           "say it is free time.")
    return out
