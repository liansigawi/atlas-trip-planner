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
_OVERNIGHT_WORDS = ("overnight", "night at", "sleep", "bed for the night")
# Words that mean the night only in the evening, or for most of it: "Luggage drop at lodging"
# at 10:00 and "Breakfast at lodging" at 07:30 are things done there. Read as the night, they
# took no time — free time was put on top of the luggage drop, and the airport transfer was
# held to 90 minutes after a breakfast taken to end as it began, so it left 75 minutes early.
_NIGHT_PLACE_WORDS = ("lodging", "check out", "check-out")


def is_overnight(item):
    """True when an item is the traveller going to bed rather than doing something."""
    name = (item.get("name") or "").lower()
    if any(w in name for w in _OVERNIGHT_WORDS):
        return True
    start, dur = _minutes(item.get("time")), int(item.get("duration_min") or 0)
    if any(w in name for w in _NIGHT_PLACE_WORDS):
        return (start is not None and start >= 18 * 60) or dur >= 360
    # Unnamed but unmistakable: six hours or more starting in the evening. Six, not four —
    # a long dinner and a bar afterwards is a real late night and must still be reported.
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


# Words of a request that do not say WHAT is asked for: "spend time in cozy cafés" is cafés.
_REQUEST_FILLER = frozenset({
    "visit", "visiting", "see", "seeing", "enjoy", "enjoying", "spend", "spending", "time",
    "go", "going", "do", "doing", "try", "trying", "explore", "exploring", "experience",
    "experiencing", "have", "having", "take", "taking", "check", "out", "lots", "lot", "plenty",
    "some", "few", "couple", "many", "more", "most", "much", "really", "maybe", "also", "want",
    "like", "love", "would", "our", "we", "us", "my", "in", "at", "of", "the", "a", "an", "and",
    "to", "for", "with", "on", "during", "around", "into", "from", "any", "little", "bit", "by",
    "near", "good", "great", "nice", "cozy", "cosy", "cute", "lovely", "beautiful", "best",
    "amazing", "local", "traditional", "authentic", "typical", "famous", "popular", "real",
    "relaxing", "relaxed", "quiet", "lively", "fun", "interesting", "special", "different",
    "various", "day", "days", "trip", "place", "places", "things", "activities", "spots",
    "well", "hear", "listen", "watch", "live", "soak", "along", "across", "through"})
# Words that ask for the same thing.
_REQUEST_SYNONYMS = (
    {"cafe", "coffee", "coffeehouse", "coffeeshop"},
    {"food", "eat", "eating", "cuisine", "dining", "dine", "restaurant", "meal", "dish",
     "gastronomy"},
    {"drink", "wine", "beer", "cocktail", "bar", "pub"},
    {"bath", "spa"}, {"cruise", "boat"}, {"night", "evening", "nighttime"},
    {"christmas", "advent", "xmas"})
_FOOD_WORDS = _REQUEST_SYNONYMS[0] | _REQUEST_SYNONYMS[1] | _REQUEST_SYNONYMS[2]


def _stem(word):
    """A plural's singular: "markets" -> "market"; "Christmas" is not one."""
    return (word[:-1] if len(word) > 3 and word.endswith("s")
            and word[-2:] not in ("as", "is", "ss", "us") else word)


def _kind(word):
    """The kind of place a word names, in either number ("churches", "castle")."""
    from . import places
    return places.kind_of(word) or (places.kind_of(word[:-1]) if len(word) > 5 else None)


def _request_parts(request, towns=()):
    """What a request names, as sets of words: "visit Christmas markets and thermal baths" is
    [{christmas, market}, {thermal, bath}]. Parts that name nothing in particular are left
    out, so "relaxed sightseeing days" asks for nothing that can be checked."""
    from . import places
    parts = []
    for part in re.split(r"\s+and\s+|[,;/&+]", request or "", flags=re.IGNORECASE):
        words = {_stem(w) for w in places.tokens(part)
                 if w not in _REQUEST_FILLER and w not in towns}
        if words - {"sightseeing"}:
            parts.append(words)
    return parts


def _asks_same(word, have):
    """Whether one of an item's words says what a request's word does."""
    from . import places
    group = next((g for g in _REQUEST_SYNONYMS if word in g), {word})
    kind = _kind(word)
    return any(h in group or places._same_word(word, h) or (kind and _kind(h) == kind)
               for h in have)


def _serves(item, words):
    """Whether an item is what `words` ask for. Its label and venue must say so; its note
    counts only for food and drink ("relax in a café"), since a note also mentions what is
    merely nearby ("dinner near the Christmas market"). Of three words or more one may be
    missing: a "Danube cruise" is the "Danube river cruise"."""
    from . import places
    text = f"{item.get('name') or ''} {item.get('venue') or ''}"
    if words & _FOOD_WORDS:
        text += f" {item.get('note') or ''}"
        if is_meal(item.get("name")):
            text += " food"
    have = {_stem(w) for w in places.tokens(text)}
    missing = [w for w in words if not _asks_same(w, have)]
    return len(missing) <= (1 if len(words) >= 3 else 0)


def serves_request(item, request, towns=()):
    """Whether an item is part of what a request asks for, food and drink aside."""
    return any(_serves(item, words) for words in _request_parts(request, towns)
               if not words & _FOOD_WORDS)


def check_requests(plan, requests, towns=()):
    """A defect for each thing the traveller asked for that no day has.

    Observed: "We want to visit Christmas markets" was summarised as an interest in "food,
    culture", and a seven-day December itinerary came back with two food markets and no
    Christmas market. Nothing compared the plan with the request.
    """
    items = [i for d in plan.get("days", []) for i in d.get("items", [])]
    return [f'You asked for "{request}", but nothing in the itinerary is scheduled for it.'
            for request in dict.fromkeys(requests or [])
            if any(not any(_serves(i, words) for i in items)
                   for words in _request_parts(request, towns))]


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
        target, minimum, kind, _ = departure_rule(profile)
        if ends and max(ends) > end_clock:
            out.append(f"The last day runs to {_hhmm(max(ends))}, past the "
                       f"{_hhmm(end_clock)} departure.")
        elif ends and minimum and end_clock - max(ends) < minimum:
            gap = end_clock - max(ends)
            if kind == "international":
                out.append(f"Only {gap} min between reaching {profile['end_point']} and the "
                           f"{_hhmm(end_clock)} international flight — allow at least "
                           f"{span_text(minimum)} (aim for {span_text(target)}).")
            else:
                out.append(f"Only {gap} min between the last activity and the "
                           f"{_hhmm(end_clock)} departure — too tight.")
    return out


# Time between reaching the end point (an airport, a station) and departing. An international
# flight: arrive 3 hours before departure, and never less than 2 h 30 min — check-in, bag
# drop, security and passport control. A domestic flight or a train keeps two hours.
DEPARTURE_BUFFER_MIN = 120
INTERNATIONAL_TARGET_MIN = 180
INTERNATIONAL_MINIMUM_MIN = 150
_AIRPORT = re.compile(r"\b(air ?port|aéroport|aeroporto|aeropuerto|flughafen|repülőtér|"
                      r"lotnisko|letiště)\b", re.IGNORECASE)


def is_airport(place):
    return bool(_AIRPORT.search(place or ""))


def departure_rule(profile):
    """(target, minimum, kind, assumed) for reaching the end point before departing: the
    minutes to aim for, the fewest acceptable, "international"/"domestic" for a flight ("" for
    anything else), and whether the flight's type is assumed.

    A flight the traveller did not say was domestic or international is taken to be
    international — the longer buffer is the safe side of the guess, and the confirmation
    card says so (agent._departure_assumption). No end point: no buffer, only "not past the
    departure".
    """
    profile = profile or {}
    end_point = profile.get("end_point") or ""
    if not end_point:
        return 0, 0, "", False
    if not is_airport(end_point):
        return DEPARTURE_BUFFER_MIN, DEPARTURE_BUFFER_MIN, "", False
    kind = (profile.get("end_flight") or "").strip().lower()
    if kind == "domestic":
        return DEPARTURE_BUFFER_MIN, DEPARTURE_BUFFER_MIN, "domestic", False
    return (INTERNATIONAL_TARGET_MIN, INTERNATIONAL_MINIMUM_MIN, "international",
            kind != "international")


def span_text(minutes):
    """180 -> "3 h", 150 -> "2 h 30 min"."""
    hours, rest = divmod(int(minutes), 60)
    return " ".join(p for p in (f"{hours} h" if hours else "", f"{rest} min" if rest else "")
                    if p) or "0 min"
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


def _leave_later(plan, last, timed, arrive_by, profile):
    """The plan with the day's closing transfer moved later, to arrive by `arrive_by`, and
    the new arrival; (plan, None) when the day does not end with a transfer to the end point.

    A wait of more than 90 minutes after the item before it becomes free time, so the
    transfer still leaves on time. It used to be held to 90 minutes after that item instead:
    live, after breakfast until 08:15, the taxi for a 14:00 flight left at 09:45 and arrived
    at 10:30, three and a half hours early, while its note said three."""
    index, start, dur, item = timed[-1]
    end_point = (profile or {}).get("end_point") or ""
    venue = item.get("venue") or ""
    to_end = (is_transfer(item.get("name"))
              or (is_airport(end_point) and is_airport(venue))
              or venue.strip().lower() == end_point.strip().lower())
    if not to_end:
        return plan, None
    leave = arrive_by - dur
    if leave <= start:
        return plan, None
    items = list(last.get("items", []))
    items[index] = {**item, "time": _hhmm(leave)}
    if len(timed) > 1:
        before_index, before, before_dur, prev = timed[-2]
        wait = leave - (before + before_dur)
        if wait > _MAX_GAP_MIN:
            if "free time" in (prev.get("name") or "").lower():
                items[before_index] = {**prev, "duration_min": before_dur + wait}
            else:
                items.insert(index, {
                    "time": _hhmm(before + before_dur), "name": "Free time",
                    "venue": prev.get("venue") or "", "venue_from": "",
                    "duration_min": wait, "cost_eur": 0,
                    "note": "Time to pack, check out and relax before leaving for "
                            f"{end_point or 'the airport'}."})
    return ({**plan, "days": [{**d, "items": items} if d is last else d
                              for d in plan.get("days") or []]}, leave + dur)


def fit_departure(plan, profile):
    """Lay the last day out backward from the departure, so it reaches the end point with
    the buffer to spare. Returns (plan, arrival) — arrival in minutes after midnight when the
    day was moved, else None and the plan unchanged.

    Observed: told to leave 2-3h, the planner had the airport taxi arrive at 13:00 for a
    14:00 flight; sent back to fix it, it made that 13:00 → 12:00 → 13:00 again across runs.
    Arithmetic, so done here. The last item — the transfer — ends at the arrival time, which
    is departure minus the target buffer (departure_rule), so it starts at that arrival time
    minus its travel time (its duration: measured where the route pass could, else the
    planner's estimate). Each earlier item ends by the time the next starts — moved earlier,
    keeping its length, only as far as that needs. If that would start the day earlier than
    it starts now, stops other than journeys are shortened to two-thirds (30 min at least)
    first; if it still cannot fit, the day may start at 08:00. If the target cannot be met
    the minimum buffer is tried the same way. A day that meets neither is left as it was,
    and the check above still reports it.

    Too early is fixed too, when the day ends with the transfer: live, a first draft had the
    taxi for a 14:00 flight leave at 07:30, six hours early. It then leaves at the target
    arrival minus its travel time, and a long wait before it is free time (_leave_later).
    """
    profile = profile or {}
    end_clock = _clock_in(profile.get("end_time"))
    days = plan.get("days") or []
    last = _last_day(days)
    if end_clock is None or last is None:
        return plan, None
    target, minimum, _, _ = departure_rule(profile)
    timed = [(i, _minutes(it.get("time")), _duration_of(it), it)
             for i, it in enumerate(last.get("items", [])) if _minutes(it.get("time")) is not None]
    arrival = max(s + d for _, s, d, _ in timed) if timed else None
    if arrival is not None and target and arrival < end_clock - target:
        return _leave_later(plan, last, timed, end_clock - target, profile)
    if arrival is None or arrival <= end_clock - target:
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
    laid = None
    for buffer in dict.fromkeys((target, minimum)):
        latest = end_clock - buffer
        if arrival <= latest:             # already within this buffer: nothing to gain
            break
        laid = next((lay for lay in (_lay_back(spans, latest, floor) for floor, spans in
                                     ((first, full), (first, short), (early, full),
                                      (early, short))) if lay), None)
        if laid:
            break
    if not laid:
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
_CHECKIN = r"check(?:ing)?[\s-]?in(?:to)?\b"
_CHECKIN_WORDS = re.compile(r"\b" + _CHECKIN, re.IGNORECASE)
_EARLY_ARRANGED = re.compile(r"early\s+check[\s-]?in", re.IGNORECASE)
# The word used to say when something else happens, or that there is no check-in yet: "free
# time before check-in", "until the hotel's 15:00 check-in", "luggage drop, no check-in".
_BEFORE_CHECKIN = re.compile(
    r"\b(?:before|until|till?|pre|prior\s+to|ahead\s+of|pending|awaiting|wait(?:ing)?\s+for|"
    r"after|following|no|not|without)[\s-]+"
    r"(?:(?:the|your|our|their|a|hotel(?:['’]s)?|accommodation|apartment|room|official|"
    r"standard|regular|normal|actual|formal|later|(?:mid-?\s?)?afternoon|"
    r"\d{1,2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?)[\s-]+)*$", re.IGNORECASE)
# ... or with the later time it happens at: "luggage drop (check-in from 15:00)".
_CHECKIN_LATER = re.compile(
    r"^\W*(?:(?:is|opens|starts|begins|available|only)\s+)*"
    r"(?:(?P<later>later)\b|(?:from|after|at)\s+(?P<time>\d\S*(?:\s*[ap]\.?m\.?)?))",
    re.IGNORECASE)
# Checking in for the flight, not at the hotel.
_FLIGHT_BEFORE = re.compile(r"\b(?:airport|flight|airline|online|bag|baggage)[\s-]+$",
                            re.IGNORECASE)
_FLIGHT_AFTER = re.compile(r"^\s+(?:for|at)\s+(?:(?:the|your|our)\s+)?(?:\w+\s+){0,2}?"
                           r"(?:flight|airport)\b", re.IGNORECASE)


def is_hotel_checkin(name):
    """Whether an item IS the hotel check-in, rather than something timed around it.

    Observed: "Free time before check-in" at 13:30, with the check-in itself at 15:15, was
    reported as an early check-in. Told to "make this a luggage drop", the repair renamed it
    "Luggage drop and free time before check-in" — which was reported again.
    """
    from . import dates
    name = name or ""
    for m in _CHECKIN_WORDS.finditer(name):
        before, after = name[:m.start()], name[m.end():]
        if _BEFORE_CHECKIN.search(before) or _FLIGHT_BEFORE.search(before) \
                or _FLIGHT_AFTER.match(after):
            continue
        later = _CHECKIN_LATER.match(after)
        if later and (later.group("later")
                      or (dates.clock(later.group("time")) or 0) >= _CHECKIN_FROM_MIN):
            continue
        return True
    return False


def check_checkin(plan, profile=None):
    """Questions for the reviewer about a hotel check-in planned before mid-afternoon.

    Observed: a flight landing at 08:00 became "Check-in and rest at accommodation, 10:00".
    Not a defect — the traveller may have arranged it — so this goes down the weaker
    channel, as a question, and not at all when they said early check-in is arranged. Only
    the check-in itself is judged: a luggage drop or free time before it is what a morning
    arrival should have.
    """
    details = " ".join((profile or {}).get("details") or [])
    if _EARLY_ARRANGED.search(details):
        return []
    out = []
    for day in plan.get("days", []):
        for it in day.get("items", []):
            start = _minutes(it.get("time"))
            if start is not None and start < _CHECKIN_FROM_MIN \
                    and is_hotel_checkin(it.get("name")):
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


# A seasonal market or fair, named in an item's label: it is held outside the building its
# venue may name, and keeps its own hours.
_SEASONAL_EVENT = re.compile(r"\b(?:(?:christmas|xmas|advent|winter|holiday|easter)\s+"
                             r"(?:markets?|fairs?|festivals?)|fairs?|festivals?)\b", re.IGNORECASE)


def venue_hours_apply(item):
    """Whether the opening hours looked up for an item's venue are the item's own.

    Not for a seasonal market or fair the venue does not name: live, "St Stephen's Basilica
    Christmas Market" had the church as its venue, and the market at 18:30 was called closed
    because the church closes at 13:00 on Saturdays. The market is on the square outside it.
    """
    return not _SEASONAL_EVENT.search(item.get("name") or "") \
        or bool(_SEASONAL_EVENT.search(item.get("venue") or ""))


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
            if not spec or start is None or not venue_hours_apply(it):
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


# --- Timing the traveller asked for ----------------------------------------------------
# "Lunch no earlier than 1:00 PM", "the Christmas markets after sunset": a wish about when a
# kind of activity starts, held as a rule on the plan (schemas.time_rules) and checked here on
# every day. Live, an edit asking for both changed days 1 and 2 and left a market at 09:30 on
# day 4 and lunch at 12:00 on day 5, and said nothing about either.
SUNSET = "sunset"


def _rule_words(what):
    from . import places
    return {_stem(w) for w in places.tokens(what) if w not in _REQUEST_FILLER}


def rule_applies(item, rule, day_number):
    """Whether a timing rule is about this item: everything its "what" names is in the item's
    label or venue ("Christmas market" is not the food market at the Central Market Hall),
    on a day the rule covers. The note is not read: it mentions what is merely nearby, and a
    free morning's note says "before lunch"."""
    from . import places
    if rule.get("days") and day_number not in rule["days"]:
        return False
    name = item.get("name") or ""
    if is_transfer(name) or is_overnight(item):
        return False
    words = _rule_words(rule.get("what"))
    have = {_stem(w) for w in places.tokens(f"{name} {item.get('venue') or ''}")}
    return bool(words) and all(_asks_same(w, have) for w in words)


def _bound(value, sunset):
    """A rule's limit in minutes: a clock time, or that day's sunset; None when there is none
    or the sunset is unknown."""
    if not value:
        return None
    return sunset if value == SUNSET else _minutes(value)


def rule_phrase(rule):
    """"lunch no earlier than 13:00", "Christmas markets after sunset where possible"."""
    parts = []
    for key, sun, clock in (("not_before", "after sunset", "no earlier than"),
                            ("not_after", "before sunset", "no later than")):
        value = rule.get(key)
        if value:
            parts.append(sun if value == SUNSET else f"{clock} {value}")
    days = rule.get("days") or []
    on = (f" on day {days[0]}" if len(days) == 1 else
          " on days " + ", ".join(map(str, days[:-1])) + f" and {days[-1]}" if days else "")
    return (f"{rule.get('what')} {' and '.join(parts)}{on}"
            + (" where possible" if rule.get("preferred") else ""))


def breaks_rule(item, day_number, rule, sunset=None):
    """(earliest, latest) start the rule allows when this item's start breaks it, else None."""
    start = _minutes(item.get("time"))
    if start is None or not rule_applies(item, rule, day_number):
        return None
    after, before = _bound(rule.get("not_before"), sunset), _bound(rule.get("not_after"), sunset)
    if (after is not None and start < after) or (before is not None and start > before):
        return after, before
    return None


def meets_rules(item, day_number, rules, sunsets=None):
    """Whether an item's start keeps every timing rule about it (True when none is)."""
    sun = (sunsets or {}).get(day_number)
    return not any(breaks_rule(item, day_number, r, sun) for r in rules or [])


def _day_window(plan, day, profile):
    """(earliest, latest, why_early, why_late) any activity can be on this day: after the
    arrival transfer on day 1, before the departure transfer on the last day."""
    profile = profile or {}
    days = plan.get("days") or []
    timed = [i for i in day.get("items", []) if _minutes(i.get("time")) is not None]
    early, late, why_early, why_late = 0, 24 * 60, "", ""
    if days and day is days[0]:
        start = profile.get("start_point") or ""
        arrival = next((i for i in timed[:2] if is_transfer(i.get("name") or "")
                        and (is_airport(f"{i.get('name')} {i.get('venue_from')}")
                             or (start and start.lower() in (i.get("name") or "").lower()))),
                       None)
        if arrival:
            early = _minutes(arrival["time"]) + _duration_of(arrival)
            why_early = f"the day starts after the {arrival['time']} transfer from {start or 'the airport'}"
        elif _clock_in(profile.get("start_time")) is not None:
            early = _clock_in(profile.get("start_time"))
            why_early = f"you arrive at {_hhmm(early)}"
    if day is _last_day(days) and timed:
        last = timed[-1]
        end_point = profile.get("end_point") or ""
        if is_transfer(last.get("name") or "") and (
                is_airport(last.get("venue")) or (end_point and end_point.lower() in
                                                  (last.get("venue") or "").lower())):
            late = _minutes(last["time"])
            why_late = f"you leave for {last.get('venue') or end_point} at {last['time']}"
    return early, late, why_early, why_late


def time_rule_findings(plan, rules, sunsets=None, hours_by_venue=None, profile=None):
    """What the timing rules find on every day, as (open, impossible) lines.

    `open` are items breaking a rule that their day has room to keep: traveller-readable
    defects, which an edit, a fix or a "continue" can act on. `impossible` are those their day
    cannot keep — the flight leaves first, or the place is shut by then — said once, with
    why, and never sent back for a fix that cannot succeed.
    """
    from . import dates
    if not rules:
        return [], []
    sunsets = sunsets or {}
    on = dates.day_dates(profile) if profile else {}
    lookup = {k.strip().lower(): v for k, v in (hours_by_venue or {}).items() if v}
    found, impossible = [], []
    for day in plan.get("days", []):
        n = day.get("day")
        sun = sunsets.get(n)
        for item in day.get("items", []):
            for rule in rules:
                broken = breaks_rule(item, n, rule, sun)
                if broken is None:
                    continue
                after, before = broken
                name, start = item.get("name") or "item", item.get("time")
                length = _duration_of(item)
                early, late, why_early, why_late = _day_window(plan, day, profile)
                lo, hi = max(early, after or 0), min(before if before is not None else 24 * 60,
                                                     late - length)
                why = ""
                if lo > hi:
                    why = why_late if after is not None and after + length > late else why_early
                spec = lookup.get((item.get("venue") or "").strip().lower())
                if not why and spec and n in on and venue_hours_apply(item):
                    spans = hours_on(spec, on[n].weekday(), on[n])
                    if spans is not None and not any(max(lo, o) + length <= c
                                                     and max(lo, o) <= hi for o, c in spans):
                        shown = ", ".join(f"{_hhmm(o)}-{_hhmm(c)}" for o, c in spans)
                        why = (f"{item.get('venue')} is open {shown} that day" if shown
                               else f"{item.get('venue')} is closed that day")
                if why:
                    impossible.append(f"Day {n}: '{name}' stays at {start} — you asked for "
                                      f"{rule_phrase(rule)}, but {why}.")
                    continue
                side = ""
                if after is not None and _minutes(start) < after and rule.get("not_before") == SUNSET:
                    side = f", before sunset ({_hhmm(sun)})"
                elif before is not None and _minutes(start) > before and \
                        rule.get("not_after") == SUNSET:
                    side = f", after sunset ({_hhmm(sun)})"
                found.append(f"Day {n}: '{name}' starts at {start}{side}, but you asked for "
                             f"{rule_phrase(rule)}.")
    return list(dict.fromkeys(found)), list(dict.fromkeys(impossible))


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
