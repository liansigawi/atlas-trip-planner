"""Calendar dates for a trip, from the times and dates the traveller stated.

A traveller who says "we land on December 17 and fly home on December 23" has given a
seven-day trip, and each day has a weekday that decides whether a market is open. Intake
recorded that trip as six days, and nothing downstream knew which day was a Saturday.

Deliberately conservative: anything not clearly a date is None, and callers carry on as
they did before. A wrong date is worse than none — it would move a day or close a museum.
"""
import datetime
import math
import re

_MONTHS = {name: number for number, names in enumerate(
    (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
     ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
     ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
     ("dec", "december")), start=1) for name in names}
_MONTH = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(\d{4}))?"

_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC = re.compile(r"(?<![\d:])(\d{1,2})[./](\d{1,2})(?:[./](\d{4}|\d{2}))?(?![\d:])")
_DAY_MONTH = re.compile(r"\b" + _DAY + r"\s+(?:of\s+)?" + _MONTH + _YEAR + r"\b", re.IGNORECASE)
_MONTH_DAY = re.compile(r"\b" + _MONTH + r"\s+" + _DAY + _YEAR + r"\b", re.IGNORECASE)
# "December 17-23, 2027", "17-23 December 2027", "Dec 17 to 23"
_RANGE_MONTH_FIRST = re.compile(r"\b" + _MONTH + r"\s+" + _DAY + r"\s*(?:-|–|to|until)\s*"
                                + _DAY + _YEAR + r"\b", re.IGNORECASE)
_RANGE_DAYS_FIRST = re.compile(r"\b" + _DAY + r"\s*(?:-|–|to|until)\s*" + _DAY + r"\s+"
                               + _MONTH + _YEAR + r"\b", re.IGNORECASE)
_ANY_YEAR = re.compile(r"\b(20\d{2})\b")


def _make(year, month, day):
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _resolve(month, day, year, year_hint, today):
    """A date from its parts. Without a year: the hint's, else the next time it comes."""
    if year:
        year = int(year)
        return _make(year + 2000 if year < 100 else year, month, day)
    if year_hint:
        return _make(year_hint, month, day)
    today = today or datetime.date.today()
    date = _make(today.year, month, day)
    if date and date < today:
        date = _make(today.year + 1, month, day)
    return date


def parse_date(text, year_hint=None, today=None):
    """The calendar date in `text`, or None. "17/12 08:00" is 17 December (day first, as the
    traveller-facing examples are); "12/17" is read as month first only because 17 cannot be
    a month."""
    t = (text or "").strip()
    if not t:
        return None
    m = _ISO.search(t)
    if m:
        return _make(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DAY_MONTH.search(t)
    if m:
        return _resolve(_MONTHS[m.group(2).lower()], int(m.group(1)), m.group(3), year_hint, today)
    m = _MONTH_DAY.search(t)
    if m:
        return _resolve(_MONTHS[m.group(1).lower()], int(m.group(2)), m.group(3), year_hint, today)
    m = _NUMERIC.search(t)
    if m:
        first, second = int(m.group(1)), int(m.group(2))
        day, month = (second, first) if first <= 12 < second else (first, second)
        return _resolve(month, day, m.group(3), year_hint, today)
    return None


def _year_in(*texts):
    for text in texts:
        m = _ANY_YEAR.search(text or "")
        if m:
            return int(m.group(1))
    return None


def _range_in(text, year_hint, today):
    t = text or ""
    m = _RANGE_MONTH_FIRST.search(t)
    if m:
        month, d1, d2, year = _MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3)), m.group(4)
    else:
        m = _RANGE_DAYS_FIRST.search(t)
        if not m:
            return None
        d1, d2, month, year = int(m.group(1)), int(m.group(2)), _MONTHS[m.group(3).lower()], m.group(4)
    start = _resolve(month, d1, year, year_hint, today)
    end = _resolve(month, d2, year, year_hint, today)
    return (start, end) if start and end else None


def trip_span(profile, today=None):
    """(first day, last day) of the trip, or None when the profile does not pin both down.

    From start_time and end_time; failing that, from a range in `when` ("December 17-23,
    2027"). A trip that crosses New Year has its last day in the following year.
    """
    p = profile or {}
    hint = _year_in(p.get("start_time"), p.get("end_time"), p.get("when"))
    start = parse_date(p.get("start_time"), hint, today)
    end = parse_date(p.get("end_time"), hint or (start.year if start else None), today)
    if not (start and end):
        found = _range_in(p.get("when"), hint, today)
        if not found:
            return None
        start, end = start or found[0], end or found[1]
    if end < start:
        end = _make(end.year + 1, end.month, end.day)
    if not end or not 0 <= (end - start).days < 60:
        return None
    return start, end


def span_days(profile, today=None):
    """Calendar days the trip covers, arrival and departure days included, or None."""
    span = trip_span(profile, today)
    return (span[1] - span[0]).days + 1 if span else None


def day_dates(profile, today=None):
    """{day number: date} for each day of the trip, when its first day is known."""
    span = trip_span(profile, today)
    if not span:
        return {}
    days = int((profile or {}).get("days") or 0) or (span[1] - span[0]).days + 1
    return {n: span[0] + datetime.timedelta(days=n - 1) for n in range(1, days + 1)}


_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\s*(a\.?\s?m\.?|p\.?\s?m\.?)?", re.IGNORECASE)
_CLOCK_HOUR = re.compile(r"\b(\d{1,2})\s*(a\.?\s?m\.?|p\.?\s?m\.?)(?![a-z])", re.IGNORECASE)


def clock(text):
    """Minutes after midnight of the time of day in `text` ("8:00 a.m.", "14:00", "2pm"),
    or None. Only a colon separates hours and minutes, so "17.12.2027" is not 17:12."""
    t = text or ""
    m = _CLOCK.search(t)
    if m:
        hour, minute, half = int(m.group(1)), int(m.group(2)), m.group(3)
    else:
        m = _CLOCK_HOUR.search(t)
        if not m:
            return None
        hour, minute, half = int(m.group(1)), 0, m.group(2)
    if half:
        pm = half.lower().startswith("p")
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if pm else 0)
    return hour * 60 + minute if 0 <= hour < 24 and 0 <= minute < 60 else None


def short(date):
    """'Sat 18 Dec'."""
    return f"{date:%a} {date.day} {date:%b}"


def long(date):
    """'Saturday 18 December 2027'."""
    return f"{date:%A} {date.day} {date:%B} {date.year}"


def sunset(date, lat, lon, timezone):
    """Minutes after local midnight at which the sun sets on `date`, or None.

    The NOAA solar calculation (accurate to a minute or two away from the poles), put on the
    local clock with the place's timezone so daylight saving is right. None where the sun does
    not set that day, or the timezone is unknown or cannot be read: callers then check nothing
    against sunset rather than guess at it.
    """
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError:
        return None
    try:
        zone = ZoneInfo(timezone)
        lat, lon = float(lat), float(lon)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return None     # no such zone, no timezone database, or no coordinates
    noon = datetime.datetime(date.year, date.month, date.day, 12)
    offset = zone.utcoffset(noon)
    if offset is None:
        return None
    g = 2 * math.pi / (366 if date.year % 4 == 0 else 365) * (date.timetuple().tm_yday - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    phi = math.radians(lat)
    cos_ha = (math.cos(math.radians(90.833)) / (math.cos(phi) * math.cos(decl))
              - math.tan(phi) * math.tan(decl))
    if not -1 <= cos_ha <= 1:
        return None
    utc = 720 - 4 * (lon - math.degrees(math.acos(cos_ha))) - eqtime
    return round(utc + offset.total_seconds() / 60) % (24 * 60)
