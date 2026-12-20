"""Does a map search result actually correspond to the place that was asked for?

Geoapify answers every query with something. Asked for a Budapest market that has closed, it
returned a pub in New Zealand and a street in Texas. Asked for a real market under its
English name, it returned the city of Budapest itself. Both came back as ordinary results,
and both were treated as "found".

A result is a match only when all three of these hold:

  * it is a specific place: not a city or region, and not a street unless a street (or a
    square, promenade or bridge) was asked for;
  * its name carries the query's own words, allowing local-language forms of the generic
    ones: "Hunyadi téri vásárcsarnok" is "Hunyadi Square Market";
  * it is in the town the place was looked up in. For a day trip that is the day's town,
    not the trip's base.

Deliberately strict. A false "no match" costs the planner a retry, or shows the traveller a
"not confirmed" line. A false match hides exactly the problem this exists to catch.

A match confirms a place and its location. It says nothing about opening hours or whether
the place still operates; those need their own evidence.
"""
import difflib
import re
import unicodedata

from .audit import km_between

# A result this close to the town centre is in the town whatever its address says. Beyond
# it, the result's own city has to be the town: a 30 km search around Budapest also returns
# Szentendre's "Duna korzó", which is a promenade, but not the one in Budapest.
NEAR_CENTRE_KM = 10
# Even a result whose address names the town must be within this distance of it.
TOWN_MAX_KM = 50

# Result types that are never a venue, and the ones that are one only when asked for.
_REGION_TYPES = {"city", "county", "state", "country", "postcode"}
_AREA_TYPES = {"suburb", "district"}

# Generic place words, by kind, with the local forms that mean the same thing. Not
# exhaustive: enough for the common European cases, and a query the table misses still
# matches on its own words. Hungarian forms include the adjectival "-i" endings ("téri",
# "utcai") that turn up in real names.
_KINDS = {
    "market": {"market", "markets", "marketplace", "piac", "piaci", "csarnok", "markt",
               "markthalle", "mercado", "mercato", "marche", "halles", "trh", "trznice",
               "trziste", "targ", "targowisko", "bazaar", "bazar", "souk"},
    "castle": {"castle", "citadel", "citadella", "fortress", "fort", "var", "vara", "vari",
               "burg", "schloss", "festung", "castello", "rocca", "chateau", "castillo",
               "alcazar", "hrad", "zamek", "kastely"},
    "palace": {"palace", "palota", "palast", "palazzo", "palais", "palacio", "palac"},
    "church": {"church", "basilica", "bazilika", "cathedral", "templom", "szekesegyhaz",
               "kirche", "dom", "munster", "chiesa", "duomo", "eglise", "iglesia", "catedral",
               "kostel", "katedrala", "kosciol", "chapel", "kapolna", "kapelle", "cappella",
               "chapelle", "abbey", "apatsag", "abtei", "abbazia", "monastery", "kolostor",
               "kloster"},
    "synagogue": {"synagogue", "zsinagoga", "synagoge", "sinagoga", "synagoga"},
    "mosque": {"mosque", "mecset", "moschee", "moschea", "mosquee", "mezquita", "camii"},
    "museum": {"museum", "muzeum", "museo", "musee", "gallery", "galeria", "galerie",
               "galleria", "kunsthalle", "pinakothek"},
    "bath": {"bath", "baths", "spa", "furdo", "gyogyfurdo", "therme", "thermen", "terme",
             "banos", "lazne", "termy"},
    "hill": {"hill", "hegy", "hegyi", "mount", "mountain", "berg", "colle", "monte", "mont",
             "colline", "cerro", "kopec", "vrch", "peak", "csucs"},
    "bridge": {"bridge", "hid", "brucke", "ponte", "pont", "puente", "most"},
    "island": {"island", "sziget", "insel", "isola", "ile", "isla", "ostrov", "wyspa"},
    "park": {"park", "liget", "garden", "gardens", "garten", "giardino", "giardini",
             "jardin", "jardines", "zahrada", "ogrod"},
    "square": {"square", "ter", "tere", "teri", "place", "platz", "piazza", "plaza", "plac",
               "namesti", "rynek"},
    "street": {"street", "utca", "utcai", "ut", "uti", "road", "avenue", "boulevard", "korut",
               "sugarut", "strasse", "gasse", "allee", "rue", "via", "viale", "corso", "calle",
               "avenida", "ulice", "ulica", "trida"},
    "promenade": {"promenade", "korzo", "rakpart", "embankment", "quay", "waterfront",
                  "riverside", "esplanade", "uferpromenade", "lungomare", "lungotevere",
                  "paseo", "malecon", "quai", "nabrezi", "bulwar"},
    "bastion": {"bastion", "bastya", "bastei", "bastione"},
    "tower": {"tower", "torony", "turm", "torre", "tour", "wieza"},
    "gate": {"gate", "kapu", "tor", "porta", "porte", "puerta", "brana", "brama"},
    "cemetery": {"cemetery", "temeto", "friedhof", "cimitero", "cimetiere", "cementerio",
                 "hrbitov", "cmentarz"},
    "zoo": {"zoo", "allatkert", "tiergarten", "zoologico"},
    "theatre": {"theatre", "theater", "szinhaz", "teatro", "divadlo", "teatr", "opera",
                "operahaz", "oper"},
    "lake": {"lake", "lago", "lac", "jezero", "jezioro"},
    "monument": {"monument", "memorial", "emlekmu", "statue", "szobor", "denkmal",
                 "monumento", "pomnik", "pamatnik"},
    "cave": {"cave", "barlang", "hohle", "grotta", "grotte", "cueva", "jeskyne", "jaskinia"},
    "viewpoint": {"viewpoint", "lookout", "kilato", "aussichtspunkt", "belvedere", "mirador",
                  "vyhlidka"},
    "station": {"station", "palyaudvar", "bahnhof", "stazione", "gare", "estacion",
                "nadrazi", "airport", "repuloter", "flughafen", "aeroporto", "aeroport",
                "aeropuerto", "letiste", "lotnisko"},
    "area": {"quarter", "district", "neighbourhood", "neighborhood", "negyed", "altstadt",
             "kerulet", "area"},
    "lodging": {"hotel", "hostel", "apartment", "apartments", "guesthouse", "panzio",
                "pension", "inn"},
    "food": {"restaurant", "cafe", "coffee", "kavehaz", "bar", "pub", "bistro", "etterem",
             "cukraszda", "bakery", "pastry"},
}
_WORD_KIND = {w: kind for kind, words in _KINDS.items() for w in words}

# Hungarian (and German) write the generic word into a compound: "vásárcsarnok" is a market
# hall, "gyógyfürdő" a medicinal bath, "Halászbástya" a bastion. Only endings long enough
# not to turn up by accident.
_COMPOUND_ENDINGS = {"csarnok": "market", "piac": "market", "furdo": "bath",
                     "bastya": "bastion", "templom": "church", "bazilika": "church",
                     "muzeum": "museum", "torony": "tower", "sziget": "island",
                     "szinhaz": "theatre", "kilato": "viewpoint", "barlang": "cave",
                     "palota": "palace", "markt": "market", "kirche": "church",
                     "brucke": "bridge", "platz": "square", "strasse": "street",
                     "rakpart": "promenade", "korzo": "promenade"}

# Kinds a street-type result can stand for.
_STREET_LIKE = {"street", "square", "promenade", "bridge"}

# Words that say nothing about which place is meant.
_STOPWORDS = {"the", "of", "and", "a", "an", "at", "in", "on", "to", "de", "la", "le", "les",
              "el", "del", "della", "di", "da", "der", "die", "das", "von", "du", "des", "y",
              "az", "st", "saint", "sainte", "san", "santa", "sankt", "szent", "sv", "hall",
              "building", "complex", "site", "centre", "center", "old", "historic"}

# What planners tack on to a lookup that is not part of the name: "Fisherman's Bastion
# opening hours" is a search for a place called that, and finds nothing.
_NOISE_TAIL = re.compile(r"(?:[\s,]+(?:opening hours|hours|tickets?|prices?|admission|"
                         r"entry fee|entrance fee|address|location))+\s*$", re.IGNORECASE)

# Category families that contradict a kind of place unless that kind was asked for. A hotel
# called "Promenade City Hotel" is not the Danube Promenade.
_CATEGORY_CONFLICTS = (("accommodation", "lodging", "a hotel"),
                       ("catering", "food", "a restaurant or bar"))
_MARKET_CATEGORIES = ("commercial.marketplace", "commercial.shopping_mall",
                      "commercial.food_and_drink")

# Categories that imply a kind even when the name does not carry the word.
_CATEGORY_KINDS = (("commercial.marketplace", "market"), ("tourism.sights.castle", "castle"),
                   ("religion.place_of_worship", "church"),
                   ("religion.place_of_worship", "synagogue"),
                   ("religion.place_of_worship", "mosque"),
                   ("tourism.sights.place_of_worship", "church"),
                   ("entertainment.museum", "museum"), ("entertainment.culture.gallery", "museum"),
                   ("leisure.spa", "bath"), ("natural.mountain", "hill"),
                   ("tourism.sights.bridge", "bridge"), ("leisure.park", "park"),
                   ("natural.water", "lake"), ("entertainment.zoo", "zoo"),
                   ("entertainment.culture.theatre", "theatre"),
                   ("tourism.sights.memorial", "monument"),
                   ("tourism.attraction.viewpoint", "viewpoint"),
                   ("accommodation", "lodging"), ("catering", "food"),
                   ("public_transport", "station"), ("airport", "station"))


def plain(text):
    """Casefolded, accent-free, single-spaced, with typographic apostrophes folded."""
    decomposed = unicodedata.normalize("NFKD", (text or "").replace("’", "'"))
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c))
                    .casefold().split())


def tokens(text):
    """Words of a name, accent-free: "Fisherman's Bastion" -> ["fishermans", "bastion"]."""
    return re.findall(r"[a-z0-9]+", plain(text).replace("'", ""))


def kind_of(word):
    """The kind of place a word names ("piac" -> "market"), or None."""
    if word in _WORD_KIND:
        return _WORD_KIND[word]
    for ending, kind in _COMPOUND_ENDINGS.items():
        if len(word) > len(ending) and word.endswith(ending):
            return kind
    return None


def town_words(*names):
    """Tokens of town names, which a query may carry without them being part of the name."""
    out = set()
    for name in names:
        out.update(tokens((name or "").split(",")[0]))
    return out


def describe(name, towns=()):
    """(distinctive words, kinds) of a place name. Town names are neither."""
    words, kinds = [], set()
    for word in tokens(name):
        kind = kind_of(word)
        if kind:
            kinds.add(kind)
        elif word not in _STOPWORDS and word not in towns:
            words.append(word)
    return words, kinds


def _required(kinds):
    """The kinds a match must show. In "Hold Street Market" the place is a market; the street
    is part of its name, and OpenStreetMap often leaves it out."""
    primary = kinds - _STREET_LIKE
    return primary or set(kinds)


def _same_word(a, b):
    """Equal, or the same word with a different ending (a Hungarian suffix, a plural), or a
    spelling variant of a long word ("Mathias" / "Matthias")."""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and long_.startswith(short):
        return True
    return min(len(a), len(b)) >= 5 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def name_matches(query, candidate, towns=(), extra_kinds=()):
    """True when `candidate` carries every distinctive word of `query` and the kind of place
    it asks for. `extra_kinds` are kinds the candidate is known to be from elsewhere (its
    map category)."""
    return _name_problem(query, candidate, towns, extra_kinds) is None


def _name_problem(query, candidate, towns=(), extra_kinds=()):
    words, kinds = describe(query, towns)
    if not words and not kinds:
        return "the query names no place"
    have = tokens(candidate)
    if any(not any(_same_word(w, t) for t in have) for w in words):
        return "a different name"
    have_kinds = {k for k in (kind_of(t) for t in have) if k} | set(extra_kinds)
    missing = _required(kinds) - have_kinds
    if missing:
        return f"not a {min(missing)}"
    return None


# Words that, with nothing else, describe a part of town rather than a place in it.
_GENERIC_AREA_WORDS = {"city", "center", "centre", "downtown", "central", "inner", "old",
                       "town", "historic", "main"}


def is_area(name, towns=()):
    """True for a neighbourhood or a part of town ("Budapest city center", "Jewish Quarter",
    "District V", "Eger"): a real area by construction, and not something a map lookup can
    confirm as one place."""
    words = [w for w in tokens(name) if w not in towns]
    if not words:
        return True
    if any(kind_of(w) == "area" for w in words):
        return True
    return all(w in _GENERIC_AREA_WORDS or w in _STOPWORDS for w in words)


def mentions(name, text, towns=()):
    """True when `text` carries every distinctive word of the place `name` — or, for a name
    with none beyond its town ("Eger Castle"), every word of it."""
    words, _ = describe(name, towns)
    words = words or [w for w in tokens(name) if w not in _STOPWORDS]
    have = tokens(text)
    return bool(words) and all(any(_same_word(w, t) for t in have) for w in words)


def kinds_of_categories(categories):
    """Kinds of place a list of map categories implies ("commercial.marketplace" -> market)."""
    out = set()
    for category in categories or ():
        out |= _category_kinds(category)
    return out


def required_kinds(name, towns=()):
    """The kinds a place called `name` has to be: a market for "Hold Street Market"."""
    return _required(describe(name, towns)[1])


# How sources give another name for a place: "Lehel Market (Lehel Csarnok)", "(Dunakorzó in
# Hungarian, ...)", "also known as ...". Looked for only right after a mention of the venue,
# because a page about markets names a dozen of them.
_LANGUAGES = (r"(?:Hungarian|Czech|Slovak|Polish|German|Italian|Spanish|French|Portuguese|"
              r"Croatian|the local language)")
_IN_LANGUAGE = re.compile(r"\(\s*([^()]{3,60}?)\s+in\s+" + _LANGUAGES + r"\b", re.IGNORECASE)
# What follows the name inside its brackets: "(Dunakorzó in Hungarian, and locals say korzó)".
_NAME_TAIL = re.compile(r"\s*(?:,|;|\s+in\s+" + _LANGUAGES + r"\b).*$", re.IGNORECASE)
_KNOWN_AS = re.compile(r"\b(?:also|locally|commonly)\s+(?:known|called)\s+(?:as\s+)?"
                       r"[\"“']?([^\"”',.;()\n]{3,60})", re.IGNORECASE)


# The English words in _KINDS. A name made only of these is another English name, not the
# local one: live, "also known as Downtown Market" was offered for Fény Street Market.
_ENGLISH_KIND_WORDS = {
    "market", "markets", "marketplace", "bazaar", "castle", "citadel", "fortress", "fort",
    "palace", "church", "basilica", "cathedral", "chapel", "abbey", "monastery", "synagogue",
    "mosque", "museum", "gallery", "bath", "baths", "spa", "hill", "mount", "mountain", "peak",
    "bridge", "island", "park", "garden", "gardens", "square", "place", "street", "road",
    "avenue", "boulevard", "promenade", "embankment", "quay", "waterfront", "riverside",
    "esplanade", "bastion", "tower", "gate", "cemetery", "zoo", "theatre", "theater", "opera",
    "lake", "monument", "memorial", "statue", "cave", "viewpoint", "lookout", "station",
    "airport", "quarter", "district", "neighbourhood", "neighborhood", "area", "hotel",
    "hostel", "apartment", "apartments", "guesthouse", "inn", "restaurant", "cafe", "coffee",
    "bar", "pub", "bistro", "bakery", "pastry"}


def _plausible_local_name(candidate, venue):
    name = " ".join(_NAME_TAIL.sub("", candidate).strip(" \"“”'’-–—").split())
    words = tokens(name)
    if not words or not 1 <= len(words) <= 6 or plain(name) == plain(venue):
        return None
    if any(ch in name for ch in ":€$@#/") or sum(ch.isdigit() for ch in name) > 2:
        return None
    local = (any(kind_of(w) and w not in _ENGLISH_KIND_WORDS for w in words)
             or any(ord(ch) > 127 for ch in name))
    return name if local else None


def local_names(venue, texts):
    """Other names the sources give for `venue`, most direct first. Each is a candidate for
    one more map lookup: "Lehel Market" is "Lehel Csarnok" on the map."""
    parts = [re.escape(p) for p in (venue or "").split()]
    if not parts:
        return []
    mention = re.compile(r"[\s\-]+".join(parts), re.IGNORECASE)
    direct, nearby = [], []
    for text in texts or ():
        for m in mention.finditer(text or ""):
            after = text[m.end():m.end() + 220]
            p = re.match(r"(?:\s+[A-Za-z]+){0,2}\s*\(([^()]{3,60})\)", after)
            if p:
                direct.append(p.group(1))
            nearby += [x.group(1) for x in _IN_LANGUAGE.finditer(after)]
            nearby += [x.group(1) for x in _KNOWN_AS.finditer(after)]
    out = []
    for candidate in direct + nearby:
        name = _plausible_local_name(candidate, venue)
        if name and name not in out:
            out.append(name)
    return out


def same_place(a, b, towns=()):
    """Two names for the same place, as far as their words tell: "Hold Street Market" and
    "Hold Street Market, Budapest"."""
    return name_matches(a, b, towns) and name_matches(b, a, towns)


# Words a name may carry or not without naming another place: "Széchenyi Baths" is the
# "Széchenyi Thermal Bath".
_OPTIONAL_WORDS = {"thermal", "spa"}


def _gallery_or_museum(name):
    """"gallery" or "museum" when the name says it is one of them and not the other."""
    words = set(tokens(name))
    said = [k for k, forms in (("gallery", {"gallery", "galeria"}),
                               ("museum", {"museum", "muzeum"})) if words & forms]
    return said[0] if len(said) == 1 else ""


def same_stop(a, b, towns=()):
    """Whether two stops of an itinerary are one place, so that having both is a repeat.

    same_place asks whether a map result is what was searched for, and wants the same kind
    of place named on both sides. Two stops are also one when only one of them names its
    kind ("House of Terror" / "House of Terror Museum", live) and the rest, at least two
    words, is the same. A gallery and a museum of the same name are two places: the
    Hungarian National Gallery was reported as repeating the National Museum.
    """
    if {_gallery_or_museum(a), _gallery_or_museum(b)} == {"gallery", "museum"}:
        return False
    if same_place(a, b, towns):
        return True
    (words_a, kinds_a), (words_b, kinds_b) = describe(a, towns), describe(b, towns)
    words_a, words_b = set(words_a) - _OPTIONAL_WORDS, set(words_b) - _OPTIONAL_WORDS
    if not words_a or words_a != words_b:
        return False
    if kinds_a and kinds_b:
        return bool(_required(kinds_a) & _required(kinds_b))
    return len(words_a) >= 2


def head_kind(name):
    """What a name says the place is: its last kind word, so "Basilica Square" is a square
    and "Dohány Street Synagogue" a synagogue."""
    return next((k for k in (kind_of(w) for w in reversed(tokens(name))) if k), None)


def may_be_one(a, b, towns=()):
    """Whether two different names could be one place's. Not when they say two kinds of place
    (a church and the square before it), or when one is the other with more said (the City
    Park and the City Park ice rink)."""
    kinds = {head_kind(a), head_kind(b)} - {None}
    words_a, words_b = set(tokens(a)) - set(towns), set(tokens(b)) - set(towns)
    return len(kinds) < 2 and not (words_a < words_b or words_b < words_a)


def same_title(a, b, towns=()):
    """Whether two local-language article titles are one, "(Budapest)" and the like aside. A
    title that is only the town's name says nothing."""
    a, b = (tokens(re.sub(r"\([^)]*\)", " ", t or "")) for t in (a, b))
    return bool(a) and a == b and not set(a) <= set(towns)


def names_stop(name, text, towns=()):
    """Whether free text (an item's label or note) names the stop `name` in full: "Visit
    Matthias Church and Fisherman's Bastion" names Fisherman's Bastion."""
    need = [w for w in tokens(name) if w not in _STOPWORDS and w not in towns]
    have = tokens(text)
    return bool(need) and all(any(_same_word(w, t) for t in have) for w in need)


def strip_town(query, names):
    """The query without a trailing town or country, and without trailing search noise.

    The planner writes "Gellért Hill Budapest" and the town was appended again, so Geoapify
    was asked for "Gellért Hill Budapest Budapest" and ranked the city first. A town inside
    the name stays: "Budapest History Museum", "Castle of Eger".
    """
    targets = [p for p in (plain(n) for n in names if n) if p]
    words = _NOISE_TAIL.sub("", " ".join((query or "").split())).split()
    changed = True
    while changed and len(words) > 1:
        changed = False
        for target in targets:
            n = len(target.split())
            tail = plain(" ".join(words[-n:])).strip(" ,.;")
            before = plain(words[-n - 1]).strip(" ,") if len(words) > n else ""
            if (len(words) > n and tail == target
                    and before not in {"of", "de", "di", "du", "del", "della", "von"}):
                words = words[:-n]
                if len(words) > 1 and plain(words[-1]).strip(" ,") == "in":
                    words = words[:-1]
                words[-1] = words[-1].rstrip(" ,")
                changed = True
                break
    return " ".join(words).strip(" ,")


def _category_kinds(category):
    cat = (category or "").lower()
    return {kind for prefix, kind in _CATEGORY_KINDS if cat.startswith(prefix)}


def _in_town(hit, town, centre):
    """None when the hit is in the town, else why not."""
    place_town = hit.get("city") or hit.get("county") or ""
    names = {plain(x) for x in (hit.get("city"), hit.get("county"), hit.get("state")) if x}
    wanted = plain(town)
    named_there = bool(wanted) and any(n == wanted or n.startswith(wanted) or
                                       wanted.startswith(n) for n in names)
    try:
        lat, lon = float(hit["lat"]), float(hit["lon"])
    except (KeyError, TypeError, ValueError):
        lat = lon = None
    if centre and lat is not None:
        d = km_between(float(centre["lat"]), float(centre["lon"]), lat, lon)
        if d <= NEAR_CENTRE_KM or (named_there and d <= TOWN_MAX_KM):
            return None
        where = f"in {place_town}" if place_town else "elsewhere"
        return f"{where}, {d:,.0f} km from {town}"
    if named_there:
        return None
    return f"in {place_town or 'another place'}, not {town}"


def judge(hit, query, town="", centre=None, towns=()):
    """(True, "match") when a geocoder hit is the place asked for, else (False, why).

    `town` is where the place was looked up: the day's own town on a day trip. `centre` is
    that town's {"lat", "lon"} when known; without it, location rests on the result's own
    address. The reason is short and written for the planner, which acts on it.
    """
    name = hit.get("name") or hit.get("address_line1") or ""
    rtype = (hit.get("result_type") or "").lower()
    category = (hit.get("category") or "").lower()
    _, kinds = describe(query, towns)
    required = _required(kinds)
    kind_label = min(required) if required else "place"

    problems = []
    if town:
        where = _in_town(hit, town, centre)
        if where:
            problems.append(where)
    if rtype in _REGION_TYPES:
        problems.append(f"the whole {rtype}, not this place")
    elif rtype in _AREA_TYPES and "area" not in required:
        problems.append(f"a {rtype}, not a {kind_label}")
    elif rtype == "street" and not (required and required <= _STREET_LIKE):
        problems.append(f"a street, not a {kind_label}")
    if required:
        for family, allowed_kind, label in _CATEGORY_CONFLICTS:
            if category.startswith(family) and allowed_kind not in required:
                problems.append(label)
        # A shop is not a market either: "Mega Market ruházat" is a clothes shop.
        if category.startswith("commercial") and not category.startswith(_MARKET_CATEGORIES):
            problems.append("a shop")
        # The same, from the name, for records with no category: live, "Central Market Hall
        # Zen Hostel" confirmed Central Market Hall, and the market's hours were never checked.
        named_kinds = {k for k in (kind_of(t) for t in tokens(name)) if k}
        for kind, label in (("lodging", "a hotel"), ("food", "a restaurant or bar")):
            if kind in named_kinds and kind not in required:
                problems.append(label)
    named = _name_problem(query, name, towns, _category_kinds(category))
    if named:
        problems.append(named)
    if problems:
        return False, problems[0]
    return True, "match"
