"""Clues to countries: additive evidence from worldwide clue tables.

Every fact (a phone prefix, a letter, a script, a language, a street word, a
plate colour, a postcode, a domain, a brand, a currency symbol, a driving
side) maps to a country SET from data/clues/*.json. Scores add up as
log(N/|set|): a rare set is strong evidence, a common one is weak, and nothing
is ever a hard filter. Tables are snapshots built by tools/build_clue_tables.py.
"""
import json
import math
import os
import re
import unicodedata
import sys

from ..util import CACHE_ROOT, DATA_ROOT

DATA = os.path.join(DATA_ROOT, "clues")
N_COUNTRIES = 250

FACT_TABLES = {
    "phone": "phone.json", "letter": "letter.json", "script": "script.json",
    "language": "language.json", "street_word": "street_word.json",
    "plate_format": "plate.json", "plate_colour": "plate.json",
    "postcode": "postcode.json", "road_ref": "road_ref.json",
    "domain": "domain.json", "brand": "brand.json",
    "currency_symbol": "currency_symbol.json",
    "driving_side": "driving_side.json",
}

POSTCODE_REGIONS_MAX = 5  # countries whose region is told for one postcode
POSTCODE_REGIONS_NOTE = (
    "per postcode, of the countries it fits those with the best score shown (none when more "
    "than 5 share it; `more` = how many other countries it fits): the first-order unit "
    "(state, province; in a small country a town or parish) that most listed postcodes "
    "beginning like it lie in, and their share; null = none known. A lead only if the "
    "country is right: a territory with a country code of its own is another country")
# a front that would use up the beginning of a code (any other stays in the key)
POSTCODE_FRONT = {"LV": "LV"}
# a longer written form of a code: the part the list holds (the ZIP of a ZIP+4). Not the
# digits of a lettered Argentine code: its letter names the province, and the row of the
# digits' beginning names another one for one such code in eleven
POSTCODE_LISTED = dict.fromkeys(("US", "PR", "GU", "VI", "AS", "MP", "MH", "FM", "PW"),
                                r"(\d{5})\d{4}")
# countries of which the list holds only the first part of a code: so many characters of
# it are the key, 0 = the whole part before the last three characters (W2 of W2 1JU)
POSTCODE_FIRST_PART = {"GB": 0, "CA": 3, "IE": 3, "MT": 3, "NL": 3}

_TABLES = {}


def table(name):
    if name not in _TABLES:
        try:
            with open(os.path.join(DATA, name), encoding="utf-8") as handle:
                _TABLES[name] = json.load(handle)
        except (OSError, ValueError):
            _TABLES[name] = {}
    return _TABLES[name]


def postcode_key(code, written):
    """A postcode as data/clues/postcode_region.json keys it: its length and first three
    characters ("5|803"), counted without spaces, dashes and what the country writes in
    front (LV-), in capitals, digits of any script as 0-9. A longer written form of a listed
    code is that code (POSTCODE_LISTED); any other code of another length than the listed
    ones of its country is another numbering and finds no row. Of a country whose list
    holds only the first part of a code (POSTCODE_FIRST_PART), that part is the key ("W2").
    tools/build_clue_tables.py cuts the same way (a test holds the two together)."""
    text = "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char
                   for char in str(written or ""))
    text = re.sub(r"[\s-]+", "", text).upper()
    if text.startswith(POSTCODE_FRONT.get(code, "\0")):
        text = text[len(POSTCODE_FRONT[code]):]
    longer = re.fullmatch(POSTCODE_LISTED.get(code, "(?!)"), text)
    if longer:
        text = longer.group(1)
    if code in POSTCODE_FIRST_PART:
        return text[:POSTCODE_FIRST_PART[code] or -3]
    return f"{len(text)}|{text[:3]}"


def postcode_region(code, written):
    """[region, share] of the country's postcodes that begin like ``written``: the
    first-order unit most of them lie in and the share that do; None when the table knows
    none (or holds something else there). It says where in a country, never which country."""
    regions = table("postcode_region.json")
    if not isinstance(regions, dict):
        return None
    row = regions.get(f"{code}|{postcode_key(code, written)}")
    if (isinstance(row, list) and len(row) == 2 and isinstance(row[0], str) and row[0].strip()
            and isinstance(row[1], (int, float)) and not isinstance(row[1], bool)
            and 0.5 < row[1] <= 1):  # "most" is more than half
        return [row[0], row[1]]
    return None


def _postcode_regions(value, fitting, by_code):
    """The entry of one postcode fact: of the countries it fits, those with the best score,
    each with its region (None when unknown), and how many other countries it fits. More
    than POSTCODE_REGIONS_MAX with that score are a tie that says nothing: none is listed
    (the order inside a tie is by code, as agent/region.py has it). ``fitting`` =
    [(code, score)] in the order of the ranking."""
    best = round(fitting[0][1], 3)  # as the ranking shows it: sums differ in their last bit
    top = sorted(code for code, score in fitting if round(score, 3) == best)
    rows = []
    for code in top if len(top) <= POSTCODE_REGIONS_MAX else ():
        region, share = postcode_region(code, value) or (None, None)
        rows.append({"code": code, "country": by_code.get(code, code), "region": region,
                     "share": share})
    entry = {"postcode": value, "regions": rows}
    if len(fitting) > len(rows):
        entry["more"] = len(fitting) - len(rows)
    return entry


def country_names():
    try:
        with open(os.path.join(DATA, "country_names.json")) as handle:
            names = json.load(handle)
        return names
    except (OSError, ValueError):
        return {}


def _normalise_plate(text):
    text = (text or "").upper()
    return re.sub(r"[A-Z]", "A", re.sub(r"\d", "0", text))


def plate_countries():
    """The countries whose usual plate format a plate can be compared with. For the others the
    table holds a line of prose."""
    names = {code: name for name, code in country_names().items()}
    return sorted(names[code] for code, entry in table("plate.json").items() if any(
        re.fullmatch(r"[A-Z0-9 -]*[0-9][A-Z0-9 -]*", part)
        for part in re.split(r"[,&/]", entry.get("serial_format") or "")))


def country_set(fact_type, value):
    """(set of country codes, note) for one fact."""
    value = str(value).strip()
    lowered = value.lower()
    if fact_type == "phone":
        codes = table("phone.json").get("calling_codes") or {}
        for size in (4, 3, 2, 1):
            prefix = "+" + re.sub(r"\D", "", value)[:size]
            if prefix in codes:
                return set(codes[prefix]), prefix
        return set(), None
    if fact_type == "letter":
        rows = table("letter.json")
        found = set()
        for char in value:
            entry = rows.get(char) or rows.get(char.lower())
            if entry:
                found |= set(entry.get("countries") or [])
        return found, None
    if fact_type == "script":
        return set(table("script.json").get(lowered) or []), None
    if fact_type == "language":
        return set(table("language.json").get(lowered.split("_")[0]) or []), None
    if fact_type == "street_word":
        words = table("street_word.json")
        for word in [lowered] + re.findall(r"[a-zà-ÿ]+", lowered):
            if word in words:
                return set(words[word].get("countries") or []), word
        return set(), None
    if fact_type == "domain":
        host = re.sub(r"^[a-z]+://", "", lowered).split("/")[0].lstrip(".")
        domains = table("domain.json")
        for size in range(len(host.split(".")), 0, -1):
            suffix = ".".join(host.split(".")[-size:])
            if suffix in domains:
                return set(domains[suffix]), suffix
        return set(), None
    if fact_type == "brand":
        brands = table("brand.json")
        if lowered in brands:
            return set(brands[lowered]), lowered
        for key, codes in brands.items():
            if key in lowered:
                return set(codes), key
        return set(), None
    if fact_type == "currency_symbol":
        return set(table("currency_symbol.json").get(value) or []), None
    if fact_type == "postcode":
        found, matched = set(), []
        for code, entry in table("postcode.json").items():
            try:
                if re.fullmatch(entry.get("regex") or "", value.upper().strip()):
                    found.add(code)
                    matched.append(code)
            except re.error:
                continue
        return found, matched or None
    if fact_type in ("plate_format", "plate_colour"):
        plates = table("plate.json")
        found = set()
        colour = re.search(r"(black|white|yellow|blue|red|green|orange)", lowered)
        which = "rear" if "rear" in lowered else ("front" if "front" in lowered else None)
        for code, entry in plates.items():
            if fact_type == "plate_colour" and colour:
                fields = []
                if which in (None, "front"):
                    fields.append(entry.get("colour_front") or "")
                if which in (None, "rear"):
                    fields.append(entry.get("colour_rear") or "")
                if any(colour.group(1) in field.lower() for field in fields):
                    found.add(code)
            elif fact_type == "plate_format":
                formats = entry.get("serial_format") or ""
                wanted = _normalise_plate(value)
                if wanted and any(wanted == _normalise_plate(part.strip())
                                  for part in re.split(r"[,&/]", formats)):
                    found.add(code)
        return found, None
    if fact_type == "road_ref":
        networks = table("road_ref.json")
        prefix = value.split(":")[0].upper()
        if len(prefix) == 2 and prefix in networks:
            return {prefix}, None
        for code, entries in networks.items():
            if any(entry.lower() in lowered for entry in entries):
                return {code}, None
        return set(), None
    if fact_type == "driving_side":
        sides = table("driving_side.json")
        for side in ("left", "right"):
            if side in lowered:
                return set(sides.get(side) or []), side
        return set(), None
    return set(), None


# names shorter than four letters are skipped below (too many false hits as words), so
# the usual abbreviations of guide texts are matched case-sensitively here
SHORT_NAMES = {"USA": "US", "U.S.": "US", "US": "US", "UAE": "AE", "UK": "GB",
               "DRC": "CD", "PNG": "PG"}


def countries_in_text(text):
    """Country codes named in free text: country names, demonyms and SHORT_NAMES."""
    short, names, pattern = _name_pattern()
    found = {short[match.group(0)] for match in short_pattern().finditer(text or "")}
    for match in pattern.finditer((text or "").lower()):
        found.update(names[match.group(0)])
    return found


_PATTERNS = {}


def short_pattern():
    if "short" not in _PATTERNS:
        _PATTERNS["short"] = re.compile(
            r"(?<![A-Za-z])(?:" + "|".join(re.escape(short) for short in
                                          sorted(SHORT_NAMES, key=len, reverse=True))
            + r")(?![A-Za-z])")
    return _PATTERNS["short"]


def _name_pattern():
    """(SHORT_NAMES, lowercased name -> codes, one pattern matching any name of >= 4
    letters as a whole word), built once."""
    if "names" not in _PATTERNS:
        names = {}
        for name, code in country_names().items():
            if len(name) >= 4:
                names.setdefault(name.lower(), set()).add(code)
        for demonym, codes in table("demonyms.json").items():
            if len(demonym) >= 4:
                names.setdefault(demonym.lower(), set()).update(codes)
        alternation = "|".join(re.escape(name) for name in
                               sorted(names, key=len, reverse=True)) or "(?!x)x"
        _PATTERNS["names"] = (SHORT_NAMES, names,
                              re.compile(r"\b(?:" + alternation + r")\b"))
    return _PATTERNS["names"]


PYLIB = os.path.join(CACHE_ROOT, "pylib")


def _ensure_pylib():
    if os.path.isdir(PYLIB) and PYLIB not in sys.path:
        sys.path.insert(0, PYLIB)


def phone_area(value):
    """Place name of a phone prefix from the phonenumbers offline geocoder.

    Partial prefixes are padded with zeros until they are a possible number.
    """
    _ensure_pylib()
    try:
        import phonenumbers
        from phonenumbers import geocoder
    except Exception:
        return None
    for extra in ("", "0", "00", "000", "0000", "00000", "000000"):
        try:
            number = phonenumbers.parse(str(value) + extra, None)
        except phonenumbers.NumberParseException:
            continue
        if phonenumbers.is_possible_number(number):
            area = geocoder.description_for_number(number, "en")
            if area:
                return area
    return None


def parse_facts(file_path=None, repeated=None):
    """Facts from a JSON file and/or repeated 'type=value' strings."""
    facts = []
    if file_path:
        with open(file_path) as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            facts += [[key, value] for key, value in data.items()]
        else:
            for row in data:
                if isinstance(row, str):
                    key, _, value = row.partition("=")
                    facts.append([key.strip(), value.strip()])
                else:
                    facts.append([row[0], row[1]])
    for row in repeated or []:
        key, _, value = row.partition("=")
        facts.append([key.strip(), value.strip()])
    return facts


def clues_to_countries(facts):
    """Rank countries by additive log evidence; never a hard filter."""
    names = country_names()
    by_code = {code: name for name, code in names.items()}
    scores, matched = {}, {}
    no_coverage, matched_nothing = [], []
    used, postcodes = [], []
    for fact_type, value in facts:
        fact_type = (fact_type or "").strip().lower().replace("-", "_")
        label = f"{fact_type}={value}"
        if fact_type not in FACT_TABLES or not table(FACT_TABLES[fact_type]):
            no_coverage.append(label)
            continue
        codes, note = country_set(fact_type, value)
        if not codes:
            matched_nothing.append(label)
            continue
        entry = {"fact": label, "countries": len(codes), "note": note}
        if fact_type == "phone":
            area = phone_area(value)
            if area:
                entry["area"] = area  # the brain can geocode-name it
        if fact_type == "postcode":
            postcodes.append((value, codes))
        used.append(entry)
        weight = math.log(N_COUNTRIES / max(len(codes), 1))
        for code in codes:
            scores[code] = scores.get(code, 0.0) + weight
            matched.setdefault(code, []).append(label)
    ranking = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    result = {"facts": used, "ranking": [
        {"country": by_code.get(code, code), "code": code,
         "score": round(score, 3), "facts": matched.get(code, [])}
        for code, score in ranking[:20]],
        "no_coverage": no_coverage, "matched_nothing": matched_nothing,
        "disclaimer": "additive hints only: confirm with imagery, never a filter"}
    # At the very end of the answer: the regions move no country, and the brain of an
    # automatic run, which is shown only the beginning of an answer, loses nothing of it.
    if postcodes and table("postcode_region.json"):
        result["postcode_regions"] = [
            _postcode_regions(value, [pair for pair in ranking if pair[0] in codes], by_code)
            for value, codes in postcodes]
        result["postcode_regions_note"] = POSTCODE_REGIONS_NOTE
    return result


GUIDEBOOK_NOTE = ("guidebook table is not shipped (unclear rights); build it locally "
                  "with: .cache/venv/bin/python tools/build_clue_tables.py guidebook image_clue")
CLUE_POOL = 20  # results per feature that vote for countries


CLUE_TABLES = ("guidebook.json", "image_clue.json")  # built locally, not shipped


def clue_rows():
    """Every clue text of the locally built tip tables (CLUE_TABLES), deduplicated."""
    rows, seen = [], set()
    for name in CLUE_TABLES:
        data = table(name)
        for row in data if isinstance(data, list) else []:
            text = (row.get("text") or "").strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                rows.append(row)
    return rows


# British and American spellings of the same thing are one token ("kerb" finds "curb")
SPELLING = {"kerb": "curb", "kerbs": "curbs", "centre": "center", "colour": "color",
            "colours": "colors", "coloured": "colored", "grey": "gray", "tyre": "tire",
            "tyres": "tires", "metre": "meter", "metres": "meters", "signpost": "sign",
            "signposts": "signs", "lorry": "truck", "pavement": "sidewalk"}


def _tokens(text):
    return [SPELLING.get(token, token) for token in re.findall(r"[a-z0-9à-ÿ]+", text.lower())]


def _bm25(rows, query):
    """[(score, row index)] of the tip rows matching ``query``, best first."""
    tokens = _tokens(query or "")
    documents = [_tokens(row.get("text") or "") for row in rows]
    average = (sum(len(doc) for doc in documents) / len(documents)) or 1.0
    frequencies = {}
    for doc in documents:
        for token in set(doc):
            frequencies[token] = frequencies.get(token, 0) + 1
    scores = []
    k1, b = 1.5, 0.75
    for index, doc in enumerate(documents):
        length = len(doc)
        score = 0.0
        for token in tokens:
            tf = doc.count(token)
            if not tf:
                continue
            df = frequencies.get(token, 0)
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
        if score > 0:
            scores.append((score, index))
    scores.sort(reverse=True)
    return scores


def _row_countries(row):
    return sorted(set(row.get("countries") or []) | countries_in_text(row.get("text") or ""))


def clue_search_many(queries, top=5, pool=CLUE_POOL):
    """One BM25 search per visual feature, plus a country ranking summed over them.

    Each feature's best ``pool`` clues vote for the countries they name: a clue's vote is
    its score relative to that feature's best, split over its countries (a clue naming one
    country says more than one naming ten), and every feature's votes sum to 1, so one
    long query cannot outvote the others. ``countries`` lists the summed ranking with the
    features behind each country. Hints only, never evidence.
    """
    queries = [query for query in queries if (query or "").strip()]
    rows = clue_rows()
    if not rows:
        return {"query": queries[0] if len(queries) == 1 else queries, "count": 0,
                "results": [], "countries": [], "note": GUIDEBOOK_NOTE}
    names = country_names()
    by_code = {code: name for name, code in names.items()}
    totals, support, per_query, count = {}, {}, [], 0
    for query in queries:
        scores = _bm25(rows, query)
        count += len(scores)
        best = scores[0][0] if scores else 0.0
        votes = {}
        for score, index in scores[:pool]:
            codes = _row_countries(rows[index])
            for code in codes:
                votes[code] = votes.get(code, 0.0) + score / best / len(codes)
        mass = sum(votes.values()) or 1.0
        for code, vote in votes.items():
            totals[code] = totals.get(code, 0.0) + vote / mass
            support.setdefault(code, []).append(query)
        per_query.append({"query": query, "count": len(scores), "results": [
            {"clue": rows[index].get("text"), "countries": _row_countries(rows[index]),
             "score": round(score, 2)} for score, index in scores[:top]]})
    ranking = [{"country": by_code.get(code, code), "code": code, "score": round(score, 3),
                "features": support[code]}
               for code, score in sorted(totals.items(), key=lambda pair: -pair[1])[:15]]
    single = per_query[0] if len(per_query) == 1 else None
    return {"query": single["query"] if single else queries, "count": count,
            "results": single["results"] if single else [],
            **({} if single else {"features": per_query}),
            "countries": ranking,
            "note": ("hints only, never evidence: one feature per query (\"yellow centre "
                     "line\", \"black and white bollards\"); countries sums them")}


COUNTRY_TIPS_MAX = 60      # tips per country
TIP_COUNTRIES_MAX = 4      # a tip naming more countries than this says little about one


def country_tips(codes, limit=COUNTRY_TIPS_MAX):
    """The GeoGuessr tips that single out each candidate country (ISO alpha-2 codes):
    what its poles, bollards, road lines, plates, signs, landscape and regions look like,
    so the photo can be checked against them. Hints only, never evidence."""
    names = country_names()
    by_code = {code: name for name, code in names.items()}
    rows = clue_rows()
    tagged = [(row, _row_countries(row)) for row in rows]
    out = []
    for code in [str(code).strip().upper() for code in codes if str(code).strip()]:
        tips = [row.get("text") for row, found in tagged
                if code in found and len(found) <= TIP_COUNTRIES_MAX]
        out.append({"code": code, "country": by_code.get(code, code), "count": len(tips),
                    "tips": tips[:limit]})
    return {"countries": out,
            "note": ("check the photo against each country's tips; hints only, never "
                     "evidence" if rows else GUIDEBOOK_NOTE)}
