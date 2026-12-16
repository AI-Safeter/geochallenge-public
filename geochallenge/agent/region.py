"""Region evidence: turn tool results into one country table.

A LEAD must be the consensus of what the tools say about the region, not one
geocoded string. Sources are the StreetCLIP country table, the GeoCLIP prior,
the candidate sites, plate/vocabulary hints and the clue tables
(``clues-to-countries``). Each row is ``{source, country, weight, lat, lon}``
(plus ``call`` when the loop tags it); :func:`consensus` lets the country
table choose the country, else keeps a country only when at least two
independent sources support it, and otherwise falls back to the prior's top
cell with an honest 750 km radius. What the brain sees is never a source by
itself: its facts reach the table only through a clue-table result.
"""
import math
import re
import shlex
from functools import lru_cache

from ..clues.vmatch import FRAC50_THRESHOLD

COUNTRY_ALIASES = {
    "united states of america": "United States", "usa": "United States",
    "russian federation": "Russia", "iran (islamic republic of)": "Iran",
    "korea, republic of": "South Korea", "republic of korea": "South Korea",
    "viet nam": "Vietnam", "czech republic": "Czechia", "türkiye": "Turkey",
    "turkiye": "Turkey", "bolivia (plurinational state of)": "Bolivia",
    "united kingdom of great britain and northern ireland": "United Kingdom",
    "côte d'ivoire": "Ivory Coast", "congo, democratic republic of the": "Democratic Republic of the Congo",
}


# Local names Nominatim puts at the end of a display name (no accept-language).
LOCAL_COUNTRY_NAMES = {
    "deutschland": "Germany", "česko": "Czechia", "ceska republika": "Czechia",
    "česká republika": "Czechia", "österreich": "Austria", "schweiz": "Switzerland",
    "suisse": "Switzerland", "svizzera": "Switzerland", "svizra": "Switzerland",
    "españa": "Spain", "italia": "Italy", "polska": "Poland", "nederland": "Netherlands",
    "belgië": "Belgium", "belgique": "Belgium", "belgien": "Belgium",
    "lëtzebuerg": "Luxembourg", "magyarország": "Hungary", "slovensko": "Slovakia",
    "slovenija": "Slovenia", "hrvatska": "Croatia", "bosna i hercegovina": "Bosnia and Herzegovina",
    "србија": "Serbia", "srbija": "Serbia", "crna gora": "Montenegro", "црна гора": "Montenegro",
    "shqipëria": "Albania", "северна македонија": "North Macedonia", "ελλάς": "Greece",
    "ελλάδα": "Greece", "κύπρος": "Cyprus", "българия": "Bulgaria", "românia": "Romania",
    "україна": "Ukraine", "беларусь": "Belarus", "россия": "Russia", "lietuva": "Lithuania",
    "latvija": "Latvia", "eesti": "Estonia", "suomi": "Finland", "sverige": "Sweden",
    "norge": "Norway", "danmark": "Denmark", "ísland": "Iceland", "éire": "Ireland",
    "საქართველო": "Georgia", "հայաստան": "Armenia", "azərbaycan": "Azerbaijan",
    "brasil": "Brazil", "méxico": "Mexico", "perú": "Peru", "panamá": "Panama",
    "república dominicana": "Dominican Republic", "日本": "Japan", "中国": "China",
    "대한민국": "South Korea", "ประเทศไทย": "Thailand", "việt nam": "Vietnam",
    "pilipinas": "Philippines", "भारत": "India", "नेपाल": "Nepal", "ایران": "Iran",
    "مصر": "Egypt", "المغرب": "Morocco", "maroc": "Morocco", "ישראל": "Israel",
    "монгол улс": "Mongolia", "қазақстан": "Kazakhstan", "кыргызстан": "Kyrgyzstan",
    "oʻzbekiston": "Uzbekistan", "aotearoa": "New Zealand",
}


@lru_cache(maxsize=1)
def _iso_tables():
    """(lower-case English name -> ISO alpha-2, ISO alpha-2 -> common English name).

    ``data/clues/country_names.json`` lists the official name first and the
    common name last for a code, so the last one wins.
    """
    from ..clues.countries import country_names
    by_name, by_code = {}, {}
    for name, code in country_names().items():
        by_name[name.lower()] = code
        by_code[code] = name
    return by_name, by_code


def _known_country(text):
    key = text.strip().lower()
    if not key:
        return None
    if key in LOCAL_COUNTRY_NAMES:
        return LOCAL_COUNTRY_NAMES[key]
    by_name, by_code = _iso_tables()
    if len(text.strip()) == 2 and text.strip().isupper():  # ISO alpha-2 (prior mass)
        return by_code.get(text.strip())
    if key in by_name:
        return by_code[by_name[key]]
    return COUNTRY_ALIASES.get(key)


def canon_country(name, strict=False):
    """A country name usable for fusion (English/Latin), or None.

    ISO alpha-2 codes, official and local names ("CZ", "Česko", "Korea,
    Republic of", "Schweiz/Suisse/Svizzera/Svizra") map to one English name.
    ``strict`` returns only names found in those tables.
    """
    if not name:
        return None
    text = " ".join(str(name).split())
    if text in ("?", "-", "Unknown"):
        return None
    for part in [text] + re.split(r"\s*(?:/|;| - )\s*", text):
        known = _known_country(part)
        if known:
            return known
    if strict or not re.match(r"^[A-Za-z .'\-()]+$", text):  # unknown local scripts
        return None
    return COUNTRY_ALIASES.get(text.lower(), text)


@lru_cache(maxsize=1)
def _cities():
    from ..util import geonames_cities
    try:
        return [(row[0], row[1], row[2]) for row in geonames_cities()]
    except (OSError, ValueError, IndexError, TypeError):
        return []


def country_at(lat, lon):
    """English country name of the nearest GeoNames city to a point, or None."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    scale = math.cos(math.radians(lat)) ** 2
    best, code = None, None
    for city_lat, city_lon, city_code in _cities():
        dlon = (city_lon - lon + 180.0) % 360.0 - 180.0
        distance = (city_lat - lat) ** 2 + scale * dlon * dlon
        if best is None or distance < best:
            best, code = distance, city_code
    return canon_country(code) if code else None


SOURCE_WEIGHTS = {"prior": 1.0, "country": 1.2, "sites": 0.7, "plate": 0.8,
                  "vocabulary": 0.6, "clues": 1.0}
# clues-to-countries: its top countries share this much weight by score share; a tie at the
# third place joins them, unless it is wider than CLUES_TIE_MAX (or runs off the listed
# ranking): then only the countries strictly above the tie count, as the order inside a
# tie is alphabetical, not evidence
CLUES_WEIGHT = 0.6
CLUES_TOP = 3
CLUES_TIE_MAX = 6
CLUES_LISTED = 20   # clues_to_countries lists at most this many countries
# sources whose latest tagged call replaces the earlier ones: the latest prior on the query
# photo replaces the earlier ones' cells (a box prior adds no rows at all; the
# per-country mass rows of every call stay, as on main), the latest clues-to-countries call
# replaces every earlier clue row (no stacking of re-runs)
LATEST_CALL_SOURCES = ("prior", "clues")
RADIUS_SITE_KM = 25.0
RADIUS_COUNTRY_KM = 300.0
RADIUS_REGION_KM = 750.0
# StreetCLIP's top country below this probability is contested by its next country: on
# scored runs a top country under it was often wrong, one above it seldom was
CONTESTED_PROB = 0.75


def unwrap(result):
    """The tool object inside an executor result ({"result": obj, "text": ...} or obj)."""
    if isinstance(result, dict) and isinstance(result.get("result"), dict):
        return result["result"]
    return result


def _country_of_label(label):
    """Nominatim display names end with the country: '..., Kent, UK'."""
    if not label:
        return None
    parts = [part.strip() for part in str(label).split(",") if part.strip()]
    if not parts:
        return None
    country = parts[-1]
    return canon_country(country) or country or None  # "..., Česko" -> "Czechia"


def site_country(site):
    """Country of a sites row: a known label country, else the nearest city's."""
    text = site.get("label") or site.get("name")
    label = _country_of_label(text)
    has_point = site.get("lat") is not None and site.get("lon") is not None
    last = (str(text).split(",")[-1].strip() if text else "")
    # a bare two-letter suffix ("Springfield, IL", "Paris, TX") is as often a US state or a
    # province as an ISO code: with coordinates on record, the nearest city decides
    ambiguous = has_point and len(last) == 2 and last.isalpha()
    known = None if ambiguous else canon_country(label, strict=True)
    if known:
        return known
    if has_point:
        return country_at(site["lat"], site["lon"]) or label
    return label


def _clue_rows(data):
    """'clues' rows of a clues-to-countries result: its top countries (see CLUES_TOP),
    sharing CLUES_WEIGHT by their share of the top countries' scores. A fact set that
    leaves only a wide tie (script=latin, driving_side=right) gives no row."""
    ranking = [row for row in data.get("ranking") or []
               if isinstance(row, dict) and isinstance(row.get("score"), (int, float))
               and row["score"] > 0]
    if not ranking:
        return []
    cut = ranking[min(CLUES_TOP, len(ranking)) - 1]["score"]
    top = [row for row in ranking if row["score"] >= cut]
    if len(top) > CLUES_TIE_MAX or (len(ranking) >= CLUES_LISTED
                                    and ranking[-1]["score"] >= cut):
        top = [row for row in ranking if row["score"] > cut]
    total = sum(row["score"] for row in top)
    rows = []
    for row in top:
        country = canon_country(row.get("code")) or canon_country(row.get("country"))
        if country:
            rows.append({"source": "clues", "country": country,
                         "weight": round(CLUES_WEIGHT * row["score"] / total, 4),
                         "facts": row.get("facts")})
    return rows


def rows_from(command, result, call=None):
    """Evidence rows from one tool result: [{source, country, weight, lat, lon}].

    ``call`` tags the rows of LATEST_CALL_SOURCES, so :func:`consensus` replaces them by
    the latest tagged call's (:func:`latest_calls`). The loop tags every clues-to-countries
    call and a prior on the query photo only; untagged rows (a prior on a crop or a
    reference photo) always count and replace nothing.
    """
    rows = _rows_from(command, result)
    if call is not None:
        for row in rows:
            if row["source"] in LATEST_CALL_SOURCES:
                row["call"] = call
    return rows


def _replaceable(row):
    """A row a later call of its source replaces: every clue row, a prior's cells only."""
    return row.get("call") is not None and (
        row.get("source") == "clues"
        or (row.get("source") == "prior" and row.get("lat") is not None))


def latest_calls(rows):
    """``rows`` minus the replaceable rows (:func:`_replaceable`) of every tagged call but
    the latest of its source: earlier clue rows and earlier query-prior cells go; prior
    mass rows and untagged rows stay."""
    latest = {}
    for row in rows:
        if _replaceable(row):
            latest[row["source"]] = row["call"]
    return [row for row in rows if not _replaceable(row)
            or row["call"] == latest[row["source"]]]


def _rows_from(command, result):
    tokens = shlex.split(command or "")
    name = tokens[0] if tokens else ""
    data = unwrap(result)
    rows = []
    if not isinstance(data, dict):
        return rows
    if name == "country":
        cities = data.get("cities") or {}
        listed = data.get("countries")
        if not listed and isinstance(data.get("top"), dict):
            # cmd_country: {"top": {image_path: [{country, prob, lat, lon}, ...]}}
            listed = next((value for value in data["top"].values()
                           if isinstance(value, list)), [])
        for row in (listed or [])[:5]:
            country = row.get("country") if isinstance(row, dict) else None
            if not country:
                continue
            top_city = (cities.get(country) or [{}])[0]
            if top_city.get("lat") is not None:
                rows.append({"source": "country", "country": country,
                             "weight": float(row.get("prob") or 0.1)
                             * float(top_city.get("prob") or 0.5),
                             "lat": top_city["lat"], "lon": top_city["lon"],
                             "city": f"{top_city.get('city')}, {country}"})
            rows.append({"source": "country", "country": country,
                         "weight": float(row.get("prob") or 0.1),
                         "prob": row.get("prob"),
                         "lat": row.get("lat"), "lon": row.get("lon")})
    elif name == "prior" and data.get("bbox"):
        # `prior --bbox`: shares inside a box the brain typed (the box's country gets about
        # all of it), not world-wide evidence; its cells are scan candidates, not a region
        pass
    elif name == "prior":
        # cells first (consensus falls back to the first prior row's cell); the
        # gallery prior gives no per-cell country, so take the nearest city's
        for cell in (data.get("top") or [])[:5]:
            if not isinstance(cell, dict) or cell.get("lat") is None:
                continue
            country = cell.get("country") or country_at(cell["lat"], cell.get("lon"))
            rows.append({"source": "prior", "country": country,
                         "weight": float(cell.get("prob") or 0.1),
                         "lat": cell.get("lat"), "lon": cell.get("lon")})
        for pair in (data.get("cumulative_mass") or [])[:5]:  # [[ISO code, mass], ...]
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and canon_country(pair[0]):
                rows.append({"source": "prior", "country": canon_country(pair[0]),
                             "weight": float(pair[1] or 0.0)})
    elif name == "sites":
        for site in (data.get("sites") or [])[:5]:
            country = site_country(site)
            best = site.get("best")
            if isinstance(best, (int, float)) and best <= 0:
                # no reference photo of it resembled the query at all (or it had none):
                # a junk page title ("Motion Picture Home"), not a region vote
                continue
            if country:
                # weight grows with how many RIS rows name the same place
                weight = min(0.2 + 0.1 * float(site.get("support") or 0), 1.0)
                rows.append({"source": "sites", "country": country,
                             "weight": round(weight, 2),
                             "lat": site.get("lat"), "lon": site.get("lon"),
                             "site": site.get("name"), "score": site.get("best")})
    elif name == "plate":
        for candidate in (data.get("candidates") or [])[:5]:
            if candidate.get("country"):
                rows.append({"source": "plate", "country": candidate["country"],
                             "weight": 0.8})
    elif name == "word-hint":
        for candidate in (data.get("ranking") or [])[:5]:
            if candidate.get("country"):
                rows.append({"source": "vocabulary", "country": candidate["country"],
                             "weight": 0.6})
    elif name == "clues-to-countries":
        rows += _clue_rows(data)
    return rows


def _contested(rows):
    """StreetCLIP's top country and the next other one when the top's probability is
    below CONTESTED_PROB, with the two countries' points; else None."""
    ranked = [row for row in rows if row["source"] == "country"
              and isinstance(row.get("prob"), (int, float))
              and canon_country(row.get("country"))]
    if not ranked or ranked[0]["prob"] >= CONTESTED_PROB:
        return None
    top = ranked[0]
    country = canon_country(top["country"])
    rival = next((row for row in ranked[1:] if canon_country(row["country"]) != country),
                 None)
    if rival is None:
        return None
    return {"country": country, "prob": top["prob"],
            "rival": canon_country(rival["country"]), "rival_prob": rival["prob"],
            "cells": [{"lat": row["lat"], "lon": row["lon"]} for row in (top, rival)
                      if row.get("lat") is not None and row.get("lon") is not None]}


def consensus(rows, prior_top=5):
    """Merge rows into one region table and decide what the LEAD may claim.

    Returns {table, rejected, country, sources, cell, site, radius_km,
    agreement, input_country, contested}. A site country absent from the prior and country top lists is
    rejected (when either exists). Without multi-source agreement (a country with
    two sources and a point some tool gave) the prior's top cell is used with a
    750 km radius ("region-level only"). The latest query-prior call's cells and the
    latest clues call's rows replace earlier ones (:func:`latest_calls`). Rows are
    region hints: nothing here confirms a place.
    """
    rows = latest_calls(rows)

    def countries_of(source, limit):
        names = [canon_country(row.get("country")) for row in rows
                 if row["source"] == source]
        return list(dict.fromkeys(name for name in names if name))[:limit]

    # prior cells (rows with lat/lon; the per-country mass rows carry none): the query
    # photo's own (tagged) cells first, then any untagged ones (a prior on a crop)
    prior_rows = sorted((row for row in rows if row["source"] == "prior"
                         and row.get("lat") is not None),
                        key=lambda row: row.get("call") is None)[:prior_top]
    prior_countries = countries_of("prior", 2 * prior_top)
    allowed = set(prior_countries) | set(countries_of("country", 5))

    table = {}
    rejected = []
    for row in rows:
        country = canon_country(row.get("country"))
        if not country:
            continue
        if row["source"] == "sites" and allowed and country not in allowed:
            rejected.append({"country": country, "site": row.get("site"),
                             "reason": "country absent from prior and country top lists"})
            continue
        key = country.lower()
        entry = table.setdefault(key, {"country": country, "sources": [],
                                       "weight": 0.0, "cells": [], "site": None,
                                       "site_score": None, "site_cell": None,
                                       "country_cell": None})
        if row["source"] not in entry["sources"]:
            entry["sources"].append(row["source"])
        entry["weight"] += (row.get("weight") or 0.2) * SOURCE_WEIGHTS.get(
            row["source"], 0.5)
        if row.get("lat") is not None and row.get("lon") is not None:
            entry["cells"].append((row["lat"], row["lon"]))
            if row["source"] == "country" and entry["country_cell"] is None:
                entry["country_cell"] = (row["lat"], row["lon"])
        if row["source"] == "sites" and row.get("site"):
            if entry["site_score"] is None or (row.get("score") or 0) > entry["site_score"]:
                entry["site"] = row.get("site")
                entry["site_score"] = row.get("score")
                if row.get("lat") is not None:
                    entry["site_cell"] = (row["lat"], row["lon"])

    ranked = sorted(table.values(), key=lambda entry: (-len(entry["sources"]),
                                                      -entry["weight"]))
    # a multi-source country wins only with a point a tool gave (clues, plate, vocabulary
    # and prior-mass rows carry none): else the next one that has one, else the prior's
    # top cell, so rows without coordinates never take the region point away
    multi = [entry for entry in ranked if len(entry["sources"]) >= 2]
    supported = [entry for entry in multi
                 if entry["site_cell"] or entry["country_cell"] or entry["cells"]]
    # input_country: the country a tool input names (the derived geocode-name "TOWN,
    # COUNTRY"): the consensus country, or the top multi-source one that lost the point
    # for want of coordinates; a tool input, never a claimed location
    result = {"table": ranked, "rejected": rejected, "country": None,
              "sources": [], "cell": None, "site": None, "radius_km": None,
              "agreement": "none", "input_country": None, "contested": _contested(rows)}
    # StreetCLIP's top country (`country`) outranks GeoCLIP's prior when the two disagree,
    # and GeoCLIP may then only choose the cell INSIDE that country, unless another
    # country beats it on both counts: more sources AND more weight. (A Russian street
    # backed by sites, StreetCLIP's #2 and most of the prior mass must not lose to
    # StreetCLIP's #1 alone.) A leader no tool gave coordinates (clues, plate, vocabulary
    # and prior-mass rows carry none) does not outvote a top country that has a cell: the
    # LEAD point must come from a tool result.
    country_rows = [row for row in rows if row["source"] == "country"
                    and canon_country(row.get("country"))]
    entry = (table.get(canon_country(country_rows[0]["country"]).lower()) or {}
             if country_rows else {})
    leader = ranked[0] if ranked else None
    outvoted = (leader is not None and leader is not entry
                and len(leader["sources"]) > len(entry.get("sources") or [])
                and leader["weight"] > (entry.get("weight") or 0.0)
                and bool(leader["cells"] or not entry.get("cells")))
    if country_rows and not outvoted:
        country = canon_country(country_rows[0]["country"])
        cell = entry.get("site_cell") or entry.get("country_cell")
        inside = [row for row in prior_rows
                  if canon_country(row.get("country")) == country
                  and row.get("lat") is not None]
        if inside:
            cell = (inside[0]["lat"], inside[0]["lon"])
        result.update({"country": country, "input_country": country,
                       "sources": entry.get("sources") or ["country"],
                       "agreement": "country model's top country (prior picks the cell)",
                       "radius_km": RADIUS_COUNTRY_KM})
        if cell:
            result["cell"] = {"lat": cell[0], "lon": cell[1]}
        return result
    if supported:
        winner = supported[0]
        result.update({"country": winner["country"],
                       "sources": winner["sources"],
                       "agreement": "multi-source"})
        cell = (winner.get("site_cell") or winner.get("country_cell")
                or (winner["cells"][0] if winner["cells"] else None))
        if cell:
            result["cell"] = {"lat": cell[0], "lon": cell[1]}
        if winner["site"]:
            result["site"] = winner["site"]
        # dense scores below the verify threshold are noise, not a site
        result["radius_km"] = (RADIUS_SITE_KM if winner["site"]
                               and (winner["site_score"] or 0) >= FRAC50_THRESHOLD
                               else RADIUS_COUNTRY_KM)
    else:
        cell = prior_rows[0] if prior_rows else None
        if cell and cell.get("lat") is not None:
            result["cell"] = {"lat": cell["lat"], "lon": cell["lon"]}
            result["country"] = cell.get("country")
            result["agreement"] = "none (region-level only)"
        result["radius_km"] = RADIUS_REGION_KM
    result["input_country"] = multi[0]["country"] if multi else result["country"]
    return result
