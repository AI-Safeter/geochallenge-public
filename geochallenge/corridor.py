"""Corridor search: a place named on a sign -> every OSM feature of one kind near it ->
reference photos per feature -> MegaLoc ranking -> RoMa verify on the best sites.

Built for direction and destination signs ("To Lindau Hbf" on a railway halt): the photo is
usually NOT at the named place but somewhere on a line toward it, where Street View is
sparse. This automates what `solve` boxes cannot: list the candidates, fetch photos of each,
and let the matcher decide.

Verdict rule (same as `sites`): a site is FOUND only when >= 2 of its references pass
verify_pair (frac50 >= FRAC50_THRESHOLD) and no other site does. Two passing sites
(look-alike shelters) give AMBIGUOUS, which is a LEAD, never a confirmation.
Reference coordinates come from the photo's geotag, else from the OSM feature: both are
tool records (`coord_source` says which).

Railway stops (the default kinds): the stops on the OSM lines through the sign towns
(`providers.railway.line_halts`, `site_source` "line") are listed first, then every other
stop in the ellipse or circle. The walk orders the candidates and never removes one, so a
stop the time budget does not reach is an unscored rival and FOUND keeps its meaning; a
failed or empty walk leaves the plain area search ("area"). The area search rides in the
walk's Overpass query (one query per town pair, not two); a walk reply that failed, was cut
short or holds no complete area list sends the area search on its own, as before.
"""
import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time

from . import util
from .providers import commons
from .providers.photon import _fold
from .util import cache_dir, haversine_km

OCR_TOWN_KM = 100.0   # a second town read on the image must lie this close to the first
BUDGET_S = 900.0      # whole corridor run; the agent's tool timeout is 1200 s
LIST_SHARE = 0.5      # stop listing new sites after this share of the budget
LIST_WORKERS = 3      # Commons list calls in flight at once
DEEPEN_SHARE = 0.75   # no deepening after this share
FETCH_SHARE = 0.65    # no new reference downloads after this share
VERIFY_SHARE = 0.9    # no new site verified after this share (its rivals stay unscored)
LINE_SHARE = 0.2      # railway line walks (Overpass) must answer within this share
AREA_IN_WALK = True   # a walk's query lists the area's stops too: one Overpass query per search
# Words that precede the place name on signs ("To", "Direction", Czech "smer"...).
SIGN_WORDS = {"to", "direction", "dir", "smer", "richtung", "nach", "vers", "direccion",
              "kierunek", "irany", "smjer", "towards", "for"}


# ---------------------------------------------------------------- name resolution

def _prefix_cover(token, words, first_min=3):
    """True when ``token`` spells consecutive word prefixes of ``words`` from the first word.

    'zdumbalnk' covers ['zdumbal', 'nad', 'kvakavou'] as 'zdumbal'+'n'+'k'. All words must be
    used, unless the token is exactly the leading full words ('zdumbal' for
    'zdumbal nad kvakavou').
    """
    def cover(rest, index, all_full):
        if not rest:
            return index == len(words) or (all_full and index > 0)
        if index == len(words):
            return False
        word = words[index]
        low = min(first_min, len(word)) if index == 0 else 1
        for size in range(min(len(word), len(rest)), low - 1, -1):
            if word.startswith(rest[:size]) and cover(rest[size:], index + 1,
                                                      all_full and size == len(word)):
                return True
        return False
    return bool(token) and bool(words) and cover(token, 0, True)


def _cities():
    return util.geonames_cities()


TOWNS_TTL = 30 * 24 * 3600  # a country's town list on disk (like the railway facility cache)
TOWNS_RETRY_S = 900.0       # a failed, cut-short or empty lookup: not sent again this long
_TOWNS = {}                 # code -> (time, towns or the failure, final) for this process
_TOWNS_LOCK = threading.Lock()


def _forget_towns():
    """Drop this process's town-list memo (tests: a fresh process)."""
    with _TOWNS_LOCK:
        _TOWNS.clear()


def _read_towns(path):
    """A town list saved within TOWNS_TTL, else None."""
    try:
        if time.time() - os.path.getmtime(path) >= TOWNS_TTL:
            return None
        with open(path, encoding="utf-8") as handle:
            towns = json.load(handle)
    except (OSError, ValueError):
        return None
    ok = isinstance(towns, list) and towns and all(
        isinstance(town, list) and len(town) == 4 for town in towns)
    return towns if ok else None


def _save_towns(path, towns):
    try:
        util.write_json_atomic(path, towns, ensure_ascii=False)
    except OSError:  # caching is best effort
        pass


def country_towns(code):
    """[lat, lon, CC, name] of every OSM city/town in one country (one Overpass query).

    The offline GeoNames list only holds larger cities (125 in Czechia); signs often point
    to small towns ("Dolni Mumlakov n.M."). A complete, non-empty list is kept TOWNS_TTL on
    disk; this process asks once per country: a failure (raised again without a request),
    a cut-short or an empty list is remembered for TOWNS_RETRY_S, so OCR words naming
    nothing cannot re-send whole-country queries while Overpass is failing.
    """
    from .providers import overpass
    code = str(code).upper()
    if not re.fullmatch(r"[A-Z]{2}", code):
        return []
    with _TOWNS_LOCK:  # one lookup per country at a time; the others wait for its answer
        memo = _TOWNS.get(code)
        if memo is not None and (memo[2] or time.time() - memo[0] < TOWNS_RETRY_S):
            if isinstance(memo[1], Exception):
                raise RuntimeError(f"towns of {code}: {memo[1]} (not asked again for "
                                   f"{TOWNS_RETRY_S:.0f} s)")
            return [list(town) for town in memo[1]]
        path = os.path.join(cache_dir("corridor", "towns"), code + ".json")
        towns = _read_towns(path)
        final = towns is not None
        if towns is None:
            ql = (f'[out:json][timeout:180];area["ISO3166-1"="{code}"][admin_level=2]->.a;'
                  f'node[place~"^(city|town)$"][name](area.a);out;')
            try:
                # its own file holds a good list; the 24 h query cache would keep an empty one
                data = overpass.query(ql, timeout=210, use_cache=False)
            except Exception as exc:
                _TOWNS[code] = (time.time(), exc, False)
                raise
            items = (data.get("elements") or []) if isinstance(data, dict) else []
            towns = [[item["lat"], item["lon"], code, item["tags"]["name"]]
                     for item in items if (item.get("tags") or {}).get("name")]
            final = bool(towns) and not overpass.runtime_error(data)
            if final:  # a partial or empty list must not stand for a month
                _save_towns(path, towns)
        _TOWNS[code] = (time.time(), towns, final)
        return [list(town) for town in towns]


def resolve_name(clue, countries=None, limit=5, cities=None, photon=True):
    """Places whose name the sign token abbreviates, best first.

    ``countries``: ISO alpha-2 codes to keep (e.g. the `country` top-5); None keeps all.
    Tries the offline GeoNames city list first; with ``countries`` and no match there, the
    towns of the first three countries from OSM (cached), then one-edit OCR slips, then
    (``photon``) Photon's typo-tolerant search as the last resort.
    """
    offline = cities if cities is not None else _cities()
    hits = _match(clue, countries, offline)
    if hits:
        return hits[:limit]
    towns, unread = [], False
    if cities is None and countries:
        for code in list(countries)[:3]:
            try:
                towns += country_towns(code)
            except Exception:  # Overpass down: keep the offline answer (none)
                unread = True
        hits = _match(clue, countries, towns)
        if hits:
            return hits[:limit]
    # OCR slips one letter ("Hfsov" for Hafsov): one edit away, flagged, scored lower
    hits = _match(clue, countries, offline + towns, fuzzy=True)
    if not hits and cities is None and countries and photon:
        # nothing anywhere: villages, halts and worse slips ("Chrupamik") from Photon, ranked
        # after every match above (it only runs when they all found nothing) and flagged
        hits = _photon_match(clue, countries, offline)
    if unread and not hits:
        return util.no_answer("Overpass")  # no unknown town: its country's were not read
    return hits[:limit]


PHOTON_KINDS = {("place", value) for value in ("city", "town", "village", "hamlet",
                                               "municipality")} | {
    ("railway", "station"), ("railway", "halt")}
PHOTON_MIN = 4          # shortest sign token sent to Photon
PHOTON_MIN_RATIO = 0.75  # name similarity a fuzzy Photon hit needs (Chrupamik/Chrupavnik 0.84)
PHOTON_FUZZY = 0.45     # fuzzy Photon score = this * similarity: below a one-edit slip (0.5)
PHOTON_SAME_KM = 3.0    # one name this close: the same place (village node, halt, boundary)


def _photon_match(clue, countries, offline):
    """Photon hits of the given countries that are towns, villages or stations.

    A hit whose name the token spells (same prefix rule as `_match`) keeps that score; any
    other is ``fuzzy`` with a score under 0.45 and is returned only when no hit is spelled,
    so a fuzzy town never joins or outranks a spelled one. Every hit carries
    ``source: "photon"``.
    """
    from difflib import SequenceMatcher
    from .providers import photon as photon_api
    words = clue.split()
    while words and set(_fold(words[0])) <= SIGN_WORDS:  # "To", "Směr" ... (and "-")
        words = words[1:]
    text = " ".join(words)
    token = "".join(_fold(text))
    if len(token) < PHOTON_MIN:
        return []
    allowed = [code.upper() for code in countries]
    inside = [(lat, lon) for lat, lon, code, _name in offline if code == allowed[0]]
    bias = (sum(p[0] for p in inside) / len(inside), sum(p[1] for p in inside) / len(inside)
            ) if inside else (None, None)
    spelled, fuzzy = [], []
    for hit in photon_api.search(text, lat=bias[0], lon=bias[1], limit=10):
        if hit.get("country") not in allowed or (hit.get("class"), hit.get("type")) \
                not in PHOTON_KINDS:
            continue
        name_words = _fold(hit["name"])
        name = "".join(name_words)
        if not name:
            continue
        record = {"name": hit["name"], "lat": hit["lat"], "lon": hit["lon"],
                  "country": hit["country"], "source": "photon",
                  "osm": f"{hit.get('osm_type')}/{hit.get('osm_id')}",
                  "kind": f"{hit['class']}={hit['type']}"}
        if _prefix_cover(token, name_words):
            spelled.append({**record, "score": round(len(token) / len(name), 3)})
            continue
        ratio = SequenceMatcher(None, token, name).ratio()
        if len(token) >= FUZZY_MIN and ratio >= PHOTON_MIN_RATIO:
            fuzzy.append({**record, "score": round(PHOTON_FUZZY * ratio, 3), "fuzzy": True})
    hits = spelled or fuzzy
    rank = {code: i for i, code in enumerate(allowed)}
    hits.sort(key=lambda hit: (-hit["score"], rank.get(hit["country"], 99)))  # ties: Photon's
    unique = []
    for hit in hits:  # village node, municipality and halt of one place: once
        if not any(hit["name"] == kept["name"] and haversine_km(
                hit["lat"], hit["lon"], kept["lat"], kept["lon"]) <= PHOTON_SAME_KM
                   for kept in unique):
            unique.append(hit)
    return unique


def _one_edit(a, b):
    """True when a and b differ by at most one insertion, deletion or substitution."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            edits += 1
            if edits > 1:
                return False
            if len(a) == len(b):
                i += 1
            j += 1
        else:
            i += 1
            j += 1
    return edits + (len(b) - j) <= 1


def _match(clue, countries, cities, fuzzy=False):
    words = _fold(clue)
    while words and words[0] in SIGN_WORDS:
        words = words[1:]
    token = "".join(words)
    if len(token) < 3 or (fuzzy and (len(token) < FUZZY_MIN or len(words) != 1)):
        return []
    allowed = {code.upper() for code in countries} if countries else None
    hits = []
    for lat, lon, code, name in cities:
        if allowed and code not in allowed:
            continue
        name_words = _fold(name)
        if not name_words:
            continue
        if fuzzy:
            if len(name_words) == 1 and _one_edit(token, name_words[0]):
                hits.append({"name": name, "lat": lat, "lon": lon, "country": code,
                             "score": 0.5, "fuzzy": True})
            continue
        if name_words[0][:1] != token[:1]:
            continue
        if _prefix_cover(token, name_words):
            spelled = len(token) / max(1, len("".join(name_words)))
            hits.append({"name": name, "lat": lat, "lon": lon, "country": code,
                         "score": round(spelled, 3)})
    rank = {code: i for i, code in enumerate(countries or [])}
    hits.sort(key=lambda hit: (-hit["score"], rank.get(hit["country"], 99), hit["name"]))
    unique, seen = [], set()
    for hit in hits:  # the same town from two sources once
        key = (hit["name"], round(hit["lat"], 1), round(hit["lon"], 1))
        if key not in seen:
            seen.add(key)
            unique.append(hit)
    return unique


# ---------------------------------------------------------------- polite cached HTTP

# MediaWiki errors that say "later", not "no": cirrussearch-too-busy-error came back for
# 8 of ~38 sites in one run (Dec 2026), each one a site nobody could rule out
TRANSIENT_API_ERRORS = {"cirrussearch-too-busy-error", "maxlag", "ratelimited", "readonly"}
API_RETRY_DELAYS = (2.0, 5.0, 10.0)


def _cached_json(url, params):
    """Commons/Wikidata replies kept on disk; request starts 0.5 s apart per host (three
    listing threads share the spacing). A busy backend (TRANSIENT_API_ERRORS) is asked
    again after each of API_RETRY_DELAYS; API error replies are never cached."""
    return util.cached_json(url, params, ("corridor", "api"), min_interval=0.5,
                            retry_errors=TRANSIENT_API_ERRORS, retry_delays=API_RETRY_DELAYS)


def commons_near(lat, lon, radius=300, limit=6):
    return commons.geosearch_images(lat, lon, radius=radius, limit=limit, fetch=_cached_json)


def commons_category(category, limit=6):
    return commons.category_images(category, limit=limit, fetch=_cached_json)


def attribution(titles):
    """{title: (license, artist)} for Commons files, 50 titles per request.

    List calls skip extmetadata (it made each call ~3 s and hit 429 in a development run),
    so licence and author are fetched once, for the photos a result actually reports.
    """
    return commons.attribution(titles, fetch=_cached_json)


def ocr_towns(image, countries, near, known, say=lambda _line: None):
    """Towns named in the image's OCR text, within OCR_TOWN_KM of a sign town already given.

    On a development photo the agent passed only one sign town although OCR had read the
    other too; the second town turns a 45 km circle (163 sites) into the line between the
    two (35).
    """
    try:
        from .clues.ocr import ocr
        reading = ocr(image)
    except Exception as exc:  # no OCR engine: the given clues stand
        say(f"[corridor] ocr: {exc}")
        return []
    found = {}
    for item in reading.get("items") or []:
        for word in _fold(item.get("text") or ""):
            if len(word) < FUZZY_MIN or word in SIGN_WORDS:
                continue
            # offline only: fuzzy hits are dropped here, and one Photon call per OCR word
            # would spend a second each on words that name nothing
            for hit in resolve_name(word, countries=countries, limit=3, photon=False):
                if hit.get("fuzzy") or hit["score"] < 0.6 or hit["name"] in known:
                    continue
                if not any(haversine_km(hit["lat"], hit["lon"], place["lat"], place["lon"])
                           <= OCR_TOWN_KM for place in near):
                    continue
                hit = dict(hit, ocr_text=item.get("text"))
                if hit["name"] not in found or hit["score"] > found[hit["name"]]["score"]:
                    found[hit["name"]] = hit
    return sorted(found.values(), key=lambda hit: -hit["score"])


def wikidata_categories(qids):
    """{qid: Commons category (P373)} for OSM `wikidata` tags, 50 ids per request."""
    out = {}
    qids = [q for q in dict.fromkeys(qids) if re.fullmatch(r"Q\d+", q or "")]
    for start in range(0, len(qids), 50):
        data = _cached_json(commons.WIKIDATA_API, {
            "action": "wbgetentities", "format": "json", "props": "claims",
            "ids": "|".join(qids[start:start + 50])})
        for qid, entity in (data.get("entities") or {}).items():
            for claim in (entity.get("claims") or {}).get("P373", [])[:1]:
                value = ((claim.get("mainsnak") or {}).get("datavalue") or {}).get("value")
                if value:
                    out[qid] = value
    return out


def _download(url, path):
    """Save one reference upright (EXIF rotation applied), atomically."""
    if os.path.exists(path):
        return path
    import io
    from PIL import Image, ImageOps
    data = util.polite_get(url, min_interval=0.1, timeout=60)
    with Image.open(io.BytesIO(data)) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
    partial = path + ".%d.part" % os.getpid()
    upright.save(partial, "JPEG", quality=92)
    os.replace(partial, path)
    return path


# ---------------------------------------------------------------- the search

def _line_sites(towns, radius_km, kinds, say, budget_s, area=None):
    """Railway stops on the OSM lines through the sign town(s) -> (walk, record).

    The walk's elements come first; an error or no stop means "search the area instead"
    (the record says why). ``budget_s`` bounds its Overpass tries (a cached walk answers
    even with no time left). ``area`` (lat, lon, radius_m): the area search rides in the
    same query and comes back as walk["area"] when the reply was complete."""
    from .providers import railway
    try:
        walk = railway.line_halts(towns, radius_km=radius_km, kinds=kinds,
                                  ellipse=LINE_ELLIPSE, pad_km=ELLIPSE_PAD_KM,
                                  budget_s=max(0.0, budget_s),
                                  **({"area": area} if area is not None else {}))
    except Exception as exc:  # the walk is an optimisation: never lose the search over it
        walk = {"elements": [], "error": f"line walk: {exc}"}
    walk = walk if isinstance(walk, dict) else {"elements": [], "error": "line walk: no reply"}
    lines = walk.get("lines") or []
    record = {"towns": [town.get("name") for town in towns],
              "halts": len(walk.get("elements") or []), "seeds": walk.get("seeds"),
              "lines": ["%s (%s)" % (line.get("name") or line.get("ref")
                                     or f"relation/{line.get('id')}", line.get("route"))
                        for line in lines[:12]],
              "line_count": len(lines), "seconds": walk.get("seconds"),
              "cached": walk.get("cached")}
    if area is None or not isinstance(walk.get("area"), dict):
        walk.pop("area", None)  # not asked for, or not complete: the caller searches the area
    else:
        record["area_in_walk"] = True  # the area search came with this query: no second one
    if walk.get("error") or not walk.get("elements"):
        record["fallback"] = walk.get("error") or "no stop found"
        say(f"[corridor] line walk {record['towns']}: {record['fallback']}; area search")
    else:
        say(f"[corridor] line walk {record['towns']}: {record['halts']} stops on "
            f"{len(lines)} line(s)")
    return walk, record


def corridor(image, clue=None, kinds=("railway=halt", "railway=station"), countries=None,
             lat=None, lon=None, radius_km=45.0, out=None, max_sites=250, refs_per_site=6,
             top_sites=8, refs_verify=4, log=None, budget_s=BUDGET_S, use_ocr=True,
             line_walk=True):
    from .clues.deepmatch import MatchSession
    from .clues.verify import verify_pair
    from .clues.vmatch import FRAC50_NEGATIVE_MAX, FRAC50_THRESHOLD
    from .providers.overpass import around

    say = log or (lambda _line: None)
    timings, began = {}, time.time()
    out = out or os.path.join(cache_dir("corridor"), "run")
    refs_dir = os.path.join(out, "refs")
    os.makedirs(refs_dir, exist_ok=True)

    clues = [clue] if isinstance(clue, str) else [c for c in (clue or []) if c]
    resolved, endpoints = [], []
    if lat is None or lon is None:
        for text in clues:
            hits = resolve_name(text, countries=countries)
            if not hits:
                continue
            close = [hit for hit in hits if hit["score"] >= hits[0]["score"] - 0.05]
            resolved.append({"clue": text, "hits": hits})
            endpoints.append(close)
        if not endpoints:
            return {"verdict": "NONE", "clue": clue,
                    "error": f"no town name matches the sign text {clues!r}"
                             + (f" in {','.join(countries)}" if countries else ""),
                    "hint": "pass --lat/--lon of the place, or --country to widen/narrow"}
        if use_ocr and len(endpoints) == 1:
            # one sign town given: a second town read on the image makes it a line search
            extra = ocr_towns(image, countries, near=endpoints[0],
                              known={hit["name"] for hit in endpoints[0]}, say=say)
            if extra:
                endpoints.append([extra[0]])
                resolved.append({"clue": f"ocr: {extra[0]['ocr_text']}", "hits": [extra[0]],
                                 "source": "ocr"})
                say(f"[corridor] OCR adds {extra[0]['name']} ({extra[0]['ocr_text']!r})")
        if any(len(close) > 3 for close in endpoints):
            return {"verdict": "LEAD", "clue": clue, "resolved": resolved,
                    "error": "a sign token matches more than 3 places equally well; "
                             "rerun with --country or --lat/--lon"}
        anchors = [{"lat": hit["lat"], "lon": hit["lon"], "name": hit["name"]}
                   for close in endpoints for hit in close]
    else:
        anchors = [{"lat": lat, "lon": lon, "name": None}]
    anchor = anchors[0]
    timings["resolve"] = round(time.time() - began, 1)

    # Two signs naming two towns (the two ends of a line): only features between them,
    # inside an ellipse with the towns as foci. Equally good readings of a town give one
    # ellipse per pair (at most MAX_PAIRS). Otherwise a circle around each reading.
    pairs = []
    if len(endpoints) >= 2:
        for first in endpoints[0]:
            for second in endpoints[1]:
                span = haversine_km(first["lat"], first["lon"], second["lat"], second["lon"])
                if span >= 3.0:
                    pairs.append((first, second, span))
        if len(pairs) > MAX_PAIRS:  # never cut the right pair silently
            return {"verdict": "LEAD", "clue": clue, "resolved": resolved,
                    "error": f"{len(pairs)} town pairs match the two signs (max {MAX_PAIRS}); "
                             "rerun with --country or more of each town name"}
    if pairs:
        searches = [({"lat": (a["lat"] + b["lat"]) / 2, "lon": (a["lon"] + b["lon"]) / 2,
                      "name": f"{a['name']} - {b['name']}"}, span / 2 * ELLIPSE + ELLIPSE_PAD_KM,
                     [a, b]) for a, b, span in pairs]
    else:
        searches = [(place, radius_km, [place]) for place in anchors]
    # Railway stops: the stops on the OSM lines through the sign towns come first, then
    # every other stop of the area search. The walk orders, it never removes: a stop off
    # the walked lines (or on a gap of an incomplete OSM relation) is still a candidate,
    # and one the budget does not reach turns a FOUND into a partial LEAD below.
    line_mode = line_walk and bool(kinds) and all(kind in LINE_KINDS for kind in kinds)
    sites, seen_ids, sources, walks, batches, area_errors = [], set(), [], [], [], []
    for place, radius, towns in searches:
        source, area = "area", None
        if line_mode:  # all walks together get LINE_SHARE of the budget
            circle = (place["lat"], place["lon"], int(radius * 1000)) if AREA_IN_WALK else None
            walk, record = _line_sites(towns, radius_km, list(kinds), say,
                                       budget_s * LINE_SHARE - (time.time() - began),
                                       area=circle)
            walks.append(record)
            area = walk.get("area")  # the stops `around` lists below, from the walk's reply
            if "fallback" not in record:
                source = "line"
                batches.append((place, walk.get("elements") or [], LINE_ELLIPSE, True))
        if area is None:  # no walk, or its reply held no complete area list
            try:
                area = around(place["lat"], place["lon"], list(kinds),
                              radius=int(radius * 1000), timeout=180, named_only=False)
            except Exception as exc:  # around() raises when every Overpass server fails
                area = {"elements": [], "error": f"overpass: {exc}"}
        sources.append(source)
        if area.get("error"):
            if source == "area":
                return {"verdict": "NONE", "anchor": place, "error": area["error"]}
            area_errors.append(f"{place['name']}: {area['error']}")  # off-line stops unknown
        else:
            if area.get("remark"):  # a server-side timeout: a partial stop list, in any mode
                area_errors.append(f"{place['name']}: overpass reply cut short: "
                                   f"{area['remark']}")
            batches.append((place, area.get("elements", []), ELLIPSE, False))
    batches.sort(key=lambda batch: not batch[3])  # stable: every walked line first
    for place, elements, ellipse, on_line in batches:
        for element in elements:
            key = (element.get("type"), element.get("id"))
            if key in seen_ids:
                continue
            if pairs:
                inside = []
                for a, b, span in pairs:
                    path = (haversine_km(a["lat"], a["lon"], element["lat"], element["lon"])
                            + haversine_km(element["lat"], element["lon"], b["lat"], b["lon"]))
                    if path <= span * ellipse + ELLIPSE_PAD_KM:
                        inside.append((path / span, a))
                if not inside:
                    continue
                detour, a = min(inside, key=lambda hit: hit[0])
                element["distance_km"] = round(haversine_km(
                    a["lat"], a["lon"], element["lat"], element["lon"]), 3)
                element["detour"] = round(detour, 3)
            seen_ids.add(key)
            element["anchor"] = place["name"]
            if line_mode:
                element["on_line"] = on_line
            sites.append(element)
    if pairs:
        towns = {}  # each town once, first sign first
        for a, b, _span in pairs:
            for hit in (a, b):
                towns.setdefault((hit["name"], hit["lat"], hit["lon"]),
                                 {"lat": hit["lat"], "lon": hit["lon"], "name": hit["name"]})
        anchors = list(towns.values())
    # line: every search walked the railway lines; area: none did; mixed: some fell back
    site_source = sources[0] if len(set(sources)) == 1 else "mixed"
    if len(sites) > max_sites:
        return {"verdict": "LEAD", "anchor": anchor, "sites_found": len(sites),
                "site_source": site_source,
                "error": f"{len(sites)} sites exceed max_sites={max_sites}: lower --radius-km"}
    timings["sites"] = round(time.time() - began - sum(timings.values()), 1)
    if pairs:
        mode = "between " + "; ".join(f"{a['name']} and {b['name']}" for a, b, _ in pairs)
    else:
        mode = f"within {radius_km} km of {[a['name'] for a in anchors]}"
    on_line = sum(1 for site in sites if site.get("on_line"))
    say(f"[corridor] {len(sites)} sites {mode} (site_source {site_source}"
        + (f", {on_line} on the walked lines first" if site_source != "area" else "") + ")")

    try:
        categories = wikidata_categories([site["tags"].get("wikidata") for site in sites])
    except Exception as exc:  # Wikidata down: geosearch photos still work
        categories = {}
        say(f"[corridor] wikidata categories: {exc}")
    for site in sites:
        site["refs"] = []

    def listing(index):
        """True when the site was listed completely; a skipped or failed listing is False."""
        if time.time() - began > budget_s * LIST_SHARE:  # keep time to rank and verify
            return False
        errors = []
        try:
            sites[index]["refs"] = _gather(sites[index], index, categories, refs_dir,
                                           refs_per_site, say=say, errors=errors)
        except Exception as exc:  # a crash in one worker must not end the search
            say(f"[corridor] listing site {index}: {exc}")
            return False
        return not errors
    # Commons answers each list in ~2 s: LIST_WORKERS lists in flight, request starts
    # still spaced by the per-host limiter in `_cached_json`
    with concurrent.futures.ThreadPoolExecutor(LIST_WORKERS) as pool:
        listed = list(pool.map(listing, range(len(sites))))
    unlisted = listed.count(False)  # sites never fully checked: rivals nobody scored
    if unlisted:
        say(f"[corridor] {unlisted} sites not listed (time budget or Commons errors)")
    jobs = [(site, item) for site in sites for item in site["refs"]]
    timings["ref_lists"] = round(time.time() - began - sum(timings.values()), 1)

    def fetch(job):
        _site, item = job
        if time.time() - began > budget_s * FETCH_SHARE:
            item["failed"] = item["skipped"] = True  # out of time: this site is incomplete
            return False
        try:
            _download(item["url"], item["path"])
            return True
        except Exception as exc:
            item["failed"] = True  # dropped below, in this thread: no concurrent list rewrites
            item["gone"] = getattr(exc, "code", None) in (404, 410)
            return False
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        downloaded = sum(pool.map(fetch, jobs))
    for site in sites:  # a photo that no longer exists: as if it was never listed
        site["refs"] = [ref for ref in site["refs"] if not ref.get("gone")]
    # none of a site's photos came: nobody compared it, and a look-alike there stays unseen
    cut = sum(1 for site, whole in zip(sites, listed) if whole and (
        any(ref.get("skipped") for ref in site["refs"])
        or site["refs"] and all(ref.get("failed") for ref in site["refs"])))
    if cut:
        say(f"[corridor] {cut} sites incomplete (time budget or failed downloads)")
        unlisted += cut
    for site in sites:
        site["refs"] = [ref for ref in site["refs"] if not ref.get("failed")]
    timings["downloads"] = round(time.time() - began - sum(timings.values()), 1)
    say(f"[corridor] {downloaded} references for {sum(1 for s in sites if s['refs'])} sites")

    refs = [ref for site in sites for ref in site["refs"]]
    rows = []
    with MatchSession(image) as session:
        if refs:
            reply = session.vpr([ref["path"] for ref in refs])
            if "error" in reply:
                return {"verdict": "NONE", "anchor": anchor, "error": reply["error"]}
            for ref, similarity in zip(refs, reply.get("similarities") or []):
                ref["vpr"] = similarity if similarity is not None else -1.0
        for site in sites:
            site["refs"].sort(key=lambda ref: -ref.get("vpr", -1.0))
            site["best_vpr"] = site["refs"][0].get("vpr", -1.0) if site["refs"] else None
        ranked = sorted((s for s in sites if s["refs"]), key=lambda s: -s["best_vpr"])
        timings["vpr"] = round(time.time() - began - sum(timings.values()), 1)
        for position, site in enumerate(ranked[:top_sites]):
            if time.time() - began > budget_s * VERIFY_SHARE:
                left = len(ranked[:top_sites]) - position
                say(f"[corridor] time budget: {left} ranked sites left unverified")
                unlisted += left  # unscored rivals: a FOUND can only be partial now
                break
            site["checks"] = [_check(ref, verify_pair(image, ref["path"], session=session,
                                                      diagnostics=False))
                              for ref in site["refs"][:refs_verify]]
        timings["verify"] = round(time.time() - began - sum(timings.values()), 1)
        # Deepen the leaders: a site with exactly one accepted reference gets more photos
        # (on a development photo the 7th-30th photos of the right halt held 5 more passes,
        # the first 6 one).
        leaders = [site for site in ranked[:top_sites]
                   if sum(check["same_place"] for check in site.get("checks") or []) == 1
                   ][:DEEPEN_SITES]
        if time.time() - began > budget_s * DEEPEN_SHARE:
            leaders = []  # no time left: a single acceptance stays a LEAD
        for site in leaders:
            index = sites.index(site)
            known = {ref["title"] for ref in site["refs"]}
            extra = [item for item in _gather(site, index, categories, refs_dir, DEEPEN_REFS,
                                              near_limit=DEEPEN_REFS, category_limit=DEEPEN_REFS,
                                              say=say)
                     if item["title"] not in known]
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                fetched = list(pool.map(_fetch_ok, extra))
            extra = [item for item, ok in zip(extra, fetched) if ok]
            site["refs"] += extra
            site["deepened"] = len(extra)
            for ref in site["refs"][refs_verify:][:DEEPEN_VERIFY]:
                if sum(check["same_place"] for check in site["checks"]) >= DEEPEN_ENOUGH:
                    break
                if time.time() - began > budget_s:  # hard stop: what passed so far stands
                    break
                site["checks"].append(_check(ref, verify_pair(
                    image, ref["path"], session=session, diagnostics=False)))
        if leaders:
            timings["deepen"] = round(time.time() - began - sum(timings.values()), 1)

    for site in ranked:
        checks = site.get("checks") or []
        accepted = [c for c in checks if c["same_place"]]
        rows.append({"site": site["tags"].get("name") or f"{site['type']}/{site['id']}",
                     "osm": f"{site['type']}/{site['id']}",
                     "wikidata": site["tags"].get("wikidata"),
                     "lat": site["lat"], "lon": site["lon"],
                     "km_from_anchor": site["distance_km"], "refs": len(site["refs"]),
                     "best_vpr": round(site["best_vpr"], 4),
                     "best_frac50": max((c["frac50"] for c in checks), default=None),
                     "accepted": len(accepted), "verified": len(checks),
                     "deepened": site.get("deepened", 0),
                     "checks": checks})
    verdict, winner, rivals = _verdict(rows, FRAC50_NEGATIVE_MAX, base_checks=refs_verify)
    matcher_errors = [check for row in rows for check in row["checks"]
                      if check.get("matcher_error")]
    partial = bool(matcher_errors or unlisted or area_errors) and verdict == "FOUND"
    if partial:
        # same rule as tilesolve's partial result: unscored rivals cannot rule anything out
        verdict = "LEAD"
    lead = winner if verdict == "LEAD" else None
    found = winner if verdict == "FOUND" else None
    try:  # licence and author of every photo the result reports, in one or two calls
        credits = attribution([check["title"] for row in rows[:max(top_sites, 12)]
                               for check in row["checks"]])
        for row in rows:
            for check in row["checks"]:
                check["license"], check["artist"] = credits.get(check["title"], (None, None))
    except Exception as exc:  # attribution is metadata: never lose the verdict over it
        say(f"[corridor] attribution: {exc}")
    timings["total"] = round(time.time() - began, 1)
    result = {
        "verdict": verdict, "clue": clue, "resolved": resolved, "anchors": anchors,
        "mode": mode, "kinds": list(kinds), "radius_km": None if pairs else radius_km,
        "site_source": site_source,
        **({"line_walk": walks} if walks else {}),
        **({"on_line_sites": on_line} if site_source != "area" else {}),
        **({"area_errors": area_errors} if area_errors else {}),
        "sites_found": len(sites),
        "sites_with_refs": len(ranked), "refs_downloaded": downloaded,
        "threshold": FRAC50_THRESHOLD,
        "found": _site_record(found),
        "candidate": _site_record(lead),
        "rivals": rivals,
        **({"unused_clues": [entry["clue"] for entry in resolved[2:]]}
           if pairs and len(resolved) > 2 else {}),
        **({"unlisted_sites": unlisted} if unlisted else {}),
        **({"incomplete": f"{unlisted} sites were never fully checked (time budget or "
                          f"Commons errors): a {verdict} does not rule them out"}
           if unlisted and not partial else {}),
        **({"partial": True,
            "error": (f"matcher failed on {len(matcher_errors)} reference(s) "
                      f"({matcher_errors[0]['reasons'][0]})" if matcher_errors else
                      f"{unlisted} sites were never fully checked (time budget or "
                      f"Commons errors)" if unlisted else
                      f"the area search failed or was cut short ({area_errors[0]}), so "
                      f"stops it did not list were never scored")
                     + f": rivals were not all scored, so {lead['site']} is a LEAD, not FOUND"}
           if partial else {}),
        "rows": rows[:top_sites], "table": _table(rows[:max(top_sites, 12)]),
        "timings": timings,
        "note": "FOUND needs >= 2 accepted references of one site while every other "
                "verified site more than 1 km away stays at noise level (no accepted "
                "reference, frac50 <= the negative maximum, diffuse matches included); "
                "accepted = frac50 >= 0.003 with near-certain matches "
                "(frac90 > 0) that do not lie mostly on a vehicle; "
                "reference images are Wikimedia Commons files "
                "(license/artist when Commons returns them)",
    }
    with open(os.path.join(out, "corridor.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1)
    return result


FUZZY_MIN = 5         # one-edit OCR slips only for single words this long
SAME_PLACE_KM = 1.0   # OSM often maps one halt twice (halt node + station/platform)
ELLIPSE = 1.25        # a site may lie on a path up to 25% longer than the straight line
ELLIPSE_PAD_KM = 3.0  # plus this, for stations next to the end towns
LINE_ELLIPSE = 1.5    # stops already on the line between the towns: a winding line may detour
LINE_KINDS = {"railway=halt", "railway=station"}  # kinds the railway line walk can list
MAX_PAIRS = 4         # town pairs searched when a sign town has equally good readings
DEEPEN_SITES = 2      # leaders (exactly one accepted reference) that get more photos
DEEPEN_REFS = 30      # photos fetched per leader
DEEPEN_VERIFY = 24    # extra verify pairs per leader at most
DEEPEN_ENOUGH = 3     # stop verifying a leader once this many references passed


def _gather(site, index, categories, refs_dir, limit, near_limit=6, category_limit=6,
            say=lambda _line: None, errors=None):
    """Reference photos of one site: its Commons category first (photos OF the site),
    then geotagged files within 300 m. Geotagged files over 0.6 km away are dropped.

    A failed listing is logged and appended to ``errors`` (when given), so the caller can
    count the site as unchecked instead of as a site with no photos."""
    candidates = []
    errors = [] if errors is None else errors
    qid = site["tags"].get("wikidata")
    if qid in categories:
        try:
            candidates += commons_category(categories[qid], limit=category_limit)
        except Exception as exc:  # one failing site must not stop the search
            errors.append(f"category: {exc}")
            say(f"[corridor] category of site {index}: {exc}")
    try:
        candidates += commons_near(site["lat"], site["lon"], limit=near_limit)
    except Exception as exc:
        errors.append(f"near: {exc}")
        say(f"[corridor] commons near site {index}: {exc}")
    items, seen = [], set()
    for item in candidates:
        if item["title"] in seen:
            continue
        seen.add(item["title"])
        if item.get("lat") is not None:  # geotagged far away: a photo of something else
            if haversine_km(site["lat"], site["lon"], item["lat"], item["lon"]) > 0.6:
                continue
            item["coord_source"] = "photo"
        else:
            item.update(lat=site["lat"], lon=site["lon"], coord_source="osm_site")
        # keyed by the URL: an index-only name would let a later corridor call (other clue,
        # kind or radius) reuse a file of a different site under this site's coordinates
        digest = hashlib.sha1(item["url"].encode()).hexdigest()[:12]
        item["path"] = os.path.join(refs_dir, f"{index:03d}_{digest}.jpg")
        items.append(item)
        if len(items) >= limit:
            break
    return items


def _fetch_ok(item):
    try:
        _download(item["url"], item["path"])
        return True
    except Exception:
        return False


def _check(ref, outcome):
    """One verify_pair outcome as a corridor check row."""
    from .clues.verify import verify_failed
    reasons = outcome.get("reasons") or []
    # a backend failure (worker stopped, unreadable file) also comes back as a noise-band
    # non-match: it must not pass for a rival "at noise level"
    return {"matcher_error": verify_failed(outcome), "ref": ref["path"], "title": ref["title"],
            "lat": ref["lat"], "lon": ref["lon"], "coord_source": ref["coord_source"],
            "license": ref.get("license"), "artist": ref.get("artist"),
            "vpr": round(ref.get("vpr", -1.0), 4),
            "frac50": round(outcome.get("frac50") or 0.0, 4),
            "frac90": round(outcome.get("frac90") or 0.0, 4),
            "band": outcome.get("band"),
            "frac50_fixed": (outcome.get("components") or {}).get("certainty_fraction_fixed"),
            "same_place": bool(outcome.get("same_place")),
            "reasons": reasons}


def _verdict(rows, noise_max, base_checks=4):
    """FOUND only when one site passes and no rival elsewhere shows any match.

    A site passes with 2 accepted references, or DEEPEN_ENOUGH when it was verified on
    more than ``base_checks`` references (deepened); one accepted reference is a LEAD.

    Same bar as `sites.verify_sites`: a look-alike shelter with one accepted reference, or
    a weak frac50 above the measured negative maximum, makes the answer AMBIGUOUS (a lead).
    """
    # a deepened site had many more tries than its rivals: it needs DEEPEN_ENOUGH passes
    passing = [row for row in rows
               if row["accepted"] >= (2 if row["verified"] <= base_checks else DEEPEN_ENOUGH)]
    leading = passing or [row for row in rows if row["accepted"] >= 1]
    if not leading:
        return "NONE", None, []
    winner = max(leading, key=lambda row: (row["accepted"], row["best_frac50"] or 0.0))
    rivals = []
    for row in rows:
        if row is winner or not row["verified"]:
            continue
        if haversine_km(winner["lat"], winner["lon"], row["lat"], row["lon"]) <= SAME_PLACE_KM:
            continue
        if row["accepted"] or (row["best_frac50"] or 0.0) > noise_max:
            rivals.append({"site": row["site"], "accepted": row["accepted"],
                           "best_frac50": row["best_frac50"],
                           "lat": row["lat"], "lon": row["lon"]})
    if rivals:
        return "AMBIGUOUS", None, rivals
    # one accepted reference and nothing elsewhere: a LEAD at that site, never a FOUND
    return ("FOUND" if passing else "LEAD"), winner, []


def _site_record(row):
    if row is None:
        return None
    return {"site": row["site"], "lat": row["lat"], "lon": row["lon"], "osm": row["osm"],
            "accepted": row["accepted"], "verified": row["verified"],
            "references": [check for check in row["checks"] if check["same_place"]]}


def _table(rows):
    # vf = accepted/verified with no marker: the verdict decides, and a `*` here was read
    # as the sites table's confirmation marker (in a development run)
    lines = [f"{'site':32s} {'km':>5s} {'refs':>4s} {'vpr':>7s} {'frac50':>7s}  vf  lat,lon",
             "-" * 86]
    for row in rows:
        frac = "-" if row["best_frac50"] is None else f"{row['best_frac50']:.4f}"
        lines.append(f"{row['site'][:32]:32s} {row['km_from_anchor']:5.1f} {row['refs']:4d} "
                     f"{row['best_vpr']:7.4f} {frac:>7s}  {row['accepted']}/{row['verified']}  "
                     f"{row['lat']:.5f},{row['lon']:.5f}")
    return "\n".join(lines)
