"""Photon (komoot) forward search: a typo-tolerant OpenStreetMap geocoder, no key needed.

A fallback for names read by OCR: Photon finds "Chrupavník" for "Chrupamik" and small
halts, streets and POIs that GeoNames and Nominatim's exact search miss. Requests go
through the project's polite HTTP (one request per second per host) and the geocode
cache; a failure returns [] and is never cached.

A hit is ``fuzzy`` when the returned name differs from the query beyond case, diacritics
and punctuation: Photon corrected or completed the text, so the hit is a lead to check,
not a match of what was read.
"""
import json
import re
import unicodedata
import urllib.parse

API = "https://photon.komoot.io/api/"
OSM_TYPES = {"N": "node", "W": "way", "R": "relation"}


def _fold(text):
    """Lower-case ASCII words: 'Žďumbál n.K.' -> ['zdumbal', 'n', 'k']."""
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z0-9]+", text)


def is_fuzzy(query, name):
    """True when ``name`` differs from ``query`` beyond case, diacritics and punctuation.

    'HAFSOV' -> 'Hafšov' is not fuzzy; 'Chrupamik' -> 'Chrupavník', 'Zdumbal n K' ->
    'Žďumbál' and 'Bekedice nadrazi' -> 'Bekědice' are (a dropped word can be another
    place).
    """
    folded = "".join(_fold(name))
    return not folded or folded != "".join(_fold(query))


def _label(props, name):
    parts = []
    for part in (name, props.get("city"), props.get("county"), props.get("state"),
                 props.get("country")):
        if part and part not in parts:
            parts.append(part)
    return ", ".join(parts)


def _hits(query, data):
    hits, seen = [], set()
    for feature in (data or {}).get("features") or []:
        props = feature.get("properties") or {}
        try:
            lon, lat = (float(value) for value in feature["geometry"]["coordinates"][:2])
        except (KeyError, TypeError, ValueError):
            continue
        name = props.get("name") or " ".join(
            str(part) for part in (props.get("street"), props.get("housenumber")) if part)
        osm = (props.get("osm_type"), props.get("osm_id"))
        if not name or (osm[1] is not None and osm in seen):
            continue  # Photon can list one OSM object twice (seen live: a cadastral area)
        seen.add(osm)
        hits.append({"query": query, "lat": lat, "lon": lon, "label": _label(props, name),
                     "name": name, "source": "photon",
                     "type": props.get("osm_value"), "class": props.get("osm_key"),
                     "osm_type": OSM_TYPES.get(props.get("osm_type"), props.get("osm_type")),
                     "osm_id": props.get("osm_id"),
                     "country": (props.get("countrycode") or "").upper() or None,
                     "fuzzy": is_fuzzy(query, name)})
    return hits


def search(text, lat=None, lon=None, limit=5, cache=None):
    """Photon hits for ``text`` in the project's geocoder hit shape ([] on any failure).

    ``lat``/``lon`` bias the ranking toward a point. Each hit: query, lat, lon, label,
    name, source="photon", type (osm_value), class (osm_key), osm_type, osm_id, country
    (ISO alpha-2), fuzzy.
    """
    from .. import sites, util  # module lookup at call time: tests patch util.polite_json
    text = (text or "").strip()
    if not text:
        return []
    # no lang: names come back as signs write them ("Praha"); lang=en gave "Prague",
    # which made a correctly read local name look fuzzy
    params = [("q", text), ("limit", int(limit))]
    if lat is not None and lon is not None:
        params += [("lat", round(float(lat), 4)), ("lon", round(float(lon), 4))]
    cache = cache or sites.GeocodeCache()
    key = "photon:" + json.dumps(params, ensure_ascii=False)  # bias and limit included
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        data = util.polite_json(API + "?" + urllib.parse.urlencode(params),
                                timeout=20, tries=2)
    except Exception:  # network, HTTP 4xx/5xx, bad JSON: not an answer, not cached
        return util.no_answer("Photon")
    if not isinstance(data, dict) or "features" not in data:
        return util.no_answer("Photon")  # an error object is not an answer either
    try:
        hits = _hits(text, data)
    except (AttributeError, TypeError, KeyError, ValueError):  # malformed GeoJSON
        return []
    cache.put(key, hits)
    return hits
