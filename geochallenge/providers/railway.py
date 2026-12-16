"""Railway lines from keyless OSM data: OpenRailwayMap station search and an Overpass walk
along the tracks through the towns named on a station sign.

`line_halts` answers "which halts lie on the railway between Zdumbal n. K. and Hafsov": each
town's station -> the rail ways at that station -> the route relations (route=tracks, railway
or train) holding those ways, shared by both towns -> stops within STOP_M of those relations'
ways, inside the search area. One Overpass query per call, cached by the shared client; it
can carry the caller's area search of the same stop kinds as well (``area``), so a corridor
pair costs one query instead of two.
"""
import hashlib
import json
import math
import os
import time

from ..util import (bearing_deg, cache_dir, haversine_km, http_bytes, with_params,
                    write_json_atomic)
from .overpass import KEEP_TAGS, _filter, around_union
from .photon import _fold

FACILITY_API = "https://api.openrailwaymap.org/v2/facility"  # experimental per its README
FACILITY_TIMEOUT = 8
FACILITY_TTL = 30 * 24 * 3600
STOP_TYPES = ("station", "halt", "stop")
RAIL = "^(rail|narrow_gauge|light_rail)$"
ROUTES = "^(tracks|railway|train)$"
TOWN_KM = 8.0      # a station named after the town lies this close to the town's point
TOWN_M = 3000      # no such station: every station/halt this close to the point seeds the walk
TRACK_M = 60       # rail ways this close to a seed station carry its lines
STOP_M = 80        # a stop this close to a line's ways is on that line
MAX_SEEDS = 6      # seed stations per town
WALK_BUDGET_S = 150.0
WALK_TIMEOUT = 120  # Overpass server timeout of the walk query
KEEP = KEEP_TAGS + ("railway", "public_transport", "railway:ref", "uic_ref")


# ---------------------------------------------------------------- OpenRailwayMap

def facility(query, limit=20, timeout=FACILITY_TIMEOUT):
    """Stations matching a name or code, from the keyless OpenRailwayMap API.

    ``query`` is searched as full text (accents optional). Each hit is a dict with
    osm_id, name, railway, lat, lon, ref, railway:ref, uic_ref, operator, wikidata.
    Returns [] on any failure (network, HTTP error, unexpected reply): the API is
    experimental and callers must work without it. Answers are cached 30 days; failures
    are not cached.
    """
    if not str(query or "").strip():
        return []
    url = with_params(FACILITY_API, q=str(query).strip(), limit=int(limit))
    path = os.path.join(cache_dir("railway", "facility"),
                        hashlib.sha1(url.encode("utf-8")).hexdigest() + ".json")
    data = None
    try:
        if time.time() - os.path.getmtime(path) < FACILITY_TTL:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
    except (OSError, ValueError):
        data = None
    if data is None:
        try:
            data = json.loads(http_bytes(url, timeout=timeout, retries=1).decode("utf-8"))
        except Exception:  # down, slow, HTTP error, HTML page: no answer
            return []
        if not isinstance(data, list):
            return []  # an error object ({"detail": ...}) is not an answer
        try:
            if not data:
                raise OSError("no match: not cached")  # an experimental API may miss once
            write_json_atomic(path, data)
        except OSError:
            pass  # caching is best effort
    if not isinstance(data, list):
        return []
    hits = []
    for item in data:
        if not isinstance(item, dict):
            continue
        lat, lon = item.get("latitude"), item.get("longitude")
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        hits.append({"osm_id": item.get("osm_id"), "name": item.get("name"),
                     "railway": item.get("railway"), "lat": lat, "lon": lon,
                     "ref": item.get("ref"), "railway:ref": item.get("railway:ref"),
                     "uic_ref": item.get("uic_ref"), "operator": item.get("operator"),
                     "wikidata": item.get("wikidata")})
    return hits


def town_stations(town, town_km=TOWN_KM, limit=MAX_SEEDS):
    """OpenRailwayMap stations of one town: named after it (same first word) and within
    ``town_km`` of its point, nearest first. [] without a name or when the API fails."""
    first = _fold(town.get("name"))[:1]
    if not first:
        return []
    hits = []
    for item in facility(town["name"]):
        words = _fold(item.get("name"))
        if item.get("railway") not in STOP_TYPES or words[:1] != first:
            continue
        distance = haversine_km(town["lat"], town["lon"], item["lat"], item["lon"])
        if distance <= town_km:
            hits.append(dict(item, distance_km=round(distance, 3)))
    hits.sort(key=lambda hit: hit["distance_km"])
    return hits[:limit]


# ---------------------------------------------------------------- the line walk

def _bbox(towns, radius_km, ellipse, pad_km):
    """(south, west, north, east) around the search area: the ellipse with the two towns as
    foci (its semi-major axis from the midpoint), or the circle around one town."""
    if len(towns) == 2:
        a, b = towns
        lat, lon = (a["lat"] + b["lat"]) / 2, (a["lon"] + b["lon"]) / 2
        half = (haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * ellipse + pad_km) / 2
    else:
        lat, lon, half = towns[0]["lat"], towns[0]["lon"], radius_km
    dlat = half / 111.195
    dlon = half / (111.195 * max(0.05, math.cos(math.radians(lat))))
    return (round(lat - dlat, 5), round(lon - dlon, 5), round(lat + dlat, 5),
            round(lon + dlon, 5))


def walk_ql(towns, seeds, bbox, kinds, timeout=WALK_TIMEOUT, area=None):
    """The Overpass QL of one walk. ``seeds``: per town, station points (may be empty: then
    every station/halt within TOWN_M of the town's point seeds it).

    ``area`` (lat, lon, radius_m): the caller's `overpass.around` search of ``kinds`` rides
    along as a third output set, after an `out count` row that marks where it starts (the
    sets overlap and Overpass JSON does not label them)."""
    rows = [f"[out:json][timeout:{int(timeout)}];"]
    for index, (town, points) in enumerate(zip(towns, seeds)):
        if points:
            ways = "".join(f'way[railway~"{RAIL}"](around:{TRACK_M},{p["lat"]:.7f},'
                           f'{p["lon"]:.7f});' for p in points)
            rows.append(f"({ways})->.w{index};")
        else:
            rows.append(f'nwr[railway~"^(station|halt)$"](around:{TOWN_M},'
                        f'{town["lat"]:.7f},{town["lon"]:.7f})->.s{index};')
            rows.append(f'way[railway~"{RAIL}"](around.s{index}:{TRACK_M})->.w{index};')
        rows.append(f'rel(bw.w{index})[route~"{ROUTES}"]->.r{index};')
    rows.append("rel.r0.r1->.lines;" if len(towns) == 2 else "rel.r0->.lines;")
    box = "(%.5f,%.5f,%.5f,%.5f)" % bbox
    rows.append(f'way(r.lines)[railway~"{RAIL}"]{box}->.track;')
    stops = "".join(f"{_filter(kind)}{box}(around.track:{STOP_M});" for kind in kinds)
    rows.append(f"({stops})->.stops;")
    rows.append(".lines out tags;")
    rows.append(".stops out center tags;")
    if area is not None:
        lat, lon, radius_m = area
        rows.append(f"{around_union(lat, lon, kinds, int(radius_m))}->.zone;")
        rows.append(".zone out count;")
        rows.append(".zone out center tags;")
    return "\n".join(rows)


def _split_area(items):
    """(walk items, area items) of a reply to a walk_ql with ``area``; None without the
    `count` row that starts the area set (no OSM element has that type). The area items are
    None when the row's total does not match them: that list is unknown, the walk stands."""
    for index, item in enumerate(items):
        if isinstance(item, dict) and item.get("type") == "count":
            rest = items[index + 1:]
            try:
                total = int((item.get("tags") or {}).get("total"))
            except (TypeError, ValueError):
                total = None
            return items[:index], (rest if total == len(rest) else None)
    return None


def line_halts(towns, radius_km=45.0, kinds=("railway=halt", "railway=station"),
               ellipse=1.5, pad_km=3.0, budget_s=WALK_BUDGET_S, area=None):
    """Railway stops on the lines through one town, or on the lines shared by two towns.

    ``towns``: one or two dicts with lat, lon and an optional name (the sign towns; a
    --lat/--lon anchor has no name and is seeded from OSM stations near the point).
    Two towns: stops of ``kinds`` on route relations holding track at both towns' stations,
    inside the ellipse with the towns as foci (path <= span * ellipse + pad_km). One town:
    stops on every route relation through its station(s) within ``radius_km``.

    Returns {"elements": [...], "count", "lines", "seeds", "seconds", "cached",
    "endpoint"}; elements have the shape of `overpass.around` (type, id, lat, lon,
    distance_km from the first town, bearing, tags), nearest first. On failure or when
    there is nothing to walk, "error" says why and elements is empty. Never raises.

    ``area`` (lat, lon, radius_m): the same query also lists every stop of ``kinds`` within
    radius_m of that point, returned under "area" in `overpass.around`'s shape (distances
    from that point) whenever the reply was complete, also when the walk itself found no
    line or no stop. No "area" key (failure, cut-short reply, count mismatch): the caller
    searches the area itself.
    """
    from . import overpass
    started = time.time()
    towns = [dict(town) for town in (towns or [])][:2]
    if not towns or any(town.get("lat") is None or town.get("lon") is None for town in towns):
        return {"elements": [], "count": 0, "error": "line walk needs one or two towns"}
    kinds = [kind for kind in (kinds or ()) if kind]
    seeds, seed_record = [], []
    for town in towns:
        points = town_stations(town)
        seeds.append(points)
        record = {"town": town.get("name"), "source": "openrailwaymap" if points else "osm_near"}
        record.update({"stations": [p["name"] for p in points]} if points else
                      {"radius_m": TOWN_M})  # osm_near: stations near the point, in the query
        seed_record.append(record)
    bbox = _bbox(towns, radius_km, ellipse, pad_km)
    ql = walk_ql(towns, seeds, bbox, kinds, area=area)  # fixed text: a rerun hits the cache
    result = {"elements": [], "count": 0, "lines": [], "seeds": seed_record, "bbox": bbox}
    try:  # the cache answers first; budget_s bounds the network tries only
        data = overpass.query(ql, timeout=WALK_TIMEOUT + 15, budget_s=budget_s)
    except Exception as exc:
        return dict(result, seconds=round(time.time() - started, 1),
                    error=f"overpass: {exc}")
    result.update(seconds=round(time.time() - started, 1),
                  cached=overpass._LAST.get("cached"), endpoint=overpass._LAST.get("endpoint"))
    remark = overpass.runtime_error(data)
    if remark:
        return dict(result, error=f"overpass: {remark}")
    items = list(data.get("elements") or []) if isinstance(data, dict) else []
    if area is not None:
        split = _split_area(items)
        if split is None:  # the sets cannot be told apart: neither list is used
            return dict(result, error="overpass: the reply has no area marker (out count)")
        items, zone = split
        if zone is not None:
            result["area"] = overpass.around_result(zone, area[0], area[1])
    lines, stops = [], []
    for item in items:
        tags = item.get("tags") or {}
        if item.get("type") == "relation" and tags.get("route"):
            lines.append({"id": item.get("id"), "route": tags.get("route"),
                          "ref": tags.get("ref"), "name": tags.get("name")})
        else:
            stops.append(item)
    result["lines"] = lines
    names = " and ".join(str(town.get("name") or "the point") for town in towns)
    if not lines:
        shared = "shared by " if len(towns) == 2 else "through the stations of "
        return dict(result, error=f"no route relation {shared}{names}")
    first = towns[0]
    span = (haversine_km(first["lat"], first["lon"], towns[1]["lat"], towns[1]["lon"])
            if len(towns) == 2 else None)
    elements, seen = [], set()
    for item in stops:
        center = item.get("center") or {}
        lat, lon = item.get("lat", center.get("lat")), item.get("lon", center.get("lon"))
        key = (item.get("type"), item.get("id"))
        if lat is None or lon is None or key in seen:
            continue
        distance = haversine_km(first["lat"], first["lon"], lat, lon)
        if span is not None:
            other = towns[1]
            if distance + haversine_km(lat, lon, other["lat"], other["lon"]) > \
                    span * ellipse + pad_km:
                continue
        elif distance > radius_km:
            continue
        seen.add(key)
        elements.append({"type": item.get("type"), "id": item.get("id"), "lat": lat, "lon": lon,
                         "distance_km": round(distance, 3),
                         "bearing": round(bearing_deg(first["lat"], first["lon"], lat, lon), 1),
                         "tags": {k: v for k, v in (item.get("tags") or {}).items()
                                  if k in KEEP}})
    elements.sort(key=lambda element: element["distance_km"])
    result.update(elements=elements, count=len(elements))
    if not elements:
        result["error"] = f"no stop on the {len(lines)} line(s) of {names} in the search area"
    return result
