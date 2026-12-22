"""Keyless Google Street View via the Maps photometa endpoints (no API key).

The public web viewer asks Google Maps for panorama metadata, coverage tiles
and image tiles; all answer plain anonymous requests. ``find`` locates the
nearest panorama, ``thumb`` downloads one view at an absolute compass heading
and ``coverage_panos`` enumerates every panorama id in a bbox from coverage
tiles (with their neighbour links).
"""
import json
import math
import os
import re

from ..util import cache_dir, http_bytes_keepalive, http_request

PHOTOMETA = "https://www.google.com/maps/photometa/si/v1"
COVERAGE = ("https://www.google.com/maps/photometa/ac/v1?pb="
            "!1m1!1smaps_sv.tactile!6m3!1i{x}!2i{y}!3i{zoom}!8b1")
THUMBNAIL = "https://streetviewpixels-pa.googleapis.com/v1/thumbnail"

_TAIL = (
    "!4m61!1e1!1e2!1e3!1e4!1e5!1e6!1e8!1e12!1e17!2m1!1e1!4m1!1i48!5m1!1e1!5m1!1e2!6m1!1e1!6m1!1e2"
    "!9m36!1m3!1e2!2b1!3e2!1m3!1e2!2b0!3e3!1m3!1e3!2b1!3e2!1m3!1e3!2b0!3e3!1m3!1e8!2b0!3e3!1m3!1e1!2b0!3e3"
    "!1m3!1e4!2b0!3e3!1m3!1e10!2b1!3e2!1m3!1e10!2b0!3e3!11m2!3m1!4b1"
)


def _clean_labels(labels):
    """Street labels without the copyright boilerplate."""
    return [label for label in labels or []
            if "copyright" not in str(label).lower()]


def find(lat, lon, radius=50, timeout=30):
    """Nearest Street View panorama around a point.

    Returns ``panoid``/``lat``/``lon``/``dates``/``labels``; on HTTP failure
    returns ``{"error": ...}`` instead of raising.
    """
    pb = (f"!1m4!1smaps_sv.tactile!11m2!2m1!1b1!2m4!1m2!3d{lat}!4d{lon}!2d{radius}"
          "!3m17!1m2!1m1!1e2!2m2!1sen!2sus!9m1!1e2!11m8!1m3!1e2!2b1!3e2!1m3!1e3!2b1!3e2" + _TAIL)
    url = PHOTOMETA + "?authuser=0&hl=en&gl=us&pb=" + pb
    try:
        raw = http_request(url, timeout=timeout, retries=2)
    except Exception as exc:  # network errors vary by platform
        return {"error": str(exc)}
    pid = re.search(r'\[2,"([A-Za-z0-9_-]{22})"\]', raw)
    pos = re.search(r'\[\[null,null,(-?\d+\.\d+),(-?\d+\.\d+)\]', raw)
    dates = re.findall(r'\[(20\d\d),(\d{1,2})\]', raw)
    street = re.findall(r'\[\["([^"\]]{3,60})","(?:en|es)"\]', raw)
    panoid = pid.group(1) if pid else None
    return {"found": bool(panoid), "panoid": panoid,
            "lat": float(pos.group(1)) if pos else None,
            "lon": float(pos.group(2)) if pos else None,
            "dates": sorted(set(dates))[-3:], "labels": _clean_labels(street)[:4]}


def _num(value):
    """Format a coordinate/angle compactly: 75.0 -> '75', 33.3 -> '33.3'."""
    return f"{value:g}" if isinstance(value, float) else str(value)


def thumb(panoid, yaw, out, pitch=0, fov=80, w=1200, h=800, timeout=30):
    """Download one view of a panorama to ``out``; ``yaw`` is a compass heading."""
    url = (THUMBNAIL + f"?panoid={panoid}&cb_client=maps_sv.tactile&w={w}&h={h}"
           f"&yaw={_num(yaw)}&pitch={_num(pitch)}&thumbfov={_num(fov)}")
    try:
        data = http_bytes_keepalive(url, timeout=timeout)
    except Exception as exc:
        return {"error": str(exc), "path": out}
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    partial = f"{out}.{os.getpid()}.part"  # a killed run never leaves half a view under ``out``
    with open(partial, "wb") as handle:
        handle.write(data)
    os.replace(partial, out)
    return {"path": out, "bytes": len(data), "panoid": panoid, "yaw": yaw,
            "fov": fov, "width": w, "height": h}


def tile_xy(lat, lon, zoom=17):
    """Slippy-map (XYZ) tile coordinates for a point; the map ends at 85 degrees north and
    south: a point beyond its edge gets the nearest tile (a pole's would be countless)."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def coverage_tile(tile_x, tile_y, zoom=17):
    """Panoramas in one coverage tile: [{panoid, lat, lon, links}], cached on disk."""
    path = os.path.join(cache_dir("coverage"), f"{zoom}_{tile_x}_{tile_y}.json")
    if os.path.exists(path):
        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError:
            pass
    # Keep-alive per thread: a box needs 2,000-3,000 tiles, and a new TLS handshake per tile
    # made coverage take 55-108 s per solve box.
    raw = http_bytes_keepalive(COVERAGE.format(x=tile_x, y=tile_y, zoom=zoom),
                               timeout=30, retries=2).decode("utf-8", "replace")
    if raw.startswith(")]}'"):
        raw = raw[4:]
    data = json.loads(raw)
    panos = []
    if len(data) > 1 and data[1] and len(data[1]) > 1:
        for raw_pano in data[1][1]:
            try:
                if raw_pano[0][0] == 1:  # non-official marker
                    continue
                panos.append({"panoid": raw_pano[0][0][1],
                              "lat": raw_pano[0][2][0][2],
                              "lon": raw_pano[0][2][0][3],
                              "links": raw_pano[1]})
            except (IndexError, KeyError, TypeError):
                continue
    with open(path, "w") as handle:
        json.dump(panos, handle)
    return panos


def find_official(lat, lon, radius=50, timeout=30):
    """Nearest official (type 2) Street View panorama around a point, or panoid None.

    find() returns the nearest panorama of any kind, so a user photosphere nearer than the
    official coverage hides it (2026-12-11: a photosphere at a point with official
    panoramas all round). This asks SingleImageSearch for type 2 only."""
    from .photospheres import _body, _post
    body = _body(lat, lon, radius)
    body[2][10] = [[[2, True, 2]]]
    try:
        data = _post(body, timeout=timeout)
    except Exception as exc:  # network errors vary by platform
        return {"error": str(exc)}
    try:
        kind, panoid = data[1][1]
        position = data[1][5][0][1][0]
        if kind != 2:
            raise ValueError(kind)
    except (IndexError, KeyError, TypeError, ValueError):
        return {"found": False, "panoid": None, "lat": None, "lon": None}
    date = None
    try:
        date = "-".join(str(value) for value in data[1][6][7])
    except (IndexError, TypeError):
        pass
    return {"found": True, "panoid": panoid, "lat": position[2], "lon": position[3],
            "date": date, "neighbours": _neighbours(data, panoid), "older": _older(data)}


def _older(data):
    """The older captures of the panorama's spot the reply lists under [8] (index into its
    links, [year, month]). Two benchmark photos (2026-12-12): an older capture at the place
    scored 0.038 and 0.058 where the current one scored 0.0027 and 0.011."""
    try:
        links, entries = data[1][5][0][3][0], data[1][5][0][8] or []
    except (IndexError, KeyError, TypeError):
        return []
    out = []
    for entry in entries:
        try:
            (kind, other), position = links[entry[0]][0], links[entry[0]][2][0]
            if kind == 2:
                out.append({"panoid": other, "lat": position[2], "lon": position[3],
                            "date": "-".join(str(value) for value in entry[1])})
        except (IndexError, KeyError, TypeError, ValueError):
            continue
    return out


def _reach_m(south, west, north, east):
    """Metres from a box's centre to its farthest corner, with a little slack."""
    middle = math.radians((south + north) / 2)
    half_y = (north - south) / 2 * 111320.0
    half_x = (east - west) / 2 * 111320.0 * math.cos(middle)
    return math.hypot(half_x, half_y) * 1.05


def tile_has_coverage(bbox):
    """True when an official panorama lies in the bbox, False when none does, None when a
    lookup failed. One lookup from the centre reaches the corners (a lookup's radius works
    out to at least 20 km, 2026-12-12); when the panorama it finds lies outside, the four
    quarters are asked, as it is about the nearest, not certainly inside. A sea tile costs
    one lookup, not the ~1900 index tiles of coverage_panos."""
    south, west, north, east = (float(value) for value in bbox)

    def inside(reply):
        return (reply.get("panoid") and reply.get("lat") is not None
                and south <= reply["lat"] <= north and west <= reply["lon"] <= east)
    reply = find_official((south + north) / 2, (west + east) / 2,
                          radius=_reach_m(south, west, north, east))
    if reply.get("error"):
        return None
    if not reply.get("panoid"):
        return False
    if inside(reply):
        return True
    unknown = False
    mid_lat, mid_lon = (south + north) / 2, (west + east) / 2
    for quarter in ((south, west, mid_lat, mid_lon), (south, mid_lon, mid_lat, east),
                    (mid_lat, west, north, mid_lon), (mid_lat, mid_lon, north, east)):
        reply = find_official((quarter[0] + quarter[2]) / 2, (quarter[1] + quarter[3]) / 2,
                              radius=_reach_m(*quarter))
        if reply.get("error"):
            unknown = True
        elif inside(reply):
            return True
    return None if unknown else False


def _neighbours(data, panoid):
    """The official panoramas a lookup reply links to (16-32 m apart on a road); a benchmark
    photo (2026-12-12): the one 16 m from the place came only this way."""
    try:
        links = data[1][5][0][3][0]
    except (IndexError, KeyError, TypeError):
        return []
    older = set()  # [[link index, [year, month], ...], ...]: older captures of this spot
    try:  # (a live reply, 2026-12-12: its 2022 and 2017 captures 8-11 m off)
        older = {entry[0] for entry in data[1][5][0][8] or [] if isinstance(entry, list)}
    except (IndexError, KeyError, TypeError):
        pass
    out = []
    for index, link in enumerate(links or []):
        try:
            (kind, other), position = link[0], link[2][0]
            if kind == 2 and other != panoid and index not in older:
                out.append({"panoid": other, "lat": position[2], "lon": position[3]})
        except (IndexError, KeyError, TypeError, ValueError):
            continue
    return out


# The tactile tile index lists no panorama in some covered places: on 2026-12-11 every
# coverage tile around one island's 2014 panoramas came back empty while a point lookup
# returned the panorama. Such tiles are searched point by point with find_official().
SEARCH_SPACING_M = 400.0
SEARCH_WORKERS = 8
SEARCH_PROBE_M = 3000.0


def _grid(south, west, north, east, spacing_m):
    """Cell centres of a grid with ``spacing_m`` cells over the bbox."""
    middle = math.radians((south + north) / 2)
    dlat = spacing_m / 111320.0
    dlon = spacing_m / (111320.0 * max(0.01, math.cos(middle)))
    rows = max(1, math.ceil((north - south) / dlat))
    cols = max(1, math.ceil((east - west) / dlon))
    return [(south + (north - south) * (i + 0.5) / rows, west + (east - west) * (j + 0.5) / cols)
            for i in range(rows) for j in range(cols)]


def search_panos(bbox, spacing_m=SEARCH_SPACING_M, workers=SEARCH_WORKERS):
    """Official panoramas found by find_official() at every grid point (cached on disk).

    One panorama per point (the nearest within ~0.75 x spacing), so the result is a sample
    at about ``spacing_m``, not every panorama like the tile index."""
    from concurrent.futures import ThreadPoolExecutor
    south, west, north, east = (float(value) for value in bbox)
    key = "_".join(f"{value:.5f}" for value in (south, west, north, east))
    path = os.path.join(cache_dir("pano_search"), f"{key}_{spacing_m:g}_links.json")
    if os.path.exists(path):
        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError:
            pass
    points = _grid(south, west, north, east, spacing_m)
    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(
            lambda point: find_official(point[0], point[1], spacing_m * 0.75), points))
    seen = {}
    for reply in replies:
        for pano in ([reply] if reply.get("panoid") else []) + list(reply.get("neighbours") or []):
            if (pano.get("lat") is not None
                    and south <= pano["lat"] <= north and west <= pano["lon"] <= east):
                seen.setdefault(pano["panoid"], {"panoid": pano["panoid"], "lat": pano["lat"],
                                                 "lon": pano["lon"], "source": "search"})
    panos = list(seen.values())
    if sum(1 for reply in replies if reply.get("error")) <= len(points) // 10:
        with open(path, "w") as handle:  # a run of network errors is not "no coverage"
            json.dump(panos, handle)
    return panos


def coverage_panos(bbox, zoom=17, workers=16, half=False):
    """Every panorama in a bbox (S,W,N,E or 'S,W,N,E'), de-duplicated by panoid.

    With ``half`` (a scan's sample, thinned to hundreds of metres anyway) only the map tiles
    of one checkerboard colour are listed: a road crosses tiles edge to edge, so it still
    shows up, for half the requests. An examiner A/B (2026-12-17, 15 scanned truth tiles
    against their strongest rival) found no loss; an empty half lists the other half.
    When the tile index lists none, a 3 x 3 probe (find_official) checks for coverage the index
    misses; if it finds some, the bbox is searched point by point (``source: search``)."""
    from concurrent.futures import ThreadPoolExecutor
    if isinstance(bbox, str):
        bbox = [float(value) for value in bbox.split(",")]
    south, west, north, east = bbox
    x0, y0 = tile_xy(north, west, zoom)
    x1, y1 = tile_xy(south, east, zoom)
    tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    rounds = ([[tile for tile in tiles if (tile[0] + tile[1]) % 2 == parity]
               for parity in (0, 1)] if half else [tiles])
    seen = {}
    with ThreadPoolExecutor(workers) as pool:
        for batch in rounds:
            for panos in pool.map(lambda tile: coverage_tile(tile[0], tile[1], zoom), batch):
                for pano in panos:
                    if not (south <= pano["lat"] <= north and west <= pano["lon"] <= east):
                        continue
                    seen.setdefault(pano["panoid"], pano)
            if seen:
                break
    if seen:
        return list(seen.values())
    side_m = 111320.0 * max(north - south,
                            (east - west) * math.cos(math.radians((south + north) / 2)))
    radius = min(SEARCH_PROBE_M, side_m / 3 * 0.75)
    probes = [(south + (north - south) * (2 * i + 1) / 6, west + (east - west) * (2 * j + 1) / 6)
              for i in range(3) for j in range(3)]
    for lat, lon in probes:
        reply = find_official(lat, lon, radius)
        if (reply.get("panoid") and reply.get("lat") is not None
                and south <= reply["lat"] <= north and west <= reply["lon"] <= east):
            return search_panos((south, west, north, east))
    return []
