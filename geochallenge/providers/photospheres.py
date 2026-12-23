"""Google user photospheres (type-10 panos): find, download equirect, cut views.

Keyless internal endpoints (see docs/PHOTOSPHERE_RECIPE.md): the SingleImageSearch
RPC for metadata, and lh3.ggpht.com/jsapi2 for the full equirectangular image.
Route on the response type field (10 = user-contributed), never on id length.
"""
import json
import math
import os
import statistics
import time

from ..util import cache_dir, http_bytes

RPC = ("https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1."
       "MapsJsInternalService/SingleImageSearch")
UA = "Mozilla/5.0"
PANOS = "https://lh3.ggpht.com/jsapi2/a/b/c/w{width}-h{height}/{panoid}"
MAX_WIDTH = 4096  # a 512 px view of 70 degrees needs ~2.6k px of the 360
# checked against a photo: the search stays near the lead (1000 m is ~185 lookups), 40
# spheres are downloaded, nearest first (~2 s each; a town photo's two matches 200 m from
# its lead ranked 27th and 29th by distance; see nearest()) and the best views of the 3
# best-scoring spheres are verified
RADIUS_MAX_M = 1000.0
SPHERES_MAX = 40
VERIFY_MAX = 3
FAILS_MAX = 5  # lookups failing in a row: a blocked or unreachable endpoint, left alone
# a lookup answers with ONE sphere, the nearest: in a city centre the 150 m grid misses
# most. A rooftop photo (2026-12-18), searched from the building it was taken on: the 150 m
# grid found 37 spheres within 500 m, neither of the two that matched; with this ring, 62
# and both. From places its titles named 126 m and 254 m away, what turns up is luck of the
# grid: neither of them, then a third matching sphere 66 m from the spot. ~50 more lookups
INNER_RADIUS_M = 100.0
INNER_SPACING_M = 25.0
LOOKUP_M = 120.0  # how far around its point one lookup searches


def grid(radius_m, spacing_m):
    """Lookup offsets (north, east) in metres, nearest first: a ``spacing_m`` grid to
    ``radius_m`` and an INNER_SPACING_M one to INNER_RADIUS_M."""
    points = set()
    for step, reach in ((spacing_m, radius_m), (INNER_SPACING_M, min(INNER_RADIUS_M, radius_m))):
        rings = int(reach / step)
        points |= {(i * step, j * step) for i in range(-rings, rings + 1)
                   for j in range(-rings, rings + 1) if math.hypot(i * step, j * step) <= reach}
    return sorted(points, key=lambda point: math.hypot(*point))


def metres(row, lat, lon):
    """Ground distance from (lat, lon) to a sphere row, flat-earth (spheres are near)."""
    return math.hypot((row["lat"] - lat) * 111320.0,
                      (row["lon"] - lon) * 111320.0 * math.cos(math.radians(lat)))


def nearest(rows, lat, lon):
    """The SPHERES_MAX spheres to check, nearest first: half the slots for spheres beyond
    INNER_RADIUS_M, where the inner ring finds dozens in a city centre (nearest first
    alone, a 500 m search checked nothing beyond ~150 m); slots they leave go inside."""
    rows = sorted(rows, key=lambda row: metres(row, lat, lon))
    outer = [row for row in rows if metres(row, lat, lon) > INNER_RADIUS_M]
    inner = [row for row in rows if metres(row, lat, lon) <= INNER_RADIUS_M]
    outer = outer[:SPHERES_MAX - min(len(inner), SPHERES_MAX // 2)]
    kept = inner[:SPHERES_MAX - len(outer)] + outer
    return sorted(kept, key=lambda row: metres(row, lat, lon))


def _body(lat, lon, radius):
    return [["apiv3", None, None, None, "US"], [[None, None, lat, lon], float(radius)],
            [None, ["en", "US"], None, None, None, None, None, None, [2], None, [[[10, True, 2]]]],
            [[1, 2, 3, 4, 6, 8, 12], None, None, None, [], []]]


def _post(body, timeout=30):
    """One SingleImageSearch POST (no retry: the caller scans on to the next point)."""
    return json.loads(http_bytes(RPC, data=json.dumps(body).encode(), timeout=timeout,
                                 retries=1, backoff=0,
                                 headers={"content-type": "application/json+protobuf",
                                          "User-Agent": UA}))


def parse_pano(data):
    """User pano metadata from a SingleImageSearch reply, or None."""
    try:
        if not isinstance(data, list) or len(data) < 2 or data[0][0] != 0:
            return None
        kind, panoid = data[1][1]
        if kind != 10:  # 10 = user-contributed; route on type, not id length
            return None
        sizes = data[1][2][3][0]
        height, width = sizes[min(3, len(sizes) - 1)][0]
        position = data[1][5][0][1][0]
        angles = None
        if len(data[1][5][0][1]) > 2:
            angles = data[1][5][0][1][2]
        date = None
        try:
            date = "-".join(str(v) for v in data[1][6][7])
        except (IndexError, TypeError):
            pass
        return {"id": panoid, "type": kind, "size": [width, height],
                "lat": position[2], "lon": position[3],
                "heading": angles[0] if angles else None,
                "pitch": angles[1] if angles and len(angles) > 1 else None,
                "roll": angles[2] if angles and len(angles) > 2 else None,
                "date": date}
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def find(lat, lon, radius_m=500, spacing_m=150.0):
    """``(spheres, failed)``: the nearest user pano around every grid point, nearest
    first, and how many lookups got no answer. Politely paced; FAILS_MAX failures in a
    row stop the search (the lookups never sent count as failed). A search with failures
    is no answer to reuse: it is kept under another name, read only by cached_pano."""
    folder = cache_dir("photospheres")
    cache_path = os.path.join(folder, f"grid_{lat:.4f}_{lon:.4f}_{radius_m:g}_{spacing_m:g}"
                                      f"_in{INNER_RADIUS_M:g}_{INNER_SPACING_M:g}.json")

    def reachable(rows):
        """Without the few spheres recorded up to 29 km from the lookup that found them (7 of
        978 saved ones): a pass is filed at the recorded position."""
        return [row for row in rows if metres(row, lat, lon) <= radius_m + LOOKUP_M]
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return reachable(json.load(handle)), 0
    panos, failed = {}, 0
    per_lat = 111320.0
    per_lon = 111320.0 * math.cos(math.radians(lat))
    offsets = grid(radius_m, spacing_m)
    in_a_row = 0
    for calls, (north, east) in enumerate(offsets, 1):
        try:
            parsed = parse_pano(_post(_body(lat + north / per_lat, lon + east / per_lon, LOOKUP_M)))
            in_a_row = 0
        except Exception:  # a failed lookup: counted, the scan goes on unless blocked
            parsed, failed, in_a_row = None, failed + 1, in_a_row + 1
            if in_a_row >= FAILS_MAX:
                failed += len(offsets) - calls
                break
        if calls % 5 == 0:
            time.sleep(0.2)  # <= 5 requests per second
        if parsed and parsed["id"] not in panos:
            panos[parsed["id"]] = parsed
    rows = sorted(panos.values(), key=lambda row: metres(row, lat, lon))
    path = cache_path[:-len(".json")] + "_partial.json" if failed else cache_path
    with open(path + ".part", "w") as handle:  # cached_pano reads every grid file
        json.dump(rows, handle, indent=1)
    os.replace(path + ".part", path)
    return reachable(rows), failed


def check(image, panos, matcher=None, verifier=None):
    """The query photo against the views of ``panos`` (each with ``views``, cut_views
    rows): {rows, leads, errors}. A row is a sphere with its best view; the best views of
    the VERIFY_MAX best spheres above noise go to verify_pair (a view refused for a vehicle
    hands over to the sphere's next one), and a pass is a lead at the sphere's recorded
    position. ``matcher(query, paths)`` gives match rows (or an error dict),
    ``verifier(query, path)`` a verify_pair outcome; the defaults share one MatchSession."""
    from ..clues.verify import verify_failed
    from ..clues.vmatch import FRAC50_NEGATIVE_MAX
    sphere_of = {view["file"]: pano for pano in panos for view in pano.get("views") or []}
    if not sphere_of:
        return {"rows": [], "leads": [], "errors": []}
    session = None
    if matcher is None or verifier is None:
        from ..clues.deepmatch import MatchSession
        session = MatchSession(image)
    try:
        if matcher is None:
            from ..clues.vmatch import match

            def matcher(query, paths):  # the dense matcher alone: a failure is an error,
                return match(query, paths, backend="roma", session=session)  # no fallback
        if verifier is None:
            from ..clues.verify import verify_pair

            def verifier(query, path):
                return verify_pair(query, path, session=session, diagnostics=False)
        try:
            ranked = matcher(image, list(sphere_of))
        except Exception as exc:
            ranked = {"error": f"{type(exc).__name__}: {exc}"}
        if isinstance(ranked, dict):
            error = f"matcher: {str(ranked.get('error'))[:200]}"
            return {"rows": [], "leads": [], "errors": [error]}
        # shortcut: all views share the dense matcher's top-K slots, so one sphere's
        # neighbouring views can crowd out others; cap views per sphere if that shows
        best, views = {}, {}
        for found in ranked:  # best first: a sphere's first row is its best view
            pano = sphere_of.get(found.get("image"))
            if pano and (found.get("frac50") or 0) > FRAC50_NEGATIVE_MAX:
                views.setdefault(pano["id"], []).append(found)
            if pano and pano["id"] not in best:
                best[pano["id"]] = {"id": pano["id"], "lat": round(pano["lat"], 6),
                                    "lon": round(pano["lon"], 6),
                                    "date": pano.get("date"), "view": found["image"],
                                    "frac50": found.get("frac50"),
                                    "verdict": found.get("verdict")}
        rows = list(best.values())
        errors = []
        for row in [row for row in rows
                    if (row["frac50"] or 0) > FRAC50_NEGATIVE_MAX][:VERIFY_MAX]:
            for found in views[row["id"]]:
                try:
                    outcome = verifier(image, found["image"]) or {}
                except Exception as exc:
                    outcome = {"reasons": [f"{type(exc).__name__}: {exc}"]}
                row.setdefault("band", outcome.get("band"))  # of the best view
                if outcome.get("band") != "vehicle":  # refused for its bus: try the next view
                    break
            if outcome.get("same_place"):
                row.update(view=found["image"], frac50=found["frac50"],
                           verdict=found.get("verdict"), band=outcome.get("band"))
            if verify_failed(outcome):  # nothing was scored: unknown, never a "no"
                row["same_place"] = None
                errors.append(f"verify sphere {row['id']}: {outcome['reasons'][0]}"[:200])
                continue
            row["same_place"] = bool(outcome.get("same_place"))
    finally:
        if session is not None:
            session.close()
    leads = [{key: row[key] for key in ("id", "lat", "lon", "date", "view", "frac50")}
             for row in rows if row.get("same_place")]
    return {"rows": rows, "leads": leads, "errors": errors}


def cached_pano(panoid):
    """A pano's metadata from any cached grid search, or None."""
    folder = cache_dir("photospheres")
    for name in os.listdir(folder):
        if not name.startswith("grid_") or not name.endswith(".json"):
            continue
        with open(os.path.join(folder, name)) as handle:
            for row in json.load(handle):
                if row["id"] == panoid:
                    return row
    return None


def download_equirect(pano, max_width=MAX_WIDTH):
    """Whole equirectangular panorama (capped width), cached on disk."""
    width, height = pano["size"]
    if width > max_width:
        height = max(1, int(round(height * max_width / width)))
        width = max_width
    url = PANOS.format(width=width, height=height, panoid=pano["id"])
    folder = cache_dir("photospheres")
    out = os.path.join(folder, pano["id"] + ".jpg")
    if not os.path.exists(out):
        time.sleep(0.3)
        data = http_bytes(url, timeout=120, headers={"User-Agent": UA})
        with open(out + ".part", "wb") as handle:  # a cut-off write is never cached
            handle.write(data)
        os.replace(out + ".part", out)
    return out


def panorama_in(path):
    """The picture when a photo is a full 360 degree panorama (twice as wide as high, its right
    edge going on at its left), without black rows that a download left below it; else None.
    Of 80 Street View panoramas the step from edge to edge was at most 1.45 times the usual step
    between columns, of 300 photos cropped to this shape at least 1.89 times. From sky to ground
    the edge of those panoramas spans at least 97 levels of brightness, a frame's none."""
    from PIL import Image, ImageChops
    with Image.open(path) as picture:
        width, height = picture.size
        if width < 2000 or not 1.7 < width / height < 2.01:
            return None
        whole = picture.convert("RGB")
    rows = min(height, width // 2)
    below = whole.crop((0, rows + 8, width, height)) if height > rows + 8 else None
    if below and max(high for _low, high in below.getextrema()) > 12:
        return None
    whole = whole.crop((0, 0, width, rows))
    small = whole.resize((512, 256), Image.BOX)
    edge = small.crop((0, 0, 1, small.height)).getextrema()
    if max(high - low for low, high in edge) <= 12:  # a frame, or bars beside a photo
        return None
    step = ImageChops.difference(small, ImageChops.offset(small, 1, 0)).tobytes()
    row = 3 * small.width  # the steps to a column from the one before it, for the first the last
    steps = [sum(sum(step[value::row]) for value in range(start, start + 3))
             for start in range(0, row, 3)]
    usual = statistics.median(steps[1:])  # 77: 0.1 for each value of a column, a flat picture
    return whole if usual > 77 and steps[0] <= 1.7 * usual else None


def cut_views(path, pano, out_dir, yaws=8, fov=70.0, pitches=(0.0, 10.0), size=(512, 384)):
    """Perspective views of the equirect: yaws evenly around, two pitches."""
    import numpy as np
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    equirect = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    eh, ew = equirect.shape[:2]
    heading = pano.get("heading")
    width, height = size
    focal = (width / 2.0) / math.tan(math.radians(fov) / 2.0)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    dir_x = (us - width / 2.0) / focal
    dir_y = -(vs - height / 2.0) / focal
    dir_z = np.ones_like(dir_x)
    norm = np.sqrt(dir_x ** 2 + dir_y ** 2 + dir_z ** 2)
    dir_x, dir_y, dir_z = dir_x / norm, dir_y / norm, dir_z / norm
    outputs = []
    for k in range(yaws):
        yaw_view = ((heading or 0.0) + k * 360.0 / yaws) % 360
        for pitch in pitches:
            yaw_r, pitch_r = math.radians(yaw_view), math.radians(pitch)
            cy, sy = math.cos(yaw_r), math.sin(yaw_r)
            cp, sp = math.cos(pitch_r), math.sin(pitch_r)
            y1 = dir_y * cp - dir_z * sp
            z1 = dir_y * sp + dir_z * cp
            east = dir_x * cy + z1 * sy
            north = -dir_x * sy + z1 * cy
            up = y1
            bearing = np.degrees(np.arctan2(east, north)) % 360
            elevation = np.degrees(np.arcsin(np.clip(up, -1, 1)))
            col = (bearing / 360.0 * ew + ew / 2.0 - (heading or 0.0) / 360.0 * ew) % ew
            row = (90.0 - elevation) / 180.0 * eh
            c0 = np.floor(col).astype(int) % ew
            r0 = np.clip(np.floor(row).astype(int), 0, eh - 1)
            c1 = (c0 + 1) % ew
            r1 = np.clip(r0 + 1, 0, eh - 1)
            fx = (col - np.floor(col))[..., None]
            fy = (row - np.floor(row))[..., None]
            top = equirect[r0, c0] * (1 - fx) + equirect[r0, c1] * fx
            bottom = equirect[r1, c0] * (1 - fx) + equirect[r1, c1] * fx
            pixels = top * (1 - fy) + bottom * fy
            name = os.path.join(out_dir, f"{pano['id']}_yaw{k:02d}_p{int(pitch):+03d}.jpg")
            Image.fromarray(pixels.astype("uint8")).save(name, quality=88)
            outputs.append({"file": name, "yaw": round(yaw_view, 1), "pitch": pitch,
                            "heading_unknown": heading is None})
    return outputs
