"""Command line interface for the geochallenge toolkit."""
import argparse
import contextlib
import os
import re
import shlex
import shutil
import sys

from . import __version__
from .util import TILE_OVERLAP_MAX, box_share, emit, haversine_km


def cmd_exif(args):
    from .clues.exif import extract_preview, preview_differs, read
    result = read(args.image)
    if getattr(args, "out", None):
        try:
            result["preview"] = extract_preview(args.image, args.out)
        except OSError as exc:  # it replaces no file; the facts are told all the same
            result["preview_error"] = str(exc)
        differs = preview_differs(args.image)
        if differs:
            result["preview_differs"] = differs
    return result, None


def cmd_ocr(args):
    from .clues.ocr import ocr
    return ocr(args.image), None


def cmd_crop(args):
    from PIL import Image
    image = Image.open(args.image)
    try:
        left, top, right, bottom = (int(value) for value in args.box.split(","))
        x0, y0 = max(left, 0), max(top, 0)  # what lies outside the photo would be black
        x1, y1 = min(right, image.width), min(bottom, image.height)
        inside = x0 < x1 and y0 < y1
    except ValueError:
        inside = False
    if not inside:
        return {"error": "--box takes four whole numbers of pixels, left,top,right,bottom, inside "
                         f"the photo ({image.width} x {image.height}), not {args.box}"}, None
    cropped = image.crop((x0, y0, x1, y1))
    width, height = cropped.size
    resized = cropped.resize((width * args.scale, height * args.scale), Image.LANCZOS)
    if resized.mode == "CMYK" or (resized.mode not in ("RGB", "L")
                                  and args.output.lower().endswith((".jpg", ".jpeg"))):
        resized = resized.convert("RGB")  # a CMYK JPEG as PNG, an RGBA/P PNG as JPEG
    try:
        resized.save(args.output)
    except (KeyError, ValueError):  # a kind of picture that Pillow does not write
        return {"error": f"cannot write {args.output}: let its name end in .jpg or .png"}, None
    return {"output": args.output, "source": args.image, "box": [x0, y0, x1, y1],
            "scale": args.scale, "size": list(resized.size)}, None


def cmd_osm(args):
    from .providers.overpass import around
    return around(args.lat, args.lon, args.tag, radius=args.radius,
                  named_only=args.named_only), None


def cmd_street(args):
    from .providers.panoramax import search
    return search(args.lat, args.lon, radius_m=args.radius, limit=args.limit,
                  out=args.out), None


def cmd_commons(args):
    from .providers.commons import geosearch
    items = geosearch(args.lat, args.lon, radius=args.radius, limit=args.limit)
    return {"count": len(items), "items": items}, None


def cmd_shadow(args):
    from .solar import shadow_search
    result = shadow_search(args.date, args.time, args.utc_offset, args.bearing,
                           args.ratio, args.elev_tol, args.az_tol)
    ascii_map = result.get("map", "")  # text only: kept out of the JSON result
    result = {key: value for key, value in result.items() if key != "map"}
    header = (
        f"UTC: {result['utc']}   sun elevation target: {result['target_sun_elevation']} deg   "
        f"expected sun azimuth: {result['expected_sun_azimuth']} deg\n"
        f"matches: {result['n_matches']}   latitude bands: {result['latitude_bands']}\n"
        "# = full match   . = elevation only"
    )
    return result, header + "\n\n" + ascii_map


def cmd_shadow_time(args):
    from .solar import shadow_times
    result = shadow_times(args.lat, args.lon, args.date, args.bearing, args.ratio,
                          args.utc_offset, args.elev_tol, args.az_tol)
    lines = [
        f"place: {result['lat']}, {result['lon']}   date: {result['date']}   "
        f"day searched (UTC): {' to '.join(result['day_utc'])}",
        f"sun elevation target: {_deg_text(result['target_sun_elevation'])}   "
        f"expected sun azimuth: {_deg_text(result['expected_sun_azimuth'])}",
        f"sun up: {result['sun_up_minutes']} min, at most {result['sun_elevation_max']} deg high",
        f"windows: {result['n_windows']}",
    ]
    for window in result["windows"]:
        local = f"   local {' to '.join(window['local'])}" if "local" in window else ""
        lines.append(f"  UTC {' to '.join(window['utc'])}{local}   ({window['minutes']} min)")
    return result, "\n".join(lines + _note(result))


def cmd_shadow_cross(args):
    from .solar import shadow_cross
    result = shadow_cross((args.utc1, args.bearing1, args.ratio1),
                          (args.utc2, args.bearing2, args.ratio2), args.elev_tol, args.az_tol)
    ascii_map = result.pop("map")  # text only, as in `shadow`
    lines = [
        f"UTC: {' and '.join(result['utc'])} ({result['minutes_apart']} min apart)",
        "sun elevation targets: "
        f"{' / '.join(_deg_text(value) for value in result['target_sun_elevation'])}   "
        "expected sun azimuths: "
        f"{' / '.join(_deg_text(value) for value in result['expected_sun_azimuth'])}",
        f"matches: {result['n_matches']} (each shadow alone: "
        f"{', '.join(str(count) for count in result['n_matches_each'])})   "
        f"latitude bands: {result['latitude_bands']}   "
        f"longitude bands: {result['longitude_bands']}",
        *_note(result),
        "# = fits both   . = fits one",
    ]
    return result, "\n".join(lines) + "\n\n" + ascii_map


def _note(result):
    return [result["note"]] if "note" in result else []


def _deg_text(value):
    return "not measured" if value is None else f"{value} deg"


def cmd_reverse(args):
    from .providers.nominatim import reverse
    return reverse(args.lat, args.lon, zoom=args.zoom), None


def cmd_wikipedia(args):
    from .providers.wikipedia import nearby
    return nearby(args.lat, args.lon, radius_m=args.radius, limit=args.limit,
                  lang=args.lang), None


def cmd_pano(args):
    from .providers.streetview_web import find_official
    result = find_official(args.lat, args.lon, radius=args.radius)
    result.pop("neighbours", None)  # for the point search; not points to report
    if not result.get("panoid") and not result.get("error"):
        # an answer, not a failure: the brain asks this to choose solve/scan tiles
        return {**result, "found": False,
                "note": f"no official Street View panorama within {args.radius} m "
                        "(user photospheres are not counted)"}, None
    return result, None


STREETVIEW_SIZE = (1024, 640)


def cmd_streetview(args):
    """The official panorama at a point (or --panoid) as views saved under --out: for
    looking at a candidate place with your own eyes (scan's top_pano, a geocode hit)."""
    from .providers.streetview_web import find_official, thumb
    if args.panoid:
        meta = {"found": True, "panoid": args.panoid}
    elif args.lat is None or args.lon is None:
        return {"error": "give --lat and --lon, or --panoid"}, None
    else:
        meta = find_official(args.lat, args.lon, radius=args.radius)
        meta.pop("neighbours", None)
        if meta.get("error"):
            return meta, None
        if not meta.get("panoid"):
            return {**meta, "found": False, "files": [],
                    "note": f"no official Street View panorama within {args.radius} m"}, None
    if not re.fullmatch(r"[\w-]+_[\d., +-]+", f"{meta['panoid']}_{args.yaw}"):  # file names
        return {"error": "--yaw takes compass headings (0,90,180), --panoid the id as it was "
                         "printed"}, None
    files = []
    for yaw in [part.strip() for part in args.yaw.split(",") if part.strip()]:
        path = os.path.join(args.out, f"{meta['panoid']}_{yaw}.jpg")
        got = thumb(meta["panoid"], yaw, path, fov=args.fov,
                    w=STREETVIEW_SIZE[0], h=STREETVIEW_SIZE[1])
        files.append({"yaw": yaw, "path": path, **({"error": got["error"]}
                                                    if got.get("error") else {})})
    return {**meta, "fov": args.fov, "files": files,
            "note": "open the files to compare with the photo by eye: a look, not evidence"}, None


def cmd_look(args):
    from .providers.streetview_web import find, find_official, thumb
    from .sweep import VIEW_SIZE
    meta = first = find(args.lat, args.lon, radius=args.radius)
    if not meta.get("panoid"):  # a visitor's own panorama hides an official one farther away
        meta = find_official(args.lat, args.lon, radius=args.radius)
        meta.pop("neighbours", None)
    files = []
    if not meta.get("panoid"):
        error = meta.get("error") or first.get("error")
        return ({"error": error} if error else
                {**meta, "found": False, "files": [],
                 "note": f"no Street View panorama within {args.radius} m"}), None
    for yaw in [part.strip() for part in args.yaw.split(",") if part.strip()]:
        path = f"{args.out}_{yaw}.jpg"
        entry = {"yaw": yaw, "path": path, "fov": args.fov,
                 "width": VIEW_SIZE[0], "height": VIEW_SIZE[1]}
        result = thumb(meta["panoid"], yaw, path, fov=args.fov,
                       w=VIEW_SIZE[0], h=VIEW_SIZE[1])
        if result.get("error"):
            entry["error"] = result["error"]
        files.append(entry)
    return {**meta, "fov": args.fov, "size": list(VIEW_SIZE), "files": files}, None


REF_URL_HOSTS = ("wikimedia.org",)  # `commons` hands out these URLs; nothing else is fetched


def local_images(values):
    """``(paths, error)``: each value as a local file. A Wikimedia image URL (what
    `commons` returns) is downloaded once into the refs cache; an unreadable path or any
    other URL is an error, never a silent "noise" verdict (a benchmark run passed a Commons
    URL to verify and got band noise, "cannot read image")."""
    import hashlib
    from urllib.parse import urlparse
    from .util import cache_dir
    paths = []
    for value in values:
        if re.match(r"https?://", value or ""):
            parsed = urlparse(value)
            host = (parsed.hostname or "").lower()
            if not any(host == h or host.endswith("." + h) for h in REF_URL_HOSTS):
                return None, f"only Wikimedia image URLs are downloaded, not {host}: give a local path"
            ext = os.path.splitext(parsed.path)[1].lower()
            ext = ext if ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff") else ".jpg"
            path = os.path.join(cache_dir("refs"),
                                hashlib.sha1(value.encode()).hexdigest()[:20] + ext)
            try:
                from .sites import _download
                _download(value, path)
            except Exception as exc:  # a network failure is the tool's answer, not a crash
                return None, f"could not download {value}: {type(exc).__name__}: {exc}"
            paths.append(path)
        elif not os.path.isfile(value or ""):
            return None, f"image not found: {value}"
        else:
            paths.append(value)
    return paths, None


def cmd_match(args):
    from .clues.vmatch import match
    images, error = local_images(args.images)
    if error:
        return {"error": error}, None
    return match(args.query, images, backend=args.backend), None


def cmd_vpr(args):
    from .clues.vpr import score
    images, error = local_images(args.images)
    if error:
        return {"error": error}, None
    return score(args.query, images), None


def cmd_verify(args):
    from .clues.verify import verify_failed, verify_pair
    if getattr(args, "ref_pano", None):  # verify against a user photosphere
        from .clues.deepmatch import MatchSession
        from .providers.photospheres import cached_pano, cut_views, download_equirect
        from .util import cache_dir
        pano = cached_pano(args.ref_pano)
        if pano is None:
            return {"error": f"pano {args.ref_pano} is not in the photosphere cache; run photospheres first"}, None
        path = download_equirect(pano)
        views = cut_views(path, pano, cache_dir("photospheres", args.ref_pano), pitches=(0.0,))
        session = MatchSession(args.query)
        table, failed = [], []
        try:
            for view in views:
                result = verify_pair(args.query, view["file"], session=session)
                failed += [result["reasons"][0]] if verify_failed(result) else []
                table.append({"yaw": view["yaw"], "heading_unknown": view["heading_unknown"],
                              "frac50": result.get("frac50"), "frac90": result.get("frac90"),
                              "band": result.get("band"), "same_place": result.get("same_place")})
        finally:
            session.close()
        if failed and len(failed) == len(table):
            return {"error": failed[0]}, None
        # a view refused for its bus or train must not hide one that matches
        best = max(table, key=lambda row: (bool(row["same_place"]), row.get("frac50") or 0),
                   default={})
        return {"query": args.query, "pano": args.ref_pano,
                "position": [pano["lat"], pano["lon"]], "best": best, "views": table}, None
    images, error = local_images([args.query, args.reference])
    if error:
        return {"error": error}, None
    result = verify_pair(images[0], images[1])
    if verify_failed(result):  # nothing was compared: no "same_place": false
        return {"error": result["reasons"][0]}, None
    if getattr(args, "ref_lat", None) is not None and args.ref_lon is not None:
        result["reference"] = {"lat": args.ref_lat, "lon": args.ref_lon}
    return result, None


SCAN_MAX_CELLS = 8
# A benchmark photo (2026-12-12): the right country's best tile led another's (0.179 vs
# 0.167); a 16-tile area there then topped it (0.185) and the brain answered it, 16,828 km off. The best of many
# tiles is higher by chance: a top is only comparable with tops from as many tiles.
SCAN_NOTE = ("tiles ranked by their single most photo-like Street View (top; VPR, no "
             "matcher): a ranking of look-alikes, never a confirmation. Compare places within "
             "one scan: the best of more tiles (an --area) or of more panoramas (scanned) is "
             "higher by chance, so a higher top from a bigger scan is no evidence for its region.")
# The next step depends on the scan. Over 61 dev-set scans by sessions (2026-12-13) the place
# lay in a scanned cell's tile 10 times and in the 5 x 5 tiles around the best one 24 times;
# a session that solved its best cell directly missed a place 1.5 tiles away.
SCAN_NEXT_CELLS = (" Next: run around_best (the place lay in a scanned tile 10 times in 61 "
                   "earlier scans, in the 5 x 5 tiles around the best one 24 times), then "
                   "`solve IMAGE --bbox BBOX` on its first tile.")
SCAN_NEXT_AREA = (" Run `solve IMAGE --bbox BBOX` on the first tile; close tops are a toss-up: "
                  "if it finds nothing, solve the second.")
SCAN_HALF_DEG = 0.06  # a scanned tile is a solve tile: 0.12 degrees on a side
SCAN_MAX_PANOS = 200  # coarse panoramas a tile (4 views each); solve uses up to 600
# A session tool stops at 1200 s. A benchmark run (2026-12-11): three tiles with the GPU busy
# ran past it and returned nothing. A tile starts only if the slowest tile so far (at
# least SCAN_TILE_GUESS_S) still fits before the deadline; the rest are listed unscanned.
SCAN_DEADLINE_S = 1080.0
REPORT_S = 60.0  # scan and solve stop this long before the caller's own time limit
SCAN_TILE_GUESS_S = 90.0


# --area: covered tiles scanned in one run; the rest of the box (SCAN_MAX_AREA_BOX_TILES)
# goes to area.more as ready scan lines. Kept small on evidence
# (a benchmark photo, 2026-12-11): over 16 forest-road tiles of one island (402 s on the GPU) the
# tile holding the place ranked 9th (0.145 vs 0.193): on generic scenes the ranking
# is near chance, so a whole-island area would only rank more look-alikes.
SCAN_MAX_AREA_TILES = 16  # covered tiles scanned in one run
# Benchmark runs (2026-12-12): over 61 brain scans the place lay in the 5 x 5 tiles around
# the best scanned tile 24 times, in a scanned tile only 10 times (the cells were city and
# region-model points; the place 8-60 km out); handed its own tile, solve found 5 of 10 such places
SCAN_AROUND_RINGS = 2
SCAN_AROUND_NOTE = ("around_best: a ready scan of the 5 x 5 tiles around the best one "
                    "(covered tiles only). The place is more often 1-2 tiles from the best "
                    "cell than in it: scan around it before solving")
SCAN_MAX_AREA_BOX_TILES = 400  # tiles an --area box may span (sea and uncovered skipped)


def area_cells(text):
    """``(cells, error)``: centres of the 0.12-degree tiles covering S,W,N,E, the middle
    ones first: a run stops after SCAN_MAX_AREA_TILES, and a box is drawn around a likely spot.
    A benchmark photo (2026-12-11): the brain's town-centre cells on its island all missed
    the place, 9 km from the nearest; covering the island takes the choosing out of it."""
    import math
    try:
        south, west, north, east = (float(part) for part in text.split(","))
    except ValueError:
        return None, f"--area {text!r} is not S,W,N,E"
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        return None, f"--area {text!r} needs S < N and W < E, in degrees"
    side = 2 * SCAN_HALF_DEG
    rows, cols = math.ceil((north - south) / side - 1e-9), math.ceil((east - west) / side - 1e-9)
    if rows * cols > SCAN_MAX_AREA_BOX_TILES:
        return None, (f"--area needs {rows * cols} tiles; at most {SCAN_MAX_AREA_BOX_TILES} "
                      f"(~{side * 20:.1f} x {side * 20:.1f} degrees): split it or give --cell")
    lat0 = (south + north) / 2 - (rows - 1) * side / 2
    lon0 = (west + east) / 2 - (cols - 1) * side / 2
    cells = [(round(lat0 + r * side, 4), round(lon0 + c * side, 4))
             for r in range(rows) for c in range(cols)]
    middle = (south + north) / 2, (west + east) / 2
    return sorted(cells, key=lambda cell: haversine_km(*middle, *cell)), None


def covered_area_cells(image, cells):
    """``(to_scan, info)``: the area's tiles that have official coverage (or whose probe
    failed), the first SCAN_MAX_AREA_TILES of them to scan now, and ready scan lines for
    the rest. A benchmark photo (2026-12-12): an island group's box was 130 tiles, most of
    them sea, and two brains' 16-tile pieces never reached its southern island."""
    from concurrent.futures import ThreadPoolExecutor
    from .providers import streetview_web
    half = SCAN_HALF_DEG

    def probe(cell):
        lat, lon = cell
        try:
            return streetview_web.tile_has_coverage((lat - half, lon - half,
                                                     lat + half, lon + half))
        except Exception:  # unknown: scan it rather than skip a covered tile
            return None
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(probe, cells))
    keep = [cell for cell, state in zip(cells, found) if state is not False]
    now, later = keep[:SCAN_MAX_AREA_TILES], keep[SCAN_MAX_AREA_TILES:]
    info = {"tiles": len(cells), "no_coverage": sum(1 for state in found if state is False),
            "probe_failed": sum(1 for state in found if state is None),
            "scanned_now": len(now)}
    if later:
        info["more"] = [f"scan {image} " + " ".join(f"--cell {lat:g},{lon:g}"
                                                    for lat, lon in later[start:start + SCAN_MAX_CELLS])
                        for start in range(0, len(later), SCAN_MAX_CELLS)]
        info["more_note"] = ("covered tiles this run did not scan: run these lines too, "
                             "then compare every run's top")
    return now, info


def lat_lon(flag, text):
    """``((lat, lon), None)`` of a LAT,LON argument, else ``(None, why not)``."""
    try:
        lat, lon = (float(part) for part in text.split(","))
    except ValueError:
        return None, f"{flag} {text!r} is not LAT,LON"
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, f"{flag} {text!r} is not a coordinate"
    return (lat, lon), None


def own_seconds(budget):
    """How long a slow command may run: ``budget`` seconds, or until REPORT_S before the alarm
    of agent.loop.time_limit, which would throw away all it has done."""
    import signal
    alarm = signal.getitimer(signal.ITIMER_REAL)[0] if hasattr(signal, "getitimer") else 0
    return max(0.0, min(budget, alarm - REPORT_S)) if alarm else budget


def cmd_scan(args):
    """VPR-only scan of candidate tiles: which one's Street View looks most like the photo.

    Tiles rank by their single best view ("top"). Examiner check (2026-12-11, two
    benchmark photos; candidates = StreetCLIP top-1 city + region-model cells, 200 panoramas
    a tile): the tile holding the place ranked first by top on both (1 of 5, 0.177 vs 0.152;
    1 of 3 with coverage, 0.197 vs 0.138); by mean of the best ten the first ranked second,
    behind a look-alike valley. 10-30 s a tile with the GPU free; a solve takes 3-18 min."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from .clues.deepmatch import MatchSession
    from .sweep import ViewCache
    from . import tilesolve
    cells = []
    for value in args.cell or []:
        cell, error = lat_lon("--cell", value)
        if error:
            return {"error": error}, None
        if cell not in cells:  # a repeated cell would pay for its tile twice
            cells.append(cell)
    if len(cells) > SCAN_MAX_CELLS:
        return {"error": f"scan takes at most {SCAN_MAX_CELLS} cells (~10-30 s each)"}, None
    area_info = None
    if args.area:
        area, error = area_cells(args.area)
        if error:
            return {"error": error}, None
        area, area_info = covered_area_cells(args.image, area)
        cells.extend(area)
        if not cells:  # every tile probed empty: an answer, not a usage error
            return {"tiles": [], "area": area_info,
                    "note": (f"no official Street View in any of this area's "
                             f"{area_info.get('tiles')} tiles (each was probed): nothing to "
                             "scan here")}, None
    if not cells:
        return {"error": "scan needs --cell LAT,LON or --area S,W,N,E"}, None
    half = SCAN_HALF_DEG
    boxes, kept, inside = [], [], []
    for lat, lon in cells:
        box = (round(lat - half, 4), round(lon - half, 4), round(lat + half, 4),
               round(lon + half, 4))
        # a tile mostly inside a kept one holds mostly the same views: a user session
        # (2026-12-17) passed two cells 0.8 km apart and paid for both tiles
        cover = max(((box_share(box, other), cell) for other, cell in zip(boxes, kept)),
                    default=(0.0, None))
        if cover[0] >= TILE_OVERLAP_MAX:
            inside.append({"cell": [lat, lon], "bbox": ",".join(f"{value:g}" for value in box),
                           "note": (f"not scanned: {cover[0]:.0%} of this tile lies inside "
                                    f"the tile of cell {cover[1][0]:g},{cover[1][1]:g}, "
                                    "in this scan")})
        else:
            boxes.append(box)
            kept.append((lat, lon))
    cells = kept
    started, limit = time.time(), own_seconds(SCAN_DEADLINE_S)
    session = MatchSession(args.image)
    cache = ViewCache()
    tiles, errors = [], []

    def gather(box):
        """A tile's network work: its coverage listing, scan sample and views."""
        panos = tilesolve.coverage_panos(box, half=True)  # a solve lists every map tile
        if not panos:
            return panos, None, None, []
        coarse, spacing = tilesolve.adaptive_coarse(panos, n_max=SCAN_MAX_PANOS)
        return panos, coarse, spacing, tilesolve.fetch_headings(coarse, cache)

    # The next tile's listing and views download while this one's VPR runs on the GPU: a
    # profile (2026-12-17) had a fresh tile at ~16 s coverage + ~4 s views + 3-10 s VPR.
    ahead, pending = ThreadPoolExecutor(1), {}
    try:
        for index, (lat, lon) in enumerate(cells):
            began = time.time()
            box = boxes[index]
            row = {"cell": [lat, lon], "bbox": ",".join(f"{value:g}" for value in box)}
            # a tile's own work: the worker's start (GPU wait, model load) is paid once
            slowest = max([tile.get("work_s", tile.get("seconds", 0)) for tile in tiles]
                          + [SCAN_TILE_GUESS_S])
            if began - started + slowest > limit:
                row["note"] = (f"not scanned: it would not finish within {limit:.0f}"
                               " s (often a busy GPU); scan it again on its own")
                tiles.append(row)
                continue
            loaded = getattr(session, "load_seconds", None) is not None
            try:
                job = pending.pop(index, None) or ahead.submit(gather, box)
                panos, coarse, spacing, groups = job.result()
                row["panos"] = len(panos)
                if panos:
                    # prefetch only a tile that would still start before the deadline
                    if index + 1 < len(cells) and \
                            time.time() - started + 2 * slowest <= limit:
                        pending[index + 1] = ahead.submit(gather, boxes[index + 1])
                    ranked = tilesolve.rank_by_vpr(groups, session, errors=errors)
                    sims = [group["best"][0] for group in ranked[:10]]
                    if panos[0].get("source") == "search":
                        row["source"] = "point search (the coverage index listed none)"
                    if ranked:  # the most photo-like panorama: a point a LEAD may copy
                        pano = ranked[0]["pano"]
                        row["top_pano"] = {"panoid": pano.get("panoid"),
                                           "lat": pano.get("lat"), "lon": pano.get("lon")}
                    row.update({"scanned": len(coarse), "spacing_m": spacing,
                                "top": round(sims[0], 4) if sims else None,
                                "mean_top10": round(sum(sims) / len(sims), 4) if sims
                                else None})
                else:
                    row["note"] = "no Street View coverage in this tile"
            except Exception as exc:  # one tile failing must not hide the others
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["seconds"] = round(time.time() - began, 1)
            work = tilesolve.call_seconds(session, began, loaded)
            if work < row["seconds"] - 0.05:
                row["work_s"] = round(work, 1)  # the rest started the matcher
            tiles.append(row)
    finally:
        ahead.shutdown(wait=False, cancel_futures=True)  # a prefetch past the deadline
        session.close()
    tiles += inside
    scored = sorted((row for row in tiles if row.get("top") is not None),
                    key=lambda row: -row["top"])
    tiles = scored + [row for row in tiles if row.get("top") is None]
    result = {"tiles": tiles,
              "note": SCAN_NOTE + (SCAN_NEXT_CELLS if scored and not args.area
                                   else SCAN_NEXT_AREA)}
    if area_info:
        result["area"] = area_info
    if scored:
        result["best_bbox"] = scored[0]["bbox"]
        if not args.area:  # the ring of tiles around the best one, as a ready line
            lat, lon = scored[0]["cell"]
            ring = SCAN_AROUND_RINGS * 2 * SCAN_HALF_DEG + SCAN_HALF_DEG
            result["around_best"] = (f"scan {args.image} --area {lat - ring:g},{lon - ring:g},"
                                     f"{lat + ring:g},{lon + ring:g}")
            result["around_note"] = SCAN_AROUND_NOTE
    if errors:
        result["matcher_errors"] = errors[:3]
    if args.out:  # brains pass --out to every slow tool (benchmark reruns): keep a copy
        import json
        os.makedirs(args.out, exist_ok=True)
        result["out"] = os.path.join(args.out, "scan.json")
        with open(result["out"], "w") as handle:
            json.dump(result, handle, indent=1)
    return result, None


# A session tool stops at 1200 s; a benchmark run (2026-12-11): a solve with the GPU shared by four
# sessions ran past it and returned nothing. The matcher stops here and reports partial.
SOLVE_BUDGET_S = 1050.0


def cmd_solve(args):
    import json
    import math
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from . import solver
    from .clues.deepmatch import MatchSession
    from .clues.vmatch import dense_components, match, two_stage
    from .sweep import VIEW_FOV, VIEW_SIZE, ViewCache, expand_headings, fetch_views
    from .util import Progress

    if args.cities:
        with open(args.cities) as handle:
            cities = json.load(handle)
        return solver.rank_cities(cities, args.image, step=args.step), None
    skyline = getattr(args, "landmark", None) or getattr(args, "crest", False)
    if not args.bbox and (skyline or not args.near):
        return {"error": "solve " + ("--crest and --landmark need --bbox" if skyline else
                                     "needs --bbox or --near (or --cities)")}, None
    near = None
    if not args.bbox:
        from .tilesolve import near_box
        near, error = lat_lon("--near", args.near)
        if error:
            return {"error": error}, None
        args.bbox = near_box(*near)
    os.makedirs(args.out, exist_ok=True)
    if not skyline:
        import time
        from .tilesolve import run as tile_solve
        deadline = time.time() + own_seconds(SOLVE_BUDGET_S)
        session = MatchSession(args.image)
        try:
            result = tile_solve(args.image, args.bbox, session, cache=ViewCache(),
                                deadline=deadline, near=near)
        finally:
            session.close()
        with open(os.path.join(args.out, "solve.json"), "w") as handle:
            json.dump(result, handle, indent=2)
        return result, None
    stages = {}
    context = None
    if args.plate or args.text:
        context, _ = cmd_triage(SimpleNamespace(plate=args.plate, text=args.text))

    search = solver.skyline_search(args.image, args.bbox, step=args.step)
    if "error" in search:
        return search, None
    cells, templates = search["cells"], search["templates"]

    candidates = _solve_candidates(args, stages) if not getattr(args, "crest", False) else None
    if candidates is None:
        from .providers.crestline import locate as crest_locate
        crest = crest_locate(args.image, tuple(float(value) for value in args.bbox.split(",")),
                             fov=getattr(args, "crest_fov", None))
        candidates = [{"pos": [cand["lat"], cand["lon"]], "yaw": cand["heading"]}
                      for cand in crest.get("candidates", [])]
        stages["crest_candidates"] = len(candidates)
    stages["raw_candidates"] = len(candidates)
    scored = [solver.candidate_sky(cand, cells, templates) for cand in candidates]
    # Skyline is unreliable: it is reported but never used to thin candidates.
    thinned = scored[:args.limit] if args.limit and args.limit > 0 else scored
    stages["after_sky"] = len(thinned)
    stages["dropped_by_sky"] = 0

    cache = ViewCache()
    dense_backend = args.backend in ("auto", "roma", "romav2")
    fetching = expand_headings(thinned) if dense_backend else thinned
    stages["headings_per_pano"] = 8 if dense_backend else 1
    views = fetch_views(fetching, fov=VIEW_FOV, size=VIEW_SIZE,
                        progress=Progress(len(fetching), "views").tick, cache=cache,
                        radius=300 if getattr(args, "crest", False) else 40)
    stages["fetched_views"] = len(views)
    stages["fetched_panos"] = len({view["meta"].get("panoid") for view in views})
    stages["dropped_at_fetch"] = len(fetching) - len(views)
    groups = ({view["path"]: view["meta"].get("panoid") for view in views}
              if dense_backend else None)

    sift_progress = Progress(len(views), "sift")
    deep_total = len(views) if args.deep_limit <= 0 else min(args.deep_limit, len(views))
    deep_progress = Progress(deep_total, "dense")
    session = MatchSession(args.image)
    try:
        result = two_stage(args.image, [view["path"] for view in views],
                           sky={view["path"]: view["cand"].get("sky", 1.0)
                                for view in views},
                           deep_limit=args.deep_limit, backend=args.backend,
                           sift_progress=sift_progress.tick,
                           deep_progress=deep_progress.tick, session=session,
                           groups=groups)
        if "error" in result:
            return result, None
        median, mad = result["median"], result["mad"]
        view_info = {view["path"]: {"lat": view["meta"].get("lat"),
                                    "lon": view["meta"].get("lon"),
                                    "yaw": view["cand"]["yaw"]} for view in views}
        stage_a_rows = []
        for path, row in result["rows"].items():
            if row.get("vpr_similarity") is None:
                continue
            info = view_info.get(path, {})
            stage_a_rows.append({"path": path, **info,
                                 "vpr_similarity": row["vpr_similarity"],
                                 "z": row.get("z")})
        stage_a_rows.sort(key=lambda row: -row["vpr_similarity"])
        with open(os.path.join(args.out, "stage_a.json"), "w") as handle:
            json.dump(stage_a_rows, handle, indent=0)
        scored_views = [(view, result["rows"][view["path"]]) for view in views
                        if view["path"] in result["rows"]
                        and result["rows"][view["path"]]["z"] is not None]
        ranked = sorted(scored_views, key=lambda pair: -pair[1]["z"])[:solver.VERIFY_TOP]
        extra_tasks = []
        for view, _matched in ranked:
            for offset in (-15, 15):
                extra_tasks.append({"base": view["index"], "base_panoid": view["meta"].get("panoid"),
                                    "pos": view["cand"]["pos"],
                                    "yaw": (view["cand"]["yaw"] + offset) % 360, "kind": "yaw"})
            bearing = math.radians(view["cand"]["yaw"])
            for sign in (-1, 1):
                lat = view["meta"]["lat"] + sign * 25 * math.cos(bearing) / 111320.0
                lon = view["meta"]["lon"] + sign * 25 * math.sin(bearing) / (
                    111320.0 * math.cos(math.radians(view["meta"]["lat"])))
                extra_tasks.append({"base": view["index"], "base_panoid": view["meta"].get("panoid"),
                                    "pos": [lat, lon], "yaw": view["cand"]["yaw"], "kind": "pano"})

        def fetch_extra(task):
            hit = cache.view(task["pos"][0], task["pos"][1], task["yaw"])
            if hit is None:
                return None
            if task["kind"] == "pano" and hit["meta"].get("panoid") == task["base_panoid"]:
                return None  # the neighbour resolved to the same panorama
            return {**task, **hit}

        with ThreadPoolExecutor(8) as pool:
            extras = [extra for extra in pool.map(fetch_extra, extra_tasks) if extra]
        cache.save()
        stages["extra_views"] = len(extras)
        consistency = {}
        neighbour_scores = {}
        neighbour_zs = {}
        neighbour_cov = {}
        neighbour_ratio = {}
        neighbour_frac50 = {}
        extra_cov = {}
        extra_ratio = {}
        extra_frac50 = {}
        if extras:
            if result["deep"]:
                if args.backend == "loftr":
                    reply = session.score([extra["path"] for extra in extras])
                    extra_scores = ({row["image"]: row["inliers"]
                                     for row in reply.get("results", [])}
                                    if "error" not in reply else {})
                else:
                    dense_backend = "roma" if args.backend == "auto" else args.backend
                    reply = (session.roma([extra["path"] for extra in extras])
                             if dense_backend == "roma"
                             else session.roma_v2([extra["path"] for extra in extras]))
                    extra_scores = {}
                    if "error" not in reply:
                        for row in reply.get("results", []):
                            if not row.get("error"):
                                comp = dense_components(args.image, row)
                                extra_scores[row["image"]] = comp["quality"]
                                extra_cov[row["image"]] = comp["coverage"]
                                extra_ratio[row["image"]] = comp["inlier_ratio"]
                                extra_frac50[row["image"]] = row.get("certainty_fraction") or 0
            else:
                extra_rows = match(args.image, [extra["path"] for extra in extras],
                                   backend="sift")
                extra_scores = ({row["image"]: row["inliers"] for row in extra_rows}
                                if isinstance(extra_rows, list) else {})
            for extra in extras:
                score_value = extra_scores.get(extra["path"], 0)
                neighbour_scores[extra["base"]] = max(
                    neighbour_scores.get(extra["base"], 0), score_value)
                neighbour_cov[extra["base"]] = max(
                    neighbour_cov.get(extra["base"], 0), extra_cov.get(extra["path"], 0))
                neighbour_ratio[extra["base"]] = max(
                    neighbour_ratio.get(extra["base"], 0), extra_ratio.get(extra["path"], 0))
                neighbour_frac50[extra["base"]] = max(
                    neighbour_frac50.get(extra["base"], 0), extra_frac50.get(extra["path"], 0))
                extra_z = solver.z_score(score_value, median, mad)
                neighbour_zs[extra["base"]] = max(
                    neighbour_zs.get(extra["base"], 0), extra_z)
                if extra_z >= 3:
                    consistency[extra["base"]] = consistency.get(extra["base"], 0) + 1
    finally:
        session.close()

    rows = []
    for view, matched in ranked:
        cand = view["cand"]
        z = matched["z"]
        count = consistency.get(view["index"], 0)
        dates = view["meta"].get("dates") or []
        pano_date = None
        if dates:
            parts = [str(part) for part in dates[-1]]
            pano_date = f"{parts[0]}-{int(parts[1]):02d}" if len(parts) > 1 else parts[0]
        rows.append({
            "lat": round(float(view["meta"]["lat"]), 6),
            "lon": round(float(view["meta"]["lon"]), 6),
            "yaw": cand["yaw"], "panoid": view["meta"].get("panoid"),
            "pano_date": pano_date,
            "z": round(z, 2), "sift_z": matched["sift_z"],
            "sift_inliers": matched["sift_inliers"], "backend": matched["backend"],
            "raw_quality": matched.get("quality"),
            "frac50": matched.get("frac50"),
            "neighbour_frac50": round(neighbour_frac50.get(view["index"], 0), 4),
            "coverage": matched.get("coverage"),
            "inlier_ratio": matched.get("inlier_ratio"),
            "median_error": matched.get("median_error"),
            "sky_rmse": cand.get("sky_rmse"), "consistency": count,
            "neighbour_score": round(neighbour_scores.get(view["index"], 0), 2),
            "neighbour_z": round(neighbour_zs.get(view["index"], 0), 2),
            "neighbour_coverage": round(neighbour_cov.get(view["index"], 0), 3),
            "neighbour_ratio": round(neighbour_ratio.get(view["index"], 0), 3),
            "score": solver.final_score(z, count),
            "maps_url": (f"https://www.google.com/maps/@?api=1&map_action=pano"
                         f"&viewpoint={view['meta']['lat']:.6f},{view['meta']['lon']:.6f}"
                         f"&heading={cand['yaw']}")})
    rows.sort(key=lambda row: -row["score"])
    ranking = [{"rank": rank, **row} for rank, row in enumerate(rows, 1)]
    ranking = solver.gate_ranking(ranking)
    if getattr(args, "crest", False):
        from .render import render_skyline
        for row in ranking[:10]:  # pitch/roll-compensated residual as a score
            try:
                overlay = render_skyline(args.image, row["lat"], row["lon"], row["yaw"],
                                         args.crest_fov or 70, dem="srtm")
                row["overlay_rmse_deg"] = overlay.get("rmse_deg")
                row["overlay_rmse_px"] = overlay.get("rmse_px")
            except Exception as exc:
                row["overlay_error"] = str(exc)[:120]
        have = {(round(view["cand"]["pos"][0], 6), round(view["cand"]["pos"][1], 6))
                for view in views}
        for cand in thinned:
            key = (round(cand["pos"][0], 6), round(cand["pos"][1], 6))
            if key in have:
                continue  # it got a Street View verification already
            row = {"lat": key[0], "lon": key[1], "yaw": cand["yaw"], "panoid": None,
                   "z": 0.0, "sky_rmse": cand.get("sky_rmse"), "consistency": 0,
                   "score": 0.0, "no_pano": True, "verdict": "NONE",
                   "raw_quality": None, "coverage": None, "inlier_ratio": None}
            if len(ranking) < 40:  # keep every candidate, but only render the first ones
                try:
                    overlay = render_skyline(args.image, row["lat"], row["lon"], row["yaw"],
                                             args.crest_fov or 70, dem="srtm")
                    row["overlay_rmse_deg"] = overlay.get("rmse_deg")
                    row["overlay_rmse_px"] = overlay.get("rmse_px")
                    if row["overlay_rmse_deg"] is not None and row["overlay_rmse_deg"] <= 1.0:
                        row["verdict"] = "LEAD"
                except Exception as exc:
                    row["overlay_error"] = str(exc)[:120]
            ranking.append({"rank": len(ranking) + 1, **row})
    top = ranking[0] if ranking else {}
    counts = {name: sum(1 for row in ranking if row["verdict"] == name)
              for name in ("FOUND", "LEAD", "NONE")}
    summary = (f"{top.get('verdict', 'NONE')}: margin {top.get('margin')}, "
               f"false level {top.get('false_level')}, z {top.get('z')}, "
               f"two-view {top.get('neighbour_score')}; "
               f"{counts['FOUND']} FOUND, {counts['LEAD']} LEAD, {counts['NONE']} NONE; "
               f"{stages['raw_candidates']} candidates -> {stages['after_sky']} sky-thinned -> "
               f"{stages['fetched_views']} matched -> {len(ranked)} verified")

    solve_path = os.path.join(args.out, "solve.json")
    report_path = os.path.join(args.out, "REPORT.md")
    with open(solve_path, "w") as handle:
        json.dump({"image": args.image, "bbox": args.bbox, "context": context,
                   "summary": summary, "stages": stages,
                   "median": round(median, 2), "mad": round(mad, 2),
                   "rows": ranking}, handle, indent=2)
    with open(report_path, "w") as handle:
        handle.write(f"# Solve report\n\n{args.image} in {args.bbox}\n\n{summary}\n\n")
        handle.write("| rank | lat | lon | yaw | panoid | z | qual | cov | ratio | sky_rmse | cons | score | verdict |\n")
        handle.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for row in ranking[:args.top]:
            handle.write(f"| {row['rank']} | {row['lat']} | {row['lon']} | {row['yaw']} | "
                         f"{row['panoid']} | {row['z']} | {row['raw_quality']} | "
                         f"{row['coverage']} | {row['inlier_ratio']} | {row['sky_rmse']} | "
                         f"{row['consistency']} | {row['score']} | {row['verdict']} |\n")
    return {"image": args.image, "bbox": args.bbox, "summary": summary,
            "stages": stages, "median": round(median, 2), "mad": round(mad, 2),
            "stage_a": len(views), "stage_b": result["deep"],
            "device": result["device"], "solve": solve_path, "report": report_path,
            "top": ranking[:args.top]}, None


def cmd_sites(args):
    from .sites import sites
    result = sites(args.image, out=args.out, page=args.page, ris_json=args.ris_json,
                   max_sites=args.max_sites, per_site=args.per_site,
                   radius=args.radius, backend=args.backend,
                   query_limit=args.query_limit, max_geocodes=args.max_geocodes)
    if "error" in result:
        return result, None
    return result, result["table"]


def cmd_geocode_name(args):
    from .sites import geocode_name
    return geocode_name(args.query, limit=args.limit, photon=True), None


def cmd_country(args):
    import json
    from .clues.country import CountrySession
    from .util import record_orientation, upright_path
    session = CountrySession()
    results = {}
    turned = {}
    try:
        for image in args.images:  # keys stay the given paths; the model sees upright pixels
            seen = upright_path(image)
            results[image] = session.rank(seen, top=max(args.top, COVERED_SEARCH_ROWS),
                                          hierarchy=not args.no_hierarchy)
            decision = results[image].get("orientation") or {}
            if decision.get("rotate"):
                # the ranking already used the upright view; later tools follow the record
                record_orientation(seen, decision)
                turned[image] = {
                    "rotate": decision["rotate"], "margin": decision.get("margin"),
                    "note": (f"stored turned: rotated {decision['rotate']} degrees "
                             "counter-clockwise it reads as an upright street photo; "
                             "StreetCLIP used that view and every later tool sees it")}
    finally:
        session.close()
    errors = {image: reply["error"] for image, reply in results.items() if reply.get("error")}
    if errors and len(errors) == len(results):
        return {"error": next(iter(errors.values()))}, None
    if args.out:
        payload = {}
        for image, reply in results.items():
            key = os.path.splitext(os.path.basename(image))[0]
            payload[key] = [[row["country"], row["prob"]]
                            for row in (reply.get("countries") or [])[:args.top]]
        with open(args.out, "w") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
    ranked = {image: [{**row, "rank": index + 1}
                      for index, row in enumerate(reply.get("countries") or [])]
              for image, reply in results.items()}
    known = {}  # one lookup per city point, across the photos of a batch
    checked = mark_street_view([row for rows in ranked.values() for row in rows[:args.top]],
                               known)
    for rows in ranked.values():
        checked = look_below(rows, args.top, known) or checked
    summary = {image: [{key: value for key, value in row.items() if key != "rank"}
                       for row in rows[:args.top]] for image, rows in ranked.items()}
    covered = {image: below for image, rows in ranked.items()
               if (below := covered_below(rows, args.top))}
    scans = {image: line for image, rows in summary.items()
             if (line := scan_line(image, rows + covered.get(image, [])))} if checked else {}
    return {"count": len(results), "out": args.out, "top": summary,
            **({"errors": errors} if errors else {}),
            **({"orientation": turned} if turned else {}),
            **({"street_view": STREET_VIEW_NOTE} if checked else {}),
            **({"covered": covered, "covered_note": COVERED_NOTE} if covered else {}),
            **({"scan": scans, "scan_note": SCAN_LINE_NOTE} if scans else {}),
            "disclaimer": "zero-shot StreetCLIP estimate, not ground truth"}, None


COUNTRY_SV_RADIUS_M = 3000
# A benchmark photo (2026-12-11): three brains picked one of three look-alike islands by eye
# and solved it (one with no coverage; one 574 km off); a scan of the covered city points
# ranked the right one first (0.123 vs 0.113), its top panorama 18 km from the place
SCAN_LINE_ROWS = 4
SCAN_LINE_NOTE = ("scan: a ready command over the city points that have official Street "
                  "View, to rank the candidate countries by look before choosing one")


# A benchmark photo (2026-12-12): StreetCLIP's top five had no official coverage and the
# right country was sixth; among the covered rows of its top 30 it was first (and 4th of
# 12 on two other photos, from 11th and 18th). Its city point was 209 km from the place,
# the claimed uncovered country's 1,959-3,084 km.
COVERED_SEARCH_ROWS = 30
COVERED_NOTE = ("covered: the next countries in StreetCLIP's top 30 whose city point has "
                "official Street View (rank: place in that list); the scan line takes "
                "covered rows in rank order")


LOOKUP_BATCH = 8  # the lookups run 8 at a time


def look_below(rows, top, known):
    """Look up the rows below ``top`` a batch at a time until the scan line is full (code
    review, 2026-12-12: all 30 rows of every photo were looked up, 6x the calls)."""
    room = SCAN_LINE_ROWS - on_scan_line(rows[:top])
    checked = False
    for start in range(top, len(rows), LOOKUP_BATCH):
        if room <= 0:
            break
        batch = rows[start:start + LOOKUP_BATCH]
        checked = mark_street_view(batch, known) or checked
        room -= sum(1 for row in batch if row.get("street_view"))
    return checked


def covered_below(rows, top):
    """The covered rows ranked below ``top``, as many as the scan line can still take."""
    room = SCAN_LINE_ROWS - on_scan_line(rows[:top])
    below = [{key: row.get(key) for key in ("rank", "country", "prob", "lat", "lon")}
             for row in rows[top:] if row.get("street_view")]
    return below[:max(room, 0)]


def _scannable(row):
    """A row the scan line takes: a city point not known to lack coverage (covered, or a
    failed lookup)."""
    return (row.get("street_view") is not False
            and row.get("lat") is not None and row.get("lon") is not None)


def on_scan_line(rows):
    """How many of these rows the scan line takes (looked-up rows only)."""
    return sum(1 for row in rows if "street_view" in row and _scannable(row))


def scan_line(image, rows):
    """A scan command over the covered city points of these StreetCLIP rows, else None."""
    cells = [f"--cell {row['lat']:.4f},{row['lon']:.4f}" for row in rows if _scannable(row)]
    return f"scan {image} " + " ".join(cells[:SCAN_LINE_ROWS]) if cells else None
STREET_VIEW_NOTE = (f"street_view: an official Google panorama within {COUNTRY_SV_RADIUS_M} m "
                    "of the country's city point (false: none there, often none in the "
                    "country; a photo with Google's Street View watermark is rarely from it; "
                    "null: the lookup failed)")


def mark_street_view(rows, known=None):
    """Set ``street_view`` on each row with a city point. A benchmark photo (2026-12-11):
    StreetCLIP's first country for a Street View photo had no official coverage, and the
    brain answered it; the place was in its second country, 537 km away."""
    from concurrent.futures import ThreadPoolExecutor
    from .providers.streetview_web import find_official
    known = {} if known is None else known  # (lat, lon) -> street_view, shared by callers
    todo = [row for row in rows if isinstance(row, dict)
            and row.get("lat") is not None and row.get("lon") is not None]

    def point(row):
        return round(float(row["lat"]), 4), round(float(row["lon"]), 4)
    fresh = list({point(row) for row in todo} - set(known))

    def one(key):
        try:
            found = find_official(key[0], key[1], radius=COUNTRY_SV_RADIUS_M)
        except Exception:  # a lookup failure is unknown, never "no coverage"
            found = {"error": "lookup failed"}
        known[key] = None if found.get("error") else bool(found.get("panoid"))
    if fresh:
        with ThreadPoolExecutor(min(LOOKUP_BATCH, len(fresh))) as pool:
            list(pool.map(one, fresh))
    for row in todo:
        row["street_view"] = known[point(row)]
    return bool(todo)


def cmd_corridor(args):
    from .corridor import corridor
    if (args.lat is None) != (args.lon is None):
        return {"error": "corridor needs both --lat and --lon (or neither, with --clue)"}, None
    clues = [text.strip() for text in (args.clue or []) if text and text.strip()]
    if args.lat is None and not clues:
        return {"error": "corridor needs --clue SIGN_TEXT or --lat/--lon"}, None
    kinds = args.kind or ["railway=halt", "railway=station"]
    countries = [code.strip().upper() for value in (args.country or [])
                 for code in value.split(",") if code.strip()]  # "CZ, SK" -> CZ, SK
    return corridor(args.image, clue=clues, kinds=kinds, countries=countries or None,
                    lat=args.lat, lon=args.lon, radius_km=args.radius_km, out=args.out,
                    max_sites=args.max_sites, top_sites=args.top_sites,
                    budget_s=args.budget, use_ocr=not args.no_ocr,
                    line_walk=not args.no_line_walk,
                    log=lambda line: print(line, file=sys.stderr, flush=True)), None


def cmd_session(args):
    from .agent.session import cmd_session as run
    return run(args)


def _exit_on_sigterm():
    """SIGTERM (a benchmark's group kill) becomes SystemExit, so the agent's ``finally``
    blocks run and release what they hold instead of dying mid-step."""
    import signal
    import threading
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))


# the first look with --llm claude, whatever model drives the tools: see agent/estimate.py
FIRST_LOOK_MODEL = "sonnet"
LOOK_HELP = ("the model that looks at the photo before any tool runs. "
             f"Default with --llm claude: {FIRST_LOOK_MODEL}; with another backend ")
PICTURES_MAX = 8  # of one place, in one question
PANORAMA_WIDTH = 4480  # of the 360 degrees: a view of 90 degrees gets its 1120 pixels


def look_model(look, llm):
    """The model of the first look: --look, else the backend's default; None for none."""
    name = (look or (FIRST_LOOK_MODEL if llm == "claude" else "")).strip()
    return None if name in ("", "none") else name


def cmd_agent(args):
    from .agent import make_llm, reverse_geocoder_cached, run_agent
    _exit_on_sigterm()
    from .agent.registry import brain_registry
    vision = not args.text_only  # the brain sees the photo unless --text-only
    # The tools get the original (exif reads it); the executor makes it upright per call.
    def model(name):
        return make_llm(args.llm, model=name, base_url=args.base_url, key_env=args.key_env,
                        timeout=args.llm_timeout, vision=vision, out=args.out)
    llm = model(args.model)
    name = look_model(args.look, args.llm)
    looker = model(name) if name else None
    if not looker and args.func is cmd_locate:
        if args.look:
            raise ValueError("locate rests on a look at the photo: name a model in --look")
        looker = llm  # so the brain takes it
    program = getattr(looker, "binary", None)
    if program and not shutil.which(program):  # said at once, not after minutes of tools
        raise ValueError(f"{program} is not installed, and the first look at the photo needs it: "
                         "install it (README, Quick start) or name another backend in --llm")
    if looker and args.llm == "session":
        raise ValueError("with --llm session the session itself looks: use agent, no --look")
    final = run_agent(
        args.image, args.out, max_steps=args.max_steps, llm=llm,
        registry=brain_registry(vision=vision), max_seconds=args.max_seconds,
        tool_timeout=args.tool_timeout,
        reverse_geocoder=reverse_geocoder_cached,
        prelude=tuple(part.strip() for part in args.prelude.split(",") if part.strip()),
        log=lambda line: print(line, file=sys.stderr, flush=True), vision=vision,
        inventory=vision and not args.no_inventory, looker=looker,
        others=getattr(args, "others", ()), hint=getattr(args, "hint", None))
    return final, None


def _position_first(photos):
    """The photos, one that holds its own GPS position first: the tools read the first only."""
    from itertools import combinations
    from .agent.loop import evidence_from
    from .clues.exif import read
    from .util import haversine_km
    spots = []
    for photo in photos:
        try:
            told = read(photo)
        except Exception as exc:  # too large, damaged: not every message names the file
            raise ValueError(str(exc) if photo in str(exc) else f"{photo}: {exc}") from exc
        spots.append([(spot["lat"], spot["lon"]) for spot in evidence_from("exif PHOTO", told)])
    apart = max((haversine_km(*one, *other) for one, other in combinations(sum(spots, []), 2)),
                default=0)
    if apart > 1:
        raise ValueError(f"by the GPS positions in them these photos were taken {apart:,.1f} km "
                         "apart: `locate` takes photos of one place, at most 1 km from each other")
    return [photo for _spot, photo in sorted(zip(spots, photos), key=lambda pair: not pair[0])]


def _pictures(photos, out):
    """The pictures to look at: a 360 degree panorama becomes four normal views (under
    OUT/photos), the first of which keeps the position the camera wrote into the panorama."""
    from PIL import Image
    from .agent.vision import PHOTOS_DIR
    from .clues.exif import read
    from .providers.photospheres import cut_views, panorama_in
    pictures = []
    for number, photo in enumerate(photos, 1):
        panorama = panorama_in(photo)
        if not panorama:
            pictures.append(photo)
            continue
        folder, name = os.path.join(out, PHOTOS_DIR), f"panorama{number}"
        os.makedirs(folder, exist_ok=True)
        panorama.thumbnail((PANORAMA_WIDTH, PANORAMA_WIDTH))
        panorama.save(os.path.join(folder, name + ".png"))
        views = [view["file"] for view in cut_views(
            os.path.join(folder, name + ".png"), {"id": name}, folder, yaws=4, fov=90.0,
            pitches=(0.0,), size=(1120, 840))]
        spot = read(photo).get("gps") or {}
        if "lat" in spot and "lon" in spot:
            tags = Image.Exif()
            tags.get_ifd(0x8825).update({1: "NS"[spot["lat"] < 0], 2: (abs(spot["lat"]), 0, 0),
                                         3: "EW"[spot["lon"] < 0], 4: (abs(spot["lon"]), 0, 0)})
            with Image.open(views[0]) as view:
                view.load()
                view.save(views[0], quality=92, exif=tags)
        pictures += views
    if len(pictures) > PICTURES_MAX:
        raise ValueError(f"{len(pictures)} pictures to look at; at most {PICTURES_MAX} pictures "
                         "of one place (a panorama counts as four)")
    return pictures


def cmd_locate(args):
    """Photos of one place in, one place out, with nobody driving: `agent` with the measured
    defaults."""
    import datetime
    from . import answer
    from .util import cache_dir
    args.photos = _position_first([os.path.join(".", photo) if photo.startswith("-") else photo
                                   for photo in args.photos])  # no option to the tools
    if not args.out:  # every run its own folder: an earlier answer is never overwritten
        stem = os.path.splitext(os.path.basename(args.photos[0]))[0]
        now = datetime.datetime.now()
        args.out = cache_dir("locate", f"{stem}-{now:%Y%m%d-%H%M%S-%f}")
    args.image, *args.others = _pictures(args.photos, args.out)
    if args.quick:
        args.max_steps, args.prelude, args.no_inventory = 0, "exif", True
    final, _text = cmd_agent(args)
    try:
        shown = f"page: {answer.write(final, 1 + len(args.others))}"
    except Exception as exc:  # whatever is wrong with it, the answer itself is printed below
        shown = f"no answer page: {exc}"
    return final, f"{answer.as_text(answer.summary(final))}\n{shown}"


def cmd_mcp(args):
    from .mcp import serve
    build_parser().parse_args(["locate", "PHOTO", *args.options])  # a wrong one ends it now
    _exit_on_sigterm()
    with contextlib.suppress(KeyboardInterrupt):
        serve(sys.stdin, sys.stdout, args.options)
    sys.exit()  # `main` would print a result among the messages


def cmd_clues_to_countries(args):
    from .clues.countries import clues_to_countries, parse_facts
    return clues_to_countries(parse_facts(args.facts, args.fact)), None


def cmd_country_tips(args):
    from .clues.countries import country_tips
    return country_tips(args.codes, limit=args.limit), None


def cmd_clue_search(args):
    from .clues.countries import clue_search_many
    return clue_search_many(args.query, top=args.top), None


def cmd_coverage(args):
    import random
    from .providers.streetview_web import coverage_panos, find
    south, west, north, east = (float(value) for value in args.bbox.split(","))
    panos = coverage_panos(args.bbox, zoom=args.zoom)
    pano_ids = {pano["panoid"] for pano in panos}
    rng = random.Random(args.seed)
    total, hits, no_pano = 0, 0, 0
    misses = []
    for _ in range(args.samples):
        lat, lon = rng.uniform(south, north), rng.uniform(west, east)
        meta = find(lat, lon, 50)
        if not meta.get("panoid"):
            no_pano += 1
            continue
        total += 1
        if meta["panoid"] in pano_ids:
            hits += 1
        elif len(misses) < 20:
            nearest = min((haversine_km(meta["lat"], meta["lon"], p["lat"], p["lon"]) * 1000
                           for p in panos), default=float("inf"))
            misses.append({"lat": round(meta["lat"], 5), "lon": round(meta["lon"], 5),
                           "nearest_m": round(nearest)})
    fraction = hits / total if total else 0.0
    return {"bbox": args.bbox, "zoom": args.zoom, "tile_panos": len(panos),
            "samples": args.samples, "panos_found": total,
            "no_pano_at_point": no_pano, "covered": hits,
            "coverage": round(fraction, 3), "target": 0.95,
            "pass": fraction >= 0.95, "misses": misses}, None


def cmd_plate(args):
    from .clues.countries import clues_to_countries, plate_countries
    from .clues.plate import match
    result = match(args.plate)
    districts = result.pop("districts", None)
    result["clue_ranking"] = clues_to_countries(
        [["plate_format", args.plate]])["ranking"][:5]
    result["covers"] += (f". `clue_ranking`: only {', '.join(plate_countries())}, by the usual "
                         "format as it is written, with its spaces and dashes")
    if districts:   # last: what a brain is shown of the older keys stays as it was, to the letter
        result["districts"] = districts
    return result, None


def cmd_word_hint(args):
    from .clues.countries import clues_to_countries
    from .clues.vocab import hint
    result = hint(args.text)
    result["clue_ranking"] = clues_to_countries(
        [["language", "es"], ["street_word", args.text]])["ranking"][:5]
    return result, None


def cmd_triage(args):
    from .clues.plate import match
    from .clues.vocab import hint
    scores = {}
    evidence = []
    if args.plate:
        plate = match(args.plate)
        for candidate in plate["candidates"]:
            scores[candidate["country"]] = scores.get(candidate["country"], 0) + 2
        evidence.append({"source": "plate", "plate": args.plate,
                         "result": plate["candidates"]})
    text = " ".join(args.text or [])
    if text:
        vocab = hint(text)
        for row in vocab["ranking"]:
            scores[row["country"]] = scores.get(row["country"], 0) + row["score"]
        evidence.append({"source": "vocabulary", "text": text,
                         "result": vocab["ranking"]})
    ranking = sorted(scores.items(), key=lambda kv: -kv[1])
    return {"evidence": evidence,
            "ranking": [{"country": country, "score": score} for country, score in ranking],
            "disclaimer": "heuristic aggregation only: confirm with imagery"}, None


POINT_BONUS = 1.5  # a name geocoded to a specific feature counts this much more


def _names_and_places(texts, no_geocode=False, top=15, geocode_top=5):
    """Recurring proper names in result titles, the top ones geocoded (unverified)."""
    from .names import proper_names
    names = proper_names(texts, top=top)
    places = []
    if not no_geocode:
        from .sites import geocode_name, is_point_feature
        for entry in names[:geocode_top]:
            hits = (geocode_name(entry["name"]).get("hits") or [])
            best = hits[0] if hits else {}
            places.append({**entry, "lat": best.get("lat"), "lon": best.get("lon"),
                           "label": best.get("label"), "source": best.get("source"),
                           "point_feature": is_point_feature(best)})
        # a name that geocodes to a point feature beats an admin boundary named about as
        # often, never one named far more often: a user photo's pages put a site's
        # office (a point) above the town named twice as often
        # a name with no geocode hit is no place: last
        places.sort(key=lambda row: (row.get("lat") is None, -(row.get("score") or 0)
                                     * (POINT_BONUS if row.get("point_feature") else 1.0)))
    return names, places


def _lens_lower_half(image, out, wait):
    """Lens on the photo's lower half, compact: the whole photo finds what is famous in it
    (a skyline seen from many places), the foreground (roofs, shopfronts, signs) is where
    the camera stood. A rooftop photo (2026-12-18): the whole photo led the brain to a
    rooftop 870 m off; the lower half's titles named the block 165 m from the spot. Its
    single words geocode badly (a village abroad, another continent): no places, the
    brain geocodes a title's place itself."""
    from PIL import Image
    from .providers.ris_lens import search
    from .util import upright
    folder = os.path.join(out, "lower_half")
    crop = os.path.join(folder, "lower_half.jpg")
    try:
        os.makedirs(folder, exist_ok=True)
        with Image.open(image) as photo:
            photo = upright(photo).convert("RGB")
            photo.crop((0, photo.height // 2, photo.width, photo.height)).save(crop, quality=95)
        found = search(crop, folder, wait=wait)
    except Exception as exc:  # the photo's own results stand without it
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    if found.get("status") != "ok":  # a captcha page explains itself in its note
        return {"status": found.get("status"),
                "error": str(found.get("error") or found.get("note") or "")[:200]}
    titles = [row["title"] for row in found.get("rows") or []  # pages: Vision lists its
              if row.get("title") and row.get("kind") in ("page", "best_guess")]  # labels too
    names, _places = _names_and_places(titles, True)
    return {"names": [name["name"] for name in names[:5]],
            "titles": [title[:70] for title in titles[:6]]}


def cmd_lens(args):
    from urllib.parse import urlparse
    from .providers.ris_lens import search
    from .util import cache_dir
    out = args.out or cache_dir("scratch", "lens",
                                os.path.splitext(os.path.basename(args.image))[0])
    result = search(args.image, out, wait=args.wait)
    if result.get("status") != "ok":
        return {key: result.get(key) for key in
                ("status", "engine", "error", "note", "page", "json") if result.get(key)}, None
    rows = result.get("rows") or []
    # entity and best-guess labels are Google's own names for the scene: weight them in
    texts = [row["title"] for row in rows if row.get("title")]
    names, places = _names_and_places(texts, args.no_geocode)
    lower = ({"status": "skipped", "note": "the person route solves one page per search"}
             if result.get("engine") == "lens-chrome" and not result.get("cached")
             else _lens_lower_half(args.image, out, args.wait))
    # decision fields first: the agent loop prints a prelude result's first 2500 chars
    # as they come (30 page rows, ~12 KB, hid everything after them)
    return {"status": "ok", "engine": result.get("engine"), "json": result.get("json"),
            **({"cached": result["cached"]} if result.get("cached") else {}),
            "best_guess": [row["title"] for row in rows if row.get("kind") == "best_guess"],
            "candidate_places": places, "lower_half": lower, "name_frequencies": names,
            "entities": [{"name": row["title"], "score": row.get("score")}
                         for row in rows if row.get("kind") == "entity"][:15],
            "attribution_note": "page titles, entities and page text (Google's AI overview "
                                "included) are unverified attribution: they propose "
                                "hypotheses, they never confirm a place",
            **({"page_text": result["text"][:2000]} if result.get("text") else {}),
            "images": (result.get("images") or [])[:20],
            "pages": [{"title": row.get("title"), "domain": urlparse(row["url"]).netloc,
                       "url": row["url"], "full_match": row.get("full_match")}
                      for row in rows if row.get("kind") == "page" and row.get("url")][:30]}, None


def cmd_wise(args):
    from .providers.wise import search
    from .util import cache_dir
    out = args.out or cache_dir("scratch", "wise",
                                os.path.splitext(os.path.basename(args.image))[0])
    result = search(args.image, out, top=args.top)
    if result.get("status") != "ok":
        return {key: result.get(key) for key in
                ("status", "engine", "error", "json") if result.get(key)}, None
    # clusters and names first: an agent reads a truncated summary; all rows are in wise.json
    view = {"table": result["table"], "status": "ok", "engine": "wise",
            "clusters": result["clusters"][:8],
            "place_names": [entry["name"] for entry in result["place_names"]][:15],
            "rows": [{key: row.get(key) for key in ("rank", "distance", "title", "lat", "lon")
                      if row.get(key) is not None} for row in result["rows"][:12]],
            "geotagged": result["geotagged"], "query_seconds": result["query_seconds"],
            "commons_seconds": result["commons_seconds"], "json": result["json"],
            "note": result["note"]}
    if result.get("commons_error"):
        view["commons_error"] = result["commons_error"]
    return view, result["table"]


def cmd_ris(args):
    from urllib.parse import urlparse
    from .providers.ris_yandex import parse_results, search, similar_rows
    from .sites import ris_rows_from_html
    from .util import cache_dir
    out = args.out or cache_dir("scratch", "ris",
                                os.path.splitext(os.path.basename(args.image))[0])
    os.makedirs(out, exist_ok=True)
    if args.page:
        status = {"status": "ok", "page": args.page}
        with open(args.page, encoding="utf-8", errors="replace") as handle:
            html = handle.read()
    else:
        status = search(args.image, out)
        if status["status"] != "ok":
            return status, None
        with open(status["page"], encoding="utf-8", errors="replace") as handle:
            html = handle.read()
    rows = parse_results(html)
    details = []
    for row in rows:
        url = row.get("page") or row.get("url")
        details.append({"title": row.get("title"),
                        "domain": urlparse(url).netloc if url else None,
                        "page": row.get("page"), "image_url": row.get("url")})
    texts = [row.get("title") for row in ris_rows_from_html(html)
             if row.get("title")]  # titles only: descriptions are page noise
    names, places = _names_and_places(texts, args.no_geocode)
    from . import ris_rows
    from .ris_rows import compact_rows, stderr_log
    if not args.match:
        result = {"status": status["status"], "page": status["page"], "rows": len(rows),
                  "row_details": details, "name_frequencies": names,
                  "candidate_places": places, "downloaded": 0, "top": []}
        commons = [row for row in ({**row, "row": index} for index, row
                                   in enumerate(similar_rows(html), 1))
                   if row["row"] <= ris_rows.COMMONS_TOP and ris_rows.commons_file(row.get("url"))]
        if not commons:
            return result, None
        # the Commons files among the top rows only (no counts: the page was not matched)
        try:
            matched = ris_rows.match_rows(args.image, commons[:ris_rows.COMMONS_MAX], out,
                                          limit=ris_rows.COMMONS_MAX, backend=args.backend,
                                          geocode=not args.no_geocode, log=stderr_log)
        except Exception as exc:  # the page's names stand without the check
            error = f"Commons check: {type(exc).__name__}: {exc}"[:300]
            return {**result, "errors": [error]}, None
        return {"status": result["status"], "page": result["page"],
                "table": matched["table"], "leads": matched["leads"],
                "errors": matched["errors"], **result,
                "downloaded": matched["counts"]["downloaded"],
                "top": compact_rows(matched["rows"])}, None
    # the top similar-image rows against the query: downloaded under OUT/rows, ranked by the
    # matcher, verify_pair on the best; a same_place row whose text geocodes is a lead
    match_rows = ris_rows.match_rows
    matched = match_rows(args.image, similar_rows(html), out, limit=args.max_images,
                         backend=args.backend, geocode=not args.no_geocode, log=stderr_log)
    # the table first: an agent reads this result cut at a few thousand characters
    return {"status": status["status"], "page": status["page"], "rows": len(rows),
            "table": matched["table"], "leads": matched["leads"],
            "counts": matched["counts"], "errors": matched["errors"],
            "timings": matched["timings"], "top": compact_rows(matched["rows"]),
            "downloaded": matched["counts"]["downloaded"],
            "name_frequencies": names, "candidate_places": places,
            "row_details": details}, None


def _solve_candidates(args, stages):
    """Candidate viewpoints for solve --landmark: landmark-derived street candidates."""
    if args.landmark_px is None:
        raise ValueError("--landmark needs --landmark-px")
    from .providers.landmark import candidates_for_solve, px_offset_deg
    landmark = tuple(float(value) for value in args.landmark.split(","))
    offset = px_offset_deg(args.landmark_px, args.axis_px, args.lm_fov, args.width)
    stages["landmark_offset_deg"] = round(offset, 2)
    return candidates_for_solve(landmark, offset, args.bbox, tol=args.lm_tol,
                                dmin=args.lm_dmin, dmax=args.lm_dmax)


def cmd_render_skyline(args):
    from .render import render_skyline
    lat, lon = (float(value) for value in args.at.split(","))
    result = render_skyline(args.image, lat, lon, args.heading, args.fov,
                            out_path=args.out, dem=args.dem)
    if getattr(args, "peaks", False) and "error" not in result:
        from .peaks import draw_peak_labels, peak_table
        table = peak_table(args.image, lat, lon, args.heading,
                           result["fit"]["fov_fitted_deg"])
        result["peaks"] = table["peaks"][:20]
        if args.out:
            result["peaks_overlay"] = draw_peak_labels(
                args.image, table, os.path.dirname(args.out) or ".")
    return result, None


def cmd_photospheres(args):
    """User photospheres near a point; with IMAGE, the nearest ones checked against it."""
    from .providers import photospheres
    from .util import cache_dir
    image = getattr(args, "image", None)
    if image and not os.path.isfile(image):
        return {"error": f"cannot read {image}"}, None
    radius = min(args.radius_m, photospheres.RADIUS_MAX_M)
    panos, failed = photospheres.find(args.lat, args.lon, radius_m=radius)
    missing = (f"{failed} sphere lookups got no answer: spheres there may be missing"
               if failed else "")
    errors = [missing] if missing else []
    rows = []
    for pano in photospheres.nearest(panos, args.lat, args.lon):
        entry = {key: pano.get(key) for key in ("id", "lat", "lon", "date", "heading", "size")}
        if args.out or image:
            path = None
            try:
                path = photospheres.download_equirect(pano)
                entry["views"] = photospheres.cut_views(
                    path, pano, os.path.join(args.out or cache_dir("photospheres"), pano["id"]))
            except Exception as exc:  # one broken sphere: the others still count
                errors.append(f"sphere {pano['id']}: {type(exc).__name__}: {exc}"[:200])
                if path and os.path.exists(path):
                    os.remove(path)  # an unreadable download is fetched again next time
                continue
            entry["equirect"] = path
        rows.append(entry)
    result = {"center": [args.lat, args.lon], "radius_m": radius, "count": len(panos)}
    if not image:
        return {**result, "panos": rows, "errors": errors}, None
    checked = photospheres.check(image, rows)
    passed = len(checked["leads"])
    reach = max((photospheres.metres(row, args.lat, args.lon) for row in rows), default=0)
    lines = [f"photospheres: {len(panos)} found, {len(rows)} checked, out to "
             f"{reach:.0f} m, {passed} "
             "passed verify_pair (a pass is a LEAD at that sphere: one photo, rivals unscored)"
             + (f"; {missing}" if missing else "")]
    for row in checked["rows"][:5]:
        same = {True: "yes", False: "no"}.get(row.get("same_place"), "-")
        lines.append(f"sphere {row['id']} {row['lat']:.6f},{row['lon']:.6f} {row.get('date')} "
                     f"frac50 {row['frac50']} same {same}"
                     f"{' (on a vehicle)' if row.get('band') == 'vehicle' else ''} "
                     f"view {row['view']}")
    return {**result, "checked": len(rows), "table": "\n".join(lines),
            "errors": errors + checked["errors"], "leads": checked["leads"]}, None


def cmd_refphotos(args):
    from .providers.refphotos import refphotos
    sources = tuple(args.sources.split(",")) if args.sources else ("commons", "camptocamp")
    rows = refphotos(args.lat, args.lon, radius_m=args.radius_m, sources=sources,
                     limit=args.limit, out=args.out)
    return {"lat": args.lat, "lon": args.lon, "radius_m": args.radius_m,
            "count": len(rows), "rows": rows}, None


def cmd_peaks(args):
    from .peaks import draw_peak_labels, peak_table
    table = peak_table(args.image, args.lat, args.lon, args.heading, args.fov,
                       radius_km=args.radius_km)
    if args.out and args.image:
        table["overlay"] = draw_peak_labels(args.image, table, args.out)
    return table, None


def cmd_refsheet(args):
    from .visual import refsheet
    try:
        result = refsheet(args.image, args.refs, out=args.out, labels=args.labels,
                          scores=args.scores, source=args.source, top=args.top)
    except ValueError as exc:
        return {"error": str(exc)}, None
    return result, result["table"]


def cmd_footprints(args):
    from .visual import OverpassReplyError, footprints
    try:
        result = footprints(at=args.at, radius=args.radius, bbox=args.bbox, out=args.out,
                            top=args.top)
    except (ValueError, OverpassReplyError) as exc:  # bad box, or no usable Overpass reply
        return {"error": str(exc)}, None
    return result, result["table"]


# terrain-locate: FOV sweep on a geometric ladder (worker spec terrain4) and the minimum
# angular relief a query skyline needs before a fit may count (spec terrain6/7)
FOV_LADDER = (12, 14, 17, 20, 24, 29, 35, 42, 50, 60, 72, 86)
MIN_RELIEF_DEG = 1.5


def _judge_overlay(image, cand):
    """Fitted-overlay residual normalised by the query skyline's angular relief."""
    from .render import render_skyline
    row = dict(cand)
    try:
        overlay = render_skyline(image, cand["lat"], cand["lon"], cand["heading"],
                                 cand["fov"], scale_bounds=(0.85, 1.15),
                                 roll_bounds=(-10.0, 10.0), dem="srtm")
    except Exception as exc:  # DEM/cache problems must not kill the scan
        row.update({"overlay_error": str(exc)[:120], "norm_residual": None})
        return row
    if "error" in overlay:
        row.update({"overlay_error": overlay["error"], "norm_residual": None})
        return row
    relief = overlay.get("photo_relief_deg") or 0.0
    row.update({"relief_deg": relief,
                "rmse_deg": overlay["rmse_deg"], "rmse_px": overlay["rmse_px"],
                "fitted": overlay["fit"], "ground_m": overlay["ground_m"]})
    if relief < MIN_RELIEF_DEG:
        row["norm_residual"] = None
        row["refused"] = "flat skyline: relief below the minimum"
        return row
    row["norm_residual"] = round(overlay["rmse_deg"] / relief, 4)
    return row


def _refine_candidate(image, cand, refine_m=500.0, step_m=100.0, heading_step=1.0):
    """Local search of position (+-refine_m) and heading (+-5 deg) by norm residual."""
    import math
    best = cand
    for dy in range(int(-refine_m), int(refine_m) + 1, int(step_m)):
        for dx in range(int(-refine_m), int(refine_m) + 1, int(step_m)):
            trial = _judge_overlay(image, {
                **cand,
                "lat": cand["lat"] + dy / 111320.0,
                "lon": cand["lon"] + dx / (111320.0 * math.cos(math.radians(cand["lat"])))})
            if trial.get("norm_residual") is not None and (
                    best.get("norm_residual") is None
                    or trial["norm_residual"] < best["norm_residual"]):
                best = trial
    for dh in range(-5, 6):
        trial = _judge_overlay(image, {**best, "heading": (cand["heading"] + dh * heading_step) % 360})
        if trial.get("norm_residual") is not None and (
                best.get("norm_residual") is None
                or trial["norm_residual"] < best["norm_residual"]):
            best = trial
    return best


def _terrain_verdict(best, runner, t1, f, fov_known=True):
    """CONFIRMED-TERRAIN only with a known FOV, a sane fit and a clean margin."""
    sane = bool(best and best.get("fitted")
                and abs(best["fitted"]["roll_deg"]) <= 10.0
                and 0.849 <= best["fitted"]["fov_scale"] <= 1.151)
    if (fov_known and best and best.get("norm_residual") is not None
            and best["norm_residual"] <= t1
            and sane and runner is not None and runner.get("norm_residual") is not None
            and runner["norm_residual"] >= f * best["norm_residual"]):
        return "CONFIRMED-TERRAIN"
    if best and best.get("norm_residual") is not None and best["norm_residual"] <= 2 * t1:
        return "LEAD"
    return "NONE"


# Crestline scores a 250 m grid over the box (2026-12-11): ~9700 km2 (an archipelago) ran
# past the 1200 s tool limit, ~2070 km2 (a valley) took 1270 s with the GPU shared
TERRAIN_MAX_KM2 = 1200.0


def terrain_box_error(bbox):
    """Why a terrain-locate box cannot run, else None."""
    import math
    south, west, north, east = bbox
    if not (south < north and west < east):
        return "--bbox must be S,W,N,E with S < N and W < E"
    middle = math.radians((south + north) / 2)
    area = (north - south) * 111.32 * (east - west) * 111.32 * math.cos(middle)
    if area > TERRAIN_MAX_KM2:
        return (f"--bbox covers ~{area:.0f} km2; terrain-locate searches a 250 m grid and "
                f"takes boxes up to {TERRAIN_MAX_KM2:.0f} km2 (about 0.3 x 0.4 degrees at "
                "45-50 degrees latitude): "
                "pick the most likely part or split it")
    return None


def cmd_terrain_locate(args):
    import time
    from .providers.crestline import locate
    started = time.time()
    bbox = tuple(float(value) for value in args.bbox.split(","))
    refusal = terrain_box_error(bbox)
    if refusal:
        return {"error": refusal}, None
    ladder = ([float(value) for value in args.fov_ladder.split(",")]
              if args.fov_ladder else list(FOV_LADDER))
    exif_fov = None
    try:
        from .clues.exif import read as read_exif
        exif_fov = read_exif(args.image).get("fov_h_deg")
    except Exception:  # EXIF is optional
        exif_fov = None
    fov_known = exif_fov is not None or getattr(args, "fov", None) is not None
    if getattr(args, "fov", None) is not None:
        ladder = [float(args.fov)]
    elif exif_fov is not None:
        ladder = [float(exif_fov)]  # a fixed FOV, not a narrowed ladder
    candidates = []
    per_fov = []
    for fov in ladder:
        result = locate(args.image, bbox, fov=fov, step=args.step, top=10)
        found = result.get("candidates") or []
        per_fov.append({"fov": fov, "ratio": round(float(result.get("confidence_ratio") or 0), 2),
                        "top1": [found[0]["lat"], found[0]["lon"]] if found else None})
        for rank_no, cand in enumerate(found, 1):
            candidates.append({"fov": fov, "crest_rank": rank_no,
                               "crest_ratio": round(float(result.get("confidence_ratio") or 0), 2),
                               "lat": cand["lat"], "lon": cand["lon"],
                               "heading": cand["heading"]})
    scored = [_judge_overlay(args.image, cand) for cand in candidates]
    scored.sort(key=lambda row: row.get("norm_residual") if row.get("norm_residual") is not None else 99)
    refined = [_refine_candidate(args.image, row) for row in scored[:args.refine_top]]
    refined.sort(key=lambda row: row.get("norm_residual") if row.get("norm_residual") is not None else 99)
    best = refined[0] if refined else None
    runner = None
    if best:
        runner = next((row for row in refined[1:]
                       if haversine_km(row["lat"], row["lon"], best["lat"], best["lon"]) > 2.0), None)
    verdict = _terrain_verdict(best, runner, args.t1, args.f, fov_known=fov_known)
    return {"image": args.image, "bbox": list(bbox), "exif_fov": exif_fov,
            "ladder": ladder, "per_fov": per_fov,
            "candidates": len(candidates), "scored": len(scored),
            "verdict": verdict, "t1": args.t1, "f": args.f,
            "margin_factor": (round(runner["norm_residual"] / best["norm_residual"], 2)
                              if best and runner and best.get("norm_residual") else None),
            "best": best, "runner_up_2km": runner,
            "top10": [{k: row.get(k) for k in ("lat", "lon", "heading", "fov", "norm_residual",
                                              "rmse_deg", "relief_deg", "crest_ratio")}
                      for row in refined],
            "seconds": round(time.time() - started, 1)}, None


class _CommaNumberParser(argparse.ArgumentParser):
    """Let values like '-22.5,-60.9,180' parse as values, not options."""

    def _parse_optional(self, arg_string):
        if arg_string.startswith("-") and "," in arg_string:
            try:
                [float(part) for part in arg_string.split(",")]
            except ValueError:
                pass
            else:
                return None
        return super()._parse_optional(arg_string)


def build_parser():
    from .agent.loop import PRELUDE_TOOLS

    parser = _CommaNumberParser(
        prog="geochal",
        description="OSINT geolocation toolkit for an LLM geolocation agent")
    parser.add_argument("--version", action="version", version=f"geochallenge {__version__}")
    parser.add_argument("--json", action="store_true", help="force JSON output")
    parser.add_argument("--pretty", action="store_true",
                        help="indent JSON output (compact by default)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="force JSON output")
    common.add_argument("--pretty", action="store_true", default=argparse.SUPPRESS,
                        help="indent JSON output (compact by default)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("exif", parents=[common], help="read EXIF/GPS/FOV from an image")
    p.add_argument("image")
    p.add_argument("--out", help="extract the embedded preview JPEG into this directory")
    p.set_defaults(func=cmd_exif)

    p = sub.add_parser("ocr", parents=[common], help="extract text, script and licence-plate boxes (RapidOCR)")
    p.add_argument("image")
    p.set_defaults(func=cmd_ocr)

    p = sub.add_parser("crop", parents=[common], help="crop and upscale a region of an image")
    p.add_argument("image")
    p.add_argument("--box", required=True, help="x0,y0,x1,y1")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_crop)

    p = sub.add_parser("osm", parents=[common], help="query OpenStreetMap features around a point")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius", type=int, default=250)
    p.add_argument("--tag", action="append", required=True,
                   help="e.g. amenity=parking, shop, name~Lidl")
    p.add_argument("--named-only", action="store_true",
                   help="keep only features that carry a name tag")
    p.set_defaults(func=cmd_osm)

    p = sub.add_parser("street", parents=[common], help="open street-level imagery near a point (Panoramax)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius", type=int, default=300)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--out", help="folder for the thumbnails of the listed pictures "
                                 "(at most 12), for `match` or `verify`")
    p.set_defaults(func=cmd_street)

    p = sub.add_parser("commons", parents=[common], help="geotagged Wikimedia Commons photos near a point")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius", type=int, default=300)
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_commons)

    p = sub.add_parser("shadow", parents=[common], help="estimate latitude band from a shadow")
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--time", required=True, help="local HH:MM")
    p.add_argument("--utc-offset", type=float, default=0.0, help="hours, e.g. 2 for CEST")
    p.add_argument("--bearing", type=float, required=True,
                   help="compass direction the shadow points to")
    p.add_argument("--ratio", type=float, required=True, help="shadow length / object height")
    p.add_argument("--elev-tol", type=float, default=2.5)
    p.add_argument("--az-tol", type=float, default=10.0)
    p.set_defaults(func=cmd_shadow)

    p = sub.add_parser("shadow-time", parents=[common],
                       help="when a known place threw a shadow on a known date: the time "
                            "windows that fit its bearing, its ratio or both")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--date", required=True, help="YYYY-MM-DD, the day at the place")
    p.add_argument("--utc-offset", type=float, default=None,
                   help="hours, e.g. 2 for CEST: the windows are told in local time too, and "
                        "the day is the local one (without it: the place's day by the sun)")
    p.add_argument("--bearing", type=float, help="compass direction the shadow points to")
    p.add_argument("--ratio", type=float, help="shadow length / object height")
    p.add_argument("--elev-tol", type=float, default=2.5)
    p.add_argument("--az-tol", type=float, default=10.0)
    p.set_defaults(func=cmd_shadow_time)

    p = sub.add_parser("shadow-cross", parents=[common],
                       help="where two shadows of one place at two known UTC times both fit: "
                            "the crossing of their two bands")
    for number in ("1", "2"):
        p.add_argument("--utc" + number, required=True, metavar="TIME",
                       help=f"when shadow {number} was seen, UTC: \"YYYY-MM-DD HH:MM\"")
        p.add_argument("--bearing" + number, type=float, metavar="DEG",
                       help=f"compass direction shadow {number} points to")
        p.add_argument("--ratio" + number, type=float, metavar="RATIO",
                       help=f"shadow {number}: its length / object height")
    p.add_argument("--elev-tol", type=float, default=2.5)
    p.add_argument("--az-tol", type=float, default=10.0)
    p.set_defaults(func=cmd_shadow_cross)

    p = sub.add_parser("reverse", parents=[common], help="reverse geocode a point (Nominatim/OSM)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--zoom", type=int, default=18)
    p.set_defaults(func=cmd_reverse)

    p = sub.add_parser("wikipedia", parents=[common], help="notable Wikipedia articles near a point")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius", type=int, default=1000)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--lang", default="en")
    p.set_defaults(func=cmd_wikipedia)

    p = sub.add_parser("pano", parents=[common],
                       help="keyless Street View panorama metadata at a point")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius", type=int, default=50)
    p.set_defaults(func=cmd_pano)

    p = sub.add_parser("streetview", parents=[common],
                       help="save the official Street View views at a point to look at")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--panoid", help="a panorama id (scan top_pano, solve row, pano)")
    p.add_argument("--yaw", default="0,90,180,270", help="compass headings, e.g. 0,90,180")
    p.add_argument("--fov", type=float, default=90)
    p.add_argument("--radius", type=int, default=100)
    p.add_argument("--out", required=True, help="folder for the views")
    p.set_defaults(func=cmd_streetview)

    p = sub.add_parser("look", parents=[common],
                       help="download Street View views at compass headings")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--yaw", required=True, help="compass heading(s), e.g. 0,90,180")
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--fov", type=float, default=70)
    p.add_argument("--radius", type=int, default=50)
    p.set_defaults(func=cmd_look)

    p = sub.add_parser("match", parents=[common],
                       help="text-only visual match between a photo and candidate images")
    p.add_argument("query")
    p.add_argument("images", nargs="+")
    p.add_argument("--backend", choices=["auto", "roma", "romav2", "loftr", "sift"], default="auto")
    p.set_defaults(func=cmd_match)

    p = sub.add_parser("vpr", parents=[common],
                       help="rank images by MegaLoc place-recognition similarity")
    p.add_argument("query")
    p.add_argument("images", nargs="+")
    p.set_defaults(func=cmd_vpr)

    p = sub.add_parser("verify", parents=[common],
                       help="same-place verification of an image pair (structure-aware)")
    p.add_argument("query")
    p.add_argument("reference", nargs="?")
    p.add_argument("--ref-lat", type=float, help="latitude of the reference image")
    p.add_argument("--ref-lon", type=float, help="longitude of the reference image")
    p.add_argument("--ref-pano", help="Google user photosphere id to verify against")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("render-skyline", parents=[common],
                       help="draw the DEM silhouette over a photo and score it")
    p.add_argument("image")
    p.add_argument("--at", required=True, help="camera lat,lon")
    p.add_argument("--heading", type=float, required=True)
    p.add_argument("--fov", type=float, required=True)
    p.add_argument("--out", help="overlay PNG path")
    p.add_argument("--dem", choices=["srtm", "copernicus"], default="copernicus")
    p.add_argument("--peaks", action="store_true", help="also list named OSM peaks on the horizon")
    p.set_defaults(func=cmd_render_skyline)

    p = sub.add_parser("peaks", parents=[common],
                       help="named OSM peaks on the horizon (line of sight vs the DEM)")
    p.add_argument("image", nargs="?", help="optional photo for x_px and the labelled overlay")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--heading", type=float, required=True)
    p.add_argument("--fov", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=80.0)
    p.add_argument("--out", help="directory for the labelled overlay")
    p.set_defaults(func=cmd_peaks)

    p = sub.add_parser("refsheet", parents=[common],
                       help="contact sheet image: the query next to up to 8 numbered, "
                            "labelled reference photos (letterboxed), plus the label table")
    p.add_argument("image")
    p.add_argument("refs", nargs="*", help="reference images (the first 8 are drawn)")
    p.add_argument("--from", dest="source",
                   help="a tool's output folder: OUT/sites or OUT/corridor (top references "
                        "with site names, frac50 and vf from the saved result) or an image "
                        "folder such as OUT/ris/rows")
    p.add_argument("--labels", help='one short label per REF, "a|b|c"')
    p.add_argument("--scores", help='one score text per REF, "0.0041|0.0007"')
    p.add_argument("--top", type=int, default=8, help="references drawn (at most 8)")
    p.add_argument("--out", help="sheet image path (default with --from: FOLDER/refsheet.jpg)")
    p.set_defaults(func=cmd_refsheet)

    p = sub.add_parser("footprints", parents=[common],
                       help="draw OSM buildings (shaded by building:levels, house numbers), "
                            "roads, railways, water and parks around a point from one "
                            "Overpass query (no map tiles), plus a table of notable buildings")
    p.add_argument("--at", help="centre lat,lon")
    p.add_argument("--radius", type=float, default=400.0,
                   help="metres around --at (<= 750: at most 1.5 km a side)")
    p.add_argument("--bbox", help="south,west,north,east instead of --at (<= 1.5 km a side)")
    p.add_argument("--top", type=int, default=12, help="notable buildings in the table")
    p.add_argument("--out", help="PNG path (default: .cache/scratch/footprints/)")
    p.set_defaults(func=cmd_footprints)

    p = sub.add_parser("photospheres", parents=[common],
                       help="Google user photospheres near a point (equirect + perspective "
                            "views); with IMAGE, checked against the photo")
    p.add_argument("image", nargs="?",
                   help="the query photo: verify the nearest spheres' best views against it")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-m", type=float, default=500.0,
                   help="search radius, at most 1000")
    p.add_argument("--out", help="directory for equirect images and views")
    p.set_defaults(func=cmd_photospheres)

    p = sub.add_parser("refphotos", parents=[common],
                       help="reference photos near a point (Wikimedia Commons, Camptocamp)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-m", type=float, default=2000.0)
    p.add_argument("--sources", help="commons,camptocamp")
    p.add_argument("--limit", type=int, default=100,
                   help="photos at most (default 100; with --out about 2 s each)")
    p.add_argument("--out", help="download the images here, with their list (refphotos.json)")
    p.set_defaults(func=cmd_refphotos)

    p = sub.add_parser("terrain-locate", parents=[common],
                       help="mountain locator: crest FOV ladder judged by the fitted overlay residual")
    p.add_argument("image")
    p.add_argument("--bbox", required=True, help="south,west,north,east")
    p.add_argument("--fov-ladder", help="comma list of FOVs (default: geometric ladder 12..86)")
    p.add_argument("--step", type=float, default=250.0, help="viewpoint grid step in metres")
    p.add_argument("--t1", type=float, default=0.05, help="CONFIRMED norm-residual threshold (provisional)")
    p.add_argument("--f", type=float, default=2.0, help="runner-up margin factor (provisional)")
    p.add_argument("--refine-top", type=int, default=5)
    p.add_argument("--fov", type=float, help="fixed horizontal FOV (marks it known)")
    p.set_defaults(func=cmd_terrain_locate)

    p = sub.add_parser("scan", parents=[common],
                       help="rank candidate tiles by Street View look-alikeness (VPR only)")
    p.add_argument("image")
    p.add_argument("--cell", action="append",
                   help="LAT,LON centre of a 0.12-degree tile; repeat (at most 8)")
    p.add_argument("--area", help="S,W,N,E: the covered 0.12-degree tiles of an area "
                                  "(a box of at most 400 tiles; tiles without coverage are "
                                  "skipped; 16 covered tiles a run, area.more lists ready "
                                  "lines for the rest)")
    p.add_argument("--out", help="folder to save scan.json in (optional)")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("solve", parents=[common],
                       help="match the photo against the Street View panoramas of one tile (FOUND = the place)")
    p.add_argument("image")
    p.add_argument("--bbox", help="south,west,north,east")
    p.add_argument("--near", metavar="LAT,LON",
                   help="instead of --bbox: the tile around this point, searched the more "
                        "thoroughly the nearer to it")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--plate",
                   help="licence plate text for triage context (only with --landmark/--crest)")
    p.add_argument("--text", action="append",
                   help="visible text for triage context, repeatable (only with --landmark/--crest)")
    p.add_argument("--limit", type=int, default=600,
                   help="matcher budget after the sky prior (only with --landmark/--crest)")
    p.add_argument("--top", type=int, default=15,
                   help="rows to print (only with --landmark/--crest)")
    p.add_argument("--step", type=float, default=0.0015,
                   help="skyline grid step in degrees (only with --landmark/--crest/--cities)")
    p.add_argument("--backend", choices=["auto", "roma", "romav2", "loftr", "sift"], default="auto",
                   help="matcher backend (only with --landmark/--crest)")
    p.add_argument("--deep-limit", type=int, default=150,
                   help="LoFTR budget after the SIFT stage (only with --landmark/--crest)")
    p.add_argument("--cities", help="JSON list of {name, bbox}: rank cities by skyline only")
    p.add_argument("--landmark", help="lat,lon of a visible landmark: use landmark streets as candidates")
    p.add_argument("--landmark-px", type=float, help="pixel x of the landmark in the query image")
    p.add_argument("--axis-px", type=float, default=520.0, help="pixel x of the view axis")
    p.add_argument("--lm-fov", type=float, default=65.0, help="horizontal FOV for the pixel offset")
    p.add_argument("--width", type=float, default=1261.0, help="image width in pixels")
    p.add_argument("--lm-tol", type=float, default=3.0, help="landmark offset tolerance in degrees")
    p.add_argument("--lm-dmin", type=float, default=300.0, help="min distance to landmark in metres")
    p.add_argument("--lm-dmax", type=float, default=6000.0, help="max distance to landmark in metres")
    p.add_argument("--crest", action="store_true",
                   help="use Crestline as the wilderness candidate source over --bbox")
    p.add_argument("--crest-fov", type=float, help="horizontal FOV for the Crestline source")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("coverage", parents=[common],
                       help="fraction of Street View panos covered by the candidate set")
    p.add_argument("--bbox", required=True, help="south,west,north,east")
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--zoom", type=int, default=17, help="coverage tile zoom")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("plate", parents=[common],
                       help="which countries a licence-plate format fits: nine of South America, "
                            "and the usual format of six in Europe")
    p.add_argument("plate")
    p.set_defaults(func=cmd_plate)

    p = sub.add_parser("word-hint", parents=[common], help="narrow countries by Spanish vocabulary")
    p.add_argument("text")
    p.set_defaults(func=cmd_word_hint)

    p = sub.add_parser("ris", parents=[common], help="Yandex reverse image search + similar-image ranking")
    p.add_argument("image")
    p.add_argument("--out", help="output directory (default: .cache/scratch/ris/<image>)")
    p.add_argument("--page", help="parse a saved Yandex page.html instead of uploading")
    p.add_argument("--no-geocode", action="store_true",
                   help="skip geocoding the top recurring names")
    p.add_argument("--match", action="store_true",
                   help="also download the top similar-image rows (OUT/rows), rank them with "
                        "the matcher, verify_pair the best and geocode the place text of "
                        "same_place rows (leads, never confirmations)")
    p.add_argument("--max-images", type=int, default=12,
                   help="similar-image rows to download and match with --match")
    p.add_argument("--backend", choices=["auto", "roma", "romav2", "loftr", "sift"], default="auto")
    p.set_defaults(func=cmd_ris)

    # no abbreviations: `--wai 300` would reach the person route past check_command
    p = sub.add_parser("lens", parents=[common], allow_abbrev=False,
                       help="Google reverse image search (Vision Web Detection with "
                            "GOOGLE_VISION_API_KEY; without it Lens in your own Chrome, "
                            "setup.sh --lens-uc, or interactively with --wait N)")
    p.add_argument("image")
    p.add_argument("--out", help="output directory (default: .cache/scratch/lens/<image>)")
    p.add_argument("--no-geocode", action="store_true",
                   help="skip geocoding the top recurring names")
    p.add_argument("--wait", type=int, default=0,
                   help="without GOOGLE_VISION_API_KEY: N > 0 opens Lens in your own Chrome "
                        "(WSL, setup.sh --lens-chrome) and gives you N seconds to solve "
                        "Google's captcha; 0 (default) returns the photo's saved answer, "
                        "else uses the Lens Chrome (setup.sh --lens-uc) when made, else "
                        "sends nothing and reports status unavailable. With the key, N > 0 "
                        "only asks Google again")
    p.set_defaults(func=cmd_lens)

    p = sub.add_parser("wise", parents=[common],
                       help="WISE visual search over Wikimedia Commons (keyless demo service): "
                            "similar photos, their categories and geotag clusters (hints only)")
    p.add_argument("image")
    p.add_argument("--out", help="output directory (default: .cache/scratch/wise/<image>)")
    p.add_argument("--top", type=int, default=50, help="hits to keep (1-100)")
    p.set_defaults(func=cmd_wise)

    p = sub.add_parser("sites", parents=[common],
                       help="RIS place names -> geocode -> Commons photos -> ranked sites")
    p.add_argument("image")
    p.add_argument("--out", help="output directory (photos, sites.json)")
    p.add_argument("--page", help="saved Yandex results HTML")
    p.add_argument("--ris-json", help="output JSON of a previous `ris` run")
    p.add_argument("--max-sites", type=int, default=6)
    p.add_argument("--per-site", type=int, default=8, help="Commons photos per site")
    p.add_argument("--radius", type=int, default=1500, help="Commons search radius (m)")
    p.add_argument("--backend", choices=["auto", "roma", "romav2", "loftr", "sift"],
                   default="auto")
    p.add_argument("--query-limit", type=int, default=30)
    p.add_argument("--max-geocodes", type=int, default=24)
    p.set_defaults(func=cmd_sites)

    p = sub.add_parser("geocode-name", parents=[common],
                       help="coordinates for a place name (Nominatim, then Wikidata, "
                            "then typo-tolerant Photon: fuzzy hits are leads)")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(func=cmd_geocode_name)

    p = sub.add_parser("country", parents=[common],
                       help="StreetCLIP zero-shot country/city estimate")
    p.add_argument("images", nargs="+")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--no-hierarchy", action="store_true",
                   help="skip the per-country city ranking")
    p.add_argument("--out", help="write {stem: [[country, prob], ...]} JSON")
    p.set_defaults(func=cmd_country)

    p = sub.add_parser("clues-to-countries", parents=[common],
                       help="additive country evidence from worldwide clue tables")
    p.add_argument("facts", nargs="?", help="JSON file: {type: value}, [[type, value]] or [\"type=value\"]")
    p.add_argument("--fact", action="append",
                   help="type=value, repeatable; types: script, language, letter, street_word, "
                        "phone, domain, postcode, brand, currency_symbol, plate_format, "
                        "plate_colour, driving_side, road_ref")
    p.set_defaults(func=cmd_clues_to_countries)

    p = sub.add_parser("country-tips", parents=[common],
                       help="GeoGuessr tips that single out each candidate country")
    p.add_argument("codes", nargs="+", help="ISO alpha-2 codes, e.g. MX IN CN")
    p.add_argument("--limit", type=int, default=60)
    p.set_defaults(func=cmd_country_tips)

    p = sub.add_parser("clue-search", parents=[common],
                       help="keyword search over geolocation clue texts (hints only)")
    p.add_argument("query", nargs="+", help="one visual feature per query")
    p.add_argument("--top", type=int, default=3)
    p.set_defaults(func=cmd_clue_search)

    p = sub.add_parser("corridor", parents=[common],
                       help="sign names a place: list every OSM feature of a kind near it, "
                            "fetch reference photos per feature, rank and verify")
    p.add_argument("image")
    p.add_argument("--clue", action="append",
                   help="a town name read on a sign, e.g. 'To Lindau Hbf' (abbreviations ok); "
                        "repeat for each direction: two towns search the line between them")
    p.add_argument("--kind", action="append",
                   help="OSM tag, repeatable (default railway=halt and railway=station)")
    p.add_argument("--country", action="append",
                   help="ISO alpha-2 code(s) to resolve the clue in, e.g. CZ (repeatable)")
    p.add_argument("--lat", type=float, help="anchor latitude instead of --clue")
    p.add_argument("--lon", type=float, help="anchor longitude instead of --clue")
    p.add_argument("--radius-km", type=float, default=45.0)
    p.add_argument("--max-sites", type=int, default=250)
    p.add_argument("--top-sites", type=int, default=8, help="sites that get verify_pair")
    p.add_argument("--budget", type=float, default=900.0,
                   help="seconds for the whole search (default 900, under the agent's 1200 s "
                        "tool timeout); sites not listed in time make the result partial")
    p.add_argument("--no-ocr", action="store_true",
                   help="do not add a second town read by OCR on the image")
    p.add_argument("--no-line-walk", action="store_true",
                   help="railway stops: skip the OSM line walk that lists the stops on the "
                        "railway lines through the sign towns before the other stops")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_corridor)

    p = sub.add_parser("locate", parents=[common],
                       help="where was this photo taken? One command, nobody driving: a "
                            "vision model looks at it, then the agent and its tools try to pin "
                            "the exact spot",
                       epilog="Not for a GeoGuessr round that is still open: the game's rules "
                              "forbid outside help, also for who plays alone.")
    p.add_argument("photos", nargs="+", metavar="PHOTO",
                   help="more photos of the same place (other directions, the signs nearby) make "
                        "the look better; a 360 degree panorama is looked at in four views. The "
                        "tools work on the one that holds a GPS position, else on the first")
    p.add_argument("--quick", action="store_true",
                   help="only the look (seconds): no search, no matching, no GPU")
    p.add_argument("--hint", metavar="TEXT",
                   help="what you know about the photo already: a country, a region, a year, "
                        "whose trip it was")
    p.add_argument("--out", help="run folder (default: a new one under the cache)")
    p.add_argument("--llm", default="claude",
                   help="claude (default: headless Claude Code) | opencode | chat, see agent")
    p.add_argument("--model", help="the model that drives the tools (default with claude: sonnet)")
    p.add_argument("--look", metavar="MODEL", help=LOOK_HELP + "the --model")
    p.add_argument("--base-url", help="chat-completions base URL")
    p.add_argument("--key-env", help="environment variable holding the API key")
    p.add_argument("--max-seconds", type=float, default=1200,
                   help="wall-clock budget (default 1200; --quick needs about 10)")
    p.set_defaults(func=cmd_locate, max_steps=25, text_only=False, no_inventory=False,
                   llm_timeout=600, tool_timeout=1200, prelude=",".join(PRELUDE_TOOLS))

    p = sub.add_parser("mcp", help="the tools for programs that speak the Model Context Protocol "
                                   "(Claude Desktop, Cursor, ...), over stdin and stdout")
    p.add_argument("options", nargs="*", metavar="-- OPTIONS",
                   help="for every `locate` it runs, e.g. -- --llm chat --model M --base-url URL")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("agent", parents=[common],
                       help="LLM-driven geolocation agent over the toolkit (the brain sees "
                            "the photo unless --text-only)")
    p.add_argument("image")
    p.add_argument("--out", required=True, help="output directory (trace.jsonl, final.json)")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--llm", default=None,
                   help="opencode (default) | session | claude | chat | anthropic | "
                        "command:<cmd>; a seeing brain needs opencode, session, claude or chat "
                        "(anthropic and command need --text-only). session = an interactive "
                        "agent session is the brain: OUT/session/turn_NNN.prompt.txt in, "
                        "turn_NNN.reply.txt out. claude = headless Claude Code (default sonnet) "
                        "with no tools and no project memory")
    p.add_argument("--model",
                   help="model id or comma-separated rotation (a free-limit/429 answer moves "
                        "to the next model, then backs off). Default with --llm opencode: "
                        "opencode/muse-ember-1.1-free, or OpenCode's own default with "
                        "--text-only. A rotation for a seeing brain must list vision-capable "
                        "models only: capability is not detected")
    p.add_argument("--text-only", action="store_true",
                   help="the brain does not see the photo (no attachment; every fact comes "
                        "from a tool output). By default OUT/brain_view.jpg (the photo "
                        "upright, max side 1600, pixels only: no EXIF/GPS/comment/XMP/ICC) "
                        "goes to the model provider with every brain call, a crop or a "
                        "`look` file with the next one")
    p.add_argument("--look", metavar="MODEL", help=LOOK_HELP + "none; `none` switches it off")
    p.add_argument("--no-inventory", action="store_true",
                   help="a seeing brain skips its visual inventory: by default it first fills "
                        "one (text, script, driving side, plate, furniture, scene, written "
                        "towns, top 3 countries; OUT/inventory.json) before any tool runs, "
                        "and its facts go to clues-to-countries, plate and geocode-name after "
                        "the prelude at no step cost")
    p.add_argument("--base-url", help="chat-completions base URL")
    p.add_argument("--key-env", help="environment variable holding the API key")
    p.add_argument("--llm-timeout", type=float, default=600)
    p.add_argument("--tool-timeout", type=float, default=1200,
                   help="seconds one tool command may run before it is abandoned")
    p.add_argument("--max-seconds", type=float,
                   help="wall-clock budget: every prompt shows the time left, a slow tool "
                        "(solve, corridor, sites, photospheres, terrain-locate) is refused when "
                        "less than its cost + 60 s is left, and the last 60 s are kept for "
                        "the final answer")
    p.add_argument("--prelude", default=",".join(PRELUDE_TOOLS),
                   help="comma-separated tools run before the first decision (lens is "
                        "skipped without GOOGLE_VISION_API_KEY or the Lens Chrome, ocr without an OCR engine); "
                        "TOOL:auto runs only when it can add something (sites:auto: when "
                        "ris/lens left it a place to test), a bare tool always runs")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("session",
                       help="free session mode: an agent session runs the tools itself "
                            "(start IMAGE --out OUT | run OUT -- TOOL ARGS | wait OUT | final "
                            "OUT --claim JSON); the code judges the answer")
    p.add_argument("action", choices=("start", "run", "wait", "final"))
    p.add_argument("target", help="start: the query IMAGE; run and final: the session OUT")
    p.add_argument("--out", help="start: the session output directory")
    p.add_argument("--claim", help="final: the answer as JSON, in the agent's finish format")
    p.add_argument("--prelude", default=",".join(PRELUDE_TOOLS),
                   help="start: comma-separated prelude tools ('' for none)")
    p.add_argument("--tool-timeout", type=float, default=1200)
    p.add_argument("--max-wait", type=float, default=170.0,
                   help="wait: seconds to block for the running tool's result (default 170)")
    p.add_argument("rest", nargs=argparse.REMAINDER,
                   help="run: -- TOOL ARGS (a registered tool; logged as evidence)")
    p.set_defaults(func=cmd_session)

    for listed in sub._choices_actions:  # `geochal TOOL --help` told only how to write it
        sub.choices[listed.dest].description = listed.help
    return parser


def upright_args(args):
    """Swap a sideways photo (EXIF Orientation) for its upright copy, in place.

    Skipped for `exif`, which must read the original metadata, and for `agent` and `locate`,
    whose executor calls this per tool so its own `exif` step still sees the original file.
    """
    from . import util
    if getattr(args, "func", None) in (cmd_exif, cmd_agent, cmd_locate):
        return args
    for name in ("image", "query"):
        value = getattr(args, name, None)
        if isinstance(value, str) and os.path.isfile(value):
            setattr(args, name, util.upright_path(value))
    return args


# the environment of setup.sh without which a command can do nothing
ENGINES = {**dict.fromkeys(("match", "vpr", "verify", "scan", "solve", "sites", "corridor"), "venv"),
           "country": "venv_vlm", "ocr": "venv_ocr", "terrain-locate": "venv_geo"}


def _needs_setup(command, option, missing):
    from .util import PROJECT_ROOT, setup_place
    made = os.path.join(PROJECT_ROOT, ".cache")
    if (isinstance(missing, ModuleNotFoundError) and os.path.exists(os.path.join(made, "env.sh"))
            and os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(made, "venv"))):
        return RuntimeError(f"{command} needs the Python of the full installation, not this one: "
                            f"run `source {shlex.quote(os.path.join(made, 'env.sh'))}` first "
                            f"({missing})")
    return RuntimeError(f"{command} needs the full installation: run `bash setup.sh{option}` in "
                        f"{setup_place()} ({missing})")


def _check_engine(args):
    """Say at once what this installation lacks, not after the downloads a command begins with."""
    from importlib.util import find_spec
    from . import util
    name = ENGINES.get(args.command)
    if args.command == "photospheres" and args.image:  # to compare them with the photo
        name = "venv"
    if (args.command == "match" and find_spec("cv2")  # it falls back to OpenCV's own matcher
            or args.command == "solve" and args.cities):  # skylines alone
        return
    if name and util.lacks(name):
        raise _needs_setup(args.command, "" if name == "venv" else " --all", f"no .cache/{name}")


def call(args):
    """(result, text) of a parsed command, with a warning when a place lookup got no answer
    (util.no_answer): `geocode-name` then said "0 hits", as if the place did not exist."""
    from . import util
    _check_engine(args)
    before = len(util.unanswered)
    try:
        obj, text = args.func(args)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in ("PIL", "numpy", "pi_heif"):
            raise RuntimeError(f"{args.command} needs `pip install Pillow numpy pi-heif` "
                               f"({exc})") from exc
        raise _needs_setup(args.command, "", exc) from exc
    services = ", ".join(sorted(set(util.unanswered[before:])))
    if services and isinstance(obj, dict):
        warning = (f"no answer from {services}: what is known there is missing here, so a "
                   "place or photo not found may still exist")
        obj = {"warning": warning, **obj}
        text = text and f"warning: {warning}\n{text}"
    return obj, text


def _failed(obj):
    """Did the command get nowhere? Its answer says so; a script sees the exit code. A verdict
    other than NONE stands, also beside the error that left it partial."""
    from .bench.run import llm_failure
    if not isinstance(obj, dict) or obj.get("verdict") not in (None, "NONE"):
        return False
    return bool(obj.get("error") or obj.get("status") == "error" or llm_failure(obj))


# arguments that name pictures to read, not files to write
PICTURES = ("image", "images", "photos", "query", "reference", "refs", "target", "rest")


def main(argv=None):
    import warnings
    from . import util
    warnings.filterwarnings("ignore", "Image size")  # Pillow's alarm at a picture it reads
    parser = build_parser()
    args = parser.parse_args(argv)
    util.PRETTY = bool(getattr(args, "pretty", False))
    try:
        for name in PICTURES:  # an iPhone's are HEIC
            value = getattr(args, name, None)
            if isinstance(value, str):
                setattr(args, name, util.readable(value))
            elif isinstance(value, list):
                setattr(args, name, [util.readable(item) if isinstance(item, str) else item
                                     for item in value])
        obj, text = call(upright_args(args))
    except Exception as exc:  # cli boundary: report, don't traceback
        emit({"error": str(exc).replace(", could be decompression bomb DOS attack.",
                                        ": save a smaller copy of the picture")}, as_json=True)
        return 1
    emit(obj, text=text, as_json=getattr(args, "json", False))
    return int(_failed(obj))


if __name__ == "__main__":
    sys.exit(main())
