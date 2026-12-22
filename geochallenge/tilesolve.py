"""Tile-based solve: coverage panos -> MegaLoc coarse-to-fine -> RoMa frac50.

No OSM dependency: candidates come from Google coverage tiles. The coarse set
is an honest spatial thinning whose spacing adapts so the embedded set stays
affordable; every tile pano is guaranteed to be within that spacing of an
embedded pano. Coarse rounds render few, wide, small views (MegaLoc resizes
anyway); only the RoMa stage pays for full-size images.
"""
import math
import sys
import time

from .clues.ranking import FOUND_MIN, place_verdict
from .clues.vmatch import FRAC50_NEGATIVE_MAX as FRAC50_FAR_MAX, FRAC50_THRESHOLD, sharp
from .providers.streetview_web import coverage_panos, search_panos
from .sweep import VIEW_FOV, VIEW_SIZE, ViewCache
from .util import haversine_km
COARSE_SPACING_M = 40.0
# Kept at 600 on evidence (a benchmark photo, 2026-12-12): on a 37,643-panorama rice-paddy tile
# holding the place, 1,489 coarse panoramas at 160 m (vs 244 at 640 m) still gave NONE;
# the nearest ranked pano was 0.3 km off: VPR, not coarse density, missed it; +2 min.
# Why (examiner probe, same day): the panorama at the place scores VPR 0.69, but every one
# 50-600 m away scores 0.10-0.20, the tile's background; no coarse budget short of every
# panorama finds a peak that narrow, so a dense town tile needs a smaller box, not more.
N_MAX_COARSE = 600
# `solve --near`: a tile around a first look's answer. Rings, each twice as wide as the one before,
# share the coarse round: 43 sure answers lay about as often in one as in the next. Replayed for
# 30 looks with the place in the tile, a sampled panorama lay within 60 m of it in 20; 13 with the
# same number spread evenly over as much of the tile as they cover at 320 m (2026-12-22)
NEAR_HALF_DEG = 0.0599  # half of the largest tile a session may solve
NEAR_RINGS_KM = (0.5, 1.0, 2.0, 4.0, math.inf)
COARSE_HEADINGS = 4
COARSE_FOV = 90.0
COARSE_SIZE = (400, 300)
EXPAND_RADIUS_M = 300.0
EXPAND_TOP = 30
# a tile the index missed comes as a ~400 m point search: densify around the best few
SEARCH_DENSE_TOP = 8
SEARCH_DENSE_SPACING_M = 60.0
STAGE_B_TOP = 300
# of these the best 100 first; the rest only when refining those gave a FOUND under EARLY_TOP,
# whose rivals they may be (no wrong pair has come near EARLY_TOP: see FOUND_MIN). On the
# right tile the view of the place was among the first 45 (27 stored solves, 2026-12-22)
STAGE_B_FIRST = 100
EARLY_TOP = 0.05
STAGE_C_RADIUS_M = 60.0
# headings refined at every panorama of a spot, from the seed's own: with 45 degree steps all
# round, half of the views looked away from what the seed had matched; replayed without them,
# 40 stored refinements kept every verdict (2026-12-22)
STAGE_C_TURNS = (-45.0, -15.0, 0.0, 15.0, 45.0)
# ... but a low seed matched nothing, so its heading is no more than VPR's guess: all round
LOW_SEED_TURNS = (-15.0, 15.0, *(45.0 * step for step in range(8)))
STAGE_C_MIN = 0.002
STAGE_C_CLUSTERS = 12
STAGE_C_NEIGHBOUR_M = 80.0
LOW_SEEDS = 1  # with no stage-B row at STAGE_C_MIN, refine around the best one anyway
# ... but only its nearest panoramas: two low seeds on a wrong tile cost 490 pairs (470 s,
# a pilot session 2026-12-13); the dev hit was the 7th-nearest of 16 (26 m from its seed)
LOW_SEED_PANOS = 10
# ... and always every panorama within this: over 43 saved clusters the 10th-nearest lay at a
# median 46 m but at 22-29 m in the densest 4, and the dev hit sat 26 m from its seed
LOW_SEED_FLOOR_M = 30.0
OLDER_CLUSTERS = 3  # at the first spots the older captures are refined too


def thin_panos(panos, spacing=COARSE_SPACING_M):
    """Greedy spatial thinning to one pano per ~``spacing`` metres."""
    if not panos:
        return []
    lat0, lon0 = panos[0]["lat"], panos[0]["lon"]
    coslat = math.cos(math.radians(lat0))
    kept, grid = [], {}
    for pano in panos:
        x = (pano["lon"] - lon0) * 111320.0 * coslat
        y = (pano["lat"] - lat0) * 111320.0
        cell = (int(x // spacing), int(y // spacing))
        close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((cell[0] + dx, cell[1] + dy), []):
                    ox = (other["lon"] - lon0) * 111320.0 * coslat
                    oy = (other["lat"] - lat0) * 111320.0
                    if math.hypot(x - ox, y - oy) < spacing:
                        close = True
                        break
                if close:
                    break
            if close:
                break
        if not close:
            grid.setdefault(cell, []).append(pano)
            kept.append(pano)
    return kept


def adaptive_coarse(panos, n_max=N_MAX_COARSE, start=COARSE_SPACING_M, growth=2):
    """Thin at increasing spacing until the coarse set fits the budget.

    Invariant: every input pano is within the returned spacing of a coarse
    pano (the greedy thinning only skips a pano when one is already that close).
    """
    spacing = start
    coarse = thin_panos(panos, spacing)
    while len(coarse) > n_max and spacing < 2560:
        spacing *= growth
        coarse = thin_panos(panos, spacing)
    return coarse, spacing


def near_box(lat, lon):
    """"S,W,N,E" of the tile around a point."""
    half = NEAR_HALF_DEG
    return ",".join(f"{value:.5f}" for value in (max(lat - half, -90.0), max(lon - half, -180.0),
                                                 min(lat + half, 90.0), min(lon + half, 180.0)))


def near_coarse(panos, point):
    """(coarse set, spacing of each ring) for a tile whose place is probably near ``point``:
    every one of NEAR_RINGS_KM gets the same share, and what it leaves over the next ones."""
    km = [haversine_km(*point, pano["lat"], pano["lon"]) for pano in panos]
    coarse, spacings, inner = [], [], 0.0
    for number, outer in enumerate(NEAR_RINGS_KM):
        share = (N_MAX_COARSE - len(coarse)) // (len(NEAR_RINGS_KM) - number)
        some, spacing = adaptive_coarse([pano for far, pano in zip(km, panos)
                                         if inner <= far < outer], share, growth=2 ** 0.5)
        coarse += some
        spacings.append(round(spacing))
        inner = outer
    return coarse, spacings


def expand_around(all_panos, top_panos, radius=EXPAND_RADIUS_M):
    """Every tile pano within ``radius`` metres of any top pano, de-duplicated."""
    kept, seen = [], set()
    for base in top_panos:
        for pano in all_panos:
            if pano["panoid"] in seen:
                continue
            if haversine_km(base["lat"], base["lon"],
                            pano["lat"], pano["lon"]) * 1000 <= radius:
                seen.add(pano["panoid"])
                kept.append(pano)
    return kept


def fetch_headings(panos, cache, headings=COARSE_HEADINGS, fov=COARSE_FOV,
                   size=COARSE_SIZE, workers=24):
    """Group of {pano, views: [{yaw, path, panoid}]} with every heading cached."""
    angles = [360.0 * k / headings for k in range(headings)]
    tasks = [(pano, yaw) for pano in panos for yaw in angles]
    rows = fetch_views(tasks, cache, fov=fov, size=size, workers=workers)
    grouped = {}
    for row in rows:
        pano, yaw, path = row["pano"], row["yaw"], row["path"]
        panoid = pano["panoid"]
        key = (round(pano["lat"], 7), round(pano["lon"], 7))
        entry = grouped.setdefault(key, {"pano": pano, "views": []})
        entry["views"].append({"yaw": yaw, "path": path, "panoid": panoid})
    return list(grouped.values())


VPR_CHUNK = 512  # views per VPR call: the deadline is checked between calls


# The first RoMa chunk on the CPU has no measured time yet: assume 8 pairs at ~30 s each.
# An estimate (no CPU solve has completed here; the GPU does ~1.1-1.5 s a pair), kept on
# the safe side: a skipped chunk costs views, an overrun costs the whole result.
CPU_ROMA_CHUNK_GUESS_S = 240.0


def call_seconds(session, began, loaded_before):
    """Seconds since ``began``, less the worker's one-time start when this call started it
    (the GPU lock wait, up to 540 s, and the model load): a chunk or tile after it runs on
    a loaded worker, so a "slowest so far" that kept the start would skip all the rest."""
    seconds = time.time() - began
    load = getattr(session, "load_seconds", None)
    if not loaded_before and load:
        seconds -= load
    return max(seconds, 0.0)


def _no_time_for(deadline, slowest):
    """True when a chunk as slow as the slowest so far would end past ``deadline``: on the
    CPU (a busy GPU) one chunk takes minutes, so "not past it yet" is not enough. A benchmark
    run (2026-12-11) ran two solves to the 1200 s tool kill with a plain past-deadline check."""
    return deadline is not None and time.time() + slowest > deadline


def rank_by_vpr(groups, session, errors=None, deadline=None):
    """Attach each group's best (similarity, yaw, path); return groups best first.

    A matcher failure returns [] and is appended to ``errors``: it is not "nothing similar".
    Past ``deadline`` the views embedded so far are ranked and the cut is noted in errors.
    """
    paths = [view["path"] for group in groups for view in group["views"]]
    if not paths:
        return []
    sims, slowest = {}, 0.0
    for start in range(0, len(paths), VPR_CHUNK):
        if _no_time_for(deadline, slowest):
            if errors is not None:
                errors.append(f"out of time in VPR ({len(sims)}/{len(paths)} views embedded)")
            break
        chunk = paths[start:start + VPR_CHUNK]
        began, loaded = time.time(), getattr(session, "load_seconds", None) is not None
        reply = session.vpr(chunk)
        slowest = max(slowest, call_seconds(session, began, loaded))
        if "error" in reply:
            if errors is not None:
                errors.append(f"vpr: {reply['error']}")
            return []
        sims.update(zip(chunk, reply["similarities"]))
    for group in groups:
        scored = [(sims.get(view["path"]), view["yaw"], view["path"])
                  for view in group["views"] if sims.get(view["path"]) is not None]
        scored.sort(reverse=True)
        group["best"] = scored[0] if scored else None
    return sorted([group for group in groups if group["best"]],
                  key=lambda group: -group["best"][0])


def merge_ranked(*rounds):
    """Best group per pano across coarse rounds, best first."""
    best = {}
    for groups in rounds:
        for group in groups:
            key = group["pano"]["panoid"]
            if key not in best or group["best"][0] > best[key]["best"][0]:
                best[key] = group
    return sorted(best.values(), key=lambda group: -group["best"][0])


def roma_frac50(session, paths, positions=None, early_exit=False, errors=None, extra=None,
                deadline=None):
    """frac50 per path from RoMa (chunked), with an optional early exit (:func:`_enough`).

    On a matcher failure (every view of a chunk fails once the GPU is lost), or once
    ``deadline`` (time.time()) has passed, the paths scored so far are returned and the reason
    is appended to ``errors``, so the caller can mark its result partial.
    """
    on_cpu = str(getattr(session, "device", "") or "").startswith("cpu")
    out, slowest = {}, (CPU_ROMA_CHUNK_GUESS_S if on_cpu else 0.0)
    for start in range(0, len(paths), 8):
        if _no_time_for(deadline, slowest):
            if errors is not None:
                errors.append(f"out of time ({len(out)}/{len(paths)} views scored)")
            return out
        chunk = paths[start:start + 8]
        began, loaded = time.time(), getattr(session, "load_seconds", None) is not None
        reply = session.roma(chunk)
        slowest = max(slowest, call_seconds(session, began, loaded))
        results = reply.get("results") or [{"error": reply.get("error") or "no result"}]
        if all(row.get("error") not in (None, "cannot read image") for row in results):
            if errors is not None:
                errors.append(f"roma: {results[0]['error']} "
                              f"({len(out)}/{len(paths)} views scored)")
            return out
        for row in results:
            if not row.get("error"):
                masked = row.get("certainty_fraction_masked")
                out[row["image"]] = float(masked if masked is not None
                                          else (row.get("certainty_fraction") or 0.0))
                if extra is not None:  # frac90 gates the verdict; fixed is a diagnostic
                    extra[row["image"]] = {"frac90": row.get("certainty_frac90"),
                                           "frac50_fixed": row.get("certainty_fraction_fixed")}
        if early_exit and positions and _enough(out, positions):
            break
    return out


def _enough(frac, positions):
    """Early exit: top >= 0.05, a confirmed neighbour, nothing far above 0.003."""
    if not frac:
        return False
    top_path = max(frac, key=frac.get)
    if frac[top_path] < EARLY_TOP:
        return False
    top_lat, top_lon, top_panoid = positions[top_path]
    neighbour = False
    far = 0.0
    for path, value in frac.items():
        if path == top_path:
            continue
        lat, lon, panoid = positions[path]
        distance = haversine_km(top_lat, top_lon, lat, lon) * 1000
        if value >= FRAC50_THRESHOLD and (panoid == top_panoid or distance <= 40):
            neighbour = True
        if distance > 60:
            far = max(far, value)
    return neighbour and far < FRAC50_THRESHOLD


def verdict(top_frac, neighbour_ok, far_max):
    if (top_frac >= FRAC50_THRESHOLD and neighbour_ok
            and (far_max < FRAC50_FAR_MAX or far_max < top_frac / 5)):
        return "FOUND"
    if top_frac >= FRAC50_FAR_MAX and (top_frac < FRAC50_THRESHOLD or not neighbour_ok):
        return "LEAD"
    return "NONE"


def summarize(rows, neighbour_radius=40.0, require_different_pano=False):
    """Verdict fields from a ranked row table."""
    if not rows:
        return {"verdict": "NONE", "top": None, "neighbour_ok": False, "far_max": 0.0}
    top = rows[0]

    def distance(row):
        return haversine_km(top["lat"], top["lon"], row["lat"], row["lon"]) * 1000

    neighbour_ok = any(
        row is not top and row["frac50"] >= FRAC50_THRESHOLD and sharp(row.get("frac90"))
        and distance(row) <= neighbour_radius
        and (not require_different_pano or row["panoid"] != top["panoid"])
        for row in rows)
    far_max = max((row["frac50"] for row in rows if distance(row) > 60.0), default=0.0)
    top_frac = top["frac50"] if sharp(top.get("frac90")) else min(
        top["frac50"], FRAC50_THRESHOLD - 1e-6)  # a diffuse top is at most a LEAD
    return {"verdict": verdict(top_frac, neighbour_ok, far_max),
            "top": top, "neighbour_ok": neighbour_ok, "far_max": round(far_max, 4)}


FINE_SPACING_M = 15.0


def fine_pool(tile_panos, top, searched):
    """The panoramas of the second, finer round: those near the best coarse ones, thinned to
    one per 40 m, or one per 15 m when the pool came from a point search. A benchmark photo
    (2026-12-12, one case): the match peak was ~20 m wide (0.075 at the place, 0.0165
    at 16 m, 0.0004 at 40 m) and 40 m thinning kept only a panorama 22 m off (stage B
    0.0017, under the stage-C seed of 0.002). Over the cap, the panoramas nearest a top
    stay (a dense town's search, with each reply's neighbours, can be several times it)."""
    near = expand_around(tile_panos, top, radius=EXPAND_RADIUS_M)
    near = thin_panos(near, FINE_SPACING_M if searched else COARSE_SPACING_M)
    if len(near) <= N_MAX_COARSE * 2:
        return near

    def gap(pano):
        return min(haversine_km(base["lat"], base["lon"], pano["lat"], pano["lon"])
                   for base in top)
    return sorted(near, key=gap)[:N_MAX_COARSE * 2]


def partial_error(errors, verdict, scored):
    """The header of a cut-short solve: why, how much was scored, what the verdict means."""
    head = ("ran out of time" if errors[0].startswith("out of time") else
            "download failed" if errors[0].startswith("no view") else "matcher failed")
    tail = {"NONE": "so NONE does not rule this bbox out",
            "FOUND": "the FOUND stands"}.get(verdict, f"the {verdict} rests on those")
    return f"{head}, result is partial: {errors[0]}; {scored} views were scored in all; {tail}"


def verdict_reading(gate):
    """One line on what the verdict rests on (a benchmark run, 2026-12-12: a session read a
    LEAD whose top was 0.26 km off as no verdict and filed the country point, 56 km off)."""
    checks, top = gate["checks"], gate.get("top")
    compared = gate.get("compared")
    if gate["verdict"] == "FOUND":
        return "FOUND: every check passed (top, two_view, far, sharp)"
    if gate["verdict"] == "NONE" or not top:
        # a pilot session (2026-12-13) read a NONE on a ring's best tile as evidence against
        # the region; the place was the ring's third tile, where solve finds it (7 m)
        return (f"NONE: no view reached a match score of {FRAC50_THRESHOLD}"
                + (f" ({compared})" if compared else "") + ". A NONE "
                "speaks for this tile only (0.12 deg), never against its region: the place is "
                "often a lower tile of the same scan, so solve the scan's next tile")
    failed = [key for key, passed in checks.items() if not passed]
    why = {"top": f"the top's {top['frac50_masked']} is under {FOUND_MIN}",
           "two_view": f"no other panorama within 80 m scored {FRAC50_THRESHOLD}",
           "far": (f"a row {gate.get('far_m')} m from the top scored {gate['far_max']}; "
                   f"the top's {top['frac50_masked']} must be 10x every row beyond 300 m"),
           "sharp": "the top's matches are diffuse (foliage-like)"}
    if gate.get("rivals_unscored"):
        text = "LEAD: every check passed, but not every look-alike spot in this tile was scored"
    else:
        text = (f"LEAD: failed {', '.join(failed)}: " + "; ".join(why[key] for key in failed)
                if failed else "LEAD: every check passed, but no refinement ran")
        text += f" (FOUND needs a top of {FOUND_MIN} or more)"
    if compared:
        text += f"; {compared}"
    if gate.get("stage_b_only"):
        text += "; these are stage B's rows: stage C refined nothing"
    # a 0.0012 top is noise, and a diffuse one a foliage look-alike: neither is a point. One
    # that is only too faint, with a second view and no look-alike, is
    if failed == ["top"] or checks.get("top") and checks.get("sharp", True):
        text += ". The top panorama is a tool point: a LEAD may claim its coordinates"
    return text


def gated_rows(stage_b_rows, refined, clusters, low=False):
    """The rows the verdict gate reads and whether they may give FOUND: stage C's refined
    rows; with clusters but nothing refined (out of time, matcher down, no view fetched),
    stage B's, which nominate only (a LEAD at most; code review, 2026-12-12: they read as
    "no view reached 0.003" after a 0.05 stage-B view); with no cluster, none. Refined
    around low seeds (:func:`seed_clusters`), the rows count only when one clears
    FRAC50_THRESHOLD: a refinement of noise is no lead."""
    if refined and not (low and max(row["frac50_masked"] for row in refined)
                        < FRAC50_THRESHOLD):
        return refined, True
    if not clusters or low:
        return [], False
    return [{**row, "frac50_masked": row["frac50"]} for row in stage_b_rows], False


def one_spot(a, b):
    """Whether refining a seed at ``a`` reaches ``b``."""
    return haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * 1000 <= STAGE_C_RADIUS_M


def covers(seed, row):
    """Whether refining ``seed`` also looks at what this row saw: its spot, its direction."""
    turned = abs((row["yaw"] - seed["yaw"] + 180) % 360 - 180)
    return turned <= STAGE_C_TURNS[-1] and one_spot(seed, row)


def seed_clusters(rows, beat=0.0):
    """The stage-B rows (best first) stage C refines, none of them where a better one is
    refined anyway (:func:`covers`): those at STAGE_C_MIN; with none, the best LOW_SEEDS rows
    that scored more than ``beat`` (in a second pass the score of the find's seed: what matched
    less is no rival). A benchmark photo (2026-12-12): on its true tile, 40 m thinning sampled
    a panorama 25 m from the place (0.0006) and never the one at it (0.099)."""
    kept = []
    for row in rows:
        wanted = row["frac50"] >= STAGE_C_MIN or (row["frac50"] > beat
                                                  and len(kept) < LOW_SEEDS)
        if wanted and not any(covers(other, row) for other in kept):
            kept.append(row)
    return kept


def strong_accept(rows):
    """Where stage C stops by itself, later clusters unseen: a top of EARLY_TOP or more, a
    second panorama beside it, and nothing beyond 60 m near its score."""
    found = summarize(rows, neighbour_radius=STAGE_C_NEIGHBOUR_M, require_different_pano=True)
    return found["verdict"] == "FOUND" and found["top"]["frac50"] >= EARLY_TOP


def rival_unscored(clusters, log, top):
    """Whether a look-alike spot, a seed at another spot than ``top``'s, was never refined, or
    only in part: the gate's far check passes on a rival it never saw."""
    whole = [entry["cluster"] for entry in log if 0 < entry["scored"] == entry["wanted"]]
    own = [top] + [row for row in clusters if one_spot(top, row)]
    return any([row["lat"], row["lon"]] not in whole
               and not any(one_spot(seed, row) for seed in own) for row in clusters)


def older_near(cluster):
    """The older captures within STAGE_C_RADIUS_M of a cluster (one lookup), else []."""
    from .providers.streetview_web import find_official
    try:
        reply = find_official(cluster["lat"], cluster["lon"], radius=STAGE_C_RADIUS_M)
    except Exception:
        return []
    return [{"panoid": pano["panoid"], "lat": pano["lat"], "lon": pano["lon"],
             "capture": pano.get("date")}
            for pano in reply.get("older") or [] if one_spot(cluster, pano)]


def stage_c(clusters, tile_panos, cache, session, log=None, errors=None, deadline=None,
            rows=()):
    """Dense refinement around the best stage-B rows.

    For each cluster (at the best STAGE_C_CLUSTERS spots): every tile pano within 60 m at the
    headings STAGE_C_TURNS from the cluster's own; a view that two of them share is scored
    once a pass.
    A cluster under STAGE_C_MIN matched nothing: LOW_SEED_TURNS, at the LOW_SEED_PANOS
    panoramas nearest it and any within LOW_SEED_FLOOR_M.
    Returns the refined row table (best first), with the ``rows`` refined before.
    """
    rows, frac, extra, spots = list(rows), {}, {}, []
    for cluster in clusters:
        new = not any(one_spot(seen, cluster) for seen in spots)  # else its other direction
        if new:
            if len(spots) == STAGE_C_CLUSTERS:
                continue
            spots.append(cluster)
        low = cluster["frac50"] < STAGE_C_MIN
        if deadline is not None and time.time() > deadline:
            if errors is not None:
                errors.append("out of time before every stage-C cluster was refined")
            break
        def metres(pano):
            return haversine_km(cluster["lat"], cluster["lon"], pano["lat"], pano["lon"]) * 1000
        near = [pano for pano in tile_panos if metres(pano) <= STAGE_C_RADIUS_M]
        reach = STAGE_C_RADIUS_M
        if low and len(near) > LOW_SEED_PANOS:  # current panoramas only: older ones follow
            near = sorted(near, key=metres)
            near = near[:LOW_SEED_PANOS] + [pano for pano in near[LOW_SEED_PANOS:]
                                            if metres(pano) <= LOW_SEED_FLOOR_M]
            reach = metres(near[-1])
        if new and len(spots) <= OLDER_CLUSTERS:  # the photo may be of an older capture
            known = {pano["panoid"] for pano in near}
            near += [pano for pano in older_near(cluster)
                     if pano["panoid"] not in known and metres(pano) <= reach]
        headings = [(cluster["yaw"] + turn) % 360
                    for turn in (LOW_SEED_TURNS if low else STAGE_C_TURNS)]
        tasks = [(pano, heading) for pano in near for heading in headings]
        fetched = fetch_views(tasks, cache)
        if errors is not None and not fetched:
            errors.append("no view of a spot could be downloaded")
        errors_before = len(errors) if errors is not None else 0
        fresh = [item for item in fetched if item["path"] not in frac]
        frac.update(roma_frac50(session, [item["path"] for item in fresh], errors=errors,
                                extra=extra, deadline=deadline))
        scored = [frac[item["path"]] for item in fetched if item["path"] in frac]
        for item in fresh:
            if item["path"] not in frac:
                continue
            rows.append({"lat": item["pano"]["lat"], "lon": item["pano"]["lon"],
                         "panoid": item["pano"]["panoid"], "yaw": item["yaw"],
                         "vpr_similarity": cluster.get("vpr_similarity"),
                         "frac50": frac[item["path"]], "frac50_masked": frac[item["path"]],
                         **({"capture": item["pano"]["capture"]}
                            if item["pano"].get("capture") else {}),
                         **extra.get(item["path"], {})})
        if log is not None:
            log.append({"cluster": [cluster["lat"], cluster["lon"]],
                        "before": cluster["frac50"], "after": round(max(scored, default=0.0), 4),
                        "panos": len(near), "wanted": len(tasks), "views": len(fetched),
                        "scored": len(scored)})
        rows.sort(key=lambda row: -row["frac50"])
        if errors is not None and len(errors) > errors_before:
            break  # out of time, or the matcher is down
        if strong_accept(rows):
            break  # cluster-wise verification: stop only on a strong accept
    rows.sort(key=lambda row: -row["frac50"])
    return rows


def fetch_views(tasks, cache, fov=VIEW_FOV, size=VIEW_SIZE, workers=24):
    """[{pano, yaw, path}] for every (pano, yaw) task that has a view."""
    from concurrent.futures import ThreadPoolExecutor

    def one(task):
        pano, yaw = task
        hit = cache.view_for_pano(pano, yaw, fov=fov, size=size)
        if hit is None:
            return None
        return {"pano": pano, "yaw": yaw, "path": hit["path"]}

    with ThreadPoolExecutor(workers) as pool:
        return [row for row in pool.map(one, tasks) if row]


def scored_rows(groups, frac, extra):
    """The views stage B scored as rows, the best match first; ``groups``: by view path."""
    rows = []
    for path, group in groups.items():
        if path in frac:
            similarity, yaw, _path = group["best"]
            rows.append({"lat": group["pano"]["lat"], "lon": group["pano"]["lon"],
                         "yaw": yaw, "panoid": group["pano"]["panoid"],
                         "vpr_similarity": similarity, "frac50": frac[path],
                         **extra.get(path, {})})
    return sorted(rows, key=lambda row: -row["frac50"])


def run(image, bbox, session, cache=None, deadline=None, near=None):
    """Run the tile pipeline for one bbox; returns a result dict with numbers. ``near``: the
    (lat, lon) in it where the place probably is, searched the most thoroughly."""
    cache = cache or ViewCache()
    downloads_before = cache.downloads
    timings = {}
    clock = time.time()

    def tick(name, **extra):
        nonlocal clock
        timings[name] = round(time.time() - clock, 1)
        timings.update(extra)
        clock = time.time()

    south, west, north, east = (float(value) for value in str(bbox).split(","))
    tile_panos = coverage_panos((south, west, north, east))
    stages = {"tile_panos": len(tile_panos)}
    tick("tiles")

    if near:
        coarse, spacing = near_coarse(tile_panos, near)
        stages["ring_spacings_m"], spacing = spacing, max(spacing)
    else:
        coarse, spacing = adaptive_coarse(tile_panos)
    stages["coarse_spacing_m"] = spacing
    stages["coarse_panos"] = len(coarse)
    groups = fetch_headings(coarse, cache)
    tick("coarse_fetch", coarse_views=sum(len(group["views"]) for group in groups))
    errors = []  # matcher failures: the verdict then covers only what was scored
    ranked = rank_by_vpr(groups, session, errors=errors, deadline=deadline)
    tick("coarse_embed")
    stages["coarse_views"] = timings["coarse_views"]

    searched = bool(tile_panos) and tile_panos[0].get("source") == "search"
    if searched:
        stages["pano_source"] = "point search (the coverage index listed none)"
        dense = {pano["panoid"]: pano for pano in tile_panos}
        for group in ranked[:SEARCH_DENSE_TOP]:
            lat, lon = group["pano"]["lat"], group["pano"]["lon"]
            dlat = EXPAND_RADIUS_M / 111320.0
            dlon = dlat / max(0.01, math.cos(math.radians(lat)))
            for pano in search_panos((lat - dlat, lon - dlon, lat + dlat, lon + dlon),
                                     spacing_m=SEARCH_DENSE_SPACING_M):
                dense.setdefault(pano["panoid"], pano)
        tile_panos = list(dense.values())
        stages["tile_panos_dense"] = len(tile_panos)
        tick("dense_search")

    if spacing > COARSE_SPACING_M or searched:  # second, finer round around the best panos
        near = fine_pool(tile_panos, [group["pano"] for group in ranked[:EXPAND_TOP]],
                         searched)
        stages["fine_panos"] = len(near)
        fine_groups = fetch_headings(near, cache)
        tick("fine_fetch", fine_views=sum(len(group["views"]) for group in fine_groups))
        ranked = merge_ranked(ranked, rank_by_vpr(fine_groups, session, errors=errors,
                                                  deadline=deadline))
        tick("fine_embed")
        stages["fine_views"] = timings.get("fine_views", 0)
    stages["ranked_panos"] = len(ranked)

    groups = {group["best"][2]: group for group in ranked[:STAGE_B_TOP]}
    positions = {path: (group["pano"]["lat"], group["pano"]["lon"], group["pano"]["panoid"])
                 for path, group in groups.items()}
    all_paths = list(groups)
    ordered = all_paths[:16]  # all accepts observed so far were in ranks 0-7
    if all_paths:
        first = positions[all_paths[0]]
        far = [path for path in all_paths[16:]
               if haversine_km(first[0], first[1],
                               positions[path][0], positions[path][1]) * 1000 > 60][:10]
        ordered += far  # the far_max check needs some far views early
        ordered += [path for path in all_paths if path not in ordered]

    frac, extra, clusters, log, refined = {}, {}, [], [], []
    timings.update(stage_b_roma=0.0, stage_c_roma=0.0)
    for batch in (ordered[:STAGE_B_FIRST], ordered):
        batch = [path for path in batch if path not in frac]  # an early exit leaves some out
        clock = time.time()
        scored = roma_frac50(session, batch, positions=positions, early_exit=not frac,
                             errors=errors, extra=extra, deadline=deadline)
        frac.update(scored)
        cut = bool(errors)  # among views that were never ranked or scored may be a find's rivals
        timings["stage_b_roma"] += round(time.time() - clock, 1)
        clock = time.time()
        seeds = seed_clusters([row for row in scored_rows(groups, scored, extra)
                               if not any(covers(seed, row) for seed in clusters)],
                              beat=clusters[0]["frac50"] if clusters else 0.0)
        if seeds:
            clusters += seeds
            refined = stage_c(seeds, tile_panos, cache, session, log=log, errors=errors,
                              deadline=deadline, rows=refined)
        low_seeds = bool(clusters) and clusters[0]["frac50"] < STAGE_C_MIN
        timings["stage_c_roma"] += round(time.time() - clock, 1)
        rows = scored_rows(groups, frac, extra)
        gate_rows, allow_found = gated_rows(rows, refined, clusters, low=low_seeds)
        gate = place_verdict(gate_rows, allow_found=allow_found)
        ended = not errors and strong_accept(refined)  # stopped by itself on a strong match
        if errors:  # out of time, or the matcher is down
            cut = cut or len(frac) < len(ordered)
            break
        found = gate["verdict"] == "FOUND"
        faint = found and gate["top"]["frac50"] < EARLY_TOP  # its rivals may be among the rest
        faded = not found and not ended and _enough(frac, positions)  # it stopped stage B early
        if not (faint or faded):
            break
    stage_b_summary = summarize(rows)
    stages["stage_b_views"] = len(rows)
    result = {"image": image, "bbox": bbox, "stages": stages,
              "stage_b_summary": {key: stage_b_summary[key]
                                  for key in ("verdict", "neighbour_ok", "far_max")}}
    timings["stage_b_pairs"] = len(frac)  # scored, not queued (a timeout scores fewer)
    timings["stage_b_s_per_pair"] = round(timings["stage_b_roma"] / max(1, len(frac)), 2)
    if clusters:
        timings["stage_c_pairs"] = sum(entry["scored"] for entry in log)
        timings["stage_c_s_per_pair"] = round(
            timings["stage_c_roma"] / max(1, timings["stage_c_pairs"]), 2)
        stages["stage_c_clusters"] = len(clusters)
        if low_seeds:
            stages["stage_c_low_seeds"] = True
        stages["stage_c_rows"] = len(refined)
        stages["stage_c_log"] = log
        if allow_found:
            rows = refined  # else stage B's rows stay in the output (noise refined)
    stages["downloads"] = cache.downloads - downloads_before
    timings["model_load"] = getattr(session, "load_seconds", None)
    stages["timings"] = timings
    result["timings"] = timings
    gate["stage_b_only"] = bool(clusters) and not refined and not low_seeds
    if gate["verdict"] == "FOUND" and not ended and (
            cut or rival_unscored(clusters, log, gate["top"])):
        gate.update(verdict="LEAD", rivals_unscored=True)
        result["rivals_unscored"] = True
    elif (gate["verdict"] == "LEAD" and allow_found
          and all(gate["checks"][key] for key in ("top", "two_view", "sharp"))):
        result["look_alike"] = True  # refined, and only the far check failed
    if len(frac) < len(ordered):
        gate["compared"] = (f"{len(frac)} of {len(ordered)} ranked views were compared, the "
                            "most similar first")
    # these go first, ahead of the long lists: a brain may see only the first 1200 characters
    head = {"verdict": gate["verdict"], "reading": verdict_reading(gate), "top": gate["top"]}
    if errors:
        # Without this a matcher crash reads as verdict NONE, i.e. "region ruled out".
        scored = (timings.get("stage_b_pairs") or 0) + (timings.get("stage_c_pairs") or 0)
        head = {"error": partial_error(errors, gate["verdict"], scored), "partial": True,
                **head}
        if len(errors) > 1:
            result["errors"] = errors
    result = {**head, **result, "rows": rows}
    result.update({"neighbour_ok": gate["checks"]["two_view"],
                   "far_max": gate["far_max"], "far_m": gate["far_m"],
                   "margin": gate["margin"], "neighbour_max": gate["neighbour_max"],
                   "gate_checks": gate["checks"]})
    print("stage timings (s):", file=sys.stderr)
    for key, value in timings.items():
        print(f"  {key:18s} {value}", file=sys.stderr)
    return result
