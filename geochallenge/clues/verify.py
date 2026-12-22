"""verify_pair: decide whether a matched image pair shows the same place.

The decision is the dense matcher's ``frac50`` (the fraction of the query-side
certainty map above 0.5) against FRAC50_THRESHOLD, with the frac90 gate that
rejects diffuse foliage matches and :func:`vehicle_share`, which rejects matches
on a vehicle: the same type stands at many places. The other numbers are
diagnostics only:

1. semantic structure masking - a pretrained SegFormer (ADE20k) keeps only
   matches on buildings, walls, poles, signs, fences and rock;
2. structure-cell count (an 8x6 grid of the query), not image coverage;
3. mutual consistency of SIFT matches;
4. fundamental-matrix / homography inliers on the structure matches, plus a
   degeneracy check flagging collinear (horizon/ground-plane) inliers;
5. a second matcher opinion (LoFTR inliers).

The model calls go through the neural worker; the maths is pure and
unit-tested offline.
"""
import os

STRUCTURE_NAMES = {
    "wall", "building", "house", "skyscraper", "tower", "bridge", "column",
    "fence", "railing", "signboard", "bulletin board", "pole", "traffic light",
    "flagpole", "rock", "mountain", "hill", "bluff", "grandstand", "stairs",
    "stairway", "windowpane", "door", "awning", "canopy", "base", "box",
}
# the segmenter has no class for trains: it mostly calls them truck or bus, sometimes
# building, so a wrong match on a train can stay below the limit
VEHICLE_NAMES = {"car", "bus", "truck", "van", "airplane", "boat", "ship", "minibike",
                 "bicycle"}
# of the points the worker returns (the 4000 surest): 0.59 to 1.0 in the wrong matches of one
# vehicle type at two places (56 photo pairs); one wrong match on a train has 0.40 and still
# passes (2026-12-22). Blind test (2026-12-23): 0.67 to 1.0 in all 53 photo pairs of new
# types that matched; none of 78 right pairs of city streets refused
VEHICLE_SHARE_MAX = 0.5
# median distance between a point's positions in the two frames (1 is half a frame): at most
# 0.0003 in 33 photos and their own copies, at least 0.054 in the wrong matches above; chosen
# on these numbers, after the blind test
COPY_SHIFT_MAX = 0.01
GRID_COLS, GRID_ROWS = 8, 6
DEGENERATE_R2 = 0.98


def _np():
    import numpy as np
    return np


def structure_ids(class_names):
    """ADE20k class ids whose label counts as structure."""
    return {index for index, name in enumerate(class_names)
            if str(name).strip().lower() in STRUCTURE_NAMES}


def class_at(segment, x, y):
    """Class id at a pixel position of a downsampled segmentation grid."""
    grid_w, grid_h = segment["grid"]
    col = min(grid_w - 1, max(0, int(x / segment["width"] * grid_w)))
    row = min(grid_h - 1, max(0, int(y / segment["height"] * grid_h)))
    return segment["classes"][row * grid_w + col]


def same_picture(points):
    """True for a photo and its own copy at any size (not a cropped one): most matched points
    lie at the same spot of both frames."""
    from statistics import median
    # shortcut: two dashcam photos that share little but the car's own bonnet count as a copy
    # too; ask for matches all over the frame if that shows
    return median(max(abs(x - ref_x), abs(y - ref_y))
                  for x, y, ref_x, ref_y in points) < COPY_SHIFT_MAX


def vehicle_share(points, segments, query, ref):
    """Share of the matched points on a vehicle, in the picture where it is higher; None
    when a picture has no segmentation."""
    pictures = {entry["image"]: entry for entry in segments.get("results") or []
                if not entry.get("error")}
    if query not in pictures or ref not in pictures:
        return None
    vehicles = {index for index, name in enumerate(segments.get("class_names") or [])
                if str(name).strip().lower() in VEHICLE_NAMES}

    def share(picture, x, y):
        return sum(class_at(picture, (point[x] + 1) / 2 * picture["width"],
                            (point[y] + 1) / 2 * picture["height"]) in vehicles
                   for point in points) / len(points)
    return max(share(pictures[query], 0, 1), share(pictures[ref], 2, 3))


def structure_cells(points, width, height, grid=(GRID_COLS, GRID_ROWS)):
    """Distinct query grid cells holding at least one structure match."""
    cols, rows = grid
    cells = {(min(cols - 1, int(x * cols / width)),
              min(rows - 1, int(y * rows / height))) for x, y in points}
    return len(cells)


def degenerate(points, threshold=DEGENERATE_R2):
    """True when the points lie essentially on one line (horizon, ground plane)."""
    np = _np()
    if len(points) < 8:
        return True
    x = np.asarray([point[0] for point in points], dtype=float)
    y = np.asarray([point[1] for point in points], dtype=float)
    if x.std() < 1e-6 or y.std() < 1e-6:
        return True
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    total = float(((y - y.mean()) ** 2).sum())
    if total <= 0:
        return True
    explained = 1.0 - float((residual ** 2).sum()) / total
    return explained > threshold


def mutual_sift(query, ref):
    """Number of mutually best SIFT matches between two images."""
    from .vmatch import _cv, feats
    query_feats, ref_feats = feats(query), feats(ref)
    if (query_feats is None or ref_feats is None
            or query_feats[1] is None or ref_feats[1] is None):
        return 0
    cv2 = _cv()
    forward = cv2.BFMatcher(cv2.NORM_L2).match(query_feats[1], ref_feats[1])
    reverse = cv2.BFMatcher(cv2.NORM_L2).match(ref_feats[1], query_feats[1])
    best_reverse = {match.queryIdx: match.trainIdx for match in reverse}
    return sum(1 for match in forward
               if best_reverse.get(match.trainIdx) == match.queryIdx)


def _row_for(results, path):
    """The worker reply row for ``path`` (rows echo the path sent), or None."""
    wanted = os.path.realpath(path)
    for row in results:
        image = row.get("image")
        if image is not None and (image == path or os.path.realpath(image) == wanted):
            return row
    return None


def verify_failed(outcome):
    """True when verify_pair could not score the pair (worker stopped, unreadable file).

    Such an outcome comes back as a noise-band non-match with frac50 0, but nothing was
    scored: a rival checked this way is unscored, never a rival "at noise level". A match
    refused for its vehicle was scored."""
    reasons = (outcome or {}).get("reasons") or []
    return (bool(reasons) and not outcome.get("same_place")
            and outcome.get("band") != "vehicle"
            and not str(reasons[0]).startswith(("low confident", "diffuse match")))


def verify_pair(query, ref, session=None, diagnostics=True):
    """Decide whether a query/ref pair is the same place.

    The decision is the reference signal: ``frac50``, the fraction of the
    query-side certainty map above 0.5, must reach FRAC50_THRESHOLD (3x the
    measured negative maximum), and less than VEHICLE_SHARE_MAX of the surest
    matched points may lie on a vehicle, unless REF is a copy of the photo.
    Returns {"same_place", "score", "frac50", "frac90", "band", "reasons",
    "components"}; the geometric and structure components are diagnostics
    only. ``session`` is an optional MatchSession
    reused across pairs (only if it was loaded with the same query).
    """
    if session is not None and getattr(session, "query", None) != query:
        if hasattr(session, "set_query"):
            session.set_query(query)
    from .vmatch import FRAC50_NEGATIVE_MAX, FRAC50_THRESHOLD, FRAC90_MIN, sharp
    own = session is None or getattr(session, "query", None) != query
    if own:
        from .deepmatch import MatchSession
        session = MatchSession(query)
    try:
        dense = session.roma([ref])
        row = _row_for(dense.get("results") or [], ref) or {}
        passes = (float(row.get("certainty_fraction") or 0.0) >= FRAC50_THRESHOLD
                  and sharp(row.get("certainty_frac90")))
        segments = (session.segment([query, ref])
                    if diagnostics or passes and row.get("points") else None)
        second = session.score([ref]) if diagnostics else None
    finally:
        if own:
            session.close()
    if "error" in dense:
        return {"same_place": False, "score": 0.0, "frac50": 0.0, "frac90": 0.0,
                "band": "noise", "reasons": [f"backend error: {dense['error']}"]}
    results = dense.get("results") or []
    row = _row_for(results, ref)
    if results and row is None:  # a reply meant for another request: never score it
        return {"same_place": False, "score": 0.0, "frac50": 0.0, "frac90": 0.0,
                "band": "noise",
                "reasons": [f"backend error: matcher replied for {results[0].get('image')!r}, "
                            f"not {ref!r}"]}
    row = row or {}
    if row.get("error"):
        return {"same_place": False, "score": 0.0, "frac50": 0.0, "frac90": 0.0,
                "band": "noise", "reasons": [row["error"]]}
    frac50 = float(row.get("certainty_fraction") or 0.0)
    frac90 = float(row.get("certainty_frac90") or 0.0)
    diffuse = frac50 >= FRAC50_THRESHOLD and not sharp(row.get("certainty_frac90"))
    same = frac50 >= FRAC50_THRESHOLD and not diffuse
    if diffuse:
        band = "diffuse"
        reasons = ["diffuse match: no near-certain matches (frac90 below "
                   f"{FRAC90_MIN}), typical of foliage; not a same-place match"]
    else:
        band = "same" if same else ("weak" if frac50 > FRAC50_NEGATIVE_MAX else "noise")
        reasons = [] if same else ["low confident-certainty fraction"]
    if same and row.get("points") and not same_picture(row["points"]):
        share = vehicle_share(row["points"], segments, query, ref)
        if share is None:
            reasons = [f"vehicles not checked: {segments.get('error') or 'no segmentation'}"]
        elif share >= VEHICLE_SHARE_MAX:
            same, band = False, "vehicle"
            reasons = [f"{share:.0%} of the surest matched points lie on a vehicle, and the same "
                       "type stands at many places; not a same-place match"]
    components = {"certainty_fraction": frac50, "certainty_frac90": frac90,
                  "certainty_fraction_masked": row.get("certainty_fraction_masked"),
                  "certainty_fraction_fixed": row.get("certainty_fraction_fixed"),
                  "certainty_mean": row.get("certainty_mean"),
                  "confident": row.get("confident")}
    if diagnostics:
        from .vmatch import _query_frame, dense_components, fundamental_fit, homography_fit
        if "error" in segments or "error" in second:
            reason = segments.get("error") or second.get("error")
            return {"same_place": same, "score": round(frac50, 4), "frac50": frac50,
                    "frac90": frac90, "band": band, "reasons": reasons + [reason],
                    "components": components}
        seg = {entry["image"]: entry for entry in segments.get("results", [])
               if not entry.get("error")}
        qseg, rseg = seg.get(query), seg.get(ref)
        names = segments.get("class_names") or []
        structure = structure_ids(names)
        width, height, _skyline = _query_frame(query)
        ref_width, ref_height = row.get("size") or (width, height)
        points = row.get("points") or []
        structure_points = []
        for point in points:
            ax, ay = (point[0] + 1) / 2 * width, (point[1] + 1) / 2 * height
            bx, by = (point[2] + 1) / 2 * ref_width, (point[3] + 1) / 2 * ref_height
            if (qseg and rseg and class_at(qseg, ax, ay) in structure
                    and class_at(rseg, bx, by) in structure):
                structure_points.append(((ax, ay), (bx, by)))
        cells = structure_cells([a for a, _b in structure_points], width, height)
        a = [point[0] for point in structure_points]
        b = [point[1] for point in structure_points]
        _F, f_mask = fundamental_fit(a, b)
        _H, h_mask = homography_fit(a, b)
        f_inliers = int(f_mask.sum()) if f_mask is not None else 0
        h_inliers = int(h_mask.sum()) if h_mask is not None else 0
        model = "H" if h_inliers >= f_inliers else "F"
        inlier_points = ([a[i] for i in range(len(a))
                          if (h_mask if model == "H" else f_mask) is not None
                          and (h_mask if model == "H" else f_mask)[i]])
        components.update({
            "structure_matches": len(structure_points), "structure_cells": cells,
            "f_inliers": f_inliers, "h_inliers": h_inliers,
            "geometry_inliers": max(f_inliers, h_inliers), "geometry_model": model,
            "degenerate": model == "F" and degenerate(inlier_points),
            "second_inliers": int((_row_for(second.get("results") or [], ref) or {})
                                  .get("inliers", 0)),
            "mutual": mutual_sift(query, ref),
            **dense_components(query, row)})
    return {"same_place": same, "score": round(frac50, 4), "frac50": round(frac50, 4),
            "frac90": round(frac90, 4), "band": band, "reasons": reasons,
            "components": components}
