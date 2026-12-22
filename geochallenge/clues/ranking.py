"""Score dense correspondences for candidate ranking.

Raw inlier counts over-reward repetitive facades, so a candidate is described
by several numbers instead: MAGSAC inliers, the inlier ratio among matches,
how much of the query an 8x6 grid actually covers (sky and the bottom road
strip excluded), the mean match confidence, the median epipolar residual and
the MegaLoc similarity.
"""
import bisect
import math

from .vmatch import FRAC50_THRESHOLD, sharp

GRID_COLS, GRID_ROWS = 8, 6
BOTTOM_STRIP = 0.86
DENSE_TOP = 30
CONFIDENCE_MIN = 0.5
ERROR_SCALE = 0.6


def _np():
    import numpy as np
    return np


def skyline_at(skyline, x):
    """Interpolated sky boundary row for column ``x`` (0 when unknown)."""
    if not skyline:
        return 0.0
    xs, ys = skyline["xs"], skyline["ys"]
    if not xs:
        return 0.0
    i = bisect.bisect_left(xs, x)
    if i <= 0:
        return float(ys[0])
    if i >= len(xs):
        return float(ys[-1])
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else float(y0)


def coverage(points, width, height, skyline=None, bottom=BOTTOM_STRIP,
             grid=(GRID_COLS, GRID_ROWS)):
    """Fraction of allowed query grid cells holding at least one inlier.

    Cells above the photo skyline (sky) and below ``bottom * height`` (road,
    cars) are excluded from the denominator.
    """
    cols, rows = grid
    allowed = set()
    for r in range(rows):
        for c in range(cols):
            cx = (c + 0.5) * width / cols
            cy = (r + 0.5) * height / rows
            if cy > bottom * height:
                continue
            if skyline is not None and cy < skyline_at(skyline, cx):
                continue
            allowed.add((r, c))
    hits = set()
    for x, y in points:
        if not (0 <= x < width and 0 <= y < height):
            continue
        if y > bottom * height:
            continue
        if skyline is not None and y < skyline_at(skyline, x):
            continue
        c = min(cols - 1, int(x * cols / width))
        r = min(rows - 1, int(y * rows / height))
        if (r, c) in allowed:
            hits.add((r, c))
    return len(hits) / len(allowed) if allowed else 0.0


def score_dense(points, confidence, width, height, skyline=None, candidate_size=None):
    """Components for one dense match field.

    ``points`` are (x0, y0, x1, y1) normalised to [-1, 1] per image and
    ``confidence`` is the per-match confidence. Inliers use the package's
    MAGSAC scorer in pixel coordinates (2 px threshold); coverage maps the
    inlier query coordinates back to the original query pixels.
    """
    from .vmatch import fundamental_fit
    keep = [i for i, value in enumerate(confidence) if value >= CONFIDENCE_MIN]
    if not keep:  # RoMa certainty is not calibrated to 0.5: keep the best ones
        keep = sorted(range(len(confidence)), key=lambda i: -confidence[i])[:1000]
    points = [points[i] for i in keep]
    confidence = [confidence[i] for i in keep]
    matches = len(points)
    if not matches:
        return {"inliers": 0, "matches": 0, "inlier_ratio": 0.0,
                "coverage": 0.0, "mean_confidence": 0.0, "median_error": 0.0}
    cand_w, cand_h = candidate_size or (width, height)
    a = [((row[0] + 1) / 2 * width, (row[1] + 1) / 2 * height) for row in points]
    b = [((row[2] + 1) / 2 * cand_w, (row[3] + 1) / 2 * cand_h) for row in points]
    F, mask = fundamental_fit(a, b)
    if mask is None:
        inliers, inlier_points, inlier_confidence = 0, [], []
        median_error = float("inf")
    else:
        inliers = int(mask.sum())
        inlier_points = [a[i] for i in range(matches) if mask[i]]
        inlier_confidence = [confidence[i] for i in range(matches) if mask[i]]
        median_error = median_sampson(F, a, b)
    return {"inliers": inliers, "matches": matches,
            "inlier_ratio": round(inliers / matches, 4),
            "coverage": round(coverage(inlier_points, width, height, skyline), 4),
            "mean_confidence": (round(sum(inlier_confidence) / len(inlier_confidence), 4)
                                if inlier_confidence else 0.0),
            "median_error": round(median_error, 4) if median_error != float("inf") else None}


def median_sampson(F, points0, points1):
    """Median Sampson (epipolar) distance in pixels; lower is a better fit."""
    np = _np()
    x1 = np.hstack([np.asarray(points0, float), np.ones((len(points0), 1))])
    x2 = np.hstack([np.asarray(points1, float), np.ones((len(points1), 1))])
    Fx1, Ftx2 = x1 @ F.T, x2 @ F
    numerator = np.sum(x2 * Fx1, axis=1) ** 2
    denominator = (Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 +
                   Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2)
    errors = np.sqrt(np.maximum(numerator / np.maximum(denominator, 1e-12), 0))
    return float(np.median(errors))


def quality(inliers, matches, coverage_fraction, mean_confidence, median_error=0.0):
    """Visual quality of a dense match: inliers discounted by their evidence.

    Discounts: inlier ratio among matches, query coverage, mean confidence and
    the sharpness of the epipolar fit (median Sampson error).
    """
    ratio = inliers / matches if matches else 0.0
    sharpness = math.exp(-((median_error / ERROR_SCALE) ** 2))
    return (inliers * (0.5 + 0.5 * ratio) * (0.5 + 0.5 * coverage_fraction)
            * (0.5 + 0.5 * mean_confidence) * sharpness)


# the top's bar, higher than the one for a single pair: a solve compares hundreds of views.
# Over 160 tiles without the place the best wrong pair scored 0.0035 (its second view 0.0034);
# of 25 solves whose best view was at the place 23 scored 0.0193 or more (2026-12-22)
FOUND_MIN = 0.01
FOUND_K = 10.0
VERDICT_NEIGHBOUR_M = 80.0
VERDICT_FAR_M = 300.0


def _distance_m(a, b):
    from ..util import distance_m
    return distance_m(a["lat"], a["lon"], b["lat"], b["lon"])


def dedupe_rows(rows):
    """Best row per pano and heading bucket (duplicate views otherwise inflate z)."""
    best = {}
    for row in rows:
        key = (row.get("panoid"), round(float(row.get("yaw") or 0) / 10.0))
        if key not in best or row["frac50_masked"] > best[key]["frac50_masked"]:
            best[key] = row
    return sorted(best.values(), key=lambda row: -row["frac50_masked"])


def place_verdict(rows, allow_found=True):
    """The one FOUND/LEAD/NONE rule, from full-size FOV-70 masked scores only.

    FOUND: top masked frac50 >= FOUND_MIN with near-certain matches (frac90 >= FRAC90_MIN),
    a distinct pano within 80 m that passes as a single pair does (FRAC50_THRESHOLD), and
    top >= 10x every row beyond 300 m. Stage B nominates only,
    so ``allow_found=False`` caps the outcome at LEAD.
    NONE: a top under FRAC50_THRESHOLD, no more than 10x those far rows.
    """
    usable = [row for row in rows
              if row.get("frac50_masked") is not None and row.get("panoid")]
    usable = dedupe_rows(usable)
    if not usable:
        return {"verdict": "NONE", "top": None, "margin": None, "far_max": 0.0,
                "neighbour_max": 0.0, "far_m": None,
                "checks": {"top": False, "two_view": False, "far": False}}
    top = usable[0]
    top_score = top["frac50_masked"]
    neighbour_max = max([row["frac50_masked"] for row in usable[1:]
                         if row["panoid"] != top["panoid"] and sharp(row.get("frac90"))
                         and _distance_m(top, row) <= VERDICT_NEIGHBOUR_M], default=0.0)
    far_rows = [row for row in usable[1:] if _distance_m(top, row) > VERDICT_FAR_M]
    far_row = max(far_rows, key=lambda row: row["frac50_masked"], default=None)
    far_max = far_row["frac50_masked"] if far_row else 0.0
    margin = top_score / far_max if far_max > 0 else None
    checks = {"top": top_score >= FOUND_MIN,
              "two_view": neighbour_max >= FRAC50_THRESHOLD,
              "far": far_max == 0 or top_score >= FOUND_K * far_max,
              # near-certain matches on the top view: foliage-only matches are diffuse
              "sharp": sharp(top.get("frac90"))}
    if all(checks.values()) and allow_found:
        outcome = "FOUND"
    elif top_score >= FRAC50_THRESHOLD or checks["far"]:
        outcome = "LEAD"
    else:
        outcome = "NONE"
    return {"verdict": outcome, "top": top,
            "margin": round(margin, 2) if margin is not None else None,
            "far_max": round(far_max, 4), "neighbour_max": round(neighbour_max, 4),
            "far_m": round(_distance_m(top, far_row)) if far_row else None,
            "checks": checks}
