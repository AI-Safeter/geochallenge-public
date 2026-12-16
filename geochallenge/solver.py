"""Fuse skyline, terrain, sweep, Street View and matching into a text-only solve.

Every stage returns numbers: a skyline prior per grid cell, per-candidate sky
scores, a matcher z-score and a consistency check against neighbouring views.
The final score combines them so a blind agent gets FOUND / LEAD / NONE rows
with map links instead of images to look at.
"""
import math

from .clues.vmatch import FRAC50_THRESHOLD
from .terrain import horizon, skyline_from_photo

SKY_SCALE = 0.35
YAW_TOLERANCE = 25.0
SKY_FLOOR = 0.05
DEFAULT_FOVS = (58, 63, 68, 73)
DEFAULT_STEP = 0.0015
VERIFY_TOP = 25


def _np():
    import numpy as np
    return np


def _angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def _bbox(bbox):
    if isinstance(bbox, str):
        return tuple(float(value) for value in bbox.split(","))
    return tuple(float(value) for value in bbox)


def skyline_template(image, x0=None, x1=None):
    """Photo skyline downsampled to ~70 points (the prototype's density)."""
    photo = skyline_from_photo(image, x0, x1)
    if not photo["ys"]:
        return {"error": "no skyline could be extracted from the image"}
    np = _np()
    xs = np.asarray(photo["xs"], dtype=float)
    ys = np.asarray(photo["ys"], dtype=float)
    stride = max(1, round(len(xs) / 70))
    return {"xs": xs[::stride].tolist(), "ys": ys[::stride].tolist(),
            "width": photo["width"], "height": photo["height"]}


def photo_templates(photo, fovs=DEFAULT_FOVS):
    """Pixel offsets and mean-removed elevation angles per horizontal FOV."""
    np = _np()
    out = {}
    xs = np.asarray(photo["xs"], dtype=float)
    ys = np.asarray(photo["ys"], dtype=float)
    width, height = photo["width"], photo["height"]
    for fov in fovs:
        focal = (width / 2) / math.tan(math.radians(float(fov) / 2))
        offsets = np.degrees(np.arctan((xs - width / 2) / focal))
        elevations = np.degrees(np.arctan((height / 2 - ys) / focal))
        out[float(fov)] = (offsets, elevations - elevations.mean())
    return out


def profile_score(expected, profile):
    """Scale-aware skyline score in the same physical unit (degrees).

    ``expected`` is the photo template in degrees (mean-removed), ``profile``
    the DEM horizon segment in degrees at the same bearings. The score is the
    RMSE normalised by the photo profile's std (so a smaller FOV cannot win by
    flattening the prediction), plus one minus the zero-mean normalised
    cross-correlation (shape agreement), plus a penalty when the predicted
    relief is much smaller than the observed relief.
    """
    np = _np()
    expected = np.asarray(expected, dtype=float)
    centred = np.asarray(profile, dtype=float) - np.mean(profile, axis=-1, keepdims=True)
    photo_std = expected.std() + 1e-9
    relief_ratio = centred.std(axis=-1) / photo_std
    rmse = np.sqrt(((centred - expected) ** 2).mean(axis=-1))
    dot = (centred * expected).sum(axis=-1)
    ncc = dot / (np.sqrt((centred ** 2).sum(axis=-1) * (expected ** 2).sum()) + 1e-12)
    relief_penalty = np.maximum(0.0, 0.6 - relief_ratio) * 2.0
    return rmse / photo_std + (1.0 - ncc) + relief_penalty


def skyline_search(image, bbox, step=DEFAULT_STEP, fovs=DEFAULT_FOVS, x0=None, x1=None):
    """Grid-search the DEM horizon against the photo skyline for every cell.

    Returns cells sorted by rmse with {lat, lon, azimuth, fov, rmse, p_sky},
    where p_sky = exp(-(rmse / 0.35) ** 2).
    """
    np = _np()
    photo = skyline_template(image, x0, x1)
    if "error" in photo:
        return photo
    templates = photo_templates(photo, fovs)
    south, west, north, east = _bbox(bbox)
    centers = np.arange(0, 360, 1.0)
    cells = []
    for lat in np.arange(south, north, step):
        for lon in np.arange(west, east, step):
            profile = horizon(float(lat), float(lon))
            azimuths = np.asarray(profile["azimuths"])
            az_step = float(azimuths[1] - azimuths[0])
            size = len(azimuths)
            elevations = np.asarray(profile["elevations"])
            drop = np.asarray(profile["drop"])
            best = (9.0, None, None)
            for fov, (offsets, expected) in templates.items():
                index = (np.round((centers[:, None] + offsets[None, :]) / az_step)
                         .astype(int)) % size
                profile_at = elevations[index]
                mean = profile_at.mean(axis=1)
                score = profile_score(expected, profile_at)
                local_drop = drop[(np.round(centers / az_step).astype(int)) % size]
                score = np.where((mean > 3.0) & (mean < 7.5) &
                                 (local_drop > 5) & (local_drop < 35), score, 99)
                k = int(score.argmin())
                if score[k] < best[0]:
                    best = (float(score[k]), float(centers[k]), fov)
            cells.append({"lat": round(float(lat), 5), "lon": round(float(lon), 5),
                          "azimuth": best[1], "fov": best[2],
                          "rmse": round(best[0], 3),
                          "p_sky": math.exp(-((best[0] / SKY_SCALE) ** 2))})
    cells.sort(key=lambda cell: cell["rmse"])
    return {"image": image, "bbox": [south, west, north, east], "step": step,
            "photo": photo, "templates": templates, "cells": cells}


def rmse_at(profile, template, azimuth, step=0.5):
    """RMSE of one horizon profile against a photo template at a fixed azimuth."""
    np = _np()
    offsets, expected = template
    elevations = np.asarray(profile["elevations"])
    size = len(elevations)
    index = (np.round((azimuth + offsets) / step).astype(int)) % size
    profile_at = elevations[index]
    profile_at = profile_at - profile_at.mean()
    return float(np.sqrt(((profile_at - expected) ** 2).mean()))


def nearest_cell(cells, lat, lon):
    best = None
    for cell in cells:
        distance = (cell["lat"] - lat) ** 2 + (cell["lon"] - lon) ** 2
        if best is None or distance < best[0]:
            best = (distance, cell)
    return best[1] if best else None


def candidate_sky(candidate, cells, templates, step=0.5):
    """Sky prior for a candidate: grid cell (if aligned) or exact-point RMSE.

    The exact-point RMSE is evaluated at every template FOV and the best one is
    kept: the viewpoint's own horizon estimates the photo FOV better than the
    nearest grid cell does, and the sweep renders thumbnails at this FOV.
    """
    lat, lon = candidate["pos"]
    cell = nearest_cell(cells, lat, lon)
    cell_p = SKY_FLOOR
    if cell and cell.get("fov") is not None:
        if _angle_diff(candidate["yaw"], cell["azimuth"]) <= YAW_TOLERANCE:
            cell_p = cell["p_sky"]
    best = (None, 0.0, None)  # rmse, p_sky, fov
    if templates:
        profile = horizon(lat, lon)
        for fov, template in templates.items():
            exact_rmse = rmse_at(profile, template, candidate["yaw"], step)
            p = math.exp(-((exact_rmse / SKY_SCALE) ** 2))
            if best[0] is None or exact_rmse < best[0]:
                best = (exact_rmse, p, fov)
    return {**candidate, "sky": round(max(cell_p, best[1]), 4),
            "sky_rmse": None if best[0] is None else round(best[0], 3),
            "sky_fov": best[2]}


def z_score(value, median, mad):
    scale = 1.4826 * mad if mad > 0 else 1e-9
    return (value - median) / scale


def final_score(z, consistency):
    """Visual-only score: matcher z boosted by two-view consistency."""
    return round(z * (1 + 0.5 * consistency), 2)


DIFFERENT_PLACE_M = 60.0
# Margins: true 1.91 and 3.75, false 4.22 (benchmark rows) -> the margin alone
# never separates, so the frac50 checks (FRAC50_THRESHOLD from vmatch) carry the decision.
MARGIN_RATIO = 1.5


def _distance_m(a, b):
    from .util import distance_m
    return distance_m(a["lat"], a["lon"], b["lat"], b["lon"])


def gate_ranking(ranking, margin_ratio=MARGIN_RATIO,
                 frac50_threshold=FRAC50_THRESHOLD):
    """Set FOUND/LEAD/NONE from visual evidence only.

    The sky prior is deliberately absent: it is measured to be unreliable and
    may never veto a visual match. Rank 1 is FOUND when verify_pair accepts the
    top view and a neighbouring view (frac50 >= threshold on both) and it beats
    the best row more than 60 m away by ``margin_ratio``. Other rows are NONE.
    """
    if not ranking:
        return ranking
    best = ranking[0]
    false_rows = [row for row in ranking[1:]
                  if _distance_m(best, row) > DIFFERENT_PLACE_M]
    false_level = max((row["score"] for row in false_rows), default=0.0)
    margin = best["score"] / false_level if false_level > 0 else float("inf")
    checks = ((best.get("frac50") or 0) >= frac50_threshold,
              (best.get("neighbour_frac50") or 0) >= frac50_threshold,
              margin >= margin_ratio)
    outcome = ("FOUND" if all(checks) else
               "LEAD" if any(checks) else "NONE")
    for row in ranking:
        row["verdict"] = "NONE"
    best["verdict"] = outcome
    best["margin"] = round(margin, 2) if margin != float("inf") else None
    best["false_level"] = round(false_level, 2)
    best["gate"] = {"frac50": checks[0], "neighbour_frac50": checks[1],
                    "margin": checks[2]}
    return ranking


def cluster_mean(cells, size=5):
    """Mean rmse of the best spatial cluster of ``size`` cells."""
    ordered = sorted(cells, key=lambda cell: cell["rmse"])
    best = None
    for seed in ordered[:10]:
        near = sorted(cells, key=lambda cell: ((cell["lat"] - seed["lat"]) ** 2 +
                                              (cell["lon"] - seed["lon"]) ** 2))[:size]
        mean = sum(cell["rmse"] for cell in near) / len(near)
        if best is None or mean < best:
            best = mean
    return best


def rank_cities(cities, image, step=DEFAULT_STEP, fovs=DEFAULT_FOVS, search=None):
    """Run the skyline search per city bbox and rank cities by best cluster rmse."""
    search = search or skyline_search
    ranking = []
    for city in cities:
        result = search(image, city["bbox"], step=step, fovs=fovs)
        if "error" in result:
            ranking.append({"name": city["name"], "bbox": city["bbox"],
                            "error": result["error"]})
            continue
        cells = result["cells"]
        ranking.append({"name": city["name"], "bbox": city["bbox"],
                        "best_rmse": round(min(cell["rmse"] for cell in cells), 3),
                        "cluster_rmse": round(cluster_mean(cells), 3),
                        "cells": len(cells)})
    ranking.sort(key=lambda row: row.get("cluster_rmse", 99))
    return {"image": image, "step": step, "ranking": ranking}
