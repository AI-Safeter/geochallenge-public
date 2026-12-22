"""Render the DEM terrain silhouette over a query photo and score it.

The camera is fitted to the photo skyline by least squares: pitch, roll and a
small FOV scale are solved before drawing, so a level-camera assumption cannot
bias the residual. The second (nearer) ridge layer is drawn as well.
"""
import math
import os
from functools import lru_cache


def _np():
    import numpy as np
    return np


_HORIZONS = {}


def _horizon_cached(lat, lon, dem):
    """Horizon layers at a rounded position (a heading scan reuses one horizon)."""
    key = (round(lat, 6), round(lon, 6), dem)
    if key not in _HORIZONS:
        from .horizon_verify import horizon_layers, tile_for
        _HORIZONS[key] = horizon_layers(lat, lon, dem=tile_for(lat, lon, dem))
    return _HORIZONS[key]


@lru_cache(maxsize=8)
def _photo_skyline(path, _stamp):
    """The photo's skyline, read once a photo (over a second at 12 megapixels)."""
    from .terrain import skyline_from_photo
    return skyline_from_photo(path)


def _fit_camera(photo_y, bearings, dem_elev, heading, fov, width, height,
                scale_bounds=(0.5, 2.0), roll_bounds=(-30.0, 30.0), yaw_bound=8.0):
    """Least-squares pitch/roll/fov-scale (+-heading) fit of the horizon to the photo.

    The cost is a trimmed mean of squared residuals: foreground trees, poles
    and buildings must not dominate the fit.
    """
    np = _np()
    from .horizon_verify import project_points
    best = {"yaw": heading, "pitch": 0.0, "roll": 0.0, "scale": 1.0}

    def residuals(params):
        camera = {"yaw": params["yaw"], "fov": max(10.0, fov * params["scale"]),
                  "pitch": params["pitch"], "roll": params["roll"]}
        _x, y = project_points(bearings, dem_elev, camera, width, height)
        if np.isnan(y).any():
            return None
        return y - photo_y

    def cost(params):
        residual = residuals(params)
        if residual is None:
            return 1e18
        squares = np.sort(residual ** 2)
        keep = max(10, int(len(squares) * 0.7))
        return float(squares[:keep].mean())

    best_cost = cost(best)
    steps = {"yaw": 2.0, "pitch": 2.0, "roll": 1.0, "scale": 0.04}
    for _round in range(40):
        improved = False
        for key in ("yaw", "pitch", "roll", "scale"):
            for sign in (-1.0, 1.0):
                trial = dict(best)
                trial[key] += sign * steps[key]
                if key == "scale":
                    trial[key] = min(scale_bounds[1], max(scale_bounds[0], trial[key]))
                elif key == "roll":
                    trial[key] = min(roll_bounds[1], max(roll_bounds[0], trial[key]))
                elif key == "yaw":
                    offset = (trial[key] - heading + 180) % 360 - 180
                    trial[key] = heading + max(-yaw_bound, min(yaw_bound, offset))
                value = cost(trial)
                if value < best_cost - 1e-9:
                    best, best_cost, improved = trial, value, True
        if not improved:
            if max(steps.values()) < 0.005:
                break
            steps = {key: value / 2.0 for key, value in steps.items()}
    return best, math.sqrt(best_cost)


def render_skyline(image_path, lat, lon, heading, fov, out_path=None, dem="copernicus",
                   step=0.1, scale_bounds=None, roll_bounds=None):
    """Fit and draw the DEM horizon (and second ridge layer) over the photo."""
    from PIL import Image, ImageDraw

    from .horizon_verify import _lookup_nan, camera_focal, lookup_horizon, project_points
    np = _np()
    photo = _photo_skyline(image_path, os.path.getmtime(image_path))
    if not photo["ys"]:
        return {"error": "no skyline could be extracted from the photo"}
    width, height = photo["width"], photo["height"]
    hor = _horizon_cached(lat, lon, dem)
    focal = camera_focal(width, fov)
    photo_x = np.asarray(photo["xs"], dtype=float)
    photo_y = np.asarray(photo["ys"], dtype=float)
    bearings = (heading + np.degrees(np.arctan((photo_x - width / 2.0) / focal))) % 360
    valid = ((bearings >= heading - fov / 2.0) & (bearings <= heading + fov / 2.0))
    if valid.sum() < 20:
        return {"error": "photo skyline does not overlap the requested view"}
    photo_x, photo_y, bearings = photo_x[valid], photo_y[valid], bearings[valid]
    dem_elev = lookup_horizon(hor, bearings)
    fitted, residual_px = _fit_camera(photo_y, bearings, dem_elev,
                                     heading, fov, width, height,
                                     scale_bounds=scale_bounds or (0.5, 2.0),
                                     roll_bounds=roll_bounds or (-30.0, 30.0))
    camera = {"yaw": heading, "fov": max(10.0, fov * fitted["scale"]),
              "pitch": fitted["pitch"], "roll": fitted["roll"]}
    draw_bearings = np.arange(heading - fov / 2.0, heading + fov / 2.0, step) % 360
    first_elev = lookup_horizon(hor, draw_bearings)
    second_elev = _lookup_nan(hor, "second", draw_bearings)
    rx, ry = project_points(draw_bearings, first_elev, camera, width, height)
    sx, sy = project_points(draw_bearings, second_elev, camera, width, height)
    fitted_focal = camera_focal(width, camera["fov"])
    photo_elev_fit = np.degrees(np.arctan((height / 2.0 - photo_y) / fitted_focal))
    relief = float(photo_elev_fit.max() - photo_elev_fit.min())
    out = {"image": image_path, "at": [lat, lon], "heading": heading, "fov": fov,
           "dem": dem, "columns": int(valid.sum()),
           "fit": {"pitch_deg": round(fitted["pitch"], 2),
                   "roll_deg": round(fitted["roll"], 2),
                   "fov_scale": round(fitted["scale"], 3),
                   "fov_fitted_deg": round(camera["fov"], 1)},
           "rmse_px": round(residual_px, 1),
           "rmse_deg": round(math.degrees(math.atan(residual_px / focal)), 2),
           "photo_relief_deg": round(relief, 2),
           "ground_m": round(float(hor["elevation_m"]), 1)}
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        base = Image.open(image_path).convert("RGB")
        scale = min(1.0, 1600.0 / base.width)
        base = base.resize((int(base.width * scale), int(base.height * scale)), Image.LANCZOS)
        draw = ImageDraw.Draw(base)
        first = [(x * scale, y * scale) for x, y in zip(rx, ry)
                 if not (math.isnan(x) or math.isnan(y))]
        if len(first) > 1:
            draw.line(first, fill=(255, 40, 40), width=3)  # skyline
        layer2 = [(x * scale, y * scale) for x, y in zip(sx, sy)
                  if not (math.isnan(x) or math.isnan(y))]
        if len(layer2) > 1:
            draw.line(layer2, fill=(255, 200, 0), width=2)  # nearer ridge layer
        base.save(out_path)
        out["overlay"] = out_path
    return out
