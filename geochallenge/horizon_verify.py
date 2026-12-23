"""DEM horizon helpers shared by ``render-skyline`` and ``peaks``.

- ``horizon_layers``: the skyline angle per azimuth plus the second visible
  ridge layer in front of it, its terrain height and range;
- ``project_points``: pixel positions of world directions for a camera with
  yaw, FOV, pitch and roll;
- ``tile_for``: an SRTM or Copernicus 30 m DEM tile.
"""
import math
import os

from .terrain import AZIMUTH_STEP, _ray_angles, _sample, cache_dir, load_tile
from .util import http_bytes

COPERNICUS_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
                  "Copernicus_DSM_COG_10_{tile}/Copernicus_DSM_COG_10_{tile}.tif")


def _np():
    import numpy as np
    return np


def camera_focal(width, fov):
    return (width / 2.0) / math.tan(math.radians(fov) / 2.0)


def project_points(bearings, elevations, camera, width, height):
    """Pixel (x, y) arrays for world directions seen by the camera.

    ``camera`` carries yaw (compass), fov, pitch and roll (degrees). Columns
    off the camera axis return NaN.
    """
    np = _np()
    focal = camera_focal(width, camera["fov"])
    cx, cy = width / 2.0, height / 2.0
    b = np.radians(np.asarray(bearings, dtype=float))
    e = np.radians(np.asarray(elevations, dtype=float))
    east, north, vert = np.sin(b) * np.cos(e), np.cos(b) * np.cos(e), np.sin(e)
    yaw = math.radians(camera["yaw"])
    pitch = math.radians(camera.get("pitch", 0.0))
    roll = math.radians(camera.get("roll", 0.0))
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch),
                    math.sin(pitch)])
    right0 = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    up0 = np.cross(right0, fwd)
    right = right0 * math.cos(roll) + up0 * math.sin(roll)
    up = up0 * math.cos(roll) - right0 * math.sin(roll)
    z = east * fwd[0] + north * fwd[1] + vert * fwd[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = cx + focal * (east * right[0] + north * right[1] + vert * right[2]) / z
        y = cy - focal * (east * up[0] + north * up[1] + vert * up[2]) / z
    valid = z > 1e-6
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan)


def lookup_horizon(hor, bearings):
    """Interpolate horizon elevations (circularly) at the given bearings."""
    np = _np()
    azimuths = np.asarray(hor["azimuths"], dtype=float)
    values = np.asarray(hor["elevations"], dtype=float)
    extended_az = np.concatenate([azimuths - 360, azimuths, azimuths + 360])
    extended_v = np.concatenate([values, values, values])
    return np.interp(np.asarray(bearings, dtype=float) % 360, extended_az, extended_v)


def _lookup_nan(hor, key, bearings):
    """Interpolate a possibly-NaN profile; NaN where no data nearby."""
    np = _np()
    azimuths = np.asarray(hor["azimuths"], dtype=float)
    values = np.asarray(hor[key], dtype=float)
    valid = ~np.isnan(values)
    if valid.sum() < 3:
        return np.full(len(np.atleast_1d(bearings)), np.nan)
    extended_az = np.concatenate([azimuths[valid] - 360, azimuths[valid], azimuths[valid] + 360])
    extended_v = np.concatenate([values[valid], values[valid], values[valid]])
    out = np.interp(np.asarray(bearings, dtype=float) % 360, extended_az, extended_v, left=np.nan, right=np.nan)
    # np.interp does not propagate NaN at gaps; mark bearings in gaps
    idx = np.searchsorted(azimuths[valid], np.asarray(bearings) % 360)
    for k, i in enumerate(idx):
        j = min(i, len(azimuths[valid]) - 1)
        if not valid[j]:
            out[k] = np.nan
    return out


# ---------------------------------------------------------------- horizons ---

def horizon_layers(lat, lon, dem=None, eye=1.6, azimuth_step=AZIMUTH_STEP, distances=None):
    """Like terrain.horizon but also returns the second visible ridge layer.

    ``elevations`` is the skyline angle per azimuth, ``second`` the highest
    angle below it (the nearer ridge in front), ``terrain_m`` the DEM height at
    the skyline point and ``distances`` its range.
    """
    np = _np()
    if dem is None:
        dem = load_tile(lat, lon)
    (lat0, lon0, azimuths, _distances, dist, lats, lons, ground, _eye_height, angles,
     best, columns) = _ray_angles(lat, lon, dem, eye, azimuth_step, distances)
    first = angles[columns, best]
    second = np.full(angles.shape[0], np.nan)
    for i, k in enumerate(best):
        if k > 0:
            second[i] = angles[i, :k].max()
    terrain_m = _sample(dem, lat0, lon0, lats[columns, best], lons[columns, best])
    return {"azimuths": azimuths, "elevations": first, "second": second,
            "distances": dist[0, best], "terrain_m": terrain_m, "elevation_m": ground}


def copernicus_tile(lat, lon, timeout=300):
    """Copernicus 30 m DEM resampled to the SRTM 3601 grid (keyless AWS bucket)."""
    from PIL import Image
    np = _np()
    lat0, lon0 = math.floor(lat), math.floor(lon)
    short = (f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}_00_"
             f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}_00")
    name = short + "_DEM"
    path = os.path.join(cache_dir(), short + "_copernicus.tif")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        raw = http_bytes(COPERNICUS_URL.format(tile=name), timeout=timeout)
        with open(path, "wb") as handle:
            handle.write(raw)
    with Image.open(path) as picture:
        array = np.asarray(picture, dtype=float)
    rows, columns = ((np.arange(3601) / 3600.0 * (size - 1)).round().astype(int)
                     for size in array.shape)  # north of 50 degrees it has fewer columns
    return array[np.ix_(rows, columns)]


def tile_for(lat, lon, dem="srtm"):
    if dem == "copernicus":
        return copernicus_tile(lat, lon)
    return load_tile(lat, lon)
