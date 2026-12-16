"""SRTM terrain: DEM tile download/cache, horizon profiles and photo skylines.

Elevation data comes from the AWS Terrain Tiles mirror of SRTM 1-arcsecond
tiles (3601x3601 big-endian int16, one degree per tile), cached under
``<repo>/.cache/dem`` (``$GEOCHALLENGE_CACHE/dem`` when that is set). ``horizon``
turns a DEM into the elevation angle of the skyline in every direction;
``skyline_from_photo`` extracts the matching sky/terrain boundary from a photo,
so the two can be compared numerically.
"""
import gzip
import math
import os

from .util import CACHE_ROOT, http_bytes

TILE_SIZE = 3601
CURVATURE_K = 2 * 6371000 / 0.87  # earth radius scaled for refraction
TILE_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi/{hemi}/{tile}.hgt.gz"
AZIMUTH_STEP = 0.5
_TILES = {}


def _np():
    import numpy as np
    return np


def cache_dir():
    root = os.environ.get("GEOCHALLENGE_CACHE", CACHE_ROOT)
    return os.path.join(root, "dem")


def tile_name(lat, lon):
    """SRTM tile name for a point, e.g. S23W061 for lat -22.52, lon -60.96."""
    lat0, lon0 = math.floor(lat), math.floor(lon)
    return (f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}"
            f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}")


def tile_path(name):
    return os.path.join(cache_dir(), name + ".hgt")


def load_tile(lat, lon):
    """1-degree SRTM tile containing a point, downloaded on first use."""
    np = _np()
    name = tile_name(lat, lon)
    if name in _TILES:
        return _TILES[name]
    path = tile_path(name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        raw = gzip.decompress(http_bytes(
            TILE_URL.format(hemi=name[:3], tile=name), timeout=120))
        temp = path + ".tmp"
        with open(temp, "wb") as handle:
            handle.write(raw)
        os.replace(temp, path)
    tile = np.fromfile(path, dtype=">i2")
    if tile.size != TILE_SIZE * TILE_SIZE:
        raise ValueError(f"DEM tile {path} has {tile.size} samples, "
                         f"expected {TILE_SIZE * TILE_SIZE}")
    tile = tile.reshape(TILE_SIZE, TILE_SIZE)
    _TILES[name] = tile
    return tile


def _sample(dem, lat0, lon0, lats, lons):
    """Nearest-neighbour DEM lookup; lat0/lon0 is the tile's SW corner."""
    np = _np()
    rows = np.clip(np.round((lat0 + 1 - np.asarray(lats, dtype=float)) * 3600).astype(int),
                   0, TILE_SIZE - 1)
    cols = np.clip(np.round((np.asarray(lons, dtype=float) - lon0) * 3600).astype(int),
                   0, TILE_SIZE - 1)
    return dem[rows, cols].astype(float)


def _ray_angles(lat, lon, dem, eye, azimuth_step, distances):
    """DEM ray sampling shared by ``horizon`` and ``horizon_verify.horizon_layers``.

    ``dem`` is the loaded tile at floor(lat), floor(lon). Returns (lat0, lon0,
    azimuths, distances, dist, lats, lons, ground, eye_height, angles, best,
    columns): ``distances`` with its default filled in, ``angles`` the elevation
    angle of every sample (azimuth x distance) and ``best`` the index of the
    highest one per azimuth.
    """
    np = _np()
    lat0, lon0 = math.floor(lat), math.floor(lon)
    azimuths = np.arange(0, 360, azimuth_step)
    if distances is None:
        distances = np.concatenate([np.arange(300, 3000, 40.0),
                                    np.arange(3000, 22000, 80.0)])
    az = np.radians(azimuths)[:, None]
    dist = np.asarray(distances, dtype=float)[None, :]
    lats = lat + dist * np.cos(az) / 111320.0
    lons = lon + dist * np.sin(az) / (111320.0 * math.cos(math.radians(lat)))
    ground = float(_sample(dem, lat0, lon0, lat, lon))
    eye_height = ground + eye
    curvature = dist * dist / CURVATURE_K
    angles = np.degrees(np.arctan2(
        _sample(dem, lat0, lon0, lats, lons) - eye_height - curvature, dist))
    best = angles.argmax(axis=1)
    columns = np.arange(angles.shape[0])
    return (lat0, lon0, azimuths, distances, dist, lats, lons, ground, eye_height, angles,
            best, columns)


def horizon(lat, lon, dem=None, eye=1.6, azimuth_step=AZIMUTH_STEP, distances=None):
    """DEM skyline elevation angle (degrees) in every direction around a point.

    Returns a dict of numpy arrays: ``azimuths``, ``elevations`` (angle of the
    highest terrain), ``distances`` (metres to that ridge), ``drop`` (terrain
    drop over the first ~320 m, positive = descending) and the ground
    ``elevation_m``. ``dem`` is an optional 3601x3601 array for the tile at
    floor(lat), floor(lon), used by tests to avoid network and cache.
    """
    np = _np()
    if dem is None:
        dem = load_tile(lat, lon)
    (lat0, lon0, azimuths, distances, dist, lats, lons, ground, eye_height, angles,
     best, columns) = _ray_angles(lat, lon, dem, eye, azimuth_step, distances)
    near = int(np.searchsorted(distances, 320))
    return {"azimuths": azimuths,
            "elevations": angles[columns, best],
            "distances": dist[0, best],
            "drop": eye_height - eye - _sample(dem, lat0, lon0, lats[:, near], lons[:, near]),
            "elevation_m": ground}


def _median(values, window):
    np = _np()
    half = window // 2
    padded = np.pad(np.asarray(values, dtype=float), half, mode="edge")
    return [int(np.median(padded[i:i + window])) for i in range(len(values))]


def skyline_from_photo(path, x0=None, x1=None):
    """Extract the sky/terrain boundary from a photo.

    Columns ``x0``..``x1`` are scanned for the first sustained non-sky run and
    the result is median-smoothed (window ~2% of the width) to drop overhead
    wires and poles. Both bounds default to the middle of the frame
    (28.5%..81.7% of the width), keeping buildings at the edges out. Returns
    {"xs", "ys", "width", "height"} with ``ys`` the first row below the sky in
    image coordinates.
    """
    from PIL import Image
    np = _np()
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=float)
    height, width = pixels.shape[:2]
    x0 = int(width * 0.285) if x0 is None else max(0, int(x0))
    x1 = int(width * 0.817) if x1 is None else min(width, int(x1))
    red, blue = pixels[..., 0], pixels[..., 2]
    value = pixels.max(axis=2)
    chroma = value - pixels.min(axis=2)
    saturation = chroma / np.maximum(value, 1.0)
    sky = (value > 140) & (saturation < 0.45) & (blue >= red - 12)
    # keep only sky connected to the top edge: bright rock, snow or haze away
    # from the sky must not be mistaken for it
    try:
        from scipy import ndimage
        labels, _count = ndimage.label(sky)
        top_labels = set(labels[0, :].tolist()) - {0}
        sky = np.isin(labels, list(top_labels))
    except ImportError:  # scipy is optional: fall back to the raw mask
        pass
    rows = []
    for x in range(x0, x1):
        column = sky[:, x]
        edge, run = None, 0
        for y in range(max(2, height // 100), height):
            if column[y]:
                run = 0
            else:
                run += 1
                if run >= 5:
                    edge = y - run + 1
                    break
        rows.append(edge if edge is not None else height - 1)
    rows = np.asarray(rows, dtype=float)
    found = rows < height - 1
    if not found.all() and found.any():  # interpolate columns without a sky run
        positions = np.arange(len(rows))
        rows[~found] = np.interp(positions[~found], positions[found], rows[found])
    window = max(5, int(round(width * 0.02)))
    if window % 2 == 0:
        window += 1
    return {"xs": list(range(x0, x1)), "ys": _median(rows, window) if len(rows) else [],
            "width": width, "height": height}
