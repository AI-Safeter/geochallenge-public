"""Named OSM peaks on the horizon: visibility against the DEM, pixel positions."""
import json
import math
import os

from . import util
from .horizon_verify import horizon_layers, lookup_horizon, project_points, tile_for
from .providers import overpass
from .terrain import CURVATURE_K

EYE_M = 1.6


def _ele(value):
    try:
        return float(str(value).split()[0])
    except (TypeError, ValueError):
        return None


def load_peaks(lat, lon, radius_km=80):
    """OSM natural=peak nodes around a point (providers.overpass), cached under .cache/peaks/."""
    folder = util.cache_dir("peaks")
    path = os.path.join(folder, f"peaks_{lat:.2f}_{lon:.2f}_{radius_km:g}.json")
    if os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    query = (f'[out:json][timeout:120];node["natural"="peak"]["name"]'
             f'(around:{radius_km * 1000},{lat},{lon});out;')
    data = overpass.query(query, timeout=150)
    peaks = [{"name": element["tags"].get("name"),
              "ele": _ele(element["tags"].get("ele")),
              "lat": element["lat"], "lon": element["lon"]}
             for element in data.get("elements", [])]
    if not overpass.runtime_error(data):  # a reply cut short on the server is not kept
        with open(path, "w") as handle:
            json.dump(peaks, handle, ensure_ascii=False)
    return peaks


def peak_geometry(ground_m, horizon_angle_deg, peak_ele_m, distance_m):
    """Elevation angle of a peak and whether it rises above the DEM horizon."""
    drop = distance_m * distance_m / CURVATURE_K
    angle = math.degrees(math.atan2(peak_ele_m - (ground_m + EYE_M) - drop, distance_m))
    return {"elev_angle_deg": round(angle, 2),
            "visible": bool(angle >= horizon_angle_deg - 0.05)}


def peak_table(image, lat, lon, heading, fov, radius_km=80, dem="srtm", limit=40):
    """Visible-first table of named peaks with azimuth, angle, distance, x_px."""
    from PIL import Image
    width, height = None, None
    if image:
        with Image.open(image) as photo:
            width, height = photo.size
    peaks = load_peaks(lat, lon, radius_km)
    tile = tile_for(lat, lon, dem)
    hor = horizon_layers(lat, lon, dem=tile)
    ground = float(hor["elevation_m"])
    camera = {"yaw": heading, "fov": fov, "pitch": 0.0, "roll": 0.0}
    rows = []
    for peak in peaks:
        if peak.get("ele") is None:
            continue
        distance = util.distance_m(lat, lon, peak["lat"], peak["lon"])
        if distance < 300:
            continue
        brg = util.bearing_deg(lat, lon, peak["lat"], peak["lon"])
        horizon_angle = float(lookup_horizon(hor, [brg])[0])
        geometry = peak_geometry(ground, horizon_angle, peak["ele"], distance)
        x_px = None
        if image:
            x, _y = project_points([brg], [geometry["elev_angle_deg"]], camera, width, height)
            x_px = None if math.isnan(float(x[0])) else round(float(x[0]), 1)
        rows.append({"name": peak["name"], "ele": peak["ele"],
                     "azimuth": round(brg, 1),
                     "elev_angle_deg": geometry["elev_angle_deg"],
                     "dist_km": round(distance / 1000.0, 1),
                     "visible": geometry["visible"], "x_px": x_px})
    rows.sort(key=lambda row: (not row["visible"], -row["elev_angle_deg"]))
    visible = [row for row in rows if row["visible"]]
    return {"camera": {"lat": lat, "lon": lon, "heading": heading, "fov": fov,
                       "ground_m": round(ground, 1)},
            "osm_peaks": len(peaks), "visible_count": len(visible),
            "peaks": rows[:limit]}


def draw_peak_labels(image_path, table, out_dir):
    """Write the photo with the visible peaks marked and named."""
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "peaks_overlay.jpg")
    base = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(base)
    camera = table["camera"]
    for row in table["peaks"]:
        if not row["visible"] or row["x_px"] is None:
            continue
        x = row["x_px"]
        _x, y = project_points([row["azimuth"]], [row["elev_angle_deg"]],
                               {"yaw": camera["heading"], "fov": camera["fov"],
                                "pitch": 0.0, "roll": 0.0}, base.width, base.height)
        if math.isnan(float(y[0])):
            continue
        yy = float(y[0])
        draw.line([(x - 6, yy), (x + 6, yy)], fill=(255, 60, 60), width=3)
        draw.text((x + 8, yy - 12), f"{row['name']} {row['ele']:.0f}m", fill=(255, 60, 60))
    base.save(out, quality=88)
    return out
