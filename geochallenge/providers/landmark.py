"""Streets whose axis sees a landmark at a given offset.

OSM road geometry (Overpass, cached under .cache/) is walked segment by segment; a
viewpoint qualifies when the bearing to the landmark sits ``offset_deg`` to the right of
the street axis.
"""
import json
import os

from . import overpass
from ..util import bearing_deg, cache_dir, distance_m

ROAD_FILTER = "primary|secondary|tertiary|residential|unclassified|trunk"
DEDUPE_M = 40.0


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


def px_offset_deg(px, axis_px, fov, width):
    """Horizontal angle between the view axis and a pixel position."""
    if width <= 0:
        raise ValueError("width must be positive")
    return (px - axis_px) * fov / width


def load_roads(bbox, cache_name=None):
    """Road geometry for a bbox (providers.overpass), kept as JSON under .cache/landmark/."""
    if isinstance(bbox, str):
        bbox = tuple(float(value) for value in bbox.split(","))
    south, west, north, east = bbox
    folder = cache_dir("landmark")
    default = f"roads_{south}_{west}_{north}_{east}.json".replace("-", "m")
    cache = os.path.join(folder, cache_name or default)
    if os.path.exists(cache):
        with open(cache) as handle:
            return json.load(handle)
    query = (f'[out:json][timeout:120];way["highway"~"{ROAD_FILTER}"]'
             f'({south},{west},{north},{east});out geom tags;')
    data = overpass.query(query, timeout=150)
    if not overpass.runtime_error(data):  # a reply cut short on the server is not kept
        with open(cache, "w") as handle:
            json.dump(data, handle)
    return data


def streets_for_landmark(landmark, offset_deg, tol=3.0, dmin=300.0, dmax=6000.0,
                         bbox=None, roads=None, yaw_offset=6.0):
    """Street viewpoints where the landmark appears offset_deg right of the axis."""
    landmark = (float(landmark[0]), float(landmark[1]))
    if roads is None:
        if bbox is None:
            raise ValueError("give bbox or roads")
        roads = load_roads(bbox)
    rows = []
    for way in roads.get("elements", []):
        geometry = [(point["lat"], point["lon"]) for point in way.get("geometry", [])]
        for a, b in zip(geometry, geometry[1:]):
            if distance_m(*a, *b) < 15:
                continue
            for p, q in ((a, b), (b, a)):
                axis = bearing_deg(*p, *q)
                distance = distance_m(*p, *landmark)
                error = angle_diff(bearing_deg(*p, *landmark), axis + offset_deg)
                if abs(error) < tol and dmin < distance < dmax:
                    rows.append({"distance_m": round(distance), "pos": [p[0], p[1]],
                                 "axis": round(axis, 1), "yaw": round((axis + yaw_offset) % 360, 1),
                                 "road": way.get("tags", {}).get("name", "?"),
                                 "highway": way.get("tags", {}).get("highway")})
    rows.sort(key=lambda row: row["distance_m"])
    kept = []
    for row in rows:
        if all(distance_m(*row["pos"], *other["pos"]) > DEDUPE_M for other in kept):
            kept.append(row)
    return kept


def candidates_for_solve(landmark, offset_deg, bbox, tol=3.0, dmin=300.0, dmax=6000.0,
                         roads=None, yaw_offset=6.0):
    """Sweep-compatible candidates [{'pos': [lat, lon], 'yaw': deg, ...}]."""
    rows = streets_for_landmark(landmark, offset_deg, tol=tol, dmin=dmin, dmax=dmax,
                                bbox=bbox, roads=roads, yaw_offset=yaw_offset)
    return [{"pos": row["pos"], "yaw": row["yaw"],
             "landmark_distance_m": row["distance_m"], "road": row["road"]}
            for row in rows]
