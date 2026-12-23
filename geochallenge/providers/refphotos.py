"""Reference photos near a point: Wikimedia Commons (with the camera's heading) and Camptocamp."""
import json
import math
import os
import time

from . import commons
from .. import util
from ..util import (Progress, bearing_deg, distance_m, get_json, http_bytes, with_params,
                    write_json_atomic, write_upright)

C2C_API = "https://api.camptocamp.org/images"


def commons_near(lat, lon, radius_m=2000, limit=100):
    """Commons files near a point with camera coordinates and heading.

    Uses the documented geosearch generator (nearcoord search is silently
    ignored by the API) with continuation paging.
    """
    rows = []
    cont = {}
    while len(rows) < limit:
        data = commons.query({**commons.geosearch_params(
            lat, lon, radius_m, 50, "imageinfo|coordinates", "url|extmetadata|size",
            width=1600), **cont}, commons.patient_json)
        if "error" in data:  # busy, a rate limit, a radius it does not take: not "none there"
            util.no_answer(f"Wikimedia Commons ({commons.error_text(data)})")
            break
        pages = commons.pages(data)
        if not pages:
            break
        sdc = commons.camera_pose([page["title"] for page in pages.values()],
                                  commons.patient_json)
        for page in pages.values():
            detail = (page.get("imageinfo") or [{}])[0]
            meta = detail.get("extmetadata") or {}
            title = page.get("title")
            object_coords = [(c["lat"], c["lon"]) for c in page.get("coordinates") or []]
            camera = (sdc.get(title) or {}).get("pov")
            heading = (sdc.get(title) or {}).get("heading")
            try:
                gps_camera = (float(meta.get("GPSLatitude", {}).get("value")),
                              float(meta.get("GPSLongitude", {}).get("value")))
            except (TypeError, ValueError):
                gps_camera = None
            point = camera or gps_camera or (object_coords[0] if object_coords else None)
            if point is None or not detail.get("thumburl"):
                continue
            rows.append({"source": "commons", "title": title,
                         "url": detail.get("thumburl"),
                         "page": commons.PAGE + (title or "").replace(" ", "_"),
                         "lat": point[0], "lon": point[1],
                         "object_lat": object_coords[0][0] if object_coords else None,
                         "object_lon": object_coords[0][1] if object_coords else None,
                         "camera_is_object": point == (object_coords[0] if object_coords else None),
                         "heading": heading,
                         "licence": meta.get("LicenseShortName", {}).get("value"),
                         "distance_m": round(distance_m(lat, lon, *point)),
                         "bearing": round(bearing_deg(lat, lon, *point), 1)})
            if len(rows) >= limit:
                break
        cont = data.get("continue") or {}
        if not cont:
            break
    return rows


def _to_3857(lat, lon):
    x = math.radians(lon) * 6378137.0
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * 6378137.0
    return x, y


def _from_3857(x, y):
    lon = math.degrees(x / 6378137.0)
    lat = math.degrees(2 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2)
    return lat, lon


def camptocamp_near(lat, lon, radius_m=2000, limit=100):
    """Camptocamp images in the bbox, CC licences only."""
    x, y = _to_3857(lat, lon)
    bbox = f"{x - radius_m},{y - radius_m},{x + radius_m},{y + radius_m}"
    rows = []
    offset = 0
    while len(rows) < limit:
        time.sleep(1.0)
        data = get_json(with_params(C2C_API, bbox=bbox, limit=50, offset=offset))
        documents = data.get("documents") or []
        if not documents:
            break
        for doc in documents:
            licence = (doc.get("license") or {}).get("id") or ""
            if not licence.upper().startswith("CC"):
                continue
            try:
                point = json.loads((doc.get("geometry") or {}).get("geom") or "{}")
                px, py = point["coordinates"]
            except (ValueError, KeyError):
                continue
            plat, plon = _from_3857(px, py)
            title = ((doc.get("locales") or [{}])[0]).get("title")
            rows.append({"source": "camptocamp", "title": title,
                         "url": f"https://media.camptocamp.org/c2corg_active/{doc.get('filename')}",
                         "page": f"https://www.camptocamp.org/images/{doc.get('document_id')}",
                         "lat": plat, "lon": plon, "heading": None,
                         "licence": licence,
                         "distance_m": round(distance_m(lat, lon, plat, plon)),
                         "bearing": round(bearing_deg(lat, lon, plat, plon), 1)})
            if len(rows) >= limit:
                break
        offset += 50
        if len(documents) < 50:
            break
    return rows


def refphotos(lat, lon, radius_m=2000, sources=("commons", "camptocamp"), limit=100,
              out=None):
    """Rows from every source, sorted by distance; optionally downloads them."""
    rows = []
    if "commons" in sources:
        rows.extend(commons_near(lat, lon, radius_m, limit))
    if "camptocamp" in sources:
        rows.extend(camptocamp_near(lat, lon, radius_m, limit))
    rows.sort(key=lambda row: row["distance_m"])
    if out:
        os.makedirs(out, exist_ok=True)
        listed = os.path.join(out, "refphotos.json")
        for index, row in enumerate(rows):
            row["file"] = os.path.join(out, f"{row['source']}_{index:03d}.jpg")
        write_json_atomic(listed, rows)  # a download that is stopped leaves places and licences
        progress = Progress(len(rows), "photos", every=10)
        for row in rows:
            try:
                time.sleep(0.5)
                write_upright(row["file"], http_bytes(row["url"], timeout=60, retries=2))
            except Exception as exc:  # dead links are normal
                del row["file"]
                row["download_error"] = str(exc)[:80]
            progress.tick()
        write_json_atomic(listed, rows)
    return rows
