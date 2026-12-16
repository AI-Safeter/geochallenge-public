"""Google user photospheres (type-10 panos): find, download equirect, cut views.

Keyless internal endpoints (see docs/PHOTOSPHERE_RECIPE.md): the SingleImageSearch
RPC for metadata, and lh3.ggpht.com/jsapi2 for the full equirectangular image.
Route on the response type field (10 = user-contributed), never on id length.
"""
import json
import math
import os
import time

from ..util import cache_dir, http_bytes

RPC = ("https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1."
       "MapsJsInternalService/SingleImageSearch")
UA = "Mozilla/5.0"
PANOS = "https://lh3.ggpht.com/jsapi2/a/b/c/w{width}-h{height}/{panoid}"
MAX_WIDTH = 8192


def _body(lat, lon, radius):
    return [["apiv3", None, None, None, "US"], [[None, None, lat, lon], float(radius)],
            [None, ["en", "US"], None, None, None, None, None, None, [2], None, [[[10, True, 2]]]],
            [[1, 2, 3, 4, 6, 8, 12], None, None, None, [], []]]


def _post(body, timeout=30):
    """One SingleImageSearch POST (no retry: the caller scans on to the next point)."""
    return json.loads(http_bytes(RPC, data=json.dumps(body).encode(), timeout=timeout,
                                 retries=1, backoff=0,
                                 headers={"content-type": "application/json+protobuf",
                                          "User-Agent": UA}))


def parse_pano(data):
    """User pano metadata from a SingleImageSearch reply, or None."""
    try:
        if not isinstance(data, list) or len(data) < 2 or data[0][0] != 0:
            return None
        kind, panoid = data[1][1]
        if kind != 10:  # 10 = user-contributed; route on type, not id length
            return None
        sizes = data[1][2][3][0]
        height, width = sizes[min(3, len(sizes) - 1)][0]
        position = data[1][5][0][1][0]
        angles = None
        if len(data[1][5][0][1]) > 2:
            angles = data[1][5][0][1][2]
        date = None
        try:
            date = "-".join(str(v) for v in data[1][6][7])
        except (IndexError, TypeError):
            pass
        return {"id": panoid, "type": kind, "size": [width, height],
                "lat": position[2], "lon": position[3],
                "heading": angles[0] if angles else None,
                "pitch": angles[1] if angles and len(angles) > 1 else None,
                "roll": angles[2] if angles and len(angles) > 2 else None,
                "date": date}
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def find(lat, lon, radius_m=2000, spacing_m=150.0):
    """Nearest user pano around every grid point (cached, politietly paced)."""
    folder = cache_dir("photospheres")
    cache_path = os.path.join(folder, f"grid_{lat:.4f}_{lon:.4f}_{radius_m:g}_{spacing_m:g}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return json.load(handle)
    panos = {}
    dlat = spacing_m / 111320.0
    dlon = spacing_m / (111320.0 * math.cos(math.radians(lat)))
    rings = int(radius_m / spacing_m)
    calls = 0
    for i in range(-rings, rings + 1):
        for j in range(-rings, rings + 1):
            if math.hypot(i * spacing_m, j * spacing_m) > radius_m:
                continue
            plat, plon = lat + i * dlat, lon + j * dlon
            try:
                parsed = parse_pano(_post(_body(plat, plon, 120.0)))
            except Exception:  # transient RPC failure: keep scanning
                parsed = None
            calls += 1
            if calls % 5 == 0:
                time.sleep(0.2)  # <= 5 requests per second
            if parsed and parsed["id"] not in panos:
                panos[parsed["id"]] = parsed
    rows = sorted(panos.values(),
                  key=lambda row: math.hypot(row["lat"] - lat, row["lon"] - lon))
    with open(cache_path, "w") as handle:
        json.dump(rows, handle, indent=1)
    return rows


def cached_pano(panoid):
    """A pano's metadata from any cached grid search, or None."""
    folder = cache_dir("photospheres")
    for name in os.listdir(folder):
        if not name.startswith("grid_") or not name.endswith(".json"):
            continue
        with open(os.path.join(folder, name)) as handle:
            for row in json.load(handle):
                if row["id"] == panoid:
                    return row
    return None


def download_equirect(pano, max_width=MAX_WIDTH):
    """Whole equirectangular panorama (capped width), cached on disk."""
    width, height = pano["size"]
    if width > max_width:
        height = max(1, int(round(height * max_width / width)))
        width = max_width
    url = PANOS.format(width=width, height=height, panoid=pano["id"])
    folder = cache_dir("photospheres")
    out = os.path.join(folder, pano["id"] + ".jpg")
    if not os.path.exists(out):
        time.sleep(0.3)
        data = http_bytes(url, timeout=120, headers={"User-Agent": UA})
        with open(out, "wb") as handle:
            handle.write(data)
    return out


def cut_views(path, pano, out_dir, yaws=8, fov=70.0, pitches=(0.0, 10.0), size=(512, 384)):
    """Perspective views of the equirect: yaws evenly around, two pitches."""
    import numpy as np
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    equirect = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    eh, ew = equirect.shape[:2]
    heading = pano.get("heading")
    width, height = size
    focal = (width / 2.0) / math.tan(math.radians(fov) / 2.0)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    dir_x = (us - width / 2.0) / focal
    dir_y = -(vs - height / 2.0) / focal
    dir_z = np.ones_like(dir_x)
    norm = np.sqrt(dir_x ** 2 + dir_y ** 2 + dir_z ** 2)
    dir_x, dir_y, dir_z = dir_x / norm, dir_y / norm, dir_z / norm
    outputs = []
    for k in range(yaws):
        yaw_view = ((heading or 0.0) + k * 360.0 / yaws) % 360
        for pitch in pitches:
            yaw_r, pitch_r = math.radians(yaw_view), math.radians(pitch)
            cy, sy = math.cos(yaw_r), math.sin(yaw_r)
            cp, sp = math.cos(pitch_r), math.sin(pitch_r)
            y1 = dir_y * cp - dir_z * sp
            z1 = dir_y * sp + dir_z * cp
            east = dir_x * cy + z1 * sy
            north = -dir_x * sy + z1 * cy
            up = y1
            bearing = np.degrees(np.arctan2(east, north)) % 360
            elevation = np.degrees(np.arcsin(np.clip(up, -1, 1)))
            col = (bearing / 360.0 * ew + ew / 2.0 - (heading or 0.0) / 360.0 * ew) % ew
            row = (90.0 - elevation) / 180.0 * eh
            c0 = np.floor(col).astype(int) % ew
            r0 = np.clip(np.floor(row).astype(int), 0, eh - 1)
            c1 = (c0 + 1) % ew
            r1 = np.clip(r0 + 1, 0, eh - 1)
            fx = (col - np.floor(col))[..., None]
            fy = (row - np.floor(row))[..., None]
            top = equirect[r0, c0] * (1 - fx) + equirect[r0, c1] * fx
            bottom = equirect[r1, c0] * (1 - fx) + equirect[r1, c1] * fx
            pixels = top * (1 - fy) + bottom * fy
            name = os.path.join(out_dir, f"{pano['id']}_yaw{k:02d}_p{int(pitch):+03d}.jpg")
            Image.fromarray(pixels.astype("uint8")).save(name, quality=88)
            outputs.append({"file": name, "yaw": round(yaw_view, 1), "pitch": pitch,
                            "heading_unknown": heading is None})
    return outputs
