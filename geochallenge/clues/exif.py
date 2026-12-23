"""EXIF and GPS reader for images: position, FOV, timezone, embedded preview."""
import math
import os
import re

from PIL import Image

from ..util import exif_of, finite_number


def _ref(value):
    if isinstance(value, bytes):
        return value.decode("ascii", "ignore")
    return value


def _dms(dms, ref):
    """Signed degrees; None without the letter that says which half of the globe, or where the
    camera did not write three numbers."""
    ref = str(_ref(ref) or "").strip("\0 ").upper()
    try:
        deg, minutes, seconds = map(finite_number, dms)
        result = deg + minutes / 60.0 + seconds / 3600.0
    except (TypeError, ValueError):
        return None
    if ref not in ("N", "S", "E", "W"):
        return None
    if ref in ("S", "W"):
        result = -result
    return round(result, 7)


def fov_from_focal_35mm(focal_35mm, width, height):
    """Horizontal FOV (deg) from a 35 mm-equivalent focal length.

    The 35 mm equivalent is diagonal-based (43.27 mm frame diagonal), so the
    image aspect ratio is used to convert to the horizontal field of view.
    """
    half_diag_tan = 21.6333 / float(focal_35mm)
    return round(2.0 * math.degrees(math.atan(
        half_diag_tan * width / math.hypot(width, height))), 2)


def fov_from_sensor(focal_mm, focal_plane_x_res, resolution_unit, width_px):
    """Horizontal FOV (deg) from focal length and focal-plane sampling."""
    unit_mm = {2: 25.4, 3: 10.0}.get(int(resolution_unit or 2), 25.4)
    sensor_mm = width_px / float(focal_plane_x_res) * unit_mm
    return round(2.0 * math.degrees(math.atan(sensor_mm / (2.0 * float(focal_mm)))), 2)


def extract_preview(path, out_dir):
    """Write the embedded preview JPEG to out_dir, over no other file; its path or None."""
    with open(path, "rb") as handle:
        data = handle.read()
    start = data.find(b"\xff\xd8\xff", 2)
    if start < 0:
        return None
    end = data.find(b"\xff\xd9", start)
    if end < 0:
        return None
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "preview.jpg")
    with open(out, "xb") as handle:
        handle.write(data[start:end + 2])
    return out


def read(path):
    out = {"image": str(path)}
    with Image.open(path) as image:
        out["size"] = list(image.size)
        out["format"] = image.format
        exif = exif_of(image)
        make = exif.get(0x010F)
        model = exif.get(0x0110)
        sub = exif.get_ifd(0x8769)
        gps = exif.get_ifd(0x8825)
        if make:
            out["camera_make"] = str(make).strip()
        if model:
            out["camera_model"] = str(model).strip()
        for tag, key in ((0x9003, "datetime_original"), (0x829A, "exposure_time"),
                         (0x829D, "f_number"), (0x8827, "iso"), (0xA405, "focal_35mm"),
                         (0x9011, "offset_time_original"), (0x9010, "offset_time"),
                         (0x920A, "focal_mm"), (0xA20E, "focal_plane_x_res"),
                         (0xA210, "focal_plane_unit")):
            if tag in sub:
                out[key] = str(sub[tag])
        width, height = out["size"]
        if exif.get(0x0112) in (5, 6, 7, 8):  # stored sideways: the upright photo's width is
            width, height = height, width     # the stored height (FOV is of the upright view)
            out["orientation"] = int(exif.get(0x0112))
        if out.get("focal_35mm") is not None:
            try:
                out["fov_h_deg"] = fov_from_focal_35mm(float(out["focal_35mm"]), width, height)
                out["fov_source"] = "focal_35mm"
            except (TypeError, ValueError, ZeroDivisionError):  # 0 mm: not known
                pass
        elif out.get("focal_mm") is not None and out.get("focal_plane_x_res") is not None:
            try:
                out["fov_h_deg"] = fov_from_sensor(
                    float(out["focal_mm"]), float(out["focal_plane_x_res"]),
                    out.get("focal_plane_unit"), width)
                out["fov_source"] = "focal_plane"
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        if gps:
            block = {}
            lat = _dms(gps.get(2), gps.get(1))
            lon = _dms(gps.get(4), gps.get(3))
            if lat is not None:
                block["lat"] = lat
            if lon is not None:
                block["lon"] = lon
            altitude, heading = finite_number(gps.get(6)), finite_number(gps.get(17))
            if altitude is not None:
                block["altitude_m"] = round(altitude, 1)
            if heading is not None:  # GPSImgDirection: camera compass heading
                block["img_direction"] = round(heading, 1)
                block["img_direction_ref"] = _ref(gps.get(16)) or "T"
            stamp = gps.get(7)  # GPSTimeStamp (UTC): hour, minute, second
            stamp = [finite_number(part) for part in stamp[:2]] if isinstance(stamp, tuple) else []
            if len(stamp) == 2 and None not in stamp:
                date = re.sub(r"\D", "", str(gps.get(29) or ""))  # GPSDateStamp: 2026:08:02
                day = f"{date[:4]}-{date[4:6]}-{date[6:]} " if len(date) == 8 else ""
                block["gps_datetime"] = f"{day}{int(stamp[0]):02d}:{int(stamp[1]):02d} UTC"
            if "lat" in block and "lon" in block:
                block["maps"] = f"https://www.google.com/maps?q={block['lat']},{block['lon']}"
            if block:
                out["gps"] = block
    offset = out.get("offset_time_original") or out.get("offset_time")
    if offset:
        out["timezone_hint"] = offset
    elif out.get("datetime_original") and (out.get("gps") or {}).get("gps_datetime"):
        out["timezone_hint"] = "derive from datetime_original vs gps_datetime (UTC)"
    return out
