"""EXIF and GPS reader for images: position, FOV, timezone, embedded preview, and the place
names software or the photographer wrote into the file (IPTC, XMP)."""
import html
import io
import math
import os
import re
import unicodedata

from PIL import Image, ImageChops, ImageStat

from ..util import exif_of, finite_number

# Civil time is mostly ahead of the sun: a wide country on one time (the far west of one keeps
# UTC+8 some 46 degrees west of 120 E) and daylight saving put clocks up to 3.6 hours ahead, and
# seldom more than one hour behind. So the band reaches further west of its centre than east.
BAND_WEST, BAND_EAST = 55, 20
PLACE_NOTE = "written into the file, unverified: a lead, never a confirmation"
VALUE_MAX = 120      # characters of a value that are told
XMP_READ = 65536     # characters of an XMP packet that are read
IPTC_PLACE = ((90, "city"), (92, "sublocation"), (95, "state"), (101, "country"),
              (100, "country_code"))
XMP_PLACE = (("city", "photoshop:City"), ("state", "photoshop:State"),
             ("country", "photoshop:Country"), ("location", "Iptc4xmpCore:Location"),
             ("country_code", "Iptc4xmpCore:CountryCode"))
# Mean grey difference (of 255) between the picture and its preview, both shrunk to 16x16, from
# which they are two pictures. Measured on drawn scenes and a few sample photos: a preview of the
# same picture, recompressed down to quality 15 or sharpened, stays under 3; another picture is
# over 25; a crop that keeps 0.8 of each side gives 7 to 51 (median 28), so a small crop of a
# calm picture goes unseen. A picture made 15% brighter or 20% richer in contrast reaches it
# for four in ten.
PREVIEW_DIFFERENCE = 12
PREVIEW_SHAPE = 1.05  # width:height of the preview over the picture's, from which they differ
BAR_GREY = 24         # mean grey under which the bars of a preview are a camera's black bars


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


def _preview(data):
    """(start, bytes) of the first JPEG inside a file's bytes, or None."""
    start = data.find(b"\xff\xd8\xff", 2)
    end = data.find(b"\xff\xd9", start) if start >= 0 else -1
    return (start, data[start:end + 2]) if end >= 0 else None


def extract_preview(path, out_dir):
    """Write the embedded preview JPEG to out_dir, over no other file; its path or None."""
    with open(path, "rb") as handle:
        found = _preview(handle.read())
    if not found:
        return None
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "preview.jpg")
    with open(out, "xb") as handle:
        handle.write(found[1])
    return out


def _without_bars(small, aspect):
    """A grey preview without the black bars a camera fills it up with: a 3:2 photo in a 4:3
    preview has one above and one below."""
    width, height = small.size
    if width / height < aspect:
        keep = round(width / aspect)
        top = (height - keep) // 2
        inner, bars = (0, top, width, top + keep), ((0, 0, width, top),
                                                    (0, top + keep, width, height))
    else:
        keep = round(height * aspect)
        left = (width - keep) // 2
        inner, bars = (left, 0, left + keep, height), ((0, 0, left, height),
                                                       (left + keep, 0, width, height))
    bars = [bar for bar in bars if bar[0] < bar[2] and bar[1] < bar[3]]
    if bars and all(ImageStat.Stat(small.crop(bar)).mean[0] < BAR_GREY for bar in bars):
        return small.crop(inner)
    return small


def preview_differs(path):
    """A sentence where the preview in a photo's header clearly shows another picture than the
    photo does (software that crops or edits a photo often keeps the camera's preview), else
    None: also where nothing can be compared. A JPEG after the photo's own picture data is not
    its preview (a phone appends a gain or depth map, which never looks like the photo)."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        found = _preview(data)
        if not found or not found[0] < data.find(b"\xff\xda"):  # the first start of picture data
            return None
        with Image.open(io.BytesIO(data)) as picture, Image.open(io.BytesIO(found[1])) as small:
            width, height = picture.size
            small.draft("L", (160, 160))  # decoded small, whatever size its header claims
            small = _without_bars(small.convert("L"), width / height)
            shape = small.width * height / (small.height * width)
            if not 1 / PREVIEW_SHAPE < shape < PREVIEW_SHAPE:
                what = (f"{small.width}x{small.height}, not the shape of the picture's "
                        f"{width}x{height}")
            else:
                picture.draft("L", (64, 64))  # a JPEG is decoded small
                one, two = (each.convert("L").resize((16, 16), Image.BOX)
                            for each in (picture, small))
                difference = ImageStat.Stat(ImageChops.difference(one, two)).mean[0]
                if difference < PREVIEW_DIFFERENCE:
                    return None
                what = f"mean grey difference {difference:.0f} of 255"
    except Exception:  # a preview that is no picture: nothing to compare, and the facts stand
        return None
    return (f"the embedded preview shows another picture ({what}): the file may have been "
            "cropped or edited after the camera wrote it")


def utc_offset_band(offset):
    """The band of longitudes where a UTC offset such as +05:45 is the civil time, in whole
    degrees, each within -179..180 (west_lon > east_lon: the band crosses the 180th meridian);
    None for what is no offset. The centre is 15 degrees an hour."""
    offset = str(offset).strip("\0 ")
    hit = re.fullmatch(r"([+-])(\d{1,2}):?(00|15|30|45)", offset)
    hours = (int(hit[2]) + int(hit[3]) / 60) * (-1 if hit[1] == "-" else 1) if hit else 99
    if not -12 <= hours <= 14:
        return None
    west, centre, east = (180 - (180 - math.floor(15 * hours + shift + 0.5)) % 360
                          for shift in (-BAND_WEST, 0, BAND_EAST))
    return {"offset": offset, "centre_lon": centre, "west_lon": west, "east_lon": east,
            "note": "a hint for the time zone the camera's clock was set to, not a location: "
                    f"nearly every place whose clocks show UTC{offset}, in summer or in winter, "
                    f"lies between {west} and {east} degrees of longitude, going east"}


def _line(value):
    """A value of the file as one line of text without control characters (cut, for a value of
    any length, well above what is told of it)."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else b""
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            value = value.decode("cp1252", "replace")  # what older software wrote
    return " ".join("".join(" " if unicodedata.category(char)[0] == "C" else char
                            for char in str(value)[:8 * VALUE_MAX]).split())


def _iptc_place(image):
    """The five place fields of an IPTC block (JPEG and TIFF; Pillow finds none elsewhere)."""
    from PIL import IptcImagePlugin
    told = IptcImagePlugin.getiptcinfo(image) or {}
    fields = {key: _line(told.get((2, number)) or b"") for number, key in IPTC_PLACE}
    return {key: text[:VALUE_MAX].strip() for key, text in fields.items() if text}


def _xmp_place(packet):
    """The place fields of an XMP packet, read with patterns over its first 64 KB: the file is
    not ours, so no XML parser sees it and an entity it defines stays as written (`&amp;` and
    `&#233;` are read). A value is cut at 120 characters. The title and the description are
    not read: they are free text, a camera's default caption or a person's name as often as
    a place."""
    if isinstance(packet, bytes):
        packet = packet[:XMP_READ].decode("utf-8", "replace")
    packet, fields = str(packet)[:XMP_READ], {}
    size = 8 * VALUE_MAX  # a character may be written as an entity of up to 8 characters
    for key, name in XMP_PLACE:
        hits = re.finditer(rf"""(?<![\w:.-]){name}\s{{0,9}}=\s{{0,9}}(?:"([^"<]{{0,{size}}})"""
                           rf"""|'([^'<]{{0,{size}}}))|<{name}>([^<]{{0,{size}}})""", packet)
        texts = (_line(html.unescape(next(filter(None, hit.groups()), ""))) for hit in hits)
        fields[key] = next(filter(None, texts), "")  # the first that says something
    return {key: text[:VALUE_MAX].strip() for key, text in fields.items() if text}


def _place_fields(image):
    """Where the file says it was taken, in words: place fields only, never who made it. None
    where it holds none; a block that cannot be read costs only its own fields."""
    found = {}
    for source, fields in (("iptc", lambda: _iptc_place(image)),
                           ("xmp", lambda: _xmp_place(image.info.get("xmp") or ""))):
        try:
            found[source] = fields()
        except Exception:
            pass
    found = {source: fields for source, fields in found.items() if fields}
    return {"note": PLACE_NOTE, **found} if found else None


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
        # the camera's own two first; OffsetTime belongs to the file's last change, which
        # an editor may have made elsewhere. OffsetTimeDigitized is read for the band only
        offsets = (out.get("offset_time_original"), sub.get(0x9012), out.get("offset_time"))
        place = _place_fields(image)
    offset = out.get("offset_time_original") or out.get("offset_time")
    if offset:
        out["timezone_hint"] = offset
    elif out.get("datetime_original") and (out.get("gps") or {}).get("gps_datetime"):
        out["timezone_hint"] = "derive from datetime_original vs gps_datetime (UTC)"
    band = next(filter(None, map(utc_offset_band, offsets)), None)  # the first that is one
    if band:
        out["utc_offset_band"] = band
    if place:
        out["place_fields"] = place
    return out
