"""Pictures for a multimodal brain: a reference contact sheet and an OSM footprint map.

`refsheet` puts the query photo next to up to 8 reference photos, each tile numbered and
labelled (site name, score). `footprints` draws our own map of OpenStreetMap data around a
point (buildings shaded by building:levels, house numbers, roads by class with names,
railways, water, parks) from one cached Overpass query, with a north arrow, a scale bar
and coordinate ticks; it never fetches map tiles. Both write one image and return a short
text table whose first line names the file to `look` at.

What the brain sees on these images is a lead: a confirmation still comes only from the
corridor, sites, solve and terrain-locate records (and `verify` on a reference is a lead).
"""
import importlib.util
import json
import math
import os
import re

from .util import finite_number as _num

LEAD_NOTE = ("what you see on this image is a lead, not a confirmation: run verify on a "
             "reference that looks right (a pass is a lead too); only corridor, sites, solve "
             "and terrain-locate records confirm a place")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")


# --------------------------------------------------------------------------
# Text helpers

_FONTS = {}


def _font_files(bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    folders = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
               "/usr/share/fonts/TTF", "/usr/local/share/fonts"]
    try:  # matplotlib ships DejaVu; found without importing it
        spec = importlib.util.find_spec("matplotlib")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        folders.append(os.path.join(os.path.dirname(spec.origin), "mpl-data", "fonts", "ttf"))
    return [os.path.join(folder, name) for folder in folders]


def font(size, bold=False):
    """A scalable font: DejaVu Sans when found, else Pillow's built-in one."""
    key = (int(size), bool(bold))
    if key not in _FONTS:
        from PIL import ImageFont
        chosen = None
        for path in _font_files(bold):
            if os.path.exists(path):
                try:
                    chosen = ImageFont.truetype(path, key[0])
                    break
                except OSError:
                    continue
        if chosen is None:
            try:
                chosen = ImageFont.load_default(size=key[0])
            except TypeError:  # Pillow < 10.1: one fixed-size bitmap font
                chosen = ImageFont.load_default()
        _FONTS[key] = chosen
    return _FONTS[key]


def text_size(fnt, text):
    left, top, right, bottom = fnt.getbbox(str(text) or " ")
    return right - left, bottom - top


def fit_text(text, fnt, max_width):
    """``text`` cut (with "...") to at most ``max_width`` pixels."""
    text = str(text or "")
    if text_size(fnt, text)[0] <= max_width:
        return text
    while text and text_size(fnt, text + "...")[0] > max_width:
        text = text[:-1]
    return text.rstrip() + "..." if text else ""


def _text(draw, xy, text, fnt, fill, anchor="lt", **kw):
    try:
        draw.text(xy, text, font=fnt, fill=fill, anchor=anchor, **kw)
    except (ValueError, TypeError):  # bitmap fallback font: no anchors or strokes
        draw.text(xy, text, font=fnt, fill=fill)


def _fmt(value, digits=4):
    number = _num(value)
    return "-" if number is None else f"{number:.{digits}f}"


def _coords(lat, lon):
    lat, lon = _num(lat), _num(lon)
    return "-" if lat is None or lon is None else f"{lat:.5f},{lon:.5f}"


def _save(image, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if out.lower().endswith((".jpg", ".jpeg")):
        image.save(out, quality=90)
    else:
        image.save(out)


# --------------------------------------------------------------------------
# refsheet: the query next to up to 8 references

SHEET_WIDTH = 1600
SHEET_MAX_REFS = 8
SHEET_GAP = 12
SHEET_HEADER = 44
SHEET_LABEL = 66        # label strip under each picture: two lines
SHEET_ASPECT = 0.75     # picture area height / width
SHEET_BG = (22, 22, 26)
SHEET_TILE_BG = (48, 48, 54)
SHEET_STRIP = (34, 34, 40)
SHEET_QUERY = (255, 170, 0)


def sheet_layout(tiles, width=SHEET_WIDTH):
    """(canvas size, tile boxes, picture height) for ``tiles`` tiles, the query included.

    Two columns up to 4 tiles, three above (3 x 3 for the query and 8 references)."""
    columns = 1 if tiles <= 1 else 2 if tiles <= 4 else 3
    rows = -(-tiles // columns)
    tile_w = (width - (columns + 1) * SHEET_GAP) // columns
    image_h = int(round(tile_w * SHEET_ASPECT))
    tile_h = image_h + SHEET_LABEL
    height = SHEET_HEADER + rows * tile_h + (rows + 1) * SHEET_GAP
    boxes = []
    for index in range(tiles):
        row, column = divmod(index, columns)
        x0 = SHEET_GAP + column * (tile_w + SHEET_GAP)
        y0 = SHEET_HEADER + SHEET_GAP + row * (tile_h + SHEET_GAP)
        boxes.append((x0, y0, x0 + tile_w, y0 + tile_h))
    return (width, height), boxes, image_h


def letterbox_box(size, box_w, box_h):
    """Where a picture of ``size`` lands in a box_w x box_h area: aspect kept, never cropped."""
    width, height = size
    scale = min(box_w / float(width), box_h / float(height))
    w = max(1, min(box_w, int(round(width * scale))))
    h = max(1, min(box_h, int(round(height * scale))))
    x, y = (box_w - w) // 2, (box_h - h) // 2
    return x, y, x + w, y + h


def _load_picture(path, longest):
    from PIL import Image, ImageOps
    with Image.open(path) as img:
        try:
            img.draft("RGB", (longest, longest))  # JPEG: decode at a reduced scale
        except Exception:  # other formats have no draft mode
            pass
        img = ImageOps.exif_transpose(img)  # references may be stored sideways
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            img = img.convert("RGBA")
            flat = Image.new("RGB", img.size, SHEET_TILE_BG)
            flat.paste(img, mask=img.split()[-1])
            return flat
        return img.convert("RGB")


def _draw_tile(canvas, draw, box, image_h, tile):
    """Draw one tile; returns (pasted picture box or None, problem or None)."""
    from PIL import Image
    x0, y0, x1, y1 = box
    tile_w = x1 - x0
    query = tile["tile"] == "Q"
    draw.rectangle(box, fill=SHEET_TILE_BG)
    image_box, problem = None, None
    path = tile.get("path")
    try:
        picture = _load_picture(path, max(tile_w, image_h))
    except Exception as exc:  # one bad reference must not cost the sheet
        picture = None
        problem = (f"unreadable ({type(exc).__name__})"
                   if isinstance(path, str) and os.path.isfile(path) else "missing file")
    if picture is not None:
        lx0, ly0, lx1, ly1 = letterbox_box(picture.size, tile_w, image_h)
        picture = picture.resize((lx1 - lx0, ly1 - ly0), Image.LANCZOS)
        canvas.paste(picture, (x0 + lx0, y0 + ly0))
        image_box = (x0 + lx0, y0 + ly0, x0 + lx1, y0 + ly1)
    else:
        fnt = font(24, bold=True)
        message = fit_text(problem, fnt, tile_w - 20)
        _text(draw, (x0 + tile_w / 2, y0 + image_h / 2), message, fnt, (240, 120, 120),
              anchor="mm")
    draw.rectangle((x0, y0 + image_h, x1, y1), fill=SHEET_STRIP)
    label_font, score_font = font(23, bold=True), font(20)
    label = tile.get("label") or os.path.basename(str(path))
    _text(draw, (x0 + 10, y0 + image_h + 7),
          fit_text(f"{tile['tile']}  {label}", label_font, tile_w - 20), label_font,
          (255, 255, 255))
    _text(draw, (x0 + 10, y0 + image_h + 38),
          fit_text(tile.get("score") or ("query photo" if query else ""), score_font,
                   tile_w - 20), score_font, (190, 215, 255))
    draw.rectangle(box, outline=SHEET_QUERY if query else (96, 96, 106),
                   width=4 if query else 2)
    badge_font = font(30, bold=True)
    width, height = text_size(badge_font, tile["tile"])
    badge = (x0 + 8, y0 + 8, x0 + 8 + width + 18, y0 + 8 + height + 16)
    draw.rectangle(badge, fill=SHEET_QUERY if query else (255, 255, 255), outline=(0, 0, 0),
                   width=2)
    _text(draw, ((badge[0] + badge[2]) / 2, (badge[1] + badge[3]) / 2), tile["tile"],
          badge_font, (0, 0, 0), anchor="mm")
    return image_box, problem


def sheet_table(out, size, tiles, truncated):
    refs = len(tiles) - 1
    lines = [f"sheet {out} ({size[0]}x{size[1]}): tile Q = the query photo, tiles 1-{refs} = "
             f"references; open it to compare them (in an agent run: `look {out}`)",
             f"{'tile':4} {'label':36} {'score':34} {'lat,lon':20} file"]
    for tile in tiles:
        note = f"  [{tile['problem']}]" if tile.get("problem") else ""
        lines.append(f"{tile['tile']:4} {str(tile.get('label') or '-')[:36]:36} "
                     f"{str(tile.get('score') or '-')[:34]:34} "
                     f"{_coords(tile.get('lat'), tile.get('lon')):20} {tile.get('path')}{note}")
    if truncated:
        lines.append(f"truncated: {truncated} more reference(s) not drawn "
                     f"(a sheet holds {SHEET_MAX_REFS})")
    lines.append("note: " + LEAD_NOTE)
    return "\n".join(lines)


def build_sheet(query, entries, out, width=SHEET_WIDTH, max_refs=SHEET_MAX_REFS):
    """Draw the contact sheet: the query (tile Q, top left) and up to ``max_refs`` references.

    ``entries`` are dicts with ``path`` and optional ``label``, ``score``, ``lat``, ``lon``.
    Returns the label table, the layout (tile and pasted-picture boxes) and what was cut."""
    from PIL import Image, ImageDraw
    entries = [dict(entry) for entry in entries if entry.get("path")]
    if not entries:
        raise ValueError("refsheet needs at least one reference image")
    max_refs = max(1, min(SHEET_MAX_REFS, int(max_refs)))
    truncated = max(0, len(entries) - max_refs)
    tiles = [{"tile": "Q", "path": query, "label": "query", "score": None}]
    tiles += [{**entry, "tile": str(index)} for index, entry in enumerate(entries[:max_refs], 1)]
    size, boxes, image_h = sheet_layout(len(tiles), width)
    canvas = Image.new("RGB", size, SHEET_BG)
    draw = ImageDraw.Draw(canvas)
    header_font = font(22, bold=True)
    _text(draw, (SHEET_GAP, SHEET_HEADER / 2 + 4),
          fit_text("Q = query photo (orange).  1-%d = references: site, score.  A look-alike "
                   "is a lead: verify it." % (len(tiles) - 1), header_font,
                   size[0] - 2 * SHEET_GAP), header_font, (255, 255, 255), anchor="lm")
    for tile, box in zip(tiles, boxes):
        image_box, problem = _draw_tile(canvas, draw, box, image_h, tile)
        tile["box"] = list(box)
        tile["image_box"] = list(image_box) if image_box else None
        if problem:
            tile["problem"] = problem
    _save(canvas, out)
    return {"table": sheet_table(out, size, tiles, truncated), "output": out,
            "size": list(size), "tiles": tiles, "truncated": truncated, "note": LEAD_NOTE}


def _resolve(path, base):
    """A saved reference path: as written (relative to the cwd), else under ``base``."""
    if not isinstance(path, str) or not path:
        return None
    if os.path.isfile(path):
        return path
    parts = [part for part in os.path.normpath(path).split(os.sep) if part]
    for keep in range(1, min(4, len(parts)) + 1):  # base/file, base/refs/file, base/sites/x/file
        candidate = os.path.join(base, *parts[-keep:])
        if os.path.isfile(candidate):
            return candidate
    return path  # drawn as a "missing file" tile


def _round_robin(groups):
    """The best reference of every site first, then every site's second, and so on."""
    picked, depth = [], 0
    while any(depth < len(group) for group in groups):
        picked += [group[depth] for group in groups if depth < len(group)]
        depth += 1
    return picked


def entries_from_sites(data, base):
    """Sheet entries from a `sites` result (sites.json): one group of references per site."""
    groups = []
    for site in data.get("sites") or []:
        if not isinstance(site, dict):
            continue
        checks = {check.get("image"): check for check in site.get("verify") or []
                  if isinstance(check, dict)}
        vf = (f"vf {sum(1 for check in checks.values() if check.get('same_place'))}/"
              f"{len(checks)}" if checks else "")
        items = list(site.get("photo_items") or [])
        group = []
        for entry in site.get("scores") or []:
            if not isinstance(entry, dict) or not entry.get("image"):
                continue
            path = entry["image"]
            check = checks.get(path)
            value = _num(entry.get("score"))
            if check is not None:
                score = (f"verify frac50 {_fmt(check.get('frac50'))} "
                         f"{'pass' if check.get('same_place') else 'fail'}")
            elif value is not None and value <= 1.0:
                score = f"match frac50 {value:.4f}"
            else:  # a SIFT-backed run scores in inliers
                score = f"match score {value:.0f}" if value is not None else ""
            stem = os.path.splitext(os.path.basename(path))[0]
            item = items[int(stem)] if stem.isdigit() and int(stem) < len(items) else {}
            item = item if isinstance(item, dict) else {}
            lat, lon = item.get("lat"), item.get("lon")
            if _num(lat) is None or _num(lon) is None:  # fetched around the site
                lat, lon = site.get("lat"), site.get("lon")
            group.append({"path": _resolve(path, base), "label": site.get("name"),
                          "score": "  ".join(part for part in (score, vf) if part),
                          "lat": _num(lat), "lon": _num(lon)})
        if group:
            groups.append(group)
    return _round_robin(groups)


def entries_from_corridor(data, base):
    """Sheet entries from a `corridor` result (corridor.json): the verified references of
    each row, accepted ones first; the row the verdict names leads."""
    rows = [row for row in data.get("rows") or [] if isinstance(row, dict)]
    lead = next((data.get(key) for key in ("found", "candidate")
                 if isinstance(data.get(key), dict)), None)
    if lead:
        rows.sort(key=lambda row: 0 if (lead.get("osm") and row.get("osm") == lead.get("osm"))
                  or row.get("site") == lead.get("site") else 1)
    groups = []
    for row in rows:
        checks = [check for check in row.get("checks") or []
                  if isinstance(check, dict) and check.get("ref")]
        checks.sort(key=lambda check: (not check.get("same_place"),
                                       -(_num(check.get("frac50")) or 0.0)))
        vf = f"vf {row.get('accepted', 0)}/{row.get('verified', len(checks))}"
        group = [{"path": _resolve(check["ref"], base), "label": row.get("site"),
                  "score": (f"frac50 {_fmt(check.get('frac50'))} "
                            f"{'pass' if check.get('same_place') else 'fail'}  {vf}"),
                  "lat": _num(check.get("lat")), "lon": _num(check.get("lon"))}
                 for check in checks]
        if group:
            groups.append(group)
    return _round_robin(groups)


def entries_from_images(folder):
    """Plain image files of a folder, by name, labelled with their file names."""
    names = sorted(name for name in os.listdir(folder)
                   if name.lower().endswith(IMAGE_EXTENSIONS)
                   and os.path.isfile(os.path.join(folder, name)))
    return [{"path": os.path.join(folder, name), "label": os.path.splitext(name)[0]}
            for name in names]


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc


def sheet_entries(source):
    """(entries, kind) from a tool output folder (OUT/sites, OUT/corridor, an image folder
    such as OUT/ris/rows) or a saved sites.json / corridor.json."""
    if not source or not os.path.exists(source):
        raise ValueError(f"--from {source}: no such file or folder")
    if os.path.isfile(source):
        data, base = _load_json(source), os.path.dirname(source) or "."
        if isinstance(data, dict) and isinstance(data.get("sites"), list):
            return entries_from_sites(data, base), "sites"
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            return entries_from_corridor(data, base), "corridor"
        raise ValueError(f"--from {source}: not a sites or corridor result")
    for name, kind in (("sites.json", "sites"), ("corridor.json", "corridor")):
        path = os.path.join(source, name)
        if os.path.isfile(path):
            data = _load_json(path)
            if not isinstance(data, dict):
                raise ValueError(f"--from {path}: not a {kind} result")
            reader = entries_from_sites if kind == "sites" else entries_from_corridor
            return reader(data, source), kind
    rows = os.path.join(source, "rows")  # e.g. OUT/ris/rows: images without a result JSON
    return entries_from_images(rows if os.path.isdir(rows) else source), "images"


def _split(text):
    return [part.strip() for part in text.split("|")] if text else []


def refsheet(image, refs=(), out=None, labels=None, scores=None, source=None,
             top=SHEET_MAX_REFS):
    """The `refsheet` command: explicit references and/or a tool's output folder."""
    entries, kind = [], "given"
    if source:
        entries, kind = sheet_entries(source)
        if not entries:
            raise ValueError(f"--from {source}: no reference images found")
    label_list, score_list = _split(labels), _split(scores)
    for index, ref in enumerate(refs or ()):
        entries.append({"path": ref,
                        "label": (label_list[index] if index < len(label_list)
                                  and label_list[index] else os.path.basename(ref)),
                        "score": score_list[index] if index < len(score_list) else None})
    if out is None:
        if not source:
            raise ValueError("refsheet needs --out PATH (or --from FOLDER)")
        folder = source if os.path.isdir(source) else os.path.dirname(source) or "."
        out = os.path.join(folder, "refsheet.jpg")
    sheet = build_sheet(image, entries, out, max_refs=top)
    return {"table": sheet["table"], "output": sheet["output"], "size": sheet["size"],
            "source": kind, "truncated": sheet["truncated"],
            "tiles": [{key: tile[key] for key in ("tile", "label", "score", "lat", "lon",
                                                  "path", "problem") if tile.get(key) is not None}
                      for tile in sheet["tiles"]],
            "note": LEAD_NOTE}


# --------------------------------------------------------------------------
# footprints: our own drawing of OSM data (never map tiles)

FP_MAX_SIDE_M = 1500.0
FP_MIN_SIDE_M = 50.0
FP_MAP_PX = 1510        # the longer side of the map area
FP_LEFT, FP_RIGHT, FP_TOP, FP_TICKS, FP_ATTR = 84, 6, 46, 34, 30
FP_MIN_WIDTH = 1000
M_PER_DEG = 111320.0
FP_ATTRIBUTION = ("Map data (c) OpenStreetMap contributors, ODbL 1.0 "
                  "(openstreetmap.org/copyright). Drawn by geochallenge from Overpass data, "
                  "no map tiles.")
FP_ATTR_BG = (38, 38, 42)
FP_BG = (242, 239, 233)
FP_FRAME_BG = (255, 255, 255)
WATER = (170, 211, 223)
WATER_LINE = (110, 165, 210)
UNKNOWN_FILL = (196, 200, 208)
# building:levels bins (inclusive upper bound, legend text, fill): light to dark
LEVEL_BINS = ((2, "1-2", (253, 224, 178)), (4, "3-4", (253, 187, 132)),
              (6, "5-6", (252, 141, 89)), (9, "7-9", (239, 101, 72)),
              (14, "10-14", (215, 48, 31)), (None, "15+", (140, 0, 0)))
AREA_FILL = {
    "park": (200, 236, 190), "garden": (205, 236, 190), "grass": (205, 236, 176),
    "meadow": (205, 236, 176), "village_green": (205, 236, 176), "common": (205, 236, 190),
    "recreation_ground": (210, 238, 200), "playground": (215, 240, 215),
    "pitch": (170, 224, 203), "track": (170, 224, 203), "stadium": (210, 238, 200),
    "golf_course": (190, 230, 180), "nature_reserve": (190, 222, 170),
    "forest": (173, 209, 158), "wood": (173, 209, 158), "scrub": (200, 215, 171),
    "heath": (214, 217, 159), "grassland": (205, 236, 176), "wetland": (200, 222, 214),
    "cemetery": (170, 203, 175), "allotments": (201, 225, 191), "farmland": (238, 240, 213),
    "orchard": (174, 223, 163), "vineyard": (174, 223, 163), "beach": (255, 241, 186),
    "sand": (245, 233, 198), "residential": (226, 224, 222), "commercial": (242, 218, 217),
    "retail": (255, 214, 209), "industrial": (235, 219, 232), "railway": (232, 222, 230),
    "construction": (210, 210, 190), "brownfield": (214, 212, 196),
    "military": (243, 227, 221), "religious": (220, 215, 205), "education": (240, 236, 210),
}
# highway: (width in metres, fill, draw rank); *_link roads take 70 % of their class
ROADS = {
    "motorway": (18.0, (232, 146, 162), 12), "trunk": (16.0, (249, 178, 156), 11),
    "primary": (14.0, (252, 214, 164), 10), "secondary": (12.0, (247, 250, 191), 9),
    "tertiary": (10.0, (255, 255, 255), 8), "unclassified": (8.0, (255, 255, 255), 7),
    "residential": (8.0, (255, 255, 255), 7), "living_street": (7.0, (237, 237, 237), 6),
    "road": (7.0, (232, 232, 232), 6), "pedestrian": (6.0, (221, 221, 233), 5),
    "busway": (6.0, (255, 255, 255), 5), "service": (4.5, (255, 255, 255), 4),
    "track": (3.0, (196, 160, 100), 3), "cycleway": (2.0, (90, 120, 245), 2),
    "footway": (2.0, (240, 120, 105), 1), "path": (1.6, (240, 120, 105), 1),
    "steps": (2.0, (240, 120, 105), 1), "bridleway": (1.6, (60, 160, 60), 1),
}
MINOR_RANK = 2           # footways, paths, cycleways: thin dashed lines, no casing
RAILWAYS = {"rail": 3.0, "light_rail": 2.5, "subway": 2.5, "narrow_gauge": 2.5,
            "preserved": 2.5, "monorail": 2.5, "funicular": 2.5, "tram": 2.0}
WATERWAYS = {"river": 10.0, "canal": 8.0, "stream": 3.0, "tidal_channel": 4.0,
             "ditch": 1.5, "drain": 1.5}
FP_SELECTORS = (
    'way["building"]', 'relation["building"]["type"="multipolygon"]', 'way["building:part"]',
    'way["highway"]', 'way["railway"]', 'way["waterway"]',
    'relation["waterway"="riverbank"]', 'way["natural"]',
    'relation["natural"~"^(water|wood|scrub|heath|grassland|wetland|beach|sand)$"]',
    'way["water"]', 'relation["water"]', 'way["landuse"]', 'relation["landuse"]',
    'way["leisure"]', 'relation["leisure"~"^(park|garden|nature_reserve|common|recreation_ground)$"]',
    'node["addr:housenumber"]',
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_GRID = 64  # px: cell of the building lookup grid


def _numbers(text, count, what):
    try:
        values = [float(part) for part in str(text).split(",")]
    except ValueError:
        values = []
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{what}: expected {count} comma-separated numbers, got {text!r}")
    return values


def footprint_box(at=None, radius=400.0, bbox=None):
    """((south, west, north, east), width_m, height_m), at most FP_MAX_SIDE_M a side."""
    if bbox:
        south, west, north, east = _numbers(bbox, 4, "--bbox")
    elif at:
        lat, lon = _numbers(at, 2, "--at")
        radius = _num(radius)
        if radius is None or radius <= 0:
            raise ValueError("--radius must be a positive number of metres")
        dlat = radius / M_PER_DEG
        dlon = radius / (M_PER_DEG * max(0.01, math.cos(math.radians(lat))))
        south, west, north, east = lat - dlat, lon - dlon, lat + dlat, lon + dlon
    else:
        raise ValueError("footprints needs --at LAT,LON (with --radius) or --bbox S,W,N,E")
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("the box must be south,west,north,east with south < north and "
                         "west < east")
    box = tuple(round(value, 6) for value in (south, west, north, east))
    width_m = (box[3] - box[1]) * M_PER_DEG * math.cos(math.radians((box[0] + box[2]) / 2))
    height_m = (box[2] - box[0]) * M_PER_DEG
    if max(width_m, height_m) > FP_MAX_SIDE_M + 1.0:
        raise ValueError(f"the box is {width_m:.0f} x {height_m:.0f} m: footprints draws at "
                         f"most {FP_MAX_SIDE_M:.0f} m a side (--radius <= "
                         f"{FP_MAX_SIDE_M / 2:.0f})")
    if min(width_m, height_m) < FP_MIN_SIDE_M:
        raise ValueError(f"the box is {width_m:.0f} x {height_m:.0f} m: at least "
                         f"{FP_MIN_SIDE_M:.0f} m a side")
    return box, width_m, height_m


def footprint_query(box, timeout=60):
    """One Overpass QL query for everything the map draws, with full geometry."""
    bounds = "({:.6f},{:.6f},{:.6f},{:.6f})".format(*box)
    body = "".join(f"  {selector}{bounds};\n" for selector in FP_SELECTORS)
    return f"[out:json][timeout:{timeout}];\n(\n{body});\nout geom;"


def _points(geometry):
    return [(float(point["lat"]), float(point["lon"])) for point in geometry or []
            if isinstance(point, dict) and point.get("lat") is not None
            and point.get("lon") is not None]


def _stitch(segments):
    """Rings from a relation's member ways, joined end to end (an open rest closes itself)."""
    pending = [list(segment) for segment in segments if len(segment) >= 2]
    rings = []
    while pending:
        ring = pending.pop(0)
        joined = True
        while ring[0] != ring[-1] and joined:
            joined = False
            for index, segment in enumerate(pending):
                if segment[0] == ring[-1]:
                    ring = ring + segment[1:]
                elif segment[-1] == ring[-1]:
                    ring = ring + segment[::-1][1:]
                elif segment[-1] == ring[0]:
                    ring = segment[:-1] + ring
                elif segment[0] == ring[0]:
                    ring = segment[::-1][:-1] + ring
                else:
                    continue
                pending.pop(index)
                joined = True
                break
        if len(ring) >= 3:
            rings.append(ring)
    return rings


def _area_kind(tags):
    if (tags.get("natural") == "water" or tags.get("water")
            or tags.get("waterway") in ("riverbank", "dock")
            or tags.get("landuse") in ("reservoir", "basin")):
        return "water"
    for key in ("leisure", "landuse", "natural"):
        if tags.get(key) in AREA_FILL:
            return tags[key]
    return None


def _tunnel(tags):
    return tags.get("tunnel") not in (None, "no", "building_passage")


def parse_osm(data):
    """Areas, lines and address points of an Overpass `out geom` reply, tags kept whole."""
    areas, lines, addresses = [], [], []
    for element in (data or {}).get("elements") or []:
        if not isinstance(element, dict):
            continue
        tags = element.get("tags") or {}
        kind = element.get("type")
        ident = f"{kind}/{element.get('id')}"
        if kind == "node":
            if tags.get("addr:housenumber") and _num(element.get("lat")) is not None \
                    and _num(element.get("lon")) is not None:
                addresses.append({"lat": float(element["lat"]), "lon": float(element["lon"]),
                                  "housenumber": str(tags["addr:housenumber"]),
                                  "street": tags.get("addr:street") or tags.get("addr:place")})
            continue
        if kind == "way":
            points = _points(element.get("geometry"))
            if len(points) < 2:
                continue
            closed = len(points) >= 4 and points[0] == points[-1]
            outers, inners = [points], []
        elif kind == "relation":
            members = [member for member in element.get("members") or []
                       if isinstance(member, dict) and member.get("type") == "way"]
            outers = _stitch([_points(member.get("geometry")) for member in members
                              if member.get("role") in ("outer", "", None)])
            inners = _stitch([_points(member.get("geometry")) for member in members
                              if member.get("role") == "inner"])
            closed = bool(outers)
            if not outers:
                continue
        else:
            continue
        if tags.get("building") not in (None, "no"):
            if closed:
                areas.append({"kind": "building", "id": ident, "tags": tags,
                              "outers": outers, "inners": inners})
        elif tags.get("building:part") not in (None, "no"):
            if closed:
                areas.append({"kind": "building_part", "id": ident, "tags": tags,
                              "outers": outers, "inners": inners})
        elif kind == "way" and tags.get("highway"):
            lines.append({"kind": "highway", "id": ident, "tags": tags, "points": outers[0]})
        elif kind == "way" and tags.get("railway"):
            lines.append({"kind": "railway", "id": ident, "tags": tags, "points": outers[0]})
        elif kind == "way" and tags.get("waterway") in WATERWAYS:
            lines.append({"kind": "waterway", "id": ident, "tags": tags, "points": outers[0]})
        else:
            area = _area_kind(tags)
            if area and closed:
                areas.append({"kind": area, "id": ident, "tags": tags,
                              "outers": outers, "inners": inners})
    return areas, lines, addresses


class _Projection:
    """Local equirectangular projection of the box onto map pixels (north up)."""

    def __init__(self, box, map_w, map_h):
        self.south, self.west, self.north, self.east = box
        self.kx = map_w / (self.east - self.west)
        self.ky = map_h / (self.north - self.south)

    def xy(self, lat, lon):
        return (lon - self.west) * self.kx, (self.north - lat) * self.ky

    def ring(self, points):
        return [self.xy(lat, lon) for lat, lon in points]

    def latlon(self, x, y):
        return self.north - y / self.ky, self.west + x / self.kx


def _shoelace(ring):
    return 0.5 * sum(x0 * y1 - x1 * y0
                     for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]))


def _inside(x, y, ring):
    inside, j = False, len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _label_point(ring):
    """The centroid when it lies inside the ring, else the middle of the widest span
    through it."""
    area = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        cross = x0 * y1 - x1 * y0
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area) < 1e-9:
        return (sum(x for x, _y in ring) / len(ring), sum(y for _x, y in ring) / len(ring))
    cx, cy = cx / (3 * area), cy / (3 * area)
    if _inside(cx, cy, ring):
        return cx, cy
    crossings = sorted(x0 + (cy - y0) * (x1 - x0) / (y1 - y0)
                       for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1])
                       if (y0 > cy) != (y1 > cy))
    spans = [(crossings[i + 1] - crossings[i], crossings[i], crossings[i + 1])
             for i in range(0, len(crossings) - 1, 2)]
    if spans:
        _width, left, right = max(spans)
        return (left + right) / 2, cy
    return cx, cy


def _bounds(ring):
    xs, ys = [x for x, _y in ring], [y for _x, y in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _first_number(value):
    match = _NUMBER.search(str(value)) if value is not None else None
    return float(match.group().replace(",", ".")) if match else None


def level_fill(levels):
    """Fill colour of a building with ``levels`` floors (None: unknown, grey)."""
    if levels is None:
        return UNKNOWN_FILL
    for top, _label, colour in LEVEL_BINS:
        if top is None or levels <= top + 0.01:
            return colour
    return LEVEL_BINS[-1][2]


def _darker(colour, factor=0.62):
    return tuple(int(channel * factor) for channel in colour)


def _natural(number):
    match = re.match(r"(\d+)(.*)", number)
    return (int(match.group(1)), match.group(2)) if match else (10 ** 9, number)


def _number_text(numbers):
    unique = sorted({number for number in numbers if number}, key=_natural)
    if len(unique) <= 2:
        return ", ".join(unique)
    return f"{unique[0]}-{unique[-1]}"


def _short(value):
    if value is None:
        return None
    return int(value) if abs(value - round(value)) < 0.05 else round(value, 1)


class _Labels:
    """Greedy label placement: a label is drawn only where it overlaps none before it."""

    def __init__(self, width, height):
        self.width, self.height, self.rects = width, height, []

    def free(self, rect, margin=2):
        x0, y0, x1, y1 = rect
        if x0 < 0 or y0 < 0 or x1 > self.width or y1 > self.height:
            return False
        return not any(x0 < a1 + margin and x1 > a0 - margin and y0 < b1 + margin
                       and y1 > b0 - margin for a0, b0, a1, b1 in self.rects)

    def take(self, rect):
        self.rects.append(tuple(rect))


def _fill_area(image, draw, outers, inners, fill, outline=None):
    """Fill rings (holes punched through a mask when the area has inner rings)."""
    from PIL import Image, ImageDraw
    if not inners:
        for ring in outers:
            draw.polygon(ring, fill=fill, outline=outline)
        return
    x0, y0, x1, y1 = _bounds([point for ring in outers for point in ring])
    x0, y0 = max(0, int(x0) - 1), max(0, int(y0) - 1)
    x1, y1 = min(image.width, int(x1) + 2), min(image.height, int(y1) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    pen = ImageDraw.Draw(mask)
    for ring in outers:
        pen.polygon([(x - x0, y - y0) for x, y in ring], fill=255)
    for ring in inners:
        pen.polygon([(x - x0, y - y0) for x, y in ring], fill=0)
    image.paste(fill, (x0, y0, x1, y1), mask)
    if outline:
        for ring in outers + inners:
            draw.line(ring + ring[:1], fill=outline, width=1)


def _dashed(draw, points, fill, width, dash=7.0, gap=5.0):
    on, left = True, dash
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        position = 0.0
        while position < length - 1e-9:
            step = min(left, length - position)
            if on:
                a, b = position / length, (position + step) / length
                draw.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                           (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=fill, width=width)
            position += step
            left -= step
            if left <= 1e-9:
                on = not on
                left = dash if on else gap


def _road_style(highway):
    base = highway[:-5] if highway.endswith("_link") else highway
    style = ROADS.get(base)
    if style is None:
        return None
    width, fill, rank = style
    return (width * 0.7, fill, rank - 0.5) if base != highway else style


def _layer(tags):
    match = re.search(r"-?\d+", str(tags.get("layer") or ""))
    return int(match.group()) if match else 0


def _runs(points, max_turn=20.0):
    """Nearly straight runs of a polyline: (start, end, length) each."""
    runs, index = [], 0
    while index < len(points) - 1:
        start = points[index]
        heading = math.atan2(points[index + 1][1] - start[1], points[index + 1][0] - start[0])
        length, last = 0.0, index
        while last < len(points) - 1:
            (x0, y0), (x1, y1) = points[last], points[last + 1]
            turn = math.degrees(math.atan2(y1 - y0, x1 - x0) - heading)
            turn = abs((turn + 180) % 360 - 180)
            if last > index and turn > max_turn:
                break
            length += math.hypot(x1 - x0, y1 - y0)
            last += 1
        runs.append((start, points[last], length))
        index = last
    return runs


def _rotated_label(image, labels, center, angle, text, fnt, fill, halo=(255, 255, 255)):
    from PIL import Image, ImageDraw
    width, height = text_size(fnt, text)
    tile = Image.new("RGBA", (width + 12, height + 12), (0, 0, 0, 0))
    pen = ImageDraw.Draw(tile)
    _text(pen, (tile.width / 2, tile.height / 2), text, fnt, fill + (255,), anchor="mm",
          stroke_width=2, stroke_fill=halo + (255,))
    rotated = tile.rotate(angle, resample=Image.BICUBIC, expand=True)
    x0 = int(round(center[0] - rotated.width / 2))
    y0 = int(round(center[1] - rotated.height / 2))
    rect = (x0 + 4, y0 + 4, x0 + rotated.width - 4, y0 + rotated.height - 4)
    if not labels.free(rect):
        return False
    image.paste(rotated, (x0, y0), rotated)
    labels.take(rect)
    return True


def _point_label(draw, labels, center, text, fnt, fill, halo=None):
    width, height = text_size(fnt, text)
    pad = 2 if halo else 1
    rect = (center[0] - width / 2 - pad, center[1] - height / 2 - pad,
            center[0] + width / 2 + pad, center[1] + height / 2 + pad)
    if not labels.free(rect):
        return False
    kw = {"stroke_width": 2, "stroke_fill": halo} if halo else {}
    _text(draw, center, text, fnt, fill, anchor="mm", **kw)
    labels.take(rect)
    return True


def _nice_step(span, ticks=6):
    for step in (0.0001, 0.0002, 0.00025, 0.0005, 0.001, 0.002, 0.0025, 0.005, 0.01, 0.02):
        if span / step <= ticks:
            return step
    return 0.05


def _ticks(low, high, step):
    first = math.ceil(low / step - 1e-9)
    values = []
    k = first
    while k * step <= high + 1e-12:
        values.append(round(k * step, 8))
        k += 1
    return values


def _decimals(step):
    return max(3, len(f"{step:.6f}".rstrip("0").split(".")[1]))


def render_footprints(data, box, out, center=None, radius=None, top=12):
    """Draw the parsed Overpass reply ``data`` for ``box``; returns the result with its table."""
    from PIL import Image, ImageDraw
    south, west, north, east = box
    width_m = (east - west) * M_PER_DEG * math.cos(math.radians((south + north) / 2))
    height_m = (north - south) * M_PER_DEG
    if width_m >= height_m:
        map_w, map_h = FP_MAP_PX, max(1, int(round(FP_MAP_PX * height_m / width_m)))
    else:
        map_w, map_h = max(1, int(round(FP_MAP_PX * width_m / height_m))), FP_MAP_PX
    px_per_m = map_w / width_m
    proj = _Projection(box, map_w, map_h)
    areas, lines, addresses = parse_osm(data)
    image = Image.new("RGB", (map_w, map_h), FP_BG)
    draw = ImageDraw.Draw(image)
    counts = {"buildings": 0, "with_levels": 0, "with_numbers": 0, "roads": 0,
              "railways": 0, "tunnels_not_drawn": 0, "water_areas": 0, "waterways": 0,
              "parks_landuse": 0, "address_points": len(addresses)}

    # landuse and parks, the largest first so small parks stay on top; then water
    ground = []
    for area in areas:
        if area["kind"] in ("building", "building_part"):
            continue
        outers = [proj.ring(ring) for ring in area["outers"]]
        inners = [proj.ring(ring) for ring in area["inners"]]
        size = sum(abs(_shoelace(ring)) for ring in outers)
        ground.append((area["kind"] == "water", -size, outers, inners, area))
    ground.sort(key=lambda item: (item[0], item[1]))
    for is_water, _size, outers, inners, area in ground:
        if is_water:
            counts["water_areas"] += 1
            _fill_area(image, draw, outers, inners, WATER, outline=WATER_LINE)
        else:
            counts["parks_landuse"] += 1
            _fill_area(image, draw, outers, inners, AREA_FILL[area["kind"]])

    # waterway centre lines, then roads (casing under fill), railways
    for line in lines:
        if line["kind"] != "waterway":
            continue
        if _tunnel(line["tags"]) or line["tags"].get("tunnel") == "culvert":
            counts["tunnels_not_drawn"] += 1
            continue
        counts["waterways"] += 1
        width = max(1, min(18, int(round(WATERWAYS[line["tags"]["waterway"]] * px_per_m))))
        draw.line(proj.ring(line["points"]), fill=WATER_LINE, width=width, joint="curve")
    roads = []
    for line in lines:
        if line["kind"] != "highway":
            continue
        style = _road_style(str(line["tags"].get("highway")))
        if style is None:
            continue
        if _tunnel(line["tags"]):
            counts["tunnels_not_drawn"] += 1
            continue
        counts["roads"] += 1
        width_px = style[0] * px_per_m
        minor = style[2] <= MINOR_RANK
        width_px = int(round(max(1.5 if minor else 2.5, min(26.0, width_px))))
        roads.append({"points": proj.ring(line["points"]), "width": width_px,
                      "fill": style[1], "rank": style[2], "minor": minor,
                      "layer": _layer(line["tags"]), "tags": line["tags"]})
    roads.sort(key=lambda road: (road["layer"], road["rank"]))
    for road in roads:
        if road["minor"]:
            _dashed(draw, road["points"], road["fill"], max(1, min(3, road["width"])))
    for road in roads:
        if not road["minor"]:
            draw.line(road["points"], fill=(150, 150, 150), width=road["width"] + 2,
                      joint="curve")
    for road in roads:
        if not road["minor"]:
            draw.line(road["points"], fill=road["fill"], width=road["width"], joint="curve")
    for line in lines:
        if line["kind"] != "railway":
            continue
        kind = line["tags"].get("railway")
        if kind not in RAILWAYS:
            continue
        if _tunnel(line["tags"]):
            counts["tunnels_not_drawn"] += 1
            continue
        counts["railways"] += 1
        points = proj.ring(line["points"])
        if kind == "tram":
            draw.line(points, fill=(95, 70, 120), width=2, joint="curve")
        else:
            width = max(3, min(6, int(round(RAILWAYS[kind] * px_per_m))))
            draw.line(points, fill=(70, 70, 70), width=width, joint="curve")
            _dashed(draw, points, (255, 255, 255), max(1, width - 2), dash=8.0, gap=8.0)

    # buildings: geometry, levels, addresses (own tags, else address points inside)
    buildings, parts = [], []
    for area in areas:
        if area["kind"] not in ("building", "building_part"):
            continue
        outers = [proj.ring(ring) for ring in area["outers"]]
        inners = [proj.ring(ring) for ring in area["inners"]]
        outer = max(outers, key=lambda ring: abs(_shoelace(ring)))
        tags = area["tags"]
        record = {"id": area["id"], "tags": tags, "outers": outers, "inners": inners,
                  "outer": outer, "bounds": _bounds(outer),
                  "levels": _first_number(tags.get("building:levels")),
                  "height": _first_number(tags.get("height") or tags.get("building:height")),
                  "numbers": [str(tags["addr:housenumber"])] if tags.get("addr:housenumber")
                  else [], "street": tags.get("addr:street") or tags.get("addr:place"),
                  "area_m2": (sum(abs(_shoelace(ring)) for ring in outers)
                              - sum(abs(_shoelace(ring)) for ring in inners)) / px_per_m ** 2}
        record["point"] = _label_point(outer)
        (buildings if area["kind"] == "building" else parts).append(record)
    grid = {}
    for index, building in enumerate(buildings):
        x0, y0, x1, y1 = building["bounds"]
        for gx in range(int(max(-1, x0) // _GRID), int(min(map_w + 1, x1) // _GRID) + 1):
            for gy in range(int(max(-1, y0) // _GRID), int(min(map_h + 1, y1) // _GRID) + 1):
                grid.setdefault((gx, gy), []).append(index)

    def containing(x, y):
        for index in grid.get((int(x // _GRID), int(y // _GRID)), ()):
            building = buildings[index]
            x0, y0, x1, y1 = building["bounds"]
            if x0 <= x <= x1 and y0 <= y <= y1 and _inside(x, y, building["outer"]):
                return building
        return None

    own_numbers = {id(building) for building in buildings if building["numbers"]}
    for address in addresses:
        x, y = proj.xy(address["lat"], address["lon"])
        building = containing(x, y)
        if building is None or id(building) in own_numbers:
            continue
        building["numbers"].append(address["housenumber"])
        building["street"] = building["street"] or address["street"]
    for part in parts:
        levels = part["levels"]
        if levels is None and part["height"] is not None:
            levels = part["height"] / 3.0
        building = containing(*part["point"]) if levels is not None else None
        if building is not None:
            building["part_levels"] = max(building.get("part_levels") or 0.0, levels)
    for building in buildings:
        if building["levels"] is not None:
            building["levels_shown"], building["estimated"] = building["levels"], False
        elif building.get("part_levels") is not None:
            building["levels_shown"], building["estimated"] = building["part_levels"], True
        elif building["height"] is not None:
            building["levels_shown"], building["estimated"] = building["height"] / 3.0, True
        else:
            building["levels_shown"], building["estimated"] = None, False
        fill = level_fill(building["levels_shown"])
        building["fill"] = fill
        _fill_area(image, draw, building["outers"], building["inners"], fill,
                   outline=_darker(fill))
    for part in parts:
        levels = part["levels"] if part["levels"] is not None else (
            part["height"] / 3.0 if part["height"] is not None else None)
        if levels is not None:
            fill = level_fill(levels)
            _fill_area(image, draw, part["outers"], part["inners"], fill,
                       outline=_darker(fill))
    inside = [building for building in buildings
              if 0 <= building["point"][0] <= map_w and 0 <= building["point"][1] <= map_h]
    counts["buildings"] = len(inside)
    counts["with_levels"] = sum(1 for building in inside if building["levels"] is not None)
    counts["with_numbers"] = sum(1 for building in inside if building["numbers"])

    # faint coordinate grid, the --at point
    lat_step = _nice_step(north - south)
    lon_step = _nice_step(east - west)
    lat_ticks = _ticks(south, north, lat_step)
    lon_ticks = _ticks(west, east, lon_step)
    for lat in lat_ticks:
        y = proj.xy(lat, west)[1]
        _dashed(draw, [(0, y), (map_w, y)], (120, 120, 150), 1, dash=3.0, gap=7.0)
    for lon in lon_ticks:
        x = proj.xy(south, lon)[0]
        _dashed(draw, [(x, 0), (x, map_h)], (120, 120, 150), 1, dash=3.0, gap=7.0)
    labels = _Labels(map_w, map_h)
    arrow_box = (map_w - 64, 10, map_w - 10, 84)
    bar_box = (10, map_h - 58, 10 + min(360, map_w // 2), map_h - 10)
    labels.take(arrow_box)
    labels.take(bar_box)
    if center is not None:
        cx, cy = proj.xy(*center)
        draw.line([(cx - 14, cy), (cx + 14, cy)], fill=(220, 0, 0), width=3)
        draw.line([(cx, cy - 14), (cx, cy + 14)], fill=(220, 0, 0), width=3)
        labels.take((cx - 15, cy - 15, cx + 15, cy + 15))

    # notable buildings: numbered markers that match the table rows
    def notability(building):  # tallest, named, largest, then nearest the centre
        levels = building["levels_shown"]
        x, y = building["point"]
        return (levels if levels is not None else -1.0,
                1 if building["tags"].get("name") else 0, round(building["area_m2"]),
                -math.hypot(x - map_w / 2, y - map_h / 2))

    notable = sorted(inside, key=notability, reverse=True)[:max(0, int(top))]
    marker_font = font(13, bold=True)
    for rank, building in enumerate(notable, 1):
        building["marker"] = f"B{rank}"
        x, y = building["point"]
        width, height = text_size(marker_font, building["marker"])
        rect = (x - width / 2 - 4, y - height / 2 - 4, x + width / 2 + 4, y + height / 2 + 4)
        draw.rectangle(rect, fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        _text(draw, (x, y), building["marker"], marker_font, (0, 0, 0), anchor="mm")
        labels.take(rect)

    # street and waterway names along their longest straight runs
    named = {}
    for road in roads:
        name = road["tags"].get("name")
        if name:
            named.setdefault(("road", name), []).append((road["rank"], road["points"]))
    for line in lines:
        name = line["tags"].get("name")
        if line["kind"] == "waterway" and name and not _tunnel(line["tags"]):
            named.setdefault(("water", name), []).append((0.5, proj.ring(line["points"])))
    order = sorted(named.items(), key=lambda item: -max(rank for rank, _points in item[1]))
    for (kind, name), ways in order:
        rank = max(rank for rank, _points in ways)
        fnt = font(15 if rank >= 8 else 13, bold=rank >= 8)
        width, _height = text_size(fnt, name)
        runs = sorted((run for _rank, points in ways for run in _runs(points)
                       if run[2] >= width + 16), key=lambda run: -run[2])
        placed = []
        colour = (30, 70, 150) if kind == "water" else (40, 40, 40)
        for (x0, y0), (x1, y1), length in runs:
            if len(placed) >= 2:
                break
            angle = -math.degrees(math.atan2(y1 - y0, x1 - x0))
            if angle > 90:
                angle -= 180
            elif angle <= -90:
                angle += 180
            room = (width / 2 + 8) / length  # the label stays on the run
            for share in (0.5, 0.3, 0.7, 0.15, 0.85):
                if not room <= share <= 1 - room:
                    continue
                spot = (x0 + (x1 - x0) * share, y0 + (y1 - y0) * share)
                if any(math.hypot(spot[0] - px, spot[1] - py) < 300 for px, py in placed):
                    continue
                if _rotated_label(image, labels, spot, angle, name, fnt, colour):
                    placed.append(spot)
                    break

    # building names, then house numbers that fit inside their building
    name_font, number_font = font(13, bold=True), font(11)
    for building in sorted(inside, key=notability, reverse=True):
        name = building["tags"].get("name")
        if not name:
            continue
        x, y = building["point"]
        offset = 24 if building.get("marker") else 0  # under the B marker
        _point_label(draw, labels, (x, y + offset), fit_text(name, name_font, 260), name_font,
                     (30, 30, 30), halo=(255, 255, 255))
    for building in inside:
        if not building["numbers"] or building.get("marker"):
            continue
        text = _number_text(building["numbers"])
        width, height = text_size(number_font, text)
        x0, y0, x1, y1 = building["bounds"]
        if width > (x1 - x0) * 1.1 or height > (y1 - y0) * 1.1:
            continue
        fill = building["fill"]
        dark = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] < 130
        _point_label(draw, labels, building["point"], text, number_font,
                     (255, 255, 255) if dark else (20, 20, 20))

    # north arrow and scale bar, inside the map
    draw.rectangle(arrow_box, fill=(255, 255, 255), outline=(60, 60, 60), width=1)
    ax = (arrow_box[0] + arrow_box[2]) / 2
    draw.polygon([(ax, 16), (ax - 14, 52), (ax, 44), (ax + 14, 52)], fill=(20, 20, 20))
    _text(draw, (ax, 68), "N", font(16, bold=True), (20, 20, 20), anchor="mm")
    usable = (bar_box[2] - bar_box[0] - 40) / px_per_m
    nice = [step for step in (10, 20, 25, 50, 100, 200, 250, 500) if step <= usable]
    bar_m = nice[-1] if nice else 10
    bar_px = bar_m * px_per_m
    draw.rectangle(bar_box, fill=(255, 255, 255), outline=(60, 60, 60), width=1)
    bx, by = bar_box[0] + 14, bar_box[3] - 18
    for index in range(4):
        segment = (bx + bar_px * index / 4, by - 7, bx + bar_px * (index + 1) / 4, by)
        draw.rectangle(segment, fill=(20, 20, 20) if index % 2 == 0 else (255, 255, 255),
                       outline=(20, 20, 20))
    small = font(13)
    _text(draw, (bx, by - 10), "0", small, (20, 20, 20), anchor="ms")
    _text(draw, (bx + bar_px, by - 10), f"{bar_m} m", small, (20, 20, 20), anchor="ms")
    _text(draw, (bx + bar_px + 12, by), f"{1.0 / px_per_m:.2f} m/px", small, (90, 90, 90),
          anchor="ls")

    # the frame: title and legend, ticks, the attribution strip
    canvas_w = max(FP_MIN_WIDTH, FP_LEFT + map_w + FP_RIGHT)
    canvas_h = FP_TOP + map_h + FP_TICKS + FP_ATTR
    canvas = Image.new("RGB", (canvas_w, canvas_h), FP_FRAME_BG)
    canvas.paste(image, (FP_LEFT, FP_TOP))
    frame = ImageDraw.Draw(canvas)
    frame.rectangle((FP_LEFT - 1, FP_TOP - 1, FP_LEFT + map_w, FP_TOP + map_h),
                    outline=(40, 40, 40), width=1)
    legend_font = font(13)
    legend = [(label, colour) for _top, label, colour in LEVEL_BINS] + [("unknown",
                                                                         UNKNOWN_FILL)]
    x = canvas_w - 10
    for label, colour in reversed(legend):
        width, _height = text_size(legend_font, label)
        x -= width
        _text(frame, (x, FP_TOP / 2), label, legend_font, (30, 30, 30), anchor="lm")
        x -= 20
        frame.rectangle((x, FP_TOP / 2 - 8, x + 16, FP_TOP / 2 + 8), fill=colour,
                        outline=_darker(colour))
        x -= 10
    lead = "levels:"
    x -= text_size(legend_font, lead)[0]
    _text(frame, (x, FP_TOP / 2), lead, legend_font, (30, 30, 30), anchor="lm")
    where = (f"{center[0]:.5f},{center[1]:.5f} r={radius:.0f} m" if center is not None
             and radius else f"bbox {south:.5f},{west:.5f},{north:.5f},{east:.5f}")
    title = (f"OSM footprints  {where}  ({width_m:.0f} x {height_m:.0f} m, north up)"
             + ("  red + = --at" if center is not None else ""))
    title_font = font(17, bold=True)
    _text(frame, (10, FP_TOP / 2), fit_text(title, title_font, max(100, x - 30)), title_font,
          (20, 20, 20), anchor="lm")
    tick_font = font(12)
    digits_lat, digits_lon = _decimals(lat_step), _decimals(lon_step)
    for lat in lat_ticks:
        y = FP_TOP + proj.xy(lat, west)[1]
        frame.line([(FP_LEFT - 6, y), (FP_LEFT - 1, y)], fill=(40, 40, 40), width=1)
        _text(frame, (FP_LEFT - 8, y), f"{lat:.{digits_lat}f}", tick_font, (40, 40, 40),
              anchor="rm")
    for lon in lon_ticks:
        x = FP_LEFT + proj.xy(south, lon)[0]
        frame.line([(x, FP_TOP + map_h), (x, FP_TOP + map_h + 6)], fill=(40, 40, 40),
                   width=1)
        _text(frame, (x, FP_TOP + map_h + 8), f"{lon:.{digits_lon}f}", tick_font,
              (40, 40, 40), anchor="mt")
    strip_top = canvas_h - FP_ATTR
    frame.rectangle((0, strip_top, canvas_w, canvas_h), fill=FP_ATTR_BG)
    attr_font = font(14)
    _text(frame, (10, strip_top + FP_ATTR / 2),
          fit_text(FP_ATTRIBUTION, attr_font, canvas_w - 20), attr_font, (255, 255, 255),
          anchor="lm")
    _save(canvas, out)

    rows = []
    for building in notable:
        lat, lon = proj.latlon(*building["point"])
        tags = building["tags"]
        levels = building["levels_shown"]
        rows.append({"id": building["marker"],
                     "housenumber": _number_text(building["numbers"]) or None,
                     "street": building["street"],
                     "levels": _short(levels),
                     "levels_estimated": bool(building["estimated"]) if levels is not None
                     else None,
                     "height_m": _short(building["height"]),
                     "name": tags.get("name"), "building": tags.get("building"),
                     "roof_shape": tags.get("roof:shape"), "start_date": tags.get("start_date"),
                     "lat": round(lat, 6), "lon": round(lon, 6),
                     "area_m2": int(round(building["area_m2"])), "osm": building["id"]})
    result = {"output": out, "size": [canvas_w, canvas_h],
              "bbox": list(box), "center": list(center) if center is not None else None,
              "radius_m": radius if center is not None else None,
              "side_m": [int(round(width_m)), int(round(height_m))],
              "m_per_px": round(1.0 / px_per_m, 3), "counts": counts, "buildings": rows,
              "attribution": FP_ATTRIBUTION, "note": LEAD_NOTE}
    return {"table": footprint_table(result), **result}


def footprint_table(result):
    counts = result["counts"]
    out = result["output"]
    where = (f"around {result['center'][0]:.5f},{result['center'][1]:.5f}"
             if result.get("center") else "in bbox " + ",".join(f"{v:.5f}" for v in result["bbox"]))
    lines = [f"footprints {out} ({result['size'][0]}x{result['size'][1]}): OSM {where}, "
             f"{result['side_m'][0]} x {result['side_m'][1]} m, {result['m_per_px']} m/px, "
             f"north up; open it (in an agent run: `look {out}`)",
             f"osm: {counts['buildings']} buildings ({counts['with_levels']} with levels, "
             f"{counts['with_numbers']} with house numbers), {counts['roads']} road ways, "
             f"{counts['railways']} railway ways, {counts['water_areas']} water areas, "
             f"{counts['parks_landuse']} parks/landuse; {counts['tunnels_not_drawn']} tunnels "
             f"not drawn"]
    if result["buildings"]:
        lines.append(f"{'id':4} {'no.':9} {'street':24} {'lv':>5} {'h_m':>5}  {'name':24} "
                     f"{'roof':9} {'built':6} lat,lon")
        for row in result["buildings"]:
            levels = "-" if row["levels"] is None else (
                f"~{row['levels']}" if row["levels_estimated"] else str(row["levels"]))
            lines.append(f"{row['id']:4} {str(row['housenumber'] or '-')[:9]:9} "
                         f"{str(row['street'] or '-')[:24]:24} {levels:>5} "
                         f"{'-' if row['height_m'] is None else row['height_m']!s:>5}  "
                         f"{str(row['name'] or '-')[:24]:24} {str(row['roof_shape'] or '-')[:9]:9} "
                         f"{str(row['start_date'] or '-')[:6]:6} "
                         f"{row['lat']:.5f},{row['lon']:.5f}")
        lines.append("B1.. = the boxed markers on the map; lv ~ = estimated from height or "
                     "building parts; fill: grey = levels unknown, light to dark red = more "
                     "levels")
    else:
        lines.append("no buildings in OSM inside the box")
    if result.get("remark"):
        lines.append(f"overpass remark (reply cut short, the map may be incomplete): "
                     f"{result['remark']}")
    lines.append("map data (c) OpenStreetMap contributors, ODbL; note: a layout match is a "
                 "lead at coordinates from this table; only corridor, sites, solve and "
                 "terrain-locate records confirm a place")
    return "\n".join(lines)


class OverpassReplyError(RuntimeError):
    """Overpass gave no usable JSON reply (a non-JSON body, an HTTP error, no endpoint)."""


def _snippet(body, limit=200):
    """The first ``limit`` characters of a reply body, HTML tags and blank runs removed."""
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    text = re.sub(r"<[^>]*>", " ", str(body or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit] or "(empty body)"


def overpass_failure(exc):
    """A one-line description of a failed Overpass call: the HTTP status and the first 200
    characters of the body when an exception in the chain carries them."""
    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, "code", None)
        if isinstance(code, int) and hasattr(current, "read"):  # urllib's HTTPError
            try:
                body = current.read()
            except Exception:  # the body may already be consumed
                body = b""
            return f"Overpass answered HTTP {code}: {_snippet(body)}"
        if isinstance(current, json.JSONDecodeError) and current.doc:
            return f"Overpass answered a non-JSON body: {_snippet(current.doc)}"
        current = current.__cause__ or current.__context__
    return f"Overpass query failed: {str(exc)[:300]}"


def _reply(data):
    """The reply as a dict; a raw str/bytes body is parsed here, a non-JSON one reported."""
    if isinstance(data, (bytes, str)):
        try:
            data = json.loads(data)
        except ValueError:
            raise OverpassReplyError(f"Overpass answered a non-JSON body: {_snippet(data)}") \
                from None
    if not isinstance(data, dict):
        raise OverpassReplyError(f"Overpass reply is not a JSON object: {_snippet(repr(data))}")
    return data


def footprints(at=None, radius=400.0, bbox=None, out=None, top=12, fetch=None, budget_s=150):
    """The `footprints` command: check the box, ONE Overpass query (cached), draw, table.

    ``fetch`` (a callable QL -> reply dict) replaces providers.overpass.query in tests. A failed
    or non-JSON reply raises OverpassReplyError with the status and the body's first 200
    characters when they are known (no parse traceback)."""
    box, _width_m, _height_m = footprint_box(at=at, radius=radius, bbox=bbox)
    center = tuple(_numbers(at, 2, "--at")) if at and not bbox else None
    from .providers import overpass
    if fetch is None:
        def fetch(ql):
            return overpass.query(ql, timeout=90, budget_s=budget_s)
    if out is None:
        from .util import cache_dir
        out = os.path.join(cache_dir("scratch", "footprints"),
                           "fp_{:.5f}_{:.5f}.png".format((box[0] + box[2]) / 2,
                                                         (box[1] + box[3]) / 2))
    try:
        data = fetch(footprint_query(box))
    except OverpassReplyError:
        raise
    except Exception as exc:  # endpoint down, HTTP error, HTML error page instead of JSON
        raise OverpassReplyError(overpass_failure(exc)) from exc
    data = _reply(data)
    result = render_footprints(data, box, out, center=center,
                               radius=float(radius) if center is not None else None, top=top)
    remark = overpass.runtime_error(data)
    if remark:  # the server cut the query short: the drawing may miss features
        result["remark"] = remark
        result["table"] = footprint_table(result)
    return result
