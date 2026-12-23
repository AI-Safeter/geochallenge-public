"""The answer of a run for a person: as text, as a page with a map (OUT/answer.html) and as a
file for map programs (OUT/answer.kml: Google Earth, My Maps, QGIS). Names and clues are a
model's words, so they are escaped wherever they are written."""
import html
import math
import os
import re
from urllib.parse import quote
from xml.etree import ElementTree

PAGE_FILE, KML_FILE = "answer.html", "answer.kml"
KM_PER_DEGREE = 111.2
LISTED = 5  # other places shown

# solid triangle with a dot: a surveyed point; broken circle: somewhere in this area
SYMBOLS = {
    "CONFIRMED": '<path d="M24 6 44 41H4z"/><circle class="dot" cx="24" cy="29" r="3"/>',
    "LEAD": '<circle cx="24" cy="24" r="19" stroke-dasharray="7 5"/>'
            '<circle class="dot" cx="24" cy="24" r="3"/>',
    "NONE": '<circle cx="24" cy="24" r="19" stroke-dasharray="7 5"/>'}

STYLE = """
:root { --paper: #fff; --ground: #e9f0ea; --ink: #17302a; --soft: #546a62; --line: #c6d4cb;
  --water: #1b6390; --CONFIRMED: #2b6f46; --LEAD: #a86200; --NONE: #546a62; }
@media (prefers-color-scheme: dark) {
  :root { --paper: #13201d; --ground: #1c2f2a; --ink: #e7f0ea; --soft: #a0b4ab; --line: #35504a;
    --water: #86c5ea; --CONFIRMED: #82cb9b; --LEAD: #efb04c; --NONE: #a0b4ab; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
  font: 1.0625rem/1.5 Seravek, "Gill Sans Nova", Ubuntu, Calibri, "DejaVu Sans", sans-serif; }
.sheet { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr));
  background: var(--ground); border-bottom: 1px solid var(--line); }
.photos { display: grid; align-items: center; gap: 4px;
  grid-template-columns: repeat(auto-fit, minmax(min(50% - 2px, 14rem), 1fr)); }
.photos img { display: block; max-width: 100%; max-height: 32rem; margin: auto; }
iframe { display: block; width: 100%; height: 100%; min-height: 22rem; border: 0; }
main { max-width: 68rem; margin: 0 auto; padding: 2rem 1.25rem 3rem; }
header { display: flex; gap: 1.25rem; align-items: flex-start; }
svg { flex: none; width: 3.25rem; height: 3.25rem; fill: none; stroke: currentColor;
  stroke-width: 3; stroke-linejoin: round; }
.dot { fill: currentColor; stroke: none; }
h1 { margin: 0; font-size: clamp(1.75rem, 4.5vw, 2.75rem); line-height: 1.1; font-weight: 600;
  text-wrap: balance; overflow-wrap: anywhere; }
header p { margin: .5rem 0 0; }
.verdict { font-size: 1.25rem; }
.point { font-variant-numeric: tabular-nums; color: var(--soft); user-select: all; }
nav { display: flex; flex-wrap: wrap; gap: .5rem 1.5rem; margin: 1.5rem 0 0; }
a { color: var(--water); text-underline-offset: .2em; }
a:focus-visible { outline: 3px solid var(--water); outline-offset: 3px; }
.notes { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr));
  gap: 0 3rem; margin-top: 1rem; }
h2 { font-size: 1.25rem; font-weight: 600; margin: 2rem 0 .5rem; }
section p { margin: 0 0 .5rem; max-width: 40rem; }
ul { margin: 0; padding-left: 1.1rem; }
.places { list-style: none; padding: 0; }
.places li { display: grid; grid-template-columns: 1fr auto; gap: 0 1rem; padding: .4rem 0; }
.share { grid-column: 1 / -1; height: 4px; background: var(--ground); }
.share span { display: block; height: 100%; background: currentColor; }
.aside { color: var(--soft); }
"""


def _same_point(first, second):
    return all(first.get(key) == second.get(key) for key in ("lat", "lon"))


def summary(final):
    """What a person needs from a run's final.json: the verdict, the place, what it rests on,
    the look's places and clues, what is missing and what went wrong."""
    from .agent.estimate import place_name
    from .agent.loop import _confirmations, _sure
    from .bench.run import llm_failure
    from .util import haversine_km
    place, estimate = final.get("location") or {}, final.get("estimate") or {}
    verdict, missing = final["verdict"], final.get("missing") or ""
    if isinstance(missing, list):  # the model's own words, in whatever shape it gave them
        missing = "; ".join(map(str, missing))
    placed = verdict != "NONE" and place.get("lat") is not None
    seen = placed and _same_point(place, estimate)
    basis = None
    if verdict == "NONE":
        basis = final.get("thought") or missing or "no model named a place"
    elif placed:
        records = final.get("evidence") or []
        if verdict == "CONFIRMED":  # weaker records of the same point may precede the one
            records = _sure(_confirmations(records)[0])
        record = next((item for item in records if _same_point(item, place)), None)
        basis = (record.get("detail") or record.get("kind") if record else
                 "what the model sees in the photo; no tool confirmed it" if seen else
                 "a point that a tool gave; nothing confirmed it")
        seen = seen and not record
    lost, failure, problems = final.get("no_look"), llm_failure(final), []
    if placed and estimate and any(item.get("kind") == "photo_gps" and _same_point(item, place)
                                   for item in final.get("evidence") or []):
        away = haversine_km(place["lat"], place["lon"], estimate["lat"], estimate["lon"])
        if away > estimate["uncertainty_km"]:
            problems.append(f"the look at the photo says otherwise: {estimate['name']} +/- "
                            f"{estimate['uncertainty_km']:g} km, {away:,.0f} km from there")
    if verdict != "CONFIRMED" and final.get("no_search"):
        problems.append(final["no_search"])
    if verdict != "NONE" and failure and failure != lost:
        problems.append(f"stopped early: {final.get('thought') or final['invalid']}")
    if lost and lost[:200] not in str(basis):  # which shortens it
        problems.append(f"no first look: {lost}")
    return {"verdict": verdict, "name": str(place.get("name") or "unnamed place"),
            "lat": place["lat"] if placed else None, "lon": place["lon"] if placed else None,
            "radius_km": place.get("uncertainty_km") if placed else None,
            "basis": basis, "seen": seen,
            "places": [{**item, "name": place_name(item)} for item in estimate.get("places") or []],
            "clues": [clue for clue in estimate.get("clues") or [] if clue],
            "missing": missing if placed and not _same_point(place, estimate) else "",
            "problems": problems, "out": final["out"]}


def as_text(told):
    """The lines that `locate` prints; ``told``: a :func:`summary`."""
    verdict, name = told["verdict"], told["name"]
    if verdict == "NONE":
        lines = [f"NONE: {told['basis']}"]
    elif told["lat"] is None:
        lines = [f"{verdict}: {name} (no coordinates)"]
    else:
        point, radius = f"{told['lat']:.6f},{told['lon']:.6f}", told["radius_km"]
        lines = [f"{verdict}: {name} {point}" + (f" +/- {radius:g} km" if radius else ""),
                 f"map: https://www.google.com/maps?q={point}", f"basis: {told['basis']}"]
        if told["seen"]:
            lines.append("places it could be: " + "; ".join(
                f"{item['name']} {item['p']:.0%}" for item in told["places"][:LISTED]))
            lines += [f"- {clue}" for clue in told["clues"]]
        if told["missing"]:
            lines.append(f"still missing: {told['missing']}")
    return "\n".join([*lines, *told["problems"], f"run folder: {told['out']}"])


def _distance(km):
    return f"{km * 1000:.0f} m" if km < 1 else f"{km:g} km"


def _box(lat, lon, radius_km):
    """(west, south, east, north) of a map that shows the whole radius."""
    half = 1.3 * max(radius_km or 0, 1.0) / KM_PER_DEGREE
    wide = half / max(math.cos(math.radians(lat)), 0.1)
    return (max(lon - wide, -180), max(lat - half, -85), min(lon + wide, 180), min(lat + half, 85))


def _links(point):
    lat, lon = point.split(",")
    return {"Google Maps": f"https://www.google.com/maps/search/?api=1&query={point}",
            "Street View": "https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=" + point,
            "OpenStreetMap": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}"
                             f"#map=14/{lat}/{lon}"}


def page(final, photos=1):
    """The answer as one HTML page without scripts; the map in it is loaded from
    openstreetmap.org when the page is opened. ``photos``: how many were looked at."""
    told, text = summary(final), html.escape
    verdict, radius = told["verdict"], told["radius_km"]
    shots = ["brain_view.jpg", *(f"photos/{number}.jpg" for number in range(2, photos + 1))]
    shots = [name for name in shots if os.path.exists(os.path.join(told["out"], name))]
    shown = "".join(f'<img alt="photo {number}" src="{name}">'
                    for number, name in enumerate(shots, 1))
    state = {"CONFIRMED": "Confirmed", "LEAD": "Lead: the best place known, and nothing has "
             "confirmed it", "NONE": "No place found"}[verdict]
    if radius:
        state += f". The spot should lie within {_distance(radius)}".replace(" km", "\u00a0km")
    head, frame, links = [f'<p class="verdict">{state}.</p>'], "", ""
    if told["lat"] is not None:
        lat, lon = f"{told['lat']:.6f}", f"{told['lon']:.6f}"
        box = quote(",".join(f"{edge:.5f}" for edge in _box(told["lat"], told["lon"], radius)))
        frame = (f'<iframe title="map of {text(told["name"])}" src="https://www.openstreetmap.org/'
                 f'export/embed.html?bbox={box}&amp;layer=mapnik&amp;marker={lat}%2C{lon}">'
                 "</iframe>")
        head.append(f'<p class="point">{lat}, {lon}</p>')
        links = "<nav>" + "".join(f'<a href="{text(url)}">Open in {name}</a>' for name, url
                                  in _links(f"{lat},{lon}").items()) + "</nav>"
    basis = str(told["basis"] or "")
    notes = [f"<section><h2>Why here</h2><p>{text(basis[:1].upper() + basis[1:])}.</p>" + (
        "<p class=\"aside\">In our tests the true spot lay inside the radius of such a look about "
        "8 times in 10.</p>" if told["seen"] and radius else "") + "".join(
        f"<p>{text(line)}</p>" for line in (
            [f"Still missing: {told['missing']}"] if told["missing"] else []) + told["problems"])
        + "</section>"] if basis else []
    if told["places"]:
        def line(item):
            link = _links(f"{item['lat']:.6f},{item['lon']:.6f}")["OpenStreetMap"]
            return (f'<li><a href="{text(link)}">{text(item["name"])}</a> {item["p"]:.0%}'
                    f'<div class="share"><span style="width:{100 * item["p"]:.0f}%"></span></div>'
                    "</li>")
        notes.append('<section><h2>Places the model named</h2><ul class="places">'
                     + "".join(map(line, told["places"][:LISTED + 1])) + "</ul></section>")
    if told["clues"]:
        notes.append("<section><h2>What the model says it saw</h2><p class=\"aside\">Its own "
                     "words, not checked by anything.</p><ul>" + "".join(
                         f"<li>{text(clue)}</li>" for clue in told["clues"]) + "</ul></section>")
    name = text(told["name"] if verdict != "NONE" else "No place found")
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{name}</title><style>{STYLE}</style></head>\n<body>"
            f'<div class="sheet"><div class="photos">{shown}</div>{frame}</div>\n<main><header>'
            f'<svg viewBox="0 0 48 48" aria-hidden="true" style="color:var(--{verdict})">'
            f"{SYMBOLS[verdict]}</svg><div><h1>{name}</h1>{''.join(head)}</div></header>\n"
            f"{links}\n<div class=\"notes\">{''.join(notes)}</div></main></body></html>\n")


def kml(final):
    """The answer, its radius as a ring and the other places the model named."""
    told = summary(final)
    root = ElementTree.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    document = ElementTree.SubElement(root, "Document")

    def add(parent, tag, text=None):
        node = ElementTree.SubElement(parent, tag)
        if text is not None:  # XML has no place for these characters
            node.text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", str(text))
        return node

    def mark(name, lat, lon, description):
        node = add(document, "Placemark")
        add(node, "name", name)
        add(node, "description", description)
        add(add(node, "Point"), "coordinates", f"{lon:.6f},{lat:.6f}")

    if told["lat"] is not None:
        lat, lon, radius = told["lat"], told["lon"], told["radius_km"]
        mark(f"{told['verdict']}: {told['name']}", lat, lon, told["basis"])
        if radius:
            node = add(document, "Placemark")
            add(node, "name", f"within {_distance(radius)}")
            ring = add(add(add(node, "Polygon"), "outerBoundaryIs"), "LinearRing")
            half = radius / KM_PER_DEGREE
            turns = [2 * math.pi * step / 72 for step in range(72)] + [0.0]
            add(ring, "coordinates", " ".join(
                f"{lon + half * math.sin(turn) / max(math.cos(math.radians(lat)), 0.1):.6f},"
                f"{min(max(lat + half * math.cos(turn), -90), 90):.6f}" for turn in turns))
    for item in told["places"]:
        if not _same_point(item, told):
            mark(item["name"], item["lat"], item["lon"], f"the model gives it {item['p']:.0%}")
    return ElementTree.tostring(root, encoding="unicode", xml_declaration=True)


def write(final, photos=1):
    """Write both files into the run folder; the path of the page."""
    for name, made in ((KML_FILE, kml(final)), (PAGE_FILE, page(final, photos))):
        with open(os.path.join(final["out"], name), "w", encoding="utf-8") as handle:
            handle.write(made)
    return os.path.join(final["out"], PAGE_FILE)
