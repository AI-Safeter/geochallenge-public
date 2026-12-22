"""Tool registry: the CLI commands the agent's brain may call, with cost hints.

Each entry is a thin description of one geochal invocation. The agent loop
fills ``{image}``/``{out}`` and refuses anything that is not registered here.
Every entry except the PRUNED ones is offered to the brain (`lens` only with its API
key): the tools measure and check, whether or not the brain sees the photo. The `look`
pseudo-command of a seeing brain is handled by the loop, not registered here.
"""
import shlex
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Tool:
    name: str
    command: str          # first CLI token, e.g. "sites"
    purpose: str
    usage: str            # template, {image}/{out} filled by the loop
    cost: str             # free | low | medium | high

    def render(self, image, out):
        """The command line; the paths are quoted, as it is split like a shell's."""
        return (self.usage.replace("{image}", shlex.quote(image))
                .replace("{out}", shlex.quote(out)))


REGISTRY = (
    Tool("exif", "exif", "Camera EXIF/GPS metadata of the photo.", "exif {image}", "free"),
    Tool("ocr", "ocr", "OCR text extraction (RapidOCR): text, script, language and "
         "licence-plate boxes.", "ocr {image}", "free"),
    Tool("crop", "crop", "Crop and upscale a region to inspect details.",
         "crop {image} --box x0,y0,x1,y1 --scale 4 --output {out}/crop.jpg", "free"),
    Tool("plate", "plate", "Narrow countries by licence-plate format.",
         "plate PLATE_TEXT", "free"),
    Tool("word_hint", "word-hint", "Narrow countries by Spanish vocabulary in visible text.",
         "word-hint TEXT", "free"),
    Tool("reverse", "reverse", "Reverse geocode a coordinate to an address.",
         "reverse --lat LAT --lon LON", "free"),
    Tool("wikipedia", "wikipedia", "Wikipedia articles near a coordinate.",
         "wikipedia --lat LAT --lon LON", "free"),
    Tool("commons", "commons", "Geotagged Commons photos near a coordinate (titles/links).",
         "commons --lat LAT --lon LON --radius 400 --limit 20", "low"),
    Tool("osm", "osm", "OSM features near a coordinate (amenity, shop, highway, ...).",
         "osm --lat LAT --lon LON --radius 250 --tag amenity=cafe", "low"),
    Tool("footprints", "footprints",
         "IMAGE OUTPUT: our own map drawing of OSM data around a candidate point (one cached "
         "Overpass query, no map tiles): building footprints shaded by building:levels (grey "
         "= unknown) with house numbers and names, roads by class with street names, "
         "railways, water, parks; north up, scale bar, lat/lon ticks, boxed markers B1..B12 "
         "that match the table of notable buildings (house number, street, levels, centroid "
         "lat/lon). At most 1.5 km a side (--radius <= 750); give each place its own --out. "
         "Then `look OUT/footprints.png` and compare the street layout, building heights, "
         "corners and water with the photo. A layout match is a LEAD at the table's "
         "coordinates, never a confirmation: test it with verify/corridor/solve; "
         "confirmations still come only from corridor, sites, solve and terrain-locate "
         "records.",
         "footprints --at LAT,LON --radius 400 --out {out}/footprints.png", "low"),
    Tool("ris", "ris",
         "Yandex reverse image search: similar images and matching Commons pages. "
         "Slow, network-bound; run once. Keeps the saved page for `sites`. "
         "Similar-image page titles are UNVERIFIED attribution: they only propose "
         "hypotheses, they never confirm a place (the prelude runs it without --match). "
         "Without --match it still verifies the Commons files among the top 10 rows "
         "(at most 3, ~40 s): a pass is a LEAD, at the file's own geotag when it has one. "
         "--match (minutes of matcher time; for a landmark the titles name) downloads the top 12 "
         "similar-image rows (OUT/ris/rows) and ranks them against the query: table "
         "row, domain, vpr, frac50, frac90, same (verify_pair), text (image URL slug, "
         "page URL or title), e.g. 'row 2 example.ru ... yes testgorod 12 primernaya "
         "ulica'. A same_place row is a LEAD (one listing photo, unverified text; a "
         "ris_match_lead when its text geocoded): geocode its slug text, then look for "
         "rivals.",
         # --match left the prelude 2026-12-11: 39 runs, 15,782 s of matcher time, 0
         # verified, 0 same_place, 0 leads; the page titles (a town hit) need no match
         "ris {image} --out {out}/ris", "high"),
    Tool("lens", "lens",
         "Google reverse image search (Vision Web Detection, or Lens in the owner's "
         "Chrome): best-guess label or page text, named web entities, pages with the same "
         "or similar photos, geocoded recurring names; `lower_half` is the same search on "
         "the photo's foreground (roofs, shopfronts, signs), which can name where the camera "
         "stood when the whole photo names a famous skyline (geocode-name a place its "
         "titles name). Run once; `sites` reads its rows. "
         "Titles and entities are UNVERIFIED: they propose hypotheses, they never "
         "confirm a place.",
         "lens {image} --out {out}/lens", "high"),
    Tool("wise", "wise",
         "WISE visual search over ~50 M Wikimedia Commons photos (keyless demo service, "
         "index from ~2023): the most similar Commons photos with file titles, categories "
         "and camera geotags, geotagged hits grouped within 300 m into clusters. Results "
         "are UNVERIFIED hints: it returns lookalike places as readily as the right one, "
         "so titles, categories and clusters only propose places; verify_pair decides: "
         "then run `sites IMAGE --out OUT/sites_wise`, which geocodes these names "
         "after the saved Yandex/Google rows and verifies the best site. "
         "status error = service down: move on.",
         "wise {image} --out {out}/wise", "medium"),
    Tool("sites", "sites",
         "From a reverse-image-search page: extract place names, geocode them, fetch "
         "Commons reference photos per site and rank them against the query (~5-17 min). The "
         "table is site, n refs, best score, 2nd score, coordinates, margin to the "
         "next site, vf (verify_pair accepted/total, * when verified: >= 2 accepted and "
         "every checked rival scored at noise level; a failed rival check leaves no *). "
         "Only a site marked * is a confirmation; a margin alone is a lead.",
         "sites {image} --out {out}/sites", "high"),
    Tool("corridor", "corridor",
         "Direction or destination sign that names a place (e.g. OCR 'To Lindau Hbf'): "
         "resolves the abbreviation to towns, lists every OSM feature of a kind within "
         "45 km (default railway halts and stations; pass --kind for others, e.g. "
         "amenity=bus_station), fetches Commons photos of each, ranks them with MegaLoc "
         "and runs verify_pair on the best 8 sites (~10-20 min). Give EVERY town read on "
         "the signs, each with its own --clue: two towns (the two directions of a "
         "platform sign) search only the line between them. Railway stops on the OSM "
         "lines through the sign towns are checked first (site_source line, "
         "on_line_sites), then the other stops of the area. Only verdict FOUND (one site "
         "with >= 2 accepted references, no other site passed, nothing unlisted) is a "
         "confirmation; the table's vf (accepted/verified) carries no marker. LEAD with "
         "partial=true (unlisted_sites: rivals never scored): rerun the same command "
         "once with a new --out (OUT/corridor2); still partial: LEAD. AMBIGUOUS "
         "(look-alike sites passed too) and "
         "NONE are not confirmations. Pass --country with the top country codes. Run it "
         "BEFORE spending solve boxes when a sign names a place: the photo is usually on "
         "the way to that place, not in it.",
         "corridor {image} --clue \"TOWN 1\" --clue \"TOWN 2\" --country CC "
         "--out {out}/corridor", "high"),
    Tool("verify", "verify",
         "Structure-aware same-place verification of the query against a reference "
         "photo that a tool downloaded in this run (a sites or corridor reference) or a "
         "`commons` image URL (downloaded for you). A "
         "pass is a LEAD at the reference's RECORDED coordinates, never a confirmation: "
         "it checks one reference and no rival site. The query itself, a crop or any "
         "other file gives no coordinates.",
         "verify {image} REF_IMAGE --ref-lat LAT --ref-lon LON", "medium"),
    Tool("match", "match",
         "Score candidate images against the query (VPR + dense matcher). Rank by "
         "score/quality, never raw inlier counts. A clear margin between the best "
         "and the next place is a lead, not a confirmation.",
         "match {image} IMG1 IMG2 ...", "medium"),
    Tool("vpr", "vpr", "Rank candidate images by place-recognition similarity.",
         "vpr {image} IMG1 IMG2 ...", "medium"),
    Tool("refsheet", "refsheet",
         "IMAGE OUTPUT: one contact sheet with the query (tile Q, top left) and up to 8 "
         "reference photos, letterboxed, each tile numbered and labelled with its site and "
         "score. --from OUT/sites or OUT/corridor takes the top references of the saved "
         "result (best reference of each site first, with frac50, verify pass/fail and vf); "
         "or list reference files with --labels \"a|b|c\". The table gives each tile's file "
         "and recorded lat/lon. Then `look OUT/sheet.jpg` and compare facades, signs, "
         "rooflines and street furniture. A look-alike is a LEAD: run verify on that tile's "
         "file (a pass is a LEAD too); confirmations still come only from corridor, sites, "
         "solve and terrain-locate records, never from the picture.",
         "refsheet {image} --from {out}/sites --out {out}/sheet.jpg", "free"),
    Tool("geocode_name", "geocode-name",
         "Coordinates for a place name (Nominatim, then Wikidata, then typo-tolerant "
         "Photon for OCR slips): use this instead of guessing coordinates for a named "
         "site. A hit with fuzzy=true is a differently spelled name: a lead only. A "
         "non-fuzzy hit of a name read in the photo (\"NAME, COUNTRY\"), in a country of "
         "the region table, becomes a named_place LEAD (OCR read it: 25 km; only the "
         "visual inventory, graded read or partial: 100 km), never a confirmation; no "
         "--limit, or a namesake may hide.",
         'geocode-name "PLACE NAME"', "free"),
    Tool("country", "country",
         "StreetCLIP zero-shot country (then city) estimate with probabilities and "
         "coordinates. A region hint, never a location.",
         "country {image}", "low"),
    Tool("clues_to_countries", "clues-to-countries",
         "Additive country evidence from worldwide clue tables (phone, letter, "
         "script, language, street word, plate format/colour, postcode, road ref, "
         "domain, brand, currency symbol, driving side). Facts are things READ in the "
         "photo; for visual features use clue-search. Never a hard filter. The top "
         "countries of the LATEST call join the region consensus (source clues), "
         "replacing earlier calls: give every fact in one call.",
         'clues-to-countries --fact phone=+51 --fact script=cyrillic', "free"),
    Tool("country_tips", "country-tips",
         "Read what singles out each candidate country (ISO codes): GeoGuessr tips on "
         "its poles, bollards, road lines, plates, signs, landscape and regions. Check the "
         "photo against them to choose between countries, and for region hints inside "
         "one. Hints only, never evidence.",
         "country-tips MX IN CN", "free"),
    Tool("clue_search", "clue-search",
         "GeoGuessr know-how for what you SEE: one quoted query per visual feature (road "
         "line colours, bollards, poles, guardrails, kerbs, signs, soil, plants); each is "
         "searched over ~5400 GeoGuessr tips and `countries` ranks the countries "
         "they name, summed over the features. Hints only, never evidence.",
         'clue-search "yellow centre line" "white guardrail posts" "red soil"', "free"),
    Tool("render_skyline", "render-skyline",
         "IMAGE OUTPUT: fits the DEM horizon of a candidate viewpoint to the photo's "
         "skyline and draws it over the photo (red: horizon, yellow: nearer ridge), with "
         "the fit residual rmse_deg; --peaks also writes peaks_overlay.jpg next to it with "
         "the named OSM peaks on that horizon. Then `look OUT/skyline/overlay.png` (and "
         "OUT/skyline/peaks_overlay.jpg) to see whether the ridgelines line up. --dem srtm "
         "is the DEM terrain-locate and peaks use. A good overlay is a LEAD; only a "
         "terrain-locate CONFIRMED-TERRAIN row confirms.",
         "render-skyline {image} --at LAT,LON --heading H --fov F --dem srtm "
         "--out {out}/skyline/overlay.png --peaks", "medium"),
    Tool("peaks", "peaks",
         "IMAGE OUTPUT: named OSM peaks on the horizon of a viewpoint (azimuth, elevation "
         "angle, distance, visible, x_px) and, with the photo and --out, the photo with the "
         "visible peaks marked and named: `look OUT/peaks/peaks_overlay.jpg`. Peak names "
         "propose a viewpoint (a LEAD); they never confirm one.",
         "peaks {image} --lat LAT --lon LON --heading H --fov F --out {out}/peaks", "medium"),
    Tool("pano", "pano",
         "Is there official Google Street View here? The nearest panorama to a point "
         "within --radius metres (up to ~3000): panoid, position, capture dates; about "
         "a second; user photospheres are not counted. Check a candidate before "
         "spending a scan or solve on it.",
         "pano --lat LAT --lon LON --radius 1000", "low"),
    Tool("streetview", "streetview",
         "See a candidate place: saves the official Street View panorama's views at a "
         "point (or --panoid, e.g. a scan top_pano or solve row) under --out, four "
         "headings by default; open them and compare with the photo by eye. Seconds; "
         "a look, never evidence.",
         "streetview --lat LAT --lon LON --out {out}/sv1", "low"),
    Tool("photospheres", "photospheres",
         "Google Maps user photospheres (360-degree photos people uploaded, often where no "
         "Street View car goes: ramparts, viewpoints, squares, trails) within --radius-m "
         "(at most 1000) of a lead: 40 of them, nearest first, are ranked against the "
         "photo and the best 3 verified (~2-5 min). A pass is a LEAD at that sphere (one "
         "photo, rivals unscored). A photo taken from a rooftop, rampart or viewpoint is "
         "invisible to "
         "Street View (solve, scan): centre this on where the camera may have stood (the "
         "building, rooftop bar or rampart a name points to), not on the landmark in view; "
         "spheres within 100 m are searched closely, farther ones sparsely (they keep half "
         "the checks when there are that many); the table says how far out the checked "
         "ones reach.",
         "photospheres {image} --lat LAT --lon LON --radius-m 500 --out {out}/ps", "high"),
    Tool("scan", "scan",
         "Rank candidate tiles before a solve: each --cell LAT,LON (copy them from "
         "StreetCLIP cities, geocode-name hits; at most 8) becomes a 0.12-degree "
         "tile whose Google Street View is compared with the photo by VPR only (~10-30 s a "
         "tile, no matcher), ranked by each tile's most photo-like view. --area S,W,N,E "
         "instead covers a small territory, "
         "island group or valley tile by tile (a box of up to 400 tiles): tiles without "
         "official coverage are skipped, 16 covered tiles are scanned a run, and "
         "area.more holds ready lines for the rest. A cell scan ends with around_best, a "
         "ready --area line over the 5 x 5 tiles around its best tile: the place is more "
         "often 1-2 tiles from the best cell than in it: run it, then solve the best_bbox "
         "of that area scan. A ranking of look-alikes, never a confirmation or a location.",
         "scan {image} --cell LAT,LON --cell LAT,LON --cell LAT,LON", "medium"),
    Tool("solve", "solve",
         "Street View tile search (3-18 min): compares the photo with the Google Street "
         "View panoramas of one tile (at most 0.12 x 0.12 degrees) and returns the "
         "matching panorama's position; FOUND = the exact place, a confirming record. "
         "Needs no text or named site in the photo, only a tile that contains the place: "
         "centre it on a tool point (a country city, a geocoded name); "
         "`scan` ranks several candidate tiles first.",
         "solve {image} --bbox S,W,N,E --out {out}/solve", "high"),
    Tool("terrain_locate", "terrain-locate",
         "Mountain skyline locator (~3-8 min; for a mountain skyline with no street-level structure "
         "to match, otherwise use solve): Crestline over a FOV ladder, judged by the "
         "fitted DEM-overlay residual. CONFIRMED-TERRAIN row = confirmation record. The box "
         "is at most 1200 km2 (about 0.3 x 0.4 degrees at 45-50 degrees latitude; larger "
         "boxes run out of time).",
         "terrain-locate {image} --bbox S,W,N,E", "high"),
)


CROP_SEEN = (" The box is in pixels of the upright photo; the crop (written under OUT) is "
             "attached to your next step, to read small signs, plates and numbers: a lead.")


# Tools measured useless or harmful for the brain; the CLI commands stay for manual use.
PRUNED = {
    # 64 benchmark street photos: its top cluster within 25 km 0 times, within 100 km
    # once, median 2563 km (StreetCLIP 724); followed by a 15-17 min
    # `sites` run, it gave the worst final of 2026-12-11 (3275 km, one osv5m photo)
    "wise": "lookalike Commons photos land far from the place (median 2563 km)",
}


def brain_registry(registry=REGISTRY, vision=True):
    """The tools offered to the agent's brain: every registered one, except PRUNED ones
    and `lens` with neither GOOGLE_VISION_API_KEY nor the Lens Chrome (plain keyless
    Google search meets a captcha; check_command keeps the brain off the interactive
    `--wait` route). A seeing brain (``vision``) is told that a crop comes back as an
    image."""
    from ..providers.ris_lens import api_key, uc_python
    lens = bool(api_key() or uc_python())
    return tuple(replace(tool, purpose=tool.purpose + CROP_SEEN)
                 if vision and tool.name == "crop" else tool
                 for tool in registry
                 if tool.name not in PRUNED and (tool.name != "lens" or lens))


def by_name(name, registry=REGISTRY):
    for tool in registry:
        if tool.name == name:
            return tool
    return None


def command_names(registry=REGISTRY):
    return sorted({tool.command for tool in registry})


def catalog_text(image, out, registry=REGISTRY):
    """Registry rendered as a compact list for the LLM prompt."""
    lines = []
    for tool in registry:
        lines.append(f"- [{tool.cost}] {tool.render(image, out)}  # {tool.purpose}")
    return "\n".join(lines)


def parse_command(line):
    """Split a command line into tokens (shell quoting, no shell execution).

    A leading launcher the model copied from the docs ("python -m geochallenge",
    "python3 -m geochallenge", "geochal") is dropped: a development run lost a step to it.
    """
    import shlex
    tokens = shlex.split(line or "")
    if len(tokens) >= 3 and tokens[0] in ("python", "python3") and tokens[1:3] == [
            "-m", "geochallenge"]:
        tokens = tokens[3:]
    elif tokens[:1] in (["geochal"], ["geochallenge"]):
        tokens = tokens[1:]
    return tokens


def check_command(line, registry=REGISTRY):
    """(tokens, error): only registered commands, no shell metacharacters."""
    tokens = parse_command(line)
    if not tokens:
        return [], "empty command"
    if tokens[0] not in command_names(registry):
        return tokens, (f"unknown command '{tokens[0]}'; use one of "
                        f"{', '.join(command_names(registry))}")
    for token in tokens:
        if token in ("|", "&&", ";", ">", "<", "`"):
            return tokens, "shell operators are not allowed"
    if tokens[0] == "lens" and any(len(flag) >= 3 and "--wait".startswith(flag)
                                   for flag in (token.split("=", 1)[0] for token in tokens)):
        return tokens, ("lens --wait opens Chrome for a person to solve a captcha; run "
                        "`lens IMAGE --out OUT/lens` without it")
    return tokens, None
