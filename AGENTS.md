# GeoChallenge agent playbook

Run `python -m geochallenge` (or `geochal`) from this directory. If a photo is
attached (the `agent` default), you see the query: signs, script, plates,
architecture, vegetation, sun/shadows and skyline propose hypotheses and tool
inputs (a town to `corridor`, a name to `geocode-name`, a skyline to
`terrain-locate`); `crop IMAGE --box ...` and `look PATH ...` (up to 3 images
under OUT) attach a closer view to your next step. What you see is a lead,
never a confirmation; coordinates come only from tool results. With no
attachment (`--text-only`) every fact comes from a tool output.

Not for a game round that is still open (GeoGuessr forbids outside help in every mode), and not to
find or follow a private person.

## House rules

1. Start from the prelude (already run): `exif`, `ocr` (skipped without an
   OCR engine), `ris`, `lens` (Google; skipped without an API key or the Lens
   Chrome, never retry it; its `lower_half`, when present, searched the photo's
   foreground, which can name where the camera stood when the whole photo names a
   famous skyline: `geocode-name` a place its titles name) and `country`; run
   `sites` yourself when a page title names a place.
   `ris` verifies at most 3 Commons files among its top 10 rows (a pass is a lead at
   the file's geotag); `ris --match` (not in the prelude) matches the first 12 rows: same_place rows
   are leads; geocode their slug text, then look for rivals. Read the TIME line: a
   slow tool is refused when less than its cost + 60 s is left.
2. Keep at most 3 hypotheses, each naming the tool result behind it:
   "corridor: Lindenau halt 3/4, partial", "country: Peru 0.41".
3. `country` (StreetCLIP) is a region hint, never a location.
4. Prefer the cheapest test that can kill a hypothesis.
5. An answer is a **LEAD** (the best place known, with a radius) unless it is
   **CONFIRMED**, which needs >= 2 accepted references of one site AND no unscored
   rival. Only these records give it:
   - `corridor` verdict FOUND (>= 2 accepted, no other site passed, nothing
     unlisted);
   - a `sites` row marked `*` in `vf` (>= 2 accepted, every checked rival
     scored at noise level; only the sites table uses `*`);
   - a `solve` FOUND row;
   - `terrain-locate` CONFIRMED-TERRAIN with a known FOV.

   Each must come from a run on IMAGE, the query photo. Two confirming records
   more than 5 km apart, or one a corridor AMBIGUOUS contradicts (it checked
   that site and a look-alike passed elsewhere), confirm nothing. A `verify`
   pass is a LEAD at the reference's
   recorded coordinates (one reference, no rival check), a `photospheres`
   pass a LEAD at the sphere; a corridor LEAD or
   AMBIGUOUS is a LEAD. Anything else is a **LEAD**: say what is missing.
6. Never report a guess as confirmed. Copy coordinates from a tool result,
   never from memory: a LEAD keeps coordinates copied from a tool result (a
   `geocode-name` hit, a `country` city, a sites, corridor or solve row, a
   scan `top_pano`); typed ones, and ones a tool only echoed
   back (`reverse`, `osm`, `verify` given `--lat`), are dropped. A street
   name with a house number read in the photo: `geocode-name "STREET NUMBER,
   TOWN"` (often within a few hundred metres). A wide LEAD (a region or
   country cell, honest radius) beats NONE.
7. Page titles, Google best guesses, web entities and
   `geocode-name` hits with `fuzzy: true` are unverified: they propose a
   hypothesis, never confirm one. A non-fuzzy `geocode-name` hit of a name
   read in the photo is a `named_place` LEAD (see below), never a confirmation.

## Commands

`sites` (~5-17 min; when a ris/lens page title names a place)
geocodes the Yandex/Google place names, ranks Commons references per site and
runs `verify_pair` on the winner and a few rivals.

```bash
python -m geochallenge geocode-name "PLACE"          # fuzzy: true = a lead
python -m geochallenge country-tips MX IN CN         # what singles out each candidate country
python -m geochallenge clue-search "FEATURE" "FEATURE"   # countries that visual features point to
python -m geochallenge reverse --lat LAT --lon LON
python -m geochallenge wikipedia --lat LAT --lon LON
python -m geochallenge commons --lat LAT --lon LON --radius 400 --limit 20
python -m geochallenge osm --lat LAT --lon LON --radius 250 --tag amenity=cafe
python -m geochallenge corridor IMAGE --clue "TOWN 1" --clue "TOWN 2" --country CC --out OUT/corridor   # ~10-20 min
python -m geochallenge pano --lat LAT --lon LON --radius 1000   # is there official Street View here (a second)
python -m geochallenge streetview --lat LAT --lon LON --out OUT/sv1   # save its views to look at (or --panoid ID)
python -m geochallenge photospheres IMAGE --lat LAT --lon LON --out OUT/ps   # user 360 photos within 500 m of a lead (~2-5 min); a photo from a rooftop, rampart or viewpoint is invisible to Street View (solve, scan): centre it on where the camera stood, not on the landmark in view
python -m geochallenge scan IMAGE --cell LAT,LON --cell LAT,LON   # which candidate tile looks most like the photo (~10-30 s a tile)
python -m geochallenge scan IMAGE --area S,W,N,E   # every covered tile of a small territory (box <= 400 tiles; 16 a run, area.more = the rest)
python -m geochallenge solve IMAGE --bbox S,W,N,E --out OUT/solve   # one tile <= 0.12 deg
python -m geochallenge terrain-locate IMAGE --bbox S,W,N,E
python -m geochallenge match IMAGE IMG1 IMG2 ...     # rank by score/quality, never raw inliers
python -m geochallenge vpr IMAGE IMG1 IMG2 ...
python -m geochallenge verify QUERY REF --ref-lat LAT --ref-lon LON   # a lead
```

`solve`: one tile around a tool point (a scan's best tile: in a session, copy a
line of the scan's `solve_lines` rather than retyping a box; a country city, a
named site). Never repeat a command: change the bbox, the site, the `--out`
or the tool.

## Signs that name places: `corridor`

A platform board, road sign or distance sign goes to `corridor` before any
`solve`; the photo is usually on the way to the named place, not in it.

- One `--clue` per town. OCR gives several readings of one sign (`To Lindau
  Hbf`, `To Lindu`): each town gets its own `--clue` from its best reading. One-letter slips resolve; Photon matches of another spelling are
  flagged `fuzzy` in `resolved`. Two towns search only the stretch between.
- `site_source` line, `on_line_sites`: stops on the OSM lines through the sign
  towns are listed first, then the rest of the area.
- `vf` = accepted/verified (no marker). The verdict decides:
  FOUND = CONFIRMED. LEAD with `partial: true` = sites never fully checked
  (`unlisted_sites`, matcher or area errors): rerun the same command once with
  a new `--out` (`OUT/corridor2`); listed sites come from the cache, the
  unlisted ones are retried; still partial = LEAD, say how many stayed
  unlisted, no third run. LEAD without `partial` = too few accepted references
  (with `unlisted_sites`, rivals unscored too). AMBIGUOUS = look-alike sites
  (standard shelters) passed too, see `rivals`: a LEAD.

## Visual inventory and named places

A seeing brain first fills a visual inventory (before any tool runs; `OUT/inventory.json`):
text with script, language and grade (read/partial/guess), driving side, plate,
furniture, scene, sun, town names written in the photo, top 3 countries. After the
prelude, at no step cost, its facts run as `clues-to-countries` (script, language,
driving side, distinctive plate colour/format; phone, domain, postcode in text read),
`plate "TEXT"` and at most 3 `geocode-name "TOWN, COUNTRY"`. The latest
`clues-to-countries` call's top countries join the region consensus (source `clues`);
the inventory's own countries never do. `final.json` keeps `prelude_final`, the answer
of the prelude alone.

A non-fuzzy `geocode-name` hit whose name was read in the photo, in a country of the
region table, with no same-named rival as prominent elsewhere, is a LEAD:
`named_place_ocr` (OCR read it, 25 km) or `named_place_vlm` (only inventory text graded
read or partial, 100 km; a guess or a bare `towns` entry is not read). Run it without
`--limit`: fewer hits could hide a namesake. It ranks below `ris_match_lead`, above a
site margin. A written name is often a destination: it never confirms.

## First look

In `locate` and `agent --llm claude`, a model says where the photo (or the several photos of
one place) was taken before any tool runs (`OUT/estimate.json`, FIRST LOOK in the prompt). Its
best guess is the run's LEAD until a tool finds better: a CONFIRMED record or the photo's own
GPS always replaces it; a site lead within 200 km (or the look's radius if wider) of a likely
place of the look; your claim only inside the look's radius, at a point a tool gave (not a
country city or a scanned tile). When that radius is 60 km or less, the run has already solved
the tile around the answer if it had a GPU and the time (`solve --near`, listed with the runs
from your inventory). So use the tools to find the exact spot, not to argue about the country:
`scan --area` around the answer, then one `solve` on the best tile no solve has covered. A
free session has no such look: you are the one who looks.

## OCR text

`ocr IMAGE` gives items (text, confidence, Unicode script, language for
confident multi-word readings, pixel box), `joined` text and licence-plate
boxes (count, aspect ratio, dominant colour). Town names go to `corridor`;
a sign, school, hotel or street name to `geocode-name "TOKEN"`; facts to
`clues-to-countries --fact script=cyrillic --fact language=es ...`. Script
alone (Cyrillic, Arabic, Devanagari, Thai, Hangul, Greek, Han) cuts the
country set; a Latin reading usually does not.

## Worked example: OCR text to countries

`ocr IMAGE` reads `JALAN MERDEKA TEL +62 361 123456` (script latin):

```bash
python -m geochallenge clues-to-countries --fact street_word=jalan --fact phone=+62
```

`street_word=jalan` covers {BN, ID, MY, SG} and `phone=+62` covers {ID}, so
Indonesia comes first. A fact with no table is listed under `no_coverage`, one
that matches nothing under `matched_nothing`. The score is a sum of
log(N/|set|): a fact moves a country, it never filters one out.

## Reporting

End with one of:

- `CONFIRMED: <name> <lat>,<lon>` plus the record that passed (corridor FOUND
  with its accepted references, sites row `*` with `vf`, solve FOUND row,
  terrain verdict); without one the agent loop downgrades it to LEAD;
- `LEAD: <name> <lat>,<lon> +/- <radius> km` plus the best evidence and what
  is missing ("corridor partial, 9 sites unlisted after a rerun"; "verify pass
  on one reference, rivals unscored");
- `NONE` plus what you ruled out (only when no tool gave even a country cell).

Keep every claim traceable to a command result.
