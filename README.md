# GeoChallenge

An OSINT photo-geolocation toolkit in one small Python package. Give it a photo and it
works by itself:

```bash
geochal locate photo.jpg --quick    # a model looks at the photo: an answer in about 10 s
geochal locate photo.jpg            # the same look, then the tools try to pin the exact spot
```

Underneath, it packages the repetitive parts of a Bellingcat-style geolocation workflow
into composable commands that all speak JSON, for a human **or an LLM agent** to drive
(its own tool loop, or an outside agent session that runs the tools itself while the code
judges its answer).

## Why

Geolocating a photo is usually: extract clues → query open data → narrow candidates →
verify with street-level imagery. Most of that is scriptable; only the final visual
verification needs eyes. GeoChallenge automates the middle and keeps every result
machine-readable, so an agent can reason over it and a human can double-check it.

## What's inside

- **Clue extractors**: EXIF/GPS/FOV reader, OCR (RapidOCR, with script, language and
  licence-plate boxes), crop/zoom, clue tables (phone prefixes, plates, domains,
  languages, street words) that turn text into country scores, and a search over
  ~5,400 GeoGuessr tips (`clue-search` for features you see, `country-tips` for what
  singles out each candidate country).
- **Search**: reverse image search (Yandex via a headless browser; Google via the
  Cloud Vision Web Detection API) with place-name extraction; `sites` (names -> Commons reference photos -> ranked and verified);
  `corridor` (a place named on a sign -> every OSM feature of a kind around it ->
  reference photos -> ranked and verified).
- **Matching**: MegaLoc place recognition, RoMa dense matching and a calibrated
  same-place test. `frac50` and `frac90` are the shares of the photo matched with a certainty
  above 0.5 and 0.9; `verify` accepts frac50 >= 0.003 and frac90 > 0 (0 false accepts on 318
  labelled negative pairs, in-sample, 144/160 positives accepted; the calibration pairs are
  not shipped). The frac90 part rejects foliage-only matches, which reach frac50 0.01 with no
  near-certain match.
  Two photos of one type of bus, train or plane can match on the vehicle, wherever they were
  taken. A model therefore labels the parts of both pictures, and a match whose surest points
  lie mostly on a vehicle is refused. In a blind test this refused all 53 photo pairs of one
  type at two places that matched (of 319), and none of 78 right pairs (one street spot in
  Street View at two dates). A photo and its own uncropped copy pass (added after that test).
  Known limits: the model has no label for trains, so a wrong match on a train can still
  pass; a right match is lost when the vehicle is the place (a museum ship), in 8 of 33
  cropped copies of vehicle photos, and perhaps when one type stands in both photos of a
  station (not tested). If the labels cannot be computed, the match stands. `solve`, `scan`
  and `match` have no such check.
  Mountain-skyline search (`terrain-locate`, Crestline).
- **Street View**: `pano` (is there official coverage near a point), `streetview`
  (save a panorama's views to look at), `scan` (rank candidate 0.12-degree tiles by how
  much their official Street View looks like the photo) and `solve` (match the photo
  against the official panoramas of one tile; FOUND is the panorama at the place or a
  neighbour of it).
- **Region hints**: StreetCLIP country ranking (each city point marked with whether
  official Street View exists there). Hints, never answers.
- **Data providers**: Wikimedia Commons, Wikidata, OpenStreetMap (Overpass, Nominatim,
  and Photon for typo-tolerant search of OCR-read names), Wikipedia, Panoramax, Camptocamp.
- **Shadow solver**: NOAA solar position plus observed shadow direction/length gives
  candidate latitude bands (ShadowFinder-style).
- **`locate`**: photo in, place out, nobody driving. A vision model says where the photo
  was taken; then the agent and its tools try to pin the exact spot
  ([the first look](#the-first-look)).
- **Agent**: an LLM loop over all of the above that sees the photo (`--text-only` to opt
  out), and a free session mode where an outside agent runs the tools itself; in both
  the verdict is enforced in code.
- **Benchmark harness**: frozen query sets, runs and distance-band scoring
  (`python -m geochallenge.bench`).

## Install

Linux or WSL2, Python 3.10-3.12. Everything (environments, model weights, caches)
stays inside the repository under `.cache/`.

```bash
bash setup.sh                 # main environment + unit tests (~6 GB with torch)
bash setup.sh --all --models  # + OCR, country, terrain environments, weights (~12 GB more)
source .cache/env.sh          # then: geochal --help
python tools/build_clue_tables.py guidebook image_clue   # optional: the GeoGuessr tips
```

On WSL with the repository on a Windows drive (`/mnt/c`, `/mnt/d`), Python reads its
libraries through a slow file bridge: importing torch and transformers took 26-83 s
there and about 3 s from the Linux disk, on every tool that loads a model. Build the
environments on the Linux disk instead; `.cache/` keeps links to them, and the weights
and caches stay in the repository:

```bash
GEOCHAL_VENV_HOME=~/geochallenge-venvs bash setup.sh --all --models
```

The two tip tables behind `clue-search` and `country-tips` are not shipped (their
texts quote GeoGuessr guide sites; see `data/clues/SOURCES.md`); without them both
commands return a note instead of tips.

The matcher wants an NVIDIA GPU with 8 GB or more (one verify pair peaks at about
7.9 GB on an RTX 4060); it falls back to CPU, much slower. `pip install -e .` alone
installs no dependencies. No API key is needed for the default sources; the tools
call public web services, so read [Responsible use](#responsible-use).

### Sharing one GPU between runs

Several runs (two `agent` runs, or an agent and a manual `corridor`) can share one GPU.
Each GPU user takes a file lock (`flock` on `.cache/locks/gpu<N>.lock`, one file per
GPU) before its first CUDA call, checks free memory while it holds the lock, and keeps
the lock while its models sit in VRAM. The matcher worker and Crestline lock the GPU
for themselves. StreetCLIP (`country`) shares it with other small models, never with
the matcher. A run that cannot get the lock in time runs on the CPU. While it waits it
prints a `[gpu] ...` line on stderr. The kernel frees the lock when its holder exits,
crashes or is killed, so no lock goes stale and nothing needs cleaning up. A matcher
session lasts as long as its command (`scan` 10-30 s a
tile, `sites` 5-17 min, `solve` 3-18 min, `corridor` 10-20 min), so a second
matcher command that starts in the middle waits `GEOCHAL_GPU_LOCK_WAIT`, then does all
its matching on the CPU. `scan` (1080 s) and `solve` (1050 s) keep to a deadline and
then report a partial result rather than nothing.

| variable | default | effect |
|---|---|---|
| `GEOCHAL_GPU_LOCK_WAIT` | `540` | seconds the matcher or Crestline waits for the lock before it uses the CPU (capped at 600) |
| `GEOCHAL_GPU_LOCK_WAIT_SMALL` | `20` | the same for StreetCLIP, which runs in seconds on the CPU (capped at 300) |
| `GEOCHAL_GPU_LOCK_DIR` | `.cache/locks` | lock directory. Locks only exclude each other within one directory, so point every checkout or cache root (`GEOCHALLENGE_CACHE`) that shares a GPU at the same directory |
| `GEOCHAL_GPU_LOCK` | on | `0` turns the lock off; each run then relies on the memory check alone |
| `GEOCHAL_GPU_MIN_FREE_GB` | `8` | free memory the matcher needs on a GPU, checked under the lock. Set it to `6` on an 8 GB card |
| `GEOCHAL_AUX_GPU` | unset | `CUDA_VISIBLE_DEVICES` for Crestline (a spare GPU on a shared server); its lock follows that GPU |

Lock files are named after the `CUDA_VISIBLE_DEVICES` entry (or the device index
when that variable is unset). Runs that share a GPU must therefore name it the same
way, either all by index or all by UUID.

## Quick start

```bash
git clone https://github.com/AI-Safeter/geochallenge-public && cd geochallenge-public
python3 -m venv .venv && . .venv/bin/activate   # Debian, Ubuntu: apt install python3-venv
pip install -e ".[images]"          # one small library (Pillow): all that --quick needs
geochal locate photo.jpg --quick
```

`locate` prints a place, coordinates, a radius, the other places it could be and the clues
seen. It needs [Claude Code](https://claude.com/claude-code) installed and signed in: Claude
Sonnet runs on your own Claude plan (a look costs $0.01-0.03 at API prices).
`--llm chat --model MODEL --base-url URL` uses any OpenAI-compatible vision model instead,
`--llm opencode` a free one. Without `--quick` the run takes up to `--max-seconds` (1200) and
needs the [installed tools](#install).

The answer is a **LEAD**, the best place known, with a radius that says how sure it is;
**CONFIRMED** means that a tool matched the exact place.

The photo's pixels go to the model's provider
([what is sent](#vision-mode-default-and---text-only)). A full run also sends it the file's
path and what the tools read, among it the GPS position, time and camera model stored in the
file, and uploads the photo, without those, to Yandex's image search and, if you set it up,
Google's ([responsible use](#responsible-use)). The tools ask public services (OpenStreetMap,
Wikimedia, Google Street View) about the places they test, which can include the photo's own
GPS position, and OpenStreetMap for the address of an answer without a name.

The tools work on their own too:

```bash
geochal geocode-name "Dam, Amsterdam"                   # place/address -> coordinates
geochal osm --lat 52.3731 --lon 4.8926 --radius 200 --tag amenity=parking
geochal commons --lat 52.3731 --lon 4.8926 --radius 400 --limit 5
geochal street --lat 52.3731 --lon 4.8926 --radius 300 --limit 5
geochal pano --lat 52.3731 --lon 4.8926 --radius 200    # official Street View nearby?
geochal shadow --date 2024-06-21 --time 14:00 --utc-offset 2 --bearing 0 --ratio 0.55
```

## Commands

| command | purpose |
|---|---|
| `locate IMAGE [--quick] [--out DIR]` | where was this photo taken? A model looks, then the agent and its tools refine; `--quick` stops after the look |
| `exif IMAGE` | EXIF / GPS / FOV metadata |
| `ocr IMAGE` | text, script, language and plate boxes (RapidOCR) |
| `crop IMAGE --box x0,y0,x1,y1 --scale 4 --output OUT` | zoom into a region |
| `osm --lat --lon --radius --tag K=V [--named-only]` | OSM features around a point (bearing, distance, endpoint) |
| `street --lat --lon [--radius]` | open street-level imagery (Panoramax) |
| `commons --lat --lon [--radius]` | geotagged Commons photos near a point (distance, bearing) |
| `shadow --date --time --utc-offset --bearing --ratio` | latitude-band estimate from a shadow |
| `reverse --lat --lon` | reverse geocode a point (Nominatim/OSM) |
| `wikipedia --lat --lon` | Wikipedia articles near a point (bearing, summary) |
| `pano --lat --lon [--radius 50]` | the nearest official Street View panorama within the radius (user photospheres are not counted); none is an answer (`found: false`), not an error |
| `streetview --lat --lon \| --panoid ID --out DIR [--yaw 0,90,180,270]` | save the official panorama's views at a point (or a `scan` `top_pano` / `solve` row) to compare with the photo by eye: a look, never evidence |
| `look --lat --lon --yaw Y[,Y...] --out PREFIX` | download Street View views at compass headings (nearest panorama of any kind) |
| `match QUERY IMG...` | scored visual match (MegaLoc VPR + RoMa dense, LoFTR/SIFT fallback) |
| `vpr QUERY IMAGES...` | rank images by MegaLoc place-recognition similarity |
| `verify QUERY REF [--ref-lat --ref-lon]` | structure-aware same-place verification (`match`, `vpr` and `verify` also take Wikimedia Commons image URLs) |
| `render-skyline IMAGE --at LAT,LON --heading H --fov F` | draw the DEM silhouette over a photo |
| `peaks [IMAGE] --lat LAT --lon LON --heading H --fov F` | named OSM peaks on the horizon |
| `refsheet IMAGE [REF...] --out SHEET.jpg [--labels "a\|b"] [--from OUT/sites]` | contact sheet image: the query (tile Q) next to up to 8 numbered, labelled, letterboxed references; `--from` takes the top references of a saved `sites`/`corridor` result (site, frac50, vf) or an image folder; prints the label table |
| `footprints --at LAT,LON [--radius 400] --out MAP.png` (or `--bbox S,W,N,E`) | our own drawing of OSM data from one cached Overpass query, at most 1.5 km a side: buildings shaded by `building:levels` with house numbers and names, roads by class with names, railways, water, parks; north arrow, scale bar, lat/lon ticks, `B1..` markers that match a table of the tallest/notable buildings (house number, street, levels, centroid). No map tiles are fetched |
| `terrain-locate IMAGE --bbox S,W,N,E` | mountain-skyline locator (Crestline over a FOV ladder, 3-8 min; a box over 1200 km2 is refused) |
| `scan IMAGE [--cell LAT,LON ...] [--area S,W,N,E] [--out DIR]` | rank candidate 0.12-degree tiles (`--cell`: at most 8 tile centres; `--area`: every tile of a small territory or island group with official coverage, a box of at most 400 tiles; tiles without coverage are skipped with one lookup each, 16 covered tiles are scanned a run and `area.more` lists ready lines for the rest) by the one official Street View frame of each that looks most like the photo, VPR only, no matcher (~10-30 s a tile); names `best_bbox` and each tile's `top_pano`. A ranking of look-alikes, never a confirmation; compare tops within one scan only |
| `solve IMAGE --bbox S,W,N,E --out DIR` (or `--near LAT,LON`: the tile around a point, searched the more thoroughly the nearer to it) | match the photo against the official Street View of one tile (<= 0.12 deg, 3-18 min): coverage (point by point where the coverage index lists nothing), coarse VPR, a fine VPR round, RoMa dense matching, verdict FOUND / LEAD / NONE with a one-line `reading` of what it rests on. FOUND (the panorama at the place or a neighbour of it) needs a sharp top match (frac50 >= 0.01), a second panorama within 80 m that passes `verify`'s bar (0.003), and a top 10x every row beyond 300 m. A match is only a LEAD while a look-alike spot in the tile went unscored, unless it is so strong (0.05) that the run stops by itself. Time-boxed: a run cut short says `partial`, and its NONE rules nothing out |
| `coverage --bbox S,W,N,E` | fraction of Street View panos covered by the candidate set |
| `plate PLATE` / `word-hint TEXT` | small plate-format / vocabulary country tables |
| `ris IMAGE [--page PAGE] [--match]` | reverse image search: per-row titles/domains, recurring names, geocoded top names; `--match` (minutes of matcher time, so not in the agent prelude; for a landmark the titles name) downloads the top 12 similar-image rows, ranks them with the matcher, runs verify_pair on the best 4 and geocodes the page text and URL slug of same_place rows: a lead, never a confirmation |
| `lens IMAGE --out DIR [--wait N]` | Google reverse image search: Vision API with `GOOGLE_VISION_API_KEY`; without it, Lens in your own Chrome through undetected-chromedriver (WSL, `setup.sh --lens-uc`; rows plus Google's page text), or with `--wait N` Lens in your Chrome for you to solve a captcha (`setup.sh --lens-chrome`), else status `unavailable` (nothing sent) |
| `wise IMAGE --out DIR [--top N]` | keyless visual search over ~50 M Wikimedia Commons photos (WISE, Oxford VGG demo on Wikimedia Cloud, index ~2023): similar photos, their categories, geotag clusters within 300 m, place names; unverified hints that `sites` also reads. Manual use only: it is not offered to the agent's brain (its top cluster had a median error of 2563 km on 64 street photos) |
| `sites IMAGE --out DIR` | RIS place names -> geocode -> Commons photos -> ranked site table (verify_pair); 5-17 min, so run it when a ris/lens page title names a place |
| `corridor IMAGE --clue "SIGN TEXT" [--kind K=V] [--country CC] --out DIR` | a sign names a place: OSM features of a kind around it (railway stops: those on the OSM lines through the sign towns first, then the rest of the area) -> Commons photos -> MegaLoc rank -> verify_pair (sign towns: GeoNames, OSM towns, one-letter slips, then Photon inside `--country`, flagged `fuzzy`) |
| `refphotos --lat --lon` | reference photos with camera position (Commons, Camptocamp) |
| `photospheres [IMAGE] --lat --lon [--radius-m 500]` | Google Maps user photospheres near a point; with IMAGE, 40 of them (nearest first, half kept for those beyond 100 m) ranked against the photo and the best 3 verified (a pass is a lead at that sphere) |
| `clues-to-countries --fact K=V ...` | facts read in the photo (script, language, phone, domain, plate, street word, ...) -> additive country scores |
| `clue-search "FEATURE" ["FEATURE" ...]` | one search per visual feature (road lines, bollards, poles, soil) over the GeoGuessr tips; `countries` ranks the countries they name, summed over the features (hints only) |
| `country-tips CC [CC ...]` | the GeoGuessr tips that single out each candidate country (ISO codes), to check the photo against |
| `geocode-name "PLACE"` | coordinates for a place name (Nominatim, then Wikidata, then typo-tolerant Photon; a hit with `fuzzy: true` is a differently spelled name, a lead) |
| `country IMAGE` | StreetCLIP zero-shot country/city estimate (hint only). Each row with a city point says whether official Street View exists within 3 km of it (`street_view`); `covered` lists the next covered countries of its top 30, and `scan` is a ready command over up to four covered city points in rank order. It also turns a photo stored upside down or sideways upright for every later tool |
| `agent IMAGE --out DIR` | LLM-driven tool-calling loop over the toolkit (trace + verdict) |
| `session start IMAGE --out OUT` / `run OUT -- TOOL ARGS` / `wait OUT` / `final OUT --claim JSON` | free session mode: an outside agent runs the tools itself, the code judges its final claim (see [Free agent sessions](#free-agent-sessions)) |

Add `--json` (globally or per command) to force JSON output; JSON is compact by
default and `--pretty` indents it.

## Agent workflow

1. **read the photo**: the prelude (`exif`, `country`, `ocr`, `ris` without
   `--match` but verifying at most 3 Commons files among its top 10 rows, `lens` with a Google
   key or the Lens Chrome) runs first, in `agent` and in
   `session start`; run `sites` yourself when a ris/lens page title names a place.
2. **narrow**: `geocode-name` (a street with a house number read in the photo:
   `geocode-name "STREET NUMBER, TOWN"`), `reverse`, `wikipedia`, `commons`, `osm`,
   `plate`/`word-hint`, `clues-to-countries` for text read, `clue-search` and
   `country-tips` for what you see; a sign that names a place -> `corridor`.
3. **verify**: `match`/`vpr` for image similarity, `verify` for a same-place
   test of one reference (a lead); for a Street View frame, `pano` to check
   coverage, `scan` to rank candidate tiles (the country's covered city points,
   geocoded names), then `solve` on the best tile (<= 0.12 deg);
   `terrain-locate` when only a mountain skyline is available.
4. **report**: CONFIRMED only from a machine-checkable record: >= 2 accepted
   references of one site with no unscored rival (a `corridor` FOUND or a
   `sites` row marked `*`), a solve FOUND row, or CONFIRMED-TERRAIN with a known
   FOV; otherwise LEAD, the first look's answer or coordinates copied from a tool
   result, with an uncertainty radius (a wide region LEAD beats NONE), or NONE. A partial
   `corridor` LEAD is rerun with a new `--out`.

## LLM-driven agent

`geochal agent IMAGE --out DIR` runs a tool-calling loop where an LLM looks at the
photo, picks the next command from the registry in `geochallenge/agent/registry.py`,
reads the text result and logs every step to `DIR/trace.jsonl`. It finally writes
`DIR/final.json` and `DIR/REPORT.md` with a CONFIRMED / LEAD / NONE verdict.
The brain is the local OpenCode CLI by default (model `opencode/muse-ember-1.1-free`);
`--model` accepts a rotation:

```bash
geochal agent q.png --out out/agent
geochal agent q.png --out out/agent --model opencode/muse-ember-1.1-free,OTHER_VISION_MODEL
geochal agent q.png --out out/agent --text-only --model opencode/seaglass-alpha-free,opencode/flint-40b-free
geochal agent q.png --out out/agent --llm claude            # headless Claude Code: Sonnet, after a first look
geochal agent q.png --out out/agent --llm session           # an interactive session answers each turn
geochal agent q.png --out out/agent --llm chat --model gpt-4o-mini \
    --base-url https://api.openai.com/v1 --key-env OPENAI_API_KEY
geochal agent q.png --out out/agent --text-only --llm anthropic --model claude-...
geochal agent q.png --out out/agent --text-only --llm 'command:my-llm --json'
```

`--llm claude` runs `claude -p` on your own Claude plan with no tools, no MCP servers,
no settings, no saved session, auto-memory off and in its own empty git repository
under the cache, so this project's memory and instructions never reach it; images go
as base64 blocks and each call's cost is recorded. `--llm session` hands each turn to
an interactive agent session by files: the loop writes
`DIR/session/turn_NNN.prompt.txt` and waits for `turn_NNN.reply.txt` (a read-only
session may instead answer `TURN NNN REPLY: {...}` in its transcript, listed in
`DIR/session/transcripts.txt`); the loop still runs every command and judges the
answer.

Time and quota: with `--max-seconds` every prompt carries a TIME line (time left,
rough costs: solve 200-1050 s per tile, corridor 600-1200 s, sites 300-1000 s,
photospheres 120-300 s, terrain-locate 160-500 s), a slow tool is refused when less than
its usual cost + 60 s is left, and the last 60 s are kept for the final answer. An
OpenCode free-usage limit that lifts within 15 min is waited out (other models of a
rotation are tried first); a longer one, or a Claude plan limit (`--llm claude` never
waits), ends the run with `final.json` `invalid: "quota"` and `retry_after_s` (the verdict
still follows the record rules). `prelude_final` is the answer of the prelude's tools
alone. The loop also gates `solve`: one tile at most 0.12 degrees on a side, and a second
box only when a text clue with coordinates (a RIS name, a sites entry, a named place) or
one of a scan's two best tiles lies within 20 km of it.

Keys are read from the environment only. What the brain sees proposes hypotheses
and tool inputs (a sign's towns for `corridor`, a skyline for `terrain-locate`);
it never confirms a place, and the coordinates it may claim come from a tool record.
AGENTS.md in this directory is the playbook for the brain and for external agents
that drive the CLI directly.

### The first look

With `--llm claude` (and always in `locate`) the run begins with a look: Sonnet, or the
model that `--look` names (in `locate` with another backend, its `--model`), sees the photo
once and gives its best guess as coordinates, how near it believes that is, and the other
places it could be. That guess is the run's answer.
Its radius is the model's own made a quarter wider, which held the true place for 317 of 400
new photos ([results](#results)). It is always a LEAD and stands until something better
replaces it:

- a CONFIRMED record, or the photo's own GPS position (`exif`), always does;
- a site-level lead (`corridor`, `verify`, `photospheres`, a matched `ris` row, a `solve` with a
  strong match whose look-alikes are not ruled out) does within 200 km, or the look's radius if
  wider, of its answer or of a place it gave at least 10%;
- the brain's own claim does inside the look's radius, at a point a tool gave; the radius
  stays, as nothing checked the claim. A country city or a scanned tile is no such point.

When that radius is 60 km or less, the run searches the Street View around the answer by
itself before the brain's first step (`solve --near`, 3-18 min, only with a GPU); a FOUND
ends the run there.

`DIR/estimate.json` and `final.json` (`estimate`) keep the look, so a benchmark can compare
it with the final answer. In `agent`, `--look none` switches it off, and other backends take
none unless `--look` names a model; `locate` always looks.

### Vision mode (default) and `--text-only`

- **What is sent**: of an image, its pixels only. `DIR/brain_view.jpg` is the photo turned
  upright, downscaled to 1600 px on the long side and re-encoded from its pixels, so no
  EXIF/GPS, comment, XMP or ICC block is attached; it goes with every brain call. The first
  look gets a copy made the same way, up to 2576 px, and nothing but a fixed question. The
  brain's prompts also hold the file's path and the tools' results, among them what `exif`
  read (GPS position, time, camera). A
  `crop` of the photo, or up to three images under `DIR` named by a `look PATH...`
  step of the brain (a loop step, not the Street View `look` command; e.g. reference
  photos a tool downloaded), are re-encoded the same way under
  `DIR/brain_look/` and go with the next call only. Nothing outside `DIR` but the
  photo itself can be attached, nor a crop of any other file. This covers what the
  loop attaches: OpenCode's own tools cannot be switched off, so a model that runs one
  anyway (it could read the original file) is flagged in the trace (`tools_used`) and
  on stderr.
- **To whom**: the model provider behind OpenCode, Anthropic with `--llm claude`, the
  `--llm chat` endpoint, or whatever model runs the `--llm session` session (it opens
  the listed files itself). The `anthropic` and `command:` backends cannot attach
  images and need `--text-only`.
- **Models**: a `--model` rotation for a seeing brain must list vision-capable models
  only; capability is not detected. A free-limit/429 answer moves to the next model.
- **Visual inventory**: before any tool runs, a seeing brain fills a fixed slot list
  (text with script/language/grade, driving side, plate, furniture, scene, sun, written
  town names, top 3 countries) into `DIR/inventory.json`; after the prelude its facts go
  to `clues-to-countries`, `plate` and `geocode-name` at no step cost, and a name read in
  the photo that geocodes cleanly is a `named_place` LEAD (25 km when OCR read it too,
  100 km otherwise). `--no-inventory` skips it.
- **Benchmarks**: a seeing brain reads signs, plates and scenery itself, so vision runs
  measure the brain as much as the tools. Compare runs within one mode; `final.json`
  records `vision`, the attached `brain_view`, the `inventory` and `prelude_final` (the
  answer of the prelude alone, before the brain and anything derived from it). `--text-only` keeps the old brain:
  no attachment, and every fact comes from a tool output.

## Free agent sessions

`geochal session` turns the loop inside out: an outside agent with a shell runs the
tools itself (we use Claude Code subagents on Haiku with only Bash and Read, and
AGENTS.md as their playbook), while the code keeps the log and judges the final
claim.

```bash
geochal session start q.png --out out/s1             # the prelude, logged; prints its results
geochal session run out/s1 -- geocode-name "PLACE"    # one registered tool, logged as evidence
geochal session run out/s1 -- scan IMAGE --cell LAT,LON --cell LAT,LON --out OUT/scan
geochal session wait out/s1                           # a tool the shell moved to the background
geochal session final out/s1 --claim '{"verdict": "LEAD", "location": {"name": "PLACE", "lat": LAT, "lon": LON}, "radius_km": 25, "missing": "what is still needed"}'
```

- **start** runs the agent's prelude through the log and prints the results; a photo
  stored turned gets an upright copy, `OUT/query_upright.jpg`, to look at.
- **run** accepts the tools the agent's brain may call, with `IMAGE` and `OUT` as
  placeholders, and keeps each full result in `OUT/session/log.jsonl` (the printout is
  cut at 6,000 characters, short fields such as `solve`'s verdict first). `TOOL --help`
  returns the tool's own help. A tool may run 1200 s (`--tool-timeout`). Commands run
  outside `session run` (a crop, a look at an image) are fine for looking but are
  never evidence.
- **wait** blocks up to 170 s and says `done` (with the result), `running` (call
  again), `lost` (the tool's process died unlogged) or `idle`: shells such as Claude
  Code move a long call (a `scan`, a `solve`) to the background after a few minutes.
- **final** replays the log through the loop's evidence rules and writes
  `OUT/final.json`. CONFIRMED needs a confirming record from a run on the query photo:
  a `solve` FOUND, a `corridor` FOUND, a `sites` row marked `*` or a `terrain-locate`
  CONFIRMED-TERRAIN (two such records more than 5 km apart confirm nothing); anything
  else becomes a LEAD. A LEAD keeps only coordinates copied from a tool result in this
  run (a geocode hit, a `country` city, a sites, corridor or solve row, a scan
  `top_pano`); a claim within 50 km of such a point takes that point's
  coordinates, typed or echoed ones (`reverse`, `osm`, `verify` given `--lat`) are
  dropped, and a claim near no tool point falls back to the best record or region cell.

Unlike `agent`, a session has no step budget, time line or `solve` gate: the agent
chooses, the code only rules on the claim.

## Benchmark harness

`python -m geochallenge.bench` builds frozen query sets, runs the agent on them and
scores the runs. The sets and runs stay local: nothing is committed or re-hosted.

```bash
python -m geochallenge.bench build osv5m        # OpenStreetView-5M test, 40 images (CC BY-SA 4.0)
python -m geochallenge.bench build frengor      # fren-gor/geoguessr-locations, 20 (Google SV: local only)
python -m geochallenge.bench check osv5m        # leak check against the answers (examiner side, counts only)
python -m geochallenge.bench run --set osv5m --name R1 --llm claude --model haiku --dry-run
python -m geochallenge.bench run --set osv5m --name R1 --llm claude --model haiku
python -m geochallenge.bench score --set osv5m --name R1 [--baseline R0]
```

A `--llm claude` run begins with Sonnet's [first look](#the-first-look), whatever model
drives the tools; the plan, the manifest and the report name it. `--agent-args "--look none"`
measures the brain and the tools without it.

- **Sets**: `.cache/benchsets/<set>/images/sNN.jpg` (re-encoded from pixels, no
  metadata, opaque names) and `index.json` (ids only). The answers, with source ids and
  attribution, sit in `.cache/bench_truth/<set>/truth.json` for the scorer only. A build
  is seeded (20261210) and checks the query folder for coordinates, source ids and
  metadata; a set that fails that check is removed with its answers. Raw downloads are
  deleted when the build ends, whatever the outcome (`--keep-raw` keeps them). `dev` is
  `runs/bench/sNN.jpg` with `runs/bench_truth/truth.json`.
- **run**: one image at a time into `runs/benchrun/<run>/<sid>/` (`query_<sha256>.jpg`,
  named by content so a tool's default output folder never mixes two images; `agent/`,
  `final.json`, `agent.log`, `timing.txt`), with the agent cache in
  `.cache/benchcache/<run>` (its `overpass/` links to the machine's `.cache/overpass`, so
  server bans, back-offs and daily counts carry over) and a `manifest.json` (commit, dirty
  flag, arguments, sessions). Defaults: `--max-seconds 1500 --max-steps 12` (the prelude
  tools count as steps) and an outer timeout 300 s longer that ends the agent's whole
  process group. The runner is resumable (done images are skipped; an unfinished attempt
  is moved to `attempt-N/`), stops on a quota-like brain failure or two brain failures in
  a row (exit 75), exits 1 when a selected image ends without a verdict, and refuses an
  `opencode` brain within 15 h of its last free-usage-limit error (`--quota-hours`,
  `--ignore-quota`). `--agent-args` must spell agent options in full (an abbreviation
  could slip past the options the harness sets). The plan warns when the agent's
  checkout lacks `.cache/venv_ocr` or `.cache/venv_geo` (a worktree run with `--root`).
  It never reads the answers.
- **score**: `report.md` and `summary.json` in the run folder (and what is printed) give
  distance **bands** only, never an image's km, GeoScore or log score (each inverts to
  the exact distance next to the agent's guess); the median and score means are rounded
  and withheld below 5 valid images with a point. The exact figures go to
  `.cache/bench_truth/<set>/scores/<run>/` (examiner only). Metrics: median km, accuracy
  within 0.1/1/25/200/750/2500 km, GeoScore (5000 e^(-d/1492.7)), a log score of our own,
  country accuracy (the guess point's Nominatim code against the answer's ISO label or
  the answer point's Nominatim code, so a territory's own ISO label matches the code
  Nominatim gives it, often its sovereign's; a guess
  with no country, e.g. at sea, is a miss; cached under `.cache/bench_truth/`), CONFIRMED
  correct (<= 1 km) and **false (> 1 km, must be 0**; its 1-5 km part is reported apart),
  how often a LEAD's radius holds the answer, NONE and timeouts, seconds, brain calls and
  cost. Runs where the brain used tools, was never called or failed, the agent left no
  verdict, or the query copy is not the set's image (a rebuilt set), are listed and kept
  out of the headline; a point-less answer is a miss at every distance. `--baseline` adds
  a paired comparison (discordant counts, exact sign test).

## Results

Scores are the average GeoGuessr score as a share of the top score, `exp(-km / 1492.7)`:
0.80 is an error of about 330 km on every photo.

### One command, beside plain Sonnet

`locate --quick` on 400 random photos that no version had seen, each answered once
(2026-12-22). Plain Sonnet is the same model without this package: the same photo and one
question ("Where was this photo taken? Give your best guess as coordinates"), no tools. The
pass mark, an average above 0.80 on each of the first three sources, was written down and
the code frozen before those 300 photos were drawn.

| 100 photos each | tool | plain Sonnet | difference (95% interval) | within 1 / 25 / 200 / 750 km: tool | plain Sonnet |
|---|---|---|---|---|---|
| GeoGuessr locations (a public set) | 0.909 | 0.914 | -0.005 (-0.015 to +0.003) | 6 / 37 / 83 / 96 | 7 / 36 / 85 / 96 |
| OpenStreetView-5M, its test photos | 0.834 | 0.827 | +0.007 (-0.005 to +0.022) | 5 / 28 / 66 / 88 | 4 / 23 / 66 / 86 |
| random Street View points of the world | 0.845 | 0.848 | -0.003 (-0.026 to +0.022) | 2 / 11 / 61 / 89 | 2 / 11 / 62 / 90 |
| Wikimedia Commons, outdoors, taken in December 2026 | 0.951 | 0.950 | +0.000 (-0.006 to +0.006) | 49 / 68 / 90 / 96 | 45 / 69 / 89 / 97 |
| all 400 | 0.884 | 0.885 | -0.000 (-0.007 to +0.007) | 62 / 144 / 300 / 369 | 58 / 139 / 302 / 369 |

- **On average the tool is worth plain Sonnet, no more.** It passes because the model is
  good; asking it for a radius, other places and clues as well neither helps nor hurts.
- What the look adds is its radius, which held the true place for 317 of the 400 (86, 82, 78
  and 71 of 100, in the table's order).
- An average over 100 photos is itself uncertain by 0.03 to 0.05 (OpenStreetView-5M: 0.78 to
  0.88).
- An earlier test on 300 other photos, with a longer question, scored 0.852 where plain
  Sonnet had 0.861. The question was changed after it, hence this second test.
- A model may have met the photos of a public set in its training. It cannot have met those
  taken this month, and no list existed of the Street View points, which were drawn here.

### The exact spot

`locate` searches for the exact panorama by itself only when the look is sure, a radius of
60 km or less: that was 27 of the 300 street photos above and 64 of the 100 Commons photos.
**How often the search then finds the place on new photos has not been measured.**

On development photos, on which the tools were tuned (73 official Street View frames, 29 of
them with a sure look), `solve --near` alone, with all its time, gave the following (2026-12-23;
16 of the 29 searches ran on slightly earlier versions; the later changes would not alter
their verdicts):

| the place is | photos | FOUND | LEAD | NONE |
|---|---|---|---|---|
| in the searched ~13 km tile | 18 | 11, at most 40 m off | 4, at most 41 m off | 3 |
| outside it | 11 | 0 | 1, 94 m off | 10 |

- **Beside plain Sonnet**, on the same 29 photos: its answer was within 100 m of the place for
  1 and within 1 km for 8. The point FOUND, or the look where nothing was, is for 12 and 13.
  The average score hardly shows this: 1 km costs 0.0007 of it.
- No FOUND was wrong. On 10 photos with a bus, coach or camper van in view, searched about
  4 km from their place, nothing was FOUND either; two ended as a LEAD without a sharp match,
  0.9 and 2.1 km off.
- **Photos of other cameras: no find yet.** The photos of the table are frames of Street View
  itself. On four OpenStreetView-5M photos with a sure look nothing was found: two had no
  official Street View in the tile, and for the other two the nearest panoramas compared, 120
  to 130 m from the place, did not match.
- In two of the three misses the place was not among the sampled panoramas; the third photo
  was taken ten years before the current panorama, and nothing matched there.
- These searches took 3 to 18 minutes, half of them under 7. A find whose look-alikes were not
  all compared in time stays a LEAD: `solve`'s own limit of 17.5 minutes stopped two searches
  (one of the four LEADs is one only for that reason), and the 20 minutes of a `locate` run
  leave less.

Before `locate` existed, free sessions (`geochal session`) with a Claude Haiku brain ran on
20 of these photos, one per country: on the first try 4 of 20 ended within 1 km, 7 within
25 km and 13 within 200 km; the best of up to 6 runs per photo was within 1 km for 9. All
CONFIRMED answers of the 51 runs were within 4 m of the place.

Where it is weak:

- **Choosing the tile.** When the look is not sure, choosing the right ~13 km tile inside the
  right country is the bottleneck: the `scan` look-alike ranking is near chance on generic
  rural scenes.
- **Photos taken away from the street.** `solve` and `scan` compare official Street View
  only; `photospheres` can check users' 360 photos near a lead.
- **Run-to-run spread.** Sessions vary a lot: the same photo has ended 0 m and ~9,000 km off
  in different runs.

## Mapping to the Bellingcat toolbox

| Bellingcat tool | GeoChallenge equivalent |
|---|---|
| `osm-search` / Overpass queries | `geochal osm` |
| `shadow-finder` | `geochal shadow` |
| Wikimedia / geosearch lookups | `geochal commons` |
| street-level verification | `geochal street` (Panoramax), `pano` / `streetview` / `scan` / `solve` (Street View), `verify` |

## Design notes

- Every command is non-interactive and returns one JSON document, so agents can
  chain commands without parsing prose.
- Images are referenced by path (the matcher commands also take Wikimedia Commons
  URLs, downloaded once; any other URL is an error); visual inspection is left to
  whatever viewer the caller has.
- Photos stored sideways (EXIF Orientation) are turned upright before any model sees
  them; `exif` reads the original file. A photo whose pixels are stored upside down or
  sideways (an inverted camera mount) is caught by `country`, which scores its four
  right-angle turns with StreetCLIP; the turn is recorded by content hash, so `ocr`,
  `ris`, `sites` and the matcher all read the upright view.
- A location is CONFIRMED only from a machine-checkable record; the agent cannot
  promote a guess, and its coordinates come from a tool record. The first look is the one
  model answer that keeps its own coordinates, always as a LEAD. Rankings
  (`scan`, `country`) give points a LEAD may copy, and pictures
  (`streetview`, `refsheet`, `footprints`, `render-skyline`) only propose places;
  neither ever confirms one.
- `scan` and `solve` keep to a deadline under the 1200 s tool limit: `scan` lists the
  tiles it did not reach, `solve` says `partial`, so a busy GPU gives a smaller answer,
  not a timeout.

## Roadmap

- The railway line walk for roads: highway `destination`/`ref` tags between the towns a
  road sign names.
- More reference sources for `corridor`: Panoramax, KartaView, Mapillary (token from env).
- A second location model (PLONK_YFCC, MIT), scored against StreetCLIP before it is used.
- A persistent matcher process shared by all tools of one agent run.

## Responsible use

Use it on public places and open data only. Do not use it to locate or track private
individuals, or on photos of people without their consent; a human should check every
result before acting on it. Some tools call web services without an official API
(reverse image search through a browser that stops at any captcha, Google Lens through
undetected-chromedriver, which hides the automation from Google's bot checks; Street
View coverage and panorama endpoints): you carry the terms-of-service risk of the
services you query; `country`, `pano`, `streetview`, `scan` and `solve` all ask the
Street View endpoints. `ris`, `lens` and `wise` upload the photo (re-encoded without
EXIF/GPS) to Yandex, Google or the WISE demo on Wikimedia Cloud; unless `--text-only`,
`agent` sends a pixels-only copy to the brain's model provider. In a free session the
outside agent opens the photo itself, so its model provider sees it. Two model weights
downloaded at run time are non-commercial (StreetCLIP: CC BY-NC; SegFormer-b0: NVIDIA
research licence).

OpenStreetMap queries (`osm`, `corridor`, `footprints`, `solve --landmark`'s roads, `peaks`)
go to public Overpass servers: by default overpass.kumi.systems, overpass.private.coffee
and maps.mail.ru. overpass-api.de, the main instance, is left out of that rotation (it
banned this project's address during development). Public servers limit each IP
(overpass-api.de: about 10,000 queries and under 1 GB a day, plus a slot system shown
on `/api/status`; see the
[usage policy](https://wiki.openstreetmap.org/wiki/Overpass_API#Public_Overpass_API_instances)
and [commons](https://dev.overpass-api.de/overpass-doc/en/preface/commons.html)); an IP
that keeps exceeding them is banned. The client sends one query at a time per server,
at least 2 s after the previous one to it ended, and caches answers for 24 h (a country's
town list, which `corridor` reads to resolve sign names, for 30 days; a failed, cut-short or
empty one is not asked for again within 15 minutes in one run). `corridor` sends one
query per town pair: the railway line walk and the area search ride together. It keeps
per-machine state in `.cache/overpass/servers.json`: a server that answers "banned" is
skipped for 7 days, one that refuses with HTTP 403, fails to connect twice in a row or
reports its database gone for 1 hour (a server marked down is still tried when no
other is left). A 429 / `rate_limited` reply rests that server until the slot time its `/api/status`
gives (else 15 s, doubling), and so does an overcrowded reply (503/504, dispatcher timeout);
the next query goes to another server. Queries are counted per server and UTC day, with
a warning on stderr past 2,000. Every skip is logged once on stderr; delete the file to
clear the marks. `GEOCHALLENGE_OVERPASS` (comma-separated interpreter URLs) replaces the
server list; for heavy use (many `corridor` runs) prefer a self-hosted or nearby
instance:

```bash
export GEOCHALLENGE_OVERPASS=http://localhost:12345/api/interpreter
```

Google results: set `GOOGLE_VISION_API_KEY` (Cloud Vision, 1000 images/month free;
read from the environment only). Without a key, on WSL `bash setup.sh --lens-uc` makes
`.cache/venv_lens_win`: `lens` (and the agent prelude) then open Google Lens in your
installed Windows Chrome through undetected-chromedriver, a visible window for ~20 s a
photo, and read the result titles and Google's page text (its AI overview included).
Plain automated Chrome met Google's captcha on our network at once; this route met it
after 15 uploads in 11 minutes, and on another day on the 8th (Dec 2026). It goes against
Google's terms of service, and Google may block it at any time: a captcha is reported and
left alone. A whole answer (30 rows or more) is kept in `.cache/lens_answers`, and that
photo is not uploaded again (`--wait N` asks again). Without either, Google answers automated uploads
with a captcha, so `lens` sends nothing unless you ask: on WSL run
`bash setup.sh --lens-chrome`, then
`lens IMAGE --out OUT/lens --wait 300` opens your installed Windows Chrome with its
own profile (`.cache/lens_profile`) and you solve the captcha in the window. With the
same bridge, `ris` uploads to Yandex through Chrome too. Nothing in this project
solves a captcha, and every photo is re-encoded without EXIF/GPS before it is uploaded.

## Licence

MIT for the code (see `LICENSE`). Bundled data, downloaded model weights and
the services the tools call keep their own terms: see `NOTICE`. Maps drawn by
`footprints` show OpenStreetMap data: (c) OpenStreetMap contributors, ODbL
(the attribution line is printed on every image).
