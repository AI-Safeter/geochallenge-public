# GeoChallenge

An OSINT photo-geolocation toolkit in one small Python package, designed to be
driven by a human **or an LLM agent** (its own tool loop, or an outside agent session
that runs the tools itself while the code judges its answer). It packages the
repetitive parts of a Bellingcat-style geolocation workflow into composable commands
that all speak JSON.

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
  same-place test (`verify`: frac50 >= 0.003 and frac90 > 0; 0 false accepts on 318
  labelled negative pairs, in-sample, 144/160 positives accepted; the calibration
  pairs are not shipped). The frac90 part
  rejects foliage-only matches, which reach frac50 0.01 with no near-certain match.
  Mountain-skyline search (`terrain-locate`, Crestline).
- **Street View**: `pano` (is there official coverage near a point), `streetview`
  (save a panorama's views to look at), `scan` (rank candidate 0.12-degree tiles by how
  much their official Street View looks like the photo) and `solve` (match the photo
  against the official panoramas of one tile; FOUND is the exact panorama).
- **Region hints**: StreetCLIP country ranking (each city point marked with whether
  official Street View exists there). Hints, never answers.
- **Data providers**: Wikimedia Commons, Wikidata, OpenStreetMap (Overpass, Nominatim,
  and Photon for typo-tolerant search of OCR-read names), Wikipedia, Panoramax, Camptocamp.
- **Shadow solver**: NOAA solar position plus observed shadow direction/length gives
  candidate latitude bands (ShadowFinder-style).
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
tile, `sites` 5-17 min, `solve` about 10 min, `corridor` 10-12 min), so a second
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
| `terrain-locate IMAGE --bbox S,W,N,E` | mountain-skyline locator (Crestline over a FOV ladder, ~20 min; a box over 1200 km2 is refused) |
| `scan IMAGE [--cell LAT,LON ...] [--area S,W,N,E] [--out DIR]` | rank candidate 0.12-degree tiles (`--cell`: at most 8 tile centres; `--area`: every tile of a small territory or island group with official coverage, a box of at most 400 tiles; tiles without coverage are skipped with one lookup each, 16 covered tiles are scanned a run and `area.more` lists ready lines for the rest) by the one official Street View frame of each that looks most like the photo, VPR only, no matcher (~10-30 s a tile); names `best_bbox` and each tile's `top_pano`. A ranking of look-alikes, never a confirmation; compare tops within one scan only |
| `solve IMAGE --bbox S,W,N,E --out DIR` | match the photo against the official Street View of one tile (<= 0.12 deg, about 10 min): coverage (point by point where the coverage index lists nothing), coarse VPR, a fine VPR round, RoMa dense matching, verdict FOUND / LEAD / NONE with a one-line `reading` of what it rests on. FOUND (the exact panorama) needs a sharp top match (frac50 >= 0.003), a second panorama within 80 m that passes too, and a top 10x every row beyond 300 m. A match is only a LEAD while a look-alike spot in the tile went unscored, unless it is so strong (0.05) that the run stops by itself. Time-boxed: a run cut short says `partial`, and its NONE rules nothing out |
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
   FOV; otherwise LEAD with coordinates copied from a tool result and an
   uncertainty radius (a wide region LEAD beats NONE), or NONE. A partial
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
geochal agent q.png --out out/agent --llm claude            # headless Claude Code, default haiku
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
rough costs: solve ~600 s per tile, corridor 600-1200 s, sites 300-1000 s), a slow
tool is refused when less than its usual cost + 60 s is left, and the last 60 s are kept
for the final answer. An OpenCode free-usage limit that lifts within 15 min is
waited out (other models of a rotation are tried first); a longer one, or a Claude
plan limit (`--llm claude` never waits), ends the run with `final.json`
`invalid: "quota"` and `retry_after_s` (the verdict still follows the record rules). `prelude_final` is
the answer of the prelude's tools alone. The loop also gates
`solve`: one tile at most 0.12 degrees on a side, and a second box only when a text clue with coordinates (a RIS name, a sites
entry, a named place) or one of the latest scan's two best tiles lies within 20 km of
it.

Keys are read from the environment only. What the brain sees proposes hypotheses
and tool inputs (a sign's towns for `corridor`, a skyline for `terrain-locate`);
it never confirms a place, and coordinates always come from a tool record.
AGENTS.md in this directory is the playbook for the brain and for external agents
that drive the CLI directly.

### Vision mode (default) and `--text-only`

- **What is sent**: pixels only. `DIR/brain_view.jpg` is the photo turned upright,
  downscaled to 1600 px on the long side and re-encoded from its pixels, so no
  EXIF/GPS, comment, XMP or ICC block is attached; it goes with every brain call. A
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

Development set: 20 official Google Street View frames, one per country, from a public
GeoGuessr-locations dataset (the `frengor` set above, not `--set dev`). Each run was a
free session (`geochal session`) with a Claude Haiku brain, not a `bench run` of
`agent`. The tools were tuned on these same photos, so these are development numbers,
not a held-out score.

- **First pass**, one run per photo (20 runs): within 1 km 4, within 25 km 7, within
  100 km 9, within 200 km 13, within 750 km 15; CONFIRMED 2; median 130 km.
- **All 51 runs** (reruns targeted the failed photos, and the tools changed between
  runs): within 1 km 9, within 25 km 17, within 100 km 29, within 200 km 35; median
  56 km.
- **Best run per photo** (best of 1-6 runs): within 1 km 9 of 20 (7 of them CONFIRMED
  to the exact panorama, 0-4 m off), within 25 km 10, within 100 km 15, within
  200 km 18.
- Every CONFIRMED across all 51 runs was within 4 m of the true spot: no false
  CONFIRMED on this set.
- A random 40-photo set from OSV-5M (not Street View) caps at region level.

Where it is weak:

- **Choosing the tile.** When the brain picks the right ~13 km tile with official
  coverage, `solve` finds the exact panorama. Choosing that tile inside the right
  country is the bottleneck: the `scan` look-alike ranking is near chance on generic
  rural scenes.
- **Run-to-run spread.** Single runs vary a lot: the same photo has ended 0 m and
  ~9,000 km off in different runs.
- **Scope.** Only official Street View frames are measured.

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
  promote a guess, and coordinates always come from a tool record. Rankings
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
