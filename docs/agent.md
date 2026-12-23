# The agent, the first look and free sessions

## How a run goes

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
[AGENTS.md](../AGENTS.md) is the playbook for the brain and for external agents that drive
the CLI directly.

### The first look

With `--llm claude` (and always in `locate`) the run begins with a look: Sonnet, or the
model that `--look` names (in `locate` with another backend, its `--model`), sees the photo
(or up to 8 photos of the place) once and gives its best guess as coordinates, how near it
believes that is, and the other places it could be. That guess is the run's answer. Its
radius is the model's own made a quarter wider, which held the true place for 905 of 1,100 new
photos ([results](../README.md#results)). It is always a LEAD and stands until something
better replaces it:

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
  look gets a copy made the same way, up to 2576 px, of each photo, a fixed question and
  your `--hint`. The brain's prompts also hold the hint, the file's path and the tools'
  results, among them what `exif` read (GPS position, time, camera). A `crop` of the photo,
  or up to three images under `DIR` named by a `look PATH...` step of the brain (a loop
  step, not the Street View `look` command; e.g. reference photos a tool downloaded), are
  re-encoded the same way under `DIR/brain_look/` and go with the next call only. Nothing
  outside `DIR` but the photos you gave can be attached, nor a crop of any other file. This
  covers what the loop attaches: OpenCode's own tools cannot be switched off, so a model
  that runs one anyway (it could read the original file) is flagged in the trace
  (`tools_used`) and on stderr.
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
