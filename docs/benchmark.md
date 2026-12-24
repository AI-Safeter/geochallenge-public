# The benchmark harness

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

A `--llm claude` run begins with Sonnet's [first look](agent.md#the-first-look), whatever model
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
  **Per source**: `summary.json` holds the same headline for each `source` named in the
  answers under `by_source`, with `n_run`, the images of that source that were run; an
  answer without a `source` counts as `unknown`. When the run has more than one source,
  the report adds one table, the whole set and then one row per source: images run and
  valid, median km, accuracy within each distance, GeoScore mean, country accuracy, how
  often a LEAD's radius holds the answer and false CONFIRMED, each figure with the number
  of images behind it (`n=`). Next to the runs, one source with 1 to 4 valid images with a
  point withholds the median and score means of every source (the whole set's mean less
  the other sources' would give its own), and no source names its images; the examiner
  copy has them all. A source is a set's name: it is cut at 60 characters, and answers
  with more than 12 different ones (a text per image) are not split. A set built here has
  one source; the paired comparison is not split by source.
