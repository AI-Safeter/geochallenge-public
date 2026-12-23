# GeoChallenge

Find out where a photo was taken. One command answers in about ten seconds; almost 40 more tools
help to find the exact spot. For people and for AI agents, for street views, travel pictures,
skylines and GeoGuessr-like puzzles.

```bash
geochal locate photo.jpg --quick                          # a place, a radius, a page with a map
geochal locate north.jpg east.jpg sign.jpg --quick        # several photos of one place: better
geochal locate panorama.jpg --quick                       # a 360 degree panorama
geochal locate photo.jpg --quick --hint "Balkans, 2019"   # with what you know already
geochal locate photo.jpg                                  # the same, then it looks for the spot
```

| you want | you get it from |
|---|---|
| a quick answer | `locate --quick`: the place, how near it should be, the other places it could be, the clues, a page with a map, and a file for Google Earth or QGIS |
| the exact spot | `locate`: reverse image search, signs, OpenStreetMap, reference photos and Street View, up to 20 minutes ([full installation](#install-everything), NVIDIA GPU) |
| to test an idea yourself | [the single tools](#the-tools): a name on a sign, a licence plate, a phone prefix, a shadow, a skyline, the Street View of a place |
| it inside your AI program | [a plugin for Claude Code, a server for Claude Desktop, Cursor and others](#use-it-from-an-agent-or-another-program) |
| to measure a model | [the benchmark harness](docs/benchmark.md): frozen photo sets, scores, paired comparisons |

**How good is it?** On 400 random photos that no version had seen, the quick answer scored 0.884
of the highest possible GeoGuessr score, on 700 others 0.902. The same model without this package
scored 0.885 and 0.905: from one photo you get what Claude Sonnet sees in it, not more. The
package adds how sure the answer is (its radius held the true place for 905 of these 1,100
photos), the tools to test it, and sometimes the exact spot.

More photos of the place help more: with four views instead of one the score rose from 0.912 to
0.936. Those were 80 places used in development, and how plain Sonnet does with the four views
was not measured. [All results](#results), with what does not work yet.

**Not for a running game.** GeoGuessr's [community rules](https://www.geoguessr.com/community-rules)
forbid "AI or other outside assistance to solve live rounds" and make no exception for playing
alone. Use it on your own photos, on open imagery and on rounds that are over. Nothing here talks
to the game.

## Quick start

Linux or Windows with WSL2 (macOS should work but is not tested), Python 3.10 or newer.

```bash
git clone https://github.com/AI-Safeter/geochallenge-public && cd geochallenge-public
python3 -m venv .venv && . .venv/bin/activate   # Debian, Ubuntu: apt install python3-venv
pip install -e ".[images]"          # three small libraries: all that --quick needs
geochal locate photo.jpg --quick
```

It needs [Claude Code](https://claude.com/claude-code) installed and signed in: Claude Sonnet
runs on your own Claude plan. A look costs $0.01-0.03 at API prices. A run without `--quick` asks
the model again at each of up to 25 steps; `final.json` says what it cost (`brain_cost_usd`).

`--llm chat --model MODEL --base-url URL` uses any OpenAI-compatible vision model instead, with the
key in the environment variable `OPENAI_API_KEY` or in the one that `--key-env` names; `--llm
opencode` uses a free model and needs [OpenCode](https://opencode.ai) installed.

It prints the place, the coordinates, a radius, the other places it could be and the clues it
saw. The run folder holds the same as a page with a map (`answer.html`), a file for map programs
(`answer.kml`) and everything for programs (`final.json`; `--json` prints it). When the camera
wrote its position into one of the photos, that position is the answer, also with `--quick` (still
a LEAD, as such a tag can be edited); what the model thinks is then on the page.

The answer is a **LEAD**, the best place known, with a radius that says how sure it is;
**CONFIRMED** means that a tool matched the exact place. Without `--quick` the run takes up to
`--max-seconds` (1200) and needs the [full installation](#install-everything).

- **Photos** as your phone or camera wrote them: JPEG, PNG, WebP or HEIC (iPhones).
- **Several photos** of one place (other directions, the signs nearby) go to the model together, a
  360 degree panorama as four views, in all at most 8 pictures. The tools of a full run work on
  one of them: the one that holds a GPS position, else the first.
- **`--hint TEXT`** is told to the model with the photos: a country, a year, whose trip it was.

**What leaves your computer.** The photo's pixels and the hint go to the model's provider
([what is sent](docs/agent.md#vision-mode-default-and---text-only)). A full run also sends it the
file's path and what the tools read, among it the GPS position, time and camera model stored in
the file, and uploads the photo, without those, to Yandex's image search and, if you set it up,
Google's ([responsible use](#responsible-use)). The tools ask public services (OpenStreetMap,
Wikimedia, Google Street View) about the places they test, which can include the photo's own
GPS position, and OpenStreetMap for the address of an answer without a name. The page with the
map loads the map from openstreetmap.org when you open it.

## Use it from an agent or another program

**Claude Code** (2.1.275 or later), typed into its prompt:

```text
/plugin install geochallenge --marketplace AI-Safeter/geochallenge-public
```

Then ask "where was photo.jpg taken?". The [skill](skills/geolocate/SKILL.md) takes the quick
look, tests it with the tools and says how sure it is. Once you have let Claude use it, the look
and the lookups run without further questions; the full search, which uploads the photo, does not.
On its first use it installs three small libraries under `~/.cache/geochallenge`.

For the exact spot too, [install everything](#install-everything) in a clone and start
`claude --plugin-dir /path/to/geochallenge-public`, which uses the clone where it is.

**Claude Desktop, Cursor and other programs that speak MCP** (Model Context Protocol) get two
tools, `locate` and `run` (nearly all of the [single tools](#the-tools); `help` lists them), from a
clone of this repository. In `claude_desktop_config.json` or `mcp.json`:

```json
{"mcpServers": {"geochallenge": {
  "command": "/home/YOU/geochallenge-public/skills/geolocate/geochal", "args": ["mcp"]}}}
```

On Windows with the clone inside WSL: `"command": "wsl.exe", "args": ["-e",
"/home/YOU/geochallenge-public/skills/geolocate/geochal", "mcp"]`. Options after `--` hold for
every `locate` it runs: `"args": ["mcp", "--", "--llm", "chat", "--model", "MODEL", "--base-url",
"URL"]`, and that model's key goes beside `args`: `"env": {"OPENAI_API_KEY": "KEY"}`. With
`wsl.exe` write `"env": {"OPENAI_API_KEY": "KEY", "WSLENV": "OPENAI_API_KEY"}`: Windows hands over
only the variables that `WSLENV` names.

**An agent of your own** with a shell follows [AGENTS.md](AGENTS.md); in a
[free session](docs/agent.md#free-agent-sessions) the code keeps the log and judges its answer.

## Install everything

For the exact spot: Linux or WSL2, Python 3.10-3.12, and an NVIDIA GPU with 8 GB or more (one
matched pair of photos peaks at about 7.9 GB on an RTX 4060). **Without an NVIDIA GPU `locate`
does not search the Street View around its answer**; on a smaller or busy one the search runs on
the CPU and mostly runs out of time. The tools that compare photos then run on the CPU too, much
slower. Environments, model weights and caches stay inside the repository, under `.cache/`.

On WSL with the repository on a Windows drive (`/mnt/c`, `/mnt/d`), write
`GEOCHAL_VENV_HOME=~/geochallenge-venvs` in front of both `bash setup.sh` lines. Python reads
its libraries there through a slow file bridge: importing torch and transformers took 26-83 s,
and about 3 s from the Linux disk, on every tool that loads a model. This builds the environments
on the Linux disk; `.cache/` keeps links to them. (Environments that exist stay where they are.)

```bash
bash setup.sh                 # main environment + unit tests (~6 GB with torch)
bash setup.sh --all --models  # + OCR, country, terrain environments, weights (~12 GB more)
source .cache/env.sh          # in every new terminal, also where the quick start's .venv is active
geochal --help
.cache/venv/bin/python tools/build_clue_tables.py guidebook image_clue   # optional: GeoGuessr tips
```

The two tip tables behind `clue-search` and `country-tips` are not shipped (their
texts quote GeoGuessr guide sites; see `data/clues/SOURCES.md`); without them both
commands return a note instead of tips. No API key is needed for the default sources.
Several runs can [share one GPU](docs/services.md#sharing-one-gpu-between-runs).

## The tools

Each is a command of its own, `geochal TOOL ...`, and answers in JSON (a few print a table or a map
unless you add `--json`). [docs/commands.md](docs/commands.md) lists them with their main options
and what each result is worth; `geochal TOOL --help` has every option. After the quick start alone,
those that read text or compare photos stop at once and say what to install
(`ocr`, `ris`, `sites`, `corridor`, `country`, `match`, `verify`, `vpr`, `scan`, `solve`,
`terrain-locate`, `photospheres` with a photo); the others work, except `lens`, which needs a
Google key or your Chrome, and `clue-search` and `country-tips`, whose tables you build first.

| to find out | tools |
|---|---|
| what is written in the photo | `ocr`, `crop`; `geocode-name` (a name to coordinates), `corridor` (a sign names a town: every station or other feature around it, compared with photos of them) |
| which country it is | `clues-to-countries` (script, phone prefix, domain, plate, street word), `plate` (nine countries of South America, and the usual format of six in Europe), `word-hint` (Spanish words), `country` (the StreetCLIP model), `clue-search` and `country-tips` (about 5,400 GeoGuessr tips) |
| whether somebody else photographed it | `ris` (Yandex), `lens` (Google), `wise` and `commons` (Wikimedia), `sites` (place names found by those, compared with reference photos), `refphotos`, `street` (Panoramax) |
| what is on the map there | `osm`, `footprints` (a drawing of the houses), `reverse`, `wikipedia`, `peaks` |
| what Street View shows there | `pano`, `streetview`, `look`, `photospheres`; `scan` (which tiles look like the photo), `solve` (the exact panorama in one tile), `coverage` |
| where the mountains fit | `terrain-locate`, `render-skyline` |
| what sun and shadow say | `shadow` |
| whether two photos show one place | `verify`, `match`, `vpr`, `refsheet` (a contact sheet) |
| what the camera wrote down | `exif` |

```bash
geochal geocode-name "Dam, Amsterdam"
geochal clues-to-countries --fact phone=+62 --fact street_word=jalan
geochal osm --lat 52.3731 --lon 4.8926 --radius 200 --tag amenity=parking
geochal streetview --lat 52.3731 --lon 4.8926 --out views
geochal shadow --date 2024-06-21 --time 14:00 --utc-offset 2 --bearing 0 --ratio 0.55
```

`agent` lets a model drive them step by step and `session` an agent of yours
([how](docs/agent.md)). Whoever drives, the code decides what counts: a place is CONFIRMED only
from a tool's record, never because a model says so.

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
| random Street View points of the world | 0.845 | 0.848 | -0.003 (-0.025 to +0.022) | 2 / 11 / 61 / 89 | 2 / 11 / 62 / 90 |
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
- A third test (2026-12-23) on 700 new photos, 300 GeoGuessr locations, 300 random Street View
  points and 100 of OpenStreetView-5M, says the same: 0.902 against 0.905, difference -0.003
  (-0.008 to +0.002). The radius held the true place for 588 of the 700.
- **Tried in that test and left out**: moving the answer to the best match among 300,000 known
  Street View places (encoder and index of
  [NeuroGuessr 2](https://github.com/bednarjosef/neuroguessr-2)). Of the 600 Street View photos
  255 instead of 214 were then within 25 km, but the score was only +0.007 above plain Sonnet
  (-0.002 to +0.015), and on the 100 photos of other cameras 0.012 below it (-0.033 to +0.005).
  On photos used in development it had looked like +0.036.

### Several photos of one place

80 GeoGuessr places used in development, each looked at once as one view and once as four (one
to each side, cut from its panorama; 2026-12-23):

| | score | within 1 / 5 / 25 / 200 km | median error |
|---|---|---|---|
| one view | 0.912 | 6 / 16 / 26 / 67 of 80 | 53 km |
| four views | 0.936 | 10 / 21 / 37 / 71 of 80 | 30 km |

The gain is +0.023 (95% interval +0.005 to +0.044). It comes from the photos: a look is one
question to Sonnet, which you can ask without this package too. Plain Sonnet with the same four
views was not measured. Enlarged parts of the one photo gained nothing (220 photos), nor did asking
about it several times.

### The exact spot

`locate` searches for the exact panorama by itself only on a computer with an NVIDIA GPU, and only
when the look is sure, a radius of 60 km or less: that was 27 of the 300 street photos above and
64 of the 100 Commons photos.
**How often the search then finds the place on new photos has not been measured.**

On development photos, on which the tools were tuned (73 official Street View frames, 29 of
them with a sure look), `solve --near` alone, with all its time, gave the following (2026-12-23;
16 of the 29 searches ran on slightly earlier versions; the later changes would not alter
their verdicts). FOUND is the panorama at the place or a neighbour of it, with its look-alikes ruled
out, a LEAD a match without that, and NONE no match:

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

Before `locate` existed, free sessions (`geochal session`) driven by Claude Haiku ran on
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

## More to read

- [docs/commands.md](docs/commands.md): every command, how matches are judged, design notes
- [docs/agent.md](docs/agent.md): the first look, the agent, what is sent to whom, free sessions
- [docs/benchmark.md](docs/benchmark.md): how the photo sets, runs and scores are made
- [docs/services.md](docs/services.md): sharing a GPU, the OpenStreetMap servers' limits, the ways
  to Google's image search
- [AGENTS.md](AGENTS.md): the playbook for an agent that drives the tools

## Responsible use

Use it on public places and open data only. Do not use it to locate or track private
individuals, or on photos of people without their consent; a human should check every
result before acting on it. Do not use it in a GeoGuessr round that is still open, in any
mode: the game's rules forbid outside help, its terms automatic programs.

Some tools call web services without an official API
(reverse image search through a browser that stops at any captcha, Google Lens through
undetected-chromedriver, which hides the automation from Google's bot checks; Street
View coverage and panorama endpoints): you carry the terms-of-service risk of the
services you query; `country`, `pano`, `streetview`, `scan` and `solve` all ask the
Street View endpoints. `ris`, `lens` and `wise` upload the photo (re-encoded without
EXIF/GPS) to Yandex, Google or the WISE demo on Wikimedia Cloud; unless `--text-only`,
`agent` sends a pixels-only copy to the model's provider. In a free session the
outside agent opens the photo itself, so its model provider sees it. Two model weights
downloaded at run time are non-commercial (StreetCLIP: CC BY-NC; SegFormer-b0: NVIDIA
research licence).

The OpenStreetMap tools use public servers with limits for each address, and the two ways to
Google's image search have rules of their own: [docs/services.md](docs/services.md).

## Licence

MIT for the code (see `LICENSE`). Bundled data, downloaded model weights and
the services the tools call keep their own terms: see `NOTICE`. Maps drawn by
`footprints` show OpenStreetMap data: (c) OpenStreetMap contributors, ODbL
(the attribution line is printed on every image).
