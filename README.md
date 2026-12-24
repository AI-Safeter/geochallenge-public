# GeoChallenge

Find out where a photo was taken: street views, travel pictures, skylines, GeoGuessr-like puzzles.
For people and for AI agents.

> [!IMPORTANT]
> ## Claude guesses better with the tool than alone
>
> | new photos | model | alone | with the tool | gain (95% interval) | typical miss alone | with the tool |
> |---|---|---|---|---|---|---|
> | **800 GeoGuessr frames** | **Sonnet** | 0.917 | **0.940** | **+0.023** (+0.016 to +0.031) | 45 km | **23 km** |
> | **800 GeoGuessr frames** | **Haiku** | 0.806 | **0.887** | **+0.081** (+0.065 to +0.098) | 137 km | **44 km** |
> | 300 random Street View points | Sonnet | 0.882 | 0.892 | +0.010 (-0.003 to +0.023), may be chance | 64 km | 58 km |
> | 300 random Street View points | Haiku | 0.752 | **0.815** | **+0.063** (+0.040 to +0.089) | 225 km | **99 km** |
>
> Blind test on 1,100 new photos, each scored once (2026-12-23). Scores are shares of the top
> GeoGuessr score; the typical miss is the median distance. **It is for Street View pictures only
> and not released yet.** The version you can install scores the same as plain Sonnet on average
> (0.902 against 0.905 on 700 photos). [How it works, and all results](docs/results.md)
>
> **The exact spot.** On a computer with an NVIDIA GPU the version you can install also searches
> for the very panorama when its first look is sure (121 of 600 Street View photos, one in
> five). In a separate blind test (2026-12-24: 25 such photos the panorama search had never run
> on, each run once, on an RTX 4060 with 8 GB and one memory setting lowered) its answer was
> within 100 m of the place for **14 of 25**, plain Sonnet's for 1 of 25, and all 12 answers it
> called CONFIRMED were within 16 m. These are pictures of Street View itself; on photos from
> other cameras it has found nothing yet. A photo takes about 15 minutes.
> [What that covers and what it does not](docs/results.md#the-exact-spot)

## Quick start

Linux or Windows with WSL2, Python 3.10 or newer, and [Claude Code](https://claude.com/claude-code)
installed and signed in (a look runs on your own plan; $0.01-0.03 at API prices).

```bash
git clone https://github.com/AI-Safeter/geochallenge-public && cd geochallenge-public
python3 -m venv .venv && . .venv/bin/activate   # Debian, Ubuntu: apt install python3-venv
pip install -e ".[images]"

geochal locate photo.jpg --quick                          # a place, a radius, a page with a map
geochal locate north.jpg east.jpg sign.jpg --quick        # several photos of one place: better
geochal locate photo.jpg --quick --hint "Balkans, 2019"   # with what you know already
geochal locate photo.jpg                                  # also searches for the exact spot
```

The last one takes up to 20 minutes and needs the [full installation](docs/install.md) with an
NVIDIA GPU. [What you can give it, what you get, and what leaves your computer](docs/locate.md):
the photo goes to the model's provider, and a full run uploads it to image search engines too.

`--llm chat --model MODEL --base-url URL` uses any OpenAI-compatible vision model instead, with the
key in the environment variable `OPENAI_API_KEY` or in the one that `--key-env` names; `--llm
opencode` uses a free model and needs [OpenCode](https://opencode.ai) installed.

**Not for a running game.** GeoGuessr's [community rules](https://www.geoguessr.com/community-rules)
forbid outside help in live rounds, also when you play alone. Use it on your own photos, open
imagery and rounds that are over.

## Use it from an agent or another program

**Claude Code** (2.1.275 or later), typed into its prompt:

```text
/plugin install geochallenge --marketplace AI-Safeter/geochallenge-public
```

Then ask "where was photo.jpg taken?". The [skill](skills/geolocate/SKILL.md) takes the quick
look, tests it with the tools and says how sure it is. Once you have let Claude use it, the look
and the lookups run without further questions; the full search, which uploads the photo, does not.
On its first use it installs three small libraries under `~/.cache/geochallenge`.

For the exact spot too, [install everything](docs/install.md) in a clone and start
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
| which country it is | `clues-to-countries` (script, phone prefix, domain, plate, street word), `plate` (nine countries of South America, the usual format of six in Europe, and the district that a German plate was registered in), `word-hint` (Spanish words), `country` (the StreetCLIP model), `clue-search` and `country-tips` (about 5,400 GeoGuessr tips) |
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

## More to read

[locate](docs/locate.md) · [full installation](docs/install.md) · [results](docs/results.md) ·
[every command](docs/commands.md) · [the agent](docs/agent.md) · [benchmarks](docs/benchmark.md) ·
[shared services](docs/services.md) · [playbook for agents](AGENTS.md)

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
