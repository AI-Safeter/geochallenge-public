# Graphics cards, public servers and Google

## Sharing one GPU between runs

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
| `GEOCHAL_GPU_MIN_FREE_GB` | `8` | free memory the matcher needs on a GPU, checked under the lock. Set it to `6` on an 8 GB card, or lower when part of the card is already in use: the [exact-spot test](results.md#the-exact-spot) ran with `4.98` |
| `GEOCHAL_AUX_GPU` | unset | `CUDA_VISIBLE_DEVICES` for Crestline (a spare GPU on a shared server); its lock follows that GPU |

Lock files are named after the `CUDA_VISIBLE_DEVICES` entry (or the device index
when that variable is unset). Runs that share a GPU must therefore name it the same
way, either all by index or all by UUID.

## OpenStreetMap servers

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

## Google's image search

Set `GOOGLE_VISION_API_KEY` (Cloud Vision, 1000 images/month free;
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
