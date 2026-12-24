# Every command

| command | purpose |
|---|---|
| `locate PHOTO [PHOTO ...] [--quick] [--hint TEXT] [--out DIR]` | where was this photo taken? A model looks, then the agent and its tools refine; `--quick` stops after the look. Photos of one place are looked at together (at most 8 pictures; a 360 degree panorama counts as four), the tools work on the one that holds a GPS position, else on the first. `--hint`: what you know already. Writes `answer.html` (a page with a map), `answer.kml` and `final.json` into DIR |
| `mcp [-- OPTIONS]` | the tools for programs that speak the Model Context Protocol, over stdin and stdout: `locate` and `run` (nearly all of the tools below; `help` lists them); OPTIONS hold for every `locate` ([set-up](../README.md#use-it-from-an-agent-or-another-program)) |
| `exif IMAGE [--out DIR]` | EXIF / GPS / FOV metadata. Where the file holds them, also: `utc_offset_band`, the longitudes where the UTC offset of the camera's clock is the civil time (55 degrees west to 20 degrees east of 15 degrees an hour): a hint for the time zone the clock was set to, not a location; `place_fields`, the city, sub-location, state and country that software or the photographer wrote into the file, from IPTC (JPEG, TIFF) and XMP (JPEG, PNG, WebP, TIFF): unverified, a lead, never a confirmation, and never who made the photo. `--out DIR` writes the embedded preview there and adds `preview_differs` when the preview in the header clearly shows another picture or another shape than the file: it may have been cropped or edited after the camera wrote it. Not read: the title and the description (free text: a camera's default caption or a person's name as often as a place), C2PA, the place fields of a HEIC, IPTC in a PNG or WebP, XMP past its first 64 KB, in UTF-16, under other prefixes than `photoshop:`, `Iptc4xmpCore:` and `dc:`, or after the picture data of a PNG; a picture appended to the photo (a phone's gain or depth map) is not compared as its preview |
| `ocr IMAGE` | text, script, language and plate boxes (RapidOCR) |
| `crop IMAGE --box x0,y0,x1,y1 --scale 4 --output OUT` | zoom into a region |
| `osm --lat --lon --radius --tag K=V [--named-only]` | OSM features around a point (bearing, distance, endpoint) |
| `street --lat --lon [--radius] [--limit 10] [--out DIR]` | open street-level pictures near a point (Panoramax, no key); the service chooses which `--limit` pictures of the area it lists, and they come nearest first (`distance_m` from the point): place, date, licence (`license` the link, `license_id` the name), `sequence`, `instance`, the links `thumb` (500 px wide) and `sd` (2048 px), and how many `contributors` took them (not who). `--out DIR` saves the thumbnails of the nearest listed pictures, at most 12, over https only, and each row names its `file`: then `match IMAGE DIR/*.jpg`, or `verify IMAGE FILE --ref-lat LAT --ref-lon LON` with the row's place. A download that fails costs its own row (`download_error`); on HTTP 429 the downloads end at once and `stopped` tells the service's Retry-After |
| `commons --lat --lon [--radius]` | geotagged Commons photos near a point (distance, bearing) |
| `shadow --date --time --utc-offset --bearing --ratio` | latitude-band estimate from a shadow |
| `shadow-time --lat --lon --date [--utc-offset H] [--bearing] [--ratio]` | when a known place threw a shadow on a known date: the time windows that fit its bearing, its ratio (length / height) or both, in UTC, and in local time with `--utc-offset` (the day is then the local one; without it the place's day by the sun, midnight at longitude / 15 hours from UTC, not the UTC day); a ratio alone usually fits twice, before and after noon. No window is an answer (`note` says why, the polar night for one), not an error; a window cut by the edge of the day searched goes on in the neighbouring day (`note`) |
| `shadow-cross --utc1 TIME [--bearing1] [--ratio1] --utc2 TIME [--bearing2] [--ratio2]` | two shadows of one place at two known UTC times (`"2024-06-21 14:00"`): the places that fit both, told as `shadow` tells its band, with `n_matches_each` (each shadow alone) and `longitude_bands` (a band over the 180th meridian is written west end first, `[174, -177]`). Two ratios alone cross in two places. Shadows of nearly the same time of day are one band twice, and the search covers latitudes -60 to 70 only, so a band may end at its edge: `note` says so |
| `reverse --lat --lon` | reverse geocode a point (Nominatim/OSM) |
| `wikipedia --lat --lon` | Wikipedia articles near a point (bearing, summary) |
| `pano --lat --lon [--radius 50]` | the nearest official Street View panorama within the radius (user photospheres are not counted); none is an answer (`found: false`), not an error |
| `streetview --lat --lon \| --panoid ID --out DIR [--yaw 0,90,180,270]` | save the official panorama's views at a point (or a `scan` `top_pano` / `solve` row) to compare with the photo by eye: a look, never evidence |
| `look --lat --lon --yaw Y[,Y...] --out PREFIX` | download Street View views at compass headings (the nearest panorama; where that is a visitor's own, the nearest official one) |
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
| `plate PLATE` / `word-hint TEXT` | small country tables: the plate formats of nine South American countries (`candidates`) and the usual format of six in Europe, compared with its spaces and dashes (`clue_ranking`); the answer names them, and a plate of any other country can fit too. Write a German plate with its gap, `"M AB 1234"` (or `"M-AB 1234"`): the letters before the first gap are the code, and the answer also gets `districts`, the districts that issue the code, each with its official key and kind, from the official table of 702 codes (state 11.01.2022; `data/clues/plate_region.json`). Written without a gap or dash after the code (`MAB1234`) it gets none, since nothing says where the code ends. The code names where the car was registered, not where the photo was taken: it never enters `candidates`, and `geocode-name "NAME, Germany"` gives the district's point; Spanish vocabulary (it takes every text for Spanish) |
| `ris IMAGE [--page PAGE] [--match]` | reverse image search: per-row titles/domains, recurring names, geocoded top names; `--match` (minutes of matcher time, so not in the agent prelude; for a landmark the titles name) downloads the top 12 similar-image rows, ranks them with the matcher, runs verify_pair on the best 4 and geocodes the page text and URL slug of same_place rows: a lead, never a confirmation |
| `lens IMAGE --out DIR [--wait N]` | Google reverse image search: Vision API with `GOOGLE_VISION_API_KEY`; without it, Lens in your own Chrome through undetected-chromedriver (WSL, `setup.sh --lens-uc`; rows plus Google's page text), or with `--wait N` Lens in your Chrome for you to solve a captcha (`setup.sh --lens-chrome`), else status `unavailable` (nothing sent) |
| `wise IMAGE --out DIR [--top N]` | keyless visual search over ~50 M Wikimedia Commons photos (WISE, Oxford VGG demo on Wikimedia Cloud, index ~2023): similar photos, their categories, geotag clusters within 300 m, place names; unverified hints that `sites` also reads. Manual use only: it is not offered to the agent's brain (its top cluster had a median error of 2563 km on 64 street photos) |
| `sites IMAGE --out DIR` | RIS place names -> geocode -> Commons photos -> ranked site table (verify_pair); 5-17 min, so run it when a ris/lens page title names a place |
| `corridor IMAGE --clue "SIGN TEXT" [--kind K=V] [--country CC] --out DIR` | a sign names a place: OSM features of a kind around it (railway stops: those on the OSM lines through the sign towns first, then the rest of the area) -> Commons photos -> MegaLoc rank -> verify_pair (sign towns: GeoNames, OSM towns, one-letter slips, then Photon inside `--country`, flagged `fuzzy`) |
| `refphotos --lat --lon` | reference photos with camera position (Commons, Camptocamp) |
| `photospheres [IMAGE] --lat --lon [--radius-m 500]` | Google Maps user photospheres near a point; with IMAGE, 40 of them (nearest first, half kept for those beyond 100 m) ranked against the photo and the best 3 verified (a pass is a lead at that sphere) |
| `clues-to-countries --fact K=V ...` | facts read in the photo (script, language, phone, domain, plate, street word, ...) -> additive country scores. With a `postcode` fact that fits a country the answer also holds `postcode_regions`, at its very end: per postcode, of the countries it fits those with the best score shown (none when more than 5 share it, so a postcode alone usually names none; `more` counts the other countries it fits; a country that leads the ranking but does not write such codes is not among them), each with the first-order unit (state, province; in a small country a town or parish) that more than half of the listed postcodes beginning like it lie in, and their `share` (a postcode whose places lie in two units counts for each in part); `region: null` = none known. It says where in a country, never which country: a territory with a country code of its own (GU, SM, CX) is another country, and its code read with the mother country's facts gets her row. It changes nothing of the answer before it; an automatic run shows its brain only the beginning of an answer and so rarely sees the regions, `session run` and the MCP server show the first 6000 characters. `geocode-name "REGION, COUNTRY"` may give the region's point |
| `clue-search "FEATURE" ["FEATURE" ...]` | one search per visual feature (road lines, bollards, poles, soil) over the GeoGuessr tips; `countries` ranks the countries they name, summed over the features (hints only) |
| `country-tips CC [CC ...]` | the GeoGuessr tips that single out each candidate country (ISO codes), to check the photo against |
| `geocode-name "PLACE"` | coordinates for a place name (Nominatim, then Wikidata, then typo-tolerant Photon; a hit with `fuzzy: true` is a differently spelled name, a lead) |
| `country IMAGE` | StreetCLIP zero-shot country/city estimate (hint only). Each row with a city point says whether official Street View exists within 3 km of it (`street_view`); `covered` lists the next covered countries of its top 30, and `scan` is a ready command over up to four covered city points in rank order. It also turns a photo stored upside down or sideways upright for every later tool |
| `agent IMAGE --out DIR` | LLM-driven tool-calling loop over the toolkit (trace + verdict) |
| `session start IMAGE --out OUT` / `run OUT -- TOOL ARGS` / `wait OUT` / `final OUT --claim JSON` | free session mode: an outside agent runs the tools itself, the code judges its final claim (see [Free agent sessions](agent.md#free-agent-sessions)) |

The table names the main options; `geochal TOOL --help` lists them all. Add `--json` to a command
that prints text (`locate`, `shadow`, `shadow-time`, `shadow-cross`, `sites`, `wise`, `refsheet`,
`footprints`) for JSON; JSON is compact by default and `--pretty` indents it. `session start`,
`run` and `wait` always print
text, `session final` JSON; the full results of its tools are in `OUT/session/log.jsonl`.

## How a match is judged

`match`, `verify` and the tools built on them use MegaLoc place recognition, RoMa dense
matching and a calibrated same-place test. `frac50` and `frac90` are the shares of the photo
matched with a certainty above 0.5 and 0.9; `verify` accepts frac50 >= 0.003 and frac90 > 0
(0 false accepts on 318 labelled negative pairs, in-sample, 144/160 positives accepted; the
calibration pairs are not shipped). The frac90 part rejects foliage-only matches, which
reach frac50 0.01 with no near-certain match.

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

## Design notes

- Every command is non-interactive and, with `--json`, returns one JSON document, so agents can
  chain commands without parsing prose. The exit code is 1 when the answer is an `error`, and
  when the model of `locate` or `agent` failed and no place came out (`thought` says why). Finding
  nothing is an answer and ends with 0. So does a search of several places or services that did
  not answer (read its `warning` or `errors`), and `session run`, whatever its tool said.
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

## Mapping to the Bellingcat toolbox

| Bellingcat tool | GeoChallenge equivalent |
|---|---|
| `osm-search` / Overpass queries | `geochal osm` |
| `shadow-finder` | `geochal shadow`, `shadow-cross` (two shadows), `shadow-time` |
| Wikimedia / geosearch lookups | `geochal commons` |
| street-level verification | `geochal street` (Panoramax), `pano` / `streetview` / `scan` / `solve` (Street View), `verify` |
