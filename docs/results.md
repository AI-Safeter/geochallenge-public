# Results

Scores are the average GeoGuessr score as a share of the top score, `exp(-km / 1492.7)`:
0.80 is an error of about 330 km on every photo.

## In short: the tool beside plain Sonnet

| what was measured | with the tool | plain Sonnet | difference (95% interval, or p) |
|---|---|---|---|
| **[The exact spot](#the-exact-spot): within 100 m** (blind test, 25 Street View photos with a sure first look) | **14 of 25** | 1 of 25 | **far better** (p = 0.001) |
| Within 1 km, the same 25 photos | 15 | 10 | may be chance (p = 0.125) |
| [Average score](#one-command-beside-plain-sonnet) of the quick answer (`locate --quick`, one look; 700 new photos) | 0.902 | 0.905 | the same: -0.003 (-0.008 to +0.002) |
| [Average score with look-alike places](#street-view-pictures-with-look-alike-places), not released yet (blind test, 800 new GeoGuessr frames) | **0.940** | 0.917 | **+0.023** (+0.016 to +0.031) |
| The same, 300 new random Street View points | 0.892 | 0.882 | +0.010 (-0.003 to +0.023), may be chance |

On the average score the tool's quick answer is worth plain Sonnet, no more. For the exact spot
of a Street View picture the tool is far better, when its first look is sure (121 of 600 Street
View photos in one test, one in five) and the computer has an NVIDIA GPU (the section below names
the card and its one setting); an answer it could not confirm is not shown to be better than
plain Sonnet's. Plain Sonnet is the same model without this package: the same photo, one
question, no tools. The clue tables (plates, postcodes, phone codes and the like) were not
measured by themselves: no gain is claimed for them. Each row is explained in its section below,
with its limits.

## Street View pictures, with look-alike places

**On Street View pictures, Claude guesses better with the tool than alone.** Blind test on 1,100
new photos, each scored once (2026-12-23):

| new photos | model | alone | with the tool | gain (95% interval) | typical miss alone | with the tool |
|---|---|---|---|---|---|---|
| **800 GeoGuessr frames** | **Sonnet** | 0.917 | **0.940** | **+0.023** (+0.016 to +0.031) | 45 km | **23 km** |
| **800 GeoGuessr frames** | **Haiku** | 0.806 | **0.887** | **+0.081** (+0.065 to +0.098) | 137 km | **44 km** |
| 300 random Street View points | Sonnet | 0.882 | 0.892 | +0.010 (-0.003 to +0.023), may be chance | 64 km | 58 km |
| 300 random Street View points | Haiku | 0.752 | **0.815** | **+0.063** (+0.040 to +0.089) | 225 km | **99 km** |

Scores are shares of the top GeoGuessr score; the typical miss is the median distance. The model
is shown the five known Street View places that look most like the picture, found with
[NeuroGuessr 2](https://github.com/bednarjosef/neuroguessr-2), and decides itself. "Alone" is
plain Sonnet or plain Haiku as below: the same photo, one question, no tools. **This
option is not in the released version yet.** It is for Street View pictures only: on 50 photos of
other cameras Sonnet lost 0.024 and Haiku 0.028.

The marks, a gain on the GeoGuessr frames whose 97.5% interval lies above zero for each model, were
written down before the photos were drawn; both were passed. On the 531 frames more than 1 km from
every place that the search knows Sonnet still gained 0.022. The search alone, without a model,
scored 0.875 on the frames; Haiku with it is not shown to be better than that.

## One command, beside plain Sonnet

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

## Several photos of one place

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

## The exact spot

`locate` searches for the exact panorama by itself only on a computer with an NVIDIA GPU, and only
when the look is sure, a radius of 60 km or less: that was 27 of the 300 street photos and 64 of
the 100 Commons photos of the second test above, and 121 of the 600 Street View photos of the
third.

### On new photos (blind test, 2026-12-24)

Among the 600 Street View photos of the third test above (GeoGuessr frames and random Street
View points) the look was sure for 121. A fixed seed drew 40 of them, and the first 25, in the
drawn order, were run once with `locate` as published that day (commit 0fe8226): the look, text
reading, a country model, reverse image search, map lookups, the panorama search and, where
that confirmed nothing, an agent's further tool use (tile ranking, Street View views, user
photospheres), with Google Lens off. The looks of these photos and plain Sonnet's answers are
those of the third test; no version of the panorama search had run on the photos, and nothing
in it was tuned on them. The two pass marks were
written down before the first photo: within 100 m more often than plain Sonnet (exact McNemar
test, p < .05), and no answer called CONFIRMED more than 1 km off. Both were passed. (The plan
first said all 40 and p < .01; both were changed before the first photo. The 25 photos also
pass p < .01; the other 15 were not run.)

The computer was an RTX 4060 with 8 GB, of which 1.5 to 2.5 GB were already in use. So the runs
had `GEOCHAL_GPU_MIN_FREE_GB=4.98` (default 8): with the default, and for the earlier photos
also with the 6 this documentation advised, the search would have gone to the CPU. Everything
else was a default.

| the answer is | `locate` | plain Sonnet |
|---|---|---|
| within 100 m | **14 of 25** | 1 of 25 |
| within 1 km | 15 | 10 |
| within 25 km | 24 | 23 |
| median distance | 16 m | 2.2 km |

- Within 100 m only `locate` was right on 14 photos and only plain Sonnet on 1 (p = 0.001). The
  gain within 1 km may be chance (p = 0.125).
- **CONFIRMED: 12 photos, all within 16 m.** LEAD: 13 photos, of which 2 within 100 m, 3 within
  1 km and 12 within 25 km. A LEAD is not shown to be better than plain Sonnet: it was nearer
  on 8 of the 13 and farther off on 5, once 4.2 km against 90 m, and each had 3 of the 13
  within 1 km (2 of them the same photos).
- **Where the 14 came from.** 13 are the point the panorama search gave: the 12 CONFIRMED and
  one match it could not confirm, 5 m off. The search's only other unconfirmed match was the
  one 4.2 km off. The 14th, 30 m off, was the agent's own work: a name read in the photo, looked
  up on the map, and Street View views compared by eye. No answer cites a result of reverse
  image search (22 of its 25 runs found no picture of the same place; three reports are cut
  short in the log).
- GeoGuessr frames: 11 of 16 within 100 m. Random Street View points: 3 of 9 (too few to
  tell the two apart).
- A photo took about 15 minutes (median 907 s) and some 6,500 small Street View views (3,000
  to 12,400). Plain Sonnet answers in seconds.

What this does not say:

- **Four photos in five.** Where the look is not sure, the search does not start by itself, and
  nothing was measured there.
- **Photos of other cameras.** The 25 are pictures of Street View itself, and the search finds
  the panorama a picture was cut from. A photo from your own camera has no such twin (see
  "Photos of other cameras" under the development photos).
- **An exact rate.** 14 of 25 is 56%; with so few photos the true rate lies, with 95%
  confidence, between about 37% and 73%.
- **That CONFIRMED is always right.** 12 of 12 still allows a wrong one in four or five.

For the first 12 of the 25 photos other work ran on the same processor (not on the graphics
card), against the plan. Their searches ran about 5% slower, and four of these runs ended on
their time budget, after about 18 of the 20 minutes, all as a LEAD. For the 100 m mark that is
more likely to have cost `locate` than helped it; for the CONFIRMED mark, four answers that
more time might have confirmed, rightly or wrongly, were not tested.

### On development photos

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

### Where it is weak

- **Choosing the tile.** When the look is not sure, choosing the right ~13 km tile inside the
  right country is the bottleneck: the `scan` look-alike ranking is near chance on generic
  rural scenes.
- **Photos taken away from the street.** `solve` and `scan` compare official Street View
  only; `photospheres` can check users' 360 photos near a lead.
- **Run-to-run spread.** Sessions vary a lot: the same photo has ended 0 m and ~9,000 km off
  in different runs.
