# Results

Scores are the average GeoGuessr score as a share of the top score, `exp(-km / 1492.7)`:
0.80 is an error of about 330 km on every photo.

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
[NeuroGuessr 2](https://github.com/bednarjosef/neuroguessr-2), and decides itself. **This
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
