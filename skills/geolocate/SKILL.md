---
name: geolocate
description: Find out where a photo was taken. Use when someone gives a photo, several photos of one place or a 360 degree panorama and asks where it is (a street, a holiday picture, a skyline, a GeoGuessr-style view), wants the exact spot, or wants a claimed place checked. Gives coordinates with a radius, the other places it could be and a page with a map; has tools for signs, licence plates, Street View, OpenStreetMap, shadows and reverse image search.
license: MIT
compatibility: Linux or WSL2 (macOS should work but is not tested), Python 3.10 or newer, network access. The look at the photo needs Claude Code signed in, or another vision model (--llm). The search for the exact spot needs the full installation (setup.sh, with Python 3.10 to 3.12 on Linux or WSL2) and an NVIDIA GPU.
allowed-tools: >-
  Bash("${CLAUDE_SKILL_DIR}/geochal" locate --quick *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" geocode-name *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" clues-to-countries *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" plate *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" osm *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" pano *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" streetview *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" crop *)
  Bash("${CLAUDE_SKILL_DIR}/geochal" exif *)
  Bash(${CLAUDE_SKILL_DIR}/geochal locate --quick *)
  Bash(${CLAUDE_SKILL_DIR}/geochal geocode-name *)
  Bash(${CLAUDE_SKILL_DIR}/geochal clues-to-countries *)
  Bash(${CLAUDE_SKILL_DIR}/geochal plate *)
  Bash(${CLAUDE_SKILL_DIR}/geochal osm *)
  Bash(${CLAUDE_SKILL_DIR}/geochal pano *)
  Bash(${CLAUDE_SKILL_DIR}/geochal streetview *)
  Bash(${CLAUDE_SKILL_DIR}/geochal crop *)
  Bash(${CLAUDE_SKILL_DIR}/geochal exif *)
---

# Where was this photo taken?

Decline when the photo comes from a game round that is still open: GeoGuessr forbids outside help
in every mode, solo included. Own photos, open imagery and finished rounds are fine. Never use it
to find or follow a private person.

`${CLAUDE_SKILL_DIR}` below is the folder of this file. The first call installs three small
libraries (Pillow, numpy, pi-heif) under `~/.cache/geochallenge`; every command answers `--help`.
The commands of parts 1 and 2 run without a question to the person when written as they stand
here, one a call: no variable for the path, no loop.

## 1. The quick answer, about 10 seconds

A vision model looks at the photo once. It prints the place, coordinates, a radius, the other
places it could be, the clues it saw, and the path of a page with a map. When the camera wrote its
position into the photo, that is the answer.

```bash
"${CLAUDE_SKILL_DIR}/geochal" locate --quick photo.jpg
"${CLAUDE_SKILL_DIR}/geochal" locate --quick north.jpg east.jpg sign.jpg   # several photos of ONE place: better
"${CLAUDE_SKILL_DIR}/geochal" locate --quick panorama.jpg   # a 360 degree panorama is looked at in four views
"${CLAUDE_SKILL_DIR}/geochal" locate --quick photo.jpg --hint "Balkans, summer 2019"   # what the person knows
```

This form takes no other option. Another model or a folder for the results goes behind the photo
(`locate photo.jpg --quick --llm chat ...`, see the README), and the person is asked about it.

## 2. Test it

Look at the photo yourself and look up what you can read or recognise. One fact that does not fit
the answer is worth more than three that do.

```bash
"${CLAUDE_SKILL_DIR}/geochal" crop photo.jpg --box 780,430,1140,590 --output sign.png   # enlarge a part (left,top,right,bottom) into a new file, open it
"${CLAUDE_SKILL_DIR}/geochal" geocode-name "Dam, Amsterdam"   # a name on a sign, a street with its town
"${CLAUDE_SKILL_DIR}/geochal" clues-to-countries --fact phone=+62 --fact street_word=jalan   # --help names the other kinds
"${CLAUDE_SKILL_DIR}/geochal" plate "ABC1D23"   # nine countries of South America, six of Europe
"${CLAUDE_SKILL_DIR}/geochal" osm --lat 52.3731 --lon 4.8926 --radius 300 --tag amenity=cafe
"${CLAUDE_SKILL_DIR}/geochal" pano --lat 52.3731 --lon 4.8926 --radius 200   # is there Street View?
"${CLAUDE_SKILL_DIR}/geochal" streetview --lat 52.3731 --lon 4.8926 --out views   # its pictures: open them and compare
"${CLAUDE_SKILL_DIR}/geochal" exif photo.jpg   # when and with what it was taken, if the photo still says so
```

## 3. The exact spot, up to 20 minutes

Only when it is wanted. The tools compare the photo with Street View and reference photos, and
upload it, without its metadata, to Yandex's image search and, if that was set up, Google's.

```bash
"${CLAUDE_SKILL_DIR}/geochal" locate photo.jpg
```

It needs an NVIDIA GPU (without one the Street View is not searched) and the full installation (6
to 18 GB: ask before you install it). Never install it in a plugin's folder, which the next update
replaces, but in a clone:

```bash
git clone https://github.com/AI-Safeter/geochallenge-public && cd geochallenge-public
bash setup.sh --all --models
skills/geolocate/geochal locate photo.jpg   # from now on this geochal, not the plugin's
```

To drive the tools yourself, follow AGENTS.md at the top of the repository.

## 4. Say how sure it is

- `CONFIRMED`: a tool matched the exact place. Only the tools give this word, never your own eyes.
- `LEAD`: the best place known. Always name the radius with it; in tests it held the true place in
  about 8 of 10 photos. Name the runner-up when it has 20% or more.
- `NONE`: say what was ruled out.

Give the coordinates as printed, never from memory, and the path of the page (`page: ...`).
