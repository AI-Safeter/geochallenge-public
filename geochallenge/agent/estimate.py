"""The first look: a vision model says where a photo was taken, before any tool runs.

The model sees the photo once and names its best guess, the other places it could be and how
near it believes its guess to be. That guess is the run's answer until a tool finds better
(loop._may_replace). It is always a LEAD: what a model recognises confirms nothing.

Measured 2026-12-22 on 437 photos, as a share of the top GeoGuessr score: 0.88, and 0.88 for
Sonnet asked for nothing but coordinates. So on average the look is worth plain Sonnet; what
the tools add is the exact spot. In 83 stored runs their unconfirmed answers were on average
no better than the look. Asking twice, thinking longer or a second look beside Street View
pictures of the places it named did not help either.
"""
import contextlib
import json
import math
import os
import time

from ..util import finite_number
from .inventory import _clean
from .llm import LLMError
from .vision import LOOK_DIR, clean_copy

ESTIMATE_FILE = "estimate.json"
PHOTO_MAX_SIDE = 2576  # as large as a Claude model reads it; the brain's own view is smaller
CLUES_MAX = 8
# the radius the model is "80% sure" of held the true place for 76% of the 437 photos, this
# much wider for 83%, about evenly at every size
RADIUS_PER_STATED = 1.25
RADIUS_UNSTATED_KM = 1000.0
# up to this radius the run itself solves the Street View around the answer (`solve --near`), and
# the brain may scan the area beyond: of 43 such looks at Street View photos the solved tile held
# the true spot 28 times, of the 230 less sure ones 16 times
SEARCH_RADIUS_KM = 60.0
SCAN_MIN_KM = 10.0  # a surer look lies inside the solved tile
SCAN_HALF_KM = 25.0  # half the side of the scanned box; a run does its 16 middle tiles

ESTIMATE_SYSTEM = "You are a helpful assistant."
ESTIMATE_PROMPT = """Where was this photo taken? Give your best guess as coordinates, then the other places it could be. Answer with JSON only: {"candidates": [{"lat": <number>, "lon": <number>, "country": "<English name>", "place": "<region or town>", "p": <probability 0-1>}, ...], "radius_km": <you are 80% sure the spot is this close to the first>, "clues": ["<short, at most 8>"]}
Your best guess comes first, then 2 to 5 others in different regions or countries; the probabilities add up to at most 1."""
# Measured 2026-12-23 on 80 GeoGuessr places: one view 0.912 of the top score and 32% within
# 25 km, four views in one question 0.936 and 46%
SEVERAL = ("Where was this photo taken?", "Where were these {} pictures taken? They show one "
           "place in different directions.")


def _number(value):
    """A number as models write it (0.85, "85%", "~40 km"); 0 when it cannot be read."""
    return finite_number(value.strip(" ~%km") if isinstance(value, str) else value) or 0.0


def parse_look(text):
    """(answer, None) from a model's reply, else (None, why not): {name, lat, lon, country,
    uncertainty_km, places, clues}, the answer being the first place, the model's best guess.
    A place needs a point on the globe; the probabilities add up to at most 1."""
    from .loop import _json_objects
    for reply in _json_objects(text or ""):
        listed = reply.get("candidates") if isinstance(reply, dict) else None
        places = []
        for item in listed if isinstance(listed, list) else []:
            item = item if isinstance(item, dict) else {}
            lat, lon = finite_number(item.get("lat")), finite_number(item.get("lon"))
            if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180:
                continue
            places.append({"country": _clean(item.get("country"), 60),
                           "place": _clean(item.get("place"), 120), "lat": lat, "lon": lon,
                           "p": min(max(0.0, _number(item.get("p"))), 100.0)})
        if not places:
            continue
        if not any(place["p"] for place in places):
            places = [{**place, "p": 1.0} for place in places]
        total = max(1.0, sum(place["p"] for place in places))
        places = [{**place, "p": place["p"] / total} for place in places]
        radius = RADIUS_PER_STATED * _number(reply.get("radius_km"))
        clues = reply.get("clues") if isinstance(reply.get("clues"), list) else []
        return {"name": place_name(places[0]),
                **{key: places[0][key] for key in ("lat", "lon", "country")},
                "uncertainty_km": max(round(radius, 1), 0.1) if radius > 0 else RADIUS_UNSTATED_KM,
                "places": places, "clues": [_clean(clue, 160) for clue in clues[:CLUES_MAX]]}, None
    return None, "no JSON object with a placed candidate in the reply"


def place_name(place):
    return ", ".join(part for part in (place["place"], place["country"]) if part)


def take_estimate(looker, views, out, record, hint=""):
    """One look of the model ``looker``: (answer, None), also written to OUT/estimate.json, or
    (None, why) when it named no place. A call that failed raises its LLMError. ``hint``: what
    the person asking knows about the photo."""
    photos = [clean_copy(path, os.path.join(out, LOOK_DIR, f"first_look{number or ''}.jpg"),
                         PHOTO_MAX_SIDE)["path"]
              for number, path in enumerate([views.image, *views.others])]
    question = ESTIMATE_PROMPT if len(photos) == 1 else ESTIMATE_PROMPT.replace(
        SEVERAL[0], SEVERAL[1].format(len(photos)))
    if hint:
        question += f"\nThe person asking knows this about it: {hint}"
    path = os.path.join(out, ESTIMATE_FILE)
    with contextlib.suppress(FileNotFoundError):  # an earlier run's, when OUT is reused
        os.remove(path)
    started, entry = time.time(), {"step": 0, "model": looker.model}
    try:
        reply = looker.complete([{"role": "system", "content": ESTIMATE_SYSTEM},
                                 {"role": "user", "content": question}], attachments=photos)
    except Exception as exc:  # LLM boundary: the tools may still find the place
        record({**entry, "phase": "estimate_error", "error": f"{type(exc).__name__}: {exc}"[:600]})
        if isinstance(exc, LLMError):
            raise
        raise LLMError(f"{type(exc).__name__}: {exc}"[:600]) from exc
    entry.update({key: reply[key] for key in ("model", "cost_usd", "tools_used")
                  if reply.get(key)}, seconds=round(time.time() - started, 1))
    answer, problem = parse_look(reply.get("text"))
    if problem:
        record({**entry, "phase": "estimate_error", "error": problem,
                "reply": str(reply.get("text"))[:600]})
        return None, problem
    answer["model"] = entry["model"]
    record({**entry, "phase": "estimate", **answer})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(answer, handle, indent=2, ensure_ascii=False)
    return answer, None


def region_rows(estimate):
    """The places as rows of the region table (region.consensus)."""
    return [{"source": "look", "country": place["country"], "weight": place["p"],
             "lat": place["lat"], "lon": place["lon"]}
            for place in (estimate or {}).get("places") or [] if place["p"]]


def estimate_lines(estimate, lead_km):
    """The first look in the brain's prompt; ``lead_km``: see loop.ESTIMATE_LEAD_KM."""
    if not estimate:
        return []
    point, radius = f"{estimate['lat']:g},{estimate['lon']:g}", estimate["uncertainty_km"]
    lines = [f"FIRST LOOK ({estimate['model']} saw the photo before any tool ran; a LEAD, never "
             "a confirmation):"]
    lines += [f"- {place_name(place)} {place['lat']:g},{place['lon']:g} p {place['p']:.2f}"
              for place in estimate["places"]]
    lines.append(
        f"The run answers {estimate['name']} {point} +/- {radius:g} km unless a tool finds "
        "better, so spend your steps on the exact spot, not on the country. A confirming record "
        "always replaces it; a site lead (corridor, verify, photospheres, ris match, solve) within "
        f"{max(lead_km, radius):g} km of a likely place above; your own claim only inside the "
        "radius, at a point a tool gave (a geocoded name, not a country city or a scanned tile).")
    if SCAN_MIN_KM < radius <= SEARCH_RADIUS_KM:
        half = min(radius, SCAN_HALF_KM) / 111.2
        east = half / max(math.cos(math.radians(estimate["lat"])), 0.1)
        area = ",".join(f"{value:.4f}" for value in (
            max(estimate["lat"] - half, -90), max(estimate["lon"] - east, -180),
            min(estimate["lat"] + half, 90), min(estimate["lon"] + east, 180)))
        lines.append(f"Street View around it: `scan IMAGE --area {area}`, then one solve on its "
                     "best tile that no solve has covered.")
    return lines
