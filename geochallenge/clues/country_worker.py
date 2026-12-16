"""StreetCLIP zero-shot region worker: runs inside ``.cache/venv_vlm``.

The main package never imports torch. ``country.py`` starts this worker with
the VLM venv interpreter and speaks JSON lines with it. StreetCLIP is a CLIP
ViT-L/14-336 tuned for street-level geolocation; it is used zero-shot here
(hierarchical prompts), never trained.
"""
import json
import os
import sys
import time

# This worker runs as a plain script in .cache/venv_vlm, so the repo root goes
# on the path for the single GEOCHAL_THREADS helper in util.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from geochallenge.util import thread_count  # noqa: E402
from geochallenge.gpu import close_notice, pick_device  # noqa: E402  (takes the notice fd)
from geochallenge.clues.jsonl import respond, setup_protocol  # noqa: E402

MODEL_ID = os.environ.get("GEOCHAL_COUNTRY_MODEL", "geolocal/StreetCLIP")
TEMPLATES = ("a street-level photograph taken in {}",
             "an image of {}",
             "a photo from {}")
_TEXT_CACHE = {}
# Orientation: a street photo stored upside down or sideways (an inverted camera mount,
# a sideways phone without an EXIF tag) misleads every model. CLIP tells "sky at the top"
# from "upside down" well: on 84 benchmark photos the pairwise test (each rotation scored
# against the same prompts) was right on all, the closest upright margin 0.032, the two
# upside-down photos at -0.06 and -0.07. A rotation needs ORIENT_MARGIN over the photo as
# stored.
UPRIGHT_PROMPTS = ("a photo taken from a road, with the sky at the top",
                   "a street view photo, the ground at the bottom")
INVERTED_PROMPTS = ("an upside-down photo, with the sky at the bottom",
                    "a photo rotated 180 degrees, upside down")
ROTATIONS = (0, 90, 180, 270)  # PIL Image.rotate angles (counter-clockwise, expand=True)
ORIENT_MARGIN = 0.02


def _torch():
    """torch with the GEOCHAL_THREADS cap: the worker's only torch entry."""
    import torch
    torch.set_num_threads(thread_count())
    return torch

# pycountry's formal names are poor prompts; use the common short names.
RENAME = {
    "KR": "South Korea", "KP": "North Korea", "RU": "Russia", "IR": "Iran",
    "VN": "Vietnam", "BO": "Bolivia", "VE": "Venezuela", "MD": "Moldova",
    "LA": "Laos", "SY": "Syria", "TZ": "Tanzania", "CZ": "Czechia",
    "TR": "Turkey", "GB": "United Kingdom", "US": "United States",
    "CD": "Democratic Republic of the Congo", "CG": "Republic of the Congo",
    "CI": "Ivory Coast", "BN": "Brunei", "CV": "Cape Verde", "MK": "North Macedonia",
    "SZ": "Eswatini", "TL": "East Timor", "FM": "Micronesia", "PS": "Palestine",
    "TW": "Taiwan", "AE": "United Arab Emirates", "DO": "Dominican Republic",
}


def country_names():
    import pycountry
    names = []
    for country in pycountry.countries:
        names.append(RENAME.get(country.alpha_2, country.name))
    return names


def country_codes():
    import pycountry
    return {RENAME.get(country.alpha_2, country.name): country.alpha_2
            for country in pycountry.countries}


def country_centroids():
    """Capital coordinates (or the mean of the country's cities)."""
    import geonamescache
    cache = geonamescache.GeonamesCache()
    cities = cache.get_cities()
    by_country = {}
    for city in cities.values():
        by_country.setdefault(city["countrycode"], []).append(city)
    info = cache.get_countries()
    centroids = {}
    codes = country_codes()
    for name, code in codes.items():
        entries = by_country.get(code) or []
        capital = (info.get(code) or {}).get("capital")
        chosen = next((city for city in entries if city["name"] == capital), None)
        if chosen is None and entries:
            chosen = max(entries, key=lambda city: city.get("population") or 0)
        if chosen is not None:
            centroids[name] = (chosen["latitude"], chosen["longitude"])
    return centroids


def country_cities(country, limit=30):
    """Largest cities of one country: [(name, lat, lon, population)]."""
    import geonamescache
    cache = geonamescache.GeonamesCache()
    code = country_codes().get(country)
    cities = [city for city in cache.get_cities().values()
              if city["countrycode"] == code]
    cities.sort(key=lambda city: -(city.get("population") or 0))
    return [(city["name"], city["latitude"], city["longitude"],
             city.get("population") or 0) for city in cities[:limit]]


# The GPU lock this worker holds while StreetCLIP sits in VRAM (released at exit).
GPU_LOCK = None


def _device(torch, wait=None):
    """``cuda:0`` when its lock is ours, else ``cpu``.

    StreetCLIP is a small model (~1 GB in fp16): it shares the GPU lock with other
    small models, never with the matcher, and waits only GEOCHAL_GPU_LOCK_WAIT_SMALL
    seconds (default 20) since a CPU run costs seconds, not minutes."""
    global GPU_LOCK
    try:
        if not torch.cuda.is_available():
            return "cpu"
    except Exception:  # driver mismatch / probe failure: stay on CPU
        return "cpu"
    index, GPU_LOCK = pick_device([0], shared=True, wait=wait, label="StreetCLIP")
    return "cpu" if index is None else "cuda:0"


def _load():
    torch = _torch()
    from transformers import CLIPModel, CLIPProcessor
    device = _device(torch)
    close_notice()  # the GPU lines are written; the parent's stderr is not ours to keep
    dtype = torch.float16 if device != "cpu" else torch.float32  # fp16 only on the GPU
    model = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model = model.to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, processor


def _features(model, processor, images):
    import torch
    device = next(model.parameters()).device
    inputs = processor(images=images, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    with torch.inference_mode():
        feat = model.get_image_features(**inputs)
    feat = getattr(feat, "pooler_output", feat)  # newer transformers return an output object
    return feat / feat.norm(dim=-1, keepdim=True)


def orientation(model, processor, path):
    """(decision, features of the upright view): the rotation (ROTATIONS) whose view reads
    most like an upright street photo, 0 unless it beats the stored view by ORIENT_MARGIN."""
    import torch
    from PIL import Image
    image = Image.open(path).convert("RGB")
    views = [image] + [image.rotate(angle, expand=True) for angle in ROTATIONS[1:]]
    feats = _features(model, processor, views)
    key = UPRIGHT_PROMPTS + INVERTED_PROMPTS
    if key not in _TEXT_CACHE:
        _TEXT_CACHE[key] = _text_features(model, processor, list(key))
    text = _TEXT_CACHE[key]
    with torch.inference_mode():
        sims = (feats @ text.T).float()
        upright = (sims[:, :len(UPRIGHT_PROMPTS)].mean(dim=1)
                   - sims[:, len(UPRIGHT_PROMPTS):].mean(dim=1)).cpu().tolist()
    best = max(range(len(views)), key=lambda index: upright[index])
    margin = upright[best] - upright[0]
    index = best if best and margin >= ORIENT_MARGIN else 0
    decision = {"rotate": ROTATIONS[index], "margin": round(margin, 4),
                "uprightness": [round(value, 4) for value in upright]}
    return decision, feats[index:index + 1]


def _text_features(model, processor, texts):
    import torch
    inputs = processor(text=texts, return_tensors="pt", padding=True,
                       truncation=True)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    with torch.inference_mode():
        feats = model.get_text_features(**inputs)
    feats = getattr(feats, "pooler_output", feats)  # newer transformers return an object
    return feats / feats.norm(dim=-1, keepdim=True)


def _rank(model, processor, image_feats, classes, template=TEMPLATES[0]):
    """Softmax over one prompt template; returns [(class, prob)] sorted."""
    import torch
    texts = [template.format(name) for name in classes]
    key = tuple(texts)
    if key not in _TEXT_CACHE:  # the same classes repeat for every frame
        _TEXT_CACHE[key] = _text_features(model, processor, texts)
    text_feats = _TEXT_CACHE[key]
    with torch.inference_mode():
        logits = (image_feats @ text_feats.T).squeeze(0) * model.logit_scale.exp()
        probs = torch.softmax(logits, dim=-1).float().cpu().tolist()
    return sorted(zip(classes, probs), key=lambda pair: -pair[1])


def handle(request, model, processor):
    started = time.time()
    image = request["images"][0]
    decision, feats = orientation(model, processor, image)
    top = int(request.get("top") or 5)
    hierarchy = bool(request.get("hierarchy", True))
    names = country_names()
    per_template = [_rank(model, processor, feats, names, template)
                    for template in TEMPLATES]
    scores = {}
    for ranking in per_template:
        for name, prob in ranking:
            scores[name] = scores.get(name, 0.0) + prob / len(per_template)
    ranked = sorted(scores.items(), key=lambda pair: -pair[1])
    centroids = country_centroids()
    countries = [{"country": name, "prob": round(prob, 5),
                  "lat": (centroids.get(name) or (None, None))[0],
                  "lon": (centroids.get(name) or (None, None))[1]}
                 for name, prob in ranked[:top]]
    reply = {"image": image, "countries": countries,
             "seconds": round(time.time() - started, 1)}
    reply["orientation"] = decision
    if hierarchy:
        regions = {}
        for row in countries[:3]:
            name = row["country"]
            cities = country_cities(name, limit=30)
            if not cities:
                continue
            city_classes = [city[0] for city in cities]
            city_rank = _rank(model, processor, feats, city_classes,
                              "a photo from {}, " + name)
            city_coords = {city[0]: (city[1], city[2]) for city in cities}
            regions[name] = [
                {"city": city, "prob": round(prob, 5),
                 "lat": city_coords[city][0], "lon": city_coords[city][1]}
                for city, prob in city_rank[:5]]
        reply["cities"] = regions
    reply["note"] = ("zero-shot StreetCLIP reading of the photo, not ground "
                     "truth; country centroids are capital/city points")
    return reply


def main():
    setup_protocol()
    model, processor = _load()
    respond({"ready": True, "model": MODEL_ID})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = handle(json.loads(line), model, processor)
        except Exception as exc:  # worker boundary: report, keep serving
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        respond(reply)


if __name__ == "__main__":
    main()
