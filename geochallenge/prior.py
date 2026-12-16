"""Region prior: GeoCLIP over its photo-location gallery, with per-country mass."""
import math
from contextlib import contextmanager

from .util import thread_count

_MODELS = {}


def _np():
    import numpy as np
    return np


def _torch():
    """torch with the GEOCHAL_THREADS cap: prior's only torch entry point."""
    import torch
    torch.set_num_threads(thread_count())
    return torch


@contextmanager
def _device(device=None):
    """The device to run on, its GPU lock held for the duration.

    GeoCLIP is a small model: it takes GPU 0's lock shared (other small models may join,
    the matcher may not) and waits only GEOCHAL_GPU_LOCK_WAIT_SMALL seconds (default 20)
    before it runs on the CPU, which costs seconds here. Leaving the block drops the
    cached CUDA model and its cache before the lock goes: nothing of ours stays in VRAM
    without the lock. An explicit ``device`` is used as given, without the lock.
    """
    if device:
        yield device
        return
    torch = _torch()
    try:
        cuda = torch.cuda.is_available()
    except Exception:  # driver mismatch / probe failure: stay on CPU
        cuda = False
    lock = None
    if cuda:
        from .gpu import pick_device
        index, lock = pick_device([0], shared=True, label="GeoCLIP")
        cuda = index is not None
    if not cuda:
        yield "cpu"
        return
    try:
        yield "cuda"
    finally:
        try:
            _MODELS.pop("cuda", None)
            torch.cuda.empty_cache()
        finally:
            lock.release()


def _model(device):
    if device not in _MODELS:
        from geoclip import GeoCLIP
        model = GeoCLIP().to(device)
        model.eval()
        _MODELS[device] = model
    return _MODELS[device]


def _image_tensor(model, path, device, crops=1):
    from PIL import Image
    torch = _torch()
    image = Image.open(path).convert("RGB")
    width, height = image.size
    views = [image]
    if crops > 1:
        third = width // 3
        boxes = [(0, 0, min(width, 2 * third + third // 2), height),
                 (max(0, width // 2 - third), 0, min(width, width // 2 + third), height),
                 (max(0, width - 2 * third - third // 2), 0, width, height)]
        views = []
        for box in boxes:
            crop = image.crop(box)
            views.extend([crop, crop.transpose(Image.FLIP_LEFT_RIGHT)])
    feats = []
    for view in views:
        tensor = model.image_encoder.preprocess_image(view)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        feats.append(tensor)
    return torch.cat(feats, dim=0).to(device)


def _nearest_countries(points):
    """Country codes of the nearest geonames city for each point (offline)."""
    from .util import geonames_cities
    np = _np()
    rows = geonames_cities()
    cities = np.array([[row[0], row[1]] for row in rows], dtype="float32")
    codes = [row[2] for row in rows]
    out = []
    for lat, lon in points:
        dlat = cities[:, 0] - lat
        dlon = (cities[:, 1] - lon) * math.cos(math.radians(lat))
        out.append(codes[int(np.argmin(dlat * dlat + dlon * dlon))])
    return out


COUNTRY_POINTS = 6  # countries (by GeoCLIP mass) that get a median point


def _country_points(codes, coords, probs, mass, limit=COUNTRY_POINTS):
    """Per top country, the probability-weighted medoid of its top-1000 gallery cells.

    When a run only knows the country, the top-1 cell is a poor point: GeoCLIP's mass in
    a large country spreads over many cells, and the cell with the least weighted distance
    to all of them (a real gallery location, so a point the final answer may copy) has
    the smallest expected error."""
    np = _np()
    points = []
    for code, total in sorted(mass.items(), key=lambda kv: -kv[1])[:limit]:
        index = np.array([i for i, other in enumerate(codes) if other == code])
        if not len(index):
            continue
        lat = np.radians(coords[index][:, 0].astype("float64"))
        lon = np.radians(coords[index][:, 1].astype("float64"))
        weight = probs[index].astype("float64")
        # haversine distance matrix (n <= 1000)
        dlat = lat[:, None] - lat[None, :]
        dlon = lon[:, None] - lon[None, :]
        h = (np.sin(dlat / 2) ** 2
             + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2)
        distance = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
        cost = distance @ weight / weight.sum()
        best = int(np.argmin(cost))
        points.append({"country": code, "mass": round(float(total), 5),
                       "lat": round(float(coords[index][best][0]), 3),
                       "lon": round(float(coords[index][best][1]), 3),
                       "cells": int(len(index)),
                       "expected_km": round(float(cost[best]), 1)})
    return points


def gallery_prior(image, top=10, crops=6, device=None, countries=True, target=None,
                  bbox=None):
    """GeoCLIP's own photo-location gallery (100k real photo locations).

    Measured on the 150-frame sanity set this beats the uniform land grid by a
    wide margin (median error 572 km vs 1624 km, within-200 km 30.7% vs 8.7%),
    so it replaced the grid.
    ``bbox`` (S, W, N, E) keeps only the gallery locations inside it: inside the right
    country's box (2026-12-12, 11 benchmark photos) its top 5 held a point within 3-5 km
    of the place twice and within 40 km six times; a uniform grid scored there did worse.
    """
    with _device(device) as chosen:
        return _gallery_prior(image, top, crops, chosen, countries, target, bbox)


def _in_box(coords, probs, bbox):
    """``(coords, probs, world_mass)`` of the locations inside ``bbox``, renormalised."""
    np = _np()
    south, west, north, east = bbox
    inside = ((coords[:, 0] >= south) & (coords[:, 0] <= north)
              & (coords[:, 1] >= west) & (coords[:, 1] <= east))
    world = float(probs[inside].sum())
    scaled = probs[inside] / world if world > 0 else probs[inside]
    return coords[inside], np.asarray(scaled), world


TOP_ROW_SPREAD_DEG = 0.06  # half a scan/solve tile: nearer rows would rank one tile twice


def _top_rows(coords, probs, order, top):
    """The ``top`` best locations, none within TOP_ROW_SPREAD_DEG of a better one (the
    gallery repeats photo spots, and a cluster would fill the rows with one tile)."""
    rows = []
    for i in order:
        lat, lon = round(float(coords[i][0]), 3), round(float(coords[i][1]), 3)
        if any(abs(lat - row["lat"]) < TOP_ROW_SPREAD_DEG
               and abs(lon - row["lon"]) < TOP_ROW_SPREAD_DEG for row in rows):
            continue
        rows.append({"lat": lat, "lon": lon, "prob": round(float(probs[i]), 5)})
        if len(rows) == top:
            break
    return rows


def _gallery_prior(image, top, crops, device, countries, target, bbox=None):
    torch = _torch()
    np = _np()
    model = _model(device)
    tensor = _image_tensor(model, image, device, crops=crops)
    gallery = model.gps_gallery.to(device)
    with torch.no_grad():
        feat = torch.nn.functional.normalize(model.image_encoder(tensor), dim=1)
        feat = torch.nn.functional.normalize(feat.mean(dim=0, keepdim=True), dim=1)
        loc_feats = torch.nn.functional.normalize(model.location_encoder(gallery), dim=1)
        probs = torch.softmax(model.logit_scale.exp() * (feat @ loc_feats.T)[0], dim=0)
    probs = probs.cpu().numpy()
    coords = gallery.cpu().numpy()
    box_note = {}
    if bbox:
        coords, probs, world = _in_box(coords, probs, bbox)
        if not len(coords):
            return {"error": f"no GeoCLIP photo locations inside {list(bbox)}: widen the box"}
        box_note = {"bbox": list(bbox), "box_locations": int(len(coords)),
                    "box_world_mass": round(world, 5),
                    "box_note": ("ranked among GeoCLIP's photo locations inside the box; "
                                 "prob is the share within the box, box_world_mass the "
                                 "image's world-wide mass there")}
    order = np.argsort(-probs)[:max(top, 1000)]
    rows = _top_rows(coords, probs, order, top)
    mass = {}
    if countries:
        codes = _nearest_countries([[float(coords[i][0]), float(coords[i][1])]
                                    for i in order[:1000]])
        for code, i in zip(codes, order[:1000]):
            mass[code] = round(mass.get(code, 0.0) + float(probs[i]), 5)
    k = order[:1000]
    country_points = _country_points(codes, coords[k], probs[k], mass) if countries else []
    centroid = [round(float(np.average(coords[k][:, 0], weights=probs[k])), 3),
                round(float(np.average(coords[k][:, 1], weights=probs[k])), 3)]
    result = {"image": image, "source": f"gallery ({crops} crops)", **box_note, "top": rows,
              "top1000_centroid": centroid,
              "cumulative_mass": sorted(mass.items(), key=lambda kv: -kv[1])[:8],
              "country_points": country_points}
    if target:
        tlat, tlon = target
        dlat = coords[k][:, 0] - tlat
        dlon = (coords[k][:, 1] - tlon) * math.cos(math.radians(tlat))
        distance = 111.32 * np.sqrt(dlat * dlat + dlon * dlon)
        near = float(probs[k][distance <= 200].sum())
        result["target"] = {"at": [tlat, tlon], "mass_within_200km": round(near, 6)}
    return result
