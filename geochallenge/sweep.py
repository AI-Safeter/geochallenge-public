"""Street View candidates and views for the solvers.

``expand_headings``, ``ViewCache`` and ``fetch_views`` resolve and cache the
Street View views that the matchers score.
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from .providers.streetview_web import find, thumb

VIEW_FOV = 70
VIEW_SIZE = (800, 533)


def expand_headings(candidates, headings=8):
    """Cover every candidate panorama all around: 8 headings at 45 deg steps.

    Each expanded row keeps the original road heading in ``base_yaw``; the
    view cache de-duplicates identical panoid+yaw+fov combinations.
    """
    expanded = []
    for cand in candidates:
        for k in range(headings):
            expanded.append({**cand,
                             "yaw": (cand["yaw"] + 360.0 * k / headings) % 360,
                             "base_yaw": cand["yaw"]})
    return expanded


def _load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError:
            return default
    return default


class ViewCache:
    """Disk cache: pano metadata by coordinate, images by panoid+yaw+fov.

    Nothing is keyed by candidate index, so re-runs and overlapping candidate
    sets (solve, verification views) skip all network calls.
    """

    def __init__(self):
        from .util import cache_dir
        self.root = cache_dir("panoramas")
        self.views_dir = os.path.join(self.root, "views")
        os.makedirs(self.views_dir, exist_ok=True)
        self.meta_path = os.path.join(self.root, "panos.json")
        self.meta = _load_json(self.meta_path, {})
        self.lock = threading.Lock()
        self.downloads = 0

    def pano(self, lat, lon, radius=40):
        """Cached panorama metadata for a coordinate (one network lookup max)."""
        key = f"{lat:.6f},{lon:.6f},{radius}"
        with self.lock:
            pano = self.meta.get(key)
        if pano is None:
            pano = find(lat, lon, radius)
            if pano.get("panoid"):
                with self.lock:
                    self.meta[key] = pano
        return pano if pano.get("panoid") else None

    def view_for_pano(self, pano, yaw, fov=VIEW_FOV, size=VIEW_SIZE):
        """Cached {path, meta} for a known panorama: no coordinate lookup."""
        panoid = pano.get("panoid")
        if not panoid:
            return None
        path = os.path.join(self.views_dir, f"{panoid}_{yaw:g}_{fov:g}.jpg")
        if not os.path.exists(path):
            result = thumb(panoid, yaw, path, fov=fov, w=size[0], h=size[1])
            if result.get("error"):
                return None
            with self.lock:
                self.downloads += 1
        return {"path": path, "meta": pano}

    def view(self, lat, lon, yaw, fov=VIEW_FOV, size=VIEW_SIZE, radius=40):
        """Cached {path, meta} for one view, or None when there is no pano."""
        pano = self.pano(lat, lon, radius)
        if not pano:
            return None
        return self.view_for_pano(pano, yaw, fov, size)

    def save(self):
        """Write to a temporary name, then rename: two caches saving at once (a scan's
        leftover prefetch, a later tool) never leave a reader half a file."""
        with self.lock:
            temp = f"{self.meta_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                with open(temp, "w") as handle:
                    json.dump(self.meta, handle, indent=0)
                os.replace(temp, self.meta_path)
            finally:
                if os.path.exists(temp):
                    os.remove(temp)


def fetch_views(candidates, fov=VIEW_FOV, size=VIEW_SIZE, workers=8,
                progress=None, cache=None, radius=40):
    """Resolve a Street View view for every candidate through the disk cache."""
    cache = cache or ViewCache()

    def one(item):
        index, cand = item
        hit = cache.view(cand["pos"][0], cand["pos"][1], cand["yaw"], fov, size, radius=radius)
        if hit is None:
            return None
        if progress:
            progress(1)
        return {"index": index, "cand": cand, **hit}

    with ThreadPoolExecutor(workers) as pool:
        views = [view for view in pool.map(one, enumerate(candidates)) if view]
    cache.save()
    return views
