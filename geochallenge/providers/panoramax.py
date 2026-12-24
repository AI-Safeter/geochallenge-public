"""Panoramax: open street-level imagery search (no key needed)."""
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from ..util import USER_AGENT, get_json, haversine_km, with_params, write_upright

API = "https://api.panoramax.xyz/api/search"
SAVE_MAX = 12  # thumbnails one call may fetch: the service is for targeted questions
PAUSE_S = 0.5  # between two downloads
SAVE_MAX_BYTES = 5_000_000  # a 500 px thumbnail is some tens of kB


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """A thumbnail link is data: it may not send the download on to http, ftp or a file."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not str(newurl).startswith("https://"):
            raise urllib.error.URLError("redirected away from https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(request):
    return urllib.request.build_opener(_HttpsOnly()).open(request, timeout=30)


def _dict(value):
    """A part of the answer as a dict, whatever came: the answer is data."""
    return value if isinstance(value, dict) else {}


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def search(lat, lon, radius_m=300, limit=10, out=None):
    """Pictures near a point (the service chooses which ``limit`` of the area), nearest
    first; with ``out`` the thumbnails of the nearest are saved there (`save`). A row names
    the licence and the instance, never who took the picture."""
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * max(0.05, math.cos(math.radians(lat))))
    bbox = f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}"
    data = _dict(get_json(with_params(API, bbox=bbox, limit=limit)))
    features = []
    contributors = set()
    for feature in data.get("features") or []:
        feature = _dict(feature)
        coords = _dict(feature.get("geometry")).get("coordinates")
        coords = [_number(value) for value in coords] if isinstance(coords, list) else []
        props = _dict(feature.get("properties"))
        assets = _dict(feature.get("assets"))
        links = {link.get("rel"): link for link in feature.get("links") or []
                 if isinstance(link, dict) and isinstance(link.get("rel"), str)}
        for provider in feature.get("providers") or []:
            provider = _dict(provider)
            contributors.add(str(provider.get("id") or provider.get("name") or ""))
        row = {
            "id": feature.get("id"),
            "lat": coords[1] if len(coords) > 1 else None,
            "lon": coords[0] if coords else None,
            "datetime": props.get("datetime"),
            "license": _dict(links.get("license")).get("href"),
            "viewer": f"https://api.panoramax.xyz/#focus=pic&pic={feature.get('id')}",
            "license_id": props.get("license"),
            "sequence": feature.get("collection"),
            "instance": _dict(links.get("via")).get("instance_name"),
            "thumb": _dict(assets.get("thumb")).get("href"),  # 500 px wide
            "sd": _dict(assets.get("sd")).get("href"),  # 2048 px wide
        }
        row["distance_m"] = (None if None in (row["lat"], row["lon"]) else
                             round(haversine_km(lat, lon, row["lat"], row["lon"]) * 1000.0))
        features.append(row)
    # the service answers in its own order: a row without a place comes last
    features.sort(key=lambda row: (row["distance_m"] is None, row["distance_m"] or 0))
    result = {"source": "panoramax", "count": len(features),
              "contributors": len(contributors - {""}), "features": features}
    if out:
        result.update(save(features[:max(0, min(limit, SAVE_MAX))], out), out=out)
        if len(features) > SAVE_MAX:
            result["note"] = f"thumbnails of the nearest {SAVE_MAX} pictures only"
    return result


def save(rows, out):
    """Download each row's thumbnail into ``out``: a row that got one names its ``file``, a
    failed one its ``download_error`` and nothing else is lost. HTTP 429 ends the downloads
    at once (``stopped`` tells the Retry-After): the service asks to back off, and may ban."""
    os.makedirs(out, exist_ok=True)
    told = {"saved": 0}
    names = set()
    for index, row in enumerate(rows):
        url = str(row["thumb"] or "")
        if not url.startswith("https://"):  # the answer is data: no file:// is opened
            row["download_error"] = "no https link to a thumbnail"
            continue
        name = str(row["id"])  # also data: only a plain id becomes a file name, and once
        if not re.fullmatch(r"[\w-]{1,80}", name) or name in names:
            name = f"picture_{index:02d}"
        names.add(name)
        try:
            if index:
                time.sleep(PAUSE_S)
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with _open(request) as response:
                data = response.read(SAVE_MAX_BYTES + 1)
            if len(data) > SAVE_MAX_BYTES:
                raise ValueError("too large for a thumbnail")
            if not data.startswith(b"\xff\xd8\xff"):  # an error page is no picture to compare
                raise ValueError("not a JPEG picture")
            row["file"] = write_upright(os.path.join(out, f"{name}.jpg"), data)
            told["saved"] += 1
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = exc.headers.get("Retry-After") if exc.headers else None
                told["stopped"] = (
                    f"HTTP 429 (too many requests) from {urllib.parse.urlsplit(url).netloc}"
                    f"{f', Retry-After: {wait}' if wait else ''}: {len(rows) - index} of "
                    f"{len(rows)} thumbnails were not fetched, ask again later")
                break
            row["download_error"] = f"HTTP {exc.code}"
        except Exception as exc:  # a dead link costs its own row
            row["download_error"] = str(exc)[:80]
    return told
