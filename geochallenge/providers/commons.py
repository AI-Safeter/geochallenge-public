"""Wikimedia Commons API client shared by `commons`, `sites`, `corridor`, `refphotos`, `wise`.

Geosearch, category and title-search file lists (thumb URLs), coordinates and categories
of file titles in batches, licence/author attribution and the structured-data camera
pose. Each call goes through ``fetch(url, params) -> reply``: util.polite_json by default
(per-host request spacing, 429 back-off); `commons` and `refphotos` pass patient_json,
corridor its disk-cached fetch, and tests pass stubs. Each caller picks its own
prop/iiprop/width: corridor's cache key is the request URL, so its parameters and their
order must stay as they are.
"""
import html
import re
import time
import urllib.parse

from .. import util

API = "https://commons.wikimedia.org/w/api.php"
PAGE = "https://commons.wikimedia.org/wiki/"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"  # sister project, same polite layer
TITLES_PER_CALL = 50         # MediaWiki limit for anonymous clients
TITLE_CHARS_PER_CALL = 6000  # encoded titles per GET, far under URL length limits
# MediaWiki errors that say "later", not "no": cirrussearch-too-busy-error came back for
# 8 of ~38 sites in one run (Dec 2026), each one a site nobody could rule out
TRANSIENT_API_ERRORS = {"cirrussearch-too-busy-error", "maxlag", "ratelimited", "readonly"}
API_RETRY_DELAYS = (2.0, 5.0, 10.0)
_TAG = re.compile(r"<[^>]+>")
_IMAGE_TITLE = re.compile(r"\.(jpe?g|png|webp)$", re.I)


def _clean(value):
    if not value:
        return None
    text = html.unescape(_TAG.sub(" ", str(value)))
    return re.sub(r"\s+", " ", text).strip() or None


def _short(text, limit=80):
    if not text:
        return None
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _series_key(title):
    """Base title of a photo series: 'X 2', 'X (2)', 'X_02' all collapse to 'x'."""
    base = re.sub(r"\.\w+$", "", title or "")  # drop the extension
    return re.sub(r"[\s_\-]*\(?\d+\)?$", "", base.lower())


def _coord(page, meta):
    coords = page.get("coordinates") or []
    if coords:
        return coords[0].get("lat"), coords[0].get("lon")
    try:
        return (float(meta.get("GPSLatitude", {}).get("value")),
                float(meta.get("GPSLongitude", {}).get("value")))
    except (TypeError, ValueError):
        return None, None


# ---------------------------------------------------------------- requests and replies

def patient_json(url, params):
    """util.polite_json; a busy backend is asked again after each of API_RETRY_DELAYS. For a
    command that asks once: `sites` and `ris` ask about many files, one after the other."""
    for delay in (*API_RETRY_DELAYS, None):
        data = util.polite_json(url, params)
        if delay is None or util._api_error_code(data) not in TRANSIENT_API_ERRORS:
            return data
        time.sleep(delay)


def query(params, fetch=None):
    """One Commons API GET: ``fetch(API, params)``, util.polite_json by default."""
    return (fetch or util.polite_json)(API, params)


def error_text(data):
    """What a MediaWiki error reply says."""
    error = data["error"]
    return (": ".join(str(error[key]) for key in ("code", "info") if error.get(key))
            if isinstance(error, dict) else str(error))


def raise_api_error(data):
    """A MediaWiki error reply (maxlag, rate limit) is a failed call, not an empty answer."""
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError("Commons API error: " + error_text(data))


def pages(data):
    """The ``query.pages`` of a reply ({} when absent; a list with formatversion=2)."""
    return (data.get("query") or {}).get("pages") or {}


def geosearch_params(lat, lon, radius, limit, prop, iiprop, width=1280):
    """Parameters of a geosearch for files (namespace 6) with imageinfo at ``width`` px."""
    return {"action": "query", "format": "json", "generator": "geosearch",
            "ggscoord": f"{lat}|{lon}", "ggsradius": int(radius), "ggsnamespace": 6,
            "ggslimit": limit, "prop": prop, "iiprop": iiprop, "iiurlwidth": width}


def title_batches(titles):
    """Titles in groups of at most TITLES_PER_CALL and TITLE_CHARS_PER_CALL encoded chars."""
    batch, size = [], 0
    for title in titles:
        length = len(urllib.parse.quote(title)) + 3
        if batch and (len(batch) >= TITLES_PER_CALL or size + length > TITLE_CHARS_PER_CALL):
            yield batch
            batch, size = [], 0
        batch.append(title)
        size += length
    if batch:
        yield batch


# ---------------------------------------------------------------- file lists

def geosearch(lat, lon, radius=300, limit=30):
    """Geotagged photos near a point with description, licence, distance and bearing
    (the `commons` command); near-duplicate photo series collapse to the closest."""
    data = query(geosearch_params(lat, lon, radius, limit, "imageinfo|coordinates",
                                  "url|extmetadata|size"), patient_json)
    raise_api_error(data)
    items = []
    for page in pages(data).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        plat, plon = _coord(page, meta)
        item = {
            "title": page.get("title"),
            "url": info.get("thumburl") or info.get("url"),  # one URL only
            "size": [info.get("width"), info.get("height")],
            "description": _short(_clean(meta.get("ImageDescription", {}).get("value"))),
            "license": meta.get("LicenseShortName", {}).get("value"),
            "artist": _clean(meta.get("Artist", {}).get("value")),
            "lat": plat, "lon": plon,
        }
        if plat is not None and plon is not None:
            item["distance_m"] = round(util.distance_m(lat, lon, plat, plon), 1)
            item["bearing"] = round(util.bearing_deg(lat, lon, plat, plon), 1)
        items.append(item)
    items.sort(key=lambda item: (item.get("distance_m") is None,
                                 item.get("distance_m") or 0.0,
                                 item["title"] or ""))
    collapsed, seen = [], {}
    for item in items:  # collapse near-duplicate series, keep the closest
        key = _series_key(item["title"])
        if key in seen and item.get("distance_m") is not None and abs(
                item["distance_m"] - seen[key]) <= 200:
            continue
        seen.setdefault(key, item.get("distance_m") or 0.0)
        collapsed.append(item)
    return collapsed


def _thumbs(found):
    """{title, url, size} of the pages that have a URL."""
    items = []
    for page in found.values():
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("thumburl") or info.get("url"):
            items.append({"title": page.get("title"),
                          "url": info.get("thumburl") or info.get("url"),
                          "size": [info.get("width"), info.get("height")]})
    return items


def geosearch_thumbs(lat, lon, radius=1500, limit=10):
    """Geotagged files near a point as {title, url, size} (`sites` references); raises on
    an API error reply (ratelimited, busy search backend): no files is not "none there"."""
    data = query(geosearch_params(lat, lon, radius, limit, "imageinfo", "url|size"))
    raise_api_error(data)
    return _thumbs(pages(data))


def search_thumbs(name, limit=8):
    """Files whose title matches a site name (`sites` fallback when geosearch is empty);
    raises on an API error reply."""
    data = query({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": name, "gsrnamespace": 6, "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|size", "iiurlwidth": 1280})
    raise_api_error(data)
    return _thumbs(pages(data))


def _image_items(found):
    """JPEG/PNG/WebP pages as {title, url, lat, lon, license, artist}."""
    items = []
    for page in (found or {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("thumburl") or info.get("url")
        if not url or not _IMAGE_TITLE.search(page.get("title", "")):
            continue
        meta = info.get("extmetadata") or {}
        lat, lon = _coord(page, meta)
        items.append({"title": page.get("title"), "url": url, "lat": lat, "lon": lon,
                      "license": (meta.get("LicenseShortName") or {}).get("value"),
                      "artist": _clean((meta.get("Artist") or {}).get("value"))})
    return items


def geosearch_images(lat, lon, radius=300, limit=6, fetch=None):
    """Image files within ``radius`` m (`corridor` references); raises on an API error.

    No extmetadata: it made each call ~3 s and hit 429, so licence and author come from
    `attribution`, for the photos a result reports."""
    data = query(geosearch_params(lat, lon, radius, limit, "imageinfo|coordinates", "url"),
                 fetch)
    raise_api_error(data)
    return _image_items(pages(data))


def category_images(category, limit=6, fetch=None):
    """Image files of ``Category:<category>``; raises on an API error."""
    data = query({
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": "Category:" + category, "gcmtype": "file", "gcmlimit": limit,
        "prop": "imageinfo|coordinates", "iiprop": "url", "iiurlwidth": 1280}, fetch)
    raise_api_error(data)
    return _image_items(pages(data))


# ---------------------------------------------------------------- facts about titles

def attribution(titles, fetch=None):
    """{title: (license, artist)} for Commons files, 50 titles per request."""
    out = {}
    titles = [t for t in dict.fromkeys(titles) if t]
    for start in range(0, len(titles), 50):
        data = query({
            "action": "query", "format": "json", "titles": "|".join(titles[start:start + 50]),
            "prop": "imageinfo", "iiprop": "extmetadata",
            "iiextmetadatafilter": "LicenseShortName|Artist"}, fetch)
        for page in pages(data).values():
            meta = ((page.get("imageinfo") or [{}])[0]).get("extmetadata") or {}
            out[page.get("title")] = ((meta.get("LicenseShortName") or {}).get("value"),
                                      _clean((meta.get("Artist") or {}).get("value")))
    return out


def file_metadata(titles, fetch=None, max_continue=5):
    """{title: {lat, lon, categories, missing}} for Commons file titles.

    Non-hidden categories and the primary (camera) coordinate, per title_batches; the
    per-request limits (cllimit/colimit default to 10 in total) are lifted and
    continuation is followed. Titles are mapped back through normalisation and redirects.
    Raises RuntimeError on an API error reply.
    """
    meta = {}
    for batch in title_batches(list(dict.fromkeys(titles))):
        params = {"action": "query", "format": "json", "formatversion": 2,
                  "titles": "|".join(batch), "prop": "coordinates|categories",
                  "colimit": "max", "cllimit": "max", "clshow": "!hidden", "redirects": 1}
        alias = {}
        for _ in range(max_continue):
            data = query(params, fetch)
            raise_api_error(data)
            reply = data.get("query") or {}
            for step in (reply.get("normalized") or []) + (reply.get("redirects") or []):
                alias[step.get("to")] = step.get("from")
            found = reply.get("pages") or []
            for page in found.values() if isinstance(found, dict) else found:
                title = page.get("title")
                for _hop in range(3):  # redirect target -> normalised -> title as sent
                    if title in alias and alias[title] != title:
                        title = alias[title]
                entry = meta.setdefault(title, {"lat": None, "lon": None, "categories": []})
                if "missing" in page or "invalid" in page:
                    entry["missing"] = True
                for coords in page.get("coordinates") or []:
                    if (entry["lat"] is None and coords.get("lat") is not None
                            and coords.get("lon") is not None):
                        entry["lat"], entry["lon"] = float(coords["lat"]), float(coords["lon"])
                for category in page.get("categories") or []:
                    name = str(category.get("title") or "").split(":", 1)[-1].strip()
                    if name and name not in entry["categories"]:
                        entry["categories"].append(name)
            if not data.get("continue"):
                break
            params = {**params, **data["continue"]}
    return meta


def camera_pose(titles, fetch=None):
    """{title: {pov: (lat, lon), heading}} from the files' structured data: camera
    point-of-view coordinates (P1259) and heading (P7787), one wbgetentities call."""
    out = {}
    if not titles:
        return out
    data = query({"action": "wbgetentities", "format": "json", "sites": "commonswiki",
                  "titles": "|".join(titles), "props": "claims|sitelinks"}, fetch)
    for entity in (data.get("entities") or {}).values():
        title = ((entity.get("sitelinks") or {}).get("commonswiki") or {}).get("title")
        if not title:
            continue
        claims = entity.get("claims") or {}
        entry = {}
        for pid, key in (("P1259", "pov"), ("P7787", "heading")):
            values = claims.get(pid) or []
            if not values:
                continue
            try:
                value = values[0]["mainsnak"]["datavalue"]["value"]
            except (KeyError, IndexError, TypeError):
                continue
            if pid == "P1259" and isinstance(value, dict):
                entry[key] = (value["latitude"], value["longitude"])
            elif pid == "P7787":
                entry[key] = float(value["amount"] if isinstance(value, dict) else value)
        out[title] = entry
    return out
