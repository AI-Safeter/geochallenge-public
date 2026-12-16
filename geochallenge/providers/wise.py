"""Visual search over Wikimedia Commons with WISE (Oxford VGG, wise.wmcloud.org).

WISE indexes about 50.7 M Commons images (index built around 2023) with OpenCLIP
ViT-L-14 and answers an uploaded photo with its nearest Commons images (``distance``:
lower is closer). It is keyless and hosted on Wikimedia Cloud as a demo, with no uptime
guarantee: every failure is reported as ``{status: error}``, never raised.

A hit is a visually similar Commons photo, not a match. Its file title, its categories and
its camera geotag (looked up on the Commons API, 50 titles per call) propose places;
geotagged hits within ~300 m are grouped into clusters. Queried with a Commons photo of a
halt it returned other photos of that halt first; queried with a challenge photo it
returned similar halts elsewhere. So these are UNVERIFIED hints: verify_pair decides.

The photo is re-encoded without EXIF/GPS before it is uploaded.
"""
import json
import os
import re
import time
import urllib.parse
import uuid
from collections import Counter

from . import commons
from ..util import distance_m, write_json_atomic

WISE_SEARCH = "https://wise.wmcloud.org/search"
FEATURE_EXTRACTOR = "mlfoundations/open_clip/ViT-L-14/laion2b_s32b_b82k"
CLUSTER_M = 300
MAX_TOP = 100
NOTE = ("UNVERIFIED hints: visually similar Commons photos. Titles, categories and "
        "clusters propose places; they never confirm one (verify_pair decides).")

# Categories that say nothing about the place (hidden ones are dropped by the API call).
_GENERIC = re.compile(
    r"^(?:photographs|photos|pictures|images|files|media|videos|scans)\b"
    r"|^(?:taken|uploaded|self-published|scanned|created|shot)\b"
    r"|^(?:cc|pd|gfdl)-|licen[cs]e|copyright|attribution"
    r"|^(?:quality|featured|valued) (?:images|pictures|photos)"
    r"|^(?:pages|articles|categories|templates|users?)\b"
    r"|wiki ?loves|wikimedia|wikipedia|wikidata|wikiproject|\bcommons\b"
    r"|panoramio|flickr|geograph|mapillary|instagram"
    r"|^\d{4}(?:[-–]\d{2}){0,2}$|^\d{4}s?\b|\b\d{4}s?$"
    r"|^(?:january|february|march|april|may|june|july|august|september|october"
    r"|november|december) \d{4}"
    r"|^(?:unidentified|uncategori[sz]ed|unknown|unsorted|objects with|location)\b", re.I)
# English connector of a 'topic in region' category name (see topic_category)
_TOPIC_SPLIT = re.compile(r"\s(?:in|of|on|at|by|from|near|with|along|under|over|for|"
                          r"around|between)\s")
_MASS_TOPICS = {"transport", "architecture", "tourism", "agriculture", "history", "culture",
                "nature", "weather", "winter", "summer", "autumn", "spring", "snow", "rain",
                "fog", "night", "sunset", "sunrise", "art", "industry", "infrastructure",
                "vegetation", "flora", "fauna"}


def generic_category(name):
    return not name or bool(_GENERIC.search(name.strip()))


def file_title(filename):
    """'Haltepunkt_X.jpg' -> 'File:Haltepunkt X.jpg' (the Commons page title)."""
    name = " ".join(str(filename).replace("_", " ").split())
    return name if name.lower().startswith("file:") else "File:" + name


def page_url(title):
    return commons.PAGE + urllib.parse.quote(title.replace(" ", "_"), safe=":/(),'!*-._~")


def _multipart(field, filename, data, content_type="image/jpeg"):
    boundary = "geochal" + uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
            f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n").encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def wise_query(jpeg, top=50, timeout=90):
    """One WISE search for JPEG bytes; returns the decoded reply (raises on failure)."""
    from ..util import http_bytes, with_params
    url = with_params(WISE_SEARCH, feature_extractor_id=FEATURE_EXTRACTOR, end=int(top),
                      search_in="image")
    body, content_type = _multipart("image_file_queries", "query.jpg", jpeg)
    # one attempt: a demo service is not hammered with retries of a 3 s search
    raw = http_bytes(url, data=body, headers={"Content-Type": content_type},
                     timeout=timeout, retries=1, backoff=0)
    return json.loads(raw.decode("utf-8", "replace"))


def parse_reply(reply, top=50):
    """Ranked rows {rank, distance, media_id, title, url} from a WISE search reply."""
    results = (reply or {}).get("image_results")
    if not isinstance(results, dict):
        raise ValueError("WISE reply without image_results")
    images = results.get("images") or {}
    vectors = sorted((vector for vector in results.get("vectors") or []
                      if isinstance(vector, dict) and vector.get("distance") is not None),
                     key=lambda vector: float(vector["distance"]))
    rows, seen = [], set()
    for vector in vectors:
        media_id = str(vector.get("media_id"))
        filename = (images.get(media_id) or {}).get("filename")
        if not filename or media_id in seen:
            continue
        seen.add(media_id)
        title = file_title(filename)
        rows.append({"rank": len(rows) + 1, "distance": round(float(vector["distance"]), 3),
                     "media_id": media_id, "title": title, "url": page_url(title)})
        if len(rows) >= top:
            break
    return rows


def topic_category(name):
    """'Gray sky in Saxony', 'Railway stations in Saxony', 'Rolling stock of TER': a topic
    in a region, not a place. A proper name before the connector ('Bahnhof Weißenkirchen in
    der Wachau') or none at all ('Haltepunkt Testau-Kühlmühle') is a place name."""
    head = _TOPIC_SPLIT.split(name or "", maxsplit=1)
    if len(head) < 2:
        return False
    words = head[0].split()
    if len(words) == 1:  # 'Trains in Austria' is a topic, 'Kirchberg in Tirol' a place
        word = words[0].lower()
        return word in _MASS_TOPICS or (word.endswith("s") and not word.endswith(("ss", "us")))
    return bool(words) and not any(char.isupper() for word in words[1:] for char in word)


def _rank_key(counts, global_counts):
    # places before topics; then the most common in the group; then the rarer over all hits
    # (more specific); then the longer, more descriptive name
    return lambda name: (topic_category(name), -counts[name], global_counts.get(name, 0),
                         -len(name))


def _title_name(title):
    from ..sites import clean_title
    return clean_title(title)


def _name_for(counts, global_counts, title):
    """(name, source): best place category, else the cleaned file title, else a topic."""
    ordered = sorted(counts, key=_rank_key(counts, global_counts))
    if ordered and not topic_category(ordered[0]):
        return ordered[0], "category"
    name = _title_name(title)
    if name:
        return name, "title"
    return (ordered[0], "category") if ordered else (None, None)


def cluster_hits(rows, radius_m=CLUSTER_M):
    """Geotagged rows grouped within ``radius_m`` of the group's best-ranked member."""
    global_counts = Counter(name for row in rows for name in row.get("categories") or [])
    groups = []
    for row in rows:
        if row.get("lat") is None:
            continue
        for group in groups:
            anchor = group[0]
            if distance_m(anchor["lat"], anchor["lon"], row["lat"], row["lon"]) <= radius_m:
                group.append(row)
                break
        else:
            groups.append([row])
    clusters = []
    for group in groups:
        counts = Counter(name for row in group for name in row.get("categories") or [])
        name, source = _name_for(counts, global_counts, group[0]["title"])
        top = sorted(counts, key=_rank_key(counts, global_counts))[:5]
        clusters.append({
            "name": name, "name_source": source, "count": len(group),
            "best_rank": group[0]["rank"], "best_distance": group[0]["distance"],
            "lat": round(sum(row["lat"] for row in group) / len(group), 6),
            "lon": round(sum(row["lon"] for row in group) / len(group), 6),
            "ranks": [row["rank"] for row in group],
            "categories": [[category, counts[category]] for category in top],
            "files": [row["title"] for row in group[:3]]})
    clusters.sort(key=lambda cluster: (-cluster["count"], cluster["best_rank"]))
    return clusters


def place_names(clusters, rows, limit=20):
    """Names for the agent and `sites`: clusters of >= 2 geotagged hits, then one name per
    hit in rank order (its best place category, else its cleaned file title), then topic
    categories shared by >= 2 hits ('Train station platforms in Styria': a region hint)."""
    global_counts = Counter(name for row in rows for name in row.get("categories") or [])
    names, seen = [], set()

    def add(name, **info):
        key = (name or "").casefold()
        if name and key not in seen and len(names) < limit:
            seen.add(key)
            names.append({"name": name, **info})

    for cluster in clusters:
        if cluster["count"] >= 2:
            add(cluster["name"], source="cluster", count=cluster["count"],
                best_rank=cluster["best_rank"], lat=cluster["lat"], lon=cluster["lon"])
    for row in rows:
        counts = Counter(row.get("categories") or [])
        name, source = _name_for(counts, global_counts, row["title"])
        where = {"lat": row["lat"], "lon": row["lon"]} if row.get("lat") is not None else {}
        add(name, source=source, best_rank=row["rank"], **where)
    for name in sorted(global_counts, key=lambda name: -global_counts[name]):
        if global_counts[name] >= 2 and topic_category(name):
            add(name, source="topic", count=global_counts[name])
    return names


def format_table(clusters, names, limit=8):
    """Fixed-width cluster table plus the first place names, for a text-only reader."""
    header = f"{'cluster (UNVERIFIED)':40} {'n':>3} {'best':>4} {'dist':>7} {'lat,lon':>21}"
    lines = [header, "-" * len(header)]
    for cluster in clusters[:limit]:
        coords = f"{cluster['lat']:.5f},{cluster['lon']:.5f}"
        lines.append(f"{(cluster['name'] or '-')[:40]:40} {cluster['count']:3d} "
                     f"{cluster['best_rank']:4d} {cluster['best_distance']:7.2f} {coords:>21}")
    if not clusters:
        lines.append("(no geotagged hits)")
    unclustered = [entry["name"] for entry in names if entry["source"] != "cluster"][:10]
    if unclustered:
        lines.append("names: " + "; ".join(unclustered))
    return "\n".join(lines)


def _save(out_dir, result):
    path = os.path.join(out_dir, "wise.json")
    write_json_atomic(path, result, ensure_ascii=False)
    return {**result, "json": path}


def search(image, out_dir, top=50, query=None, fetch=None):
    """WISE visual search of ``image``; writes OUT/wise.json and returns it.

    ``query`` (JPEG bytes, top -> reply) and ``fetch`` (Commons API) are injectable for
    tests. Never raises for network or reply problems: {status: error, error}."""
    from .ris_lens import _jpeg_bytes
    os.makedirs(out_dir, exist_ok=True)
    top = max(1, min(int(top), MAX_TOP))
    started = time.time()
    try:
        jpeg = _jpeg_bytes(image)  # re-encoded: no EXIF/GPS leaves the machine
        reply = (query or wise_query)(jpeg, top)
        rows = parse_reply(reply, top)
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as exc:
        return _save(out_dir, {"status": "error", "engine": "wise",
                               "error": f"{type(exc).__name__}: {exc}"[:300]})
    query_seconds = round(time.time() - started, 2)
    commons_error = None
    try:
        meta = commons.file_metadata([row["title"] for row in rows], fetch=fetch)
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError) as exc:
        meta, commons_error = {}, f"{type(exc).__name__}: {exc}"[:300]
    for row in rows:
        info = meta.get(row["title"]) or {}
        row["lat"], row["lon"] = info.get("lat"), info.get("lon")
        row["categories"] = [name for name in info.get("categories") or []
                             if not generic_category(name)]
        if info.get("missing"):
            row["missing"] = True
    clusters = cluster_hits(rows)
    names = place_names(clusters, rows)
    from ..util import file_digest
    result = {"status": "ok", "engine": "wise", "feature_extractor": FEATURE_EXTRACTOR,
              "image_sha1": file_digest(image),  # sites skips another photo's results
              "query_seconds": query_seconds,
              "commons_seconds": round(time.time() - started - query_seconds, 2),
              "geotagged": sum(1 for row in rows if row.get("lat") is not None),
              "table": format_table(clusters, names), "clusters": clusters,
              "place_names": names, "rows": rows, "note": NOTE}
    if commons_error:
        result["commons_error"] = commons_error
    return _save(out_dir, result)
