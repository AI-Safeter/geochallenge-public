"""Candidate-site pipeline: reverse image search -> place names -> geocode ->
Commons photos -> visual match, printed as one ranked table.

This is the "hands" step of the agent workflow: a text-only agent cannot read
the Yandex page, so this module extracts the place names that appear in result
titles, Yandex tags and Commons links, geocodes them (Nominatim plus
Wikidata/Commons coordinates), fetches geotagged Commons photos near each site
and ranks every photo against the query with ``match --backend auto``.

Network use is deliberately polite (util.polite_get): one request per second per
host, explicit HTTP 429 back-off with Retry-After, and a persistent geocode cache.
"""
import html as _html
import json
import os
import re
import urllib.parse

from . import util
from .names import strip_title
from .providers import commons, nominatim
from .util import CACHE_ROOT, file_digest, haversine_km, write_upright

# Titles that carry no place information on their own.
_GENERIC_TITLES = {
    "google haritalar", "google maps", "google earth", "yandex images",
    "yandex", "wikimedia commons", "wikipedia", "wikivoyage", "pinterest",
    "youtube", "facebook", "instagram", "flickr", "shutterstock", "alamy",
    "dreamstime", "istock", "getty images", "adobe stock", "stock photo",
    "image", "photo", "travel guide", "what is a broch",
}
# Words that carry no place information when scoring a site name.
STOPWORDS = {
    "the", "and", "for", "from", "with", "this", "that", "into", "near", "over",
    "full", "image", "images", "photo", "photos", "view", "views", "stock",
    "gallery", "panoramic", "panorama", "search", "attraction", "attractions",
    "wikipedia", "wikimedia", "commons", "file", "category", "media", "map",
    "maps", "google", "yandex", "haritalar", "travel", "guide", "interior",
    "exterior", "ruins", "ruin", "which", "what", "project", "summer", "winter",
}
_BRACKETS = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_NUMBER_RUN = re.compile(r"\b\d{2,}\b")
_IMAGE_SIZE = re.compile(r"^\d+\s*[x×]\s*\d+$")
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+")
_TITLE_FIELD = re.compile(r'"title"\s*:\s*"((?:[^"\\]|\\.){2,200})"')
_DESC_FIELD = re.compile(r'"description"\s*:\s*"((?:[^"\\]|\\.){2,300})"')
_COMMONS_LINK = re.compile(
    r"commons\.wikimedia\.org/wiki/((?:File|Category):[^\"&<> ?]+)")

# --------------------------------------------------------------------------
# RIS page parsing and place-name extraction

def _saved_search(out, name, image=None):
    """The successful search saved as OUT/<name>/<name>.json or ../<name>/<name>.json.

    A file stamped with another photo's digest is skipped: a reused output folder must
    not mix the previous photo's names into this one."""
    out = os.path.abspath(out)  # a relative "sites" must not look in ./lens
    digest = None
    for saved in (os.path.join(out, name, name + ".json"),
                  os.path.join(os.path.dirname(out.rstrip("/")), name, name + ".json")):
        try:
            with open(saved, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            continue
        if data.get("status") != "ok":
            continue
        if data.get("image_sha1") and image:
            if digest is None:
                try:
                    digest = file_digest(image)
                except OSError:
                    digest = ""
            if data["image_sha1"] != digest:
                continue
        return data
    return None


def _lens_rows(out, image=None):
    """Rows of a Google search saved by `lens` next to this run (OUT/lens or ../lens)."""
    data = _saved_search(out, "lens", image) or {}
    return [{"title": row.get("title"), "description": None, "url": row.get("url")}
            for row in data.get("rows") or [] if row.get("title")]


def _wise_rows(out, image=None, limit=30):
    """One row per WISE hit saved by `wise` next to this run (OUT/wise or ../wise).

    Title = the Commons file name, description = its place-like categories, like a
    Yandex row; a place named by several hits therefore earns support like any other
    name. No url: the hits are lookalikes, their own geotags are not this photo's."""
    data = _saved_search(out, "wise", image) or {}
    rows = []
    for hit in data.get("rows") or []:
        if not hit.get("title") or hit.get("missing"):
            continue
        rows.append({"title": hit["title"],
                     "description": ", ".join((hit.get("categories") or [])[:3]) or None,
                     "url": None})
    return rows[:limit]


_VIEWER_REGION = re.compile(r'"geolocation":\{"region":"([^"]+)"')


def ris_rows_from_html(page):
    """Title/description/url entries embedded in a saved Yandex page.

    Yandex embeds the viewer's own region ("geolocation" and a footer link titled e.g.
    "Seoul"); that title says where the searcher is, not where the photo is: dropped."""
    text = _html.unescape(page or "")
    region = _VIEWER_REGION.search(text)
    viewer = region.group(1).casefold() if region else None
    rows = []
    for match in _TITLE_FIELD.finditer(text):
        try:
            title = json.loads('"' + match.group(1) + '"')
        except json.JSONDecodeError:
            title = match.group(1)
        if viewer and str(title).strip().casefold() == viewer:
            continue
        rows.append({"title": title, "description": None, "url": None})
    descriptions = []
    for match in _DESC_FIELD.finditer(text):
        try:
            descriptions.append(json.loads('"' + match.group(1) + '"'))
        except json.JSONDecodeError:
            descriptions.append(match.group(1))
    for row, description in zip(rows, descriptions):
        row["description"] = description
    for match in _COMMONS_LINK.finditer(text):
        raw = urllib.parse.unquote(match.group(1)).replace("_", " ")
        rows.append({"title": raw, "description": None,
                     "url": "https://commons.wikimedia.org/wiki/" + match.group(1)})
    return rows


def clean_title(title):
    """A searchable place phrase from a result title, or None."""
    if not title:
        return None
    text = strip_title(_html.unescape(str(title)).strip())
    text = _BRACKETS.sub(" ", text)
    text = _NUMBER_RUN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" -–|,.")
    if not text or _IMAGE_SIZE.match(text):
        return None
    lowered = text.lower()
    if lowered in _GENERIC_TITLES or len(text) < 3:
        return None
    if lowered.startswith(("search for", "search -", "yandex", "full image",
                           "show more", "similar images", "image search",
                           "find images", "related images")):
        return None
    words = _WORD.findall(text)
    if len(words) < 1:
        return None
    if len(words) > 7:
        text = " ".join(text.split()[:7])
        words = words[:7]
    if all(word.lower() in _GENERIC_TITLES for word in words):
        return None
    if not distinctive_tokens(text):  # only generic words: nothing to geocode
        return None
    return text


def extract_place_queries(rows, limit=20):
    """Ranked, de-duplicated place queries from RIS rows.

    Titles and descriptions are cleaned into searchable phrases, de-duplicated
    case-insensitively and capped at ``limit``.
    """
    seen, queries = set(), []
    for row in rows:
        for raw in (row.get("title"), row.get("description")):
            phrase = clean_title(raw)
            if not phrase:
                continue
            key = phrase.lower()
            if key in seen:
                continue
            seen.add(key)
            queries.append({"query": phrase,
                            "source": "title" if raw is row.get("title") else "description",
                            "url": row.get("url")})
            if len(queries) >= limit:
                return queries
    return queries


def distinctive_tokens(text):
    """Lower-case content words of a phrase (generic words dropped)."""
    return [word.lower() for word in _WORD.findall(text or "")
            if len(word) >= 3 and word.lower() not in STOPWORDS]


def simplify_query(text, max_variants=4):
    """Search variants of a noisy phrase, longest first.

    'Testfield Tower Walk & Example Village Ruins' also tries 'Testfield Tower Walk',
    'Testfield Tower' and 'Testfield'.
    """
    variants = [text.strip()]
    for separator in (" & ", " | ", ", ", " - ", " – "):
        if separator in text:
            variants.append(text.split(separator)[0].strip())
    words = text.split()
    for size in (4, 3, 2):
        if len(words) > size:
            variants.append(" ".join(words[:size]))
    out, seen = [], set()
    for variant in variants:
        key = variant.lower()
        if variant and key not in seen:
            seen.add(key)
            out.append(variant)
    return out[:max_variants]


def support_score(site, rows):
    """How many RIS rows mention this site's distinctive name tokens."""
    tokens = set(distinctive_tokens(site.get("name") or ""))
    for name in site.get("names") or []:
        tokens.update(distinctive_tokens(name))
    if not tokens:
        return 0
    support = 0
    for row in rows:
        text = " ".join(str(row.get(key) or "") for key in ("title", "description")).lower()
        if any(token in text for token in tokens):
            support += 1
    return support


def rank_candidates(sites, rows, limit=6):
    """Rank merged sites by RIS support, then votes; keep one hit per name.

    A site needs RIS support (or a Commons source, or several geocodes) to compete.
    """
    for site in sites:
        label = (site.get("label") or "").split(",")[0].strip()
        if label and 3 <= len(label) <= 60:
            site["name"] = label
        site["support"] = support_score(site, rows)
    ordered = sorted(sites, key=lambda site: (-site["support"], -site["votes"],
                                             len(site["name"])))
    eligible = [site for site in ordered
                if site["support"] >= 2 or site["votes"] >= 2
                or "commons" in (site.get("sources") or [])]
    ordered = eligible or ordered
    out, seen = [], set()
    for site in ordered:
        key = site["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(site)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------
# Geocoding (Nominatim + Wikidata/Commons coordinates), cached on disk

class GeocodeCache:
    def __init__(self, path="geocode_cache.json"):
        # the checkout's own folder, which the runs of a benchmark share; a plugin has none
        folder = CACHE_ROOT if os.path.isdir(CACHE_ROOT) else util.cache_dir()
        self.path = os.path.join(folder, path)
        try:
            with open(self.path) as handle:
                self.data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            self.data = {}

    def get(self, query):
        return self.data.get(query.lower())

    def put(self, query, hits):
        self.data[query.lower()] = hits
        try:
            with open(self.path, "w") as handle:
                json.dump(self.data, handle, indent=0)
        except OSError:
            pass


def geocode(query, cache=None, limit=3):
    """Nominatim search for a place phrase; [] when nothing is found."""
    cache = cache or GeocodeCache()
    key = f"{query}|{limit}"  # a list cut at 1 hides the namesakes from a later question
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        data = nominatim.search(query, limit=limit)
    except (RuntimeError, OSError, ValueError):
        return util.no_answer("Nominatim")  # not cached: a later call asks again
    if not isinstance(data, list):
        return util.no_answer("Nominatim")  # an error object: not cached either
    hits = []
    for row in data:
        try:
            lat, lon = float(row["lat"]), float(row["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        hits.append({"query": query, "lat": lat, "lon": lon,
                     "label": row.get("display_name"), "source": "nominatim",
                     "type": row.get("type"), "class": row.get("class"),
                     "importance": row.get("importance")})
    cache.put(key, hits)
    return hits


NON_PLACE_CLASSES = {"shop", "office", "amenity", "company", "craft",
                     "healthcare", "emergency"}


def geocode_name(query, cache=None, limit=5, photon=False):
    """Geocode a free-form place name (Nominatim, then Wikidata coordinates).

    ``photon``: when both find nothing, ask Photon, a typo-tolerant OSM search for names
    read by OCR (`geocode-name` turns it on; the RIS name table does not, so junk names
    stay unplaced). A Photon hit whose name differs from the query beyond case and
    diacritics has fuzzy=True.
    """
    cache = cache or GeocodeCache()
    hits = geocode(query, cache=cache, limit=limit)
    if not hits:
        hits = wikidata_coords(query, cache=cache)
    if not hits and photon:
        from .providers import photon as photon_api
        hits = photon_api.search(query, limit=limit, cache=cache)
    result = {"query": query, "count": len(hits), "hits": hits}
    if any(hit.get("fuzzy") for hit in hits):
        result["note"] = ("fuzzy: Photon returned a name that differs from the query "
                          "beyond case/diacritics; a lead to check, not a match")
    return result


def wikidata_coords(name, cache=None):
    """Coordinates of the best Wikidata entity matching ``name`` (or [])."""
    cache = cache or GeocodeCache()
    key = "wikidata:" + name
    cached = cache.get(key)
    if cached is not None:
        return cached
    hits = []
    try:
        search = util.polite_json(commons.WIKIDATA_API, {
            "action": "wbsearchentities", "search": name, "language": "en", "format": "json",
            "limit": 3})
        if "error" in search:  # API errors (rate limit) arrive as JSON: not an answer
            return util.no_answer("Wikidata")
        ids = [row["id"] for row in search.get("search", []) if row.get("id")]
        if ids:
            entities = util.polite_json(commons.WIKIDATA_API, {
                "action": "wbgetentities", "ids": "|".join(ids), "props": "claims|labels",
                "format": "json"})
            if "error" in entities:
                return util.no_answer("Wikidata")
            for qid in ids:
                entity = (entities.get("entities") or {}).get(qid) or {}
                claim = ((entity.get("claims") or {}).get("P625") or [{}])[0]
                value = (claim.get("mainsnak") or {}).get("datavalue") or {}
                coords = value.get("value") or {}
                if "latitude" in coords and "longitude" in coords:
                    label = ((entity.get("labels") or {}).get("en") or {}).get("value")
                    hits.append({"query": name, "lat": float(coords["latitude"]),
                                 "lon": float(coords["longitude"]),
                                 "label": label or name, "source": "wikidata"})
                    break
    except (RuntimeError, OSError, ValueError):
        return util.no_answer("Wikidata")  # not cached: a later call asks again
    cache.put(key, hits)
    return hits


def commons_coords(url_or_title, cache=None):
    """Coordinates of a Commons File page (or [])."""
    cache = cache or GeocodeCache()
    title = url_or_title
    if "commons.wikimedia.org/wiki/" in title:
        title = urllib.parse.unquote(title.split("/wiki/", 1)[1]).replace("_", " ")
    if title.lower().startswith("category:"):
        return []
    if not title.lower().startswith("file:"):
        title = "File:" + title
    cached = cache.get("commons:" + title)
    if cached is not None:
        return cached
    hits = []
    try:
        data = commons.query({"action": "query", "format": "json", "titles": title,
                              "prop": "coordinates"})
        if "error" in data:  # API errors (rate limit) arrive as JSON: not an answer
            return util.no_answer("Wikimedia Commons")
        for page in commons.pages(data).values():
            for coords in page.get("coordinates") or []:
                hits.append({"query": title, "lat": float(coords["lat"]),
                             "lon": float(coords["lon"]), "label": title,
                             "source": "commons"})
    except (RuntimeError, OSError, ValueError):
        return util.no_answer("Wikimedia Commons")  # not cached: a later call asks again
    cache.put("commons:" + title, hits)
    return hits


def merge_sites(hits, radius_km=8.0):
    """Cluster geocoded hits into sites; names of nearby hits are merged."""
    sites = []
    for hit in hits:
        best = None
        for site in sites:
            distance = haversine_km(site["lat"], site["lon"], hit["lat"], hit["lon"])
            if distance <= radius_km and (best is None or distance < best[0]):
                best = (distance, site)
        if best is None:
            sites.append({"name": hit["query"], "lat": hit["lat"], "lon": hit["lon"],
                          "names": [hit["query"]], "sources": [hit["source"]],
                          "votes": 1, "label": hit.get("label")})
        else:
            site = best[1]
            site["votes"] += 1
            if hit["query"] not in site["names"]:
                site["names"].append(hit["query"])
            if hit["source"] not in site["sources"]:
                site["sources"].append(hit["source"])
            # keep the shortest descriptive name as the site label
            if len(hit["query"]) < len(site["name"]):
                site["name"] = hit["query"]
    sites.sort(key=lambda site: (-site["votes"], len(site["name"])))
    return sites


# --------------------------------------------------------------------------
# Commons photos per site

def _download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    data = util.polite_get(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return write_upright(path, data)  # a Commons original may be stored sideways


def is_point_feature(hit):
    """True when a geocode hit is a specific feature, not an admin boundary."""
    if not hit:
        return False
    osm_class = (hit.get("class") or "").lower()
    osm_type = (hit.get("type") or "").lower()
    if osm_class == "boundary":
        return False
    if osm_type in ("administrative", "country", "state", "region", "county",
                    "province", "district"):
        return False
    return True


def _slug(text, limit=60):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:limit] or "site"


def site_photos(site, out_dir, per_site=8, radius=1500):
    """Download up to ``per_site`` Commons photos for a site; returns paths.

    A Commons API error reply raises (the caller records ``photo_error``); files listed
    but none downloaded set ``photo_error`` here: either way the site went unscored, it
    is not a site without photos."""
    items = commons.geosearch_thumbs(site["lat"], site["lon"], radius=radius, limit=per_site)
    if not items:
        items = commons.search_thumbs(site["name"], limit=per_site)
    paths, tried, last = [], 0, None
    folder = os.path.join(out_dir, "sites", _slug(site["name"]))
    for index, item in enumerate(items[:per_site]):
        if not item.get("url"):
            continue
        ext = os.path.splitext(urllib.parse.urlparse(item["url"]).path)[1] or ".jpg"
        path = os.path.join(folder, f"{index:02d}{ext}")
        tried += 1
        try:
            paths.append(_download(item["url"], path))
        except Exception as exc:  # HTTP 4xx/5xx, dropped connection, unwritable file
            last = exc
    site["photo_items"] = items[:per_site]
    if tried and not paths:
        site["photo_error"] = (f"none of {tried} listed photos downloaded "
                               f"({type(last).__name__}: {last})")[:200]
    return paths


# --------------------------------------------------------------------------
# Ranking and the table

def rank_sites(image, sites, backend="auto", match=None):
    """Match every site photo against the query; attach scores per site."""
    if match is None:
        from .clues.vmatch import match as match_fn
        match = match_fn
    mapping = {}
    all_images = []
    for site in sites:
        for path in site.get("photos") or []:
            mapping[path] = site
            all_images.append(path)
    if not all_images:
        return sites, {"error": "no candidate photos could be fetched"}
    rows = match(image, all_images, backend=backend)
    if isinstance(rows, dict):
        return sites, rows
    for row in rows:
        site = mapping.get(row["image"])
        if site is None:
            continue
        # Full precision: dense frac50 is accepted at 0.003, so rounding (even the row's 4-dp
        # score) can tie a true site with noise and hand the ranking back to pre-match order.
        score = row.get("frac50")
        if score is None:
            score = row.get("score")
        if score is None:
            score = row.get("inliers") or 0
        site.setdefault("scores", []).append({"image": row["image"],
                                             "score": float(score),
                                             "inliers": row.get("inliers"),
                                             "verdict": row.get("verdict"),
                                             "backend": row.get("backend")})
    for site in sites:
        # best reference first: verify_sites runs verify_pair on the head of this list
        (site.get("scores") or []).sort(key=lambda entry: -entry["score"])
        scores = [entry["score"] for entry in site.get("scores") or []]
        site["best"] = scores[0] if scores else 0.0
        site["second"] = scores[1] if len(scores) > 1 else 0.0
        site["within_margin"] = (round(site["best"] / site["second"], 2)
                                 if site["second"] else None)
    ranked = sorted(sites, key=lambda site: -site.get("best", 0))
    for index, site in enumerate(ranked):
        next_best = ranked[index + 1].get("best", 0) if index + 1 < len(ranked) else 0
        site["margin_next"] = round(site["best"] / next_best, 2) if next_best else None
    return ranked, {"rows": len(rows), "matched_images": len(rows)}


def verify_sites(query, sites, max_refs=3, rival_refs=1, rivals=3, session=None, unplaced=0):
    """verify_pair the winning site's references and a few rivals'.

    A site is confirmed only when verify_pair is true for >= 2 of its
    references and no other site has a reference above the weak band
    (frac50 > 0.001). A rival that could not be scored (matcher error, a
    Commons photo fetch that failed, or no reference photo at all) is not a
    rival at noise level: it is
    listed in the winner's ``rival_errors`` and the winner stays unverified,
    as a corridor matcher error makes a FOUND partial. So do ``unplaced`` place
    lookups that got no answer: the true place may be the one not in the table.
    One MatchSession is reused for every pair.
    """
    from .clues.verify import verify_failed, verify_pair
    from .clues.vmatch import FRAC50_NEGATIVE_MAX
    if not sites:
        return sites
    own = session is None
    if own:
        from .clues.deepmatch import MatchSession
        session = MatchSession(query)
    try:
        for site in sites[:1 + rivals]:
            wanted = max_refs if site is sites[0] else rival_refs
            checks = []
            for entry in (site.get("scores") or [])[:wanted]:
                outcome = verify_pair(query, entry["image"], session=session)
                checks.append({"image": entry["image"],
                               "same_place": outcome.get("same_place"),
                               "score": outcome.get("score"),
                               "frac50": outcome.get("frac50"),
                               "band": outcome.get("band"),
                               "reasons": (outcome.get("reasons") or [])[:3],
                               **({"matcher_error": True} if verify_failed(outcome) else {})})
            site["verify"] = checks
            site["verified_refs"] = sum(1 for check in checks if check["same_place"])
        winner = sites[0]
        rival_checks = [check for site in sites[1:1 + rivals] for check in site.get("verify") or []]
        rival_max = max([check.get("frac50") or 0.0 for check in rival_checks], default=0.0)
        # verify_pair reports frac50 at 4 dp (0.00104 -> 0.001); its band is set on the exact value
        rival_weak = any(check.get("band") in ("weak", "same") for check in rival_checks)
        # unscored rivals: a failed matcher call reads as frac50 0, a failed photo fetch or a
        # site Commons gave no photo of as a site without references; none rules it out
        rival_errors = [f"{site.get('name')}: photo fetch failed ({str(site['photo_error'])[:80]})"
                        for site in sites[1:] if site.get("photo_error")]
        rival_errors += [f"{site.get('name')}: no reference photos, unscored"
                         for site in sites[1:]
                         if not site.get("photo_error") and not site.get("scores")]
        rival_errors += [f"{site.get('name')}: matcher failed "
                         f"({str((check.get('reasons') or ['?'])[0])[:80]})"
                         for site in sites[1:1 + rivals] for check in site.get("verify") or []
                         if check.get("matcher_error")]
        if unplaced:
            rival_errors.append(f"{unplaced} place lookups got no answer: a site may be missing")
        winner["rival_frac50_max"] = round(rival_max, 5)
        if rival_errors:
            winner["rival_errors"] = rival_errors
        else:
            winner.pop("rival_errors", None)
        winner["verified"] = (winner["verified_refs"] >= 2 and not rival_errors
                              and rival_max <= FRAC50_NEGATIVE_MAX and not rival_weak)
    finally:
        if own:
            session.close()
    return sites


def format_table(sites, limit=12):
    """Fixed-width table: site, n refs, best, second, coordinates, margin to next."""
    header = (f"{'site':34} {'n':>3} {'best':>9} {'second':>9} "
              f"{'lat,lon':>19} {'margin':>7} {'vf':>11}")
    lines = [header, "-" * len(header)]
    for site in sites[:limit]:
        coords = f"{site['lat']:.4f},{site['lon']:.4f}"
        margin = site.get("margin_next")
        references = len(site.get("scores") or [])
        checks = site.get("verify") or []
        if checks:
            accepted = sum(1 for check in checks if check.get("same_place"))
            max_frac = max((check.get("frac50") or 0.0) for check in checks)
            vf = f"{accepted}/{len(checks)} {max_frac:.4f}"  # 4 dp: the gate is 0.003
            if site.get("verified"):
                vf += "*"
        else:
            vf = "-"
        # 4 dp: dense frac50 scores live around the 0.003 acceptance threshold
        lines.append(f"{site['name'][:34]:34} {references:3d} {site.get('best', 0):9.4f} "
                     f"{site.get('second', 0):9.4f} {coords:>19} "
                     f"{margin if margin is not None else '-':>7} {vf:>11}")
    flagged = next((site for site in sites if site.get("rival_errors")), None)
    # why a site with >= 2 accepted references carries no marker; below 2 its vf says why
    if flagged and (flagged.get("verified_refs") or 0) >= 2:
        errors = flagged["rival_errors"]
        lines.append(f"not verified: {len(errors)} rival check(s) failed, rivals unscored: "
                     + "; ".join(errors[:3]))
    return "\n".join(lines)


def _geocode_queries(queries, limit, cache, geocoder=None):
    """(place hits, lookups used) for ``queries`` in order, until ``limit`` lookups.

    A row that links a Commons file keeps that file's geotag next to the name's
    geocode (the name lookup used to overwrite it)."""
    hits, geocoded = [], 0
    for entry in queries:
        if geocoded >= limit:
            break
        found = []
        if geocoder is not None:
            found = geocoder(entry["query"])
            geocoded += 1
        else:
            url = urllib.parse.unquote(entry.get("url") or "")
            if "commons.wikimedia.org/wiki/file:" in url.lower():
                found = list(commons_coords(entry["url"], cache=cache))
            tried = set()
            for variant in simplify_query(entry["query"]):
                if geocoded >= limit:
                    break
                if variant.lower() in tried:
                    continue
                tried.add(variant.lower())
                geocoded += 1
                named = geocode(variant, cache=cache) or wikidata_coords(variant, cache=cache)
                if named:
                    found += named
                    break
        for hit in found:
            if hit.get("class") in NON_PLACE_CLASSES:  # shops/offices are not sites
                continue
            hits.append({**hit, "query": entry["query"]})
    return hits, geocoded


def sites(image, out=None, page=None, ris_json=None, max_sites=6, per_site=8,
          radius=1500, backend="auto", query_limit=30,
          max_geocodes=24, match=None, geocoder=None, photo_fetcher=None,
          verify=True, verify_refs=3, extra_query_limit=12, extra_geocodes=8):
    """Full candidate-site pipeline for one query image.

    ``page`` is a saved Yandex results HTML (or ``ris_json`` the output of
    ``geochal ris``). Without either, a page already saved under
    ``OUT/ris/page.html`` is reused, and only then is the image uploaded.
    """
    # the photo's own folder: another photo of the same file name must not find its page there
    out = out or util.cache_dir("sites", f"{_slug(os.path.basename(image))}_"
                                         f"{util.file_digest(image)[:8]}")
    os.makedirs(out, exist_ok=True)
    if page is None and ris_json:
        with open(ris_json) as handle:
            page = (json.load(handle) or {}).get("page")
    if page is None:
        for saved in (os.path.join(out, "ris", "page.html"),
                      os.path.join(os.path.dirname(out.rstrip("/")), "ris", "page.html")):
            if os.path.exists(saved):
                page = saved
                break
    lens_rows = _lens_rows(out, image)
    wise_rows = _wise_rows(out, image)
    ris = {"status": "reused", "page": page}
    if page is None:
        from .providers.ris_yandex import search
        ris = search(image, os.path.join(out, "ris"))
        if ris.get("status") != "ok" and not (lens_rows or wise_rows):
            return {"error": f"reverse image search failed: {ris.get('status')}",
                    "ris": ris, "image": image}
        page = ris.get("page") if ris.get("status") == "ok" else None
    rows = []
    if page:
        with open(page, encoding="utf-8", errors="replace") as handle:
            rows = ris_rows_from_html(handle.read())
    queries = extract_place_queries(rows, limit=query_limit)
    # Google and WISE rows get their own quota on top of the page's: a full Yandex page
    # (often 200 phrases) used to fill every slot before they were reached.
    seen = {entry["query"].lower() for entry in queries}
    extra = []
    spare = max(0, query_limit - len(queries))  # no Yandex page: Google keeps the 30
    for added, limit in ((lens_rows, extra_query_limit + spare), (wise_rows, extra_query_limit)):
        for entry in extract_place_queries(added, limit=limit):
            if entry["query"].lower() not in seen:
                seen.add(entry["query"].lower())
                extra.append(entry)
    rows += lens_rows + wise_rows
    for batch in (queries, extra):
        batch.sort(key=lambda entry: -support_score({"name": entry["query"],
                                                     "names": []}, rows))
    cache = GeocodeCache()
    answered = len(util.unanswered)
    hits, geocoded = _geocode_queries(queries, max_geocodes, cache, geocoder)
    extra_hits, extra_geocoded = _geocode_queries(
        extra, extra_geocodes + max(0, max_geocodes - geocoded), cache, geocoder)
    hits += extra_hits
    geocoded += extra_geocoded
    unplaced = len(util.unanswered) - answered
    merged = merge_sites(hits)
    chosen = rank_candidates(merged, rows, limit=max_sites)
    fetch = photo_fetcher or site_photos
    for site in chosen:
        try:
            site["photos"] = fetch(site, out, per_site=per_site, radius=radius)
        except Exception as exc:  # an API error reply, an HTTP 4xx: this site went unscored
            site["photos"] = []
            site["photo_error"] = str(exc)[:200] or type(exc).__name__
    ranked, match_info = rank_sites(image, chosen, backend=backend, match=match)
    if verify and ranked:
        try:
            verify_sites(image, ranked, max_refs=verify_refs, unplaced=unplaced)
        except Exception as exc:  # verification is best-effort
            ranked[0]["verify_error"] = f"{type(exc).__name__}: {exc}"[:200]
    table = format_table(ranked)
    result = {"table": table, "image": image, "out": out, "ris": ris, "page": page,
              "geocoded": geocoded, "match": match_info, "sites": ranked,
              "queries": queries,
              "disclaimer": "Commons photo match is evidence, not ground truth: "
                            "confirm with an independent check"}
    with open(os.path.join(out, "sites.json"), "w") as handle:
        json.dump(result, handle, indent=2, default=str)
    return result
