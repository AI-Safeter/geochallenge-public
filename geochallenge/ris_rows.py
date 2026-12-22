"""Reverse-search rows matched against the query: download, rank, verify, read their text.

`ris` lists the similar images Yandex found. A text-only brain cannot look at them, and
`sites` only geocodes names and scores Commons photos, so a listing photo of the very
building (a new housing estate has no Commons photos) went unchecked. This step downloads
the top rows (polite HTTP, saved upright under OUT/rows/, WebP and other formats re-encoded
as JPEG, non-images refused), ranks them with the matcher as `match` does (score, never raw
inliers), runs verify_pair on the best few above the noise level and reads each row's place
text: the page title, the page URL and the words of the image URL slug.

A same_place row is not a located reference: its place comes from page text nobody
verified. Only when that text geocodes does it become a lead (``leads``), and a lead it
stays: one listing photo, unverified text, rivals unscored. Every failure (a dead link, a
matcher error, the time budget) is recorded in the result, never raised.
"""
import hashlib
import io
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, wait

from .util import fold as _fold, haversine_km, thread_count, write_upright

ROWS = 12               # similar-image rows downloaded and matched
VERIFY_MAX = 4          # rows above the noise level that get verify_pair
# ~100 s on the 8 GB GPU, cold worker (download ~10, match 80-90, verify ~5) plus about a
# second per geocoder call; verify and geocoding are skipped once the step has used this
# much (a slow matcher, e.g. one left on the CPU, is not interrupted)
BUDGET_S = 120.0
DOWNLOAD_DEADLINE_S = 45.0
DOWNLOAD_TIMEOUT_S = 20
DOWNLOAD_TRIES = 2      # polite_get retries a 429 once (Retry-After capped by util)
DOWNLOAD_MAX_BYTES = 20 * 1024 * 1024
MIN_SIDE = 64           # smaller images are icons, not photos
GEOCODE_LOOKUPS = 10    # geocoder calls for the same_place rows' text, all rows together
GEOCODE_SPREAD_KM = 20.0  # hits of one query farther apart: an ambiguous name, not a place
# plain `ris` verifies the Commons files among the top similar rows: on a landmark photo
# (2026-12-17) the first row was a Commons photo of the very spot, and nothing checked it
COMMONS_TOP = 10
COMMONS_MAX = 3
LEAD_KM = 5.0           # same_place rows whose places lie this close support one lead
LEADS_MAX = 3
TEXT_CHARS = 56

_VOWELS = frozenset("aeiouyаеёиоуыэюяіїєѣ")
_SPLIT = re.compile(r"[\s\-_.+,:;=~!@$%&*'\"()\[\]{}|/\\]+")
# path words that name no place: storage, sizes, listing boilerplate (English and Russian
# transliterated or not), compared lower-case
GENERIC_URL_WORDS = frozenset("""
cache img image images imgs pic pics picture pictures photo photos foto fotos upload uploads
uploaded wp content files file media static assets cdn thumb thumbs thumbnail thumbnails
preview previews small medium large big orig original originals full resize resized crop
cropped scale system entity entities vitrina owner import presets regions box storage tmp
source sources news novosti novosty iblock get doc docs pub public extranet data item items
gallery galleries album albums photoalbum default web www jpg jpeg png webp gif avif html htm
php aspx index view card sale rent flat flats newbuild newbuilds newbuildings room rooms one
two three four kvartira kvartiry kvartir kvartiru prodazha prodam kupit arenda snyat
novostroyki novostroiki novostroyka obyavlenie dom house apartment apartments realty
realestate estate property properties listing listings nowe brdownloadimg filestock telegram
cian etazh rub vtorichka secondary komn pokupka cena ceny tseny category
фото картинка квартира квартиры купить продажа аренда новостройка новостройки объявление
""".split())
STREET_ABBREVIATIONS = frozenset({"ul", "ул", "pr", "пр", "per", "пер", "vul", "вул",
                                  "st", "str", "jl"})
# street-type words of addresses; Russian/Ukrainian inflections fold to the nominative so
# "на улице X" becomes the geocodable "улица X"
STREET_TYPES = {
    "улица": "улица", "улице": "улица", "улицу": "улица", "улицы": "улица", "ул": "ул",
    "проспект": "проспект", "проспекте": "проспект", "просп": "просп", "пр-т": "пр-т",
    "переулок": "переулок", "переулке": "переулок", "пер": "пер", "шоссе": "шоссе",
    "бульвар": "бульвар", "бульваре": "бульвар", "б-р": "б-р",
    "набережная": "набережная", "набережной": "набережная", "наб": "наб",
    "площадь": "площадь", "площади": "площадь", "пл": "пл", "проезд": "проезд",
    "проезде": "проезд", "аллея": "аллея", "аллее": "аллея", "вулиця": "вулиця",
    "вулиці": "вулиця", "вул": "вул",
    "ulica": "ulica", "ulitsa": "ulitsa", "ul": "ul", "prospekt": "prospekt",
    "pereulok": "pereulok", "shosse": "shosse", "bulvar": "bulvar",
    "naberezhnaya": "naberezhnaya", "ploshchad": "ploshchad", "proezd": "proezd",
    "vulytsia": "vulytsia", "vul": "vul",
    "street": "street", "st": "st", "road": "road", "rd": "rd", "avenue": "avenue",
    "ave": "ave", "boulevard": "boulevard", "blvd": "blvd", "lane": "lane",
    "drive": "drive", "square": "square", "rue": "rue", "strasse": "strasse",
    "straße": "straße", "str": "str", "gasse": "gasse", "platz": "platz", "viale": "viale",
    "piazza": "piazza", "calle": "calle", "avenida": "avenida", "carrer": "carrer",
    "rua": "rua", "ulice": "ulice", "utca": "utca", "jalan": "jalan", "jl": "jl",
}
STREET_SUFFIXES = ("strasse", "straße", "gasse", "platz")
# words that end a street name: prepositions, conjunctions, house/flat markers
STOP_WORDS = frozenset("""
в во на у около возле рядом недалеко и от за до для с со по к д дом корп кв стр эт этаж
in at near and for from with by to house apt no
""".split())
ADDRESS_MARKERS = re.compile(r"(?i)(?:по адресу|адрес:|address:)\s*")
_TOKEN = re.compile(r"[\w'’.-]+")
_ORDINAL = re.compile(r"^\d{1,3}(?:-[^\W\d_]{1,3})?$")  # 12, 12-й, 78-ya


def commons_file(url):
    """'File:NAME' of a Commons image URL on upload.wikimedia.org (a thumbnail too), else None."""
    parts = urllib.parse.urlparse(url or "")
    if parts.netloc != "upload.wikimedia.org" or not parts.path.startswith("/wikipedia/commons/"):
        return None
    segments = parts.path.split("/")
    name = segments[-2] if "/thumb/" in parts.path else segments[-1]
    return "File:" + urllib.parse.unquote(name).replace("_", " ")


def commons_original(url):
    """A Commons thumbnail URL's original photo (jpg/png/webp), else the URL: Wikimedia
    refuses non-standard thumbnail widths (HTTP 400, 2026) and a standard one wider than the
    original is a 404. An SVG, TIFF or PDF original is no photo: its thumbnail stays."""
    if not (commons_file(url) and "/thumb/" in url):
        return url
    original = url.rpartition("/")[0].replace("/wikipedia/commons/thumb/",
                                               "/wikipedia/commons/", 1)
    return original if original.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) else url


def _hash_like(token):
    """True for a random-looking letter string: base64 fragments, ids, consonant soup."""
    if len(token) > 25:
        return True
    if any(char.isupper() for char in token[1:]) and not token.isupper():
        return True  # mixed case inside a word: base64, not a slug
    lower, run = token.lower(), 0
    for char in lower:
        run = 0 if char in _VOWELS else run + 1
        if run >= 6:
            return True
    vowels = sum(char in _VOWELS for char in lower)
    return vowels == 0 or (len(lower) >= 8 and vowels / len(lower) < 0.2)


def _wordish(token):
    return token.isalpha() and len(token) >= 3 and not _hash_like(token)


def _content(token):
    return _wordish(token) and token.lower() not in GENERIC_URL_WORDS


def host_word(url):
    """The first label of a host with three or more labels when it reads as a word
    ('testgorod.example.ru' -> 'testgorod'; 'img.example.ru', 'i4.example.ru' -> None)."""
    try:
        labels = (urllib.parse.urlsplit(url or "").hostname or "").split(".")
    except ValueError:
        return None
    first = labels[0]
    if len(labels) >= 3 and len(first) >= 4 and _wordish(first) \
            and first.lower() not in GENERIC_URL_WORDS:
        return first.lower()
    return None


def url_words(url, with_host=False):
    """Place-like words of a URL path, in order.

    'kvartira-testgorod-12-y-primernaya-ulica-14113279_1200_800_p.jpg' gives
    ['testgorod', '12', 'y', 'primernaya', 'ulica']. Path segments are percent-decoded
    (a Cyrillic slug stays Cyrillic) and split on punctuation. Dropped: the file extension,
    ids, sizes and hashes (digit runs of four or more, numbers next to numbers, letter-digit
    mixes, random-looking letter strings) and generic path words (cache, upload, medium,
    kvartira...). A number of at most three digits stays when a word sits next to it (a
    house number or an ordinal), and so does a one- or two-letter ordinal ending right after
    it ('12-y'). ``with_host``: the :func:`host_word` first, meant for page URLs.
    """
    try:
        parts = urllib.parse.urlsplit(url or "")
    except ValueError:
        return []
    words = [host_word(url)] if with_host and host_word(url) else []
    segments = urllib.parse.unquote(parts.path).split("/")
    for index, segment in enumerate(segments):
        if index == len(segments) - 1:
            segment = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", segment)
        tokens = [token for token in _SPLIT.split(segment) if token]
        kept = []
        for position, token in enumerate(tokens):
            lower = token.lower()
            before = tokens[position - 1] if position else ""
            after = tokens[position + 1] if position + 1 < len(tokens) else ""
            if token.isdigit():
                if len(token) <= 3 and (_content(before) or _content(after)
                                        or before.lower() in STREET_ABBREVIATIONS):
                    kept.append(token)
                continue
            if not token.isalpha():
                continue  # letter-digit mixes: ids, sizes, hashes
            if lower in STREET_ABBREVIATIONS:
                kept.append(lower)
            elif len(token) <= 2:
                if kept and kept[-1] == before and before.isdigit():
                    kept.append(lower)  # ordinal ending: 12-y, 3-ya
            elif lower not in GENERIC_URL_WORDS and not _hash_like(token):
                kept.append(lower)
        words += kept
    out = []
    for word in words:
        if word not in out or word.isdigit():
            out.append(word)
    return out


def _street_type(token):
    """The canonical street-type word of a token ('улице' -> 'улица'), the token itself
    for a compound name ('Hauptstrasse'), else None."""
    lower = token.lower().rstrip(".")
    if lower in STREET_TYPES:
        return STREET_TYPES[lower]
    if _compound(token):
        return token.rstrip(".")
    return None


def _compound(token):
    lower = token.lower().rstrip(".")
    return lower not in STREET_TYPES and len(lower) > 7 and lower.endswith(STREET_SUFFIXES)


def _name_token(token):
    """A word or a short number that can be part of a street name."""
    bare = token.strip(".'’-")
    if not bare or bare.lower() in STOP_WORDS:
        return None
    if _ORDINAL.match(bare):
        return bare
    if any(char.isdigit() for char in bare):
        return None  # 80м2, 2/9, 1411327928: sizes, floors, ids
    return bare if any(char.isalpha() for char in bare) else None


def _window(tokens, start, step):
    """Name tokens from ``start`` walking by ``step`` until a stop word or 4 tokens."""
    out, index = [], start
    while 0 <= index < len(tokens) and len(out) < 4:
        name = _name_token(tokens[index])
        if name is None or _street_type(tokens[index]):
            break
        out.append(name)
        index += step
    return out if step > 0 else out[::-1]


def _phrase_at(tokens, index, cased):
    """The street phrase around the street-type token ``tokens[index]``, or None."""
    token = tokens[index]
    kind = _street_type(token)
    forward = _window(tokens, index + 1, 1)
    if _compound(token):  # Hauptstrasse 5
        words = [kind] + [word for word in forward[:1] if word[:1].isdigit()]
    elif any(char.isalpha() for word in forward for char in word):
        words = [kind] + forward  # улица Примерная, ul. Nova
    else:
        words = _window(tokens, index - 1, -1) + [kind]  # Примерная улица, Main Street
    while len(words) > 1 and (len(words[-1]) == 1 and words[-1].isalpha()
                              or words[-1].isdigit() and words[-2].isalpha()):
        words.pop()  # a title cut mid-word ("... Примерной б"), a house number: street level
    names = [word for word in words if word.isalpha() and not _street_type(word)]
    if not any(len(word) >= 3 for word in names) and not _compound(token):
        return None
    # written text capitalises street names ("площадь Мира"); a lower-case word after the
    # type is listing prose ("площадь кухни 14 м²"). Slugs are lower-case throughout.
    if cased and names and not names[0][:1].isupper() and not _compound(token):
        return None
    return " ".join(words)


def _street_phrases(text):
    """(street phrase, city hint, from an address marker) triples of a text.

    'на улице Примерной 5 в ...' gives ('улица Примерной 5', None, False); 'по адресу
    Примерск, Новый м-н, Примерная улица, 26' gives ('Примерная улица', 'Примерск', True).
    """
    text = str(text or "")
    cased = text != text.lower()
    marker = ADDRESS_MARKERS.search(text)
    sources = ([(text[marker.end():], True)] if marker else []) + [(text, False)]
    out = []
    for source, marked in sources:
        segments = [part.strip() for part in re.split(r"[,;|]|\s[-–—]\s", source)
                    if part.strip()]
        city = _city(segments)
        for segment in segments:
            tokens = _TOKEN.findall(segment)
            for index, token in enumerate(tokens):
                if not _street_type(token):
                    continue
                phrase = _phrase_at(tokens, index, cased)
                if phrase is None:
                    continue
                if phrase.casefold() not in [item[0].casefold() for item in out]:
                    out.append((phrase, city if city and city not in phrase else None,
                                marked))
                break
    return out


def _city(segments):
    """The first comma segment when it is one or two capitalised words (an address
    written city first), else None."""
    if not segments:
        return None
    words = segments[0].split()
    if 1 <= len(words) <= 2 and all(word[:1].isupper() and word.replace("-", "").isalpha()
                                    for word in words) \
            and not any(_street_type(word) for word in words) and len(segments[0]) >= 3:
        return segments[0]
    return None


def place_queries(row, limit=4):
    """Short geocoder queries from a row's text, most specific first.

    Street phrases of the page description and title ('ул Примерная 5, Примерск', then
    without the city), then the image and page URL slugs as they are, so the slug words
    reach the geocoder even when no street word is found."""
    phrases = []
    for text in (row.get("description"), row.get("title"), row.get("slug"),
                 row.get("page_words")):
        phrases += _street_phrases(text)
    # an address marker ("по адресу") first, then a phrase with its own city; stable
    phrases.sort(key=lambda item: (not item[2], item[1] is None))
    streets = []
    for street, city, _marked in phrases:
        city = city or row.get("host_word")  # a city-named host: city.example.ru
        if city and city.casefold() not in street.casefold():
            streets.append(f"{street}, {city}")
        streets.append(street)
    slugs = []
    for slug in (row.get("slug"), row.get("page_words")):
        words = (slug or "").split()
        if len([word for word in words if len(word) >= 3]) >= 2:
            slugs.append(" ".join(words[:6]))

    def unique(queries):
        out, seen = [], set()
        for query in queries:
            if query.casefold() not in seen:
                seen.add(query.casefold())
                out.append(query)
        return out
    streets, slugs = unique(streets), unique(slugs)
    slugs = [query for query in slugs if query.casefold() not in
             {street.casefold() for street in streets}]
    keep = limit - min(1, len(slugs))  # one slot stays for the slug words
    picked = streets[:keep]
    return unique(picked + slugs)[:limit]


def _label_supports(query, label):
    """True unless the hit's label shares no content word with the query (prefixes, so
    inflected forms count); words in a script the label does not use cannot be compared."""
    folded = _fold(label)
    scripts = {unicodedata.name(char, "?").split(" ")[0] for char in folded if char.isalpha()}
    words = [word for word in re.findall(r"[^\W\d_]{4,}", _fold(query))
             if not _street_type(word)
             and unicodedata.name(word[0], "?").split(" ")[0] in scripts]
    return not words or any(word[:6] in folded for word in words)


def _resolve(query, geocoder):
    """(hit, None) when the query geocodes to one place, else (None, why not)."""
    try:
        hits = [hit for hit in geocoder(query) or [] if isinstance(hit, dict)
                and hit.get("lat") is not None and hit.get("lon") is not None
                and hit.get("class") not in ("shop", "office", "amenity", "craft")]
    except Exception as exc:  # network trouble: this query stays unplaced
        return None, f"geocoder error: {type(exc).__name__}"
    if not hits:
        return None, "no hit"
    best = hits[0]
    if not _label_supports(query, best.get("label")):
        return None, "hit label shares no word with the text"
    spread = max(haversine_km(best["lat"], best["lon"], hit["lat"], hit["lon"]) for hit in hits)
    if spread > GEOCODE_SPREAD_KM:
        return None, f"ambiguous: hits {spread:.0f} km apart"
    return best, None


def _short_error(exc, url):
    code = getattr(exc, "code", None)
    if code:
        return f"HTTP {code}"
    text = str(exc).replace(url, "URL") if url else str(exc)
    inner = re.search(r"\(([^()]*)\)\s*$", text)
    text = inner.group(1) if inner and "request failed" in text else text
    text = re.sub(r"^<urlopen error (?:\[Errno [-\d]+\] )?(.*)>$", r"\1", text.strip())
    return text[:80] or type(exc).__name__


def image_payload(data):
    """(bytes, extension) of a downloaded image ready for the matcher.

    JPEG and PNG keep their bytes (write_upright turns them upright); any other format
    PIL reads (WebP, GIF, AVIF...) is re-encoded as an upright JPEG. Raises ValueError for
    a non-image (an HTML error page), an unreadable file or an icon-sized image."""
    from PIL import Image, ImageOps
    if not data:
        raise ValueError("empty reply")
    if len(data) > DOWNLOAD_MAX_BYTES:
        raise ValueError("too large")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            fmt = image.format
            if min(width, height) < MIN_SIDE:
                raise ValueError(f"too small ({width}x{height})")
            if fmt in ("JPEG", "PNG"):
                return data, ".jpg" if fmt == "JPEG" else ".png"
            upright = ImageOps.exif_transpose(image).convert("RGB")
            buffer = io.BytesIO()
            upright.save(buffer, "JPEG", quality=92)
            return buffer.getvalue(), ".jpg"
    except ValueError:
        raise
    except Exception as exc:  # PIL: unidentified, truncated or unsupported data
        raise ValueError(f"not an image ({type(exc).__name__})") from None


def _default_fetch(url):
    from .util import polite_get
    return polite_get(url, timeout=DOWNLOAD_TIMEOUT_S, tries=DOWNLOAD_TRIES)


def download_rows(rows, folder, fetch=None, deadline_s=DOWNLOAD_DEADLINE_S, workers=None):
    """Download each row's image to ``folder``/row_NN_<hash>.jpg|png, in place.

    A row gets ``file`` or ``error`` (dead link, HTTP status, not an image, deadline).
    A file already saved for the same row and URL is reused. At most ``workers`` (the
    thread cap, 4 by default) downloads run at once; polite_get spaces requests per host.
    """
    fetch = fetch or _default_fetch
    os.makedirs(folder, exist_ok=True)

    def one(row):
        """{"file": path} or {"error": why}; the row itself is updated by the caller."""
        url = row.get("url") or ""
        if not url.startswith(("http://", "https://")):
            return {"error": "not an http(s) URL"}
        stem = f"row_{row['row']:02d}_{hashlib.sha1(url.encode()).hexdigest()[:8]}"
        for ext in (".jpg", ".png"):
            path = os.path.join(folder, stem + ext)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return {"file": path}
        original = commons_original(url)
        try:
            try:
                # shortcut: a huge original is read whole before the size check; cap the
                # read in polite_get if Commons rows start missing the deadline
                data, ext = image_payload(fetch(original))
            except Exception:
                if original == url:
                    raise
                data, ext = image_payload(fetch(url))  # the thumbnail the page gave
            return {"file": write_upright(os.path.join(folder, stem + ext), data)}
        except Exception as exc:  # recorded per row: one dead link never stops the step
            return {"error": _short_error(exc, url)}

    if not rows:
        return rows
    pool = ThreadPoolExecutor(max(1, min(workers or thread_count(), len(rows))))
    try:
        futures = {pool.submit(one, row): row for row in rows}
        done, _late = wait(futures, timeout=deadline_s)
        for future, row in futures.items():
            # only finished downloads count: a late one may still land on disk (reused by a
            # rerun) but never changes this result
            row.update(future.result() if future in done
                       else {"error": f"download deadline {deadline_s:g}s"})
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return rows


def _rank_score(row):
    """match's ranking value: the dense score (frac50), else quality; never raw inliers."""
    for key in ("score", "quality"):
        if row.get(key) is not None:
            return float(row[key])
    return None


def _domain(url):
    try:
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return ""
    labels = [label for label in host.split(".") if label]
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def _shorten(text, limit=TEXT_CHARS):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def row_text(row):
    """Attach the row's place text: slug words of the image URL, page URL words (with a
    city-like host label), and ``text``, the one shown in the table."""
    row["domain"] = _domain(row.get("url"))
    row["slug"] = " ".join(url_words(row.get("url")))
    row["page_words"] = " ".join(url_words(row.get("page"), with_host=True)
                                 if row.get("page") else [])
    row["host_word"] = host_word(row.get("page")) if row.get("page") else None
    queries = place_queries(row)
    row["queries"] = queries
    street = next((query for query in queries if query.casefold() not in (
        row["slug"].casefold(), row["page_words"].casefold())), "")
    readable = len([word for word in row["slug"].split() if len(word) >= 3]) >= 2
    row["text"] = ((row["slug"] if readable else "") or street or row["page_words"]
                   or row["slug"] or _shorten(row.get("title")))
    return row


def place_by_geotag(rows):
    """A passing Commons file's own geotag (where that photo was taken) as its ``place``."""
    from .sites import commons_coords
    for row in rows:
        title = commons_file(row.get("url")) if row.get("same_place") else None
        hit = (commons_coords(title) or [None])[0] if title else None
        if hit:
            row["place"] = {"query": title, "lat": round(float(hit["lat"]), 6),
                            "lon": round(float(hit["lon"]), 6),
                            "label": f"{title} (Commons geotag)", "source": "commons",
                            "with_city": True}


def resolve_rows(rows, geocoder, lookups=GEOCODE_LOOKUPS):
    """Geocode the place text of the same_place rows until ``lookups`` geocoder calls are
    spent. Round by round: every row's best query first (best match first), then every
    row's second one..., so a top row with junk text cannot spend the whole budget; a query
    two rows share costs one call. A resolved row gets ``place`` {query, lat, lon, label,
    source}; an unresolved one ``place_misses`` (query: why not)."""
    used, answers = 0, {}
    pending = sorted((row for row in rows if row.get("same_place") and row.get("queries")),
                     key=lambda row: -(_rank_score(row) or 0.0))
    misses = {id(row): [] for row in pending}
    depth = max((len(row["queries"]) for row in pending), default=0)
    for rank in range(depth):
        for row in pending:
            if row.get("place") or rank >= len(row["queries"]):
                continue
            query = row["queries"][rank]
            key = query.casefold()
            if key not in answers:
                if used >= lookups:
                    misses[id(row)].append(f"{query}: lookup budget spent")
                    continue
                used += 1
                answers[key] = _resolve(query, geocoder)
            hit, why = answers[key]
            if hit:
                row["place"] = {"query": query, "lat": round(float(hit["lat"]), 6),
                                "lon": round(float(hit["lon"]), 6),
                                "label": _shorten(hit.get("label"), 120),
                                "source": hit.get("source"),
                                # "street, city": the text named the town as well
                                "with_city": "," in query}
            else:
                misses[id(row)].append(f"{query}: {why}")
    for row in pending:
        if not row.get("place") and misses[id(row)]:
            row["place_misses"] = misses[id(row)][:4]
    return used


def leads_from(rows):
    """One lead per place the same_place rows resolve to (rows within LEAD_KM support it),
    most supported first. A street name alone ("Station Road") exists in many towns and the
    geocoder picks one: a place found without a town needs a second row within LEAD_KM, or
    a row whose text named the town, before it becomes a lead."""
    leads = []
    for row in sorted((row for row in rows if row.get("same_place") and row.get("place")),
                      key=lambda row: -(_rank_score(row) or 0.0)):
        place = row["place"]
        lead = next((lead for lead in leads if haversine_km(
            lead["lat"], lead["lon"], place["lat"], place["lon"]) <= LEAD_KM), None)
        if lead is None:
            leads.append({"place": place["label"].split(",")[0].strip() or place["query"],
                          "lat": place["lat"], "lon": place["lon"], "label": place["label"],
                          "query": place["query"], "rows": [row["row"]],
                          "domains": [row.get("domain")], "best_frac50": row.get("frac50"),
                          "with_city": bool(place.get("with_city")),
                          "source": place.get("source")})
        else:
            lead["rows"].append(row["row"])
            lead["domains"].append(row.get("domain"))
            lead["with_city"] = lead["with_city"] or bool(place.get("with_city"))
    leads = [lead for lead in leads if lead["with_city"] or len(lead["rows"]) >= 2]
    leads.sort(key=lambda lead: (-len(lead["rows"]), -(lead.get("best_frac50") or 0.0)))
    return leads[:LEADS_MAX]


def _number(value, digits):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"


def format_table(rows, summary, errors=()):
    """The compact table the brain reads: same_place rows first, failed rows on one line."""
    def order(row):
        return (not row.get("same_place"), -(_rank_score(row) or -1.0), row["row"])
    shown = sorted((row for row in rows if row.get("file")), key=order)
    lines = [summary,
             f"{'row':>3} {'domain':16} {'vpr':>5} {'frac50':>7} {'frac90':>7} {'same':4} text"]
    for row in shown[:12]:
        same = ("err" if row.get("verify_error") else
                {True: "yes", False: "no"}.get(row.get("same_place"), "-"))
        text = _shorten(row.get("text"))
        if row.get("band") == "vehicle":  # a strong match, refused by verify_pair
            text = f"(on a vehicle) {text}"
        if row.get("place"):
            text += f" -> {row['place']['lat']:.4f},{row['place']['lon']:.4f}"
            if not row["place"].get("with_city"):
                text += " (no town)"
        lines.append(f"{row['row']:>3} {row.get('domain', '')[:16]:16} "
                     f"{_number(row.get('vpr'), 3):>5} {_number(row.get('frac50'), 4):>7} "
                     f"{_number(row.get('frac90'), 4):>7} {same:4} {text}")
    failed = [row for row in rows if not row.get("file")]
    if failed:
        lines.append("not downloaded: " + "; ".join(
            f"row {row['row']} {row.get('domain') or '?'} ({row.get('error') or '?'})"
            for row in failed[:6]) + (f"; ... {len(failed) - 6} more" if len(failed) > 6 else ""))
    if errors:
        lines.append("errors: " + "; ".join(_shorten(error, 100) for error in errors[:2]))
    return "\n".join(lines)


def _default_geocoder():
    from .sites import GeocodeCache, geocode
    cache = GeocodeCache()
    return lambda query: geocode(query, cache=cache, limit=3)


def match_rows(image, rows, out_dir, limit=ROWS, backend="auto", fetch=None, matcher=None,
               verifier=None, geocoder=None, geocode=True, verify_max=VERIFY_MAX,
               budget_s=BUDGET_S, log=None):
    """Download, rank and verify the top ``limit`` similar-image rows; read their text.

    ``rows`` come from :func:`providers.ris_yandex.similar_rows`. ``matcher(query, paths)``
    returns match rows (or an error dict), ``verifier(query, path)`` a verify_pair outcome
    and ``geocoder(query)`` geocode hits; the defaults share one MatchSession (the matcher
    worker keeps its own thread cap) and use the sites geocoder with its disk cache.
    Returns {rows, leads, table, counts, errors, timings}.
    """
    from .clues.verify import verify_failed
    from .clues.vmatch import FRAC50_NEGATIVE_MAX
    started = time.time()
    timings, errors = {}, []
    picked = [{"row": index, **row} for index, row in enumerate(rows or [], 1)
              if row.get("url")][:limit]  # a row numbered by its page keeps that number
    for row in picked:
        row_text(row)
    mark = time.time()
    download_rows(picked, os.path.join(out_dir, "rows"), fetch=fetch)
    timings["download"] = round(time.time() - mark, 1)
    paths = [row["file"] for row in picked if row.get("file")]
    session = None
    if paths and (matcher is None or verifier is None):
        from .clues.deepmatch import MatchSession
        session = MatchSession(image)
    try:
        if matcher is None:
            from .clues.vmatch import match

            def matcher(query, images):
                return match(query, images, backend=backend, session=session)
        if verifier is None:
            from .clues.verify import verify_pair

            def verifier(query, path):
                return verify_pair(query, path, session=session, diagnostics=False)
        mark = time.time()
        if paths:
            try:
                ranked = matcher(image, paths)
            except Exception as exc:  # the matcher is best-effort here: recorded
                ranked = {"error": f"{type(exc).__name__}: {exc}"}
            if isinstance(ranked, dict):
                errors.append(f"matcher: {str(ranked.get('error'))[:200]}")
                ranked = []
            by_path = {row.get("image"): row for row in ranked if isinstance(row, dict)}
            devices = {row.get("device") for row in by_path.values() if row.get("device")}
            if devices:
                timings["device"] = ",".join(sorted(devices))
            for row in picked:
                found = by_path.get(row.get("file"))
                if found:
                    row.update({"vpr": found.get("vpr_similarity"),
                                "frac50": found.get("frac50"), "frac90": found.get("frac90"),
                                "score": _rank_score(found), "verdict": found.get("verdict"),
                                "backend": found.get("backend")})
        timings["match"] = round(time.time() - mark, 1)
        mark = time.time()
        above = sorted((row for row in picked if row.get("frac50") is not None
                        and row["frac50"] > FRAC50_NEGATIVE_MAX),
                       key=lambda row: -(row.get("score") or 0.0))[:verify_max]
        for row in above:
            # the best row is verified whatever the clock says: a GPU wait can spend the
            # budget before any verify runs
            if row is not above[0] and time.time() - started > budget_s:
                errors.append(f"verify skipped for row {row['row']}: step budget "
                              f"{budget_s:g}s used")
                continue
            try:
                outcome = verifier(image, row["file"]) or {}
            except Exception as exc:
                outcome = {"same_place": False, "reasons": [f"{type(exc).__name__}: {exc}"]}
            row["same_place"] = bool(outcome.get("same_place"))
            row["verify_frac50"] = outcome.get("frac50")
            row["band"] = outcome.get("band")
            if verify_failed(outcome):
                row["same_place"] = None  # not scored: neither a pass nor a fail
                row["verify_error"] = str((outcome.get("reasons") or ["?"])[0])[:120]
                errors.append(f"verify row {row['row']}: {row['verify_error']}")
        timings["verify"] = round(time.time() - mark, 1)
    finally:
        if session is not None:
            session.close()
    mark = time.time()
    lookups = 0
    if geocode and any(row.get("same_place") for row in picked):
        place_by_geotag(picked)  # a few Commons API calls: the budget never skips them
        if time.time() - started > budget_s:
            errors.append(f"geocoding skipped: step budget {budget_s:g}s used")
        else:
            lookups = resolve_rows(picked, geocoder or _default_geocoder())
    timings["geocode"] = round(time.time() - mark, 1)
    timings["total"] = round(time.time() - started, 1)
    leads = leads_from(picked)
    counts = {"rows": len(picked), "downloaded": len(paths),
              "matched": sum(1 for row in picked if row.get("score") is not None),
              # a match on a vehicle says nothing about the place
              "verified": sum(1 for row in picked if row.get("same_place") is not None
                              and row.get("band") != "vehicle"),
              "same_place": sum(1 for row in picked if row.get("same_place")),
              "geocoder_lookups": lookups}
    summary = (f"ris rows matched: {counts['downloaded']}/{counts['rows']} downloaded, "
               f"{counts['verified']} verified, {counts['same_place']} same place "
               "(a same_place row is a LEAD: one listing photo, unverified page text)")
    for lead in leads:
        summary += (f"\nlead: rows {','.join(str(row) for row in lead['rows'])} text "
                    f"'{_shorten(lead['query'], 60)}' -> {lead['lat']},{lead['lon']} "
                    f"({_shorten(lead['label'], 70)})")
    if log:
        log(f"ris rows: download {timings['download']}s, match {timings.get('match')}s "
            f"({timings.get('device', '?')}), verify {timings.get('verify')}s, "
            f"geocode {timings['geocode']}s, total {timings['total']}s")
    return {"rows": picked, "leads": leads, "table": format_table(picked, summary, errors),
            "counts": counts, "errors": errors, "timings": timings}


def compact_rows(rows):
    """The rows as the agent keeps them: scores, text, place and the saved file (a path
    `match`/`verify` can take; a verify pass on it gives no recorded coordinates)."""
    keys = ("row", "domain", "text", "vpr", "frac50", "frac90", "same_place", "place",
            "error", "verify_error")
    out = []
    for row in rows:
        entry = {key: row[key] for key in keys if row.get(key) is not None}
        if row.get("file"):
            entry["file"] = row["file"]
        out.append(entry)
    return out


def stderr_log(line):
    print(line, file=sys.stderr, flush=True)
