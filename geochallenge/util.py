"""Small shared helpers: project paths, HTTP (retrying, polite, cached), distance and
bearing, output formatting.

Module-level imports are standard library only: the model workers put the repo on
sys.path and import this module from their own venvs.
"""
import functools
import hashlib
import http.client
import json
import math
import os
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = ("geochallenge/0.1 (OSINT geolocation framework; "
              "+https://github.com/AI-Safeter/geochallenge-public)")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_ROOT = os.path.join(PROJECT_ROOT, ".cache")
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")


def venv_bin(name, program="python"):
    """PROGRAM of the venv .cache/NAME, by its resolved path. The venvs may live on WSL's
    Linux disk behind links in .cache (2026-12-13): a Python started through the link keeps
    the D: path in sys.path and imported torch + transformers in 14-18 s, by the real path
    in 2.9 s (30-50 s with the venv itself on D:)."""
    return os.path.join(os.path.realpath(os.path.join(CACHE_ROOT, name)), "bin", program)


def lacks(name):
    """Was the environment .cache/NAME never installed? The matcher's may build itself."""
    return not (os.path.exists(venv_bin(name))
                or name == "venv" and os.environ.get("GEOCHAL_AUTO_INSTALL") == "1")


DEFAULT_THREADS = 4


def file_digest(path):
    """SHA-1 of a file's bytes: which photo a saved search belongs to."""
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def thread_count():
    """Worker thread cap: GEOCHAL_THREADS (default 4), never less than 1."""
    try:
        n = int(os.environ.get("GEOCHAL_THREADS", DEFAULT_THREADS))
    except (TypeError, ValueError):
        n = DEFAULT_THREADS
    return max(1, n)


def thread_env(base=None):
    """Copy of an environment with every thread-pool variable capped."""
    env = dict(os.environ if base is None else base)
    n = str(thread_count())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[key] = n
    return env


def cache_dir(*parts):
    """A directory under the repo cache (GEOCHALLENGE_CACHE overrides the root)."""
    path = os.path.join(os.environ.get("GEOCHALLENGE_CACHE", CACHE_ROOT), *parts)
    os.makedirs(path, exist_ok=True)
    return path


def http_bytes(url, data=None, timeout=40, retries=3, backoff=1.5, headers=None):
    """Fetch a URL with retries. Returns the raw body as bytes."""
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    if data is not None and not isinstance(data, bytes):
        data = data.encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # network errors vary by platform
            last = exc
            time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"request failed after {retries} attempts: {url} ({last})")


def http_request(url, **kw):
    """Fetch a URL with retries. Returns the body decoded as text."""
    return http_bytes(url, **kw).decode("utf-8", "replace")


_THREAD_LOCAL = threading.local()


def _thread_pool():
    pool = getattr(_THREAD_LOCAL, "pool", None)
    if pool is None:
        pool = _THREAD_LOCAL.pool = {}
    return pool


def http_bytes_keepalive(url, timeout=30, headers=None, retries=3):
    """GET over a per-thread keep-alive HTTPS connection, retrying any HTTP error or
    dropped connection."""
    parts = urllib.parse.urlsplit(url)
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    request_headers = {"User-Agent": USER_AGENT}
    if headers:
        request_headers.update(headers)
    key = (parts.netloc, timeout)
    last = None
    for attempt in range(retries):
        pool = _thread_pool()
        connection = pool.get(key)
        if connection is None:
            connection = http.client.HTTPSConnection(parts.netloc, timeout=timeout)
            pool[key] = connection
        try:
            connection.request("GET", target, headers=request_headers)
            response = connection.getresponse()
            body = response.read()
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status}")
            return body
        except Exception as exc:  # reconnect and back off
            last = exc
            try:
                connection.close()
            except Exception:
                pass
            pool.pop(key, None)
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"request failed: {url} ({last})")


def get_json(url, **kw):
    return json.loads(http_request(url, **kw))


def with_params(url, **params):
    sep = "&" if "?" in url else "?"
    clean = {k: v for k, v in params.items() if v is not None}
    return url + sep + urllib.parse.urlencode(clean)


# Polite HTTP for the public APIs (Commons, Wikidata, Nominatim, Photon): one request start
# per ``min_interval`` per host, explicit HTTP 429/503 back-off with Retry-After.

_rate_lock = threading.Lock()
_next_slot = {}  # host -> earliest start time of the next request


def _rate_limit(url, min_interval=1.0):
    """Space request starts to one host by ``min_interval`` (thread-safe).

    Each caller reserves the next free slot under a lock and sleeps outside it, so a
    few worker threads overlap the server's response time (~2 s on Commons) while the
    start rate per host never exceeds 1 / min_interval.
    """
    host = urllib.parse.urlparse(url).netloc
    with _rate_lock:
        now = time.time()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + min_interval
    if slot > now:
        time.sleep(slot - now)


def _rest(host, seconds):
    """No request to ``host`` starts for ``seconds``: its Retry-After is for every caller."""
    with _rate_lock:
        _next_slot[host] = max(_next_slot.get(host, 0.0), time.time() + seconds)


# longest wait one 429/503 Retry-After may ask for: a server asking for an hour must not
# stall a run (or the agent's final check) for five hours over five tries
RETRY_AFTER_MAX = 60.0
# a host that blocks this address (509: OpenStreetMap's limit; 6xx: a CDN's own codes) is
# asked nothing more by this process for this long. On 2026-12-22 Nominatim answered 629,
# Retry-After 0, to everything: each of a page's names waited 31 s for five more refusals
BLOCKED_PAUSE_S = 300.0
_blocked_until = {}  # host -> (time, the refusal)
unanswered = []  # services whose failed lookups were read as "nothing found" (no_answer)
# transient transport failures: urllib wraps only errors raised while sending in URLError;
# a connection dropped while reading the reply arrives raw (RemoteDisconnected,
# ConnectionResetError, IncompleteRead)
TRANSIENT_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError,
                    http.client.HTTPException)


def polite_get(url, params=None, timeout=40, tries=5, min_interval=1.0, headers=None):
    """GET with a per-host delay and explicit 429 back-off; returns bytes."""
    target = with_params(url, **params) if params else url
    host = urllib.parse.urlparse(target).netloc
    last = None
    for attempt in range(tries):
        until, why = _blocked_until.get(host, (0.0, ""))
        if time.time() < until:
            raise RuntimeError(f"{host} blocks this address for now ({why}): not asked")
        _rate_limit(target, min_interval)
        request = urllib.request.Request(
            target, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 509 or exc.code >= 600:
                _blocked_until[host] = (time.time() + BLOCKED_PAUSE_S, f"HTTP {exc.code}")
                continue
            if exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After")
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = min_interval * (2 ** (attempt + 1))
                _rest(host, min(max(delay, min_interval * (2 ** attempt)), RETRY_AFTER_MAX))
                continue  # the next request waits, this one's caller not after the last try
            if exc.code >= 500:
                time.sleep(min_interval * (2 ** attempt))
                continue
            raise
        except TRANSIENT_ERRORS as exc:
            last = exc
            time.sleep(min_interval * (2 ** attempt))
    raise RuntimeError(f"request failed after {tries} tries: {target} ({last})")


def no_answer(service):
    """[] for a lookup that failed, noted: cli.call warns that the result is not complete."""
    unanswered.append(service)
    return []


def polite_json(url, params=None, **kw):
    return json.loads(polite_get(url, params=params, **kw).decode("utf-8", "replace"))


def _api_error_code(data):
    error = data.get("error") if isinstance(data, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def write_json_atomic(path, data, **dump_kw):
    """Write ``data`` as JSON through a temp file and os.replace: readers never see half a
    file. ``dump_kw`` goes to json.dump; an OSError is the caller's to handle."""
    partial = "%s.%d.%d.part" % (path, os.getpid(), threading.get_ident())
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(data, handle, **dump_kw)
    os.replace(partial, path)


def cached_json(url, params, folder, min_interval=1.0, retry_errors=(), retry_delays=()):
    """polite GET of a JSON API, kept on disk under ``cache_dir(*folder)`` for good.

    The key is the full URL. An API error reply (``{"error": ...}``: rate limit, maxlag)
    is returned but never cached; one whose code is in ``retry_errors`` (a busy backend)
    is asked again after each of ``retry_delays`` seconds first. Safe to call from
    several threads.
    """
    target = with_params(url, **params)
    path = os.path.join(cache_dir(*folder), hashlib.sha1(target.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    for delay in tuple(retry_delays) + (None,):
        data = json.loads(polite_get(target, min_interval=min_interval).decode("utf-8"))
        if delay is None or _api_error_code(data) not in retry_errors:
            break
        time.sleep(delay)  # a busy backend: ask again shortly
    if isinstance(data, dict) and "error" in data:
        return data  # not an answer: not cached
    write_json_atomic(path, data)
    return data


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


# a tile at least this share inside an already searched one holds mostly the same views
TILE_OVERLAP_MAX = 0.5


def box_share(box, other):
    """The share of ``box``'s area (S, W, N, E degrees) that lies inside ``other``, 0..1.

    Plain degree areas: both boxes are small tiles at one latitude, so the cosine cancels."""
    south, west = max(box[0], other[0]), max(box[1], other[1])
    north, east = min(box[2], other[2]), min(box[3], other[3])
    area = (box[2] - box[0]) * (box[3] - box[1])
    if north <= south or east <= west or area <= 0:
        return 0.0
    return (north - south) * (east - west) / area


def distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    return haversine_km(lat1, lon1, lat2, lon2) * 1000.0


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing from point 1 to point 2, degrees in [0, 360), unrounded."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def finite_number(value):
    """A finite float, or None (model text such as "49.56" or "north" included)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fold(text):
    """Accent-free, case-folded text: "Crème Brûlée" -> "creme brulee"."""
    return "".join(char for char in unicodedata.normalize("NFKD", str(text or ""))
                   if not unicodedata.combining(char)).casefold()


@functools.lru_cache(maxsize=1)
def geonames_cities():
    """The [lat, lon, CC, name] rows of data/geonames_cities.json, read once per process.

    One shared list: callers must not change it or its rows. A missing or broken file
    raises (and is read again on the next call)."""
    with open(os.path.join(DATA_ROOT, "geonames_cities.json"), encoding="utf-8") as handle:
        return json.load(handle)


def setup_place():
    """Where to run setup.sh: not in a plugin's copy, which its next update replaces."""
    return (PROJECT_ROOT if os.path.exists(os.path.join(PROJECT_ROOT, ".git"))
            else "a clone of https://github.com/AI-Safeter/geochallenge-public")


def town_near(lat, lon):
    """A name for a point that asks no server: 'near TOWN (CC)' or '41 km from TOWN (CC)'."""
    km, town, code = min((haversine_km(lat, lon, row[0], row[1]), row[3], row[2])
                         for row in geonames_cities())
    return f"near {town} ({code})" if km < 10 else f"{km:.0f} km from {town} ({code})"


class Progress:
    """Stderr progress every ``every`` items: count, elapsed and ETA."""

    def __init__(self, total, label="candidates", every=25):
        self.total = total
        self.label = label
        self.every = every
        self.done = 0
        self.started = time.time()

    def tick(self, count=1):
        self.done += count
        if self.done % self.every == 0 or self.done >= self.total:
            elapsed = time.time() - self.started
            rate = self.done / elapsed if elapsed else 0
            eta = (self.total - self.done) / rate if rate else 0
            print(f"{self.label} {self.done}/{self.total} elapsed {elapsed:.1f}s "
                  f"eta {eta:.0f}s", file=sys.stderr, flush=True)


PRETTY = False  # set by the CLI's --pretty flag


def emit(obj, text=None, as_json=False):
    """Print JSON by default (compact); print a human text block when asked."""
    if as_json or text is None:
        if PRETTY:
            print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
        else:
            print(json.dumps(obj, separators=(",", ":"), ensure_ascii=False,
                             default=str))
    else:
        print(text)


def record_orientation(path, decision):
    """Remember the orientation StreetCLIP found for these pixels (``country`` decides it):
    from then on upright_path turns them. ``decision`` holds ``rotate`` in degrees."""
    try:
        target = os.path.join(cache_dir("orientation"), file_digest(path)[:20] + ".json")
        write_json_atomic(target, decision)
    except OSError:
        pass


def orientation_of(path):
    """The recorded rotation (degrees, PIL counter-clockwise) for these pixels, else 0."""
    try:
        with open(os.path.join(cache_dir("orientation"), file_digest(path)[:20] + ".json"),
                  encoding="utf-8") as handle:
            rotate = int(json.load(handle).get("rotate") or 0)
        return rotate if rotate in (90, 180, 270) else 0
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


HEIC = (b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1")


def _cut_off(path):
    """Does a HEIC file end within its picture data? Its decoder would paint the rest green."""
    at, size = 0, os.path.getsize(path)
    with open(path, "rb") as handle:
        while at + 16 <= size:  # one box after the other: length, kind, contents
            handle.seek(at)
            head = handle.read(16)
            length = int.from_bytes(head[:4], "big")
            if length == 1:
                length = int.from_bytes(head[8:], "big")
            if head[4:8] == b"mdat":
                return at + length > size
            if length < 8:
                break
            at += length
    return False


def readable(path):
    """``path``, or for a HEIC picture (iPhones and some cameras) a JPEG copy with its position,
    time and camera: neither Pillow nor the models read HEIC."""
    if not os.path.isfile(path):
        return path
    try:
        with open(path, "rb") as handle:
            head = handle.read(256)
    except OSError:  # the command says so
        return path
    if head[4:8] != b"ftyp" or head[8:12] not in HEIC or b"avif" in head or b"avis" in head:
        return path
    if _cut_off(path):
        raise ValueError(f"{path} is cut off: copy it once more")
    name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
    copy = os.path.join(cache_dir("heic", file_digest(path)[:20]), name)
    if os.path.exists(copy):
        return copy
    try:
        import pi_heif
        from PIL import Image
    except ModuleNotFoundError:
        raise ValueError(f"{path} is a HEIC picture: `pip install pi-heif` to read it, or save "
                         "it as a JPEG") from None
    pi_heif.register_heif_opener()  # it turns the picture upright too
    partial = f"{copy}.{os.getpid()}.part"
    with Image.open(path) as picture:
        pixels = picture.convert("RGB")
        try:
            pixels.save(partial, "JPEG", quality=95, exif=picture.getexif())
        except Exception as exc:  # damaged, or longer than a JPEG's may be: the picture counts
            pixels.save(partial, "JPEG", quality=95, exif=b"")
            print(f"{path}: its EXIF block cannot be kept ({exc}), so its position, time and "
                  "camera are not known", file=sys.stderr)
    os.replace(partial, copy)
    return copy


def exif_of(picture):
    """The EXIF block of an open picture, an empty one where it cannot be read: Pillow forgives a
    damaged header in a JPEG only."""
    try:
        return picture.getexif()
    except OSError:  # not the block: a PNG is read whole to find it, and its picture is damaged
        raise
    except Exception:
        picture.info.pop("exif", None)
        return picture.getexif()


def upright(picture):
    """An open picture turned as its EXIF block says, without that block: Pillow would write it
    into the turned one, and fails on a value of the wrong type."""
    from PIL import ImageOps
    exif_of(picture)  # which the picture keeps apart from its `info`
    for name in ("exif", "Raw profile type exif"):  # the second: ImageMagick's, in a PNG
        picture.info.pop(name, None)
    return ImageOps.exif_transpose(picture)


def upright_path(path):
    """Path of the photo as seen upright: EXIF Orientation applied (_exif_upright), then a
    rotation StreetCLIP recorded for these pixels (record_orientation), else ``path``."""
    base = _exif_upright(path)
    try:
        rotate = orientation_of(base)
        if not rotate:
            return base
        from PIL import Image
        name = "%s_%s_r%d.jpg" % (os.path.splitext(os.path.basename(path))[0],
                                  file_digest(base)[:20], rotate)
        out = os.path.join(cache_dir("upright"), name)
        if not os.path.exists(out):
            with Image.open(base) as image:
                turned = image.convert("RGB").rotate(rotate, expand=True)
                exif = exif_of(image)
                exif.get_ifd(0x8825).clear()  # never upload GPS (ris sends this copy)
                exif.pop(0x8825, None)
                exif.pop(274, None)
            partial = "%s.%d.part" % (out, os.getpid())
            try:
                try:
                    turned.save(partial, "JPEG", quality=95, exif=exif)
                except Exception:
                    turned.save(partial, "JPEG", quality=95, exif=b"")
                os.replace(partial, out)
            finally:
                if os.path.exists(partial):
                    os.remove(partial)
        return out
    except Exception:  # unreadable or PIL missing: the EXIF view stands
        return base


def _exif_upright(path):
    """Path of an upright copy when the image carries an EXIF rotation tag, else ``path``.

    Phone photos are often stored sideways with Orientation != 1. PIL-based loaders (matcher, OCR,
    region models) ignore the tag, so they would see the photo rotated. The copy keeps the camera
    EXIF (focal length for the terrain FOV, time) but not GPS: `ris` uploads this copy to a search
    service, and `exif` reads GPS from the original. Cached by content identity.
    """
    try:
        from PIL import Image
        with Image.open(path) as image:
            exif = exif_of(image)
            if exif.get(274, 1) not in (2, 3, 4, 5, 6, 7, 8):
                return path  # upright, missing or invalid (e.g. 0): nothing to transpose
            stat = os.stat(path)
            ident = "%s|%d|%d" % (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
            name = "%s_%s.jpg" % (os.path.splitext(os.path.basename(path))[0],
                                  hashlib.sha1(ident.encode()).hexdigest()[:12])
            out = os.path.join(cache_dir("upright"), name)
            if not os.path.exists(out):
                partial = "%s.%d.%d.part" % (out, os.getpid(), threading.get_ident())
                pixels = upright(image).convert("RGB")
                exif.pop(274, None)
                exif.get_ifd(0x8825).clear()  # load, then empty the GPS block (never uploaded)
                exif.pop(0x8825, None)
                try:
                    try:
                        pixels.save(partial, "JPEG", quality=95, exif=exif)
                    except Exception:  # EXIF too long (>64 KB APP1) or not serialisable:
                        pixels.save(partial, "JPEG", quality=95, exif=b"")  # upright wins
                    os.replace(partial, out)  # a killed save never leaves a truncated entry
                finally:
                    if os.path.exists(partial):
                        os.remove(partial)
            return out
    except Exception:  # not an image, unreadable, or PIL missing: leave the argument alone
        return path


def write_upright(path, data):
    """Write downloaded image bytes to ``path``, pixels turned upright; returns ``path``.

    A reference photo (a Commons original, a reverse-search hit) can carry an EXIF Orientation
    tag: OpenCV applies it but the PIL loaders of the matcher worker do not, so the stored file is
    transposed once here and saved without EXIF (no tag left to apply twice). Upright images,
    non-images and anything PIL cannot read are written byte for byte.
    """
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as image:
            if image.getexif().get(274, 1) in (2, 3, 4, 5, 6, 7, 8):
                fmt = image.format if image.format in ("PNG", "WEBP") else "JPEG"
                turned = upright(image)
                if fmt == "JPEG" and turned.mode not in ("RGB", "L", "CMYK"):
                    turned = turned.convert("RGB")
                buffer = io.BytesIO()
                turned.save(buffer, fmt, quality=95, exif=b"")
                data = buffer.getvalue()
    except Exception:  # not an image or PIL missing: keep the bytes as downloaded
        pass
    partial = "%s.%d.part" % (path, os.getpid())
    with open(partial, "wb") as handle:
        handle.write(data)
    os.replace(partial, path)  # a killed write never leaves a truncated reference behind
    return path

