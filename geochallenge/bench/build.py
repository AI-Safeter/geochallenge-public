"""Build frozen benchmark sets: opaque re-encoded queries plus examiner-only answers.

``osv5m``: OpenStreetView-5M test split (Mapillary, CC BY-SA 4.0). Two seeded webdataset
shards of ``osv5m/osv5m-wds``; records stratified by 3 longitude sectors x built-up
(``land_cover == 1``), each stratum shuffled, then taken round-robin with at most 2 images
per country, so any prefix of the set stays balanced. Built-up scenes are oversampled on
purpose: results are not comparable to published OSV-5M numbers.

``frengor``: fren-gor/geoguessr-locations (Google Street View, no licence stated: local use
only). Country-balanced: seeded countries, one no-move JPG each. The file names carry the
coordinates; they are parsed into the answers and never kept.

Answers (``truth.json``) and provenance go to ``.cache/bench_truth/<set>/``; the query
folder ``.cache/benchsets/<set>/`` gets ``images/sNN.jpg`` and ``index.json`` (ids only).
After writing, a leak check looks for coordinates, source ids and metadata in every file of
the query folder; it reports counts and file names, never values, and a set that fails it
is removed with its answers, so no run can load it. Raw downloads go to
``.cache/benchsets_raw/<set>/`` (with a private Hugging Face home) and are deleted when the
build ends, whatever its outcome, unless --keep-raw.
"""
import collections
import datetime
import hashlib
import io
import itertools
import json
import os
import random
import re
import shutil
import tarfile
import urllib.error
import urllib.request

from .. import util
from . import sets

SEED = 20261210
DEFAULT_N = {"osv5m": 40, "frengor": 20}
OSV_REPO = "osv5m/osv5m-wds"
OSV_SHARDS = 2
OSV_COUNTRY_CAP = 2
OSV_LICENCE = "CC BY-SA 4.0"
FRENGOR_REPO = "fren-gor/geoguessr-locations"
FRENGOR_LICENCE = "none stated (Google Street View imagery): local use only, never redistributed"
JPEG_QUALITY = 92
MAX_MB = 400
# train/CC/CC_<lat>_<lon>_<panoid>_<YYYY-MM>[-360].jpg; a pano id may hold '_' and '-'
FRENGOR_RE = re.compile(r"^train/([A-Z]{2})/([A-Z]{2})_(-?\d{1,3}(?:\.\d+)?)_(-?\d{1,3}(?:\.\d+)?)_"
                        r"(.+)_(\d{4}-\d{2})(-360)?\.jpg$")


class BuildError(RuntimeError):
    pass


# --- images -----------------------------------------------------------------------------

def reencode(data):
    """JPEG bytes from the pixels only: no EXIF, XMP, ICC, comment or thumbnail survives."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image)  # a sideways original stays upright
        rgb = image.convert("RGB")
        clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())  # a fresh image: no .info
    out = io.BytesIO()
    clean.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def jpeg_segments(data):
    """Marker bytes of the JPEG header segments up to the scan (SOS)."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    markers, pos = [], 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            raise ValueError("broken JPEG header")
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        markers.append((marker, data[pos + 4:pos + 4 + min(length - 2, 16)]))
        if marker == 0xDA:  # start of scan: entropy-coded data follows
            break
        pos += 2 + length
    return markers


def metadata_problems(data):
    """What a query JPEG carries besides pixels (empty list = clean)."""
    try:
        segments = jpeg_segments(data)
    except ValueError as exc:
        return [str(exc)]
    problems = []
    for marker, head in segments:
        if marker == 0xE0 and head.startswith(b"JFIF\x00"):
            continue  # the plain JFIF header
        if 0xE0 <= marker <= 0xEF:
            problems.append(f"APP{marker - 0xE0} segment")
        elif marker == 0xFE:
            problems.append("comment segment")
    return problems


# --- OSV-5M -----------------------------------------------------------------------------

def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def osv_point(meta):
    lat = _number(meta.get("latitude", meta.get("lat")))
    lon = _number(meta.get("longitude", meta.get("lon")))
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def osv_stratum(meta):
    """(longitude sector, built-up): sectors split at -30 and 60 degrees east."""
    lon = osv_point(meta)[1]
    sector = 0 if lon < -30 else 1 if lon < 60 else 2
    try:
        built = int(float(meta.get("land_cover"))) == 1
    except (TypeError, ValueError):
        built = False
    return sector, built


def osv_order(records, rng, cap=OSV_COUNTRY_CAP):
    """Records ``[(key, meta)]`` in round-robin stratum order, at most ``cap`` per country.

    Records are sorted by key, every stratum is shuffled with ``rng`` in sorted stratum
    order, then the strata are interleaved, so any prefix stays balanced.
    """
    groups = collections.defaultdict(list)
    for key, meta in sorted(records, key=lambda item: item[0]):
        if osv_point(meta) is None:
            continue
        groups[osv_stratum(meta)].append((key, meta))
    for stratum in sorted(groups):
        rng.shuffle(groups[stratum])
    order, per_country = [], collections.Counter()
    for row in itertools.zip_longest(*[groups[stratum] for stratum in sorted(groups)]):
        for item in row:
            if item is None:
                continue
            country = str(item[1].get("country") or "?")
            if per_country[country] < cap:
                order.append(item)
                per_country[country] += 1
    return order


def _member_key(name):
    base = os.path.basename(name)
    return base.split(".", 1) if "." in base else (base, "")


def read_shard_meta(path):
    """``{key: meta}`` of the samples of one webdataset tar that have a json and a jpg."""
    metas, jpgs = {}, set()
    with tarfile.open(path) as tar:  # members are read, never extracted to disk
        for member in tar:
            if not member.isfile():
                continue
            key, ext = _member_key(member.name)
            if ext == "json":
                metas[key] = json.load(tar.extractfile(member))
            elif ext == "jpg":
                jpgs.add(key)
    return {key: meta for key, meta in metas.items() if key in jpgs}


def read_shard_images(path, keys):
    """``{key: jpeg bytes}`` for the wanted keys of one webdataset tar."""
    wanted, images = set(keys), {}
    with tarfile.open(path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, ext = _member_key(member.name)
            if ext == "jpg" and key in wanted:
                images[key] = tar.extractfile(member).read()
    return images


def osv_truth(key, meta, shard):
    lat, lon = osv_point(meta)
    record = {"lat": lat, "lon": lon}
    for name, value in meta.items():
        if name in ("latitude", "longitude", "lat", "lon"):
            continue
        if value is None or isinstance(value, (str, int, float, bool)):
            record[name] = value
    creator = meta.get("creator_username") or meta.get("creator") or "unknown contributor"
    record.update(source="OpenStreetView-5M test split (osv5m/osv5m-wds)", shard=shard,
                  source_id=key, licence=OSV_LICENCE,
                  attribution=f"Mapillary image {key} by {creator}, via OpenStreetView-5M, "
                              f"{OSV_LICENCE}")
    return record


def _strata_text(metas):
    counts = collections.Counter(osv_stratum(meta) for meta in metas)
    return ", ".join(f"{('W', 'C', 'E')[sector]}{'-built' if built else ''} {counts[(sector, built)]}"
                     for sector, built in sorted(counts))


def osv_select(shard_paths, n, rng, cap=OSV_COUNTRY_CAP, log=None):
    """``[(jpeg bytes, truth record)]`` for the first ``n`` of the round-robin order.

    ``log`` gets aggregate stratum counts of the pool and the selection (no per-id data).
    """
    records, origin = [], {}
    for shard, path in shard_paths:
        metas = read_shard_meta(path)
        if not metas:
            raise BuildError(f"shard {shard} holds no json records")
        sample = next(iter(metas.values()))
        missing = [name for name in ("country", "land_cover") if name not in sample]
        if osv_point(sample) is None or missing:
            raise BuildError(f"shard {shard}: unexpected record keys {sorted(sample)} "
                             f"(missing {missing or 'latitude/longitude'})")
        for key, meta in metas.items():
            origin[key] = (shard, path)
            records.append((key, meta))
    order = osv_order(records, rng, cap)[:n]
    if log:
        usable = [meta for _key, meta in records if osv_point(meta)]
        log(f"[build] pool: {len(usable)} records; strata (sector W<-30<=C<60<=E, built = "
            f"land_cover 1): {_strata_text(usable)}")
        log(f"[build] selected: {_strata_text([meta for _key, meta in order])}")
    if len(order) < n:
        raise BuildError(f"only {len(order)} records survive the country cap, {n} wanted")
    images = {}
    for shard, path in shard_paths:
        images.update(read_shard_images(path, [key for key, _ in order
                                               if origin[key][0] == shard]))
    missing = [key for key, _ in order if key not in images]
    if missing:
        raise BuildError(f"{len(missing)} selected records have no image")
    return [(images[key], osv_truth(key, meta, origin[key][0])) for key, meta in order]


# --- fren-gor ---------------------------------------------------------------------------

def frengor_parse(path):
    """The answer in a no-move file name, or None (a 360 pano, another file, bad numbers)."""
    match = FRENGOR_RE.match(path)
    if not match or match.group(7):
        return None
    folder, country, lat, lon, panoid, date = match.groups()[:6]
    lat, lon = float(lat), float(lon)
    if folder != country or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return {"lat": lat, "lon": lon, "country": country, "panoid": panoid, "date": date,
            "source_file": path}


def frengor_select(paths, n, rng):
    """One seeded file in each of ``n`` seeded countries, in the sampled country order."""
    by_country = collections.defaultdict(list)
    for path in sorted(paths):
        parsed = frengor_parse(path)
        if parsed:
            by_country[parsed["country"]].append(parsed)
    countries = sorted(by_country)
    if len(countries) < n:
        raise BuildError(f"only {len(countries)} countries, {n} wanted")
    return [rng.choice(by_country[country]) for country in rng.sample(countries, n)]


# --- writing and checking ---------------------------------------------------------------

def _coordinate_strings(value):
    """The spellings a coordinate would have if it were written down somewhere."""
    spellings = {repr(float(value)), str(value)}
    for digits in (3, 4, 5, 6):
        spellings.add(f"{float(value):.{digits}f}")
    return {spelling for spelling in spellings if len(spelling.lstrip("-")) >= 5}


def _secret_strings(record):
    strings = set()
    for name in ("lat", "lon"):
        if record.get(name) is not None:
            strings |= _coordinate_strings(record[name])
    for name in ("source_id", "sequence", "panoid", "id"):
        value = record.get(name)
        if value is not None and len(str(value)) >= 6:
            strings.add(str(value))
    if record.get("source_file"):
        strings.add(os.path.basename(record["source_file"]))
        strings.add(os.path.splitext(os.path.basename(record["source_file"]))[0])
    return strings


def leak_problems(folder, truth):
    """Problems of a query folder against its answers: names and counts, never values."""
    secrets = {sid: [text.encode() for text in _secret_strings(record)]
               for sid, record in truth.items()}
    problems = []
    for base, _dirs, names in os.walk(folder):
        for name in sorted(names):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, folder)
            with open(path, "rb") as handle:
                data = handle.read()
            if rel == "index.json":
                text = data.decode("utf-8", "replace").lower()
                if "lat" in text or "lon" in text:
                    problems.append("index.json mentions lat/lon")
                try:
                    keys = set(json.loads(data))
                except (ValueError, TypeError):
                    keys = {"?"}
                if keys - {"set", "count", "ids"}:
                    problems.append("index.json has keys besides set/count/ids")
            elif os.path.dirname(rel) == "images" and re.match(r"^s\d{2,4}\.jpg$", name):
                problems += [f"{rel}: {item}" for item in metadata_problems(data)]
            else:
                problems.append(f"unexpected file {rel}")
            hits = sorted(sid for sid, items in secrets.items()
                          if any(item in data for item in items))
            if hits:
                problems.append(f"{rel} contains a coordinate or source id of "
                                f"{len(hits)} item(s)")
    return problems


def _git_head():
    import subprocess
    try:
        return subprocess.run(["git", "-C", util.PROJECT_ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_set(name, root, items, provenance, force=False, log=print):
    """Write ``[(jpeg bytes, truth record)]`` as set ``name``; check it; return problems."""
    folder, answers = sets.set_dir(name, root), sets.truth_dir(name, root)
    if os.path.exists(folder) or os.path.exists(sets.truth_path(name, root)):
        if not force:
            raise BuildError(f"set {name!r} exists (frozen); --force rebuilds it")
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(os.path.join(folder, "images"))
    os.makedirs(answers, exist_ok=True)
    truth, ids, digests = {}, [], {}
    for i, (data, record) in enumerate(items):
        sid = f"s{i:02d}"
        clean = reencode(data)
        with open(os.path.join(folder, "images", sid + ".jpg"), "wb") as handle:
            handle.write(clean)
        truth[sid] = record
        ids.append(sid)
        digests[sid] = hashlib.sha256(clean).hexdigest()
    with open(os.path.join(folder, "index.json"), "w") as handle:
        json.dump({"set": name, "count": len(ids), "ids": ids}, handle, indent=1)
    with open(os.path.join(answers, "truth.json"), "w") as handle:
        json.dump(truth, handle, indent=1, ensure_ascii=False)
    provenance = dict(provenance, set=name, count=len(ids), image_sha256=digests,
                      built=datetime.datetime.now().isoformat(timespec="seconds"),
                      code=_git_head())
    with open(os.path.join(answers, "provenance.json"), "w") as handle:
        json.dump(provenance, handle, indent=1, ensure_ascii=False)
    problems = leak_problems(folder, truth)
    countries = len({str(record.get("country")) for record in truth.values()})
    log(f"[build] {name}: {len(ids)} images, {countries} distinct countries; leak check: "
        f"{len(problems)} problem(s)")
    for problem in problems:
        log(f"[build]   {problem}")
    if problems:  # never leave a leaking set where `run` would load it
        shutil.rmtree(folder, ignore_errors=True)
        for written in ("truth.json", "provenance.json"):
            try:
                os.remove(os.path.join(answers, written))
            except OSError:
                pass
        log(f"[build] {name}: the set and its answers were removed; fix the cause and "
            "build again")
    return problems


def check_set(name, root=None, log=print):
    """Leak check of a built set against its answers (examiner side): problems list."""
    with open(sets.truth_path(name, root)) as handle:
        truth = json.load(handle)
    problems = leak_problems(sets.set_dir(name, root), truth)
    log(f"[check] {name}: {len(truth)} answers; {len(problems)} problem(s)")
    for problem in problems:
        log(f"[check]   {problem}")
    return problems


# --- downloads --------------------------------------------------------------------------

def _hub(raw):
    """huggingface_hub with a private home under ``raw`` (deleted with it); no token."""
    home = os.path.join(raw, "hf_home")
    os.makedirs(home, exist_ok=True)
    os.environ["HF_HOME"] = home
    os.environ["HF_XET_CACHE"] = os.path.join(home, "xet")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import huggingface_hub
    try:
        huggingface_hub.utils.disable_progress_bars()
    except AttributeError:
        pass
    return huggingface_hub


def _sizes(hub, repo, paths):
    infos = hub.HfApi().get_paths_info(repo, list(paths), repo_type="dataset", token=False)
    return {info.path: getattr(info, "size", None) or 0 for info in infos}


def _budget(sizes, max_mb, log):
    total = sum(sizes.values()) / 1e6
    log(f"[build] download: {len(sizes)} file(s), {total:.1f} MB (limit {max_mb} MB)")
    if total > max_mb:
        raise BuildError(f"download of {total:.1f} MB exceeds --max-mb {max_mb}")


def fetch_bytes(url, timeout=120, limit=50_000_000):
    """One public file into memory; errors never name the URL (file names can be answers)."""
    request = urllib.request.Request(url, headers={"User-Agent": util.USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            data = reply.read(limit + 1)
    except urllib.error.HTTPError as exc:
        raise BuildError(f"download failed: HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise BuildError(f"download failed: {type(exc).__name__}") from None
    if len(data) > limit:
        raise BuildError("download larger than expected")
    return data


def build_osv5m(root=None, n=DEFAULT_N["osv5m"], seed=SEED, max_mb=MAX_MB, force=False,
                keep_raw=False, log=print, hub=None, download=None, shard_names=None):
    raw = sets.raw_dir("osv5m", root)
    if os.path.exists(sets.truth_path("osv5m", root)) and not force:
        raise BuildError("set 'osv5m' exists (frozen); --force rebuilds it")
    os.makedirs(raw, exist_ok=True)
    rng = random.Random(seed)
    try:  # the raw shards hold every record's coordinates: gone whatever the outcome
        if shard_names is None or download is None:
            hub = hub or _hub(raw)
        if shard_names is None:
            shard_names = [item.path for item in hub.HfApi().list_repo_tree(
                OSV_REPO, path_in_repo="test", repo_type="dataset", token=False)
                if item.path.endswith(".tar")]
        shard_names = sorted(shard_names)
        log(f"[build] osv5m: {len(shard_names)} test shards listed")
        picked = [shard_names[i] for i in rng.sample(range(len(shard_names)), OSV_SHARDS)]
        if download is None:
            _budget(_sizes(hub, OSV_REPO, picked), max_mb, log)

            def download(name):
                return hub.hf_hub_download(OSV_REPO, name, repo_type="dataset",
                                           local_dir=raw, token=False)
        paths = [(name, download(name)) for name in picked]
        items = osv_select(paths, n, rng, log=log)
        return write_set("osv5m", root, items,
                         {"source": OSV_REPO, "split": "test", "seed": seed, "shards": picked,
                          "country_cap": OSV_COUNTRY_CAP, "licence": OSV_LICENCE,
                          "strata": "3 longitude sectors (-30, 60) x land_cover==1, "
                                    "round-robin"},
                         force=force, log=log)
    finally:
        if not keep_raw:
            shutil.rmtree(raw, ignore_errors=True)
            log("[build] raw downloads deleted")
        elif os.path.exists(raw):
            log(f"[build] raw downloads kept in {raw}: they hold coordinates; delete them "
                "when done")


def build_frengor(root=None, n=DEFAULT_N["frengor"], seed=SEED, max_mb=MAX_MB, force=False,
                  keep_raw=False, log=print, hub=None, listing=None, fetch=None):
    raw = sets.raw_dir("frengor", root)
    if os.path.exists(sets.truth_path("frengor", root)) and not force:
        raise BuildError("set 'frengor' exists (frozen); --force rebuilds it")
    rng = random.Random(seed)
    try:
        if listing is None or fetch is None:
            hub = hub or _hub(raw)
        if listing is None:
            listing = hub.HfApi().list_repo_files(FRENGOR_REPO, repo_type="dataset",
                                                  token=False)
        jpgs = [path for path in listing if path.endswith(".jpg")]
        usable = [path for path in jpgs if frengor_parse(path)]
        log(f"[build] frengor: {len(jpgs)} JPGs listed, {len(usable)} no-move files parsed")
        picked = frengor_select(usable, n, rng)
        if fetch is None:
            _budget(_sizes(hub, FRENGOR_REPO, [item["source_file"] for item in picked]),
                    max_mb, log)

            def fetch(path):  # straight into memory: no file named after its answer on disk
                return fetch_bytes(hub.hf_hub_url(FRENGOR_REPO, path, repo_type="dataset"))
        items = []
        for k, record in enumerate(picked, 1):
            try:
                data = fetch(record["source_file"])
            except BuildError as exc:
                raise BuildError(f"item {k}/{len(picked)}: {exc}") from None
            items.append((data, dict(record, source=FRENGOR_REPO, licence=FRENGOR_LICENCE)))
        return write_set("frengor", root, items,
                         {"source": FRENGOR_REPO, "seed": seed, "per_country": 1,
                          "files": "no-move JPGs (no -360)", "licence": FRENGOR_LICENCE},
                         force=force, log=log)
    finally:
        if os.path.exists(raw) and not keep_raw:
            shutil.rmtree(raw, ignore_errors=True)


BUILDERS = {"osv5m": build_osv5m, "frengor": build_frengor}
