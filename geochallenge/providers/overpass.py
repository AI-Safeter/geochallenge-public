"""Overpass API client: endpoint fallback, an on-disk response cache and polite pacing.

Public Overpass instances limit every client IP: overpass-api.de asks for fewer than about
10,000 queries and 1 GB a day and hands out query slots (its /api/status page); an IP that
keeps exceeding that is banned
(https://wiki.openstreetmap.org/wiki/Overpass_API#Public_Overpass_API_instances,
https://dev.overpass-api.de/overpass-doc/en/preface/commons.html). So `query`:

- sends at most one query at a time to a host and starts it MIN_INTERVAL s after the
  previous query to that host ended (both per process);
- skips a server marked unavailable for this machine in ``servers.json`` under
  ``cache_dir("overpass")``: a "banned" reply for BAN_TTL, another HTTP 403 or
  CONNECT_FAILS connection failures in a row for DOWN_TTL, a reply saying its database is
  unavailable (``open64: 2 No such file``: every query fails) for DOWN_TTL as "broken". A
  server marked down or broken is still tried when every other one is out too: a local
  outage must not stop the tool for an hour;
- backs a server off after a 429 / ``rate_limited`` reply (until the slot time of its
  /api/status, else exponentially) or an overcrowded reply (503/504, dispatcher timeout)
  and sends the next query elsewhere; it waits for that server only when no other is usable;
- counts queries per server per UTC day in the same file and warns on stderr past
  SOFT_DAILY_LIMIT.

``GEOCHALLENGE_OVERPASS`` (comma-separated interpreter URLs) replaces ENDPOINTS, e.g. a
self-hosted or nearby instance for heavy use (corridor).
"""
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from ..util import USER_AGENT, bearing_deg, cache_dir, haversine_km, write_json_atomic

# overpass-api.de is left out: it has banned this project's address (a 2026-12 audit)
ENDPOINTS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
ENV_ENDPOINTS = "GEOCHALLENGE_OVERPASS"  # comma-separated interpreter URLs: replaces ENDPOINTS
CACHE_TTL = 24 * 3600
_RR = [0]

MIN_INTERVAL = 2.0        # s from the end of one query to a host to the start of the next
BAN_TTL = 7 * 24 * 3600   # a "banned" reply: the server is skipped this long
DOWN_TTL = 3600           # another HTTP 403, or CONNECT_FAILS connection failures in a row
CONNECT_FAILS = 2
BACKOFF_BASE = 15.0       # first back-off after a 429 / overcrowded reply without a slot time
BACKOFF_MAX = 900.0
MAX_WAIT = 120.0          # longest one query waits for a backed-off server (no other usable)
SOFT_DAILY_LIMIT = 2000   # queries per server per UTC day before a stderr warning
COUNT_DAYS = 7            # days of query counts kept in the state file
STATE_FILE = "servers.json"
STATUS_TIMEOUT = 10
ERROR_BYTES = 16384       # start of an error reply kept (ban / rate-limit text)
RATE_MARK = "rate_limited"                  # Dispatcher_Client::request_read_and_idx::rate_limited
BUSY_MARK = "request_read_and_idx::timeout"  # the dispatcher found no free slot in time
# its database files are missing (open64 with errno != 0, e.g. "2 No such file"): every query
# fails. An overcrowded server says "open64: 0 Success ... request_read_and_idx::timeout".
BROKEN_RE = re.compile(r"runtime error: open64: [1-9]")
TRANSPORT_ERRORS = (urllib.error.URLError, OSError, http.client.HTTPException)
LAST_RESORT = ("down", "broken")  # marks tried anyway when no other server is usable

KEEP_TAGS = ("name", "amenity", "shop", "landuse", "leisure", "natural", "highway",
             "building", "operator", "brand", "surface", "addr:street", "addr:housenumber",
             "addr:city", "historic", "tourism", "man_made", "cuisine", "wikidata")
_LAST = {"endpoint": None, "seconds": None, "cached": False}

# pacing waits go through these names (not time.sleep): tests swap in a fake clock
_sleep = time.sleep
_monotonic = time.monotonic
_STATE_LOCK = threading.Lock()
_LOCKS_GUARD = threading.Lock()
_HOST_LOCKS = {}  # host -> lock held while a query to it runs
_LAST_END = {}    # host -> _monotonic() when the last query to it ended (this process)
_SAID = set()     # stderr notes already printed by this process
_WHY = {"ban": "it answered that this machine is banned",
        "forbidden": "it refused this machine (HTTP 403)",
        "down": "connections to it keep failing",
        "broken": "its database is unavailable (every query fails with a runtime error)",
        "backoff": "it asked this machine to slow down"}


class ServerReply(RuntimeError):
    """An error reply from one Overpass server: status, start of the body, Retry-After."""

    def __init__(self, url, status, text="", retry_after=None):
        self.url, self.status, self.text, self.retry_after = url, status, text or "", retry_after
        super().__init__(f"HTTP {status} from {_host(url)}: {_snippet(text)}")


class QueryRejected(RuntimeError):
    """HTTP 400 with an Overpass syntax error: no server will answer this query."""


class _Skip(RuntimeError):
    """The server was marked unavailable meanwhile (another thread's reply)."""


class _OutOfTime(RuntimeError):
    """budget_s is spent before the next try."""


def _filter(tag):
    """Turn 'amenity=parking', 'name~Lidl' or 'shop' into an Overpass statement."""
    if "~" in tag and "=" not in tag.split("~", 1)[0]:
        key, value = tag.split("~", 1)
        return f'nwr["{key}"~"{value}"]'
    if "=" in tag:
        key, value = tag.split("=", 1)
        if value.startswith("~"):
            return f'nwr["{key}"~"{value[1:]}"]'
        return f'nwr["{key}"="{value}"]'
    return f'nwr["{tag}"]'


def _cache_path(ql):
    digest = hashlib.sha1(ql.encode("utf-8")).hexdigest()[:16]
    return os.path.join(cache_dir("overpass"), digest + ".json")


def runtime_error(data):
    """The `remark` of a reply cut short on the server (timeout, out of memory), else None.

    Overpass sends these as HTTP 200 JSON holding a partial or empty element list."""
    remark = data.get("remark") if isinstance(data, dict) else None
    return remark if remark and "error" in str(remark).lower() else None


def endpoints():
    """The interpreter URLs in use: GEOCHALLENGE_OVERPASS (comma-separated) or ENDPOINTS."""
    urls = [part.strip() for part in os.environ.get(ENV_ENDPOINTS, "").split(",")]
    return list(dict.fromkeys(url for url in urls if url)) or list(ENDPOINTS)


def _host(url):
    return urllib.parse.urlsplit(str(url)).netloc or str(url)


def _snippet(text, size=160):
    """One line of an HTML or text reply, tags dropped, at most ``size`` characters."""
    text = " ".join(re.sub(r"<[^>]*>", " ", str(text or "")).split())
    return text if len(text) <= size else text[:size - 3] + "..."


def _utc(stamp):
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp))


def _say_once(key, text):
    if key not in _SAID:
        _SAID.add(key)
        print(text, file=sys.stderr, flush=True)


def classify(status, text):
    """What one reply says about this machine on that server.

    'ban' (the body says banned, whatever the status), 'rate' (429 / rate_limited: this
    IP's slots are used up), 'broken' (its database is unavailable, whatever the status),
    'busy' (503/504 or the dispatcher timeout: overcrowded), 'forbidden' (another 403),
    'rejected' (400 with an Overpass syntax error) or None.
    """
    low = str(text or "").lower()
    if "banned" in low:
        return "ban"
    if BROKEN_RE.search(low):
        return "broken"
    if status == 429 or RATE_MARK in low:
        return "rate"
    if status in (503, 504) or BUSY_MARK in low:
        return "busy"
    if status == 403:
        return "forbidden"
    if status == 400 and ("static error" in low or "parse error" in low):
        return "rejected"
    return None


def parse_status(text):
    """Seconds until this IP has a free slot, from an /api/status page; None if unknown."""
    text = str(text or "")
    if re.search(r"^\s*[1-9]\d* slots? available now", text, re.M):
        return 0.0
    waits = [float(n) for n in
             re.findall(r"Slot available after:[^\n]*?\bin (-?\d+) seconds?", text)]
    return max(0.0, min(waits)) if waits else None


def status_url(endpoint):
    """.../api/interpreter -> .../api/status (None for another URL shape)."""
    base = str(endpoint).split("?", 1)[0].rstrip("/")
    return base[:-len("interpreter")] + "status" if base.endswith("/interpreter") else None


# ---------------------------------------------------------------- per-machine state

def state_path():
    """The per-machine server state: marks, back-offs and daily query counts."""
    return os.path.join(cache_dir("overpass"), STATE_FILE)


def _number(value):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if ok else 0.0


def _load_state():
    """{"servers": {host: record}, "counts": {day: {host: n}}}; a missing, unreadable or
    malformed file (or part of one) reads as empty."""
    try:
        with open(state_path(), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError):
        data = None
    data = data if isinstance(data, dict) else {}
    servers = data.get("servers") if isinstance(data.get("servers"), dict) else {}
    counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
    return {"servers": {str(host): dict(record) for host, record in servers.items()
                        if isinstance(record, dict)},
            "counts": {str(day): {str(host): int(n) for host, n in per_host.items()
                                  if isinstance(n, int) and not isinstance(n, bool)}
                       for day, per_host in counts.items() if isinstance(per_host, dict)}}


def _save_state(state):
    path = None
    try:
        path = state_path()
        write_json_atomic(path, state, indent=1, sort_keys=True)
    except OSError as exc:
        _say_once(("state", path), f"overpass: cannot write {path} ({exc}); server marks "
                                   "and counts are not kept")


def _prune(state, now):
    for host, record in list(state["servers"].items()):
        if _number(record.get("until")) <= now:
            for key in ("kind", "until", "reason"):
                record.pop(key, None)
        backoff = _number(record.get("backoff_until"))
        if backoff <= now:
            record.pop("backoff_reason", None)
            if backoff + BACKOFF_MAX <= now:  # long quiet: the next push-back starts over
                record.pop("backoff_until", None)
                record.pop("streak", None)
        if not any(record.get(key) for key in ("kind", "backoff_until", "streak", "fails")):
            del state["servers"][host]
    for day in sorted(state["counts"])[:-COUNT_DAYS]:
        del state["counts"][day]


def _update(change):
    """Apply ``change(state, now)`` under the lock, re-reading the file first (other
    processes share it), then save; returns what ``change`` returned."""
    with _STATE_LOCK:
        now = time.time()
        state = _load_state()
        result = change(state, now)
        _prune(state, now)
        _save_state(state)
        return result


def _blocked(state, host, now):
    """(kind, until, reason) while ``host`` is marked or backed off, else None."""
    record = state["servers"].get(host) or {}
    until = _number(record.get("until"))
    if until > now and record.get("kind") in ("ban", "forbidden", "down", "broken"):
        return record["kind"], until, str(record.get("reason") or "")
    backoff = _number(record.get("backoff_until"))
    if backoff > now:
        return "backoff", backoff, str(record.get("backoff_reason") or "")
    return None


def _note_skip(host, mark):
    kind, until, reason = mark
    _say_once((host, kind), f"overpass: skipping {host} until {_utc(until)}: {_WHY[kind]}"
              + (f" ({_snippet(reason, 120)})" if reason else "") + f"; state {state_path()}")


def _mark(host, kind, ttl, reason):
    def change(state, now):
        state["servers"].setdefault(host, {}).update(
            kind=kind, until=now + ttl, reason=_snippet(reason, 200), fails=0)
        return now + ttl
    until = _update(change)
    _say_once((host, kind), f"overpass: {host}: {_WHY[kind]} ({_snippet(reason, 120)}); "
                            f"skipping it until {_utc(until)}. State {state_path()}; "
                            f"{ENV_ENDPOINTS} sets other servers")


def _connect_failed(host, exc):
    def change(state, now):
        record = state["servers"].setdefault(host, {})
        record["fails"] = int(_number(record.get("fails"))) + 1
        hard = record.get("kind") in ("ban", "forbidden") and _number(record.get("until")) > now
        if record["fails"] < CONNECT_FAILS or hard:
            return None
        record.update(kind="down", until=now + DOWN_TTL,
                      reason=f"{record['fails']} connection failures in a row, last: "
                             f"{_snippet(exc, 150)}")
        return now + DOWN_TTL
    until = _update(change)
    if until:
        _say_once((host, "down"), f"overpass: {host}: {_WHY['down']} ({_snippet(exc, 120)}); "
                                  f"skipping it until {_utc(until)} while another server "
                                  f"answers. State {state_path()}")


def _retry_after(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if 0 <= seconds < float("inf") else None


def _fetch_status(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=STATUS_TIMEOUT) as response:
        return response.read(ERROR_BYTES).decode("utf-8", "replace")


def _status_wait(endpoint):
    """Seconds until a slot frees up, read from the server's /api/status (None: unknown)."""
    url = status_url(endpoint)
    if not url:
        return None
    try:
        return parse_status(_fetch_status(url))
    except Exception:  # no status page on this server, or it failed: back off exponentially
        return None


def _backoff(endpoint, kind, reason, retry_after):
    host = _host(endpoint)
    seconds = _retry_after(retry_after)
    if seconds is None and kind == "rate":
        seconds = _status_wait(endpoint)

    def change(state, now):
        record = state["servers"].setdefault(host, {})
        streak = int(_number(record.get("streak"))) + 1
        if seconds is None:
            delay = BACKOFF_BASE * 2 ** (streak - 1)
        else:  # the server's slot time; a server that pushes back again (even one whose
            # status claims free slots) rests at least as long as the doubling says
            delay = seconds + 1.0
            if streak > 1:
                delay = max(delay, BACKOFF_BASE * 2 ** (streak - 2))
        delay = max(MIN_INTERVAL, min(delay, BACKOFF_MAX))
        record.update(backoff_until=now + delay, streak=streak, fails=0,
                      backoff_reason=_snippet(reason, 160) or kind)
        return delay
    delay = _update(change)
    what = "rate-limits this machine" if kind == "rate" else "is overcrowded"
    _say_once((host, "backoff"), f"overpass: {host} {what}; no query to it for {delay:.0f} s "
                                 "(longer if it keeps pushing back)")


def _answered(host, streak=True):
    """A reply came: the server is reachable (and, on success, no longer pushing back)."""
    record = _load_state()["servers"].get(host) or {}
    if not (record.get("fails") or (streak and record.get("streak"))):
        return

    def change(state, now):
        current = state["servers"].get(host)
        if current:
            current.pop("fails", None)
            if streak:
                current.pop("streak", None)
    _update(change)


def _count(host):
    def change(state, now):
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        per_host = state["counts"].setdefault(day, {})
        per_host[host] = per_host.get(host, 0) + 1
        return day, per_host[host]
    day, count = _update(change)
    if count > SOFT_DAILY_LIMIT:
        _say_once((host, "count", day),
                  f"overpass: {count} queries to {host} today ({day} UTC), past the soft limit "
                  f"of {SOFT_DAILY_LIMIT}/day/server (public instances allow about 10,000 a "
                  f"day per IP); slow down or set {ENV_ENDPOINTS} to a self-hosted instance")


# ---------------------------------------------------------------- transport and query

def http_request(url, data=None, timeout=90, headers=None):
    """POST ``data`` to one Overpass server once; returns the body text.

    An HTTP error status raises ServerReply with the status, the start of the body and
    Retry-After, so a ban or a rate limit can be told from an outage; transport failures
    raise as urllib raises them."""
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    body = data.encode("utf-8") if isinstance(data, str) else data
    request = urllib.request.Request(url, data=body, headers=hdrs)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise _server_reply(url, exc) from None


def _server_reply(url, exc):
    try:
        text = exc.read(ERROR_BYTES).decode("utf-8", "replace")
    except Exception:  # no body
        text = ""
    try:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
    except Exception:
        retry_after = None
    return ServerReply(url, exc.code, text, retry_after)


def _host_lock(host):
    with _LOCKS_GUARD:
        return _HOST_LOCKS.setdefault(host, threading.Lock())


def _ql_timeout(ql):
    """The server-side time limit a query asks for ([timeout:N]; Overpass default 180 s)."""
    found = re.search(r"\[timeout:(\d+)\]", str(ql))
    return int(found.group(1)) if found else 180


def _counts_against(exc, wait, timeout, ql):
    """Whether a transport failure counts toward marking the server down.

    A timeout of a try cut short by budget_s proves nothing, nor does a wait for the reply
    no longer than the query's own [timeout:N] (the server may still be working on it:
    urllib raises a bare TimeoutError there, a URLError while connecting)."""
    if isinstance(exc, TimeoutError):
        return wait >= timeout and wait > _ql_timeout(ql)
    if isinstance(getattr(exc, "reason", None), TimeoutError):
        return wait >= timeout
    return True


def _replied(endpoint, reply):
    """Act on an error reply (mark the server, back it off); returns the error to raise."""
    host = _host(endpoint)
    kind = classify(reply.status, reply.text)
    if kind == "ban":
        _mark(host, "ban", BAN_TTL, reply.text or f"HTTP {reply.status}")
    elif kind == "forbidden":
        _mark(host, "forbidden", DOWN_TTL, reply.text or "HTTP 403")
    elif kind == "broken":
        _mark(host, "broken", DOWN_TTL, reply.text or f"HTTP {reply.status}")
    elif kind in ("rate", "busy"):
        _backoff(endpoint, kind, reply.text or f"HTTP {reply.status}", reply.retry_after)
    else:
        _answered(host, streak=False)
    if kind == "rejected":
        return QueryRejected(f"Overpass rejected the query (HTTP 400): "
                             f"{_snippet(reply.text, 300)}")
    return reply


def _ask(endpoint, ql, timeout, started, budget_s):
    """One try at one server, one query per host at a time and paced; the parsed reply.

    Raises _Skip (marked meanwhile), _OutOfTime, QueryRejected, ServerReply, a transport
    error, or ServerReply(200) for a reply that is not JSON."""
    host = _host(endpoint)
    with _host_lock(host):
        mark = _blocked(_load_state(), host, time.time())
        if mark and mark[0] not in LAST_RESORT:  # these come here only as the last resort
            _note_skip(host, mark)
            raise _Skip(f"{host} skipped: {mark[0]} until {_utc(mark[1])}")
        ended = _LAST_END.get(host)
        if ended is not None:
            delay = ended + MIN_INTERVAL - _monotonic()
            if delay > 0:
                _sleep(min(delay, MIN_INTERVAL))
        wait = timeout
        if budget_s is not None:
            wait = min(timeout, budget_s - (time.time() - started))
            if wait < 5:
                raise _OutOfTime()
        _count(host)
        try:
            raw = http_request(endpoint, data="data=" + urllib.parse.quote(ql),
                               timeout=wait, headers={"Accept": "*/*"})
        except ServerReply as exc:
            raise _replied(endpoint, exc) from None
        except urllib.error.HTTPError as exc:  # a stand-in transport raising urllib's error
            raise _replied(endpoint, _server_reply(endpoint, exc)) from None
        except TRANSPORT_ERRORS as exc:
            if _counts_against(exc, wait, timeout, ql):
                _connect_failed(host, exc)
            raise
        finally:
            _LAST_END[host] = _monotonic()
        try:
            data = json.loads(raw)
        except ValueError:
            head = raw[:ERROR_BYTES]
            if head.lstrip().startswith(("{", "[")):  # cut-off JSON: its tag values say nothing
                head = "reply is not valid JSON"     # about this machine (a name "Banned ...")
            raise _replied(endpoint, ServerReply(endpoint, 200, head)) from None
        remark = data.get("remark") if isinstance(data, dict) else None
        if remark and classify(200, remark) in ("ban", "broken"):
            raise _replied(endpoint, ServerReply(endpoint, 200, str(remark)))
        _answered(host)
        return data


def _round(order, started, budget_s):
    """The servers to try this round, in order: the unmarked ones; when none is left, those
    marked down (a local outage looks like that); else, after waiting for it, the first
    backed-off one. Raises when every server is banned or forbidden, or backs off longer
    than MAX_WAIT (or what is left of budget_s)."""
    now = time.time()
    state = _load_state()
    marks = [(url, _blocked(state, _host(url), now)) for url in order]
    usable = [url for url, mark in marks if mark is None]
    if not usable:
        usable = [url for url, mark in marks if mark[0] in LAST_RESORT]
    for url, mark in marks:
        if mark and url not in usable:
            _note_skip(_host(url), mark)
    if usable:
        return usable
    waits = sorted((mark[1], url) for url, mark in marks if mark[0] == "backoff")
    if waits:
        until, url = waits[0]
        room = MAX_WAIT if budget_s is None else min(MAX_WAIT, budget_s - (now - started) - 5)
        if until - now <= room:
            _sleep(until - now + 0.05)
            return [url]
    reasons = "; ".join(f"{_host(url)}: {mark[0]} until {_utc(mark[1])}" for url, mark in marks)
    raise RuntimeError(f"Overpass: no usable server ({reasons}); state {state_path()}; "
                       f"{ENV_ENDPOINTS} sets other servers")


def _store(path, data):
    try:
        write_json_atomic(path, data)
    except OSError:  # an unwritable cache must not lose the answer
        pass


def query(ql, timeout=90, use_cache=True, budget_s=None):
    """POST one QL query, trying every usable endpoint (3 rounds); answers are cached CACHE_TTL.

    ``budget_s`` caps the wall clock of all tries together (each try's timeout is cut to the
    time left), so a slow or failing Overpass cannot eat a caller's whole time budget. A reply
    whose remark reports a runtime error is returned but never cached. Servers marked
    unavailable for this machine are skipped and pushed-back ones rested (module docstring).
    """
    started = time.time()
    path = _cache_path(ql)
    if use_cache and os.path.exists(path):
        if time.time() - os.path.getmtime(path) < CACHE_TTL:
            try:
                with open(path) as handle:
                    data = json.load(handle)
                _LAST.update(endpoint=None, cached=True,
                             seconds=round(time.time() - started, 3))
                return data
            except ValueError:
                pass
    urls = endpoints()
    start = _RR[0] % len(urls)
    _RR[0] = (start + 1) % len(urls)
    order = urls[start:] + urls[:start]
    last = None
    for round_number in range(3):
        for endpoint in _round(order, started, budget_s):
            try:
                data = _ask(endpoint, ql, timeout, started, budget_s)
            except _OutOfTime:
                raise RuntimeError(f"Overpass: no answer within {budget_s:.0f} s ({last})") \
                    from None
            except QueryRejected:
                raise
            except Exception as exc:  # endpoint down / busy / marked / bad json
                last = exc
                continue
            if not runtime_error(data):  # a cut-short answer must not stand for 24 h
                _store(path, data)
            _LAST.update(endpoint=endpoint, cached=False,
                         seconds=round(time.time() - started, 3))
            return data
        if round_number < 2:
            time.sleep(2)
    raise RuntimeError(f"Overpass unavailable: {last}")


def _forget():
    """Drop this process's pacing, printed notes and rotation (tests: a fresh process)."""
    _LAST_END.clear()
    _SAID.clear()
    _RR[0] = 0


def around_union(lat, lon, tags, radius):
    """The QL union of every ``tags`` feature within ``radius`` m of a point (no output)."""
    statements = "".join(f"  {_filter(tag)}(around:{radius},{lat},{lon});\n" for tag in tags)
    return f"(\n{statements})"


def around(lat, lon, tags, radius=250, timeout=90, named_only=False):
    union = around_union(lat, lon, tags, radius)
    ql = f"[out:json][timeout:{timeout}];\n{union};\nout center tags;"
    data = query(ql, timeout=timeout + 30)
    result = around_result(data.get("elements", []), lat, lon, named_only=named_only)
    if runtime_error(data):  # the server cut the query short: the list may be partial
        result["remark"] = data["remark"]
    return result


def around_result(items, lat, lon, named_only=False):
    """`around`'s reply shape for raw Overpass elements: distance and bearing from the point,
    KEEP_TAGS only, items without coordinates dropped, nearest first; the endpoint, cache
    flag and seconds of the last query."""
    elements = []
    for item in items:
        center = item.get("center") or {}
        y = item.get("lat", center.get("lat"))
        x = item.get("lon", center.get("lon"))
        if y is None or x is None:
            continue
        tags_out = {k: v for k, v in (item.get("tags") or {}).items() if k in KEEP_TAGS}
        elements.append({
            "type": item.get("type"), "id": item.get("id"),
            "lat": y, "lon": x,
            "distance_km": round(haversine_km(lat, lon, y, x), 3),
            "bearing": round(bearing_deg(lat, lon, y, x), 1),
            "tags": tags_out,
        })
    if named_only:
        elements = [element for element in elements if element["tags"].get("name")]
    elements.sort(key=lambda element: element["distance_km"])
    return {"count": len(elements), "elements": elements,
            "endpoint": _LAST["endpoint"], "cached": _LAST["cached"],
            "seconds": _LAST["seconds"]}
