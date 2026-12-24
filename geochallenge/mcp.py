"""`geochal mcp`: the tools for programs that speak the Model Context Protocol (Claude Desktop,
Cursor and others without a shell), one JSON message a line on stdin and stdout.

Older clients shake hands first (`initialize`), newer ones (2026-07-28) name their version in
every request; both are served. A tool call is a process of its own: it can be cancelled, and
nothing it prints gets between the messages.
"""
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

from . import __version__
from .agent.registry import Tool, brain_registry, catalog_text, check_command, command_names
from .agent.session import shown_text
from .bench.run import _kill_group
from .util import PROJECT_ROOT, cache_dir

# this package, whatever lies in the folder the client was started in (`-m` looks there first)
PROGRAM = [sys.executable, "-c", "import sys; sys.path[0] = sys.argv.pop(1); "
           "from geochallenge.cli import main; sys.exit(main())", PROJECT_ROOT]
META = "io.modelcontextprotocol/"
MODERN = "2026-07-28"
# shortcut: a client of 2025-03-26 might send several requests in one line, which no other version
# knows and `take` refuses; serve them if one ever does
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER = {"name": "geochallenge", "version": __version__}
LIMIT_S = 1500  # of one call; `locate` ends by itself after 1200
BEAT_S = 10  # between two signs of life
FRESH_MS = 3600 * 1000  # how long a client may keep the list of tools
# for an assistant; the loop's own model does without them, as it was measured
MORE = (
    Tool("shadow", "shadow", "The latitudes that fit a shadow: its length over the height of what "
         "throws it, its compass direction and the local time.", "shadow --date 2024-06-21 "
         "--time 14:00 --utc-offset 2 --bearing 0 --ratio 0.55", "free"),
    Tool("street", "street", "Open street-level pictures near a point (Panoramax); with --out "
         "their thumbnails are saved, at most 12.", "street --lat LAT --lon LON --radius 300 "
         "--out {out}/street", "low"),
    Tool("refphotos", "refphotos", "Geotagged photos near a point (Wikimedia Commons, Camptocamp); "
         "with --out they are downloaded.", "refphotos --lat LAT --lon LON --radius-m 500 "
         "--limit 20 --out {out}/refphotos", "low"),
)

INSTRUCTIONS = (
    "Finds out where photos were taken. Start with `locate`: it gives the best place known, with "
    "a radius. `run` offers the single tools: place names to coordinates (geocode-name), Street "
    "View at a point (pano, streetview, scan, solve), OpenStreetMap features (osm), a sign that "
    "names a town (corridor), same-place checks (match, verify), tables of clues.\n"
    "A place is confirmed only by a `solve` or `corridor` verdict FOUND, a `sites` row marked * or "
    "`terrain-locate` CONFIRMED-TERRAIN. Everything else, what you see in the photo included, is a "
    "lead: call it one and give the radius. Take coordinates from a tool's result, never from "
    "memory.\n"
    "Not for a game round that is still open (GeoGuessr forbids outside help in every mode, solo "
    "included), and not to find or follow a private person.")


class Fault(Exception):
    """An answer that is a protocol error: Fault(code, message[, data])."""


def _offered():
    return (*brain_registry(vision=False), *MORE)


def _tools():
    names = command_names(_offered())
    return [
        {"name": "locate", "title": "Where was this photo taken?",
         "description": "Says where a photo was taken: the place, coordinates, a radius, other "
                        "places it could be, the clues seen, and a page with a map. A vision model "
                        "looks at it once, about 10 s. With quick=false the tools then search for "
                        "the exact spot, up to 20 minutes, which needs the full installation and "
                        "an NVIDIA GPU: only when the exact spot is wanted. The answer is a LEAD "
                        "unless it says "
                        "CONFIRMED. The photo's pixels go to the model's provider; with quick="
                        "false also to Yandex's image search and, if it was set up, Google's.",
         "inputSchema": {
             "type": "object", "required": ["photos"], "additionalProperties": False,
             "properties": {
                 "photos": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                            "description": "whole paths of files on this computer. Several photos "
                                           "of ONE place (other directions, signs nearby) make the "
                                           "answer better; a 360 degree panorama is fine"},
                 "hint": {"type": "string",
                          "description": "what is known already: a country, a region, a year"},
                 "quick": {"type": "boolean", "default": True,
                           "description": "only the look; false: also search the exact spot"}}}},
        {"name": "run", "title": "One geolocation tool",
         "description": f"Runs one of these commands and returns its result: {', '.join(names)}. "
                        "`help` lists them with usage and cost, `help NAME` the options of one. "
                        "One command, no shell; a name or path with spaces or an apostrophe goes "
                        "in double quotes. Files are named by their whole path. `ris` uploads the "
                        f"photo to Yandex{', `lens` to Google' if 'lens' in names else ''}.",
         "inputSchema": {
             "type": "object", "required": ["command"], "additionalProperties": False,
             "properties": {"command": {
                 "type": "string", "description": 'for example: geocode-name "Dam, Amsterdam"'}}}}]


def _answer(method, params):
    """The result of every method but tools/call."""
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in LEGACY else LEGACY[0],
                "capabilities": {"tools": {}}, "serverInfo": SERVER, "instructions": INSTRUCTIONS}
    if method == "server/discover":
        return {"supportedVersions": [MODERN, *LEGACY], "capabilities": {"tools": {}},
                "instructions": INSTRUCTIONS, "ttlMs": FRESH_MS, "cacheScope": "public"}
    if method == "tools/list":
        return {"tools": _tools(), "ttlMs": FRESH_MS, "cacheScope": "public"}
    if method == "ping":
        return {}
    raise Fault(-32601, f"no method {method}")


def _said(text, wrong=False):
    return {"content": [{"type": "text", "text": text}], "isError": wrong}


def _words(name, given, options):
    """The words after `geochal` for one call; ValueError says what is wrong with it."""
    known = {"run": ("command",), "locate": ("photos", "hint", "quick")}.get(name)
    if not known:
        raise Fault(-32602, f"no tool {name}")
    unknown = ", ".join(sorted(set(given) - set(known)))
    if unknown:
        raise ValueError(f"unknown: {unknown}. {name} takes {', '.join(known)}")
    if name == "run":
        line = given.get("command")
        line = line if isinstance(line, str) else ""
        if len(line) > 10_000:
            raise ValueError("this command is too long")
        try:
            words, wrong = check_command(re.sub(r"^\s*help\s+([\w-]+)\s*$", r"\1 --help", line),
                                         _offered())
        except ValueError as exc:
            raise ValueError(f"{exc}: put a name with an apostrophe in double quotes") from exc
        if wrong:
            raise ValueError(f"{wrong}; `help` lists the commands")
        return ["--json", *words]
    photos, hint, quick = given.get("photos"), given.get("hint"), given.get("quick", True)
    if not isinstance(photos, list) or not photos:
        raise ValueError("photos: a list of file names")
    for photo in photos:  # a whole path is never read as an option
        if not isinstance(photo, str) or not os.path.isabs(photo) or not os.path.isfile(photo):
            raise ValueError(f"photos: no file {photo!r} (the whole path, as this computer names "
                             "it; under WSL C:\\ is /mnt/c/)")
    if not isinstance(quick, bool) or not isinstance(hint, (str, type(None))):
        raise ValueError("hint is a text, quick true or false")
    return ["locate", *photos, *(["--quick"] if quick else []),
            *([f"--hint={hint}"] if hint else []), *options]


def _notes_end(notes, size=2000):
    """The end of what a running command wrote to stderr; its own place in the file stays."""
    end = os.fstat(notes.fileno()).st_size
    return os.pread(notes.fileno(), size, max(0, end - size)).decode("utf-8", "replace").strip()


class Server:
    def __init__(self, out, options=()):
        self.out, self.options = out, list(options)
        self.lock, self.running = threading.Lock(), {}

    def send(self, message):
        with self.lock:
            self.out.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            self.out.flush()

    def result(self, number, result, modern):
        if modern:
            result = {"resultType": "complete", "_meta": {META + "serverInfo": SERVER}, **result}
        self.send({"id": number, "result": result})

    def take(self, line):
        """Serve one line. A tool call goes on by itself, so the next line never waits."""
        number = {}
        try:
            try:
                message = json.loads(line)
            except ValueError as exc:
                raise Fault(-32700, f"not JSON: {exc}")
            if not isinstance(message, dict) or not isinstance(message.get("method"), str):
                raise Fault(-32600, "one request or notification a line")
            method, params = message["method"], message.get("params") or {}
            if "id" not in message:
                if method == "notifications/cancelled" and isinstance(params, dict):
                    self.cancel(params.get("requestId"))
                return
            if not isinstance(message["id"], (str, int)):
                raise Fault(-32600, "an id is a text or a whole number")
            number = {"id": message["id"]}
            meta = (params.get("_meta") or {}) if isinstance(params, dict) else None
            if not isinstance(meta, dict):
                raise Fault(-32602, "params and _meta are objects")
            version = meta.get(META + "protocolVersion")
            if version not in (None, MODERN, *LEGACY):
                raise Fault(-32022, "Unsupported protocol version",
                            {"supported": [MODERN, *LEGACY], "requested": version})
            if version == MODERN and META + "clientCapabilities" not in meta:
                raise Fault(-32602, f"_meta lacks {META}clientCapabilities")
            if method == "tools/call":
                self.call(message["id"], params, meta.get("progressToken"), version == MODERN)
            else:
                self.result(message["id"], _answer(method, params), version == MODERN)
        except Exception as fault:  # an error of one call never ends the server
            if not isinstance(fault, Fault):
                fault = Fault(-32603, f"{type(fault).__name__}: {fault}")
            code, text, *data = fault.args
            self.send({**number, "error": {"code": code, "message": text,
                                           **({"data": data[0]} if data else {})}})

    def call(self, number, params, token, modern):
        name, given = params.get("name"), params.get("arguments") or {}
        if not isinstance(given, dict):
            raise Fault(-32602, "arguments are an object")
        if name == "run" and str(given.get("command")).strip() == "help":
            out = cache_dir("mcp", f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
            listed = catalog_text("PHOTO", out, _offered()).replace("`look ", "open `")
            return self.result(number, _said(  # `look` is a word of the loop's models only
                f"Give every call an --out of its own.\n{listed}"), modern)
        notes = tempfile.TemporaryFile()
        try:
            words = _words(name, given, self.options)
            child = self.running[number] = subprocess.Popen(
                [*PROGRAM, *words], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=notes,
                start_new_session=True)
        except (ValueError, OSError) as exc:  # the model can mend it: a result, not a fault
            notes.close()
            return self.result(number, _said(str(exc), wrong=True), modern)
        threading.Thread(target=self.wait, args=(number, child, notes, token, modern),
                         daemon=True).start()

    def wait(self, number, child, notes, token, modern):
        began, late, printed = time.monotonic(), False, None
        with notes:
            while printed is None:
                try:
                    printed = child.communicate(timeout=BEAT_S)[0].decode("utf-8", "replace")
                except subprocess.TimeoutExpired:
                    spent = time.monotonic() - began
                    if spent > LIMIT_S:
                        late = True
                        _kill_group(child)
                    elif token is not None and number in self.running:
                        lines = _notes_end(notes).splitlines()
                        self.send({"method": "notifications/progress", "params": {
                            "progressToken": token, "progress": round(spent, 2),
                            "message": f"{spent:.0f} s. {lines[-1] if lines else ''}"}})
            notes_end = _notes_end(notes)
        _kill_group(child, grace=3)  # no worker of it keeps the GPU
        if self.running.pop(number, None) is None:
            return  # cancelled: nothing more is said about it
        try:
            printed = json.loads(printed)
        except ValueError:  # `locate` and --help print text
            printed = printed.strip()
        text = shown_text(printed, "the rest is left out") if printed else notes_end
        if late:
            text = f"stopped after {LIMIT_S / 60:.0f} minutes. {text}"
        self.result(number, _said(text, wrong=late or child.returncode != 0), modern)

    def cancel(self, number):
        child = self.running.pop(number, None) if isinstance(number, (str, int)) else None
        if child:
            threading.Thread(target=_kill_group, args=(child,), daemon=True).start()

    def close(self):
        running, self.running = self.running, {}
        for child in running.values():
            _kill_group(child, grace=3)


def serve(lines, out, options=()):
    """Answer until the client closes our input; ``options`` go with every `locate`."""
    server = Server(out, options)
    try:
        for line in lines:
            if line.strip():
                server.take(line)
    finally:
        server.close()
