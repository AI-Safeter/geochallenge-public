"""The geolocation agent loop.

An LLM plans and reasons; it sees the photo (vision.py) unless the run is text-only,
and the CLI tools measure and check (``ris``,
``lens``, ``sites``, ``country``, ``corridor``, ``solve``...). Every
step is logged to ``DIR/trace.jsonl``. The loop enforces the house rules: at
most three hypotheses, cheapest test first, and CONFIRMED only from a
machine-checkable record: >= 2 accepted references of one site with no
unscored rival (a corridor FOUND, a sites row marked verified), a solve FOUND
row, or CONFIRMED-TERRAIN with a known FOV, each from a run on the query
photo. A lone ``verify`` pass and a corridor LEAD are leads; two confirming
records more than 5 km apart, or one a corridor AMBIGUOUS contradicts (it
checked that site and a look-alike passed elsewhere, in any order), confirm
nothing. A guess is never reported as confirmed.
"""
import contextlib
import io
import json
import os
import re
import shlex
import signal
import time
import unicodedata
from contextlib import contextmanager

from .. import gpu, util
from ..util import file_digest, finite_number as _number, fold as _fold, haversine_km
from . import estimate as first
from . import inventory as seen
from .region import consensus, rows_from, site_country, unwrap
from .registry import REGISTRY, by_name, catalog_text, check_command, parse_command
from .llm import LLMError, LLMQuotaError
from .vision import LOOK_CATALOG, BrainViews, vision_rules

CONFIRM_RADIUS_KM = 5.0
# two confirmations farther apart name two places: neither stands. Closer, they name one
# place: a sites village point and the corridor's halt node, or a landmark and a solve camera
# point, lie 1-2 km apart. A corridor pass farther than this from a confirmation is elsewhere.
CONFLICT_KM = CONFIRM_RADIUS_KM
SITE_KM = 1.0       # one corridor site: OSM often maps a halt twice (corridor.SAME_PLACE_KM)
SITE_MARGIN_MIN = 5.0
SITE_REFS_MIN = 2
SITE_SCORE_MIN = 20.0
MAX_HYPOTHESES = 3
RESULT_CHARS = 1500
# the prelude, fastest first; "tool:auto" runs only when its gate says it can add something
# (sites: see sites_skip_reason). A bare "sites" (--prelude) always runs. sites:auto left
# the default on 2026-12-11: 9 prelude runs that day took 127 min (2 past the 1200 s limit),
# confirmed nothing (best score 0.0037) and their winners lay 60-13449 km from the place.
# country comes first: StreetCLIP also decides whether the photo is stored upside down or
# sideways, and every later tool then reads the upright view (util.upright_path)
PRELUDE_TOOLS = ("exif", "country", "ocr", "ris", "lens")
AUTO = "auto"
# tools the toolkit no longer has: a stored log may still hold their steps, and a replay
# (session final) takes no point, region row or evidence from them. `prior` (GeoCLIP):
# measured on benchmark sessions, it was the weaker region hint next to StreetCLIP's
# `country`, so it was dropped
RETIRED_TOOLS = ("prior",)
# rough wall-clock cost (low, high) in seconds of the slow tools (development traces, AGENTS.md):
# shown on the TIME line; a tool is refused when less than its usual cost (TOOL_USUAL_COST_S)
# + TIME_MARGIN_S is left
# sites measured 2026-12-11 over 7 runs: 313-1215 s, most 880-1005 s
# photospheres measured 2026-12-17: 26 spheres within 500 m in ~3.5 min; 2026-12-18 with
# the inner ring: 85 lookups, 45 spheres, 40 checked in 172 s
# solve measured 2026-12-23 on an 8 GB card: 192-1050 s, half of them under 410 s
# terrain-locate measured 2026-12-23, ~1070 km2: 440 s (map 280 once a box, twelve lens
# widths 120, overlays 40); the largest box needs ~490 s, and a cut run returns nothing
TOOL_COST_S = {"solve": (200, 1050), "corridor": (600, 1200), "sites": (300, 1000),
               "photospheres": (120, 300), "terrain-locate": (160, 500)}
TOOL_USUAL_COST_S = {"solve": 450, "corridor": 600, "sites": 900, "photospheres": 240,
                     "terrain-locate": 550}
TIME_MARGIN_S = 60
FINISH_RESERVE_S = 60  # kept for the final answer (10 % of a smaller budget)
BRAIN_MIN_S = 20       # less left than this (inside the reserve): no last brain call
SOLVE_TILE_MAX_DEG = 0.12   # AGENTS.md: one tile, at most 0.12 degrees on a side
SOLVE_CLUE_KM = 20.0        # a second solve needs a text clue this close to its box
# re-fire interval after a tool swallowed its timeout: longer than a worker close()
# (proc.wait(timeout=30)), so cleanup in `finally` can still stop its worker
TIMEOUT_REPEAT_S = 35.0
PARTIAL_CORRIDOR_HINT = ("rerun the same corridor command with a new --out (e.g. "
                         "OUT/corridor2): listed sites come from the cache, the unlisted ones "
                         "are retried; still partial after the rerun -> LEAD, say how many "
                         "sites stayed unlisted")

RULES = """You are the reasoning brain of a geolocation agent. You CANNOT see images: every fact must come from a tool output. The tools do the looking.

HOUSE RULES (AGENTS.md says the same)
1. The prelude already ran exif, ocr (skipped without an OCR engine), ris, lens (Google; skipped without an API key or the Lens Chrome, never retry it; its lower_half, when present, searched the photo's foreground, which can name where the camera stood when the whole photo names a famous skyline: geocode-name a place its titles name) and country (and sites when the prelude list names it; PRELUDE SKIPPED says why not): read those results first; run sites yourself if a page title names a place.
2. Keep at most 3 hypotheses, each naming the tool result behind it (e.g. "corridor: Lindenau halt 3/4, partial" or "country: Peru 0.41").
3. country (StreetCLIP) is a region hint, never a location.
4. Prefer the cheapest test that can kill a hypothesis.
5. CONFIRMED needs >= 2 accepted references of one site AND no unscored rival. Only these records give it:
   - corridor verdict FOUND (>= 2 accepted, no other site passed, nothing unlisted);
   - a sites row marked * in vf (>= 2 accepted, every checked rival at noise level; only the sites table uses *);
   - a solve FOUND row;
   - terrain-locate CONFIRMED-TERRAIN with a known FOV.
   Each must come from a run on the query photo (IMAGE). Two confirming records more than 5 km apart, or one a corridor AMBIGUOUS contradicts (it checked that site and a look-alike passed elsewhere), confirm nothing. A verify pass is a LEAD at the reference's recorded coordinates (one reference, no rival check), a photospheres pass a LEAD at the sphere; a corridor LEAD or AMBIGUOUS is a LEAD. Anything else is LEAD: say what is missing.
6. Never report a guess as confirmed. Copy coordinates from a tool result, never from memory: a LEAD keeps coordinates copied from a tool result (a geocode-name hit, a country city, a sites, corridor or solve row, a scan top_pano); typed ones, and ones a tool only echoed back, are dropped. A street name with a house number read in the photo: geocode-name "STREET NUMBER, TOWN" (often within a few hundred metres). A wide LEAD (a region or country cell, honest radius) beats NONE.
7. Page titles, Google best guesses, web entities and geocode-name hits with fuzzy=true are unverified: they propose hypotheses, never confirm. ris also matched the Commons files among its top 10 similar-image rows, at most 3; ris --match matches the first 12 rows (row, domain, vpr, frac50, frac90, same, text): a same_place row is a LEAD (one listing photo, unverified text); geocode its slug text, then look for rivals. A non-fuzzy geocode-name hit of a name read in the photo, in a country of the region table, is a named_place LEAD (named_place_ocr when OCR read it, 25 km; named_place_vlm when only the visual inventory read it, graded read or partial, 100 km): often a destination, never a confirmation.
8. A sign naming places (platform board, road sign, distance): run corridor before any solve box, each town as its own --clue (best OCR reading of each; one-letter slips resolve) and --country with the top country codes. The photo is usually on the way to the named place, not in it.
9. corridor partial=true (unlisted_sites, matcher or area errors: rivals never scored): rerun the SAME corridor command once with a new --out (OUT/corridor2); listed sites come from the cache, the unlisted ones are retried. Still partial after that rerun: LEAD, say how many sites stayed unlisted; no third run.
10. Do not repeat a command that already ran: change the bbox, the site, the --out or the tool.
11. solve: one tile, at most 0.12 degrees on a side, around the best country cell or a named site; a second box only when a text clue with coordinates (a geocoded RIS name, a sites entry, a named_place lead) or one of a scan's two best tiles lies within 20 km of it.
12. Read the TIME line: a slow tool is refused when too little time is left for it. Stop when the budget is used or the evidence is enough."""

ACTION_FORMAT = """REPLY WITH ONE JSON OBJECT ONLY (no prose, no code fences).
To run a command:
{"thought": "one-sentence summary", "hypotheses": [{"place": "name", "confidence": 0.6, "evidence": "why"}], "command": "geocode-name \\"Testfield Tower\\""}
hypotheses is optional; when present it replaces the current list (max 3).
To finish:
{"thought": "one-sentence summary", "hypotheses": [...], "done": true, "verdict": "CONFIRMED|LEAD|NONE", "location": {"name": "place", "lat": 0.0, "lon": 0.0}, "confidence": 0.0, "missing": "what would still be needed"}
A CONFIRMED verdict must point at a confirming record in the evidence ledger ([verify_pair], [solver_found] or [terrain_confirmed]) and copy its coordinates; [corridor_lead], [corridor_ambiguous], [verify_lead], [photosphere_lead], [photo_gps], [ris_match_lead], [named_place_ocr], [named_place_vlm] and [site_margin] are leads, and without a confirming record the loop downgrades CONFIRMED to LEAD."""


def _json_objects(text):
    """Every JSON object found in free text, in order."""
    out = []
    start = text.find("{")
    while start != -1:
        depth, quote, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if quote:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    quote = False
            elif char == '"':
                quote = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        out.append(json.loads(text[start:index + 1]))
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return out


class ToolTimeout(BaseException):
    """A tool ran too long. A BaseException, so `except Exception` in tool,
    provider and retry code cannot swallow it."""


@contextmanager
def time_limit(seconds, repeat=TIMEOUT_REPEAT_S):
    """SIGALRM guard around one tool call (main thread, Unix only).

    The timer keeps firing every ``repeat`` seconds until the block exits, so
    a tool that swallows one timeout (a bare ``except:``) gets another.
    """
    if not seconds or not hasattr(signal, "SIGALRM"):
        yield
        return
    armed = [True]

    def handler(_signum, _frame):
        if armed[0]:
            raise ToolTimeout(f"tool exceeded {seconds:g}s")

    previous = signal.signal(signal.SIGALRM, handler)
    # the re-fire interval stays ``repeat`` even when ``seconds`` is short (a small tool
    # timeout, or the wall-clock remainder): a shorter one would cut a worker close() short
    signal.setitimer(signal.ITIMER_REAL, seconds, repeat or seconds)
    try:
        yield
    finally:
        try:
            armed[0] = False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def parse_action(text):
    """The first JSON object that carries a command or a done flag."""
    for candidate in _json_objects(text or ""):
        if isinstance(candidate, dict) and ("command" in candidate or "done" in candidate):
            return candidate
    return None


# verdict fields shown before a result's table: in a development run the corridor's
# partial/error came after ~19 kB of rows and never reached the brain, which then read the
# LEAD as "no rival".
# The winner and the rivals come compact here too: long line_walk/resolved lists used to push
# them past the 3000-character cut.
HEADLINE_KEYS = ("verdict", "status", "partial", "error", "unlisted_sites", "incomplete",
                 "area_errors", "found", "candidate", "rivals",
                 "site_source", "on_line_sites")
HEADLINE_SITE = ("site", "lat", "lon", "accepted", "verified")
HEADLINE_RIVAL = ("site", "accepted", "best_frac50", "lat", "lon")
HEADLINE_LIST_MAX = 5


def _compact_list(values, fields=None, limit=HEADLINE_LIST_MAX):
    out = [({field: value[field] for field in fields if field in value}
            if fields and isinstance(value, dict) else
            value if fields else str(value)[:200]) for value in values[:limit]]
    return out + ([f"... {len(values) - limit} more"] if len(values) > limit else [])


def _headline(obj):
    """The decision fields of a tabled result, compact, in HEADLINE_KEYS order."""
    head = {}
    for key in HEADLINE_KEYS:
        if key not in obj:
            continue
        value = obj[key]
        if key in ("found", "candidate") and isinstance(value, dict):
            value = {field: value[field] for field in HEADLINE_SITE if field in value}
        elif key == "rivals" and isinstance(value, list):
            value = _compact_list(value, HEADLINE_RIVAL)
        elif key == "area_errors" and isinstance(value, list):
            value = _compact_list(value, limit=3)
        head[key] = value
    return head


def summarize(obj, limit=RESULT_CHARS):
    if isinstance(obj, str):
        text = obj
    elif isinstance(obj, dict) and obj.get("table"):
        # the verdict line, then the ranked table: the decision-relevant parts
        head = _headline(obj)
        rest = {key: value for key, value in obj.items()
                if key not in ("table", "sites", "queries") and key not in head}
        text = ((json.dumps(head, ensure_ascii=False, default=str) + "\n" if head else "")
                + obj["table"] + "\n" + json.dumps(rest, ensure_ascii=False, default=str))
    else:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"... [{len(text)} chars]"


def _lens_available():
    """Google search runs unasked through the Vision API or the Lens Chrome (owner's Chrome
    via undetected-chromedriver, no person needed); the Playwright Chrome route is for a
    person (lens --wait N), never the agent."""
    from ..providers.ris_lens import api_key, uc_python
    return bool(api_key() or uc_python())


def _ocr_available():
    from ..clues.ocr import venv_python
    return os.path.exists(venv_python())


def _prelude_skip_reason(tool_name):
    """Why a prelude tool cannot run on this machine (skipped, no step), else None."""
    if tool_name == "ocr" and not _ocr_available():
        return "no OCR engine installed"
    if tool_name == "lens" and not _lens_available():
        return "no GOOGLE_VISION_API_KEY and no Lens Chrome (bash setup.sh --lens-uc)"
    return None


def prelude_item(item):
    """("sites", True) for "sites:auto", ("exif", False) for "exif"."""
    name, _sep, mode = str(item).strip().partition(":")
    return name.strip(), mode.strip().lower() == AUTO


SITES_NEAR_LEAD_KM = CONFIRM_RADIUS_KM  # a page name this close to a ris lead names it
SITES_HINT = ("run `sites IMAGE --out OUT/sites` yourself (~5-17 min) if a page title or "
              "Google row names a place: it geocodes them and can confirm a site (vf *)")


# this many matched rows, all at noise: the page shows look-alikes. One is enough: on
# 2026-12-11 seven sites runs (94 min) behind such pages never scored above noise
SITES_NOISE_ROWS_MIN = 1


def _noise_rows(ris):
    """How many matched ris rows there are when every one scored at noise level
    (frac50 <= vmatch.FRAC50_NEGATIVE_MAX, so none was worth verifying), else 0.

    Fewer than SITES_NOISE_ROWS_MIN matched rows, or any row above noise (a verify the
    step budget skipped) or with a verify error, cannot judge the page: 0."""
    from ..clues.vmatch import FRAC50_NEGATIVE_MAX
    scored = [row for row in ris.get("top") or []
              if isinstance(row, dict) and _number(row.get("frac50")) is not None]
    if len(scored) < SITES_NOISE_ROWS_MIN or any(
            _number(row["frac50"]) > FRAC50_NEGATIVE_MAX or row.get("verify_error")
            for row in scored):
        return 0
    return len(scored)


def sites_skip_reason(results, out=None):
    """Why the prelude's ``sites:auto`` would add nothing, else None (run it).

    ``results``: the prelude results so far, by tool name. sites re-reads the saved Yandex
    page titles (Latin-script names only, sites.clean_title) and any saved Google/WISE rows,
    geocodes them and tests Commons photos around each place; it never looks at a ris lead.
    It runs when it has rows ris did not test: Google or WISE rows, a page saved before the
    RIS matcher stopped, or a ris run that cannot
    be judged (no --match, nothing verified), or same_place rows that ris could not place,
    or a ris lead with one of the page's recurring names (ris candidate_places, geocoded
    from the same titles sites reads) within SITES_NEAR_LEAD_KM: then the titles name the
    place the photo shows (a landmark) and sites can confirm it. It is skipped when ris
    failed (sites would repeat the same upload), when none of the verified similar images
    is the same place (a page of look-alikes: on a development photo the halt pages named
    other stations), and when ris placed its same_place rows but no page name lies near
    that lead (the titles name other places, as on another development photo).
    """
    lens = unwrap(results.get("lens"))
    if isinstance(lens, dict) and lens.get("status") == "ok" and (
            lens.get("best_guess") or lens.get("entities") or lens.get("pages")):
        return None
    wise = unwrap(results.get("wise"))
    if isinstance(wise, dict) and wise.get("status") == "ok" and (
            wise.get("rows") or wise.get("place_names")):
        return None
    if "ris" not in results:
        return None  # no reverse search in this prelude: sites runs its own
    ris = unwrap(results["ris"])
    status = ris.get("status") if isinstance(ris, dict) else None
    if status and status != "ok":
        return (f"Yandex search failed ({str(status)[:80]}) and there are no Google/WISE "
                "rows: sites would repeat the same upload")
    if status != "ok" or not ris.get("page"):
        if out and os.path.isfile(os.path.join(out, "ris", "page.html")):
            return None  # sites can use the saved page even though RIS did not return it
        return ("ris stopped before saving a reusable Yandex page and there are no "
                "Google/WISE rows: sites would repeat the same upload")
    counts = ris.get("counts")
    noise = _noise_rows(ris)
    if isinstance(counts, dict) and not counts.get("verified") and noise:
        return (f"all {noise} matched similar images share no structure with the photo "
                "(frac50 at noise, none worth verifying): the Yandex page shows "
                "look-alikes, whose names sites would geocode")
    if not isinstance(counts, dict) or not counts.get("verified"):
        return None  # ris without --match, or nothing verified: no way to judge the page
    if not counts.get("same_place"):
        return (f"none of the {counts.get('verified')} verified similar images is the same "
                "place: the Yandex page shows look-alikes, whose names sites would geocode")
    leads = [lead for lead in ris.get("leads") or []
             if isinstance(lead, dict) and _coords(lead) is not None]
    if not leads:
        return None
    names = [place for place in ris.get("candidate_places") or []
             if isinstance(place, dict) and _coords(place) is not None]
    if any(_km(_coords(lead), _coords(place)) <= SITES_NEAR_LEAD_KM
           for lead in leads for place in names):
        return None  # the page's own names point at the lead: sites tests that place
    lead = leads[0]
    return (f"ris already placed its same_place rows (lead {lead.get('place')} "
            f"{lead.get('lat')},{lead.get('lon')}) and no recurring page name lies within "
            f"{SITES_NEAR_LEAD_KM:g} km of it: sites would test other places; test the lead")


def _cost_text(cost):
    low, high = cost
    return f"{low:g} s" if low == high else f"{low:g}-{high:g} s"


def finish_reserve(max_seconds):
    """Seconds kept for the final answer: FINISH_RESERVE_S, or 10 % of a smaller budget."""
    return min(FINISH_RESERVE_S, 0.1 * max_seconds) if max_seconds else 0.0


def time_line(elapsed, max_seconds=None):
    """The prompt's TIME line: time used and left, and what the slow tools cost."""
    costs = ", ".join(f"{tool} ~{_cost_text(cost)}" for tool, cost in TOOL_COST_S.items())
    if max_seconds:
        left = max(0.0, max_seconds - elapsed)
        head = (f"TIME: {elapsed:.0f} s used, {left:.0f} s left of {max_seconds:.0f} s "
                f"({finish_reserve(max_seconds):.0f} s of it kept for the final answer).")
        minimums = ", ".join(f"{tool} {cost + TIME_MARGIN_S:g} s"
                             for tool, cost in TOOL_USUAL_COST_S.items())
        tail = (f" A slow tool is refused when less than its usual cost + {TIME_MARGIN_S} s "
                f"is left ({minimums}).")
    else:
        head, tail = f"TIME: {elapsed:.0f} s used, no wall-clock budget.", ""
    return (f"{head} Rough costs: {costs} (solve per tile); most other tools take seconds "
            f"to a minute.{tail}")


def time_refusal(tool, remaining):
    """Why a slow tool must not start with ``remaining`` seconds left, else None."""
    cost = TOOL_COST_S.get(tool)
    if cost is None or remaining is None:
        return None
    need = TOOL_USUAL_COST_S[tool] + TIME_MARGIN_S
    if remaining >= need:
        return None
    return (f"not run: {tool} takes ~{_cost_text(cost)} and only {max(remaining, 0):.0f} s of "
            f"the time budget is left (it needs {need:g} s): finish now with your best record "
            "(done=true), or run a cheap check first")


def text_clues(command, result):
    """Text-derived region support: RIS geocoded names, sites entries, OCR text."""
    tokens = shlex.split(command or "")
    name = tokens[0] if tokens else ""
    data = unwrap(result)
    clues = []
    if not isinstance(data, dict):
        return clues
    if name in ("ris", "lens"):
        for place in (data.get("candidate_places") or [])[:5]:
            if place.get("lat") is not None:
                clues.append({"source": name, "name": place.get("name"),
                              "lat": place["lat"], "lon": place["lon"]})
        for lead in (data.get("leads") or [])[:3]:  # ris --match: geocoded row text
            if isinstance(lead, dict) and lead.get("lat") is not None:
                clues.append({"source": "ris_rows", "name": lead.get("query"),
                              "lat": lead["lat"], "lon": lead["lon"]})
    elif name == "sites":
        for site in (data.get("sites") or [])[:3]:
            if site.get("lat") is not None:
                clues.append({"source": "sites", "name": site.get("name"),
                              "lat": site["lat"], "lon": site["lon"]})
    elif name == "ocr":
        joined = (data.get("joined") or " ".join(data.get("lines") or [])).strip()
        if joined:
            clues.append({"source": "ocr", "text": joined[:200]})
    return clues


# A benchmark photo (2026-12-11): the CONFIRMED came from a second solve on a scan's first
# tile with no text clue; on another a brain obeying the text-clue rule left the scan's first tile,
# the one holding the place, unsolved. A scan's two best tiles count for the solve gate.
SCAN_SOLVE_TILES = 2


def scan_clues(result):
    """The best scanned tiles' centres, as clues a second solve may use."""
    data = unwrap(result)
    if not isinstance(data, dict):
        return []
    tiles = [tile for tile in (data.get("tiles") or [])
             if isinstance(tile, dict) and tile.get("top") is not None
             and len(tile.get("cell") or []) == 2]
    return [{"source": "scan", "name": f"scan tile {tile.get('bbox')}",
             "lat": tile["cell"][0], "lon": tile["cell"][1]}
            for tile in tiles[:SCAN_SOLVE_TILES]]


def _fill_placeholders(command, image, out):
    """IMAGE and OUT placeholders -> paths, whole tokens only.

    Free text is never touched: a sign clue such as ``--clue "TO OUTFIELD"`` keeps
    its words. Unparseable commands are returned as is (check_command reports them).
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return command
    filled = []
    for token in tokens:
        if token == "IMAGE":
            token = image
        elif token == "OUT":
            token = out
        elif token.startswith("OUT/"):
            token = out + token[3:]
        elif token.startswith("--") and "=" in token:  # --out=OUT/sites, --query=IMAGE
            option, value = token.split("=", 1)
            if value == "IMAGE":
                token = f"{option}={image}"
            elif value == "OUT" or value.startswith("OUT/"):
                token = f"{option}={out}{value[3:]}"
        filled.append(token)
    return command if filled == tokens else shlex.join(filled)


def _option(tokens, name):
    """Value of ``--name VALUE`` or ``--name=VALUE`` in a token list, else None."""
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(name + "="):
            return token[len(name) + 1:]
    return None


def _command_tokens(command):
    """Tokens for comparing two commands (quoting aside); unparseable -> the raw text."""
    try:
        return shlex.split(command or "")
    except ValueError:
        return [command]


def _normal_tokens(tokens):
    """One comparable form: ``--opt=X`` split into ``--opt X``; paths normalised (trailing
    slashes, ``./``, doubled slashes)."""
    out = []
    for token in tokens:
        parts = token.split("=", 1) if token.startswith("--") and "=" in token else [token]
        out += [os.path.normpath(part) if "/" in part and part.strip("/") else part
                for part in parts]
    return out


def _command_key(command, image, out):
    """The repeat-check key of a command as it runs: IMAGE/OUT filled, then normalised.

    Executed and blocked commands are stored and compared in this one form, so the fifth
    placeholder repeat is caught like the second."""
    return tuple(_normal_tokens(_command_tokens(_fill_placeholders(command, image, out))))


def _without_out(tokens):
    """Normalised tokens minus ``--out VALUE``: the same search, whatever its directory."""
    tokens, kept, skip = _normal_tokens(tokens), [], False
    for token in tokens:
        if skip:
            skip = False
        elif token == "--out":
            skip = True
        else:
            kept.append(token)
    return kept


def _rerun_command(command, out=None):
    """The same command with a fresh --out; call it on the FILLED command with the run's OUT.

    Only the last path component changes: ``corridor`` -> ``corridor2`` -> ``corridor3``
    (a number after the tool name, or after ``_``, is the rerun counter); any other trailing
    number gets ``_2`` (``runs/photo3`` -> ``runs/photo3_2``, never ``runs/photo4``,
    another photo's run). An --out that is the run's OUT itself (or the bare ``OUT``
    placeholder) gets a ``<tool>2`` subdirectory; a command without --out gets
    ``OUT/<tool>2``.
    """
    try:
        tokens = shlex.split(command or "")
    except ValueError:
        return None
    if not tokens:
        return None
    tool = tokens[0]
    for index, token in enumerate(tokens):
        if token == "--out" and index + 1 < len(tokens):
            prefix, value, slot = "", tokens[index + 1], index + 1
            break
        if token.startswith("--out="):
            prefix, value, slot = "--out=", token[len("--out="):], index
            break
    else:
        fresh = os.path.join(out, tool + "2") if out else f"OUT/{tool}2"
        return shlex.join(tokens + ["--out", fresh])
    value = value.rstrip("/") or value
    if value in ("OUT", ".") or (out and os.path.normpath(value) == os.path.normpath(out)):
        value = os.path.join(value, tool + "2")
    else:
        head, last = os.path.split(value)
        match = re.fullmatch(r"(.*?)(\d+)", last)
        if match and (match.group(1) == tool or match.group(1).endswith("_")):
            last = match.group(1) + str(int(match.group(2)) + 1)
        else:
            last += "_2" if match else "2"
        value = os.path.join(head, last) if head else last
    tokens[slot] = prefix + value
    return shlex.join(tokens)


def _km_to_box(lat, lon, box):
    south, west, north, east = box
    return haversine_km(lat, lon, min(max(lat, south), north), min(max(lon, west), east))


def _solve_problem(command, solves_run, clues):
    """Why a solve must not run, or None when it may.

    Every solve is one tile (S < N, W < E, each side at most 0.12 degrees); a
    second one also needs a text clue with coordinates within 20 km of its box.
    """
    try:
        value = _option(shlex.split(command), "--bbox")
    except ValueError:
        value = None
    if value is None:
        return (f"solve needs --bbox S,W,N,E: one tile at most {SOLVE_TILE_MAX_DEG} "
                "degrees on a side")
    box = [_number(part) for part in value.split(",")]
    if len(box) != 4 or None in box:
        return f"--bbox {value} is not four numbers S,W,N,E"
    south, west, north, east = box
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        return f"--bbox {value} is not S,W,N,E with S < N and W < E"
    if max(north - south, east - west) > SOLVE_TILE_MAX_DEG + 1e-9:
        return (f"--bbox {value} is {north - south:.3f} x {east - west:.3f} degrees; a solve "
                f"tile is at most {SOLVE_TILE_MAX_DEG} degrees on a side: pick one tile")
    if solves_run >= 1:
        near = [clue for clue in clues
                if _number(clue.get("lat")) is not None and _number(clue.get("lon")) is not None
                and _km_to_box(_number(clue["lat"]), _number(clue["lon"]), box) <= SOLVE_CLUE_KM]
        if not near:
            return (f"At most one solve box per run unless a text clue with coordinates (a "
                    f"RIS name, a sites entry, a named place) or one of a scan's two best "
                    f"tiles lies within {SOLVE_CLUE_KM:g} km of the box; a country cell alone "
                    "is not enough to spend a solve on.")
    return None


def _searched(result, look):
    """Did this command go through the tile that holds the look's answer (`solve`)?"""
    from ..cli import _failed
    result = unwrap(result)
    if not look or not isinstance(result, dict) or not result.get("verdict") or _failed(result):
        return False
    box = [_number(side) for side in str(result.get("bbox")).split(",")]
    return len(box) == 4 and None not in box and not _km_to_box(look["lat"], look["lon"], box)


VERIFY_VALUED = ("--ref-lat", "--ref-lon", "--ref-pano")


def _positionals(tokens, valued=VERIFY_VALUED):
    """Positional arguments after the command name (option values skipped)."""
    out, skip = [], False
    for token in tokens[1:]:
        if skip:
            skip = False
        elif token in valued:
            skip = True
        elif not token.startswith("-"):
            out.append(token)
    return out


def _sha1(path):
    try:
        return file_digest(path)
    except OSError:
        return None


class RunFiles:
    """Where the files of one run came from: the query, references, crops.

    A ``verify`` pass is never a confirmation (one reference, no rival scored).
    It becomes a lead at a recorded place only when QUERY is the run's photo
    and REF is a reference photo a tool downloaded in this run with
    coordinates on record (a sites or corridor reference, a refphotos row).
    The query itself (or its upright copy, or a byte-identical file), a crop,
    or any other file under OUT gives no coordinates, and the coordinates
    always come from the record, never from the brain's ``--ref-lat/--ref-lon``.
    """

    def __init__(self, image, out):
        self.image, self.out = image, out
        self.references = {}   # realpath -> {"lat", "lon", "place", "source"}
        self.crops = set()     # realpaths written by `crop`
        self._query = None

    def _query_identity(self):
        if self._query is None:
            from ..util import upright_path
            paths = {os.path.realpath(self.image),
                     os.path.realpath(upright_path(self.image))}
            self._query = (paths, {_sha1(path) for path in paths} - {None})
        return self._query

    def _add(self, path, lat, lon, place, source):
        lat, lon = _number(lat), _number(lon)
        if isinstance(path, str) and lat is not None and lon is not None:
            self.references[os.path.realpath(path)] = {
                "lat": lat, "lon": lon, "place": place, "source": source}

    def observe(self, tokens, result):
        """Record the files one tool call produced."""
        name = tokens[0] if tokens else ""
        result = unwrap(result)
        if name == "crop":  # every crop target, even when the crop failed midway
            for path in (_option(tokens, "--output"),
                         result.get("output") if isinstance(result, dict) else None):
                if isinstance(path, str):
                    self.crops.add(os.path.realpath(path))
            return
        if not isinstance(result, dict):
            return
        if name == "sites":
            for site in result.get("sites") or []:
                self._observe_site(site)
        elif name == "corridor":
            for row in result.get("rows") or []:
                for check in (row.get("checks") or []) if isinstance(row, dict) else []:
                    if isinstance(check, dict):
                        self._add(check.get("ref"), check.get("lat"), check.get("lon"),
                                  row.get("site"), "corridor")
        elif name in ("refphotos", "commons"):
            rows = result.get("rows") if name == "refphotos" else result.get("items")
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict):
                    self._add(row.get("file") or row.get("path"), row.get("lat"),
                              row.get("lon"), row.get("title"), name)

    def _observe_site(self, site):
        # photo_items[i] is the Commons item saved as NN.ext; it may carry its
        # own coordinates, else the reference was fetched around the site's
        items = [item for item in site.get("photo_items") or [] if isinstance(item, dict)]
        paths = list(site.get("photos") or [])
        paths += [row.get("image") for row in (site.get("scores") or [])
                  + (site.get("verify") or []) if isinstance(row, dict)]
        for path in paths:
            if not isinstance(path, str):
                continue
            stem = os.path.splitext(os.path.basename(path))[0]
            item = items[int(stem)] if stem.isdigit() and int(stem) < len(items) else {}
            if item.get("lat") is not None and item.get("lon") is not None:
                self._add(path, item["lat"], item["lon"], site.get("name"), "sites")
            else:
                self._add(path, site.get("lat"), site.get("lon"), site.get("name"), "sites")

    def is_query(self, path):
        """True for the run's photo: its path, its upright copy or a byte-identical file."""
        if not isinstance(path, str) or not path:
            return False
        paths, hashes = self._query_identity()
        return os.path.realpath(path) in paths or _sha1(path) in hashes

    def reference(self, query, ref):
        """(record, None) for a recorded reference photo, else (None, why not)."""
        if not self.is_query(query):
            return None, "QUERY is not the run's photo"
        real = os.path.realpath(ref)
        if self.is_query(ref):
            return None, "REF is the query photo itself"
        if real in self.crops:
            return None, "REF is a crop made in this run"
        record = self.references.get(real)
        if record is not None:
            return record, None
        out = os.path.realpath(self.out)
        try:
            inside = os.path.commonpath([real, out]) == out
        except ValueError:
            inside = False
        if inside:
            return None, "REF is a file under OUT that no tool downloaded as a reference"
        return None, "REF coordinates are not on record (not downloaded by sites/refphotos)"


def _verify_record(tokens, result, files):
    """Evidence for a same_place ``verify``: never confirming.

    Against a recorded REF it is a ``verify_lead`` at the record's coordinates:
    one reference passed and no rival site was scored, so look-alike sites
    (standard shelters, seen on a development photo) are not ruled out. Otherwise
    ``verify_unconfirmed`` without coordinates.
    """
    detail = f"verify: same place, frac50={result.get('frac50')}, band={result.get('band')}"
    paths = _positionals(tokens)
    record, problem = None, "no QUERY/REF pair in the command"
    if len(paths) >= 2:
        record, problem = ((None, "the run keeps no file record") if files is None
                           else files.reference(paths[0], paths[1]))
    if record is None:
        claimed = result.get("reference") or {}
        # the typed coordinates stay text: lat/lon None so a LEAD never uses them
        return {"kind": "verify_unconfirmed", "place": None, "lat": None, "lon": None,
                "detail": f"{detail}; NOT a confirmation: {problem} (typed "
                          f"{claimed.get('lat')},{claimed.get('lon')})"}
    return {"kind": "verify_lead", "place": record.get("place"),
            "lat": record["lat"], "lon": record["lon"],
            "detail": f"{detail}; reference {os.path.basename(paths[1])} recorded by "
                      f"{record['source']}; a lead, not a confirmation: one reference, "
                      f"no rival scored (CONFIRMED needs a corridor FOUND or a sites row *)"}


def _clue_set(tokens):
    """The --clue values of a command, folded: which sign a corridor search read."""
    clues, take = [], False
    for token in tokens:
        if take:
            clues.append(token)
            take = False
        elif token == "--clue":
            take = True
        elif token.startswith("--clue="):
            clues.append(token[len("--clue="):])
    return sorted({" ".join(_fold(clue).split()) for clue in clues} - {""})


# tools whose records describe the image they ran on: only a run on the query photo says
# anything about the query (a downloaded reference would "confirm" itself)
QUERY_IMAGE_TOOLS = ("corridor", "sites", "solve", "terrain-locate", "ris", "photospheres",
                     "exif")
RIS_LEADS_MAX = 2


def _ris_records(result):
    """``ris_match_lead`` records of a ris --match result: never confirming.

    A reverse-search image that passed verify_pair is not a located reference: its place
    comes from the page text (title, page URL, image URL slug), which nobody verified, and
    no rival was scored. Only a lead whose text geocoded carries coordinates, and it stays
    a lead.
    """
    rows = {row.get("row"): row for row in result.get("top") or [] if isinstance(row, dict)}
    records = []
    for lead in result.get("leads") or []:
        if not isinstance(lead, dict) or _coords(lead) is None:
            continue
        numbers = [number for number in lead.get("rows") or []
                   if (rows.get(number) or {}).get("same_place")] if rows else \
            list(lead.get("rows") or [])
        if not numbers:
            continue  # no same_place row behind it: a text geocode alone is no match
        best = lead.get("best_frac50")
        commons = lead.get("source") == "commons"
        placed = ("placed by the Commons file's own geotag" if commons else
                  f"their page text '{lead.get('query')}' geocodes to "
                  f"{str(lead.get('label') or '?')[:90]}")
        records.append({
            "kind": "ris_match_lead", "place": lead.get("place"), "source": lead.get("source"),
            "lat": lead["lat"], "lon": lead["lon"], "rows": numbers,
            "detail": (f"ris: {len(numbers)} reverse-search image(s) (rows "
                       f"{','.join(str(number) for number in numbers)}, best frac50 {best}) "
                       f"passed verify_pair; {placed}; a lead, not a confirmation: one "
                       "photo per row, rivals unscored")})
        if len(records) >= RIS_LEADS_MAX:
            break
    return records


def _photosphere_record(lead):
    """A ``photosphere_lead``: a user photosphere one of whose views passed verify_pair."""
    return {"kind": "photosphere_lead", "place": f"user photosphere {lead.get('id')}",
            "lat": lead.get("lat"), "lon": lead.get("lon"),
            "detail": f"photospheres: a Google Maps user photosphere ({lead.get('date')}) "
                      f"passed verify_pair, frac50={lead.get('frac50')}; placed at the "
                      "sphere's recorded position; a lead, not a confirmation: one photo, "
                      "rivals unscored"}


def _image_argument(tokens):
    """The image a corridor/sites/solve/terrain-locate command ran on (its positional)."""
    from ..cli import build_parser
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return getattr(build_parser().parse_args(tokens), "image", None)
    except SystemExit:  # unparseable here: the first non-option token after the name
        positionals = [token for token in tokens[1:] if not token.startswith("-")]
        return positionals[0] if positionals else None


def _corridor_detail_lead(lead, result, rerun):
    head = (f"corridor: {lead.get('accepted')}/{lead.get('verified')} references of "
            f"{lead.get('site')} accepted")
    unlisted = result.get("unlisted_sites")
    if result.get("partial") and rerun:
        return (f"{head}, still PARTIAL after a rerun: "
                f"{result.get('error') or 'rivals not all scored'}. A LEAD: report it and say "
                f"{unlisted or 'some'} sites stayed unlisted; no third run")
    if result.get("partial"):
        return (f"{head}, but PARTIAL: {result.get('error') or 'rivals not all scored'}"
                f". Next: {PARTIAL_CORRIDOR_HINT}")
    if unlisted or result.get("incomplete") or result.get("area_errors"):
        gap = f"{unlisted} sites unlisted" if unlisted else "area search cut short"
        return (f"{head}; rivals unscored ({gap}); too few accepted references for FOUND: "
                f"a lead, not a confirmation")
    return (f"{head}, no rival passed; too few accepted references for FOUND: "
            f"a lead, not a confirmation")


def corridor_failed(result):
    """The error of a corridor run that checked no site (Overpass down, no town match, a
    worker error or timeout), else None. A partial LEAD carries an error too, with rows."""
    if not isinstance(result, dict) or not result.get("error"):
        return None
    if result.get("rows") or result.get("found") or result.get("candidate") \
            or result.get("rivals"):
        return None
    return str(result["error"])


def _corridor_spots(result):
    """(covered, passing) of a corridor result: [lat, lon] of every row it verified
    (verified > 0), and {site, lat, lon} of every site that matched: the listed rivals plus
    each row with an accepted reference (an AMBIGUOUS result names its winner only there)."""
    covered, passing, seen = [], [], set()
    rows = [row for row in result.get("rows") or [] if isinstance(row, dict)]
    rivals = [rival for rival in result.get("rivals") or [] if isinstance(rival, dict)]
    for row in rows:
        if _coords(row) is not None and (_number(row.get("verified")) or 0) > 0:
            covered.append(list(_coords(row)))
    for spot in rivals + [row for row in rows if (_number(row.get("accepted")) or 0) >= 1]:
        point = _coords(spot)
        if point is not None and (spot.get("site"), point) not in seen:
            seen.add((spot.get("site"), point))
            passing.append({"site": spot.get("site"), "lat": point[0], "lon": point[1]})
    return covered, passing


def _corridor_records(tokens, result, prior):
    """Evidence records of one corridor result (see evidence_from)."""
    tag = {"corridor_key": " ".join(_without_out(tokens)), "clues": _clue_set(tokens)}
    failed = corridor_failed(result)
    if failed:  # it checked no site: a note, not a NONE, and it supersedes no earlier result
        return [{"kind": "corridor_error", "place": None, "lat": None, "lon": None,
                 "error": failed[:200], **tag,
                 "detail": f"corridor run failed ({failed[:200]}): it checked no site, so it "
                           "says nothing about any place (not a NONE)"}]
    verdict = result.get("verdict")
    unlisted = result.get("unlisted_sites")
    covered, passing = _corridor_spots(result)
    records = []
    found = result.get("found") or {}
    accepted = [ref for ref in found.get("references") or []
                if isinstance(ref, dict) and ref.get("same_place")]
    # corridor turns an unscored-rival FOUND into a partial LEAD; checked again here
    complete = not (result.get("partial") or unlisted or result.get("rivals"))
    if verdict == "FOUND" and len(accepted) >= 2 and complete \
            and found.get("lat") is not None and found.get("lon") is not None:
        records.append({"kind": "verify_pair", "place": found.get("site"),
                        "lat": found.get("lat"), "lon": found.get("lon"),
                        "source": "corridor", **tag,
                        "detail": f"corridor: verify_pair accepted {len(accepted)} "
                                  f"references of {found.get('site')} "
                                  f"({found.get('osm')}), no other site passed"})
    lead = result.get("candidate") or {}
    if verdict == "LEAD" and lead.get("lat") is not None and lead.get("lon") is not None:
        partial = bool(result.get("partial"))
        rerun = partial and any(record.get("kind") == "corridor_lead" and record.get("partial")
                                and record.get("corridor_key") == tag["corridor_key"]
                                for record in prior or [])
        records.append({"kind": "corridor_lead", "place": lead.get("site"),
                        "lat": lead.get("lat"), "lon": lead.get("lon"),
                        "partial": partial, "unlisted": unlisted,
                        **({"rerun_partial": True} if rerun else {}),
                        **({"rivals_unscored": True} if not partial and (
                            unlisted or result.get("incomplete") or result.get("area_errors"))
                           else {}),
                        **tag, "detail": _corridor_detail_lead(lead, result, rerun)})
    rivals = [rival for rival in result.get("rivals") or [] if isinstance(rival, dict)]
    if rivals:  # AMBIGUOUS: look-alikes passed; no coordinates, it confirms no site
        names = ", ".join(f"{rival.get('site')} {rival.get('lat')},{rival.get('lon')} "
                          f"({rival.get('accepted')} accepted, frac50 {rival.get('best_frac50')})"
                          for rival in rivals[:3])
        records.append({"kind": "corridor_ambiguous", "place": None, "lat": None, "lon": None,
                        "rivals": _compact_list(rivals, HEADLINE_RIVAL, limit=10),
                        "covered": covered, "passing": passing, **tag,
                        "detail": f"corridor {verdict}: look-alike sites passed too ({names}); "
                                  f"no site is confirmed: a lead"})
    elif verdict == "NONE":
        records.append({"kind": "corridor_none", "place": None, "lat": None, "lon": None,
                        "covered": covered, "passing": passing, **tag,
                        "detail": "corridor NONE: no site had an accepted reference"})
    return records


def evidence_from(command, result, files=None, prior=None):
    """Checks in one tool result, as evidence records.

    Only ``solver_found`` (the solve gate passed; with ``rivals_unscored``, a strong match
    whose look-alikes are not ruled out, it places a LEAD and contests other confirmations,
    but confirms nothing), ``terrain_confirmed`` and
    ``verify_pair`` can confirm; ``verify_pair`` means >= 2 accepted
    references of one site with no unscored rival: a corridor FOUND or a sites
    row marked verified. A ``site_margin`` is a lead: the dense score fires on
    grass/soil/sky, so a relative margin between sites proves nothing until
    the matcher's verify_pair accepts the references. A corridor LEAD
    (``corridor_lead``, ``partial`` when rivals went unscored, ``rerun_partial``
    when an earlier record in ``prior`` of the same search was partial too), a
    corridor AMBIGUOUS (``corridor_ambiguous``) and a ``verify`` pass are
    leads: a pass against a reference recorded in ``files`` (a
    :class:`RunFiles`) is a ``verify_lead`` at the record's coordinates, any
    other pass a ``verify_unconfirmed`` without coordinates, a ``photospheres`` pass a
    ``photosphere_lead`` at the sphere. A ``ris --match``
    row that passed verify_pair is a ``ris_match_lead`` only when its page text
    geocoded (a lead at that geocode). With ``files``, a
    corridor/sites/solve/terrain-locate/ris run on any image but the query photo
    gives one ``not_query_image`` note instead (``files=None``: no run context,
    the caller vouches for the image).
    """
    tokens = shlex.split(command or "")
    name = tokens[0] if tokens else ""
    result = unwrap(result)  # the {"result": ..., "text": ...} envelope
    evidence = []
    if name == "sites" and isinstance(result, dict):
        for site in (result.get("sites") or [])[:3]:
            best = site.get("best") or 0
            margin = site.get("margin_next")
            references = len(site.get("scores") or [])
            if (best >= SITE_SCORE_MIN and references >= SITE_REFS_MIN
                    and margin is not None and margin >= SITE_MARGIN_MIN):
                evidence.append({"kind": "site_margin", "place": site.get("name"),
                                 "country": site_country(site),
                                 "lat": site.get("lat"), "lon": site.get("lon"),
                                 "detail": f"sites: best {best:.1f} over {references} refs, "
                                           f"next site {best / margin:.1f} "
                                           f"(margin {margin}x); not a confirmation "
                                           f"until verify_pair"})
                break
        for site in (result.get("sites") or [])[:3]:
            if not site.get("verified") or site.get("rival_errors"):
                continue  # an unscored rival (failed matcher or photo fetch) never confirms
            # SIFT/LoFTR-selected references are not a dense match: never confirm
            backends = {row.get("backend") for row in site.get("scores") or []}
            if backends and backends <= {"sift", "loftr"}:
                continue
            checks = site.get("verify") or []
            accepted = sum(1 for check in checks if check.get("same_place"))
            evidence.append({"kind": "verify_pair", "place": site.get("name"),
                             "country": site_country(site),
                             "lat": site.get("lat"), "lon": site.get("lon"),
                             "detail": f"sites: verify_pair accepted {accepted}/"
                                       f"{len(checks)} references"})
            break
    elif name == "corridor" and isinstance(result, dict):
        evidence += _corridor_records(tokens, result, prior)
    elif name == "ris" and isinstance(result, dict):
        evidence += _ris_records(result)
    elif name == "photospheres" and isinstance(result, dict):
        evidence += [_photosphere_record(lead) for lead in result.get("leads") or []]
    elif name == "verify" and isinstance(result, dict):
        if result.get("same_place"):
            evidence.append(_verify_record(tokens, result, files))
    elif name == "solve" and isinstance(result, dict):
        # tile solve: verdict at the top level and top is ONE dict (or None);
        # --landmark/--crest solve: top is a list of rows carrying their own verdicts
        top = result.get("top")
        if isinstance(top, list):
            top = top[0] if top else None
        verdict = result.get("verdict") or (top or {}).get("verdict")
        # a strong match whose rivals are open: some went unscored, or one scored too high
        held = ("rivals unscored" if result.get("rivals_unscored") else
                "a look-alike scored too high" if result.get("look_alike") else "")
        if ((verdict == "FOUND" or held) and isinstance(top, dict)
                and top.get("lat") is not None):
            measured = {"frac50": top.get("frac50"), "neighbour_ok": result.get("neighbour_ok"),
                        "z": top.get("z"), "consistency": top.get("consistency")}
            from ..clues.ranking import FOUND_MIN
            # look-alikes that would themselves be finds: the radius must reach the farthest
            rivals = [_km(_coords(top), _coords(row)) for row in result.get("rows") or []
                      if result.get("look_alike")
                      and (row.get("frac50_masked") or 0) >= FOUND_MIN]
            evidence.append({"kind": "solver_found", "place": None,
                             "lat": top.get("lat"), "lon": top.get("lon"),
                             **({"rivals_unscored": True} if held else {}),
                             **({"rival_km": max(rivals)} if rivals else {}),
                             "detail": " ".join([f"{name}: {verdict}", *(
                                 f"{key}={value}" for key, value in measured.items()
                                 if value is not None)])
                             + (f"; a lead, not a confirmation: {held}" if held else "")})
    elif name == "exif" and isinstance(result, dict):
        point = _coords(result.get("gps"))
        if (point and point != (0.0, 0.0)  # some cameras write 0,0 without a fix
                and abs(point[0]) <= 90 and abs(point[1]) <= 180):
            evidence.append({"kind": "photo_gps", "place": None, "lat": point[0],
                             "lon": point[1], "detail": "exif: the photo's own GPS position; "
                                                        "such a tag can be edited"})
    elif name == "terrain-locate" and isinstance(result, dict):
        best = result.get("best") or {}
        if (result.get("verdict") == "CONFIRMED-TERRAIN"
                and best.get("lat") is not None and best.get("fov") is not None):
            evidence.append({"kind": "terrain_confirmed", "place": None,
                             "lat": best.get("lat"), "lon": best.get("lon"),
                             "detail": f"terrain-locate: CONFIRMED-TERRAIN "
                                       f"norm residual {best.get('norm_residual')}, "
                                       f"margin factor {result.get('margin_factor')}"})
    if evidence and files is not None and name in QUERY_IMAGE_TOOLS:
        image = _image_argument(tokens)
        if not files.is_query(image):
            kinds = ", ".join(sorted({record["kind"] for record in evidence}))
            return [{"kind": "not_query_image", "place": None, "lat": None, "lon": None,
                     "detail": f"{name} ran on {image!r}, not the run's query photo: its "
                               f"result ({kinds}) says nothing about the query; run it on "
                               f"IMAGE"}]
    return evidence


def plausible(found, table):
    """(kept, rejected) of new evidence: a site_margin whose country is not in the region
    ``table`` is rejected as {"evidence", "reason"}; a kept one is tagged with its
    plausibility. Other records are kept as they are."""
    kept, rejected = [], []
    for item in found:
        if item["kind"] == "site_margin":
            country = (item.get("country") or "").lower()
            if not any(country and (country in entry["country"].lower()
                                    or entry["country"].lower() in country)
                       for entry in table):
                rejected.append({"evidence": item,
                                 "reason": "country not in the region table"})
                continue
            item["plausibility"] = "country in the region table"
        kept.append(item)
    return kept, rejected


# verify_pair: >= 2 accepted references of one site and no unscored rival (corridor FOUND,
# sites row verified). verify_lead (a lone verify pass), corridor_lead, corridor_ambiguous,
# ris_match_lead and site_margin are leads: none of them scored every rival.
CONFIRMING_KINDS = ("solver_found", "terrain_confirmed", "verify_pair")
CONFIRM_LABELS = {"solver_found": "solve FOUND", "terrain_confirmed": "CONFIRMED-TERRAIN"}
NO_CHECK = ("claimed CONFIRMED without a machine-checkable check near the claimed point: "
            "needs >= 2 accepted references of one site with no unscored rival (a corridor "
            "FOUND or a sites row marked *), a solve FOUND row, or CONFIRMED-TERRAIN with a "
            "known FOV; a verify pass or a corridor LEAD is a lead")


def _coords(item):
    """(lat, lon) of a record, a rival dict or a [lat, lon] pair; None when not both known."""
    if isinstance(item, dict):
        lat, lon = _number(item.get("lat")), _number(item.get("lon"))
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        lat, lon = _number(item[0]), _number(item[1])
    else:
        return None
    return (lat, lon) if lat is not None and lon is not None else None


def _km(first, second):
    return haversine_km(first[0], first[1], second[0], second[1])


def _label(record):
    kind = record.get("kind")
    what = ("corridor FOUND" if record.get("source") == "corridor" else
            "sites row verified" if kind == "verify_pair" else
            "solve LEAD, rivals open" if record.get("rivals_unscored") else
            CONFIRM_LABELS.get(kind, kind))
    step = f", step {record['step']}" if record.get("step") is not None else ""
    return f"{what} at {record.get('place') or '?'} {record.get('lat')},{record.get('lon')}{step}"


# independent of the corridor's matcher: a corridor pass at their point breaks its tie there
INDEPENDENT_KINDS = ("solver_found", "terrain_confirmed")
CORRIDOR_RESULT_KINDS = ("corridor_ambiguous", "corridor_none")


def _retraction(record, other):
    """Why a corridor result contradicts a confirming record, or None; ledger order aside.

    It contradicts the record only when it speaks to the record's rival check and a site
    away from the record passed:

    - it speaks when it is the same whole search as a corridor FOUND (the corridor key,
      --out aside; a shared --clue of another search is not enough), verified references
      of the record's site (a row with verified > 0 within SITE_KM), or passed a site at
      the record's place (within CONFLICT_KM);
    - a passing site (a listed rival, or a row with an accepted reference) more than
      CONFLICT_KM away is a look-alike the record's rival check never ruled out.

    A pass at the record supports it. For a solve FOUND or CONFIRMED-TERRAIN, independent
    checks, it also breaks the corridor's tie for that site; a corridor FOUND or a sites row
    rests on the matcher the look-alikes fooled. A NONE has no passing site: same rule, it
    never retracts.
    """
    point = _coords(record)
    if point is None or other.get("kind") not in CORRIDOR_RESULT_KINDS:
        return None
    spots = other.get("passing")
    passing = [spot for spot in spots or [] if _coords(spot) is not None]
    away = [spot for spot in passing if _km(point, _coords(spot)) > CONFLICT_KM]
    there = len(away) < len(passing)
    if not away or (there and record.get("kind") in INDEPENDENT_KINDS):
        return None
    same_search = bool(record.get("corridor_key")) \
        and record.get("corridor_key") == other.get("corridor_key")
    checked = any(_coords(spot) is not None and _km(point, _coords(spot)) <= SITE_KM
                  for spot in other.get("covered") or [])
    if not (same_search or checked or there):
        return None
    step = f" (step {other['step']})" if other.get("step") is not None else ""
    names = ", ".join(f"{spot.get('site') or '?'} {spot['lat']},{spot['lon']}"
                      for spot in away[:3])
    how = ("of the same search had" if same_search else
           "checked that site and" if checked else "passed a site there and")
    return f"retracted: a corridor AMBIGUOUS{step} {how} look-alike sites pass elsewhere ({names})"


def _has_gps(evidence):
    """Whether the photo's own position is known: it then is the answer, unless a tool
    confirms another place."""
    return any(record.get("kind") == "photo_gps" for record in evidence)


def _confirmations(evidence):
    """(active confirming records, [(retracted record, why)]), in ledger order.

    Order-independent: every corridor result in the ledger, earlier or later, is checked
    against every confirmation (see _retraction), so the same evidence in any order gives
    the same split.
    """
    records = list(evidence or [])
    corridors = [record for record in records if record.get("kind") in CORRIDOR_RESULT_KINDS]
    active, retracted = [], []
    for record in records:
        if record.get("kind") not in CONFIRMING_KINDS or _coords(record) is None:
            continue
        why = next((reason for reason in (_retraction(record, other) for other in corridors)
                    if reason), None)
        if why:
            retracted.append((record, why))
        else:
            active.append(record)
    return active, retracted


def _conflict(active):
    """Text naming two active confirmations more than CONFLICT_KM apart, else None."""
    for index, first in enumerate(active):
        for second in active[index + 1:]:
            distance = _km(_coords(first), _coords(second))
            if distance > CONFLICT_KM:
                return (f"conflicting confirmations {distance:.1f} km apart: {_label(first)} "
                        f"and {_label(second)}; neither is CONFIRMED until a check rules "
                        "one out")
    return None


# which of several agreeing confirmations (all within CONFLICT_KM) gives the answer's point:
# the corridor's OSM site, a camera point, then a geocoded sites row; ties by coordinates,
# so the ledger order never changes the answer
CONFIRM_PREFERENCE = ("corridor", "solver_found", "terrain_confirmed", "verify_pair")


def _ranked(active):
    def rank(record):
        what = "corridor" if record.get("source") == "corridor" else record.get("kind")
        order = (CONFIRM_PREFERENCE.index(what) if what in CONFIRM_PREFERENCE
                 else len(CONFIRM_PREFERENCE))
        return order, _coords(record) or (0.0, 0.0)
    return sorted(active, key=rank)


def _answer_name(record, active):
    """The record's place, else the place of an agreeing named confirmation."""
    return record.get("place") or next((item["place"] for item in _ranked(active)
                                        if item.get("place")), None)


def _sure(active):
    """The active confirmations that may confirm: not a solve with unscored rivals."""
    return [record for record in active if not record.get("rivals_unscored")]


def _confirming_record(active, location):
    """(the active confirmation the claim names, None), else (None, what did not match).

    Claimed coordinates must lie within CONFIRM_RADIUS_KM of the record; a claim
    without coordinates names the record by its place (accents folded) and gets
    the record's coordinates, as budget_final reports them. A place-less record (solve,
    terrain) takes a named claim only when it is the only active confirmation.
    """
    if not active:
        return None, None
    point = _coords(location or {})
    if point is not None:
        distance, record = min(((_km(point, _coords(item)), item) for item in _ranked(active)),
                               key=lambda pair: pair[0])
        if distance <= CONFIRM_RADIUS_KM:
            return record, None
        return None, (f"the claimed point {point[0]},{point[1]} is {distance:.1f} km from "
                      f"the confirming record ({_label(record)}), more than "
                      f"{CONFIRM_RADIUS_KM:g} km: the claim does not match it")
    name = (location or {}).get("name")
    ranked = _ranked(active)
    if not name:
        return ranked[0], None
    for record in ranked:
        if record.get("place") and not _name_conflicts(name, record["place"]):
            return record, None
    placeless = [record for record in ranked if not record.get("place")]
    if placeless and len(active) == 1:
        return active[0], None  # nothing to compare the name with: the record's point
    named = [record for record in ranked if record.get("place")]
    gaps = [f"the claim '{name}' has no coordinates"]
    if named:
        gaps[0] += f" and its name does not match the confirming record ({_label(named[0])})"
    if placeless:
        gaps.append(f"the record ({_label(placeless[0])}) has no name; give coordinates")
    return None, "; ".join(gaps)


NAME_STOP_WORDS = ("the", "and", "central", "north", "south", "east", "west")


def _script(char):
    return unicodedata.name(char, "?").split(" ")[0]  # LATIN, CYRILLIC, GREEK, CJK...


def _name_conflicts(claimed, address):
    """True when no content word of the claimed name appears in the address.

    Both sides are accent-folded ("Zabkov zastavka" is in "Žabkov, okres ..."),
    words are runs of Unicode letters, and a word in a script the address does
    not use cannot be compared, so it never makes a conflict on its own.
    """
    if not claimed or not address:
        return False
    address = _fold(address)
    scripts = {_script(char) for char in address if char.isalpha()}
    tokens = [token for token in re.findall(r"[^\W\d_]{3,}", _fold(claimed))
              if token not in NAME_STOP_WORDS and _script(token[0]) in scripts]
    return bool(tokens) and not any(token in address for token in tokens)


NAME_LOOKUP_S = 30  # for the address of an answer that has no name


def reverse_geocoder_cached(lat, lon):
    """Address of a coordinate, disk-cached (one Nominatim request per point)."""
    from ..providers.nominatim import reverse
    from ..sites import GeocodeCache
    cache = GeocodeCache("reverse_cache.json")  # read every call
    key = f"{round(float(lat), 4)},{round(float(lon), 4)}"
    hit = cache.get(key)
    if hit is not None:  # a null cached by an older version is a miss
        return hit
    try:
        address = reverse(lat, lon).get("display_name")
    except Exception:  # network problems must not break a verdict, nor stick:
        return None    # a failed lookup is not cached, the next verdict asks again
    if address is None:
        return None    # no answer is not an answer: never cached
    cache.put(key, address)
    return address


# a LEAD's coordinates: confirming records, then leads with accepted references at the
# site (corridor_lead, verify_lead, photosphere_lead, a retracted confirmation), then a
# verified reverse-search image placed by its unverified page text (ris_match_lead), then a
# name read in the photo and geocoded (named_place_ocr/_vlm), then a dense-score site
# margin, then anything else
EVIDENCE_STRENGTH = {"verify_pair": 0, "solver_found": 0, "terrain_confirmed": 0,
                     "photo_gps": 0.5,
                     "corridor_lead": 1, "verify_lead": 1, "photosphere_lead": 1,
                     "ris_match_lead": 2,
                     "named_place_ocr": 2.5, "named_place_vlm": 2.5, "site_margin": 3}
EVIDENCE_OTHER = 4
SOLVE_LEAD_STRENGTH = 0.7  # a solve whose rivals are open: a lead, below the photo's own GPS
# with a first look (estimate.py): how near a likely place of it a site-level lead (strength
# SITE_LEAD_STRENGTH or better) must lie to replace its answer
ESTIMATE_LEAD_KM = 200.0
ESTIMATE_LIKELY_P = 0.1
SITE_LEAD_STRENGTH = 2
# A LEAD whose claimed coordinates are a point a tool returned in this run (a geocode-name
# hit, a country cell, an OSM feature): the brain copied a measurement, as rule 6
# asks, so it ranks after the confirmations and the corridor/verify leads but before the
# weaker records and the region-consensus fallback.
CLAIMED_POINT_STRENGTH = 1.5
CLAIM_MATCH_KM = 0.5         # copied coordinates may be rounded
# A claim off every tool point (a typed terrain fit, a scan cell) but this close to one
# keeps that tool point's coordinates: a benchmark run (2026-12-11) claimed an island 0.9 km
# from StreetCLIP's city there, and the region fallback answered another island, 537 km off
# (the city was 16 km from the place). The claim only picks among tool points.
CLAIM_SNAP_KM = 50.0
CLAIMED_POINT_KM = 25.0      # its radius when the claim gives none
# tools whose points are region hints (a country's city, a scanned tile's best
# panorama, the rows of a solve that matched nothing, a place of the first look), never a
# measured site: a claim resting on them alone gets a contested reach, and never replaces the
# first look
REGION_POINT_TOOLS = ("country", "scan", "solve NONE", "first look")
RADIUS_MAX_KM = 2000.0       # the widest LEAD radius a claim or a reach may give
TOOL_POINTS_MAX = 20000
# radius of a LEAD that rests on one site-level record: a verify pass sits at its
# reference's recorded point, a photosphere pass at the sphere's; a corridor lead names a
# stop; a ris match lead is a geocoded street or address, and a street can run for
# kilometres; a written place name is often a destination (OCR read it: 25 km; only the
# brain's eyes did: 100 km)
LEAD_RADIUS_KM = {"photo_gps": 0.1,
                  "solver_found": 2.0, "verify_pair": 5.0, "terrain_confirmed": 5.0,
                  "verify_lead": 2.0, "photosphere_lead": 2.0, "corridor_lead": 5.0,
                  "ris_match_lead": 5.0,
                  **seen.NAMED_PLACE_KM}
CORRIDOR_RECORD_KINDS = ("corridor_lead", "corridor_ambiguous", "corridor_none")


def _corridor_record(record):
    return record.get("kind") in CORRIDOR_RECORD_KINDS or record.get("source") == "corridor"


def _same_corridor_site(earlier, later):
    """True when a later corridor record speaks for an earlier one: the same search (a
    rerun with a new --out) or a result at, or covering, the same site."""
    if earlier.get("corridor_key") and earlier.get("corridor_key") == later.get("corridor_key"):
        return True
    point = _coords(earlier)
    spots = [later] + list(later.get("rivals") or []) + list(later.get("covered") or [])
    return point is not None and any(_coords(spot) is not None
                                     and _km(point, _coords(spot)) <= SITE_KM
                                     for spot in spots)


def _superseded(records):
    """{index: index of the latest later corridor record of the same search or site}."""
    out = {}
    for index, record in enumerate(records):
        if not _corridor_record(record):
            continue
        for later in range(index + 1, len(records)):
            if _corridor_record(records[later]) and _same_corridor_site(record, records[later]):
                out[index] = later
    return out


def _gap(record, rerun=False, failed=None):
    """What one lead record still lacks, or None; ``failed``: the error of a later rerun of
    a partial corridor search that checked no site (the search stays partial)."""
    kind = record.get("kind")
    place = record.get("place") or (f"{record.get('lat')},{record.get('lon')}"
                                    if _coords(record) else "?")
    unlisted = record.get("unlisted")
    if kind == "corridor_lead" and record.get("partial") and (
            rerun or failed or record.get("rerun_partial")):
        return (f"corridor LEAD at {place} still partial after a rerun ({unlisted or 'some'} "
                "sites stayed unlisted): a LEAD, no third run"
                + (f"; the rerun failed ({failed})" if failed else ""))
    if kind == "corridor_lead" and record.get("partial"):
        return (f"corridor LEAD at {place} is partial"
                + (f" ({unlisted} sites unlisted)" if unlisted else "")
                + ": rerun it with a new --out")
    if kind == "corridor_lead" and record.get("rivals_unscored"):
        return (f"corridor LEAD at {place}: too few accepted references, rivals unscored ("
                + (f"{unlisted} sites unlisted)" if unlisted else "area search cut short)"))
    if kind == "corridor_lead":
        return f"corridor LEAD at {place}: too few accepted references"
    if kind == "verify_lead":
        return f"verify pass at {place}: one reference, rivals unscored"
    if kind == "solver_found" and record.get("rivals_unscored"):
        return (f"solve LEAD at {place}: the match is strong, but not every look-alike spot in "
                "its tile is ruled out")
    if kind == "photosphere_lead":
        return (f"photosphere pass at {place}: one Google Maps user photo passed verify_pair "
                "at the sphere's recorded position; no rival was scored")
    if kind == "ris_match_lead" and record.get("source") == "commons":
        return (f"ris match at {place}: a Commons photo passed verify_pair and its geotag "
                "places it, but it is one photo and no rival was scored")
    if kind == "ris_match_lead":
        return (f"ris match at {place}: reverse-search image(s) passed verify_pair, but the "
                "place comes from their unverified page text and no rival was scored")
    if kind in seen.NAMED_PLACE_KM:
        reader = "OCR" if kind == "named_place_ocr" else "only the vision model (no OCR)"
        return (f"named place {place}: '{record.get('name_read')}' read in the photo by "
                f"{reader} and geocoded; a written name often names another place, and no "
                "reference photo or solve checked the scene there")
    if kind == "corridor_ambiguous":
        names = ", ".join(f"{rival.get('site')} {rival.get('lat')},{rival.get('lon')}"
                          for rival in record.get("rivals") or [] if isinstance(rival, dict))
        return f"corridor AMBIGUOUS: look-alike sites passed too ({names}): a lead"
    if kind == "corridor_none":
        return "corridor NONE: its latest run found no site with an accepted reference"
    if kind == "corridor_error":
        return f"corridor run failed ({record.get('error')}): it checked no site"
    if kind == "not_query_image":
        return record.get("detail")
    return None


def _failed_reruns(records):
    """{index of a partial corridor_lead: error of a later run of its search that failed}."""
    out = {}
    for index, record in enumerate(records):
        if record.get("kind") != "corridor_lead" or not record.get("partial"):
            continue
        for later in records[index + 1:]:
            if later.get("kind") == "corridor_error" \
                    and later.get("corridor_key") == record.get("corridor_key"):
                out[index] = later.get("error")
    return out


def _lead_gaps(evidence, location=None):
    """What each lead still lacks, near the claimed point (or anywhere).

    Only the latest corridor result of a search or site speaks for it: a rerun
    that came back complete replaces the earlier partial LEAD's "rerun it"; a rerun
    that failed (a corridor_error note) replaces nothing, and the partial LEAD stays
    partial after its one rerun. Retracted confirmations say what retracted them.
    """
    records = list(evidence or [])
    point = _coords(location or {})
    superseded = _superseded(records)
    failed = _failed_reruns(records)
    folded = {id(later) for index in failed for later in records[index + 1:]
              if later.get("kind") == "corridor_error"
              and later.get("corridor_key") == records[index].get("corridor_key")}
    _active, retracted = _confirmations(records)

    def near(record):
        if point is None:
            return True
        spots = [record] + list(record.get("rivals") or []) + list(record.get("covered") or [])
        return any(_coords(spot) is not None and _km(point, _coords(spot)) <= CONFIRM_RADIUS_KM
                   for spot in spots)

    relevant = set()
    for index, record in enumerate(records):
        if near(record):
            latest = index
            while latest in superseded:  # the latest result for that search or site speaks
                latest = superseded[latest]
            relevant.add(latest)
    gaps = [f"{_label(record)} {why}" for record, why in retracted if near(record)]
    for index, record in enumerate(records):
        if index in superseded or id(record) in folded or (
                index not in relevant
                and record.get("kind") not in ("not_query_image", "corridor_error")):
            continue  # a failed rerun is told with its partial LEAD
        rerun = any(target == index and records[source].get("kind") == "corridor_lead"
                    and records[source].get("partial")
                    and records[source].get("corridor_key") == record.get("corridor_key")
                    for source, target in superseded.items())
        gap = _gap(record, rerun, failed.get(index))
        if gap and gap not in gaps:
            gaps.append(gap)
    return gaps


def _may_replace(record, estimate, claimed, confirmed):
    """True when ``record`` may replace the first look's answer (estimate.py).

    A standing confirmation and the photo's own GPS position always do; the brain's claim only
    inside the look's own radius and not on a region hint alone; a site-level lead only near a
    place the look held likely. In 83 stored runs (2026-12-22) the tools' other answers were on
    average no better than the look, near or far."""
    if record.get("kind") == "photo_gps" or any(record is item for item in confirmed):
        return True
    point, radius = _coords(record), estimate["uncertainty_km"]
    if record is claimed:
        return not record["region_only"] and _km(point, _coords(estimate)) <= radius
    likely = [estimate] + [place for place in estimate["places"]
                           if place["p"] >= ESTIMATE_LIKELY_P]
    return (EVIDENCE_STRENGTH.get(record.get("kind"), EVIDENCE_OTHER) <= SITE_LEAD_STRENGTH
            and any(_km(point, _coords(place)) <= max(ESTIMATE_LEAD_KM, radius)
                    for place in likely))


def _lead_location(location, hypotheses, evidence, region=None, prefer=None, claimed=None,
                   estimate=None):
    """Coordinates plus an uncertainty radius for a LEAD (never null if known).

    The strongest coordinate-bearing evidence record wins (EVIDENCE_STRENGTH:
    an active confirming check, then a corridor or verify lead or a retracted
    confirmation, then a ris match lead, then a site margin, then the rest;
    ``prefer`` first of all);
    the region consensus cell is the fallback. The model's claimed location and
    hypotheses are text, not measurements: they only ever supply a name, except
    ``claimed``: claimed coordinates that match a tool point (_claimed_point), which
    rank at CLAIMED_POINT_STRENGTH with their own radius. With a first look (``estimate``)
    its answer stands unless a record may replace it (:func:`_may_replace`).
    """
    active, retracted = _confirmations(evidence)
    weak = {id(record) for record, _why in retracted}
    torn = _conflict(active)  # of two confirmations that conflict, none stands

    def strength(record):
        if record is prefer:
            return -1
        if torn and record.get("kind") == "photo_gps":
            return -0.5
        if record is claimed:
            return CLAIMED_POINT_STRENGTH
        if record.get("kind") == "solver_found" and record.get("rivals_unscored"):
            return SOLVE_LEAD_STRENGTH
        return 1 if id(record) in weak else EVIDENCE_STRENGTH.get(record.get("kind"),
                                                                  EVIDENCE_OTHER)
    pool = list(evidence or []) + ([claimed] if claimed else [])
    ranked = [record for record in sorted(pool, key=strength)
              if record.get("lat") is not None and record.get("lon") is not None]
    if estimate:
        standing = [] if torn else _sure(active)
        ranked = [record for record in ranked
                  if _may_replace(record, estimate, claimed, standing)]
        if not ranked:
            return ({key: estimate[key] for key in ("name", "lat", "lon", "uncertainty_km")},
                    estimate["uncertainty_km"])
        # what may not replace the look casts no doubt on what may
        active = [record for record in active if any(record is item for item in ranked)]
    candidates = [(record["lat"], record["lon"], record.get("place")) for record in ranked]
    if (not candidates and region and region.get("cell")
            and region["cell"].get("lat") is not None):
        radius = region.get("radius_km") or 750.0
        if not region.get("site"):  # a site cell keeps its radius; a country cell reaches
            radius = _contested_reach(region["cell"]["lat"], region["cell"]["lon"],
                                      radius, region)
        return {"name": region.get("site") or region.get("country")
                or (location or {}).get("name"),
                "lat": region["cell"]["lat"], "lon": region["cell"]["lon"],
                "uncertainty_km": radius}, radius

    if not candidates:
        name = ((location or {}).get("name")
                or ((hypotheses or [{}])[0].get("place") if hypotheses else None))
        return ({"name": name} if name else {}), None
    lat, lon, name = candidates[0]
    if ranked[0] is claimed:  # the brain's pick among the tool points: its own radius,
        radius = claimed["radius_km"]  # reaching a contested runner-up for a region hint
        if claimed.get("region_only"):
            radius = _contested_reach(lat, lon, radius, region)
        if estimate:  # nothing checked the claim: it is as sure as the look, no surer
            radius = max(radius, estimate["uncertainty_km"])
        return {"name": (location or {}).get("name") or name, "lat": lat, "lon": lon,
                "uncertainty_km": radius}, radius
    point = _coords(location or {})
    if point is None or _km(point, (lat, lon)) <= CLAIMED_POINT_KM:  # it names no other place
        name = (location or {}).get("name") or name
    others = [haversine_km(lat, lon, item[0], item[1]) for item in candidates[1:]]
    if _has_gps(ranked[:1]):  # no weaker lead casts doubt on the camera's own position
        others = []
    site = None if id(ranked[0]) in weak else LEAD_RADIUS_KM.get(ranked[0].get("kind"))
    against = [km for km in (_km((lat, lon), _coords(record)) for record in active)
               if km > CONFLICT_KM]  # confirmations elsewhere: the radius reaches the next
    if site is not None:  # a site-level record: its own radius, wider only if a rival is
        uncertainty = round(max(site, min(others, default=0), min(against, default=0),
                                ranked[0].get("rival_km") or 0), 1)
    else:
        uncertainty = round(max(25.0, min(others)), 1) if others else 250.0
    return {"name": name, "lat": lat, "lon": lon, "uncertainty_km": uncertainty}, uncertainty


COORDINATE_FLAGS = ("--lat", "--lon", "--ref-lat", "--ref-lon", "--at", "--bbox", "--cell",
                    "--area")


# Tools whose coordinate flag only bounds a Street View search: the panoramas they return
# are positions Google gave, not an echo of the typed box. Excluding them did not stop
# laundering (geocode-name of any town the brain names is a tool point) and cost a benchmark
# run (2026-12-11) 1,912 km: the brain claimed a solve row 47 km from the place and the
# judge fell back to StreetCLIP's country cell.
MEASURING_TOOLS = ("solve", "scan")


def tool_points(result, points=None, tokens=(), tools=None):
    """Every (lat, lon) a tool result holds (dicts with numeric lat and lon, at any depth),
    added to ``points``: the coordinates a final LEAD may copy.

    A command given coordinates (``tokens`` with a COORDINATE_FLAGS flag: verify, osm,
    commons, reverse, footprints, ...) adds none: its result echoes or surrounds the
    point that was typed in, which is no measurement of where the photo is. A
    MEASURING_TOOLS command (solve, scan) counts: its rows are panoramas Google returned
    (scan's typed cells are [lat, lon] lists, never points). ``tools`` (a dict) maps each
    point added to the set of tool names that gave it ("solve NONE" for a solve that
    matched nothing). A RETIRED_TOOLS step of an older log adds none."""
    points = [] if points is None else points
    tokens = list(tokens or ())
    name = tokens[0] if tokens else None
    if name in RETIRED_TOOLS:
        return points
    if name == "solve" and isinstance(result, dict) and result.get("verdict") == "NONE":
        name = "solve NONE"  # its rows are the tile's panoramas, none matched
    if (not tokens or tokens[0] not in MEASURING_TOOLS) and any(
            token.split("=", 1)[0] in COORDINATE_FLAGS for token in tokens):
        return points
    stack = [result]
    while stack and len(points) < TOOL_POINTS_MAX:
        item = stack.pop()
        if isinstance(item, dict):
            point = _coords(item)
            if point is not None and -90 <= point[0] <= 90 and -180 <= point[1] <= 180:
                points.append(point)
                if tools is not None and tokens:
                    tools.setdefault(point, set()).add(name)
            stack.extend(value for value in item.values() if isinstance(value, (dict, list)))
        elif isinstance(item, list):
            stack.extend(value for value in item if isinstance(value, (dict, list)))
    return points


def _claimed_point(location, points, radius=None, tools=None):
    """The claim as a pseudo record when it matches a tool point (its own coordinates) or
    lies within CLAIM_SNAP_KM of one (that tool point's coordinates), else None.

    ``region_only``: every tool point there came from REGION_POINT_TOOLS (``tools``, as
    :func:`tool_points` fills it), so the point is a region hint, not a site."""
    claimed = _coords(location or {})
    if claimed is None or not points:
        return None
    nearest = min(points, key=lambda point: _km(claimed, point))
    distance = _km(claimed, nearest)
    if distance > CLAIM_SNAP_KM:
        return None
    radius = _number(radius)
    radius = CLAIMED_POINT_KM if radius is None else min(max(radius, 0.5), RADIUS_MAX_KM)
    given = set().union(*((tools or {}).get(point, set()) for point in points
                          if _km(nearest, point) <= CLAIM_MATCH_KM))
    region_only = bool(given) and given <= set(REGION_POINT_TOOLS)
    if distance <= CLAIM_MATCH_KM:
        return {"kind": "claimed_tool_point", "lat": claimed[0], "lon": claimed[1],
                "place": (location or {}).get("name"), "radius_km": radius,
                "region_only": region_only}
    return {"kind": "claimed_tool_point", "lat": nearest[0], "lon": nearest[1],
            "place": (location or {}).get("name"),
            "radius_km": round(max(radius, distance), 1),
            "snapped_km": round(distance, 1), "region_only": region_only}


def _contested_reach(lat, lon, radius, region):
    """A region-level radius widened to reach both countries of a contested region
    (region.consensus ``contested``): the runner-up country stays inside the LEAD."""
    contested = (region or {}).get("contested") or {}
    cells = [cell for cell in contested.get("cells") or []
             if cell.get("lat") is not None and cell.get("lon") is not None]
    if not cells:
        return radius
    reach = max(haversine_km(lat, lon, cell["lat"], cell["lon"]) for cell in cells)
    return round(max(radius, min(reach, RADIUS_MAX_KM)), 1)


def _claimed_location(value):
    """The model's location as {name, lat, lon}; a non-dict is at most a name."""
    if isinstance(value, str):
        return {"name": value.strip()} if value.strip() else {}
    if not isinstance(value, dict):
        return {}  # e.g. [10.5, 20.5]: model coordinates are never used anyway
    location = dict(value)
    if location.get("name") is not None:
        location["name"] = str(location["name"])
    location["lat"], location["lon"] = _number(location.get("lat")), _number(location.get("lon"))
    return location


def validate_final(claim, evidence, hypotheses, reverse_geocoder=None,
                   region=None, points=None, point_tools=None, estimate=None):
    """Enforce the verdict rules on the model's claimed final answer.

    CONFIRMED needs an active confirming evidence record (CONFIRMING_KINDS, not
    retracted by a corridor AMBIGUOUS, earlier or later) near the claim, and no second
    active confirmation more than CONFLICT_KM away; the final coordinates are
    copied from that record, never from the model text. A claim without
    coordinates names the record by its place. A claim backed only by leads (a
    lone verify pass, a corridor LEAD, a site margin) is downgraded to LEAD,
    with what each lead still lacks; a claim that misses an existing
    confirmation says what did not match and gets the record's coordinates. A
    reverse-geocode name conflict downgrades to LEAD. LEAD always carries
    coordinates and an uncertainty radius when any candidate is known; with a first look
    (``estimate``) there always is one, so NONE becomes its LEAD.
    """
    claim = dict(claim or {})
    verdict = str(claim.get("verdict") or "LEAD").upper()
    if verdict not in ("CONFIRMED", "LEAD", "NONE") or (verdict == "NONE" and estimate):
        verdict = "LEAD"
    location = _claimed_location(claim.get("location"))
    missing = claim.get("missing")
    conflict = None
    prefer = None
    if verdict == "CONFIRMED":
        active, _retracted = _confirmations(evidence)
        disagreement = _conflict(active)
        record, mismatch = _confirming_record(_sure(active), location)
        if disagreement:
            # the LEAD point is the record the claim named, if any; it is not confirmed
            named = _sure(active) if _coords(location) is None else active
            prefer, record, mismatch = _confirming_record(named, location)[0], None, disagreement
        if record is None:
            verdict = "LEAD"
            missing = "; ".join([mismatch or NO_CHECK] + _lead_gaps(evidence, location))
            if mismatch and not disagreement:
                # the claim did not match the confirmation: report the record's place
                point = _coords(location)
                sure = _ranked(_sure(active))
                prefer = (min(sure, key=lambda item: _km(_coords(item), point))
                          if point else sure[0])
                location = {"name": _answer_name(prefer, active) or location.get("name")}
        else:
            # without claimed coordinates the claim only picked the record: report its place
            name = (location.get("name") if _coords(location) or not record.get("place")
                    else record["place"])
            location = {"name": name or record.get("place"),
                        "lat": record["lat"], "lon": record["lon"]}
            if reverse_geocoder is not None:
                try:
                    address = reverse_geocoder(record["lat"], record["lon"])
                except Exception:  # network problems must not break the verdict
                    address = None
                if address and _name_conflicts(location.get("name"), address):
                    conflict = (f"claimed '{location.get('name')}' but "
                                f"{record['lat']},{record['lon']} is '{address}'")
                    verdict = "LEAD"
                    missing = "place/country conflict: " + conflict
    if verdict == "LEAD":
        radius = claim.get("radius_km")
        if radius is None and estimate:  # the claim moves the point, the look's radius stays
            radius = estimate["uncertainty_km"]
        claimed = (None if prefer is not None
                   else _claimed_point(location, points, radius, point_tools))
        location, _uncertainty = _lead_location(location, hypotheses, evidence,
                                                region, prefer=prefer, claimed=claimed,
                                                estimate=estimate)
    return {"verdict": verdict, "location": location,
            "confidence": claim.get("confidence"),
            "missing": missing if verdict != "CONFIRMED" else None,
            "conflict": conflict,
            "thought": claim.get("thought"),
            "hypotheses": hypotheses}


def budget_final(evidence, hypotheses, region=None, estimate=None):
    """Final answer when the step budget runs out.

    Same enforcement as a normal final: CONFIRMED only from an active
    confirming record (solve FOUND, verify_pair from a corridor FOUND or a
    verified sites row, CONFIRMED-TERRAIN) with no second active confirmation
    more than CONFLICT_KM away; a lone verify pass, a corridor LEAD, a site
    margin, a retracted or contested confirmation or any other lead stays LEAD.
    """
    active, _retracted = _confirmations(evidence)
    disagreement = _conflict(active)
    if _sure(active) and not disagreement:
        record = _ranked(_sure(active))[0]  # agreeing records: one pick in any ledger order
        return {"verdict": "CONFIRMED",
                "location": {"name": _answer_name(record, active), "lat": record["lat"],
                             "lon": record["lon"]},
                "confidence": None, "missing": None,
                "thought": "budget exhausted; best independent check reported",
                "hypotheses": hypotheses}
    location, _uncertainty = _lead_location({}, hypotheses, evidence, region,
                                            estimate=estimate)
    if location.get("lat") is not None or hypotheses:
        best = hypotheses[0] if hypotheses else {}
        reasons = [disagreement or "an independent check"]
        return {"verdict": "LEAD", "location": location,
                "confidence": best.get("confidence"),
                "missing": "; ".join(reasons + _lead_gaps(evidence, location)),
                "thought": "budget exhausted; best available lead reported",
                "hypotheses": hypotheses}
    return {"verdict": "NONE", "location": {}, "confidence": None,
            "missing": "no hypothesis and no independent check",
            "thought": "budget exhausted without a hypothesis", "hypotheses": []}


class Executor:
    """Runs one registered geochal command in-process and returns its object."""

    def run(self, tokens):
        from ..cli import build_parser, call, upright_args
        parser = build_parser()
        args = upright_args(parser.parse_args(tokens))
        obj, text = call(args)
        if args.command == "ris" and isinstance(obj, dict) and obj.get("page"):
            try:  # give the brain readable place names, not just image scores
                from ..sites import extract_place_queries, ris_rows_from_html
                with open(obj["page"], encoding="utf-8", errors="replace") as handle:
                    rows = ris_rows_from_html(handle.read())
                details = obj.get("row_details")
                obj = {key: value for key, value in obj.items() if key != "row_details"}
                obj.update({
                    "place_names": [entry["query"] for entry in
                                    extract_place_queries(rows, limit=15)],
                    "attribution_note": "similar-image page titles and URL words are "
                                        "unverified: they propose hypotheses, they do not "
                                        "confirm; a same_place row is a lead"})
                if details is not None:  # 50+ long URLs: after everything the brain reads
                    obj["row_details"] = details
            except Exception:  # enrichment only: never fail the ris result
                pass
        if text is not None:
            return {"result": obj, "text": text}
        return obj


def _prompt(state, registry, max_steps, views=None):
    """The messages of one brain call. Calls are stateless, so each carries everything,
    but once: the house rules go in the system message only, the catalog uses the IMAGE/OUT
    placeholders the loop fills, and the last result is shown in full once (not again in
    the history, nor after the prelude block that already holds it)."""
    rules = vision_rules(RULES) if views else RULES  # a seeing brain gets its rules
    lines = [f"QUERY IMAGE (IMAGE in commands): {state['image']}",
             f"OUTPUT DIRECTORY (OUT in commands): {state['out']}", "",
             *([f"THE PERSON ASKING KNOWS (a lead, never a confirmation): {state['hint']}", ""]
               if state.get("hint") else []),
             *(views.prompt_lines() + [""] if views else []),
             "AVAILABLE COMMANDS (cost hint in brackets):",
             catalog_text("IMAGE", "OUT", registry),
             *([LOOK_CATALOG] if views else []), "",
             ACTION_FORMAT, ""]
    lines.append(f"STEP {state['step']} of {max_steps}")
    if state.get("time_line"):
        lines.append(state["time_line"])
    if state.get("prelude"):
        lines.append("PRELUDE RESULTS (first look at the photo):")
        for entry in state["prelude"]:
            lines.append(f"$ {entry['command']}\n{entry['result']}")
    if state.get("prelude_skipped"):
        lines.append("PRELUDE SKIPPED:")
        for entry in state["prelude_skipped"]:
            lines.append(f"- {entry['tool']}: {entry['reason']}"
                         + (f"; {entry['hint']}" if entry.get("hint") else ""))
    if not _has_gps(state["evidence"]):
        lines += first.estimate_lines(state.get("estimate"), ESTIMATE_LEAD_KM)
    lines += seen.inventory_lines(state.get("inventory"))
    if state.get("derived"):
        lines.append("RUN FROM YOUR INVENTORY AND THE FIRST LOOK (tool results, no step cost):")
        for entry in state["derived"]:
            lines.append(f"$ {entry['command']}\n{entry['result']}")
    if state["hypotheses"]:
        lines.append("CURRENT HYPOTHESES:")
        for item in state["hypotheses"]:
            lines.append(f"- {item.get('place')} (confidence {item.get('confidence')}): "
                         f"{item.get('evidence')}")
    if state["evidence"]:
        lines.append("EVIDENCE LEDGER (tool records; only verify_pair, solver_found and "
                     "terrain_confirmed confirm, unless the line says a lead):")
        for record in state["evidence"]:
            lines.append(f"- [{record['kind']}] {record.get('place') or '?'} "
                         f"{record.get('lat')},{record.get('lon')}: {record.get('detail')}")
    last = state.get("last_entry")
    full = bool(state.get("last_result")) and not (
        last is not None and last.get("phase") in ("prelude", "derived"))  # shown above
    if state["history"]:
        lines.append("COMMANDS ALREADY RUN:")
        for entry in state["history"][-10:]:
            summary = ("(full result below)" if full and entry is last
                       else entry["summary"])
            lines.append(f"{entry['step']}. {entry['command']}\n   -> {summary}")
    if state.get("region_rows"):
        region = consensus(state["region_rows"])
        lines.append("REGION CONSENSUS (from all tools so far):")
        lines.append(f"- best: {region.get('country')} from {region.get('sources')} "
                     f"(agreement: {region.get('agreement')}, radius "
                     f"{region.get('radius_km')} km)")
        for entry in (region.get("table") or [])[:5]:
            lines.append(f"- {entry['country']}: sources {entry['sources']} "
                         f"weight {entry['weight']:.2f}")
    if full:
        lines.append("FULL RESULT OF THE LAST COMMAND (truncated):")
        lines.append(summarize(state["last_result"], 3000))
    if state.get("nudge"):
        lines.append("WARNING: " + state["nudge"])
    return [{"role": "system", "content": rules},
            {"role": "user", "content": "\n".join(lines)}]


def _tools_region(region_rows):
    """The region consensus of the tools alone, without the first look's countries."""
    return consensus([row for row in region_rows if row["source"] != "look"])


def prelude_final(evidence, region_rows):
    """{verdict, location} the run would report from the tools alone, before the brain
    and anything derived from its inventory, and without the first look (benchmarks compare
    them)."""
    import copy
    final = budget_final(evidence, [], _tools_region(region_rows))
    return {"verdict": final["verdict"], "location": copy.deepcopy(final.get("location"))}


def run_agent(image, out, max_steps=25, llm=None, registry=REGISTRY,
              execute=None, prelude=PRELUDE_TOOLS,
              max_seconds=None, tool_timeout=1200, reverse_geocoder=None,
              log=None, vision=False, inventory=False, looker=None, others=(), hint=None):
    """Run the tool-calling loop; returns the final answer dict.

    ``llm`` needs ``complete(messages, tools)``; ``execute`` is an optional
    callable ``tokens -> result`` (tests inject both). Everything is also
    written to ``out/trace.jsonl`` and ``out/final.json``. With ``vision`` the
    brain sees the photo: OUT/brain_view.jpg (pixels only) goes with every call as
    ``complete(..., attachments=[...])``, a crop or a ``look`` file with the next.
    With ``inventory`` too (and ``max_steps`` > 0) the brain first fills a visual
    inventory (inventory.py, OUT/inventory.json) before any tool runs; after the prelude
    its facts run as derived tool calls at no step cost. ``final.json`` records
    ``prelude_final``: the answer of the prelude alone, before anything derived.

    ``looker`` (with ``vision``): the model of the first look (estimate.py, OUT/estimate.json),
    asked before anything else. Its answer stands unless a record may replace it
    (:func:`_may_replace`), so with ``max_steps`` 0 and no prelude it is the run's answer.
    ``others`` (with ``vision``): more photos of the same place; the look and the brain's first
    calls see them, the tools work on ``image``. ``hint``: what the person asking knows about
    the photo, for the look and the brain.

    ``prelude`` entries "tool:auto" run only when their gate says they can add something
    (sites_skip_reason).

    Time: with ``max_seconds`` every prompt carries a TIME line, a slow tool
    (TOOL_COST_S) is refused when less than its cost + TIME_MARGIN_S is left, tools stop
    finish_reserve() seconds early, a backend's ``deadline`` is set to the budget's end,
    and inside the reserve the brain gets one last call to finish (any command it asks
    for then ends the run with the best record). A quota error (LLMQuotaError) ends the
    run at once: final["invalid"] = "quota" with ``retry_after_s``. final["prelude_final"]
    is the answer the prelude's records alone give, before any brain decision.
    """
    os.makedirs(out, exist_ok=True)
    # an unreadable photo fails here
    views = BrainViews(image, out, others) if vision else None
    trace_path = os.path.join(out, "trace.jsonl")
    executor = execute or Executor().run
    state = {"image": image, "out": out, "step": 0, "hint": " ".join((hint or "").split()),
             "hypotheses": [], "evidence": [], "history": [], "last_result": None,
             "region_rows": [], "solve_runs": 0, "points": [], "point_tools": {}}
    files = RunFiles(image, out)
    started = time.time()
    reserve = finish_reserve(max_seconds)
    for model in (llm, looker):
        if hasattr(model, "deadline"):  # a backend never waits past the budget (none: no limit)
            model.deadline = started + max_seconds if max_seconds else None
    trace = open(trace_path, "w")

    def record(entry):
        trace.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        trace.flush()

    def time_left():
        return None if not max_seconds else max_seconds - (time.time() - started)

    def best_record():
        """The answer the run holds now, whatever the brain says."""
        return budget_final(state["evidence"], state["hypotheses"],
                            consensus(state["region_rows"]), state.get("estimate"))

    def out_of_quota(exc, where):
        record({"step": state["step"], "phase": "llm_error", "quota": True,
                "error": f"{type(exc).__name__}: {exc}"[:600]})
        return {**best_record(), "thought": f"brain out of quota at the {where}: {exc}"[:300],
                "invalid": "quota", "retry_after_s": getattr(exc, "retry_after_s", None)}

    if views:
        record({"step": 0, **views.trace_entry()})

    def run_command(command, step, phase="decision"):
        command = _fill_placeholders(command, image, out)
        try:
            tokens, error = check_command(command, registry)
            if tokens and shlex.split(command)[:1] != tokens[:1]:
                command = shlex.join(tokens)  # launcher prefix dropped: trace/evidence see the tool
        except ValueError as exc:  # unbalanced quotes from the brain
            tokens, error = [], f"cannot parse the command: {exc}"
        limit = tool_timeout
        if not error and max_seconds:  # never run into the time kept for the final answer
            remaining = time_left() - reserve
            if remaining <= 0:
                error = (f"wall-clock budget exhausted (the last {reserve:.0f} s are kept for "
                         "the final answer): command not run; finish with a verdict")
            else:
                limit = min(limit, remaining) if limit else remaining
        began = time.time()
        if error:
            result = {"error": error}
        else:
            try:
                with time_limit(limit):
                    result = executor(tokens)
            except ToolTimeout as exc:  # one slow command must not hang the run
                result = {"error": str(exc)}
            except SystemExit:  # argparse error inside a tool
                result = {"error": "invalid arguments for this command"}
            except Exception as exc:  # tool boundary: report to the agent
                result = {"error": f"{type(exc).__name__}: {exc}"}
        record({"step": step, "phase": phase, "command": command,
                "seconds": round(time.time() - began, 1),
                "result": summarize(result, 800)})
        entry = {"step": step, "command": command, "key": _command_key(command, image, out),
                 "ran": True, "summary": summarize(result, 500), "phase": phase}
        if phase in ("prelude", "derived"):  # its key too: the repeat check sees them
            entry = {"step": step, "command": command, "key": entry["key"], "ran": True,
                     "result": summarize(result, 2500 if phase == "prelude" else 1200),
                     "phase": phase}
            state.setdefault(phase, []).append(entry)
        else:
            state["history"].append(entry)
        state["last_result"], state["last_entry"] = result, entry
        if not error:
            tool_points(result, state["points"], tokens, state["point_tools"])
        try:  # a malformed tool output is an observation, never a crash
            if not error:
                files.observe(tokens, result)
            state.setdefault("text_clues", []).extend(text_clues(command, result))
            if not error and tokens[:1] == ["scan"]:  # a ranked tile may take a second solve
                state["text_clues"].extend(scan_clues(result))
            if not error and tokens[:1] == ["ocr"] and files.is_query(_image_argument(tokens)):
                state.setdefault("ocr_read", []).extend(seen.ocr_texts(result))
        except Exception as exc:
            record({"step": step, "phase": "tool_output_error", "command": command,
                    "error": f"{type(exc).__name__}: {exc}"})
        try:  # tagged per call: the latest clues call replaces earlier clue rows
            state["region_rows"].extend(rows_from(command, result, call=f"{step} {command}"))
        except Exception as exc:
            record({"step": step, "phase": "tool_output_error", "command": command,
                    "error": f"{type(exc).__name__}: {exc}"})
        try:
            found = evidence_from(command, result, files=files, prior=state["evidence"])
        except Exception as exc:
            record({"step": step, "phase": "tool_output_error", "command": command,
                    "error": f"{type(exc).__name__}: {exc}"})
            found = []
        try:  # a name read in the photo, geocoded: a named_place lead, never a confirmation
            if not error and tokens[:1] == ["geocode-name"]:
                place, why = seen.named_place(
                    command, result,
                    {"ocr": state.get("ocr_read"),
                     "vlm": seen.inventory_texts(state.get("inventory"))},
                    [entry["country"] for entry in consensus(state["region_rows"])["table"]])
                if why:
                    record({"step": step, "phase": "evidence_rejected", "command": command,
                            "reason": why})
                if place:
                    found.append(place)
                    state.setdefault("text_clues", []).append(  # a clue for a second solve
                        {"source": place["kind"], "name": place["place"],
                         "lat": place["lat"], "lon": place["lon"]})
        except Exception as exc:
            record({"step": step, "phase": "tool_output_error", "command": command,
                    "error": f"{type(exc).__name__}: {exc}"})
        if found:
            found, rejected = plausible(found, _tools_region(state["region_rows"])["table"])
            for rejection in rejected:
                record({"step": step, "phase": "evidence_rejected", **rejection})
        for item in found:
            state["evidence"].append({"step": step, **item})
        data = unwrap(result)
        if tokens[:1] == ["corridor"] and isinstance(data, dict):
            search = " ".join(_without_out(tokens))
            partial = bool(data.get("partial"))
            failed = corridor_failed(data)
            before = next((item for item in reversed(state["history"])
                           if item is not entry and item.get("partial")
                           and item.get("corridor_key") == search), None)
            # a rerun (same search, new --out) that is still partial: never offer a third run
            rerun = partial and before is not None
            lead = data.get("candidate") or {}
            entry.update(corridor_key=search, partial=partial, rerun_partial=rerun,
                         unlisted=data.get("unlisted_sites"),
                         lead=(f"{lead.get('site')} {lead.get('lat')},{lead.get('lon')}"
                               if lead else None))
            why = data.get("error") or "rivals not all scored"
            if failed and before is not None:
                # the rerun checked no site: the search stays partial, and that was its one rerun
                entry.update(partial=True, rerun_partial=True, failed=failed,
                             unlisted=before.get("unlisted"), lead=before.get("lead"))
                state["nudge"] = (
                    f"the corridor rerun failed ({failed[:160]}): the search stays PARTIAL "
                    f"after its one rerun; no third run. Report LEAD at {before.get('lead')} "
                    f"and say {before.get('unlisted') or 'some'} sites stayed unlisted, or "
                    "test another hypothesis.")
            elif failed:
                entry.update(failed=failed)  # checked no site; a first run, not a rerun
            elif rerun:
                state["nudge"] = (
                    f"corridor is still PARTIAL after a rerun ({why}): do not run it a third "
                    f"time. Report LEAD at {lead.get('site')} {lead.get('lat')},"
                    f"{lead.get('lon')} and say {data.get('unlisted_sites') or 'some'} sites "
                    "stayed unlisted, or test another hypothesis.")
            elif partial and time_refusal("corridor", time_left()):
                # no time for the one rerun the rules allow: the time gate would refuse it
                entry.update(no_time_for_rerun=True)
                state["nudge"] = (
                    f"corridor result is PARTIAL ({why}): its LEAD is not a confirmation, and "
                    f"too little time is left for the rerun (~{_cost_text(TOOL_COST_S['corridor'])}"
                    f", {max(time_left(), 0):.0f} s left). Report LEAD at {lead.get('site')} "
                    f"{lead.get('lat')},{lead.get('lon')} and say "
                    f"{data.get('unlisted_sites') or 'some'} sites stayed unlisted (not rerun: "
                    "no time).")
            elif partial:
                # shown once, on the next prompt: the brain reads the partial LEAD as final
                state["nudge"] = (f"corridor result is PARTIAL ({why}): its LEAD is not a "
                                  f"confirmation. Next: {PARTIAL_CORRIDOR_HINT}. The rerun: "
                                  f"`{_rerun_command(command, out)}`")
        if log:
            log(f"[{step}] {command} -> {summarize(result, 200)}")
        return result

    def skip_prelude(step, tool_name, reason, hint=None):
        record({"step": step, "phase": "prelude_skipped", "tool": tool_name,
                "reason": reason, **({"hint": hint} if hint else {})})
        state.setdefault("prelude_skipped", []).append(
            {"tool": tool_name, "reason": reason, **({"hint": hint} if hint else {})})

    items = [prelude_item(item) for item in prelude or ()]
    prelude_results, step = {}, 0

    def run_prelude(items):
        nonlocal step
        for tool_name, auto in items:
            reason = _prelude_skip_reason(tool_name)
            if reason:  # checked first: brain_registry drops a keyless lens
                record({"step": step, "phase": "prelude_skipped", "tool": tool_name,
                        "reason": reason})
                continue  # costs no step
            tool = by_name(tool_name, registry)
            if tool is None:
                continue  # not a registered tool: costs no step
            if max_seconds and time_left() <= reserve:
                skip_prelude(step, tool_name, "wall-clock budget exhausted")
                break
            if max_seconds and time_refusal(tool_name, time_left()):
                # a slow prelude tool obeys the time gate too: it would eat the brain's time
                skip_prelude(step, tool_name, f"too little time left for {tool_name} (~"
                             f"{_cost_text(TOOL_COST_S[tool_name])}, "
                             f"{max(time_left(), 0):.0f} s left)",
                             SITES_HINT if tool_name == "sites" else None)
                continue
            gate = (sites_skip_reason(prelude_results, out=out)
                    if auto and tool_name == "sites" else None)
            if gate:  # it could add nothing: no step, and the brain is told why
                skip_prelude(step, tool_name, gate, SITES_HINT)
                continue
            prelude_results[tool_name] = run_command(tool.render(image, out), step,
                                                     phase="prelude")
            step += 1

    final = no_look = None
    # `exif` is local and free: the photo's own position stands whatever becomes of the look
    run_prelude([item for item in items if item[0] == "exif"])
    if views and looker:  # t=0: where could this be?
        try:
            state["estimate"], no_look = first.take_estimate(looker, views, out, record,
                                                             state["hint"])
        except LLMQuotaError as exc:
            no_look = f"out of quota at the first look: {exc}"
            if max_steps <= 0:  # else the brain may be another model, with quota left
                final = out_of_quota(exc, "first look")
        except LLMError as exc:  # the tools may still find the place
            no_look = f"LLM failed at the first look: {exc}"
        if log and no_look:
            log(f"[first look] {no_look}")
        answer = state.get("estimate")
        state["region_rows"].extend(first.region_rows(answer))
        for place in answer["places"] if answer else []:
            point = _coords(place)  # so a claim that copies a place of the look is known as such
            state["points"].append(point)
            state["point_tools"].setdefault(point, set()).add("first look")
        if log and answer:
            log(f"[first look] {answer['name']} {answer['lat']:g},{answer['lon']:g} "
                f"+/- {answer['uncertainty_km']:g} km")
    if views and inventory and max_steps > 0:  # the brain's own inventory
        try:
            state["inventory"] = seen.take_inventory(llm, views, out, record, 0)
        except Exception as exc:
            if not seen.is_quota_error(exc):  # e.g. inventory.json not writable: skip it
                record({"step": 0, "phase": "inventory_error",
                        "error": f"{type(exc).__name__}: {exc}"[:600]})
                state["inventory"] = None
            else:  # the brain is out of quota for hours: it cannot go on
                final = out_of_quota(exc, "visual inventory")
    if final is None:
        run_prelude([item for item in items if item[0] != "exif"])
    state["step"] = step
    # the answer of the tools alone, before any brain decision (the benchmark's baseline)
    state["prelude_final"] = {**prelude_final(state["evidence"], state["region_rows"]),
                              "seconds": round(time.time() - started, 1)}
    if items and final is None:
        record({"step": step, "phase": "prelude_final", **state["prelude_final"]})

    if state.get("inventory") and final is None:  # derived tool calls: no step cost
        for command in seen.fact_commands(state["inventory"]):
            run_command(command, step, phase="derived")
        region = consensus(state["region_rows"])  # a suffix is a tool input, not a point
        country = region.get("input_country") or region.get("country") or next(
            (item["name"] for item in state["inventory"].get("countries") or []), None)
        for command in seen.town_commands(state["inventory"], country,
                                          state.get("ocr_read") or ()):
            run_command(command, step, phase="derived")

    # the Street View around a look that knows the area, unless the photo's place is known.
    # Not without a GPU: a solve then takes hours
    look, no_search = state.get("estimate"), None
    unknown = (max_steps > 0 and final is None and not _has_gps(state["evidence"])
               and best_record()["verdict"] != "CONFIRMED")
    sure = unknown and look and look["uncertainty_km"] <= first.SEARCH_RADIUS_KM
    if unknown and util.lacks("venv"):
        no_search = ("the tools that compare the photo with others and with Street View are not "
                     f"installed: run `bash setup.sh` in {util.setup_place()}")
    elif sure and not gpu.maybe_present():
        no_search = "the Street View around the look was not searched: that needs an NVIDIA GPU"
    elif sure and not time_refusal("solve", time_left()):
        from ..cli import _failed
        found = unwrap(run_command(
            f"solve IMAGE --near={look['lat']:.5f},{look['lon']:.5f} --out OUT/near", step,
            phase="derived"))
        if best_record()["verdict"] == "CONFIRMED":  # nothing is left to ask the brain
            final = {**best_record(), "thought": "the Street View around the first look shows "
                                                 "the photo's spot"}
        elif _failed(found):  # not the same as nothing found
            no_search = ("the Street View around the look could not be searched: "
                         f"{found.get('error')}")
    if no_search and log:
        log(f"[first look] {no_search}")

    def brain_entry(reply, call_s):
        """What one brain call cost: its wall time, its quota waits and the model."""
        return {"model": reply.get("model"), "backend": reply.get("backend"),
                "seconds": round(call_s, 1),
                **({"wait_s": reply["wait_s"]} if reply.get("wait_s") else {}),
                **({"cost_usd": reply["cost_usd"]} if reply.get("cost_usd") else {})}

    errors = 0
    last_call = False
    while final is None and state["step"] < max_steps:
        state["step"] += 1
        left = time_left()
        if left is not None and (left <= 0 or (left <= reserve and left < BRAIN_MIN_S)):
            final = best_record()
            final["thought"] = "wall-clock budget exhausted"
            break
        if left is not None and left <= reserve:  # one last call, to finish
            last_call = True
            state["nudge"] = (f"TIME IS UP ({left:.0f} s left): finish now with done=true and "
                              "your best record; a command will not run.")
        state["time_line"] = time_line(time.time() - started, max_seconds)
        called = time.time()
        try:
            messages = _prompt(state, registry, max_steps, views)
            reply = (llm.complete(messages, tools=registry, attachments=views.attachments())
                     if views else llm.complete(messages, tools=registry))
        except LLMQuotaError as exc:  # the quota is gone: no retry can help within this run
            record({"step": state["step"], "phase": "llm_error", "quota": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "retry_after_s": exc.retry_after_s, "wait_s": exc.wait_s,
                    "seconds": round(time.time() - called, 1),
                    "model": getattr(llm, "model", None)})
            final = best_record()
            final.update(invalid="quota", retry_after_s=exc.retry_after_s,
                         thought=f"brain quota exhausted: {exc}"[:400])
            break
        except Exception as exc:  # LLM boundary: retry once, then stop
            errors += 1
            record({"step": state["step"], "phase": "llm_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": round(time.time() - called, 1),
                    "model": getattr(llm, "model", None)})
            if errors >= 2:
                final = best_record()
                final["thought"] = f"LLM failed twice: {exc}"
                break
            continue
        call = brain_entry(reply, time.time() - called)
        action = parse_action(reply.get("text"))
        if action is None:
            record({"step": state["step"], "phase": "parse_error", **call,
                    "reply": summarize(reply.get("text"), 600)})
            state["history"].append({"step": state["step"], "command": "(invalid reply)",
                                     "summary": "no JSON object with command/done"})
            if last_call:
                final = best_record()
                final["thought"] = "wall-clock budget exhausted; best record reported"
                break
            continue
        errors = 0
        if views and views.pending:  # shown once: a crop or a look goes with one reply
            record({"step": state["step"], "phase": "attachments", "files": views.sent()})
        if action.get("hypotheses") and isinstance(action["hypotheses"], list):
            cleaned = [item for item in action["hypotheses"] if isinstance(item, dict)]
            state["hypotheses"] = cleaned[:MAX_HYPOTHESES]
        if action.get("done"):
            region = consensus(state["region_rows"])
            try:
                final = validate_final(action, state["evidence"], state["hypotheses"],
                                       reverse_geocoder=reverse_geocoder, region=region,
                                       points=state["points"],
                                       point_tools=state["point_tools"],
                                       estimate=state.get("estimate"))
            except Exception as exc:  # a malformed final answer still ends in final.json
                record({"step": state["step"], "phase": "final_error",
                        "error": f"{type(exc).__name__}: {exc}"})
                final = best_record()
                final["thought"] = (f"malformed final answer ({type(exc).__name__}); "
                                    "best tool record reported")
            record({"step": state["step"], "phase": "final",
                    "thought": action.get("thought"), **call,
                    "fallback_from": reply.get("fallback_from"),
                    **({"tools_used": reply["tools_used"]} if reply.get("tools_used") else {}),
                    "claimed_verdict": action.get("verdict"),
                    "verdict": final["verdict"],
                    "location": final.get("location"),
                    "missing": final.get("missing")})
            break
        command = action.get("command")
        if not isinstance(command, str) or not command.strip():
            record({"step": state["step"], "phase": "parse_error", **call,
                    "reply": summarize(reply.get("text"), 600)})
            if last_call:
                final = best_record()
                final["thought"] = "wall-clock budget exhausted; best record reported"
                break
            continue
        command = command.strip()
        try:  # "python -m geochallenge solve ..." -> "solve ...": the solve gate and the
            # repeat check must see the tool name, as check_command does
            parsed = parse_command(command)
            if parsed and parsed != shlex.split(command):
                command = shlex.join(parsed)
        except ValueError:
            pass  # unbalanced quotes: run_command reports them
        record({"step": state["step"], "phase": "thought",
                "thought": action.get("thought"), **call,
                "fallback_from": reply.get("fallback_from"),
                "exhausted_models": reply.get("exhausted_models"),
                **({"tools_used": reply["tools_used"]} if reply.get("tools_used") else {}),
                "hypotheses": state["hypotheses"]})
        if last_call:  # inside the reserve a command never runs: the best record now
            record({"step": state["step"], "phase": "time_refused", "command": command,
                    "result": "not executed: the time budget is used"})
            final = best_record()
            final["thought"] = ("wall-clock budget exhausted: the brain asked for another "
                                "command; best record reported")
            break
        if views and (command.split() or [""])[0] == "look":  # pseudo-command: one step
            try:
                result = views.look(shlex.split(_fill_placeholders(command, image, out)))
            except ValueError as exc:
                result = {"error": f"cannot parse the command: {exc}"}
            record({"step": state["step"], "phase": "look", "command": command,
                    "result": result})
            entry = {"step": state["step"], "command": command,
                     "key": _command_key(command, image, out), "ran": True,
                     "summary": summarize(result, 500)}
            state["history"].append(entry)
            state["last_result"], state["last_entry"], state["nudge"] = result, entry, None
            continue
        # compared as run, in one normalised form (IMAGE/OUT filled, quoting, --out=X and
        # trailing slashes aside), executed and blocked entries alike: a new --out is a new
        # command, so a partial corridor can be rerun
        key = _command_key(command, image, out)
        # every executed command, prelude included, whenever it ran; a refused one only
        # while recent (a solve the gate refused may pass once a text clue turns up)
        executed = [entry for entry in state.get("prelude", []) + state.get("derived", [])
                    + state["history"] if entry.get("ran")]
        if any(entry.get("key") == key for entry in executed) or any(
                entry.get("key") == key for entry in state["history"][-4:]):
            previous = next((entry for entry in reversed(executed)
                             if entry.get("key") == key), {})
            state["nudge"] = (f"`{command}` "
                              + ("already ran" if previous else "was already refused")
                              + "; do not repeat it. Choose a different command or finish "
                                "with a verdict.")
            if previous.get("corridor_key"):  # the latest run of that search decides
                previous = next(entry for entry in reversed(executed)
                                if entry.get("corridor_key") == previous["corridor_key"])
            if previous.get("rerun_partial"):
                state["nudge"] += (" It was already a rerun and is still partial: report LEAD "
                                   f"and say {previous.get('unlisted') or 'some'} sites stayed "
                                   "unlisted; no third run.")
            elif previous.get("partial"):
                # from the latest run of the search: its --out, bumped, never ran
                state["nudge"] += (" To retry a partial corridor give it a new --out: `"
                                   + _rerun_command(previous["command"], out) + "`")
            record({"step": state["step"], "phase": "repeat", "command": command,
                    "result": "not executed (repeated command)"})
            state["history"].append({"step": state["step"], "command": command, "key": key,
                                     "summary": "not executed: repeated command"})
            continue
        refusal = time_refusal((command.split() or [""])[0], time_left())
        if refusal:  # it cannot finish in the time left: refused before any gate counts it
            state["nudge"] = refusal
            record({"step": state["step"], "phase": "time_refused", "command": command,
                    "result": refusal})
            state["history"].append({"step": state["step"], "command": command, "key": key,
                                     "summary": refusal})
            continue
        if (command.split() or [""])[0] == "solve":
            problem = _solve_problem(command, state["solve_runs"],
                                     state.get("text_clues") or [])
            if problem:
                state["nudge"] = problem
                record({"step": state["step"], "phase": "solve_blocked",
                        "command": command, "result": "not executed: " + problem})
                state["history"].append({"step": state["step"], "command": command,
                                         "key": key, "summary": "not executed: " + problem})
                continue
            state["solve_runs"] += 1  # only executed solves count
        state["nudge"] = None
        result = run_command(command, state["step"])
        if no_search and _searched(result, look):  # the brain did it
            no_search = None
        if views and (command.split() or [""])[0] == "crop":  # the crop goes with the next call
            try:
                tokens = shlex.split(_fill_placeholders(command, image, out))
                problem = views.crop(_image_argument(tokens), result)
            except ValueError as exc:
                problem = f"cannot parse the command: {exc}"
            if problem:
                record({"step": state["step"], "phase": "crop_not_shown", "why": problem})
                state["nudge"] = f"crop not attached: {problem}"
    if final is None:
        final = best_record()
        if no_look and max_steps <= 0:  # no brain step either: this is why there is no answer
            final["thought"] = no_look
        record({"step": state["step"], "phase": "final", "verdict": final["verdict"],
                "location": final.get("location"), "missing": final.get("missing"),
                "thought": final.get("thought")})
    place = final.get("location") or {}
    if (max_steps > 0 and reverse_geocoder and not place.get("name")
            and place.get("lat") is not None):  # a tool's record: no model named it
        with contextlib.suppress(ToolTimeout), time_limit(NAME_LOOKUP_S):
            place["name"] = reverse_geocoder(place["lat"], place["lon"])
    if place.get("lat") is not None and not place.get("name"):
        with contextlib.suppress(OSError, ValueError):  # `pip install .` leaves out its table
            place["name"] = util.town_near(place["lat"], place["lon"])
    final["vision"] = bool(views)
    final["prelude_final"] = state["prelude_final"]
    final["estimate"] = state.get("estimate")
    if no_look:
        final["no_look"] = no_look
    if no_search:
        final["no_search"] = no_search
    final["inventory"] = state.get("inventory")
    costs = [getattr(model, "cost_usd", None) for model in (llm, looker)]
    cost = sum(cost for cost in costs if isinstance(cost, (int, float)))
    if cost:  # metered models (claude): the run's cost, first look included
        final["brain_cost_usd"] = round(cost, 4)
    if views:
        final["brain_view"] = os.path.basename(views.view["path"])
    final.update({"image": image, "out": out, "steps": state["step"],
                  "seconds": round(time.time() - started, 1),
                  "hypotheses": state["hypotheses"], "evidence": state["evidence"],
                  "region": consensus(state["region_rows"]),
                  "disclaimer": "verdicts follow the independent-check rules; "
                                "coordinates are only as good as the tool evidence"})
    trace.close()
    with open(os.path.join(out, "final.json"), "w") as handle:
        json.dump(final, handle, indent=2, default=str)
    with open(os.path.join(out, "REPORT.md"), "w") as handle:
        location = final.get("location") or {}
        handle.write(f"# Agent report\n\n{image}\n\n")
        handle.write(f"- verdict: **{final['verdict']}**\n")
        handle.write(f"- location: {location.get('name')} "
                     f"{location.get('lat')},{location.get('lon')}\n")
        if final["estimate"]:
            look = final["estimate"]
            handle.write(f"- first look: {look['name']} {look['lat']},{look['lon']} "
                         f"+/- {look['uncertainty_km']} km\n")
        handle.write(f"- steps: {final['steps']}  wall time: {final['seconds']}s\n")
        if final.get("missing"):
            handle.write(f"- missing: {final['missing']}\n")
        handle.write("\n## Trace\n\n")
        for entry in state["history"]:
            handle.write(f"{entry['step']}. `{entry['command']}`\n   {entry['summary']}\n\n")
    return final
