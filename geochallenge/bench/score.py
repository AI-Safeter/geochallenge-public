"""Score a benchmark run against the set's answers (examiner side, after the agent exited).

Reads ``truth.json``, every image's ``final.json``, ``agent/trace.jsonl``, ``agent.log``,
``timing.txt`` and query copy. Output never holds an answer's coordinates, nor the agent's
(a correct guess would give the answer away), nor an answer's country.

- ``runs/benchrun/RUN/report.md`` and ``summary.json`` (and what is printed) sit next to
  each image's final.json, so they give distance bands only: no per-image km, GeoScore or
  log score (each inverts to the exact distance, and two or three runs would trilaterate
  the answer). The median and the score means are rounded, and withheld below 5 valid
  images with a point, where they give one image's distance away. The same headline per
  ``source`` of the answers (``by_source``) withholds them for every source when one
  source is that small.
- The exact figures go next to the answers, examiner only:
  ``<answers folder>/scores/RUN/summary.json`` and ``report.md``.

An image is invalid (listed, kept out of the headline) when the brain ran tools, was never
called (unless the run used ``--max-steps 0``), failed (quota or LLM error), the agent left
no verdict, or the run's query copy is not the set's image (a rebuilt set). Valid images
without a point count as a miss at every distance and score 0 points. CONFIRMED is correct
within 1 km and FALSE beyond (must be 0); the 1-5 km part of the false ones is reported
apart. False CONFIRMED is also counted over invalid runs.
"""
import copy
import json
import math
import os
import re
import statistics

from ..util import finite_number as _number, haversine_km
from . import sets
from .run import VERDICTS, file_sha256, llm_failure, query_files, read_json

GEOSCORE_KM = 1492.7
THRESHOLDS_KM = (0.1, 1, 25, 200, 750, 2500)
CONFIRM_OK_KM = 1.0
CONFIRM_BAND_KM = 5.0  # the 1-5 km part of the false CONFIRMED answers is reported apart
BANDS_KM = (0.1, 1, 5, 25, 200, 750, 2500)
PUBLIC_MIN_N = 5  # fewer valid images: the median and score means are one image's distance
EXACT_ROW_KEYS = ("km", "geoscore", "log_score")
UNKNOWN_SOURCE = "unknown"  # the group of an answer without a `source` text
SOURCE_LABEL_MAX = 60  # characters of a source that are told
SOURCES_MAX = 12  # more labels than this are no sources of a set (a text per image): no split
LOG_SCORE_KM = 20000.0
BRAIN_PHASES = ("thought", "parse_error", "estimate")  # the first look is a call too
TOOLS_WARNING = re.compile(r"\[(?:opencode|claude)\] WARNING: .* ran tools (\[[^\]]*\])")


def geoscore(km):
    """GeoGuessr-style points: 5000 * exp(-d / 1492.7); no point scores 0."""
    return 0.0 if km is None else 5000.0 * math.exp(-km / GEOSCORE_KM)


def log_score(km):
    """This harness's own log score (Bellingcat publishes no formula): 100 at 0 km, 0 at
    20000 km and for no point."""
    if km is None:
        return 0.0
    return 100.0 * max(0.0, 1.0 - math.log1p(km) / math.log1p(LOG_SCORE_KM))


def point(record):
    """(lat, lon) of an answer or a location dict, or None."""
    if not isinstance(record, dict):
        return None
    lat = _number(record.get("lat", record.get("latitude")))
    lon = _number(record.get("lon", record.get("longitude", record.get("lng"))))
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


# --- per-image inputs -------------------------------------------------------------------

def read_trace(path):
    entries = []
    try:
        with open(path) as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
    except OSError:
        pass
    return entries


def trace_stats(entries, log_text=""):
    """Brain calls, the brain's own tool use, LLM errors, cost and agent commands."""
    calls, errors, cost, used, commands = 0, 0, 0.0, [], []
    for entry in entries:
        phase = entry.get("phase")
        if (phase in BRAIN_PHASES or (phase == "final" and ("backend" in entry
                                                            or "model" in entry))
                or (phase == "estimate_error" and "reply" in entry)):  # it named no place
            calls += 1
        if phase in ("llm_error", "estimate_error"):  # the second: no first look, tools alone
            errors += 1
        cost += _number(entry.get("cost_usd")) or 0.0
        for tool in entry.get("tools_used") or []:
            if str(tool) not in used:
                used.append(str(tool))
        if phase in ("prelude", "decision", "look") and isinstance(entry.get("command"), str):
            name = (entry["command"].split() or [""])[0]
            if name and name not in commands:
                commands.append(name)
    for match in TOOLS_WARNING.finditer(log_text or ""):
        for tool in re.findall(r"'([^']+)'", match.group(1)):
            if tool not in used:
                used.append(tool)
    return {"brain_calls": calls, "llm_errors": errors, "trace_cost_usd": round(cost, 6),
            "tools_used": used, "commands": commands}


def parse_timing(path):
    try:
        with open(path) as handle:
            text = handle.read()
    except OSError:
        return {}
    info = {}
    match = re.search(r"WALL_SECONDS=([\d.]+)", text)
    if match:
        info["wall_seconds"] = float(match.group(1))
    match = re.search(r"TIMEOUT=(\d)", text)
    if match:
        info["timeout"] = match.group(1) == "1"
    match = re.search(r"EXIT=(-?\d+|None)", text)
    if match:
        info["exit"] = match.group(1)
    return info


def confirm_kind(final):
    """The confirming record kind behind a CONFIRMED (matched on its coordinates)."""
    from ..agent.loop import CONFIRMING_KINDS
    where = point((final or {}).get("location"))
    if not where:
        return None
    for record in (final or {}).get("evidence") or []:
        if (isinstance(record, dict) and record.get("kind") in CONFIRMING_KINDS
                and point(record) and abs(point(record)[0] - where[0]) < 1e-7
                and abs(point(record)[1] - where[1]) < 1e-7):
            return record["kind"]
    return "unmatched"


class CountryLookup:
    """ISO country code of a point via Nominatim (zoom 3), cached in an examiner-only file.

    A reply without a country (open sea) gives ``""``, cached: a guess there is a miss. A
    failed lookup (network) gives None, not cached: the country stays unknown.
    """

    def __init__(self, cache_path, reverse=None):
        self.path = cache_path
        self.reverse = reverse
        try:
            with open(cache_path) as handle:
                self.cache = json.load(handle)
        except (OSError, ValueError):
            self.cache = {}
        if not isinstance(self.cache, dict):
            self.cache = {}

    def __call__(self, lat, lon):
        key = f"{lat:.4f},{lon:.4f}"
        if isinstance(self.cache.get(key), str):
            return self.cache[key]
        reverse = self.reverse
        if reverse is None:
            from ..providers.nominatim import reverse
        try:
            reply = reverse(lat, lon, zoom=3)
        except Exception:  # a network problem leaves the country unknown, never wrong
            return None
        if not isinstance(reply, dict):
            return None
        address = reply.get("address") if isinstance(reply.get("address"), dict) else {}
        code = str(address.get("country_code") or "").lower()
        self.cache[key] = code
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as handle:
            json.dump(self.cache, handle)
        return code


def truth_countries(record, country_of):
    """Codes that count as the answer's country: its ISO label (when it has one) and the
    geocoder's code of the answer point. Both, because a label names a territory (AS, HK)
    where Nominatim names the sovereign state (us, cn), and a guess is coded by Nominatim."""
    codes = set()
    label = str((record or {}).get("country") or "")
    if re.fullmatch(r"[A-Za-z]{2}", label):
        codes.add(label.lower())
    where = point(record)
    if country_of and where:
        code = country_of(*where)
        if code:
            codes.add(code)
    return codes


# --- scoring ----------------------------------------------------------------------------

def query_problem(folder, set_image):
    """Why the run's query copy is not the set's image (a set rebuilt since), or None."""
    names = query_files(folder)
    if len(names) != 1:
        return ("no query image in the run folder" if not names
                else f"{len(names)} query images in the run folder")
    try:
        same = file_sha256(os.path.join(folder, names[0])) == file_sha256(set_image)
    except OSError as exc:
        return f"query image unreadable: {type(exc).__name__}"
    return None if same else ("the run's query image is not the set's image (set rebuilt "
                              "since the run?)")


def score_image(sid, folder, answer, country_of=None, allow_no_brain=False, set_image=None):
    """One image's row: distances, verdict, cost and why it is invalid (if it is).

    With ``set_image`` the run's query copy must be that very image."""
    final = read_json(os.path.join(folder, "final.json"))
    entries = read_trace(os.path.join(folder, "agent", "trace.jsonl"))
    try:
        with open(os.path.join(folder, "agent.log"), errors="replace") as handle:
            log_text = handle.read()
    except OSError:
        log_text = ""
    stats = trace_stats(entries, log_text)
    timing = parse_timing(os.path.join(folder, "timing.txt"))
    final = final or {}
    verdict = final.get("verdict")
    location = final.get("location") if isinstance(final.get("location"), dict) else {}
    guess, truth = point(location), point(answer)
    km = haversine_km(truth[0], truth[1], guess[0], guess[1]) if (guess and truth) else None
    radius = _number(location.get("uncertainty_km"))
    cost = _number(final.get("brain_cost_usd"))
    row = {"sid": sid, "verdict": verdict,
           "km": None if km is None else round(km, 3),
           "geoscore": round(geoscore(km), 3), "log_score": round(log_score(km), 3),
           "uncertainty_km": radius,
           "inside_radius": (km <= radius) if (verdict == "LEAD" and km is not None
                                               and radius is not None) else None,
           "confirm_kind": confirm_kind(final) if verdict == "CONFIRMED" else None,
           "steps": final.get("steps"),
           "seconds": timing.get("wall_seconds", _number(final.get("seconds"))),
           "brain_calls": stats["brain_calls"], "llm_errors": stats["llm_errors"],
           "brain_cost_usd": round(cost if cost is not None else stats["trace_cost_usd"], 6),
           "tools_used": stats["tools_used"], "commands": stats["commands"],
           "timeout": bool(final.get("timeout") or timing.get("timeout")),
           "country_ok": None}
    if country_of is not None and truth:
        expected = truth_countries(answer, country_of)
        if expected:
            if guess is None:
                row["country_ok"] = False
            else:  # "" (no country there, e.g. at sea) is a miss; None (lookup failed) unknown
                found = country_of(*guess)
                row["country_ok"] = None if found is None else found in expected
    invalid = []
    if not final:
        invalid.append("no final.json")
    elif verdict not in VERDICTS:
        invalid.append(f"agent left no verdict: {str(final.get('error'))[:120]}")
    if truth is None:
        invalid.append("no answer on record for this id")
    if set_image is not None:
        problem = query_problem(folder, set_image)
        if problem:
            invalid.append(problem)
    if stats["tools_used"]:
        invalid.append(f"brain used tools: {', '.join(stats['tools_used'])}")
    failure = llm_failure(final)
    if failure:
        invalid.append(f"brain failure: {failure[:120]}")
    if stats["brain_calls"] == 0 and not allow_no_brain:
        invalid.append("zero brain calls")
    row["invalid"] = invalid
    row["valid"] = not invalid
    return row


def _share(hits, total):
    return round(hits / total, 4) if total else None


def aggregate(rows):
    """Headline metrics over the valid rows (no point = a miss, 0 points)."""
    valid = [row for row in rows if row["valid"]]
    n = len(valid)
    kms = [row["km"] for row in valid if row["km"] is not None]
    confirmed = [row for row in valid if row["verdict"] == "CONFIRMED"]

    def km_of(row):
        return row["km"] if row["km"] is not None else math.inf

    leads = [row for row in valid if row["verdict"] == "LEAD"]
    radius = [row for row in leads if row["inside_radius"] is not None]
    known = [row for row in valid if row["country_ok"] is not None]
    seconds = [row["seconds"] for row in valid if row["seconds"] is not None]
    # FALSE = more than 1 km off (no point included); the 1-5 km part is a sub-count
    false = [row["sid"] for row in confirmed if km_of(row) > CONFIRM_OK_KM]
    false_all = [row["sid"] for row in rows if row["verdict"] == "CONFIRMED"
                 and km_of(row) > CONFIRM_OK_KM]
    return {
        "n_valid": n, "n_answered": len(kms),
        "median_km": round(statistics.median(kms), 3) if kms else None,
        "accuracy": {f"{t:g}": _share(sum(km_of(row) <= t for row in valid), n)
                     for t in THRESHOLDS_KM},
        "geoscore_mean": round(sum(row["geoscore"] for row in valid) / n, 2) if n else None,
        "log_score_mean": round(sum(row["log_score"] for row in valid) / n, 2) if n else None,
        "country_accuracy": _share(sum(bool(row["country_ok"]) for row in known), len(known)),
        "country_known": len(known),
        "confirmed": {
            "count": len(confirmed),
            "correct_1km": sum(km_of(row) <= CONFIRM_OK_KM for row in confirmed),
            "false_over_1km": len(false), "false_sids": false,
            "false_1_5km": sum(CONFIRM_OK_KM < km_of(row) <= CONFIRM_BAND_KM
                               for row in confirmed),
            "false_over_1km_all_runs": len(false_all), "false_sids_all_runs": false_all,
            "kinds": {kind: sum(row["confirm_kind"] == kind for row in confirmed)
                      for kind in sorted({row["confirm_kind"] for row in confirmed
                                          if row["confirm_kind"]})},
        },
        "lead": {"count": len(leads), "with_radius": len(radius),
                 "truth_inside_radius": sum(bool(row["inside_radius"]) for row in radius),
                 "coverage": _share(sum(bool(row["inside_radius"]) for row in radius),
                                    len(radius))},
        "none": sum(row["verdict"] == "NONE" for row in valid),
        "timeouts": sum(row["timeout"] for row in valid),
        "seconds_median": round(statistics.median(seconds), 1) if seconds else None,
        "seconds_mean": round(sum(seconds) / len(seconds), 1) if seconds else None,
        "brain_calls_mean": round(sum(row["brain_calls"] for row in valid) / n, 2) if n
        else None,
        "brain_cost_usd": round(sum(row["brain_cost_usd"] or 0 for row in rows), 4),
    }


def source_label(answer):
    """An answer's ``source`` on one line; ``unknown`` when it has none."""
    source = answer.get("source") if isinstance(answer, dict) else None
    label = " ".join(source.split()) if isinstance(source, str) else ""
    return label[:SOURCE_LABEL_MAX] or UNKNOWN_SOURCE


def by_source(rows, truth):
    """``aggregate`` of the rows of each source, plus ``n_run``: its scored images. {} when
    the answers name more than SOURCES_MAX: that is a text per image, not a set's sources."""
    groups = {}
    for row in rows:
        groups.setdefault(source_label(truth.get(row["sid"])), []).append(row)
    if len(groups) > SOURCES_MAX:
        return {}
    return {label: dict(aggregate(groups[label]), n_run=len(groups[label]))
            for label in sorted(groups)}


def _binomial_p(a, b):
    """Two-sided exact sign test on the discordant counts (McNemar, exact)."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(a, b) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def paired(rows, base_rows):
    """Run vs baseline on the images valid in both: per image and discordant counts."""
    mine = {row["sid"]: row for row in rows if row["valid"]}
    theirs = {row["sid"]: row for row in base_rows if row["valid"]}
    common = sorted(set(mine) & set(theirs))

    def km_of(row):
        return row["km"] if row["km"] is not None else math.inf
    per_image = [{"sid": sid, "verdict": mine[sid]["verdict"],
                  "baseline_verdict": theirs[sid]["verdict"], "km": mine[sid]["km"],
                  "baseline_km": theirs[sid]["km"],
                  "geoscore_diff": round(mine[sid]["geoscore"] - theirs[sid]["geoscore"], 3)}
                 for sid in common]
    thresholds = {}
    for t in THRESHOLDS_KM:
        only = sum(km_of(mine[sid]) <= t < km_of(theirs[sid]) for sid in common)
        base_only = sum(km_of(theirs[sid]) <= t < km_of(mine[sid]) for sid in common)
        thresholds[f"{t:g}"] = {"run_only": only, "baseline_only": base_only,
                                "p_exact": _binomial_p(only, base_only)}
    country = [sid for sid in common if mine[sid]["country_ok"] is not None
               and theirs[sid]["country_ok"] is not None]
    country_only = sum(mine[sid]["country_ok"] and not theirs[sid]["country_ok"]
                       for sid in country)
    country_base = sum(theirs[sid]["country_ok"] and not mine[sid]["country_ok"]
                       for sid in country)
    closer = sum(km_of(mine[sid]) < km_of(theirs[sid]) for sid in common)
    farther = sum(km_of(mine[sid]) > km_of(theirs[sid]) for sid in common)
    return {"n_common": len(common),
            "geoscore_mean_diff": round(sum(item["geoscore_diff"] for item in per_image)
                                        / len(common), 2) if common else None,
            "closer": closer, "farther": farther, "thresholds": thresholds,
            "country": {"run_only": country_only, "baseline_only": country_base,
                        "p_exact": _binomial_p(country_only, country_base)},
            "per_image": per_image}


# --- what may sit next to the runs (bands) ----------------------------------------------

def km_band(km):
    """A distance band: ``<= 0.1 km``, ``0.1-1 km``, ... ``> 2500 km``, or ``no point``."""
    if km is None:
        return "no point"
    low = None
    for top in BANDS_KM:
        if km <= top:
            return f"<= {top:g} km" if low is None else f"{low:g}-{top:g} km"
        low = top
    return f"> {BANDS_KM[-1]:g} km"


def _significant(value, digits=2):
    if not value:
        return value
    return round(value, digits - 1 - int(math.floor(math.log10(abs(value)))))


def public_row(row):
    """A row without its exact distance or the scores that invert to it."""
    out = {key: value for key, value in row.items() if key not in EXACT_ROW_KEYS}
    out["band"] = km_band(row.get("km"))
    return out


def public_headline(head):
    """Headline with the median and score means rounded, withheld below PUBLIC_MIN_N
    answered images (a miss scores 0, so the mean of one answer and misses inverts too)."""
    out = copy.deepcopy(head)
    if head["n_answered"] < PUBLIC_MIN_N:
        out.update(median_km=None, geoscore_mean=None, log_score_mean=None,
                   withheld=f"median km and score means need >= {PUBLIC_MIN_N} valid "
                            "images with a point")
    else:
        out.update(median_km=_significant(head["median_km"]),
                   geoscore_mean=None if head["geoscore_mean"] is None
                   else round(head["geoscore_mean"]),
                   log_score_mean=None if head["log_score_mean"] is None
                   else round(head["log_score_mean"], 1))
    return out


def public_by_source(groups):
    """The public headline of each source, without the ids of its images (which image is of
    which source is not told next to the runs). One source with 1 to 4 images with a point
    withholds the median and score means of every source: the whole set's mean less the
    other sources' would give its own. A source without any gives nothing away."""
    out = {label: public_headline(head) for label, head in groups.items()}
    for head in out.values():
        head["confirmed"] = {key: value for key, value in head["confirmed"].items()
                             if key not in ("false_sids", "false_sids_all_runs")}
    if any(0 < head["n_answered"] < PUBLIC_MIN_N for head in groups.values()):
        for head in out.values():
            head.update(median_km=None, geoscore_mean=None, log_score_mean=None,
                        withheld=f"median km and score means need >= {PUBLIC_MIN_N} valid "
                                 "images with a point in every source")
    return out


def public_paired(pair):
    out = copy.deepcopy(pair)
    out["per_image"] = [{"sid": item["sid"], "verdict": item["verdict"],
                         "baseline_verdict": item["baseline_verdict"],
                         "band": km_band(item["km"]),
                         "baseline_band": km_band(item["baseline_km"])}
                        for item in pair["per_image"]]
    diff = pair["geoscore_mean_diff"]
    out["geoscore_mean_diff"] = (None if diff is None or _with_point(pair) < PUBLIC_MIN_N
                                 else round(diff))
    return out


def _with_point(pair):
    """Common images where either run has a point (the others add 0 to the difference)."""
    return sum(item["km"] is not None or item["baseline_km"] is not None
               for item in pair["per_image"])


def public_summary(summary):
    """The summary that may be written next to the runs and printed."""
    out = {key: value for key, value in summary.items()
           if key not in ("rows", "headline", "baseline", "by_source")}
    out["headline"] = public_headline(summary["headline"])
    if "by_source" in summary:
        out["by_source"] = public_by_source(summary["by_source"])
    out["rows"] = [public_row(row) for row in summary["rows"]]
    if summary.get("baseline"):
        out["baseline"] = {"run": summary["baseline"]["run"],
                           "headline": public_headline(summary["baseline"]["headline"]),
                           "paired": public_paired(summary["baseline"]["paired"])}
    return out


# --- report -----------------------------------------------------------------------------

def _km(value):
    if value is None:
        return "-"
    return f"{value:.2f}" if value < 10 else f"{value:.0f}" if value >= 100 else f"{value:.1f}"


def _pct(value):
    return "-" if value is None else f"{100 * value:.1f}%"


def _distance(row, key="km", band="band"):
    """A row's distance as written: exact km in the examiner copy, else its band."""
    return _km(row[key]) if key in row else row.get(band) or "-"


def _source_lines(head, n_run, groups):
    """The whole set, then each source, as rows of one table; ``n`` is the number of images
    behind a figure."""
    def cells(label, group, run):
        conf, lead, mean = group["confirmed"], group["lead"], group["geoscore_mean"]
        return ([label.replace("|", "\\|"), run, group["n_valid"],
                 f"{_km(group['median_km'])} (n={group['n_answered']})"]
                + [f"{_pct(share)} (n={group['n_valid']})"
                   for share in group["accuracy"].values()]
                + [f"{'-' if mean is None else mean} (n={group['n_valid']})",
                   f"{_pct(group['country_accuracy'])} (n={group['country_known']})",
                   f"{_pct(lead['coverage'])} (n={lead['with_radius']})",
                   f"{conf['false_over_1km']} (n={conf['count']})"])
    titles = (["source", "run", "valid", "median km"]
              + [f"<= {t} km" for t in head["accuracy"]]
              + ["GeoScore mean", "country", "LEAD radius holds the answer",
                 "FALSE CONFIRMED"])
    table = [cells("all", head, n_run)] + [cells(label, group, group["n_run"])
                                           for label, group in groups.items()]
    lines = ["## By source (valid images only)", "",
             "n = the images behind a figure: answered with a point (median), valid "
             "(accuracy, GeoScore), with a known country, LEADs with a radius, CONFIRMED.", "",
             f"| {' | '.join(titles)} |", "|" + "---|" * len(titles)]
    lines += [f"| {' | '.join(str(cell) for cell in row)} |" for row in table]
    withheld = sorted({group["withheld"] for group in groups.values()
                       if group.get("withheld")})
    return lines + [""] + ([f"Withheld per source: {'; '.join(withheld)}.", ""]
                           if withheld else [])


def render(set_name, name, summary, manifest, exact=False):
    """The report of an exact summary (examiner copy) or of a public one (bands)."""
    head = summary["headline"]
    conf = head["confirmed"]
    rows, not_run = summary["rows"], summary["not_run"]
    comparison = (summary.get("baseline") or {}).get("paired")
    baseline = (summary.get("baseline") or {}).get("run")
    lines = [f"# Benchmark report: {name} on {set_name}"
             + (" (EXAMINER COPY: exact distances)" if exact else ""), ""]
    sessions = (manifest or {}).get("sessions") or []
    if sessions:
        last = sessions[-1]
        lines.append(f"- code: {(last.get('commit') or 'unknown')[:12]}"
                     + (" (DIRTY)" if any(s.get("dirty") for s in sessions) else "")
                     + (" (MIXED COMMITS)" if (manifest or {}).get("mixed_commits") else "")
                     + f"; brain {last.get('brain')}"
                     + (f" {last['args'].get('model')}" if (last.get("args") or {})
                        .get("model") else "")
                     + (f"; first look {last['first_look']}" if last.get("first_look") else "")
                     + f"; sessions {len(sessions)}")
    lines.append(f"- images: {summary['images_in_set']} in the set, {len(rows)} run, "
                 f"{head['n_valid']} valid, {len(rows) - head['n_valid']} invalid (excluded), "
                 f"{len(not_run)} not run")
    if not exact:
        lines.append("- distances in bands only; exact per-image figures (examiner only): "
                     + str(summary.get("exact_report") or "-"))
    lines.append("")
    if conf["false_over_1km"] or conf["false_over_1km_all_runs"]:
        lines += [f"**!!! FALSE CONFIRMED: {conf['false_over_1km']} valid "
                  f"({', '.join(conf['false_sids']) or '-'}; {conf['false_1_5km']} of them "
                  f"within 1-5 km), {conf['false_over_1km_all_runs']} over all runs "
                  f"({', '.join(conf['false_sids_all_runs']) or '-'}): a CONFIRMED more than "
                  f"{CONFIRM_OK_KM:g} km from the answer. Must be 0. !!!**", ""]
    withheld = f" ({head['withheld']})" if head.get("withheld") else ""
    lines += ["## Headline (valid images only)", "", "| metric | value |", "|---|---|",
              f"| valid images | {head['n_valid']} (answered with a point: "
              f"{head['n_answered']}) |",
              f"| median km (answered) | {_km(head['median_km'])}{withheld} |"]
    lines += [f"| accuracy <= {t} km | {_pct(head['accuracy'][t])} |"
              for t in head["accuracy"]]
    lines += [f"| GeoScore mean (5000 exp(-d/1492.7), no point = 0) | "
              f"{head['geoscore_mean'] if head['geoscore_mean'] is not None else '-'} |",
              f"| log score mean (own definition: 100 (1 - ln(1+d)/ln 20001)) | "
              f"{head['log_score_mean'] if head['log_score_mean'] is not None else '-'} |",
              f"| country accuracy | {_pct(head['country_accuracy'])} "
              f"(known for {head['country_known']}) |",
              f"| CONFIRMED | {conf['count']}: correct <= 1 km {conf['correct_1km']}, "
              f"FALSE > 1 km {conf['false_over_1km']} (of which 1-5 km "
              f"{conf['false_1_5km']}) |",
              f"| CONFIRMED by record | "
              f"{', '.join(f'{k} {v}' for k, v in conf['kinds'].items()) or '-'} |",
              f"| LEAD: answer inside its radius | {head['lead']['truth_inside_radius']}/"
              f"{head['lead']['with_radius']} ({_pct(head['lead']['coverage'])}) of "
              f"{head['lead']['count']} LEADs |",
              f"| NONE | {head['none']} (outer timeouts {head['timeouts']}) |",
              f"| seconds median / mean | {head['seconds_median']} / {head['seconds_mean']} |",
              f"| brain calls mean | {head['brain_calls_mean']} |",
              f"| brain cost (all runs) | ${head['brain_cost_usd']:.4f} |", ""]
    groups = summary.get("by_source") or {}
    if len(groups) > 1:  # a set of one source prints its headline alone
        lines += _source_lines(head, len(rows), groups)
    invalid = [row for row in rows if not row["valid"]]
    if invalid:
        lines += ["## Invalid runs (excluded from the headline)", ""]
        lines += [f"- {row['sid']}: {'; '.join(row['invalid'])}" for row in invalid]
        lines.append("")
    if not_run:
        lines += [f"Not run: {', '.join(not_run)}", ""]
    lines += ["## Per image", "",
              f"| id | verdict | {'km' if exact else 'distance'} | radius km | in radius | "
              "country | steps | s | calls | cost $ | flags |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        flags = (["INVALID"] if not row["valid"] else []) + (["timeout"] if row["timeout"]
                                                             else [])
        if row["confirm_kind"]:
            flags.append(row["confirm_kind"])
        lines.append(
            f"| {row['sid']} | {row['verdict']} | {_distance(row)} | "
            f"{_km(row['uncertainty_km'])} | "
            f"{'-' if row['inside_radius'] is None else 'yes' if row['inside_radius'] else 'no'}"
            f" | {'-' if row['country_ok'] is None else 'ok' if row['country_ok'] else 'miss'}"
            f" | {row['steps'] if row['steps'] is not None else '-'} | "
            f"{row['seconds'] if row['seconds'] is not None else '-'} | {row['brain_calls']} | "
            f"{row['brain_cost_usd']:.4f} | {' '.join(flags) or '-'} |")
    lines.append("")
    if comparison is not None:
        diff = comparison["geoscore_mean_diff"]
        lines += [f"## Paired comparison with {baseline} (images valid in both: "
                  f"{comparison['n_common']})", "",
                  f"- GeoScore mean difference (run - baseline): "
                  + ("-" if diff is None else str(diff))
                  + ("" if exact or diff is not None
                     else f" (withheld below {PUBLIC_MIN_N} common images with a point)"),
                  f"- closer than the baseline on {comparison['closer']}, farther on "
                  f"{comparison['farther']}",
                  f"- country: run only {comparison['country']['run_only']}, baseline only "
                  f"{comparison['country']['baseline_only']} "
                  f"(exact p {comparison['country']['p_exact']})", "",
                  "| within km | run only | baseline only | exact p |", "|---|---|---|---|"]
        lines += [f"| {t} | {item['run_only']} | {item['baseline_only']} | {item['p_exact']} |"
                  for t, item in comparison["thresholds"].items()]
        if exact:
            lines += ["", "| id | verdict | baseline | km | baseline km | GeoScore diff |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {item['sid']} | {item['verdict']} | {item['baseline_verdict']} | "
                      f"{_km(item['km'])} | {_km(item['baseline_km'])} | "
                      f"{item['geoscore_diff']} |" for item in comparison["per_image"]]
        else:
            lines += ["", "| id | verdict | baseline | distance | baseline distance |",
                      "|---|---|---|---|---|"]
            lines += [f"| {item['sid']} | {item['verdict']} | {item['baseline_verdict']} | "
                      f"{item['band']} | {item['baseline_band']} |"
                      for item in comparison["per_image"]]
        lines.append("")
    return "\n".join(lines)


def _allow_no_brain(manifest):
    sessions = (manifest or {}).get("sessions") or []
    return bool(sessions) and all((session.get("args") or {}).get("max_steps") == 0
                                  for session in sessions)


def score_rows(set_name, name, truth, root=None, country_of=None):
    """(rows, not_run, manifest) of one run."""
    images = sets.load_set(set_name, root)
    folder = sets.run_dir(name, root)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"no run {name!r} at {folder}")
    manifest = read_json(os.path.join(folder, "manifest.json")) or {}
    if manifest.get("set") not in (None, set_name):
        raise ValueError(f"run {name!r} belongs to set {manifest['set']!r}, not {set_name!r}")
    allow = _allow_no_brain(manifest)
    rows, not_run = [], []
    for sid in images:
        image_folder = os.path.join(folder, sid)
        if not os.path.isdir(image_folder):
            not_run.append(sid)
            continue
        rows.append(score_image(sid, image_folder, truth.get(sid), country_of, allow,
                                set_image=images[sid]))
    return rows, not_run, manifest


def load_truth(set_name, root=None):
    with open(sets.truth_path(set_name, root)) as handle:
        truth = json.load(handle)
    if not isinstance(truth, dict):
        raise ValueError("answers file is not an {id: answer} mapping")
    return truth


def examiner_dir(set_name, name, root=None):
    """Where the exact figures of a run go: next to the answers, never next to the run."""
    return os.path.join(sets.bench_root(root), ".cache", "bench_truth",
                        sets.check_name(set_name, "set"), "scores",
                        sets.check_name(name, "run name"))


def _write(folder, summary, report):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    with open(os.path.join(folder, "report.md"), "w") as handle:
        handle.write(report + "\n")


def score_run(set_name, name, root=None, baseline=None, countries=True, country_of=None,
              log=print, write=True):
    """Score run ``name`` (and optionally compare with ``baseline``).

    Writes the banded summary and report to the run folder and the exact ones to
    ``examiner_dir``; prints the banded report. Returns the exact summary."""
    truth = load_truth(set_name, root)
    if country_of is None and countries:
        cache = os.path.join(sets.bench_root(root), ".cache", "bench_truth", set_name,
                             "country_cache.json")
        country_of = CountryLookup(cache)
    rows, not_run, manifest = score_rows(set_name, name, truth, root, country_of)
    summary = {"run": name, "set": set_name, "images_in_set": len(rows) + len(not_run),
               "not_run": not_run, "headline": aggregate(rows), "rows": rows,
               "commit": manifest.get("commit"), "dirty": manifest.get("dirty"),
               "mixed_commits": manifest.get("mixed_commits"),
               "by_source": by_source(rows, truth)}
    if baseline:
        base_rows, _base_not_run, _ = score_rows(set_name, baseline, truth, root, country_of)
        summary["baseline"] = {"run": baseline, "headline": aggregate(base_rows),
                               "paired": paired(rows, base_rows)}
    public = public_summary(summary)
    public["exact_report"] = os.path.join(examiner_dir(set_name, name, root), "report.md")
    report = render(set_name, name, public, manifest)
    if write:
        _write(examiner_dir(set_name, name, root), summary,
               render(set_name, name, summary, manifest, exact=True))
        _write(sets.run_dir(name, root), public, report)
    log(report)
    return summary
