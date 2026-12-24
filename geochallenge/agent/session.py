"""Free session mode: an agent session runs the tools itself; the code judges its answer.

A Claude Code (or any) session with shell access explores as it likes: it looks at the
photo, crops, reads tool outputs, and runs the registered geochal tools through

    python -m geochallenge session start IMAGE --out OUT      # the prelude, logged
    python -m geochallenge session run OUT -- TOOL ARGS ...   # one tool, logged
    python -m geochallenge session final OUT --claim '{...}'  # judged -> OUT/final.json

Every logged tool runs with the agent loop's own executor and its full result is kept in
OUT/session/log.jsonl. ``final`` replays the log through the loop's evidence extraction
(``evidence_from``, ``rows_from``, the region table's site-margin check) and applies
``validate_final``: CONFIRMED only from a confirming record of a run on the query image,
coordinates only from tool records. Commands run outside ``session run`` are fine for
looking (crop, look) but are never evidence.
"""
import json
import os
import shlex
import time

from .loop import (PRELUDE_TOOLS, SITES_HINT, Executor, RunFiles, ToolTimeout,
                   _fill_placeholders, _option, _prelude_skip_reason, budget_final,
                   evidence_from, plausible, prelude_item, reverse_geocoder_cached,
                   sites_skip_reason, summarize, text_clues, time_limit, tool_points,
                   validate_final)
from .region import consensus, rows_from
from .registry import by_name, check_command
from ..util import TILE_OVERLAP_MAX, box_share

PRINT_CHARS = 6000
SHORT_FIELD_CHARS = 1500  # a field this long prints after the short ones
LAST_FIELDS = ("postcode_regions", "postcode_regions_note")  # always after all the others
# Claude Code moves a Bash call to the background after ~180 s (a benchmark run, 2026-12-12:
# a brain's scan went there, it could not wait without a shell loop and answered from the
# country point, 56 km off): `session wait` blocks for less than that and repeats.
WAIT_MAX_S = 170.0


def _paths(out):
    folder = os.path.join(out, "session")
    return folder, os.path.join(folder, "state.json"), os.path.join(folder, "log.jsonl")


def _state(out):
    _folder, state_path, _log = _paths(out)
    if not os.path.exists(state_path):
        raise SystemExit(f"no session in {out}: run `session start IMAGE --out {out}` first")
    with open(state_path, encoding="utf-8") as handle:
        return json.load(handle)


def _running_path(out):
    return os.path.join(_paths(out)[0], "running.json")


def _alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError, OverflowError):
        return isinstance(pid, int) and pid > 0
    return True


def _entries(out):
    _folder, _state_path, log_path = _paths(out)
    if not os.path.exists(log_path):
        return []
    with open(log_path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _tool_help(name, usage_only=False):
    """The CLI's own help (or usage line) for one subcommand, else None."""
    import argparse
    from ..cli import build_parser
    for action in build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction) and name in action.choices:
            parser = action.choices[name]
            return parser.format_usage() if usage_only else parser.format_help()
    return None


def run_tool(out, tokens, registry=None, executor=None, tool_timeout=1200, phase="session"):
    """Run one registered tool with the loop's executor; log the full result; return it."""
    from .registry import brain_registry
    state = _state(out)
    image = state["image"]
    command = _fill_placeholders(shlex.join(tokens), image, out)
    try:
        checked, error = check_command(command, registry or brain_registry(vision=True))
    except ValueError as exc:
        checked, error = [], f"cannot parse the command: {exc}"
    if checked and shlex.split(command)[:1] != checked[:1]:
        command = shlex.join(checked)  # launcher prefix dropped, as in the loop
    began = time.time()
    asked_help = any(token in ("--help", "-h") for token in tokens[1:])
    refusal = None if error or asked_help else solved_over(_entries(out), checked)
    if asked_help and _tool_help(tokens[0]):
        result = {"help": _tool_help(tokens[0])}
    elif error and tokens[:1] == ["look"]:
        result = {"error": "`look` belongs to the agent loop; in a session, open the image "
                           "(a crop, a reference) with your own Read tool; for the Street "
                           "View at a point run `streetview --lat LAT --lon LON --out "
                           "OUT/sv1`"}
    elif error:
        result = {"error": error + " (a command outside `session run` may still be run "
                                   "directly to look at something, but it is never evidence)"}
    elif refusal:
        cover = refusal.pop("_cover")
        logged = _entries(out)
        result = refusal
        follow = (_next_line(logged, _box(_option(checked, "--bbox")), image, out)
                  or _next_line(logged, cover, image, out))
        if follow:
            result["next"] = follow
    else:
        marker = _running_path(out)
        with open(marker, "w", encoding="utf-8") as handle:  # what `session wait` waits on
            json.dump({"command": command, "pid": os.getpid(), "began": began}, handle)
        try:
            with time_limit(tool_timeout):
                result = (executor or Executor().run)(checked)
        except ToolTimeout as exc:
            result = {"error": str(exc)}
        except SystemExit:
            name = (checked or tokens or ["TOOL"])[0]
            usage = (_tool_help(name, usage_only=True) or "").strip()
            result = {"error": f"invalid arguments for this command; {usage or 'see --help'}"
                               f" (`{name} --help` for every option)"}
        except Exception as exc:  # a tool failure is an observation for the session
            result = {"error": f"{type(exc).__name__}: {exc}"}
    entries = _entries(out)
    follow = next_tile(entries, checked, result, image, out) if checked else None
    if follow:
        result = {**result, "next": follow}  # a copy: the tool's own object stays as it was
    lines = scan_solve_lines(entries, checked, result, image, out) if checked else []
    if lines:
        result = {**result, "solve_lines": lines}
    folder, _state_path, log_path = _paths(out)
    entry = {"step": len(entries), "phase": phase, "command": command,
             "seconds": round(time.time() - began, 1), "result": result}
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    try:  # removed only once the result is logged
        os.remove(_running_path(out))
    except FileNotFoundError:
        pass
    return entry


def _box(text):
    """S,W,N,E as a comparable tuple, else None."""
    try:
        values = tuple(round(float(part), 4) for part in str(text).split(","))
    except ValueError:
        return None
    return values if len(values) == 4 else None


def _words(entry):
    try:
        return shlex.split(entry.get("command") or "")
    except ValueError:
        return []


SCAN_SOLVE_LINES = 3  # ready solve lines a scan result carries


def _tile_solve(words):
    """A solve of a box's Street View; --landmark/--crest fit a skyline, another search."""
    return words[:1] == ["solve"] and not any(
        word == "--crest" or word == "--landmark" or word.startswith("--landmark=")
        for word in words)


def _searched(entries):
    """(box, bbox text, step, verdict) of every logged solve that finished; a partial one
    (a matcher error) left views unscored, so its box may be solved again."""
    found = []
    for entry in entries:
        words, result = _words(entry), entry.get("result")
        if not _tile_solve(words) or not isinstance(result, dict) or not result.get("verdict") \
                or result.get("partial"):
            continue
        text = _option(words, "--bbox")
        if _box(text):
            found.append((_box(text), text, entry.get("step"), result["verdict"]))
    return found


def _inside(box, boxes):
    """True when ``box`` lies mostly (TILE_OVERLAP_MAX or more) inside one of ``boxes``."""
    return any(box_share(box, other) >= TILE_OVERLAP_MAX for other in boxes)


def solved_over(entries, words):
    """A refusal for a solve whose box lies mostly inside a box already solved, else None.
    A user session (2026-12-17) solved a box 88 % inside its first NONE: ten minutes for the
    same views. ``_cover`` (popped by the caller) is the covering box."""
    if not _tile_solve(words) or _box(_option(words, "--bbox")) is None:
        return None
    box = _box(_option(words, "--bbox"))
    share, cover = max(((box_share(box, other[0]), other) for other in _searched(entries)),
                       default=(0.0, None), key=lambda pair: pair[0])
    if share < TILE_OVERLAP_MAX:
        return None
    _cover_box, text, step, verdict = cover
    return {"error": f"not run: {share:.0%} of this box lies inside {text}, solved at step "
                     f"{step} ({verdict}), so it would score mostly the same views. Solve a "
                     "box less than half inside it (shift it 0.07 deg or more), take the "
                     "next line, or try another tool.",
            "_cover": cover[0]}


def scan_solve_lines(entries, words, result, image, out):
    """Ready solve lines for a scan's best tiles not yet solved (the scan's own boxes, so
    nothing is retyped), best first, at most SCAN_SOLVE_LINES; [] for other commands."""
    if words[:1] != ["scan"] or not isinstance(result, dict):
        return []
    taken = [found[0] for found in _searched(entries)]  # solved, then listed here
    lines = []
    for tile in result.get("tiles") or []:
        box = _box(tile.get("bbox")) if isinstance(tile, dict) else None
        if box is None or tile.get("top") is None or _inside(box, taken):
            continue
        taken.append(box)  # a worse tile mostly inside this one is skipped
        lines.append(shlex.join(["solve", image, "--bbox", tile["bbox"], "--out",
                                 os.path.join(out, f"solve_{box[0]}_{box[1]}")]))
        if len(lines) == SCAN_SOLVE_LINES:
            break
    return lines


def next_tile(entries, words, result, image, out):
    """The ready solve line for the best tile not yet solved of the latest scan that proposed
    a NONE's box, else None. A pilot session (2026-12-13) read "solve the scan's next tile"
    as its first cell scan's second tile, 570 km off; the place was its ring's third tile."""
    if words[:1] != ["solve"] or not isinstance(result, dict) or result.get("verdict") != "NONE":
        return None
    return _next_line(entries, _box(_option(words, "--bbox")), image, out)


def _next_line(entries, box, image, out):
    """The ready solve line for the best tile, not mostly inside ``box`` or a solved box, of
    the latest scan that proposed ``box``; else None."""
    if box is None:
        return None
    solved = [box] + [found[0] for found in _searched(entries)]
    for entry in reversed(entries):
        if _words(entry)[:1] != ["scan"] or not isinstance(entry.get("result"), dict):
            continue
        tiles = [tile for tile in entry["result"].get("tiles") or [] if isinstance(tile, dict)
                 and tile.get("top") is not None and _box(tile.get("bbox"))]
        if box not in {_box(tile["bbox"]) for tile in tiles}:
            continue
        for tile in tiles:
            south, west = _box(tile["bbox"])[:2]
            if not _inside(_box(tile["bbox"]), solved):
                return shlex.join(["solve", image, "--bbox", tile["bbox"], "--out",
                                   os.path.join(out, f"solve_{south}_{west}")])
        return None
    return None


def wait(out, max_seconds=WAIT_MAX_S, poll=2.0, sleep=time.sleep, clock=time.time):
    """Block until the running session tool has logged its result, at most max_seconds.

    status done: the tool finished, its logged step is returned; running: still going,
    call again; lost: its process ended without logging (stopped or killed); idle: nothing
    was running, the last logged step is returned."""
    _state(out)
    path, started, seen = _running_path(out), clock(), None
    while True:
        try:
            with open(path, encoding="utf-8") as handle:
                running = json.load(handle)
        except FileNotFoundError:
            break
        except ValueError:  # half written: look again
            sleep(poll)
            continue
        seen = running
        if not _alive(running.get("pid")):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            return {"status": "lost", "command": running.get("command"),
                    "note": "the tool's process ended without logging a result (stopped or "
                            "killed): run it again with `session run`"}
        if clock() - started >= max_seconds:
            return {"status": "running", "command": running.get("command"),
                    "elapsed_s": round(clock() - float(running.get("began") or clock())),
                    "note": f"still running: run `session wait {out}` again"}
        sleep(poll)
    entries = [entry for entry in _entries(out) if entry.get("phase") != "prelude"]
    if not entries:
        return {"status": "idle", "note": "no session tool has run yet"}
    entry = entries[-1]
    return {"status": "done" if seen else "idle", "step": entry["step"],
            "command": entry["command"], "seconds": entry["seconds"], "result": entry["result"]}


def replay(image, out, entries):
    """Evidence and region rows from logged tool runs, the way the agent loop builds them."""
    files = RunFiles(image, out)
    evidence, rows, rejected = [], [], []
    for entry in entries:
        command, result = entry["command"], entry["result"]
        failed = isinstance(result, dict) and set(result) == {"error"}
        try:
            if not failed:
                files.observe(shlex.split(command), result)
        except Exception:
            pass
        try:
            rows.extend(rows_from(command, result))
        except Exception:
            pass
        try:
            found = evidence_from(command, result, files=files, prior=evidence)
        except Exception:
            found = []
        table = consensus(rows)["table"] if found else []
        found, dropped = plausible(found, table)  # the loop's plausibility check
        rejected.extend({"step": entry["step"], **rejection} for rejection in dropped)
        for item in found:
            evidence.append({"step": entry["step"], **item})
    return evidence, rows, rejected


def _upright_note(image, out):
    """Copy the upright view StreetCLIP chose into the run folder; a line for start.txt."""
    import shutil
    from ..util import upright_path
    seen = upright_path(image)
    if seen == image:
        return "[orientation] StreetCLIP judged the photo turned, but no upright copy exists"
    copy = os.path.join(out, "query_upright.jpg")
    shutil.copyfile(seen, copy)
    return (f"[orientation] the photo is stored turned; every tool after `country` reads "
            f"it upright. Look at {copy} (this upright view) rather than the original.")


def start(image, out, prelude=PRELUDE_TOOLS, executor=None, log=None):
    """Create the session and run the prelude tools through the log."""
    from .registry import brain_registry
    folder, state_path, log_path = _paths(out)
    os.makedirs(folder, exist_ok=True)
    if os.path.exists(log_path):
        raise SystemExit(f"{out} already holds a session log: use a new --out")
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump({"image": image, "out": out, "started": time.time()}, handle)
    registry = brain_registry(vision=True)
    lines = []
    results = {}
    for item in prelude:
        name, auto = prelude_item(item)
        reason = _prelude_skip_reason(name)
        tool = by_name(name, registry)
        if reason or tool is None:
            lines.append(f"[skipped] {name}: {reason or 'not registered'}")
            continue
        if auto and name == "sites":
            reason = sites_skip_reason(results, out=out)
            if reason:
                lines.append(f"[skipped] {name}: {reason}\n  hint: {SITES_HINT}")
                continue
        entry = run_tool(out, shlex.split(tool.render(image, out)), registry=registry,
                         executor=executor, phase="prelude")
        results[name] = entry["result"]
        lines.append(f"$ {entry['command']}   ({entry['seconds']} s)\n"
                     f"{summarize(_shown(entry['result']), 2500)}")
        if name == "country" and (entry["result"] or {}).get("orientation"):
            lines.append(_upright_note(image, out))
        if log:
            log(f"[prelude] {entry['command']} ({entry['seconds']} s)")
    return "\n\n".join(lines)


def _shown(result):
    """What a session reads: the tool's own text when it has one, else the object, its
    long fields last when it would not fit the print: a benchmark run (2026-12-12), solve's verdict,
    top and gate checks came after 140 KB of rows, past the cut; the session saw only
    "partial" and filed the country point, 56 km off, with the solve's top 0.26 km off."""
    if not isinstance(result, dict):
        return result
    if "result" in result and isinstance(result.get("text"), str):  # the executor's envelope
        return result["text"]
    sizes = {key: len(json.dumps(value, ensure_ascii=False, default=str))
             for key, value in result.items()}
    # an addition at the end of an answer stays there, and makes none long that was not
    last = {key: result[key] for key in LAST_FIELDS if key in result}
    if sum(size for key, size in sizes.items() if key not in last) <= PRINT_CHARS:
        return result
    kept = {key: value for key, value in result.items() if key not in last}
    return {**{key: value for key, value in kept.items() if sizes[key] < SHORT_FIELD_CHARS},
            **{key: value for key, value in kept.items() if sizes[key] >= SHORT_FIELD_CHARS},
            **last}


def shown_text(result, rest):
    """The start of a tool's result as a model reads it; ``rest`` says where the rest is."""
    shown = _shown(result)
    text = shown if isinstance(shown, str) else json.dumps(shown, ensure_ascii=False, default=str)
    if len(text) > PRINT_CHARS:
        text = text[:PRINT_CHARS] + f"\n... ({len(text)} chars; {rest})"
    return text


def final(out, claim, reverse_geocoder=reverse_geocoder_cached):
    """Judge the session's claim against the replayed evidence; write OUT/final.json."""
    state = _state(out)
    entries = _entries(out)
    evidence, rows, rejected = replay(state["image"], out, entries)
    region = consensus(rows) if rows else None
    hypotheses = (claim.get("hypotheses") or []) if isinstance(claim, dict) else []
    if isinstance(claim, dict) and claim:
        points, point_tools = [], {}
        for entry in entries:
            try:
                tokens = shlex.split(entry.get("command") or "")
            except ValueError:
                continue
            tool_points(entry.get("result"), points, tokens, point_tools)
        result = validate_final(claim, evidence, hypotheses,
                                reverse_geocoder=reverse_geocoder, region=region,
                                points=points, point_tools=point_tools)
    else:  # no usable claim: the best record speaks, as when a budget runs out
        result = budget_final(evidence, hypotheses, region)
    clues = []
    for entry in entries:
        try:
            clues.extend(text_clues(entry["command"], entry["result"]))
        except Exception:
            pass
    result.update({"mode": "session", "image": state["image"], "out": out,
                   "steps": len(entries), "seconds": round(time.time() - state["started"], 1),
                   "claimed_verdict": (claim or {}).get("verdict") if isinstance(claim, dict)
                   else None,
                   "evidence": evidence, "evidence_rejected": rejected,
                   "region": region, "text_clues": clues[:20]})
    path = os.path.join(out, "final.json")
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1, default=str)
    os.replace(path + ".tmp", path)
    return result


def cmd_session(args):
    """CLI: session start|run|wait|final (see the module docstring)."""
    import sys
    log = (lambda line: print(line, file=sys.stderr, flush=True))
    rest = list(args.rest or [])
    for flag in ("--out", "--claim", "--prelude", "--max-wait"):  # after the target: in rest
        if args.action != "run" and flag in rest[:-1]:
            index = rest.index(flag)
            value = rest[index + 1]
            setattr(args, flag[2:].replace("-", "_"),
                    float(value) if flag == "--max-wait" else value)
            del rest[index:index + 2]
    if args.action == "start":
        if not args.target or not args.out:
            raise SystemExit("usage: session start IMAGE --out OUT")
        prelude = tuple(part.strip() for part in (args.prelude or "").split(",")
                        if part.strip())
        text = start(args.target, args.out, prelude=prelude, log=log)
        return {"session": args.out, "image": args.target}, (
            f"session started in {args.out}; prelude results:\n\n{text}\n\nRun tools with "
            f"`session run {args.out} -- TOOL ARGS` and finish with "
            f"`session final {args.out} --claim '{{...}}'`. A slow tool (scan, solve) may be "
            f"moved to the background by your shell after a few minutes: then run "
            f"`session wait {args.out}` (it returns within 3 minutes) until it prints the "
            "result. A view from a rooftop, terrace, rampart or viewpoint has no Street View "
            "car behind it, so solve and scan rarely find it: before you answer, run "
            f"`photospheres IMAGE --lat LAT --lon LON --out {args.out}/ps` (~2-5 min) at the "
            "two or three places the results name where the camera most likely stood "
            "(geocode-name each first).")
    out = args.target
    if args.action == "run":
        tokens = list(args.rest or [])
        if tokens[:1] == ["--"]:
            tokens = tokens[1:]
        if not tokens:
            raise SystemExit("usage: session run OUT -- TOOL ARGS ...")
        entry = run_tool(out, tokens, tool_timeout=args.tool_timeout)
        text = shown_text(entry["result"], f"the full result is step {entry['step']} of "
                                           + os.path.join(out, "session", "log.jsonl"))
        return {"step": entry["step"], "command": entry["command"],
                "seconds": entry["seconds"]}, f"[step {entry['step']}] {entry['command']} " \
                                              f"({entry['seconds']} s)\n{text}"
    if args.action == "wait":
        status = wait(out, max_seconds=args.max_wait)
        shown = {**status, "result": _shown(status["result"])} if "result" in status else status
        text = shown_text(json.dumps(shown, ensure_ascii=False, default=str),
                          f"the full result is step {status.get('step')} of "
                          + os.path.join(out, "session", "log.jsonl"))
        return {key: status.get(key) for key in ("status", "step", "command")}, text
    if args.action == "final":
        try:
            claim = json.loads(args.claim or "{}")
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--claim is not JSON: {exc}")
        result = final(out, claim)
        return {key: result.get(key) for key in ("verdict", "location", "missing",
                                                 "claimed_verdict", "steps")}, None
    raise SystemExit(f"unknown session action {args.action}")
