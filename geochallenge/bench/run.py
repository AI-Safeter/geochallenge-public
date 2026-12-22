"""Run the agent over a benchmark set, one image at a time, resumably.

Per image ``ROOT/runs/benchrun/RUN/<sid>/``: ``query_<sha256[:16]>.jpg`` (a copy of the
set image, named by its content so a tool's default output folder, keyed on the file name,
never mixes two images), ``agent/`` (the agent's --out: trace.jsonl, final.json,
REPORT.md), ``final.json`` (the agent's stdout), ``agent.log`` (its stderr) and
``timing.txt``. The agent's cache is ``ROOT/.cache/benchcache/RUN``, shared by the images
of one run; its ``overpass`` folder links to ``ROOT/.cache/overpass`` so server marks,
back-offs and daily counts stay per machine. ``manifest.json`` records the code (commit,
dirty flag), the arguments and every session's start and end.

The runner never reads answers and passes nothing about them to the agent. An image is
done when its final.json holds a verdict and the brain did not fail; a rerun skips done
images and moves an unfinished attempt aside. An outer timeout (max-seconds + 300 by
default) kills the agent's whole process group and records a NONE with ``timeout``. A
quota-like brain failure, or two brain failures in a row, stops the run (exit 75); a run
that ends with a selected image not done exits 1. Preflight refuses an opencode brain
while an OpenCode quota error is fresh, and --agent-args must spell agent options in full.
"""
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from .. import util
from . import sets

MAX_SECONDS = 1500
MAX_STEPS = 12
OUTER_GRACE = 300
QUOTA_HOURS = 15.0  # OpenCode's log gives no retryAfter; a free-quota reset took ~14.6 h
EXIT_STOPPED = 75  # EX_TEMPFAIL: the brain failed; resume later
EXIT_REFUSED = 2
EXIT_INCOMPLETE = 1  # the session ended with selected images not done (crash, brain failure)
QUOTA_MARKS = ("free usage limit", "freeusagelimit", "rate-limited", "rate limit",
               "rate_limit", "usage limit", "quota", '"status":429')
OPENCODE_LOG = os.path.join(os.path.expanduser("~"), ".local", "share", "opencode", "log",
                            "opencode.log")
QUOTA_MARKER = "opencode_quota.json"
HARNESS_OPTIONS = ("--out", "--max-seconds", "--max-steps")
VERDICTS = ("CONFIRMED", "LEAD", "NONE")
QUERY_RE = re.compile(r"^query(?:_[0-9a-f]{8,64})?\.jpg$")
# helper environments the agent looks for under its own checkout's .cache
HELPER_VENVS = {"venv_ocr": "the ocr prelude tool", "venv_geo": "the terrain tools"}
SHARED_CACHE = ("overpass",)  # per-machine state: server marks, back-offs, daily counts


def _iso(epoch=None):
    return datetime.datetime.fromtimestamp(epoch if epoch is not None else time.time()) \
        .isoformat(timespec="seconds")


def _option(tokens, name):
    """Value of ``--name V`` or ``--name=V`` in a token list (the last one wins)."""
    value = None
    for i, token in enumerate(tokens):
        if token == name and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif token.startswith(name + "="):
            value = token.split("=", 1)[1]
    return value


def agent_options():
    """The long option strings of the agent subcommand, from its own parser."""
    import argparse
    from .. import cli
    for action in cli.build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            agent = action.choices["agent"]
            return {option for item in agent._actions for option in item.option_strings
                    if option.startswith("--")}
    raise RuntimeError("the geochallenge CLI has no agent subcommand")


def agent_tokens(agent_args):
    """The --agent-args tokens, checked: full option names only (argparse would expand an
    abbreviation such as ``--max-st`` past the guards below), no harness option, no answers.
    """
    tokens = shlex.split(agent_args or "")
    if any("truth" in token.lower() for token in tokens):
        raise ValueError("--agent-args must not mention answers ('truth')")
    options = agent_options()
    for token in tokens:
        if token == "--":
            raise ValueError("--agent-args: a bare '--' would turn the options after it "
                             "into extra images")
        if not token.startswith("--"):
            continue
        name = token.split("=", 1)[0]
        if name not in options:
            matches = sorted(option for option in options if option.startswith(name))
            raise ValueError(f"--agent-args: {name} is not an agent option"
                             + (f" (an abbreviation of {', '.join(matches)}?)" if matches
                                else "") + ": write agent options in full")
    for name in HARNESS_OPTIONS:
        if _option(tokens, name) is not None or name in tokens:
            raise ValueError(f"{name} is set by the harness: leave it out of --agent-args")
    return tokens


def brain_kind(llm=None, agent_args=""):
    """The brain the agent will use: opencode unless --llm says otherwise (anywhere)."""
    inner = _option(agent_tokens(agent_args), "--llm")
    if llm and inner and llm != inner:
        raise ValueError(f"--llm {llm} and --agent-args --llm {inner} disagree")
    kind = llm or inner or "opencode"
    return kind.split(":", 1)[0]


def first_look(brain, agent_args=""):
    """The model of the run's first look (estimate.py), or None: part of what a run measures."""
    from ..cli import look_model
    tokens = agent_tokens(agent_args)
    return None if "--text-only" in tokens else look_model(_option(tokens, "--look"), brain)


def parse_final_text(text):
    """The agent's final answer from its stdout: the whole text, else the last JSON line."""
    text = (text or "").strip()
    if not text:
        return None
    candidates = [text] + [line for line in reversed(text.splitlines())
                           if line.strip().startswith("{")]
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def read_json(path):
    try:
        with open(path) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def llm_failure(final):
    """Why the brain failed this image (text), or None."""
    if not isinstance(final, dict):
        return None
    if final.get("invalid"):
        return str(final["invalid"])
    thought = str(final.get("thought") or "")
    if thought.startswith("LLM failed"):
        return thought
    lost = str(final.get("no_look") or "")  # the brain went on without it: another test
    return lost if lost.startswith(("out of quota", "LLM failed")) else None


def is_quota(text):
    text = str(text or "").lower()
    return any(mark in text for mark in QUOTA_MARKS)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def query_name(image):
    """The query's file name in a run folder: named by content, never ``query.jpg``.

    ``sites IMAGE`` without --out kept its Yandex page under the file name alone until
    2026-12-22, and one name for every query handed the first image's page to every later
    one, across runs too.
    """
    return f"query_{file_sha256(image)[:16]}.jpg"


def query_files(folder):
    """Query copies in an image folder (``query.jpg`` of older runs included)."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return sorted(name for name in names if QUERY_RE.match(name))


def image_state(folder):
    """done (a verdict, the brain did not fail), failed (brain failure) or todo."""
    final = read_json(os.path.join(folder, "final.json"))
    if not final or final.get("verdict") not in VERDICTS:
        return "todo"
    return "failed" if llm_failure(final) else "done"


# --- OpenCode quota ---------------------------------------------------------------------

def last_opencode_quota(path=OPENCODE_LOG, tail=8 << 20):
    """Epoch of the latest free-usage-limit error in OpenCode's log (UTC stamps), or None."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - tail))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return None
    latest = None
    for line in text.splitlines():
        if "free usage limit" not in line.lower() and "freeusagelimit" not in line.lower():
            continue
        match = re.search(r"timestamp=(\d{4}-\d\d-\d\dT[\d:.]+)Z", line)
        if not match:
            continue
        try:
            stamp = datetime.datetime.fromisoformat(match.group(1)).replace(
                tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
        latest = stamp if latest is None else max(latest, stamp)
    return latest


def quota_marker_path(root=None):
    return os.path.join(sets.bench_root(root), ".cache", "benchcache", QUOTA_MARKER)


def write_quota_marker(root, run, sid, detail, now=None):
    path = quota_marker_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump({"at": now or time.time(), "run": run, "sid": sid,
                   "detail": str(detail)[:400]}, handle, indent=1)


def quota_status(root=None, hours=QUOTA_HOURS, now=None, log_path=OPENCODE_LOG):
    """(fresh, text): the latest OpenCode quota error known and whether it is fresh."""
    now = now or time.time()
    seen = []
    marker = read_json(quota_marker_path(root))
    if marker and isinstance(marker.get("at"), (int, float)):
        seen.append((marker["at"], f"benchmark run {marker.get('run')} {marker.get('sid')}"))
    logged = last_opencode_quota(log_path) if log_path else None
    if logged:
        seen.append((logged, "OpenCode log"))
    if not seen:
        return False, "no OpenCode quota error on record"
    at, where = max(seen)
    age = (now - at) / 3600.0
    fresh = age < hours
    text = (f"last OpenCode quota error {_iso(at)} ({where}), {age:.1f} h ago; "
            + (f"fresh until {_iso(at + hours * 3600)} (window {hours:g} h)" if fresh
               else f"older than the {hours:g} h window"))
    return fresh, text


# --- code state, environment, command ---------------------------------------------------

def code_state(path=util.PROJECT_ROOT):
    """(commit sha, dirty) of the checkout that runs the agent."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True,
                                  timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    sha = git("rev-parse", "HEAD") or None
    # a tracked change anywhere, or a new file inside the package the agent imports
    dirty = (bool(git("status", "--porcelain", "--untracked-files=no")
                  or git("status", "--porcelain", "--", "geochallenge"))
             if sha else None)
    return sha, dirty


def child_env(cache, base=None):
    """The agent's environment: capped threads, the run's cache, this checkout first.

    Variables whose value names answer files are dropped.
    """
    env = util.thread_env(base)
    for key in [key for key, value in env.items()
                if "bench_truth" in value or "truth.json" in value]:
        env.pop(key)
    env["GEOCHALLENGE_CACHE"] = cache
    path = [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
    env["PYTHONPATH"] = os.pathsep.join([util.PROJECT_ROOT]
                                        + [part for part in path if part != util.PROJECT_ROOT])
    return env


def missing_helpers(cache_root=None):
    """Helper environments absent from the agent checkout's .cache (it runs from there, so
    a worktree without them skips OCR and the terrain tools silently)."""
    cache_root = cache_root or util.CACHE_ROOT
    return [name for name in HELPER_VENVS
            if not os.path.exists(os.path.join(cache_root, name, "bin", "python"))]


def share_machine_state(cache, root=None):
    """Link the run cache's per-machine folders (``overpass``) to ``ROOT/.cache``.

    A run cache of its own would start with no 7-day "banned" marks, back-offs or daily
    query counts. An existing real folder (an older run) is left alone. Returns warnings.
    """
    notes = []
    for name in SHARED_CACHE:
        shared = os.path.join(sets.bench_root(root), ".cache", name)
        mine = os.path.join(cache, name)
        if os.path.islink(mine):
            continue
        if os.path.exists(mine):
            notes.append(f"{mine} is a folder of its own (an older run): the machine's "
                         f"{name} state is not shared with it")
            continue
        try:
            os.makedirs(shared, exist_ok=True)
            os.makedirs(cache, exist_ok=True)
            os.symlink(shared, mine, target_is_directory=True)
        except OSError as exc:
            notes.append(f"cannot link {mine} to {shared} ({exc}): {name} state starts "
                         "empty in this run")
    return notes


def agent_command(query, out, max_seconds, max_steps, llm=None, model=None, agent_args="",
                  base=None):
    command = list(base or [sys.executable, "-m", "geochallenge", "agent"])
    command += [query, "--out", out, "--max-seconds", f"{max_seconds:g}",
                "--max-steps", str(int(max_steps))]
    if llm:
        command += ["--llm", llm]
    if model:
        command += ["--model", model]
    return command + agent_tokens(agent_args)


# --- one image --------------------------------------------------------------------------

ATTEMPT_FILES = ("agent", "final.json", "final.json.part", "agent.log", "timing.txt")


def _set_aside(folder):
    """Move an unfinished attempt into ``attempt-N/`` (kept for debugging, never scored)."""
    present = [name for name in ATTEMPT_FILES if os.path.exists(os.path.join(folder, name))]
    present += query_files(folder)
    if not present:
        return None
    k = 1
    while os.path.exists(os.path.join(folder, f"attempt-{k}")):
        k += 1
    target = os.path.join(folder, f"attempt-{k}")
    os.makedirs(target)
    for name in present:
        shutil.move(os.path.join(folder, name), os.path.join(target, name))
    return target


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False  # nobody left in the group


def _kill_group(proc, grace=10):
    """End the agent's whole session: SIGTERM, then SIGKILL for whatever is left.

    Also run after a normal exit, so a stray worker never holds the GPU for the next image.
    """
    if _signal_group(proc.pid, signal.SIGTERM):
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        deadline = time.time() + grace
        while time.time() < deadline and _signal_group(proc.pid, 0):
            time.sleep(0.2)
        _signal_group(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass


def run_one(sid, image, folder, command_for, env, outer_timeout, commit, dirty, log=print):
    """Run the agent on one image; returns the final answer written to final.json."""
    os.makedirs(folder, exist_ok=True)
    _set_aside(folder)
    query = os.path.join(folder, query_name(image))
    shutil.copyfile(image, query)
    out = os.path.join(folder, "agent")
    command = command_for(query, out)
    timing = os.path.join(folder, "timing.txt")
    with open(timing, "w") as handle:
        handle.write(f"START {_iso()} commit {(commit or 'unknown')[:12]} "
                     f"dirty={int(bool(dirty))}\n")
    part = os.path.join(folder, "final.json.part")
    began, timed_out, code = time.time(), False, None
    with open(part, "w") as stdout, open(os.path.join(folder, "agent.log"), "w") as stderr:
        proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
                                cwd=util.PROJECT_ROOT, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=outer_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        except BaseException:  # Ctrl-C: the agent's workers, browsers and brain go too
            _kill_group(proc)
            raise
        _kill_group(proc, grace=10 if timed_out else 3)
        if timed_out:
            code = proc.returncode
    wall = round(time.time() - began, 1)
    with open(part) as handle:
        final = parse_final_text(handle.read())
    if not final or final.get("verdict") not in VERDICTS:
        final = read_json(os.path.join(out, "final.json")) or final
    if timed_out:
        final = {"verdict": "NONE", "location": {}, "timeout": True,
                 "error": f"agent killed by the outer timeout after {wall:g} s",
                 "seconds": wall}
    elif not final or final.get("verdict") not in VERDICTS:
        final = {"verdict": None, "error": (final or {}).get("error")
                 or f"agent exited {code} without a final answer", "exit_code": code}
    with open(os.path.join(folder, "final.json"), "w") as handle:
        json.dump(final, handle, indent=2, default=str)
    os.remove(part)
    with open(timing, "a") as handle:
        handle.write(f"END {_iso()} EXIT={code} WALL_SECONDS={wall:g} "
                     f"TIMEOUT={int(timed_out)}\n")
    log(f"[bench] {sid}: {final.get('verdict')} in {wall:g} s"
        + (" (outer timeout)" if timed_out else "")
        + (f" brain failure: {llm_failure(final)[:160]}" if llm_failure(final) else "")
        + (f" error: {str(final.get('error'))[:160]}" if final.get("verdict") is None else ""))
    return final


# --- the run ----------------------------------------------------------------------------

def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=1, default=str)
    os.replace(tmp, path)


def _plan(set_name, total, sids, states, folder, cache, brain, llm, model, look, max_seconds,
          max_steps, outer_timeout, commit, dirty, example, warnings):
    todo = [sid for sid in sids if states[sid] != "done"]
    lines = [
        "bench run plan",
        f"  set        {set_name}: {total} images, {len(sids)} selected, "
        f"{len(sids) - len(todo)} done, {len(todo)} to run",
        f"  run dir    {folder}",
        f"  cache      {cache} (GEOCHALLENGE_CACHE, shared within the run; its overpass/ "
        f"links to the machine's)",
        f"  brain      {brain}" + (f" ({llm})" if llm and llm != brain else "")
        + (f", model {model}" if model else "") + f", first look {look or 'none'}",
        f"  budget     --max-seconds {max_seconds:g} --max-steps {max_steps} (prelude tools "
        f"count as steps); outer timeout {outer_timeout:g} s; worst case "
        f"{len(todo) * outer_timeout / 3600:.1f} h",
        f"  code       {(commit or 'unknown')[:12]}" + (" (DIRTY)" if dirty else " (clean)"),
        f"  command    {shlex.join(example)}",
    ]
    if todo:
        lines.append(f"  to run     {', '.join(todo[:12])}" + (" ..." if len(todo) > 12 else ""))
    lines += [f"  WARNING    {warning}" for warning in warnings]
    return "\n".join(lines)


def run_bench(set_name, name, root=None, limit=None, only=None, agent_args="",
              max_seconds=MAX_SECONDS, max_steps=MAX_STEPS, llm=None, model=None,
              outer_timeout=None, dry_run=False, ignore_quota=False, quota_hours=QUOTA_HOURS,
              agent_base=None, opencode_log=OPENCODE_LOG, log=print):
    """Run the agent on the selected images of a set; returns the exit status."""
    images = sets.load_set(set_name, root)
    sids = sets.select(images, only=only, limit=limit)
    folder, cache = sets.run_dir(name, root), sets.run_cache(name, root)
    brain = brain_kind(llm, agent_args)
    look = first_look(brain, agent_args)
    outer_timeout = float(outer_timeout or max_seconds + OUTER_GRACE)
    commit, dirty = code_state()
    states = {sid: image_state(os.path.join(folder, sid)) for sid in sids}

    def command_for(query, out):
        return agent_command(query, out, max_seconds, max_steps, llm, model, agent_args,
                             base=agent_base)
    example = command_for(os.path.join(folder, "<sid>", "query_<sha256>.jpg"),
                          os.path.join(folder, "<sid>", "agent"))
    warnings = []
    if dirty:
        warnings.append("uncommitted changes in the agent's checkout: the manifest marks "
                        "this run dirty")
    helpers = missing_helpers()
    if helpers:
        warnings.append(f"the agent runs from {util.PROJECT_ROOT}, whose .cache lacks "
                        + ", ".join(f"{name} ({HELPER_VENVS[name]})" for name in helpers)
                        + ": those tools are skipped or fail in every image")
    manifest_path = os.path.join(folder, "manifest.json")
    manifest = read_json(manifest_path) or {}
    if manifest.get("set") not in (None, set_name):
        raise ValueError(f"run {name!r} belongs to set {manifest['set']!r}")
    previous = [session.get("commit") for session in manifest.get("sessions", [])]
    if any(sha and sha != commit for sha in previous):
        warnings.append("earlier sessions of this run used another commit: mixed code")
    if brain == "opencode":
        base = sets.bench_root(root)
        present = [path for path in (sets.truth_dir(sets.DEV, root),
                                     os.path.join(base, ".cache", "bench_truth"),
                                     os.path.join(base, ".cache", "benchsets_raw"))
                   if os.path.exists(path)]
        runs = os.path.dirname(folder)
        scored = [entry for entry in (os.listdir(runs) if os.path.isdir(runs) else [])
                  if os.path.exists(os.path.join(runs, entry, "summary.json"))]
        if scored:
            present.append(f"{len(scored)} scored run(s) under {runs}")
        if present:
            warnings.append("OpenCode's file tools cannot be disabled and answers, raw "
                            "downloads or scored runs exist inside the repository "
                            f"({', '.join(present)}): a reply with tools_used makes that "
                            "image invalid")
    log(_plan(set_name, len(images), sids, states, folder, cache, brain, llm, model, look,
              max_seconds, max_steps, outer_timeout, commit, dirty, example, warnings))
    if brain == "opencode":
        fresh, text = quota_status(root, quota_hours, log_path=opencode_log)
        log(f"  quota      {text}")
        if fresh and not ignore_quota:
            log("[bench] refused: the opencode brain would fail on its quota; use "
                "--llm claude, wait, or pass --ignore-quota")
            return EXIT_REFUSED
    if dry_run:
        return 0
    os.makedirs(folder, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    for note in share_machine_state(cache, root):
        log(f"  WARNING    {note}")
    session = {"started": _iso(), "ended": None, "commit": commit, "dirty": dirty,
               "brain": brain, "first_look": look, "status": "running",
               "missing_helpers": helpers,
               "args": {"set": set_name, "limit": limit, "only": only,
                        "agent_args": agent_args, "max_seconds": max_seconds,
                        "max_steps": max_steps, "llm": llm, "model": model,
                        "outer_timeout": outer_timeout},
               "agent_command": example, "images_run": []}
    manifest.setdefault("run", name)
    manifest.setdefault("set", set_name)
    manifest.setdefault("created", session["started"])
    manifest.setdefault("sessions", []).append(session)
    manifest.setdefault("images", {})
    manifest.update(commit=commit, dirty=dirty,
                    mixed_commits=len({sha for sha in previous + [commit] if sha}) > 1)
    _write_json(manifest_path, manifest)
    env = child_env(cache)
    status, failures = 0, 0
    try:
        for sid in sids:
            if states[sid] == "done":
                continue
            final = run_one(sid, images[sid], os.path.join(folder, sid), command_for, env,
                            outer_timeout, commit, dirty, log=log)
            failure = llm_failure(final)
            manifest["images"][sid] = {"state": image_state(os.path.join(folder, sid)),
                                       "verdict": final.get("verdict"),
                                       "timeout": bool(final.get("timeout")),
                                       "commit": commit, "finished": _iso()}
            session["images_run"].append(sid)
            _write_json(manifest_path, manifest)
            failures = failures + 1 if failure else 0
            if failure and is_quota(failure) and brain == "opencode":
                write_quota_marker(root, name, sid, failure)
            if failure and (is_quota(failure) or failures >= 2):
                session["status"] = (f"stopped after {sid}: brain failure "
                                     f"({'quota' if is_quota(failure) else 'twice in a row'})")
                log(f"[bench] {session['status']}; rerun the same command to resume")
                status = EXIT_STOPPED
                break
        else:
            left = [sid for sid in sids if image_state(os.path.join(folder, sid)) != "done"]
            if left:
                session["status"] = (f"incomplete: {len(left)} of {len(sids)} selected "
                                     f"images not done ({', '.join(left[:12])}"
                                     + (" ..." if len(left) > 12 else "")
                                     + "): no verdict or a brain failure; rerun to retry")
                status = EXIT_INCOMPLETE
            else:
                session["status"] = "complete"
    except KeyboardInterrupt:
        session["status"] = "interrupted"
        status = 130
        raise
    finally:
        session["ended"] = _iso()
        _write_json(manifest_path, manifest)
        done = sum(image_state(os.path.join(folder, sid)) == "done" for sid in sids)
        log(f"[bench] {session['status']}: {done}/{len(sids)} selected images done; "
            f"manifest {manifest_path}")
    return status
