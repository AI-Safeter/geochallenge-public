"""Where benchmark sets, answers and runs live (all under one repository root).

ROOT is the repository that holds ``runs/`` and ``.cache/`` (``--root``, else
GEOCHAL_BENCH_ROOT, else this checkout). Layout:

- built set ``S``: ``ROOT/.cache/benchsets/S/images/sNN.jpg`` (re-encoded pixels, no
  metadata) and ``ROOT/.cache/benchsets/S/index.json`` (ids only);
- its answers: ``ROOT/.cache/bench_truth/S/truth.json``, examiner only:
  ``{sid: {lat, lon, ...source metadata}}``; read by the scorer only;
- the dev set ``dev``: ``ROOT/runs/bench/sNN.jpg`` with ``ROOT/runs/bench_truth/truth.json``;
- a run ``R``: ``ROOT/runs/benchrun/R/<sid>/`` and the agent's cache
  ``ROOT/.cache/benchcache/R``.

Nothing here opens a truth file: ``truth_path`` only names it.
"""
import json
import os
import re

from .. import util

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
SID_RE = re.compile(r"^s\d{2,4}$")
DEV = "dev"


def bench_root(root=None):
    return os.path.abspath(root or os.environ.get("GEOCHAL_BENCH_ROOT") or util.PROJECT_ROOT)


def check_name(name, what="name"):
    if not isinstance(name, str) or not NAME_RE.match(name) or ".." in name:
        raise ValueError(f"bad {what} {name!r}: letters, digits, '_', '-', '.' only")
    return name


def set_dir(name, root=None):
    return os.path.join(bench_root(root), ".cache", "benchsets", check_name(name, "set"))


def truth_dir(name, root=None):
    if name == DEV:
        return os.path.join(bench_root(root), "runs", "bench_truth")
    return os.path.join(bench_root(root), ".cache", "bench_truth", check_name(name, "set"))


def truth_path(name, root=None):
    return os.path.join(truth_dir(name, root), "truth.json")


def raw_dir(name, root=None):
    return os.path.join(bench_root(root), ".cache", "benchsets_raw", check_name(name, "set"))


def run_dir(name, root=None):
    return os.path.join(bench_root(root), "runs", "benchrun", check_name(name, "run name"))


def run_cache(name, root=None):
    return os.path.join(bench_root(root), ".cache", "benchcache", check_name(name, "run name"))


def load_set(name, root=None):
    """``{sid: image path}`` in the set's own order (a prefix of a built set is balanced)."""
    if name == DEV:
        folder = os.path.join(bench_root(root), "runs", "bench")
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"no dev set at {folder}")
        sids = sorted(entry[:-4] for entry in os.listdir(folder)
                      if entry.endswith(".jpg") and SID_RE.match(entry[:-4]))
        return {sid: os.path.join(folder, sid + ".jpg") for sid in sids}
    folder = set_dir(name, root)
    index = os.path.join(folder, "index.json")
    if not os.path.isfile(index):
        raise FileNotFoundError(f"set {name!r} is not built ({index} missing)")
    with open(index) as handle:
        data = json.load(handle)
    images = {}
    for sid in data.get("ids") or []:
        if not SID_RE.match(str(sid)):
            raise ValueError(f"bad id {sid!r} in {index}")
        images[sid] = os.path.join(folder, "images", sid + ".jpg")
    return images


def select(sids, only=None, limit=None):
    """The ids to run: ``only`` (comma list or iterable) keeps set order; then a prefix."""
    sids = list(sids)
    if only:
        wanted = [part.strip() for part in (only.split(",") if isinstance(only, str) else only)
                  if part and part.strip()]
        unknown = [sid for sid in wanted if sid not in sids]
        if unknown:
            raise ValueError(f"not in the set: {', '.join(unknown)}")
        sids = [sid for sid in sids if sid in set(wanted)]
    if limit is not None:
        sids = sids[:max(0, int(limit))]
    return sids
