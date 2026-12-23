#!/usr/bin/env bash
# geochallenge setup: rebuild the environments the code expects under .cache/ and (optionally)
# fetch model weights. Run inside Linux or WSL from the project root:
#   bash setup.sh                 # main env + tests (no GPU needed, ~6 GB download for torch)
#   bash setup.sh --all           # all four environments
#   bash setup.sh --all --models  # also pre-download model weights (~12 GB)
#   bash setup.sh --lens-uc       # WSL only: Google Lens in your installed Windows Chrome,
#                                 # no API key and no person needed (undetected-chromedriver)
#   bash setup.sh --lens-chrome   # WSL only: the same Chrome for a person to solve a captcha
#   GEOCHAL_VENV_HOME=~/geochallenge-venvs bash setup.sh --all
#                                 # WSL, checkout on a Windows drive (/mnt/c, /mnt/d): the venvs go
#                                 # on the Linux disk, linked from .cache (model loads ~10x faster)
# Everything else is written inside this folder. Nothing is trained. Re-running skips finished steps.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
# Pick the first interpreter that can build a venv (Debian/Ubuntu python3 lacks ensurepip
# unless python3-venv is installed). The server used 3.10; 3.11 and 3.12 also work.
PY=""
for cand in ${PYTHON:-} python3.10 python3.11 python3.12 python3; do
  if command -v "$cand" >/dev/null && "$cand" -c "import ensurepip, venv" 2>/dev/null; then
    PY="$cand"; break
  fi
done
[ -n "$PY" ] || { echo "No Python with venv support found. Install python3-venv or set PYTHON=/path/to/python" >&2; exit 1; }
echo "[python] $PY ($("$PY" --version 2>&1))"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
THREADS="${GEOCHAL_THREADS:-4}"
GPU_TOTAL_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 || true)
if [ -n "${GPU_TOTAL_MB:-}" ] && [ "$GPU_TOTAL_MB" -lt 12000 ]; then GPU_MIN_FREE_GB_DEFAULT=6; else GPU_MIN_FREE_GB_DEFAULT=8; fi
GPU_MIN_FREE_GB="${GEOCHAL_GPU_MIN_FREE_GB:-$GPU_MIN_FREE_GB_DEFAULT}"

export GEOCHALLENGE_CACHE="$ROOT/.cache"
export HF_HOME="$ROOT/.cache" TORCH_HOME="$ROOT/.cache" XDG_CACHE_HOME="$ROOT/.cache/xdg"
# pip unpacks multi-GB wheels: keep its temp on the project drive. Everything else uses the
# Linux /tmp, because /mnt/<drive> (WSL drvfs) cannot truncate a deleted-but-open temp file,
# which breaks pytest's output capture and any tempfile.TemporaryFile user.
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export PLAYWRIGHT_BROWSERS_PATH="$ROOT/.cache/ms-playwright"
export TMPDIR="$ROOT/.cache/tmp"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
mkdir -p .cache/tmp .cache/xdg

WANT_ALL=0; WANT_MODELS=0; WANT_LENS_CHROME=0; WANT_LENS_UC=0
for a in "$@"; do case "$a" in --all) WANT_ALL=1;; --models) WANT_MODELS=1;;
  --lens-chrome) WANT_LENS_CHROME=1;; --lens-uc) WANT_LENS_UC=1;; esac; done

windows_python() {  # a real Windows python.exe as a WSL path (the Store stub does not count)
  local found="${WINDOWS_PYTHON:-$( (cd "$ROOT" && cmd.exe /c "where python") 2>/dev/null | tr -d '\r' | grep -iv WindowsApps | head -1 || true)}"
  [ -n "$found" ] || return 1
  case "$found" in /*) echo "$found";; *) wslpath -u "$found";; esac
}

make_env() {  # name requirements-file
  local dir=".cache/$1" req="setup/$2"
  # Skip only when built AND the requirement list has not changed since.
  if [ -x "$dir/bin/python" ] && [ -f "$dir/.ok" ] && [ ! "$req" -nt "$dir/.ok" ]; then
    touch "$dir/.geochallenge-ready"; echo "[skip] $1"; return
  fi
  echo "[env] $1 <- $req"
  if [ -n "${GEOCHAL_VENV_HOME:-}" ] && [ ! -e "$dir" ]; then
    # WSL with the checkout on a Windows drive: Python imports from it are 10x slower
    # (torch + transformers 26-83 s vs ~3 s), so build the venv on the Linux disk and link it.
    # The tools start a linked venv by its real path (util.venv_bin).
    mkdir -p "$GEOCHAL_VENV_HOME"
    "$PY" -m venv "$GEOCHAL_VENV_HOME/$1"
    ln -s "$GEOCHAL_VENV_HOME/$1" "$dir"
  fi
  [ -x "$dir/bin/python" ] || "$PY" -m venv "$dir"
  "$dir/bin/pip" install -q --upgrade pip
  "$dir/bin/pip" install -q --extra-index-url "$TORCH_INDEX" -r "$req"
  touch "$dir/.ok" "$dir/.geochallenge-ready"   # the second is the marker country.py checks
}

make_env venv requirements-main.txt
.cache/venv/bin/pip install -q -e . --no-deps
# Chromium for `ris` (reverse image search), kept inside the project.
# (`playwright install` is itself idempotent: it skips browsers that are already present.)
.cache/venv/bin/python -m playwright install chromium >/dev/null \
  || echo "[warn] Chromium download failed: ris unavailable"
# Optional romav2 backend; cannot be resolved together with torch 2.11 (setuptools pins clash).
.cache/venv/bin/pip install -q --no-deps vismatch==1.5.0 || echo "[warn] vismatch not installed: --backend romav2 unavailable"
if [ ! -f .cache/pylib/.ok ]; then
  .cache/venv/bin/pip install -q --target .cache/pylib -r setup/requirements-pylib.txt && touch .cache/pylib/.ok
fi
# romatch 0.1.2 formats a whole GPU feature tensor to text on every scale of every forward pass:
# matcher.py passes str(f1_s) == "cuda" where str(f1_s.device) was meant; the argument is ignored
# by get_autocast_params, so autocast behaviour and every score stay identical. Score-neutral speed
# fix; the file must be patched (not hand-edited) so a rebuild reproduces it. See setup/patches/.
ROMATCH_PATCH="$ROOT/setup/patches/romatch-0.1.2-autocast-repr.patch"
ROMATCH_SP=""
for d in "$ROOT"/.cache/venv/lib/python*/site-packages; do
  [ -f "$d/romatch/models/matcher.py" ] && { ROMATCH_SP="$d"; break; }
done
if [ -n "$ROMATCH_SP" ] && command -v patch >/dev/null; then
  ROMATCH_VER="$("$ROOT/.cache/venv/bin/python" -c 'import importlib.metadata as m; print(m.version("romatch"))' 2>/dev/null || true)"
  if [ "$ROMATCH_VER" = "0.1.2" ]; then
    if grep -qF 'str(f1_s) == "cuda"' "$ROMATCH_SP/romatch/models/matcher.py"; then
      if patch -p1 -d "$ROMATCH_SP" --forward --batch < "$ROMATCH_PATCH" >/dev/null 2>&1; then
        echo "[patch] romatch autocast repr: applied"
      else
        echo "[patch] romatch autocast repr: warning: matcher.py differs from patch context; not applied"
      fi
    elif grep -qF 'str(f1_s.device) == "cuda"' "$ROMATCH_SP/romatch/models/matcher.py"; then
      echo "[patch] romatch autocast repr: already applied"
    else
      echo "[patch] romatch autocast repr: warning: matcher.py differs from expected content; not applied"
    fi
  fi
fi

if [ "$WANT_ALL" = 1 ]; then
  if [ ! -f .cache/venv/.romav2_ok ]; then  # vismatch runtime deps (romav2 backend only)
    .cache/venv/bin/pip install -q --extra-index-url "$TORCH_INDEX" -r setup/requirements-romav2.txt \
      "torch==$(.cache/venv/bin/python -c 'import torch;print(torch.__version__.split("+")[0])')" \
      && .cache/venv/bin/pip install -q --no-deps uniception==0.1.1 \
      && touch .cache/venv/.romav2_ok || echo "[warn] romav2 extras failed: --backend romav2 unavailable"
  fi
  make_env venv_ocr requirements-ocr.txt      # smallest first
  make_env venv_vlm requirements-country.txt
  make_env venv_geo requirements-geo.txt
fi

if [ "$WANT_MODELS" = 1 ]; then
  echo "[models] MegaLoc, StreetCLIP, RoMa weights into .cache (large)"
  .cache/venv/bin/python - <<'PY'
import torch
torch.set_num_threads(4)
torch.hub.load("gmberton/MegaLoc", "get_trained_model")          # retrieval
from romatch import roma_outdoor
roma_outdoor(device="cuda" if torch.cuda.is_available() else "cpu", use_custom_corr=False)
PY
  [ -x .cache/venv_vlm/bin/python ] && .cache/venv_vlm/bin/python -c \
    "from transformers import CLIPModel,CLIPProcessor as P; CLIPModel.from_pretrained('geolocal/StreetCLIP'); P.from_pretrained('geolocal/StreetCLIP')"
fi

if [ "$WANT_LENS_CHROME" = 1 ]; then
  # Windows Python + Playwright inside .cache/venv_win (~130 MB); it drives the installed
  # Chrome (channel "chrome"), so no browser is downloaded. See geochallenge/providers/revsearch_win.py.
  WINVENV=.cache/venv_win/Scripts/python.exe
  if ! ls /proc/sys/fs/binfmt_misc/WSLInterop* >/dev/null 2>&1; then
    echo "[lens-chrome] skipped: needs WSL with Windows interop" >&2
  elif [ -x "$WINVENV" ] && "$WINVENV" -c "import playwright" 2>/dev/null; then
    echo "[skip] venv_win"
  else
    WINPY="$(windows_python)" || { echo "[lens-chrome] no Windows python.exe found (the Store stub does not count); set WINDOWS_PYTHON" >&2; exit 1; }
    # run python.exe directly: cmd.exe cannot parse the quotes WSL passes through
    [ -x "$WINVENV" ] || "$WINPY" -m venv "$(wslpath -w "$ROOT/.cache")\\venv_win"
    "$WINVENV" -m pip install --disable-pip-version-check -q playwright
    echo "[lens-chrome] ready. Solve Google's captcha once:  geochal lens IMAGE --wait 300"
  fi
fi

if [ "$WANT_LENS_UC" = 1 ]; then
  # Windows Python + undetected-chromedriver inside .cache/venv_lens_win; it drives the
  # installed Chrome and keeps its chromedriver in .cache/lens_uc_driver. `lens` (and the
  # agent prelude) then use it without an API key. See geochallenge/providers/lens_uc_win.py.
  LENSVENV=.cache/venv_lens_win/Scripts/python.exe
  if ! ls /proc/sys/fs/binfmt_misc/WSLInterop* >/dev/null 2>&1; then
    echo "[lens-uc] skipped: needs WSL with Windows interop" >&2
  else
    WINPY="$(windows_python)" || { echo "[lens-uc] no Windows python.exe found (the Store stub does not count); set WINDOWS_PYTHON" >&2; exit 1; }
    [ -x "$LENSVENV" ] || "$WINPY" -m venv "$(wslpath -w "$ROOT/.cache")\\venv_lens_win"
    "$LENSVENV" -m pip install --disable-pip-version-check -q -r "$(wslpath -w "$ROOT/setup/requirements-lens-win.txt")"
    echo "[lens-uc] ready: geochal lens IMAGE  (Chrome opens a window for ~20 s a search)"
  fi
fi

cat > .cache/env.sh <<ENV
# source this before running geochal:  source .cache/env.sh
export GEOCHALLENGE_CACHE="$ROOT/.cache" HF_HOME="$ROOT/.cache" TORCH_HOME="$ROOT/.cache"
export XDG_CACHE_HOME="$ROOT/.cache/xdg" TMPDIR=/tmp
export GEOCHAL_THREADS=$THREADS OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
# The matcher uses a GPU only with this much free memory; 8 GB protects shared servers, an
# 8 GB card (RTX 4060) needs less. Measured on the 4060: one verify pair peaks at ~7.9 of 8.2 GB.
export GEOCHAL_GPU_MIN_FREE_GB=$GPU_MIN_FREE_GB
export PLAYWRIGHT_BROWSERS_PATH="$ROOT/.cache/ms-playwright"
export PYTHONPATH="$ROOT"
unalias geochal 2>/dev/null || :  # what an older version of this file made of it
geochal() { "$ROOT/.cache/venv/bin/python" -m geochallenge "\$@"; }
ENV

echo "[test] unit tests (no GPU, no network)"
TMPDIR=/tmp PYTHONPATH="$ROOT" .cache/venv/bin/python -m pytest -q -p no:cacheprovider | tail -2
echo "Done. Next:  source .cache/env.sh && geochal --help   (README.md lists the commands)"
