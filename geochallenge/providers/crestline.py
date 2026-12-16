"""Crestline adapter: mountain skyline geolocation (Apache-2.0, pinned clone).

Runs the external Crestline CLI from its own venv with every cache and config
directory inside the repo and an EMPTY install-id file, so no identifier is
ever sent. Geocoding (--near) is never used: the bbox is always explicit.
"""
import hashlib
import json
import os
import subprocess

from ..util import PROJECT_ROOT, thread_env

# Every cache of the external CLI lives in the repo's own .cache.
GC = PROJECT_ROOT


def _crestline():
    """crestline run by the terrain venv's Python by its real path: the script's own
    shebang names the venv through its link in .cache (a slow D: path)."""
    from ..util import venv_bin
    return [venv_bin("venv_geo"), venv_bin("venv_geo", "crestline")]
MAPS = os.path.join(GC, ".cache", "crestline_maps")
XDG = os.path.join(GC, ".cache", "xdg")
HF = os.path.join(GC, ".cache", "hf")


def _env():
    env = thread_env()
    env.update({
        "XDG_CONFIG_HOME": os.path.join(XDG, "config"),
        "XDG_CACHE_HOME": os.path.join(XDG, "cache"),
        "CRESTLINE_CACHE": os.path.join(XDG, "crestline"),
        "HF_HOME": HF,
    })
    # A shared server can pin Crestline to a spare GPU (GEOCHAL_AUX_GPU); a hard-coded index
    # hid the only GPU of a one-GPU machine.
    if os.environ.get("GEOCHAL_AUX_GPU"):
        env["CUDA_VISIBLE_DEVICES"] = os.environ["GEOCHAL_AUX_GPU"]
    return env


def _prepare():
    """Empty install id: no identifier is transmitted (the app's own config)."""
    path = os.path.join(XDG, "config", "crestline", "install_id")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        open(path, "w").close()


def _run(command, log_path, lock=None):
    """Run one Crestline command; the child shares ``lock`` (its descriptor is passed),
    so a killed parent does not free the GPU while Crestline still holds VRAM."""
    fd = lock.fileno() if lock is not None else None
    with open(log_path, "a") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        code = subprocess.run(command, env=_env(), stdout=handle, stderr=subprocess.STDOUT,
                              pass_fds=() if fd is None else (fd,)).returncode
    if code != 0:
        raise RuntimeError(f"crestline exited {code}; see {log_path}")


def _gpu_lock():
    """``(lock, device_args)`` for the Crestline runs of one ``locate``.

    Crestline is a heavy GPU user (its map build and index fill the card): it takes the
    GPU lock exclusively (geochallenge.gpu). A GPU still locked by another run after
    GEOCHAL_GPU_LOCK_WAIT seconds sends Crestline to the CPU (``--device cpu``). With no
    GPU in sight nothing is locked and Crestline picks its device itself, as before."""
    from ..gpu import acquire, maybe_present
    env = _env()  # the lock is named after the GPU the child sees (GEOCHAL_AUX_GPU)
    if not maybe_present(env):
        return None, []
    lock = acquire(0, shared=False, label="Crestline", env=env)
    return (lock, []) if lock is not None else (None, ["--device", "cpu"])


def map_dir(bbox, step=250.0):
    south, west, north, east = bbox
    key = hashlib.sha1(f"{south},{west},{north},{east}|{step}".encode()).hexdigest()[:10]
    return os.path.join(MAPS, f"bbox_{key}")


def locate(image, bbox, fov=None, step=250.0, top=10):
    """Run Crestline for an image over a bbox; returns the parsed result.json."""
    south, west, north, east = bbox
    _prepare()
    map_path = map_dir(bbox, step)
    out_dir = os.path.join(GC, "runs", "crestline", "cli", os.path.basename(map_path))
    os.makedirs(out_dir, exist_ok=True)
    log = os.path.join(out_dir, "run.log")
    lock, device = _gpu_lock()
    try:
        if not os.path.exists(os.path.join(map_path, "elev.npy")):
            _run([*_crestline(), "map", "build", map_path,
                  f"--bbox={west},{south},{east},{north}", "--source", "copernicus",
                  "--step", str(step), "--yes", *device], log, lock)
        command = [*_crestline(), "locate", image, "--map", map_path, "--top", str(top),
                   "--no-render", "--yes", "--out", out_dir, *device]
        if fov:
            command += ["--fov", str(fov)]
        _run(command, log, lock)
    finally:
        if lock is not None:
            lock.release()
    with open(os.path.join(out_dir, "result.json")) as handle:
        return json.load(handle)
