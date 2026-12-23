"""Cross-process GPU lock: several runs share one GPU without loading models on it at once.

One 8 GB card (the RTX 4060) holds one matcher session (a verify pair peaks at about 7.9
of 8.2 GB) but not two, and a free-memory check alone races: two workers that start
together both see a free GPU, then one runs out of memory. So a GPU user takes an
``flock`` on ``<cache>/locks/gpu<N>.lock`` BEFORE it touches the device (even a CUDA
context costs a few hundred MB), runs its free-memory check under the lock, and keeps the
lock while its models sit in VRAM:

- heavy users (the matcher worker, Crestline) take the lock exclusively;
- small models (StreetCLIP) take it shared: they may share the GPU with each other,
  never with a heavy user.

A user that cannot get the lock within ``GEOCHAL_GPU_LOCK_WAIT`` seconds (heavy, default
540) or ``GEOCHAL_GPU_LOCK_WAIT_SMALL`` (small, default 20) runs on the CPU instead. The
kernel drops an flock when the last descriptor of it closes, so a holder that crashes or
is killed never leaves a stale lock behind, and there is nothing to clean up.

Module-level imports are standard library only: the model workers import this module
from their own venvs.
"""
import fcntl
import os
import re
import sys
import time

# The matcher keeps the lock for its worker's life, and on the CPU it is many times slower,
# so waiting most of the cap for the other run beats falling back early.
HEAVY_WAIT = 540.0
SMALL_WAIT = 20.0
# A waiting worker must still answer its parent's load request in time (matcher 900 s,
# the StreetCLIP worker 600 s including its model load).
HEAVY_WAIT_MAX = 600.0
SMALL_WAIT_MAX = 300.0
POLL = 0.25
NOTICE_ENV = "GEOCHAL_NOTICE_FD"
_OFF = ("0", "off", "false", "no")


def _claim_notice_fd():
    """The parent's stderr handed to this worker (``notice_handoff``), taken once.

    The variable is removed at once so a grandchild, which never receives the
    descriptor itself, cannot write to whatever file reuses that number."""
    value = os.environ.pop(NOTICE_ENV, None)
    try:
        fd = int(value)
        os.fstat(fd)
        return fd
    except (TypeError, ValueError, OSError):
        return None


_NOTICE_FD = _claim_notice_fd()


def notice(line):
    """One line for the person running the command, on its real stderr.

    The worker clients read a worker's stderr only after it exits, so a worker writes
    to the parent's stderr when the parent handed it over, else to its own."""
    data = (line.rstrip("\n") + "\n").encode("utf-8", "replace")
    if _NOTICE_FD is not None:
        try:
            os.write(_NOTICE_FD, data)
            return
        except OSError:
            pass
    try:
        sys.stderr.write(data.decode("utf-8"))
        sys.stderr.flush()
    except Exception:  # a closed stderr must never fail a GPU decision
        pass


def close_notice():
    """Let go of the parent's stderr once the GPU decision is made: a worker orphaned
    mid-operation must not keep a reader of that stderr waiting for its end."""
    global _NOTICE_FD
    fd, _NOTICE_FD = _NOTICE_FD, None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def notice_handoff(env):
    """``(env, fd)`` that let a worker started with ``stderr=PIPE`` print ``notice``
    lines on this process's stderr: pass ``fd`` in ``pass_fds`` and close it after
    Popen. ``fd`` is None (and env unchanged) when this stderr has no descriptor."""
    try:
        fd = os.dup(sys.stderr.fileno())  # a fresh number: the child's 2 is its pipe
    except (AttributeError, OSError, ValueError):
        return env, None
    return dict(env, **{NOTICE_ENV: str(fd)}), fd


def enabled():
    """GEOCHAL_GPU_LOCK=0 switches the lock off (each run then trusts the memory check)."""
    return os.environ.get("GEOCHAL_GPU_LOCK", "1").strip().lower() not in _OFF


def wait_seconds(shared=False):
    """How long a user waits for the lock before it takes the CPU (clamped)."""
    name, default, top = (("GEOCHAL_GPU_LOCK_WAIT_SMALL", SMALL_WAIT, SMALL_WAIT_MAX)
                          if shared else ("GEOCHAL_GPU_LOCK_WAIT", HEAVY_WAIT, HEAVY_WAIT_MAX))
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    if value != value:  # NaN
        value = default
    return min(max(value, 0.0), top)


def lock_dir():
    """GEOCHAL_GPU_LOCK_DIR, else ``locks`` under the cache root (GEOCHALLENGE_CACHE
    or the repo's .cache). Runs that use different directories never exclude each
    other: point every checkout that shares a GPU at one directory."""
    custom = os.environ.get("GEOCHAL_GPU_LOCK_DIR")
    if custom:
        os.makedirs(custom, exist_ok=True)
        return custom
    from .util import cache_dir
    return cache_dir("locks")


def device_key(index=0, env=None):
    """Name of CUDA device ``index`` that every process agrees on.

    CUDA_VISIBLE_DEVICES (of ``env``, default this process) renumbers devices per
    process ("2,3" makes physical GPU 2 device 0), so the key is the entry it selects;
    without it the index itself."""
    visible = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    key = str(index)
    if visible:
        entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
        if 0 <= index < len(entries):
            key = entries[index]
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def lock_path(index=0, env=None):
    return os.path.join(lock_dir(), f"gpu{device_key(index, env)}.lock")


def maybe_present(env=None):
    """A cheap guess, without torch, whether a process with ``env`` can see a CUDA GPU."""
    visible = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return False
    # under WSL every card has a /dev/dxg; NVIDIA's driver brings the library beside it
    return any(all(map(os.path.exists, paths)) for paths in (
        ("/dev/nvidiactl",), ("/proc/driver/nvidia",),
        ("/dev/dxg", "/usr/lib/wsl/lib/libcuda.so.1")))


class GpuLock:
    """An flock on one GPU's lock file. Keep it while the device holds your memory;
    ``release()``, leaving a ``with`` block or the end of the process frees it.

    ``path`` None means no lock is held because locking is off or impossible here:
    the caller goes ahead as it did before the lock existed."""

    def __init__(self, path, fd, shared, label):
        self.path, self.fd, self.shared, self.label = path, fd, shared, label

    @property
    def held(self):
        return self.fd is not None

    def fileno(self):
        return self.fd

    def release(self):
        fd, self.fd = self.fd, None
        if fd is None:
            return
        try:
            if not self.shared:
                os.ftruncate(fd, 0)  # the holder note leaves with the holder
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()

    def __repr__(self):
        state = "held" if self.held else "unlocked"
        return f"GpuLock({self.path!r}, {'shared' if self.shared else 'exclusive'}, {state})"


def _holder(path):
    """The exclusive holder's note when its process still lives, for the waiting line."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            note = handle.read(200).strip()
        pid = int(note.split()[0])
        try:
            os.kill(pid, 0)
        except PermissionError:
            pass  # alive, another user's process
        return f"held by pid {note}"
    except (OSError, ValueError, IndexError):
        return "held by another process (or small models sharing it)"


def _try(index, shared, label, env=None):
    """One non-blocking attempt: a GpuLock, or None when another process holds it."""
    if not enabled():
        return GpuLock(None, None, shared, label)
    try:
        path = lock_path(index, env)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except OSError as exc:
        notice(f"[gpu] {label}: cannot open the GPU lock ({exc}); going on without it")
        return GpuLock(None, None, shared, label)
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except OSError as exc:  # a filesystem without flock support (ENOLCK)
        os.close(fd)
        notice(f"[gpu] {label}: cannot lock {path} ({exc}); going on without the lock")
        return GpuLock(None, None, shared, label)
    if not shared:
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"{os.getpid()} ({label}) since {time.strftime('%H:%M:%S')}\n"
                      .encode("utf-8", "replace"), 0)
        except OSError:
            pass
    return GpuLock(path, fd, shared, label)


def pick_device(indices, fits=None, shared=False, wait=None, label="GPU job", env=None):
    """``(index, lock)`` of the first CUDA device of ``indices`` whose lock this process
    gets and that ``fits(index)``; ``(None, None)``: run on the CPU.

    ``fits`` (the free-memory check) runs only under the lock, since a probe creates a
    CUDA context. Devices whose lock is busy are tried again until ``wait`` seconds have
    passed (one stderr line says so); when every device was ours and none fitted (memory
    held by something outside these locks), the CPU is chosen at once, as before.
    ``env`` names the devices as a child started with that environment sees them.
    """
    indices = list(indices)
    wait = wait_seconds(shared) if wait is None else min(max(float(wait), 0.0),
                                                         HEAVY_WAIT_MAX)
    started = time.monotonic()
    announced = False
    while True:
        busy = []
        for index in indices:
            lock = _try(index, shared, label, env)
            if lock is None:
                busy.append(index)
                continue
            try:
                ok = True if fits is None else bool(fits(index))
            except Exception:  # a failed probe (driver mismatch): not this device
                ok = False
            if ok:
                if announced:
                    notice(f"[gpu] {label}: got GPU {index} after "
                           f"{time.monotonic() - started:.0f}s")
                return index, lock
            lock.release()
        if not busy:
            return None, None
        waited = time.monotonic() - started
        if waited >= wait:
            notice(f"[gpu] {label}: GPU {busy[0]} still busy after {waited:.0f}s "
                   f"({_holder(lock_path(busy[0], env))}); running on the CPU")
            return None, None
        if not announced:
            path = lock_path(busy[0], env)
            notice(f"[gpu] {label}: GPU {busy[0]} is busy ({_holder(path)}); "
                   f"waiting up to {wait:.0f}s for {path}, then the CPU")
            announced = True
        time.sleep(min(POLL, max(0.01, wait - waited)))


def acquire(index=0, shared=False, wait=None, label="GPU job", env=None):
    """GPU ``index``'s lock within ``wait`` seconds, else None (run on the CPU)."""
    return pick_device([index], shared=shared, wait=wait, label=label, env=env)[1]
