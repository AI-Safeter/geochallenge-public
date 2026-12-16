"""The matcher worker's MegaLoc embedding cache: one .npy file per image path and mtime.

On WSL's D: drive one small file write costs 5-12 ms, so writing a tile's ~600 vectors was
the largest part of a cold VPR call (a profile, 2026-12-17: 1.5-3.8 s of 4-7 s for 300
views). The writes now go to a background thread and the reply does not wait for them;
``VectorWriter.flush`` waits before the worker exits. Cached views are found before any
decode, so a re-ranked view (a solve after a scan) costs neither a read nor a forward pass.
"""
import hashlib
import os
import queue
import threading
import time


def cache_file(root, path):
    """Cache file of ``path``'s vector: keyed by its absolute path and mtime."""
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        stamp = 0
    digest = hashlib.sha1(f"{os.path.abspath(path)}:{stamp}".encode()).hexdigest()[:16]
    return os.path.join(root, digest + ".npy")


def save_vector(target, array):
    """Write to a temporary name, then rename: a reader in another run never sees half a
    file, and a killed writer leaves only a stray temp file."""
    import numpy as np
    temp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(temp, "wb") as handle:
            np.save(handle, array)
        os.replace(temp, target)
    except OSError:
        try:
            os.remove(temp)
        except OSError:
            pass


def split_cached(paths, memory, load_cached):
    """({index: vector} already known, [indexes still to embed]).

    ``memory`` (path -> vector, this worker's) is read first, then ``load_cached(path)``
    (the disk cache; None on a miss); a disk hit is kept in ``memory`` too."""
    vectors, todo = {}, []
    for index, path in enumerate(paths):
        vector = memory.get(path)
        if vector is None:
            vector = load_cached(path)
            if vector is not None:
                memory[path] = vector
        if vector is None:
            todo.append(index)
        else:
            vectors[index] = vector
    return vectors, todo


class VectorWriter:
    """Saves (target, array) pairs in order on one background thread."""

    def __init__(self, save=save_vector):
        self._save = save
        self._queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name="vector-writer").start()

    def _run(self):
        while True:
            target, array = self._queue.get()
            try:
                self._save(target, array)
            except Exception:  # a cache write: a failure costs a later recompute, no more
                pass
            finally:
                self._queue.task_done()

    def put(self, target, array):
        self._queue.put((target, array))

    def flush(self, timeout=None):
        """Wait until every queued vector is written (True), or ``timeout`` seconds have
        passed (False: what is left is lost with the process, a later recompute)."""
        done = self._queue.all_tasks_done
        end = None if timeout is None else time.monotonic() + timeout
        with done:
            while self._queue.unfinished_tasks:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                done.wait(left)
        return True
