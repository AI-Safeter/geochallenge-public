"""Neural matchers (MegaLoc VPR, RoMa, LoFTR, SegFormer) in an isolated virtualenv.

The main package never imports torch: it talks to ``deepmatch_worker.py``
through JSON lines over stdin/stdout, running it with the interpreter of the
venv at ``<repo>/.cache/venv``. ``bash setup.sh`` builds that venv with the
packages of every model (setup/requirements-main.txt); only with
GEOCHAL_AUTO_INSTALL=1 is a missing venv created and populated on first use
(``python -m venv`` plus torch/kornia/opencv-python-headless inside it only).
The host Python is never modified. One worker is kept alive per
``MatchSession`` so the models and the query image are loaded once per
``match``/``solve`` invocation.
"""
import json
import os
import select
import subprocess
import sys
import time

from ..gpu import notice_handoff
from ..util import CACHE_ROOT, thread_env

VENV = os.path.join(CACHE_ROOT, "venv")
PIP_CACHE = os.path.join(CACHE_ROOT, "pip")
MARKER = os.path.join(VENV, ".geochallenge-ready")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepmatch_worker.py")
PACKAGES = ("torch", "kornia", "opencv-python-headless")
CHUNK = 8


def venv_python():
    from .. import util  # looked up per call: tests point CACHE_ROOT elsewhere
    return util.venv_bin("venv")


def ready():
    return os.path.exists(MARKER) and os.path.exists(venv_python())


def ensure_env(timeout=3600, install=None):
    """Check the matcher venv; build it on first use only when the user opted in.

    Building means a multi-GB torch download (up to an hour), so it never starts silently:
    set GEOCHAL_AUTO_INSTALL=1 (or pass install=True), otherwise run `bash setup.sh`.
    """
    if ready():
        return {"ok": True}
    if install is None:
        install = os.environ.get("GEOCHAL_AUTO_INSTALL") == "1"
    if not install:
        return {"error": f"the matcher environment is missing ({VENV}): run `bash setup.sh` "
                         "(about 6 GB), or set GEOCHAL_AUTO_INSTALL=1 to build it on first use"}
    os.makedirs(CACHE_ROOT, exist_ok=True)
    try:
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True,
                       timeout=300, capture_output=True, text=True)
        subprocess.run([venv_python(), "-m", "pip", "install",
                        "--disable-pip-version-check", "--no-input",
                        "--cache-dir", PIP_CACHE, *PACKAGES],
                       check=True, timeout=timeout, capture_output=True, text=True)
    except (subprocess.SubprocessError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        return {"error": f"could not prepare learned matcher venv: {detail[-500:]}"}
    with open(MARKER, "w") as handle:
        handle.write("loftr\n")
    return {"ok": True}


def worker_env():
    """Environment that keeps model weights inside the repo cache, caps
    the worker's BLAS/OpenMP threads to ``GEOCHAL_THREADS``, and lets the
    CUDA allocator use expandable segments (lower fragmentation peak; an
    operator can pre-set PYTORCH_CUDA_ALLOC_CONF to override this)."""
    env = thread_env()
    env.update({"TORCH_HOME": CACHE_ROOT, "HF_HOME": CACHE_ROOT,
                "XDG_CACHE_HOME": CACHE_ROOT})
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


class Worker:
    """One long-lived worker subprocess speaking JSON lines."""

    def __init__(self):
        # The worker's stderr is read only after it exits: hand it our own stderr so a
        # "waiting for the GPU lock" line shows while it waits.
        env, notice_fd = notice_handoff(worker_env())
        try:
            self.proc = subprocess.Popen(
                [venv_python(), WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
                pass_fds=() if notice_fd is None else (notice_fd,))
        finally:
            if notice_fd is not None:
                os.close(notice_fd)
        self.device = None
        self.busy = False  # a request was sent and its reply not read yet

    @property
    def alive(self):
        return self.proc.poll() is None

    def _stderr_tail(self):
        if self.proc.poll() is None:
            return ""
        try:
            return (self.proc.stderr.read() or "").strip()[-400:]
        except Exception:
            return ""

    def kill(self):
        """Stop the worker now. Replies are matched to requests by order only, so a worker
        whose reply was abandoned would answer the next request with the old result."""
        try:
            self.proc.kill()
            self.proc.wait(timeout=10)
        except Exception:
            pass
        self.busy = False

    def request(self, payload, timeout=900):
        if self.busy:  # an exception abandoned the last request: its reply is still pending
            self.kill()
        if self.proc.poll() is not None:
            return {"error": f"worker exited ({self.proc.returncode}): {self._stderr_tail()}"}
        self.busy = True
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.kill()
            return {"error": f"worker pipe failed: {exc}"}
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            self.kill()  # its late reply must never answer the next request
            return {"error": f"worker timed out after {timeout}s (worker stopped)"}
        line = self.proc.stdout.readline()
        if not line:
            self.kill()
            return {"error": f"worker died: {self._stderr_tail()}"}
        try:
            reply = json.loads(line)
        except ValueError:
            self.kill()  # out of step with the request stream: same hazard as a timeout
            return {"error": f"worker sent invalid JSON: {line[:200]}"}
        self.busy = False
        return reply

    def close(self, timeout=30):
        if self.busy:  # interrupted mid-request: do not wait for the abandoned reply
            self.kill()
        try:
            if self.proc.poll() is None:
                self.request({"op": "close"}, timeout=timeout)  # kills on no answer
        finally:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except Exception:
                self.kill()
            except BaseException:  # the agent's ToolTimeout: still never leave the worker running
                self.kill()
                raise


class MatchSession:
    """One loaded model + query image; score many candidate lists in a row."""

    def __init__(self, query):
        self.query = query
        self.worker = None
        self.device = None
        self.error = None
        self.load_seconds = None

    def _start(self):
        if self.worker is not None or self.error:
            return
        env = ensure_env()
        if "error" in env:
            self.error = env["error"]
            return
        self.worker = Worker()
        started = time.time()
        reply = self._request({"op": "load", "query": self.query})
        self.load_seconds = round(time.time() - started, 1)
        if "error" in reply:
            self.error = reply["error"]
            if self.worker is not None:
                self.worker.close()
                self.worker = None
            return
        self.device = reply.get("device")

    def _request(self, payload, timeout=900):
        """One worker round trip. A worker that had to be stopped (timeout, death, garbled
        reply) sets ``self.error``: every later call fails cleanly instead of reading a reply
        meant for an earlier request."""
        reply = self.worker.request(payload, timeout=timeout)
        if "error" in reply and not self.worker.alive:
            self.error = reply["error"]
            self.worker.close()
            self.worker = None
        return reply

    def set_query(self, query):
        """Point this session's worker at a new query image (no model reload)."""
        self.query = query
        self._start()
        if self.error:
            return {"error": self.error}
        reply = self._request({"op": "load", "query": query})
        if "error" in reply:
            self.error = reply["error"]
        return reply

    def score(self, images, progress=None):
        """Score images against the query; ``progress`` gets the count done."""
        self._start()
        if self.error:
            return {"error": self.error}
        results = []
        images = list(images)
        for start in range(0, len(images), CHUNK):
            chunk = images[start:start + CHUNK]
            reply = self._request({"op": "match", "images": chunk})
            if "error" in reply:
                return reply
            results += reply.get("results", [])
            if progress:
                progress(len(chunk))
        return {"results": results, "device": self.device}

    def vpr(self, images):
        """MegaLoc similarity of every image against the query, in order."""
        self._start()
        if self.error:
            return {"error": self.error}
        return self._request({"op": "vpr", "query": self.query,
                              "images": list(images)}, timeout=3600)

    def roma(self, images):
        """Sampled RoMa correspondences (points + confidence) per image."""
        self._start()
        if self.error:
            return {"error": self.error}
        return self._request({"op": "roma", "images": list(images)},
                             timeout=7200)

    def roma_v2(self, images):
        """RoMa v2 (vismatch) correspondences (points + confidence) per image."""
        self._start()
        if self.error:
            return {"error": self.error}
        return self._request({"op": "romav2", "images": list(images)},
                             timeout=7200)

    def segment(self, images):
        """ADE20k class grid per image from the pretrained SegFormer."""
        self._start()
        if self.error:
            return {"error": self.error}
        return self._request({"op": "segment", "images": list(images)},
                             timeout=3600)

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def score_many(query, images, progress=None):
    """Run the learned matcher on a query image against several images."""
    with MatchSession(query) as session:
        return session.score(images, progress=progress)
