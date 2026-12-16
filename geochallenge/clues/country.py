"""StreetCLIP zero-shot country/region/city estimate - the region estimator.

A local pretrained CLIP ViT-L/14-336 tuned for street-level geolocation
(``geolocal/StreetCLIP``) scores country prompts against the photo, then the
likely cities of the top countries. It returns probabilities and coordinates,
never a confirmed location. torch stays in ``.cache/venv_vlm``: this client
talks to ``country_worker.py`` over JSON lines.
"""
import os
import subprocess

from ..gpu import notice_handoff
from ..util import CACHE_ROOT, thread_env
from .jsonl import JsonLinesSession, JsonLinesWorker

VENV = os.path.join(CACHE_ROOT, "venv_vlm")
MARKER = os.path.join(VENV, ".geochallenge-ready")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "country_worker.py")

DISCLAIMER = ("zero-shot region estimate, not ground truth: a country "
              "probability is a hint, never a location")


def venv_python():
    from .. import util  # looked up per call: tests point CACHE_ROOT elsewhere
    return util.venv_bin("venv_vlm")


def ready():
    return os.path.exists(MARKER) and os.path.exists(venv_python())


def worker_env():
    env = thread_env()
    env.update({"HF_HOME": CACHE_ROOT, "TORCH_HOME": CACHE_ROOT,
                "XDG_CACHE_HOME": CACHE_ROOT,
                "TRANSFORMERS_VERBOSITY": "error"})
    return env


class Worker(JsonLinesWorker):
    """One long-lived StreetCLIP worker subprocess speaking JSON lines."""

    LABEL = "region worker"
    LOAD_TIMEOUT = 600
    REQUEST_TIMEOUT = 900

    def _spawn(self):
        # stderr is read only after the worker exits: hand it ours for the GPU lock line
        env, notice_fd = notice_handoff(worker_env())
        try:
            return subprocess.Popen(
                [venv_python(), WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
                pass_fds=() if notice_fd is None else (notice_fd,))
        finally:
            if notice_fd is not None:
                os.close(notice_fd)


class CountrySession(JsonLinesSession):
    """One loaded StreetCLIP; rank many frames without reloading."""

    def _missing(self):
        if not ready():
            return (f"region estimator venv is missing: {VENV} "
                    "(run `bash setup.sh --all`)")
        return None

    def _worker(self):
        return Worker()

    def rank(self, image, top=5, hierarchy=True):
        self._start()
        if self.error:
            return {"error": self.error}
        reply = self.worker.request({"images": [image], "top": top,
                                     "hierarchy": hierarchy})
        if "error" in reply:
            return reply
        return {**reply, "disclaimer": DISCLAIMER}
