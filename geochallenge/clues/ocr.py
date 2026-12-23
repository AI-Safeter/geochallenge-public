"""OCR: PP-OCRv6 + script heads + licence-plate boxes.

The text engine is a pretrained ONNX model (Apache-2.0) run on CPU by
``onnxruntime`` inside ``.cache/venv_ocr``; this client only speaks JSON lines
with ``ocr_worker.py``. When the venv or an engine is missing ``ocr`` returns a
stub with an ``error`` instead of failing; the command says what to install.
"""
import json
import os
import subprocess

from ..util import CACHE_ROOT, thread_env, write_json_atomic
from .jsonl import JsonLinesSession, JsonLinesWorker

VENV = os.path.join(CACHE_ROOT, "venv_ocr")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_worker.py")


def venv_python():
    from .. import util  # looked up per call: tests point CACHE_ROOT elsewhere
    return util.venv_bin("venv_ocr")


def worker_env():
    env = thread_env()
    env.update({"HF_HOME": CACHE_ROOT, "TORCH_HOME": CACHE_ROOT,
                "XDG_CACHE_HOME": CACHE_ROOT,
                "TMPDIR": os.path.join(CACHE_ROOT, "tmp")})
    return env


class Worker(JsonLinesWorker):
    """One long-lived OCR worker subprocess speaking JSON lines."""

    LABEL = "OCR worker"
    LOAD_TIMEOUT = 300
    REQUEST_TIMEOUT = 1200

    def _spawn(self):
        return subprocess.Popen(
            [venv_python(), WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=worker_env())


class OcrSession(JsonLinesSession):
    """One loaded OCR engine; read many images in a row."""

    def _missing(self):
        if not os.path.exists(venv_python()):
            return f"no OCR engine installed: {VENV} is missing (bash setup.sh --all builds it)"
        return None

    def _worker(self):
        return Worker()

    def read(self, images):
        """OCR one or more image paths: [{image, items, plate, seconds}]."""
        self._start()
        if self.error:
            return {"error": self.error}
        reply = self.worker.request({"images": list(images)})
        if "error" in reply:
            return reply
        return {"results": reply.get("results") or []}


OCR_CACHE_VERSION = "v6-zoomgrid-1"  # bump when the worker's reading changes


def _cache_path(path):
    import hashlib
    from ..util import cache_dir
    digest = hashlib.sha1(OCR_CACHE_VERSION.encode())
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return os.path.join(cache_dir("ocr"), digest.hexdigest()[:20] + ".json")


def ocr(path, cache=True):
    """OCR one image: compact lines with text, conf, script, language, box and plate.

    Results are cached by file content (the prelude's run serves `corridor` later).
    """
    cached = None
    if cache:
        try:
            cached = _cache_path(path)
            with open(cached, encoding="utf-8") as handle:
                # keyed by content: the file read first may have lived elsewhere
                return {**json.load(handle), "image": path}
        except (OSError, ValueError):
            pass
    with OcrSession() as session:
        reply = session.read([path])
    if "error" in reply:
        return {"engine": None, "text": [], "lines": [], "items": [],
                "note": "no OCR engine installed", "error": reply["error"]}
    result = (reply.get("results") or [{}])[0]
    result = {key: result.get(key) for key in
              ("image", "engine", "items", "lines", "joined", "zoom_regions", "plate", "seconds")}
    if cached:
        try:
            write_json_atomic(cached, result, ensure_ascii=False)
        except OSError:
            pass
    return result
