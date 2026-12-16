"""Both ends of the JSON-lines protocol of the model workers (region estimator, OCR).

Standard library only: the worker scripts import ``setup_protocol`` and ``respond`` from
their own venvs; the clients subclass ``JsonLinesWorker`` and ``JsonLinesSession``.
"""
import json
import select
import sys

PROTOCOL = None


def setup_protocol():
    """Reserve stdout for JSON replies; every other print goes to stderr."""
    global PROTOCOL
    if PROTOCOL is None:
        PROTOCOL = sys.stdout
        sys.stdout = sys.stderr
    return PROTOCOL


def respond(payload):
    setup_protocol()
    PROTOCOL.write(json.dumps(payload, ensure_ascii=False) + "\n")
    PROTOCOL.flush()


class JsonLinesWorker:
    """One long-lived worker subprocess speaking JSON lines.

    A subclass starts the process in ``_spawn`` and sets ``LABEL`` (the worker's name in
    error messages), ``LOAD_TIMEOUT`` and ``REQUEST_TIMEOUT`` (seconds)."""

    LABEL = "worker"
    LOAD_TIMEOUT = 300
    REQUEST_TIMEOUT = 900

    def __init__(self, load_timeout=None):
        self.proc = self._spawn()
        ready = self._read_line(self.LOAD_TIMEOUT if load_timeout is None else load_timeout)
        self.error = ready.get("error") if isinstance(ready, dict) else None

    def _spawn(self):
        raise NotImplementedError

    def _stderr_tail(self):
        if self.proc.poll() is None:
            return ""
        try:
            return (self.proc.stderr.read() or "").strip()[-500:]
        except Exception:
            return ""

    def _read_line(self, timeout):
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            return {"error": f"{self.LABEL} did not answer within {timeout}s"}
        line = self.proc.stdout.readline()
        if not line:
            return {"error": f"{self.LABEL} died: {self._stderr_tail()}"}
        try:
            return json.loads(line)
        except ValueError:
            return {"error": f"{self.LABEL} sent invalid JSON: {line[:200]}"}

    def request(self, payload, timeout=None):
        if self.error:
            return {"error": self.error}
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            return {"error": f"{self.LABEL} pipe failed: {exc}"}
        return self._read_line(self.REQUEST_TIMEOUT if timeout is None else timeout)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


class JsonLinesSession:
    """Starts its worker on first use; the requests that follow share one loaded model.

    A subclass gives ``_missing`` (why the worker cannot start, else None) and
    ``_worker`` (a new worker)."""

    def __init__(self):
        self.worker = None
        self.error = None

    def _missing(self):
        raise NotImplementedError

    def _worker(self):
        raise NotImplementedError

    def _start(self):
        if self.worker is not None or self.error:
            return
        missing = self._missing()
        if missing:
            self.error = missing
            return
        self.worker = self._worker()
        if self.worker.error:
            self.error = self.worker.error
            self.worker.close()
            self.worker = None

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
