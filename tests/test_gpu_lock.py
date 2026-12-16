"""Cross-process GPU lock: runs share one GPU, never fill it twice, never deadlock.

No GPU is needed: the device probes are fakes, the lock itself is real (flock on a
lock file in a temporary directory) and the contenders are real processes.
"""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from geochallenge import gpu
from geochallenge.util import PROJECT_ROOT

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
WORKER = os.path.join(PROJECT_ROOT, "geochallenge", "clues", "deepmatch_worker.py")

# Takes the lock, says so on stdout, holds it until a line arrives on stdin (or death).
HOLDER = r"""
import sys
sys.path.insert(0, sys.argv[1])
from geochallenge import gpu
lock = gpu.acquire(0, shared=sys.argv[2] == "shared", wait=float(sys.argv[3]),
                   label="test holder")
print("locked" if lock is not None else "timeout", flush=True)
sys.stdin.readline()
if lock is not None:
    lock.release()
"""

# Enters the exclusive section, logs enter/exit times, leaves; for the overlap check.
SECTION = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
from geochallenge import gpu
with gpu.acquire(0, wait=30, label="section") as lock:
    assert lock.held
    with open(sys.argv[2], "a") as log:
        log.write("enter %d %.6f\n" % (os.getpid(), time.time()))
    time.sleep(0.15)
    with open(sys.argv[2], "a") as log:
        log.write("exit %d %.6f\n" % (os.getpid(), time.time()))
"""

# The matcher worker's real device choice with a fake torch (one 8 GiB GPU, 7 GiB free).
MATCHER = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("deepmatch_worker_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Cuda:
    probes = 0
    def is_available(self):
        return True
    def device_count(self):
        return 1
    def mem_get_info(self, index):
        Cuda.probes += 1  # would create a CUDA context: only allowed under the lock
        return 7 * 1024 ** 3, 8 * 1024 ** 3

class Torch:
    cuda = Cuda()

index, lock = mod.free_gpu(Torch(), wait=float(sys.argv[2]))
print(("cpu" if index is None else "cuda:%d" % index), Cuda.probes, flush=True)
sys.stdin.readline()
"""


class FakeCuda:
    def __init__(self, available=True):
        self.available = available
        self.emptied = 0

    def is_available(self):
        return self.available

    def device_count(self):
        return 1 if self.available else 0

    def empty_cache(self):
        self.emptied += 1


class FakeTorch:
    def __init__(self, available=True):
        self.cuda = FakeCuda(available)


class LockTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.env = mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK_DIR": self.tmp.name,
                                                "GEOCHAL_GPU_MIN_FREE_GB": "6",
                                                "CUDA_VISIBLE_DEVICES": ""})
        self.env.start()
        for key in ("GEOCHAL_GPU_LOCK", "GEOCHAL_GPU_LOCK_WAIT", "GEOCHAL_GPU_LOCK_WAIT_SMALL",
                    gpu.NOTICE_ENV):
            os.environ.pop(key, None)
        self.procs = []

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    stream.close()
        self.env.stop()
        self.tmp.cleanup()

    def spawn(self, script, *args):
        proc = subprocess.Popen([sys.executable, "-c", script, *args], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                cwd=PROJECT_ROOT, env=dict(os.environ))
        self.procs.append(proc)
        return proc

    def holder(self, shared=False, wait=5):
        proc = self.spawn(HOLDER, PROJECT_ROOT, "shared" if shared else "exclusive", str(wait))
        self.assertEqual(proc.stdout.readline().strip(), "locked", proc.stderr.read()
                         if proc.poll() is not None else "")
        return proc

    def matcher(self, wait):
        proc = self.spawn(MATCHER, WORKER, str(wait))
        line = proc.stdout.readline().split()
        self.assertTrue(line, proc.stderr.read() if proc.poll() is not None else "no reply")
        return proc, line[0], int(line[1])

    def free(self, proc):
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(timeout=10)


class TestLockFile(LockTestCase):
    def test_exclusive_sections_never_overlap(self):
        log = os.path.join(self.tmp.name, "sections.log")
        procs = [self.spawn(SECTION, PROJECT_ROOT, log) for _ in range(4)]
        for proc in procs:
            self.assertEqual(proc.wait(timeout=60), 0, proc.stderr.read())
        events = []
        with open(log) as handle:
            for line in handle:
                kind, pid, stamp = line.split()
                events.append((float(stamp), kind, pid))
        events.sort()
        self.assertEqual(len(events), 8)
        inside = None
        for _stamp, kind, pid in events:  # enter, exit, enter, exit ... by the same pid
            if kind == "enter":
                self.assertIsNone(inside, "two processes inside the GPU section at once")
                inside = pid
            else:
                self.assertEqual(inside, pid)
                inside = None

    def test_busy_lock_times_out_with_a_clear_line(self):
        holder = self.holder()
        err = io.StringIO()
        started = time.monotonic()
        with contextlib.redirect_stderr(err):
            lock = gpu.acquire(0, wait=0.4, label="contender")
        waited = time.monotonic() - started
        self.assertIsNone(lock)  # the caller goes to the CPU
        self.assertGreaterEqual(waited, 0.4)
        self.assertLess(waited, 5)
        text = err.getvalue()
        self.assertIn("[gpu] contender: GPU 0 is busy", text)
        self.assertIn(f"held by pid {holder.pid} (test holder)", text)
        self.assertIn("running on the CPU", text)
        self.free(holder)
        with gpu.acquire(0, wait=0, label="contender") as again:
            self.assertTrue(again.held)  # free as soon as the holder let go

    def test_waiter_gets_the_lock_when_the_holder_lets_go(self):
        holder = self.holder()
        waiter = self.spawn(HOLDER, PROJECT_ROOT, "exclusive", "30")
        time.sleep(0.5)
        self.assertIsNone(waiter.poll())  # still waiting, nothing printed
        self.free(holder)
        self.assertEqual(waiter.stdout.readline().strip(), "locked")
        self.assertIn("waiting up to 30s", waiter.stderr.readline())

    def test_small_models_share_but_exclude_the_matcher(self):
        small = self.holder(shared=True)
        with gpu.acquire(0, shared=True, wait=0, label="second small") as other:
            self.assertTrue(other.held)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(gpu.acquire(0, shared=False, wait=0.3, label="matcher"))
        self.free(small)
        exclusive = gpu.acquire(0, wait=0, label="matcher")
        try:
            self.assertTrue(exclusive.held)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertIsNone(gpu.acquire(0, shared=True, wait=0.2, label="small"))
        finally:
            exclusive.release()

    def test_killed_holder_leaves_no_stale_lock(self):
        holder = self.holder()
        holder.send_signal(signal.SIGKILL)
        holder.wait(timeout=10)
        with gpu.acquire(0, wait=2, label="after crash") as lock:
            self.assertTrue(lock.held)

    def test_exception_inside_the_section_releases_the_lock(self):
        with self.assertRaises(RuntimeError):
            with gpu.acquire(0, wait=0, label="failing") as lock:
                self.assertTrue(lock.held)
                raise RuntimeError("CUDA out of memory")
        other = self.spawn(HOLDER, PROJECT_ROOT, "exclusive", "0")
        self.assertEqual(other.stdout.readline().strip(), "locked")

    def test_switched_off_lock_holds_nothing(self):
        holder = self.holder()
        with mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK": "0"}):
            lock = gpu.acquire(0, wait=0, label="unlocked")
        self.assertIsNotNone(lock)  # go ahead as before the lock existed
        self.assertFalse(lock.held)
        self.free(holder)

    def test_wait_knobs_are_clamped(self):
        with mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK_WAIT": "99999",
                                          "GEOCHAL_GPU_LOCK_WAIT_SMALL": "-5"}):
            self.assertEqual(gpu.wait_seconds(), gpu.HEAVY_WAIT_MAX)
            self.assertEqual(gpu.wait_seconds(shared=True), 0.0)
        with mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK_WAIT": "nonsense"}):
            self.assertEqual(gpu.wait_seconds(), gpu.HEAVY_WAIT)
        self.assertEqual(gpu.wait_seconds(shared=True), gpu.SMALL_WAIT)

    def test_lock_is_named_after_the_physical_gpu(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
            self.assertEqual(gpu.device_key(0), "2")
            self.assertEqual(gpu.device_key(1), "3")
        self.assertEqual(gpu.device_key(0, env={"CUDA_VISIBLE_DEVICES": "GPU-ab/c"}),
                         "GPU-ab_c")
        self.assertEqual(gpu.device_key(1, env={}), "1")
        self.assertEqual(os.path.dirname(gpu.lock_path(0)), self.tmp.name)
        self.assertFalse(gpu.maybe_present({"CUDA_VISIBLE_DEVICES": ""}))


class TestMatcherWorker(LockTestCase):
    """deepmatch_worker.free_gpu, the matcher's real device choice, in real processes."""

    def test_second_matcher_falls_back_to_cpu_without_touching_cuda(self):
        first, device, probes = self.matcher(wait=5)
        self.assertEqual((device, probes), ("cuda:0", 1))  # memory checked under the lock
        second, device, probes = self.matcher(wait=0.4)
        self.assertEqual((device, probes), ("cpu", 0))  # no CUDA call without the lock
        self.assertIn("[gpu] matcher: GPU 0 is busy", second.stderr.readline())
        self.free(second)
        self.free(first)
        third, device, _probes = self.matcher(wait=0)
        self.assertEqual(device, "cuda:0")
        self.free(third)

    def test_crashed_matcher_frees_the_gpu(self):
        first, device, _probes = self.matcher(wait=5)
        self.assertEqual(device, "cuda:0")
        first.send_signal(signal.SIGKILL)
        first.wait(timeout=10)
        second, device, _probes = self.matcher(wait=2)
        self.assertEqual(device, "cuda:0")
        self.free(second)

    def test_matcher_waits_for_small_models_too(self):
        small = self.holder(shared=True)
        matcher, device, probes = self.matcher(wait=0.3)
        self.assertEqual((device, probes), ("cpu", 0))
        self.free(matcher)
        self.free(small)

    def test_too_little_free_memory_still_means_cpu(self):
        with mock.patch.dict(os.environ, {"GEOCHAL_GPU_MIN_FREE_GB": "7.5"}):
            proc, device, probes = self.matcher(wait=5)
        self.assertEqual((device, probes), ("cpu", 1))  # checked under the lock, then let go
        with gpu.acquire(0, wait=0, label="next") as lock:
            self.assertTrue(lock.held)
        self.free(proc)

    def test_waiting_line_reaches_the_parents_stderr(self):
        # deepmatch.Worker pipes the worker's stderr; the GPU line must still show.
        stub = os.path.join(self.tmp.name, "stub_worker.py")
        with open(stub, "w") as handle:
            handle.write(
                "import json, os, sys\n"
                f"sys.path.insert(0, {PROJECT_ROOT!r})\n"
                "from geochallenge import gpu\n"
                "fd = gpu._NOTICE_FD\n"
                "gpu.notice('[gpu] matcher: GPU 0 is busy (test)')\n"
                "leaked = gpu.NOTICE_ENV in os.environ\n"
                "gpu.close_notice()\n"
                "try:\n"
                "    os.fstat(fd)\n"
                "    closed = False\n"
                "except (OSError, TypeError):\n"
                "    closed = fd is not None\n"
                "for line in sys.stdin:\n"
                "    print(json.dumps({'ok': True, 'leaked': leaked, 'closed': closed}),\n"
                "          flush=True)\n"
                "    break\n")
        driver = (
            "import sys\n"
            "from unittest import mock\n"
            "from geochallenge.clues import deepmatch\n"
            "with mock.patch.object(deepmatch, 'WORKER', sys.argv[1]), \\\n"
            "        mock.patch.object(deepmatch, 'venv_python', return_value=sys.executable):\n"
            "    worker = deepmatch.Worker()\n"
            "    print(worker.request({'op': 'load'}, timeout=30))\n"
            "    worker.kill()\n")
        proc = subprocess.run([sys.executable, "-c", driver, stub], capture_output=True,
                              text=True, timeout=60, cwd=PROJECT_ROOT, env=dict(os.environ))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[gpu] matcher: GPU 0 is busy (test)", proc.stderr)
        self.assertIn("'leaked': False", proc.stdout)  # grandchildren never get the number
        self.assertIn("'closed': True", proc.stdout)  # let go once the GPU choice is made


class TestSmallModels(LockTestCase):
    def test_streetclip_shares_with_small_models_and_yields_to_the_matcher(self):
        from geochallenge.clues import country_worker
        small = self.holder(shared=True)
        try:
            self.assertEqual(country_worker._device(FakeTorch(), wait=0), "cuda:0")
        finally:
            country_worker.GPU_LOCK.release()
        self.free(small)
        heavy = self.holder()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(country_worker._device(FakeTorch(), wait=0.3), "cpu")
        self.assertIsNone(country_worker.GPU_LOCK)
        self.assertEqual(country_worker._device(FakeTorch(available=False)), "cpu")
        self.free(heavy)

    def test_geoclip_holds_the_lock_only_while_it_runs(self):
        from geochallenge import prior
        torch = FakeTorch()
        with mock.patch.object(prior, "_torch", return_value=torch):
            with prior._device() as device:
                self.assertEqual(device, "cuda")
                prior._MODELS["cuda"] = object()  # as if GeoCLIP sat in VRAM
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertIsNone(gpu.acquire(0, wait=0.2, label="matcher"))
            self.assertNotIn("cuda", prior._MODELS)  # evicted before the lock went
            self.assertEqual(torch.cuda.emptied, 1)
            with gpu.acquire(0, wait=0, label="matcher") as lock:
                self.assertTrue(lock.held)
            heavy = self.holder()
            with mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK_WAIT_SMALL": "0.3"}), \
                    contextlib.redirect_stderr(io.StringIO()):
                with prior._device() as device:
                    self.assertEqual(device, "cpu")
            self.free(heavy)
            with self.assertRaises(ValueError):  # a failing prior still lets go
                with prior._device():
                    raise ValueError("bad image")
            with gpu.acquire(0, wait=0, label="matcher") as lock:
                self.assertTrue(lock.held)


class TestCrestline(LockTestCase):
    def setUp(self):
        super().setUp()
        from geochallenge.providers import crestline
        self.crestline = crestline
        root = self.tmp.name
        self.patches = [mock.patch.object(crestline, "GC", root),
                        mock.patch.object(crestline, "MAPS", os.path.join(root, "maps")),
                        mock.patch.object(crestline, "XDG", os.path.join(root, "xdg")),
                        mock.patch.object(gpu, "maybe_present", return_value=True)]
        for patch in self.patches:
            patch.start()
        self.calls = []

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        super().tearDown()

    def fake_run(self, command, **kwargs):
        probe = gpu._try(0, False, "probe")  # one silent attempt
        self.calls.append({"command": command, "pass_fds": kwargs.get("pass_fds"),
                           "locked": probe is None})
        if probe is not None:
            probe.release()
        if "--out" in command:
            out = command[command.index("--out") + 1]
            with open(os.path.join(out, "result.json"), "w") as handle:
                json.dump({"candidates": []}, handle)
        return subprocess.CompletedProcess(command, 0)

    def test_crestline_runs_under_the_lock_and_releases_it(self):
        with mock.patch.object(self.crestline.subprocess, "run", self.fake_run):
            self.crestline.locate("q.jpg", (45.0, 6.0, 45.1, 6.1))
        self.assertEqual(len(self.calls), 2)  # map build, then locate
        for call in self.calls:
            self.assertTrue(call["locked"])  # the GPU was ours during both runs
            self.assertEqual(len(call["pass_fds"]), 1)  # the child shares the lock
            self.assertNotIn("--device", call["command"])
        with gpu.acquire(0, wait=0, label="after") as lock:
            self.assertTrue(lock.held)

    def test_busy_gpu_sends_crestline_to_the_cpu(self):
        holder = self.holder()
        with mock.patch.object(self.crestline.subprocess, "run", self.fake_run), \
                mock.patch.dict(os.environ, {"GEOCHAL_GPU_LOCK_WAIT": "0.3"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.crestline.locate("q.jpg", (45.0, 6.0, 45.1, 6.1))
        self.assertIn("[gpu] Crestline", err.getvalue())
        self.assertEqual(len(self.calls), 2)
        for call in self.calls:  # map build and locate both
            self.assertEqual(call["command"][-2:], ["--device", "cpu"])
            self.assertEqual(call["pass_fds"], ())
        self.free(holder)

    def test_failed_crestline_run_releases_the_lock(self):
        def failing(command, **kwargs):
            return subprocess.CompletedProcess(command, 1)

        with mock.patch.object(self.crestline.subprocess, "run", failing):
            with self.assertRaises(RuntimeError):
                self.crestline.locate("q.jpg", (45.0, 6.0, 45.1, 6.1))
        with gpu.acquire(0, wait=0, label="after") as lock:
            self.assertTrue(lock.held)

    def test_killed_parent_leaves_the_lock_with_running_crestline(self):
        log = os.path.join(self.tmp.name, "run.log")
        child = ("import os, sys, time\n"
                 "print(os.getpid(), flush=True)\n"
                 "time.sleep(60)\n")
        parent = (
            "import sys\n"
            "from geochallenge import gpu\n"
            "from geochallenge.providers import crestline\n"
            "lock = gpu.acquire(0, wait=5, label='Crestline')\n"
            "crestline._run([sys.executable, '-c', sys.argv[1]], sys.argv[2], lock)\n")
        proc = self.spawn(parent, child, log)
        pid = None
        deadline = time.monotonic() + 30
        while pid is None and time.monotonic() < deadline:
            time.sleep(0.05)
            if os.path.exists(log):
                lines = open(log).read().split("\n")
                pid = next((int(line) for line in lines[1:] if line.strip().isdigit()), None)
        self.assertIsNotNone(pid, "the Crestline stand-in never started")
        try:
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=10)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertIsNone(gpu.acquire(0, wait=0.2, label="matcher"))
        finally:
            os.kill(pid, signal.SIGKILL)
        with gpu.acquire(0, wait=5, label="matcher") as lock:
            self.assertTrue(lock.held)


if __name__ == "__main__":
    unittest.main()
