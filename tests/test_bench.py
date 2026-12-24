"""Benchmark harness: deterministic set builds, a resumable runner, exact scoring.

Everything runs in a temporary root with synthetic sets, a stub agent and made-up answers.
"""
import datetime
import io
import json
import math
import os
import random
import shutil
import sys
import tarfile
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from geochallenge import util
from geochallenge.bench import build, run, score, sets
from geochallenge.bench.__main__ import main as bench_main

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()


def jpeg(color=(90, 120, 150), size=(32, 24), exif=False, comment=None):
    from PIL import Image
    image = Image.new("RGB", size, color)
    out = io.BytesIO()
    kwargs = {}
    if exif:
        data = Image.Exif()
        data[0x010F] = "SecretCam"  # Make
        kwargs["exif"] = data.tobytes()
    if comment:
        kwargs["comment"] = comment
    image.save(out, "JPEG", **kwargs)
    return out.getvalue()


def quiet(*_args, **_kwargs):
    pass


# --- build ------------------------------------------------------------------------------

def osv_meta(key, lat, lon, country, land_cover):
    return {"latitude": lat, "longitude": lon, "country": country, "land_cover": land_cover,
            "region": "R", "city": "C", "sequence": f"seq{key}", "id": key,
            "creator_username": "someone", "unused_array": [1, 2]}


def write_shard(path, metas):
    with tarfile.open(path, "w") as tar:
        for key, meta in metas.items():
            for ext, data in (("json", json.dumps(meta).encode()), ("jpg", jpeg()),
                              ("street_clip.npy", b"\x93NUMPY")):
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def synthetic_records(count=90, seed=7):
    rng = random.Random(seed)
    records = []
    for i in range(count):
        lon = rng.choice([-100.0, -60.0, 10.0, 40.0, 100.0, 140.0]) + rng.random()
        records.append((f"{100000000 + i}", osv_meta(f"{100000000 + i}",
                                                     round(rng.uniform(-50, 60), 6),
                                                     round(lon, 6), f"C{i % 9}",
                                                     rng.choice([1, 2, 4]))))
    return records


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_osv_order_is_deterministic_capped_and_round_robin(self):
        records = synthetic_records()
        first = build.osv_order(records, random.Random(build.SEED))
        again = build.osv_order(list(reversed(records)), random.Random(build.SEED))
        self.assertEqual([key for key, _ in first], [key for key, _ in again])
        countries = [meta["country"] for _, meta in first]
        self.assertTrue(all(countries.count(c) <= build.OSV_COUNTRY_CAP for c in countries))
        strata = {build.osv_stratum(meta) for _, meta in records}
        head = [build.osv_stratum(meta) for _, meta in first[:len(strata)]]
        self.assertEqual(len(set(head)), len(strata))  # a prefix covers every stratum
        other = build.osv_order(records, random.Random(1))
        self.assertNotEqual([key for key, _ in first], [key for key, _ in other])

    def test_osv_build_from_synthetic_shards(self):
        records = synthetic_records(60)
        shards = {}
        for i in range(3):
            path = os.path.join(self.root, f"shard{i}.tar")
            write_shard(path, dict(records[i * 20:(i + 1) * 20]))
            shards[f"test/{i:04d}.tar"] = path
        lines = []
        kwargs = dict(root=self.root, n=6, log=lines.append, shard_names=list(shards),
                      download=shards.get)
        self.assertEqual(build.build_osv5m(**kwargs), [])
        self.assertTrue(any(line.startswith("[build] pool: 40 records") for line in lines))
        self.assertTrue(any(line.startswith("[build] selected: ") for line in lines))
        images = sets.load_set("osv5m", self.root)
        self.assertEqual(list(images), [f"s{i:02d}" for i in range(6)])
        with open(sets.truth_path("osv5m", self.root)) as handle:
            truth = json.load(handle)
        self.assertEqual(set(truth), set(images))
        first = truth["s00"]
        self.assertIn("lat", first)
        self.assertNotIn("latitude", first)
        self.assertNotIn("unused_array", first)
        self.assertEqual(first["licence"], "CC BY-SA 4.0")
        self.assertIn(first["source_id"], first["attribution"])
        self.assertFalse(os.path.exists(sets.raw_dir("osv5m", self.root)))
        for name in os.listdir(os.path.join(sets.set_dir("osv5m", self.root), "images")):
            with open(os.path.join(sets.set_dir("osv5m", self.root), "images", name),
                      "rb") as handle:
                self.assertEqual(build.metadata_problems(handle.read()), [])
        with self.assertRaises(build.BuildError):  # frozen
            build.build_osv5m(**kwargs)
        build.build_osv5m(force=True, **kwargs)
        with open(sets.truth_path("osv5m", self.root)) as handle:
            again = json.load(handle)
        self.assertEqual([truth[s]["source_id"] for s in sorted(truth)],
                         [again[s]["source_id"] for s in sorted(again)])
        self.assertEqual(build.check_set("osv5m", self.root, log=quiet), [])

    def test_osv_build_refuses_unknown_record_keys(self):
        path = os.path.join(self.root, "shard.tar")
        write_shard(path, {"1234567": {"lat_deg": 1.0, "country": "X"}})
        with self.assertRaises(build.BuildError) as caught:
            build.build_osv5m(root=self.root, n=1, log=quiet, shard_names=["a.tar", "b.tar"],
                              download=lambda name: path)
        self.assertIn("unexpected record keys", str(caught.exception))
        self.assertFalse(os.path.exists(sets.raw_dir("osv5m", self.root)))  # failed: gone too

    def test_a_set_that_fails_its_leak_check_is_removed(self):
        records = synthetic_records(40)
        shards = {}
        for i in range(2):
            path = os.path.join(self.root, f"shard{i}.tar")
            write_shard(path, dict(records[i * 20:(i + 1) * 20]))
            shards[f"test/{i:04d}.tar"] = path
        kwargs = dict(root=self.root, n=4, log=quiet, shard_names=list(shards),
                      download=shards.get)
        with mock.patch.object(build, "leak_problems", return_value=["images/s00.jpg: x"]):
            self.assertEqual(build.build_osv5m(**kwargs), ["images/s00.jpg: x"])
        self.assertFalse(os.path.exists(sets.set_dir("osv5m", self.root)))
        self.assertFalse(os.path.exists(sets.truth_path("osv5m", self.root)))
        self.assertFalse(os.path.exists(sets.raw_dir("osv5m", self.root)))
        with self.assertRaises(FileNotFoundError):
            sets.load_set("osv5m", self.root)
        self.assertEqual(build.build_osv5m(**kwargs), [])  # not "frozen": a rebuild works
        self.assertEqual(len(sets.load_set("osv5m", self.root)), 4)

    def test_frengor_parse(self):
        good = build.frengor_parse("train/FR/FR_48.8566_2.3522_ab_c-D_e9_2019-05.jpg")
        self.assertEqual((good["lat"], good["lon"], good["country"], good["panoid"],
                          good["date"]), (48.8566, 2.3522, "FR", "ab_c-D_e9", "2019-05"))
        self.assertIsNone(build.frengor_parse("train/FR/FR_48.8_2.3_abc_2019-05-360.jpg"))
        self.assertIsNone(build.frengor_parse("train/FR/FR_148.8_2.3_abc_2019-05.jpg"))
        self.assertIsNone(build.frengor_parse("train/FR/DE_48.8_2.3_abc_2019-05.jpg"))
        self.assertIsNone(build.frengor_parse("train/metadata.csv"))
        self.assertEqual(build.frengor_parse("train/AR/AR_-34.6_-58.4_x_2020-01.jpg")["lon"],
                         -58.4)

    def frengor_listing(self):
        rng = random.Random(3)
        listing = ["README.md", "train/metadata.csv"]
        for country in ("AR", "BR", "CL", "DE", "FR", "JP", "KE", "NZ"):
            for k in range(4):
                lat, lon = round(rng.uniform(-40, 40), 5), round(rng.uniform(-120, 120), 5)
                stem = f"train/{country}/{country}_{lat}_{lon}_pano{country}{k}_x-y_2021-0{k + 1}"
                listing += [stem + ".jpg", stem + "-360.jpg"]
        return listing

    def test_frengor_select_is_deterministic_one_per_country(self):
        listing = self.frengor_listing()
        first = build.frengor_select(listing, 5, random.Random(build.SEED))
        again = build.frengor_select(list(reversed(listing)), 5, random.Random(build.SEED))
        self.assertEqual([item["source_file"] for item in first],
                         [item["source_file"] for item in again])
        self.assertEqual(len({item["country"] for item in first}), 5)
        self.assertTrue(all("-360" not in item["source_file"] for item in first))
        with self.assertRaises(build.BuildError):
            build.frengor_select(listing, 9, random.Random(1))

    def test_frengor_build_strips_metadata_and_names(self):
        fetched = []

        def fetch(path):
            fetched.append(path)
            return jpeg(exif=True, comment=b"taken at " + path.encode())
        problems = build.build_frengor(root=self.root, n=4, log=quiet,
                                       listing=self.frengor_listing(), fetch=fetch)
        self.assertEqual(problems, [])
        self.assertEqual(len(fetched), 4)
        folder = sets.set_dir("frengor", self.root)
        self.assertEqual(sorted(os.listdir(folder)), ["images", "index.json"])
        with open(os.path.join(folder, "index.json")) as handle:
            self.assertEqual(json.load(handle), {"set": "frengor", "count": 4,
                                                 "ids": ["s00", "s01", "s02", "s03"]})
        with open(sets.truth_path("frengor", self.root)) as handle:
            truth = json.load(handle)
        self.assertEqual({truth[sid]["source_file"] for sid in truth}, set(fetched))
        self.assertTrue(all(truth[sid]["panoid"].startswith("pano") for sid in truth))

    def test_reencode_drops_exif_and_comment(self):
        original = jpeg(exif=True, comment=b"hello")
        self.assertTrue(build.metadata_problems(original))
        self.assertEqual(build.metadata_problems(build.reencode(original)), [])

    def test_leak_check_names_problems_without_values(self):
        record = {"lat": 12.345678, "lon": -45.678912, "source_id": "998877665544"}
        build.write_set("toy", self.root, [(jpeg(), record)], {"seed": 1}, log=quiet)
        folder = sets.set_dir("toy", self.root)
        self.assertEqual(build.leak_problems(folder, {"s00": record}), [])
        with open(os.path.join(folder, "notes.txt"), "w") as handle:
            handle.write("near 12.3457, id 998877665544")
        with open(os.path.join(folder, "index.json"), "w") as handle:
            json.dump({"set": "toy", "ids": ["s00"], "lat": 1}, handle)
        problems = build.leak_problems(folder, {"s00": record})
        text = " ".join(problems)
        self.assertIn("unexpected file notes.txt", text)
        self.assertIn("notes.txt contains a coordinate or source id", text)
        self.assertIn("index.json mentions lat/lon", text)
        self.assertNotIn("12.34", text)
        self.assertNotIn("998877665544", text)


# --- run --------------------------------------------------------------------------------

STUB = r'''
import json, os, sys, time
args = sys.argv[1:]
query, out = args[0], args[args.index("--out") + 1]
folder = os.path.dirname(query)
sid = os.path.basename(folder)
plan = json.load(open(os.environ["STUB_PLAN"]))
mode = plan.get(sid, "lead")
with open(os.environ["STUB_CALLS"], "a") as handle:
    handle.write(json.dumps({"sid": sid, "argv": args,
                             "cache": os.environ.get("GEOCHALLENGE_CACHE"),
                             "cwd": os.getcwd()}) + "\n")
os.makedirs(out, exist_ok=True)
trace = open(os.path.join(out, "trace.jsonl"), "w")
def record(entry):
    trace.write(json.dumps(entry) + "\n"); trace.flush()
record({"step": 0, "phase": "prelude", "command": "exif " + query, "seconds": 0.1})
print("[0] exif", file=sys.stderr)
if mode == "sleep":
    record({"step": 1, "phase": "thought", "backend": "claude", "model": "m"})
    time.sleep(60)
if mode == "crash":
    print(json.dumps({"error": "boom"})); sys.exit(1)
if mode == "stray":  # a worker left behind, as a GPU worker could be
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(os.path.join(folder, "stray.pid"), "w").write(str(child.pid))
if mode == "quota":
    record({"step": 1, "phase": "llm_error", "error": "LLMError: free usage limit"})
    record({"step": 2, "phase": "llm_error", "error": "LLMError: free usage limit"})
    final = {"verdict": "LEAD", "location": {"lat": 1.0, "lon": 2.0, "uncertainty_km": 750},
             "thought": "LLM failed twice: every OpenCode model is rate-limited after 2 "
                        "waits: no model left", "steps": 3}
else:
    record({"step": 1, "phase": "thought", "backend": "claude", "model": "m",
            "cost_usd": 0.01, "command": "x"})
    record({"step": 2, "phase": "final", "backend": "claude", "model": "m", "cost_usd": 0.02,
            "verdict": "LEAD"})
    final = {"verdict": "LEAD", "location": {"lat": 1.0, "lon": 2.0, "uncertainty_km": 25},
             "steps": 3, "seconds": 0.5, "brain_cost_usd": 0.03}
json.dump(final, open(os.path.join(out, "final.json"), "w"))
print("tool chatter on stdout")
print(json.dumps(final))
'''


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.root = self.tmp.name
        bench = os.path.join(self.root, "runs", "bench")
        os.makedirs(bench)
        for i in range(3):
            with open(os.path.join(bench, f"s{i:02d}.jpg"), "wb") as handle:
                handle.write(jpeg((i * 40, 80, 120)))
        self.stub = os.path.join(self.root, "stub_agent.py")
        with open(self.stub, "w") as handle:
            handle.write(STUB)
        self.plan_path = os.path.join(self.root, "plan.json")
        self.calls_path = os.path.join(self.root, "calls.jsonl")
        self.set_plan({})
        self.env = mock.patch.dict(os.environ, {"STUB_PLAN": self.plan_path,
                                                "STUB_CALLS": self.calls_path})
        self.env.start()
        self.lines = []

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def set_plan(self, plan):
        with open(self.plan_path, "w") as handle:
            json.dump(plan, handle)

    def calls(self):
        try:
            with open(self.calls_path) as handle:
                return [json.loads(line) for line in handle]
        except OSError:
            return []

    def run_bench(self, **kwargs):
        kwargs.setdefault("llm", "claude")
        kwargs.setdefault("max_seconds", 60)
        kwargs.setdefault("opencode_log", None)
        return run.run_bench("dev", kwargs.pop("name", "r1"), root=self.root,
                             agent_base=[sys.executable, self.stub], log=self.lines.append,
                             **kwargs)

    def test_layout_manifest_cache_and_resume(self):
        self.assertEqual(self.run_bench(model="haiku", max_steps=7), 0)
        folder = sets.run_dir("r1", self.root)
        images = sets.load_set("dev", self.root)
        names = {sid: run.query_name(images[sid]) for sid in images}
        self.assertEqual(len(set(names.values())), 3)  # one name per image, never query.jpg
        for sid in ("s00", "s01", "s02"):
            self.assertRegex(names[sid], r"^query_[0-9a-f]{16}\.jpg$")
            for name in (names[sid], "final.json", "agent.log", "timing.txt",
                         "agent/trace.jsonl"):
                self.assertTrue(os.path.exists(os.path.join(folder, sid, name)), name)
            self.assertEqual(run.query_files(os.path.join(folder, sid)), [names[sid]])
            self.assertEqual(run.image_state(os.path.join(folder, sid)), "done")
        with open(os.path.join(folder, "s00", "final.json")) as handle:
            self.assertEqual(json.load(handle)["verdict"], "LEAD")  # past the stdout chatter
        with open(os.path.join(folder, "s00", "timing.txt")) as handle:
            timing = handle.read()
        self.assertRegex(timing, r"START .* commit \S+ dirty=[01]\nEND .* EXIT=0 "
                                 r"WALL_SECONDS=[\d.]+ TIMEOUT=0\n")
        calls = self.calls()
        self.assertEqual([call["sid"] for call in calls], ["s00", "s01", "s02"])
        argv = calls[0]["argv"]
        self.assertEqual(argv[0], os.path.join(folder, "s00", names["s00"]))
        self.assertEqual(argv[argv.index("--out") + 1], os.path.join(folder, "s00", "agent"))
        for option, value in (("--max-seconds", "60"), ("--max-steps", "7"),
                              ("--llm", "claude"), ("--model", "haiku")):
            self.assertEqual(argv[argv.index(option) + 1], value)
        self.assertFalse(any("truth" in token for token in argv))
        self.assertEqual(calls[0]["cache"], sets.run_cache("r1", self.root))
        self.assertEqual(calls[0]["cwd"], util.PROJECT_ROOT)
        # the machine's Overpass marks, back-offs and counts are shared, not reset per run
        link = os.path.join(sets.run_cache("r1", self.root), "overpass")
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.path.realpath(link),
                         os.path.realpath(os.path.join(self.root, ".cache", "overpass")))
        with open(os.path.join(folder, "manifest.json")) as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["set"], "dev")
        session = manifest["sessions"][0]
        self.assertIn("commit", session)
        self.assertIn("dirty", session)
        self.assertEqual((session["status"], session["first_look"]), ("complete", "sonnet"))
        self.assertEqual(session["args"]["max_steps"], 7)
        self.assertTrue(session["started"] and session["ended"])
        # resume: nothing left to run, a second session is recorded
        self.assertEqual(self.run_bench(model="haiku", max_steps=7), 0)
        self.assertEqual(len(self.calls()), 3)
        with open(os.path.join(folder, "manifest.json")) as handle:
            self.assertEqual(len(json.load(handle)["sessions"]), 2)

    def test_quota_failure_stops_and_rerun_resumes(self):
        self.set_plan({"s01": "quota"})
        self.assertEqual(self.run_bench(), run.EXIT_STOPPED)
        self.assertEqual([call["sid"] for call in self.calls()], ["s00", "s01"])
        folder = sets.run_dir("r1", self.root)
        self.assertEqual(run.image_state(os.path.join(folder, "s01")), "failed")
        self.assertFalse(os.path.exists(run.quota_marker_path(self.root)))  # claude brain
        self.set_plan({})
        self.assertEqual(self.run_bench(), 0)
        self.assertEqual([call["sid"] for call in self.calls()], ["s00", "s01", "s01", "s02"])
        self.assertTrue(os.path.isdir(os.path.join(folder, "s01", "attempt-1", "agent")))
        self.assertEqual(len(run.query_files(os.path.join(folder, "s01", "attempt-1"))), 1)
        self.assertEqual(len(run.query_files(os.path.join(folder, "s01"))), 1)
        self.assertEqual(run.image_state(os.path.join(folder, "s01")), "done")

    def test_two_failures_in_a_row_stop_the_run(self):
        self.set_plan({"s00": "crash", "s01": "crash"})
        # a crash is no brain failure: the run goes on, then exits non-zero (not "complete")
        self.assertEqual(self.run_bench(), run.EXIT_INCOMPLETE)
        self.assertEqual(len(self.calls()), 3)
        folder = sets.run_dir("r1", self.root)
        with open(os.path.join(folder, "manifest.json")) as handle:
            status = json.load(handle)["sessions"][0]["status"]
        self.assertTrue(status.startswith("incomplete: 2 of 3 selected images not done "
                                          "(s00, s01)"), status)
        self.assertEqual(run.image_state(os.path.join(folder, "s00")), "todo")
        with open(os.path.join(folder, "s00", "final.json")) as handle:
            self.assertEqual(json.load(handle), {"verdict": None, "error": "boom",
                                                 "exit_code": 1})
        with mock.patch.object(run, "is_quota", return_value=False):
            self.set_plan({"s00": "quota", "s01": "quota"})
            self.assertEqual(self.run_bench(name="r2"), run.EXIT_STOPPED)
        self.assertEqual([call["sid"] for call in self.calls()[3:]], ["s00", "s01"])

    def test_outer_timeout_kills_the_agent_and_records_none(self):
        self.set_plan({"s00": "sleep"})
        began = time.time()
        self.assertEqual(self.run_bench(only="s00", outer_timeout=1.5), 0)
        self.assertLess(time.time() - began, 30)
        folder = os.path.join(sets.run_dir("r1", self.root), "s00")
        with open(os.path.join(folder, "final.json")) as handle:
            final = json.load(handle)
        self.assertEqual((final["verdict"], final["timeout"]), ("NONE", True))
        with open(os.path.join(folder, "timing.txt")) as handle:
            self.assertIn("TIMEOUT=1", handle.read())
        self.assertEqual(run.image_state(folder), "done")

    def test_workers_left_behind_are_ended(self):
        self.set_plan({"s00": "stray"})
        self.assertEqual(self.run_bench(only="s00"), 0)
        with open(os.path.join(sets.run_dir("r1", self.root), "s00", "stray.pid")) as handle:
            pid = int(handle.read())

        def alive():
            try:
                with open(f"/proc/{pid}/stat") as handle:
                    return handle.read().split(")")[-1].split()[0] != "Z"
            except OSError:
                return False
        deadline = time.time() + 10
        while alive() and time.time() < deadline:
            time.sleep(0.1)
        self.assertFalse(alive())

    def test_preflight_refuses_opencode_with_a_fresh_quota_error(self):
        run.write_quota_marker(self.root, "old", "s05", "free usage limit")
        self.assertEqual(self.run_bench(llm=None), run.EXIT_REFUSED)
        self.assertEqual(self.calls(), [])
        self.assertTrue(any("refused" in line for line in self.lines))
        self.assertEqual(self.run_bench(llm=None, agent_args="--llm claude", only="s00"), 0)
        self.assertEqual(self.run_bench(llm=None, ignore_quota=True, only="s01",
                                        name="r3"), 0)
        self.assertEqual(len(self.calls()), 2)
        old = time.time() - 20 * 3600
        run.write_quota_marker(self.root, "old", "s05", "free usage limit", now=old)
        self.assertEqual(self.run_bench(llm=None, only="s02", name="r4"), 0)

    def test_opencode_log_quota_time(self):
        path = os.path.join(self.root, "opencode.log")
        with open(path, "w") as handle:
            handle.write("timestamp=2026-12-10T08:00:00.000Z level=INFO message=ok\n"
                         "timestamp=2026-12-10T09:38:31.499Z level=ERROR cause=\"AI.Error: "
                         "Free usage limit reached. Free models work\"\n")
        stamp = run.last_opencode_quota(path)
        self.assertEqual(stamp, datetime.datetime(2026, 12, 10, 9, 38, 31, 499000,
                                                  tzinfo=datetime.timezone.utc).timestamp())
        fresh, text = run.quota_status(self.root, now=stamp + 3600, log_path=path)
        self.assertTrue(fresh)
        self.assertIn("1.0 h ago", text)
        self.assertTrue(run.quota_status(self.root, now=stamp + 14.5 * 3600, log_path=path)[0])
        self.assertFalse(run.quota_status(self.root, now=stamp + 15.5 * 3600,
                                          log_path=path)[0])

    def test_the_agent_cli_accepts_the_runner_command(self):
        from geochallenge import cli
        command = run.agent_command("/r/s00/query.jpg", "/r/s00/agent", 1500, 12, "claude",
                                    "haiku", "--text-only --prelude exif,ocr")
        self.assertEqual(command[1:4], ["-m", "geochallenge", "agent"])
        args = cli.build_parser().parse_args(command[3:])
        self.assertEqual((args.image, args.out, args.max_seconds, args.max_steps, args.llm,
                          args.model, args.text_only, args.prelude),
                         ("/r/s00/query.jpg", "/r/s00/agent", 1500.0, 12, "claude", "haiku",
                          True, "exif,ocr"))

    def test_agent_args_and_brain(self):
        self.assertEqual(run.brain_kind(None, ""), "opencode")
        self.assertEqual(run.brain_kind(None, "--llm=claude --text-only"), "claude")
        self.assertEqual(run.brain_kind("command:my-llm", ""), "command")
        for bad in ("--out x", "--max-steps 3", "--prelude /x/truth.json",
                    # argparse would expand these abbreviations past the guards
                    "--max-st 50", "--max-sec=9000", "--ou /tmp/x", "--ll opencode",
                    "--mod x", "--no-such-option", "--text-only -- extra.jpg"):
            with self.assertRaises(ValueError, msg=bad):
                run.agent_tokens(bad)
        with self.assertRaisesRegex(ValueError, "abbreviation of --max-seconds, --max-steps"):
            run.agent_tokens("--max-s 3")
        with self.assertRaises(ValueError):
            run.brain_kind(None, "--ll opencode")  # never past the quota preflight
        self.assertEqual(run.agent_tokens("--text-only --prelude=exif,ocr --llm-timeout 9"),
                         ["--text-only", "--prelude=exif,ocr", "--llm-timeout", "9"])
        with self.assertRaises(ValueError):
            run.brain_kind("claude", "--llm opencode")
        for brain, agent_args, model in (
                ("claude", "", "sonnet"), ("claude", "--look none", None), ("opencode", "", None),
                ("claude", "--look opus", "opus"), ("claude", "--text-only", None)):
            self.assertEqual(run.first_look(brain, agent_args), model, (brain, agent_args))
        env = run.child_env("/c", base={"A": "1", "LEAK": "/r/runs/bench_truth/x"})
        self.assertNotIn("LEAK", env)
        self.assertEqual(env["GEOCHALLENGE_CACHE"], "/c")
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], util.PROJECT_ROOT)

    def test_dry_run_prints_the_plan_and_runs_nothing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            status = bench_main(["--root", self.root, "run", "--set", "dev", "--name", "p",
                                 "--llm", "claude", "--limit", "2", "--dry-run"])
        self.assertEqual(status, 0)
        text = out.getvalue()
        self.assertIn("2 selected, 0 done, 2 to run", text)
        self.assertIn("outer timeout 1800 s", text)
        self.assertIn("first look sonnet", text)  # its answer is part of what a run measures
        self.assertEqual(self.calls(), [])
        self.assertFalse(os.path.exists(sets.run_dir("p", self.root)))
        self.assertFalse(os.path.exists(sets.run_cache("p", self.root)))

    def test_plan_warns_about_missing_helpers_and_opencode_exposure(self):
        with mock.patch.object(run, "missing_helpers", return_value=["venv_ocr"]):
            self.assertEqual(self.run_bench(dry_run=True), 0)
        self.assertTrue(any("WARNING" in line and "lacks venv_ocr (the ocr prelude tool)"
                            in line for line in self.lines))
        self.assertEqual(run.missing_helpers(self.root), ["venv_ocr", "venv_geo"])
        for name in ("venv_ocr", "venv_geo"):
            os.makedirs(os.path.join(self.root, name, "bin"))
            open(os.path.join(self.root, name, "bin", "python"), "w").close()
        self.assertEqual(run.missing_helpers(self.root), [])
        # an opencode brain is told about raw downloads and scored runs it could read
        os.makedirs(sets.raw_dir("osv5m", self.root))
        os.makedirs(sets.run_dir("old", self.root))
        open(os.path.join(sets.run_dir("old", self.root), "summary.json"), "w").close()
        self.lines.clear()
        self.assertEqual(self.run_bench(llm=None, dry_run=True), 0)
        warning = next(line for line in self.lines if "file tools cannot be disabled" in line)
        self.assertIn("benchsets_raw", warning)
        self.assertIn("1 scored run(s)", warning)

    def test_an_older_run_cache_keeps_its_own_overpass_folder(self):
        cache = sets.run_cache("r1", self.root)
        os.makedirs(os.path.join(cache, "overpass"))
        notes = run.share_machine_state(cache, self.root)
        self.assertEqual(len(notes), 1)
        self.assertFalse(os.path.islink(os.path.join(cache, "overpass")))
        self.assertEqual(run.share_machine_state(sets.run_cache("r2", self.root), self.root),
                         [])
        self.assertEqual(run.share_machine_state(sets.run_cache("r2", self.root), self.root),
                         [])  # linked already

    def test_select(self):
        self.assertEqual(sets.select(["s00", "s01", "s02"], only="s02,s00"), ["s00", "s02"])
        self.assertEqual(sets.select(["s00", "s01", "s02"], limit=2), ["s00", "s01"])
        with self.assertRaises(ValueError):
            sets.select(["s00"], only="s09")
        with self.assertRaises(ValueError):
            sets.run_dir("../x", self.root)


# --- score ------------------------------------------------------------------------------

BASE_LAT, BASE_LON = 12.345678, 45.678912


def east(km):
    """A point ``km`` east of the base answer along its parallel (approximately)."""
    return BASE_LAT, BASE_LON + km / (111.32 * math.cos(math.radians(BASE_LAT)))


class TestScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.root = self.tmp.name
        bench = os.path.join(self.root, "runs", "bench")
        os.makedirs(bench)
        self.truth = {}
        for i in range(11):
            with open(os.path.join(bench, f"s{i:02d}.jpg"), "wb") as handle:
                handle.write(b"\xff\xd8")
            self.truth[f"s{i:02d}"] = {"lat": BASE_LAT, "lon": BASE_LON, "yaw": 0,
                                       "region": "R", "panoid": "P", "dates": [],
                                       "labels": []}
        self.truth["s01"]["country"] = "AA"
        os.makedirs(sets.truth_dir("dev", self.root))
        with open(sets.truth_path("dev", self.root), "w") as handle:
            json.dump(self.truth, handle)

    def tearDown(self):
        self.tmp.cleanup()

    def image(self, run_name, sid, verdict, km=None, radius=None, calls=2, tools=(),
              thought=None, kind=None, log="", cost=0.0):
        folder = os.path.join(sets.run_dir(run_name, self.root), sid)
        os.makedirs(os.path.join(folder, "agent"))
        set_image = os.path.join(self.root, "runs", "bench", sid + ".jpg")
        shutil.copyfile(set_image, os.path.join(folder, run.query_name(set_image)))
        location = {}
        evidence = []
        if km is not None:
            lat, lon = east(km)
            location = {"name": "x", "lat": lat, "lon": lon}
            if radius is not None:
                location["uncertainty_km"] = radius
            if kind:
                evidence.append({"kind": kind, "lat": lat, "lon": lon})
        final = {"verdict": verdict, "location": location, "steps": 9, "seconds": 100.0,
                 "evidence": evidence, "brain_cost_usd": cost}
        if thought:
            final["thought"] = thought
        with open(os.path.join(folder, "final.json"), "w") as handle:
            json.dump(final, handle)
        with open(os.path.join(folder, "agent", "trace.jsonl"), "w") as handle:
            handle.write(json.dumps({"step": 0, "phase": "prelude", "command": "ocr q.jpg"})
                         + "\n")
            for k in range(calls):
                entry = {"step": k + 1, "phase": "thought", "backend": "claude",
                         "model": "m"}
                if tools and k == 0:
                    entry["tools_used"] = list(tools)
                handle.write(json.dumps(entry) + "\n")
            handle.write(json.dumps({"step": 9, "phase": "final", "verdict": verdict}) + "\n")
        with open(os.path.join(folder, "agent.log"), "w") as handle:
            handle.write(log)
        with open(os.path.join(folder, "timing.txt"), "w") as handle:
            handle.write("START x commit abc dirty=0\nEND y EXIT=0 WALL_SECONDS=123.5 "
                         "TIMEOUT=0\n")
        return folder

    def country(self, lat, lon):
        return "aa" if lon < BASE_LON + 1.0 else "bb"

    def make_run(self, name="r1", manifest=None):
        self.image(name, "s00", "CONFIRMED", km=0.0, kind="solver_found", cost=0.5)
        self.image(name, "s01", "CONFIRMED", km=3.0, kind="verify_pair")
        self.image(name, "s02", "CONFIRMED", km=50.0, kind="verify_pair")
        self.image(name, "s03", "LEAD", km=100.0, radius=250.0)
        self.image(name, "s04", "LEAD", km=600.0, radius=250.0)
        self.image(name, "s05", "NONE")
        self.image(name, "s06", "LEAD", km=0.0, radius=5.0, tools=("read",))
        self.image(name, "s07", "LEAD", km=10.0, radius=250.0, calls=0)
        self.image(name, "s08", "LEAD", km=10.0, radius=750.0,
                   thought="LLM failed twice: claude returned no answer")
        self.image(name, "s10", "CONFIRMED", km=50.0, kind="solver_found",
                   log="[opencode] WARNING: m ran tools ['bash', 'read'] although ...")
        with open(os.path.join(sets.run_dir(name, self.root), "manifest.json"), "w") as handle:
            json.dump(manifest or {"set": "dev", "sessions": [
                {"args": {"max_steps": 12}, "commit": "abc", "first_look": "sonnet"}]}, handle)

    def score(self, **kwargs):
        lines = []
        summary = score.score_run("dev", kwargs.pop("name", "r1"), root=self.root,
                                  country_of=self.country, log=lines.append, **kwargs)
        return summary, "\n".join(lines)

    def test_geoscore_and_log_score(self):
        self.assertEqual(score.geoscore(0), 5000.0)
        self.assertEqual(score.geoscore(None), 0.0)
        self.assertAlmostEqual(score.geoscore(1492.7), 5000 / math.e)
        self.assertEqual(score.log_score(0), 100.0)
        self.assertEqual(score.log_score(20000), 0.0)
        self.assertEqual(score.log_score(None), 0.0)

    def test_exact_metrics_invalid_runs_and_no_coordinates(self):
        self.make_run()
        summary, report = self.score()
        self.assertIn("; first look sonnet", report)
        rows = {row["sid"]: row for row in summary["rows"]}
        kms = {sid: score.haversine_km(BASE_LAT, BASE_LON, *east(km))
               for sid, km in (("s00", 0.0), ("s01", 3.0), ("s02", 50.0), ("s03", 100.0),
                               ("s04", 600.0))}
        self.assertEqual(kms["s00"], 0.0)
        self.assertEqual(rows["s00"]["geoscore"], 5000.0)
        head = summary["headline"]
        self.assertEqual((head["n_valid"], head["n_answered"]), (6, 5))
        self.assertEqual(summary["not_run"], ["s09"])
        self.assertAlmostEqual(head["median_km"], kms["s02"], places=3)
        self.assertEqual(head["accuracy"], {"0.1": round(1 / 6, 4), "1": round(1 / 6, 4),
                                            "25": round(2 / 6, 4), "200": round(4 / 6, 4),
                                            "750": round(5 / 6, 4), "2500": round(5 / 6, 4)})
        expected = sum(5000 * math.exp(-round(km, 3) / 1492.7) for km in kms.values()) / 6
        self.assertAlmostEqual(head["geoscore_mean"], round(expected, 2), places=1)
        conf = head["confirmed"]
        # FALSE = more than 1 km off; the 3 km s01 is false too, counted in the 1-5 km part
        self.assertEqual((conf["count"], conf["correct_1km"], conf["false_over_1km"],
                          conf["false_1_5km"]), (3, 1, 2, 1))
        self.assertEqual(conf["false_sids"], ["s01", "s02"])
        self.assertEqual(conf["false_sids_all_runs"], ["s01", "s02", "s10"])
        self.assertEqual(conf["kinds"], {"solver_found": 1, "verify_pair": 2})
        self.assertEqual(head["lead"], {"count": 2, "with_radius": 2,
                                        "truth_inside_radius": 1, "coverage": 0.5})
        self.assertEqual((head["none"], head["timeouts"]), (1, 0))
        # country: s01 answer carries AA; the others are looked up; s05 has no point
        self.assertEqual(head["country_known"], 6)
        self.assertEqual(head["country_accuracy"], round(4 / 6, 4))
        self.assertEqual(head["seconds_median"], 123.5)
        self.assertEqual(head["brain_calls_mean"], 2.0)
        self.assertEqual(head["brain_cost_usd"], 0.5)
        self.assertIn("brain used tools: read", rows["s06"]["invalid"][0])
        self.assertEqual(rows["s07"]["invalid"], ["zero brain calls"])
        self.assertTrue(rows["s08"]["invalid"][0].startswith("brain failure: LLM failed"))
        self.assertEqual(rows["s10"]["tools_used"], ["bash", "read"])
        self.assertEqual(rows["s00"]["commands"], ["ocr"])
        self.assertIn("FALSE CONFIRMED", report)
        folder = sets.run_dir("r1", self.root)
        with open(os.path.join(folder, "report.md")) as handle:
            written = handle.read()
        with open(os.path.join(folder, "summary.json")) as handle:
            summary_text = handle.read()
        examiner = score.examiner_dir("dev", "r1", self.root)
        with open(os.path.join(examiner, "summary.json")) as handle:
            exact_text = handle.read()
        with open(os.path.join(examiner, "report.md")) as handle:
            exact_report = handle.read()
        secrets = [f"{value:.{digits}f}" for value in (BASE_LAT, BASE_LON)
                   for digits in (3, 4)]
        for km in (3.0, 50.0, 100.0, 600.0, 10.0):
            secrets += [f"{value:.3f}" for value in east(km)]
        for text in (written, summary_text, report, exact_text, exact_report):
            for secret in secrets:
                self.assertNotIn(secret, text)
        # next to the runs: bands only, nothing that inverts to an image's exact distance
        public = json.loads(summary_text)
        for row in public["rows"]:
            self.assertFalse(set(row) & {"km", "geoscore", "log_score"}, row["sid"])
        bands = {row["sid"]: row["band"] for row in public["rows"]}
        self.assertEqual((bands["s00"], bands["s01"], bands["s02"], bands["s04"],
                          bands["s05"]), ("<= 0.1 km", "1-5 km", "25-200 km", "200-750 km",
                                          "no point"))
        self.assertEqual(public["headline"]["median_km"], 50)  # 2 significant digits
        self.assertEqual(public["headline"]["geoscore_mean"], round(head["geoscore_mean"]))
        exact_s01 = f"{rows['s01']['km']:.3f}"
        self.assertNotEqual(exact_s01, "3.000")
        for text in (written, summary_text, report):
            self.assertNotIn(exact_s01, text)
            self.assertNotIn(f"{rows['s01']['geoscore']:.3f}"[:7], text)
        self.assertIn(exact_s01, exact_text)  # the examiner copy keeps the exact figures
        self.assertIn("EXAMINER COPY", exact_report)
        self.assertIn(os.path.join(examiner, "report.md"), report)

    def test_a_confirmed_3_km_off_is_false_and_small_runs_withhold_means(self):
        self.image("r3", "s00", "CONFIRMED", km=3.0, kind="verify_pair")
        self.image("r3", "s01", "LEAD", km=10.0, radius=25.0)
        with open(os.path.join(sets.run_dir("r3", self.root), "manifest.json"), "w") as handle:
            json.dump({"set": "dev", "sessions": [{"args": {"max_steps": 12}}]}, handle)
        summary, report = self.score(name="r3")
        conf = summary["headline"]["confirmed"]
        self.assertEqual((conf["false_over_1km"], conf["false_1_5km"]), (1, 1))
        self.assertIn("!!! FALSE CONFIRMED: 1 valid (s00; 1 of them within 1-5 km)", report)
        self.assertIsNotNone(summary["headline"]["median_km"])  # exact, in memory
        with open(os.path.join(sets.run_dir("r3", self.root), "summary.json")) as handle:
            public = json.load(handle)["headline"]
        self.assertEqual((public["median_km"], public["geoscore_mean"],
                          public["log_score_mean"]), (None, None, None))
        self.assertIn("withheld", public)
        self.assertIn("median km and score means need >= 5 valid images with a point",
                      report)

    def test_a_rebuilt_set_invalidates_old_runs(self):
        self.image("r4", "s00", "LEAD", km=10.0, radius=25.0)
        folder = self.image("r4", "s01", "LEAD", km=10.0, radius=25.0)
        for name in run.query_files(folder):
            os.remove(os.path.join(folder, name))
        with open(os.path.join(self.root, "runs", "bench", "s00.jpg"), "wb") as handle:
            handle.write(b"\xff\xd8 rebuilt")
        summary, _ = self.score(name="r4")
        rows = {row["sid"]: row for row in summary["rows"]}
        self.assertIn("the run's query image is not the set's image", rows["s00"]["invalid"][0])
        self.assertEqual(rows["s01"]["invalid"], ["no query image in the run folder"])

    def test_no_brain_run_is_valid_when_the_run_had_no_steps(self):
        self.image("r0", "s00", "LEAD", km=10.0, radius=250.0, calls=0)
        with open(os.path.join(sets.run_dir("r0", self.root), "manifest.json"), "w") as handle:
            json.dump({"set": "dev", "sessions": [{"args": {"max_steps": 0}}]}, handle)
        summary, _ = self.score(name="r0")
        self.assertEqual(summary["headline"]["n_valid"], 1)

    def test_paired_comparison(self):
        self.make_run("r1")
        self.image("b1", "s00", "LEAD", km=30.0, radius=250.0)
        self.image("b1", "s01", "CONFIRMED", km=0.5, kind="verify_pair")
        self.image("b1", "s02", "LEAD", km=900.0, radius=250.0)
        self.image("b1", "s03", "NONE")
        self.image("b1", "s06", "LEAD", km=0.0, radius=5.0)  # valid here, invalid in r1
        with open(os.path.join(sets.run_dir("b1", self.root), "manifest.json"), "w") as handle:
            json.dump({"set": "dev"}, handle)
        summary, report = self.score(baseline="b1")
        pair = summary["baseline"]["paired"]
        self.assertEqual(pair["n_common"], 4)  # s00-s03
        self.assertEqual(pair["thresholds"]["1"], {"run_only": 1, "baseline_only": 1,
                                                   "p_exact": 1.0})
        self.assertEqual(pair["thresholds"]["25"]["run_only"], 1)  # s00 (s01 both)
        self.assertEqual(pair["thresholds"]["750"], {"run_only": 2, "baseline_only": 0,
                                                     "p_exact": 0.5})
        self.assertEqual((pair["closer"], pair["farther"]), (3, 1))
        self.assertIn("Paired comparison with b1", report)
        self.assertIsNotNone(pair["geoscore_mean_diff"])
        with open(os.path.join(sets.run_dir("r1", self.root), "summary.json")) as handle:
            public = json.load(handle)["baseline"]["paired"]
        self.assertIsNone(public["geoscore_mean_diff"])  # 4 common images: withheld
        self.assertEqual(public["per_image"][0], {"sid": "s00", "verdict": "CONFIRMED",
                                                  "baseline_verdict": "LEAD",
                                                  "band": "<= 0.1 km",
                                                  "baseline_band": "25-200 km"})
        self.assertNotIn(f"{pair['per_image'][0]['geoscore_diff']}", report)
        with self.assertRaises(ValueError):  # a baseline of another set is refused
            with open(os.path.join(sets.run_dir("b1", self.root), "manifest.json"),
                      "w") as handle:
                json.dump({"set": "osv5m"}, handle)
            self.score(baseline="b1")

    def set_sources(self, sources):
        """Rewrite the answers with these ``source`` values, in id order (None: no key)."""
        for sid, source in zip(sorted(self.truth), sources):
            self.truth[sid].pop("source", None)
            if source is not None:
                self.truth[sid]["source"] = source
        with open(sets.truth_path("dev", self.root), "w") as handle:
            json.dump(self.truth, handle)

    def test_a_one_source_set_prints_no_table_per_source(self):
        self.make_run()
        plain, before = self.score(write=False)  # answers without any `source`
        self.assertEqual(list(plain["by_source"]), ["unknown"])
        self.set_sources(["Fortville frames"] * len(self.truth))
        summary, report = self.score()
        self.assertEqual(report, before)
        self.assertNotIn("By source", report)
        self.assertEqual(list(summary["by_source"]), ["Fortville frames"])
        self.assertEqual(summary["by_source"]["Fortville frames"],
                         dict(summary["headline"], n_run=len(summary["rows"])))
        self.assertEqual({key: value for key, value in summary.items() if key != "by_source"},
                         {key: value for key, value in plain.items() if key != "by_source"})
        with open(os.path.join(score.examiner_dir("dev", "r1", self.root),
                               "report.md")) as handle:
            self.assertNotIn("By source", handle.read())

    def test_per_source_block_reuses_aggregate_and_keeps_the_other_keys(self):
        self.make_run()
        plain, _ = self.score(write=False)
        sids = sorted(self.truth)
        self.set_sources(["Fortville frames"] * 5 + ["Kelmora cams", "Kelmora  cams\n"]
                         + ["Kelmora cams"] * 2 + ["Glenmoor", 7])
        summary, report = self.score()
        groups = summary["by_source"]
        # the tenth image was not run, the last one's source is no text: one fixed label
        self.assertEqual(list(groups), ["Fortville frames", "Kelmora cams", "unknown"])
        self.assertEqual([score.source_label(answer) for answer in (None, {}, {"source": " "})],
                         ["unknown"] * 3)  # no answer on record, no source, a blank one
        self.assertEqual({key: value for key, value in summary.items() if key != "by_source"},
                         {key: value for key, value in plain.items() if key != "by_source"})
        rows = summary["rows"]
        self.assertNotIn("source", rows[0])
        for label, members in (("Fortville frames", sids[:5]), ("Kelmora cams", sids[5:9]),
                               ("unknown", sids[10:])):
            mine = [row for row in rows if row["sid"] in members]
            self.assertEqual(groups[label], dict(score.aggregate(mine), n_run=len(mine)))
        self.assertEqual([(group["n_run"], group["n_valid"]) for group in groups.values()],
                         [(5, 5), (4, 1), (1, 0)])
        self.assertEqual(sum(group["n_valid"] for group in groups.values()),
                         summary["headline"]["n_valid"])
        self.assertEqual(groups["unknown"]["confirmed"]["false_sids_all_runs"], sids[10:])
        self.assertEqual(groups["unknown"]["geoscore_mean"], None)
        examiner = score.examiner_dir("dev", "r1", self.root)
        with open(os.path.join(examiner, "report.md")) as handle:
            exact = handle.read()
        head = ("| source | run | valid | median km | <= 0.1 km | <= 1 km | <= 25 km | "
                "<= 200 km | <= 750 km | <= 2500 km | GeoScore mean | country | "
                "LEAD radius holds the answer | FALSE CONFIRMED |")
        for text in (exact, report):
            self.assertEqual(text.count("## By source"), 1)
            self.assertEqual(text.count(head), 1)
        # one table: the whole set, then a row per source, the count beside each number
        table = exact[exact.index(head):exact.index("## Invalid runs")].splitlines()
        self.assertEqual([line.split(" | ")[0] for line in table[2:5 + 1]],
                         ["| all", "| Fortville frames", "| Kelmora cams", "| unknown"])
        self.assertEqual(table[2], "| all | 10 | 6 | 49.9 (n=5) | 16.7% (n=6) | 16.7% (n=6) | "
                         "33.3% (n=6) | 66.7% (n=6) | 83.3% (n=6) | 83.3% (n=6) | "
                         "3808.07 (n=6) | 66.7% (n=6) | 50.0% (n=2) | 2 (n=3) |")
        self.assertEqual(table[3], "| Fortville frames | 5 | 5 | 49.9 (n=5) | 20.0% (n=5) | "
                         "20.0% (n=5) | 40.0% (n=5) | 80.0% (n=5) | 100.0% (n=5) | "
                         "100.0% (n=5) | 4569.68 (n=5) | 80.0% (n=5) | 50.0% (n=2) | 2 (n=3) |")
        self.assertEqual(table[4], "| Kelmora cams | 4 | 1 | - (n=0) | 0.0% (n=1) | "
                         "0.0% (n=1) | 0.0% (n=1) | 0.0% (n=1) | 0.0% (n=1) | 0.0% (n=1) | "
                         "0.0 (n=1) | 0.0% (n=1) | - (n=0) | 0 (n=0) |")
        self.assertEqual(table[5], "| unknown | 1 | 0 | - (n=0) | - (n=0) | - (n=0) | "
                         "- (n=0) | - (n=0) | - (n=0) | - (n=0) | - (n=0) | - (n=0) | "
                         "- (n=0) | 0 (n=0) |")
        self.assertNotIn("withheld", "\n".join(table))
        # next to the runs: a source without any image with a point withholds only its own
        # median and score means, and no source names its images
        with open(os.path.join(sets.run_dir("r1", self.root), "summary.json")) as handle:
            public = json.load(handle)
        self.assertEqual(list(public["by_source"]), list(groups))
        for label, group in public["by_source"].items():
            self.assertEqual("withheld" in group, label != "Fortville frames", label)
            self.assertNotIn("in every source", group.get("withheld", ""))
            self.assertEqual(group["accuracy"], groups[label]["accuracy"])
            self.assertEqual(group["n_run"], groups[label]["n_run"])
            self.assertEqual(group["confirmed"]["count"], groups[label]["confirmed"]["count"])
            self.assertFalse(any("sids" in key for key in group["confirmed"]), label)
        self.assertEqual(public["by_source"]["Fortville frames"]["geoscore_mean"],
                         round(groups["Fortville frames"]["geoscore_mean"]))
        self.assertFalse(any("source" in row for row in public["rows"]))
        self.assertNotIn("in every source", report)
        self.assertNotIn("4569.68", report + json.dumps(public["by_source"]))
        for sid in sids:  # which image is of which source is not told next to the runs
            self.assertNotIn(sid, json.dumps(public["by_source"]))

    def test_a_source_of_a_few_points_withholds_the_means_of_every_source(self):
        """The whole set's mean less the other sources' would give its own."""
        for i, sid in enumerate(sorted(self.truth)[:10]):
            self.image("r7", sid, "LEAD", km=30.0 + i, radius=100.0)
        with open(os.path.join(sets.run_dir("r7", self.root), "manifest.json"), "w") as handle:
            json.dump({"set": "dev", "sessions": [{"args": {"max_steps": 12}}]}, handle)
        self.set_sources(["Oakford walks"] * 7 + ["Lindenau frames"] * 3)
        summary, report = self.score(name="r7")
        with open(os.path.join(sets.run_dir("r7", self.root), "summary.json")) as handle:
            public = json.load(handle)["by_source"]
        self.assertEqual([group["n_answered"] for group in public.values()], [3, 7])
        for label, group in public.items():
            self.assertEqual((group["median_km"], group["geoscore_mean"],
                              group["log_score_mean"]), (None, None, None), label)
            self.assertIn("in every source", group["withheld"])
        self.assertIn("in every source", report)
        self.assertIsNotNone(summary["by_source"]["Oakford walks"]["geoscore_mean"])

    def test_a_text_per_image_is_no_source_and_a_long_label_is_cut(self):
        self.make_run()
        self.set_sources([f"https://example.org/photo/{i}" for i in range(13)])
        with mock.patch.object(score, "SOURCES_MAX", 9):  # the run has ten images
            summary, report = self.score()
        self.assertEqual(summary["by_source"], {})
        self.assertNotIn("By source", report)
        self.assertNotIn("example.org", report)
        self.assertEqual(len(score.source_label({"source": "x" * 500})), 60)

    def test_per_source_means_are_public_when_every_source_has_five_points(self):
        for i, km in enumerate((0.5, 30.0, 30.0, 30.0, 30.0, 300.0, 300.0, 300.0, 300.0,
                                300.0)):
            self.image("r5", sorted(self.truth)[i], "LEAD", km=km, radius=100.0)
        with open(os.path.join(sets.run_dir("r5", self.root), "manifest.json"), "w") as handle:
            json.dump({"set": "dev", "sessions": [{"args": {"max_steps": 12}}]}, handle)
        self.set_sources(["Oakford | walks"] * 5 + ["Lindenau frames"] * 5)
        summary, report = self.score(name="r5")
        exact = summary["by_source"]
        with open(os.path.join(sets.run_dir("r5", self.root), "summary.json")) as handle:
            public = json.load(handle)["by_source"]
        self.assertEqual(list(public), ["Lindenau frames", "Oakford | walks"])
        for label in public:
            self.assertNotIn("withheld", public[label])
            self.assertEqual(public[label]["geoscore_mean"],
                             round(exact[label]["geoscore_mean"]))
            self.assertNotEqual(public[label]["geoscore_mean"], exact[label]["geoscore_mean"])
        self.assertEqual((public["Oakford | walks"]["median_km"],
                          public["Lindenau frames"]["median_km"]), (30, 300))
        self.assertIn("| Lindenau frames | 5 | 5 | 300 (n=5) | 0.0% (n=5) | 0.0% (n=5) | "
                      "0.0% (n=5) | 0.0% (n=5) | 100.0% (n=5) | 100.0% (n=5) | "
                      f"{public['Lindenau frames']['geoscore_mean']} (n=5) | ", report)
        self.assertIn("| Oakford \\| walks | 5 | 5 | 30.0 (n=5) | 0.0% (n=5) | 20.0% (n=5) | "
                      "20.0% (n=5) | 100.0% (n=5) |", report)  # a `|` cannot split the row
        self.assertIn("(n=5) | 100.0% (n=5) | 100.0% (n=5) | 0 (n=0) |", report)  # country, radius
        self.assertIn("(n=5) | 0.0% (n=5) | 0.0% (n=5) | 0 (n=0) |", report)
        self.assertNotIn("withheld", report)

    def test_territory_label_matches_the_sovereign_code(self):
        def country(lat, lon):
            return "us"  # Nominatim names the sovereign state, the label the territory
        self.assertEqual(score.truth_countries({"lat": 1.0, "lon": 2.0, "country": "AS"},
                                               country), {"as", "us"})
        self.assertEqual(score.truth_countries({"lat": 1.0, "lon": 2.0}, lambda a, b: None),
                         set())
        folder = self.image("t1", "s00", "LEAD", km=5.0, radius=25.0)
        row = score.score_image("s00", folder, {"lat": BASE_LAT, "lon": BASE_LON,
                                                "country": "AS"}, country)
        self.assertTrue(row["country_ok"])
        row = score.score_image("s00", folder, {"lat": BASE_LAT, "lon": BASE_LON,
                                                "country": "AS"}, lambda a, b: None)
        self.assertIsNone(row["country_ok"])  # the guess could not be coded

    def test_country_lookup_cache(self):
        calls = []

        def reverse(lat, lon, zoom=18):
            calls.append((lat, lon, zoom))
            return {"address": {"country_code": "FR"}}
        path = os.path.join(self.root, "cc", "cache.json")
        lookup = score.CountryLookup(path, reverse=reverse)
        self.assertEqual(lookup(1.0, 2.0), "fr")
        self.assertEqual(score.CountryLookup(path, reverse=reverse)(1.0, 2.0), "fr")
        self.assertEqual(calls, [(1.0, 2.0, 3)])

        def broken(lat, lon, zoom=18):
            raise OSError("offline")
        self.assertIsNone(score.CountryLookup(path, reverse=broken)(5.0, 6.0))

        def sea(lat, lon, zoom=18):  # Nominatim: "Unable to geocode" (no address)
            calls.append((lat, lon, zoom))
            return {"display_name": None, "address": None}
        self.assertEqual(score.CountryLookup(path, reverse=sea)(5.0, 6.0), "")
        self.assertEqual(score.CountryLookup(path, reverse=broken)(5.0, 6.0), "")  # cached
        self.assertEqual(calls, [(1.0, 2.0, 3), (5.0, 6.0, 3)])

    def test_a_guess_with_no_country_is_a_miss(self):
        folder = self.image("t2", "s00", "LEAD", km=5.0, radius=25.0)
        answer = {"lat": BASE_LAT, "lon": BASE_LON, "country": "AA"}

        def at_sea(lat, lon):
            return "aa" if abs(lon - BASE_LON) < 1e-9 else ""
        row = score.score_image("s00", folder, answer, at_sea)
        self.assertIs(row["country_ok"], False)  # counted, not dropped


if __name__ == "__main__":
    unittest.main()
