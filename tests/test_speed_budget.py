"""Speed, time budgets and quota robustness of the agent (offline; fakes only).

T1: a usage limit ends a run as invalid instead of burning retries; T6: the prelude runs
the cheap tools first and `sites` only when it can add something; T7: the prompt carries
each thing once plus a TIME line, slow tools are refused when they cannot finish, and the
run ends with its best record before the budget does. Every place here is made up.
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from geochallenge import cli
from geochallenge.agent import llm as llm_mod
from geochallenge.agent import loop
from geochallenge.agent.llm import (ClaudeCodeLLM, LLMError, LLMQuotaError, OpenCodeLLM,
                                    claude_quota, opencode_limit)
from geochallenge.agent.loop import (PRELUDE_TOOLS, RULES, IsolatedRun, _prompt,
                                     isolated_env, prelude_item, run_agent,
                                     sites_skip_reason, time_line, time_refusal)
from geochallenge.agent.loop import ACTION_FORMAT
from geochallenge.agent.registry import brain_registry, catalog_text

from agent_helpers import QueryCase, ScriptedLLM, command, done, trace

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
LEAD = (61.2345, 101.5432)       # made up
ELSEWHERE = (47.1111, 9.2222)    # made up


def opencode_quota(retry_ms):
    """OpenCode's own output for a free-usage limit (format of a real reply, Dec 2026)."""
    events = [{"type": "step_start", "timestamp": 1, "sessionID": "ses_x",
               "part": {"type": "step-start"}},
              {"type": "error", "timestamp": 2, "sessionID": "ses_x",
               "error": {"type": "provider.free-limit",
                         "message": "Free usage limit reached. Connect a provider or "
                                    "subscribe to OpenCode Go to keep going, or switch models.",
                         "status": 429,
                         "response": {"body": json.dumps({"type": "error", "error": {
                             "type": "FreeUsageLimitError",
                             "message": "Free usage limit reached."}})},
                         **({"retryAfterMs": retry_ms} if retry_ms is not None else {})}}]
    return mock.Mock(stdout="\n".join(json.dumps(event) for event in events), stderr="",
                     returncode=1)


def opencode_text(text='{"thought": "t", "done": true, "verdict": "NONE"}'):
    return mock.Mock(stdout=json.dumps({"type": "text", "part": {"type": "text",
                                                                 "text": text}}),
                     stderr="", returncode=0)


def claude_stream(*events):
    return mock.Mock(stdout="\n".join(json.dumps(event) for event in events), stderr="",
                     returncode=1)


class Clock:
    """A fake wall clock for the loop module (time.time only)."""

    def __init__(self, now=1_000_000.0):
        self.now = now

    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Case(QueryCase):
    tmp_dir = TMP


# --------------------------------------------------------------------------- T1


class TestOpenCodeQuota(Case):
    def test_a_long_quota_ends_the_run_invalid_at_once(self):
        brain = OpenCodeLLM(model="opencode/muse-ember-1.1-free")
        began = time.time()
        with mock.patch("subprocess.run", return_value=opencode_quota(52_717_000)) as run, \
                mock.patch("time.sleep") as sleep:
            final = run_agent(self.image, self.out, max_steps=4, llm=brain, prelude=(),
                              execute=lambda tokens: {"ok": True}, max_seconds=1500)
        self.assertLess(time.time() - began, 1.0)
        sleep.assert_not_called()
        self.assertEqual(run.call_count, 1)  # no retry: a quota cannot lift within the run
        self.assertEqual(final["invalid"], "quota")
        self.assertEqual(final["retry_after_s"], 52717.0)
        self.assertEqual(final["verdict"], "NONE")  # the record rules still decide
        error = next(entry for entry in trace(self.out) if entry["phase"] == "llm_error")
        self.assertTrue(error["quota"])
        self.assertEqual(error["retry_after_s"], 52717.0)
        self.assertEqual(error["model"], "opencode/muse-ember-1.1-free")
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertEqual(json.load(handle)["invalid"], "quota")

    def test_a_short_quota_is_waited_out_with_jitter(self):
        brain = OpenCodeLLM(model="opencode/x-free")
        with mock.patch("subprocess.run",
                        side_effect=[opencode_quota(120_000), opencode_text()]), \
                mock.patch("time.sleep") as sleep:
            reply = brain.complete([{"role": "user", "content": "hi"}])
        (delay,), _ = sleep.call_args
        self.assertGreaterEqual(delay, 120.0)
        self.assertLessEqual(delay, 144.0)  # plus at most 20 %
        self.assertEqual(reply["wait_s"], round(delay, 1))
        self.assertEqual(reply["model"], "opencode/x-free")

    def test_without_a_retry_time_it_backs_off_then_raises(self):
        brain = OpenCodeLLM(model="opencode/x-free")
        with mock.patch("subprocess.run", return_value=opencode_quota(None)), \
                mock.patch("time.sleep") as sleep, self.assertRaises(LLMQuotaError) as caught:
            brain.complete([{"role": "user", "content": "hi"}])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [30, 60, 120, 240])
        self.assertIsNone(caught.exception.retry_after_s)
        self.assertEqual(caught.exception.wait_s, 450.0)

    def test_every_call_starts_its_own_waits(self):
        brain = OpenCodeLLM(model="opencode/x-free")
        replies = [opencode_quota(None), opencode_text(), opencode_quota(None), opencode_text()]
        with mock.patch("subprocess.run", side_effect=replies), \
                mock.patch("time.sleep") as sleep:
            brain.complete([{"role": "user", "content": "one"}])
            brain.complete([{"role": "user", "content": "two"}])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [30, 30])

    def test_the_default_model_is_limited_too(self):
        brain = OpenCodeLLM()  # OpenCode's own default model: no rotation to fall back on
        with mock.patch("subprocess.run", return_value=opencode_quota(3_600_000)), \
                mock.patch("time.sleep") as sleep, self.assertRaises(LLMQuotaError) as caught:
            brain.complete([{"role": "user", "content": "hi"}])
        sleep.assert_not_called()
        self.assertEqual(caught.exception.retry_after_s, 3600.0)

    def test_a_wait_past_the_deadline_is_not_slept(self):
        brain = OpenCodeLLM(model="opencode/x-free")
        brain.deadline = time.time() + 100
        with mock.patch("subprocess.run", return_value=opencode_quota(300_000)), \
                mock.patch("time.sleep") as sleep, self.assertRaises(LLMQuotaError) as caught:
            brain.complete([{"role": "user", "content": "hi"}])
        sleep.assert_not_called()
        self.assertIn("time budget", str(caught.exception))
        self.assertEqual(caught.exception.retry_after_s, 300.0)

    def test_a_blocked_model_is_skipped_until_its_limit_lifts(self):
        clock = Clock()
        brain = OpenCodeLLM(model="opencode/a-free,opencode/b-free")
        with mock.patch.object(llm_mod, "_now", clock.time), \
                mock.patch("time.sleep") as sleep, \
                mock.patch("subprocess.run", side_effect=[opencode_quota(600_000),
                                                          opencode_text("b1"),
                                                          opencode_text("b2"),
                                                          opencode_quota(None),
                                                          opencode_text("a3")]) as run:
            self.assertEqual(brain.complete([{"role": "user", "content": "1"}])["text"], "b1")
            self.assertEqual(brain.complete([{"role": "user", "content": "2"}])["text"], "b2")
            clock.advance(601)  # a's limit lifted: when b hits one, a answers, no wait
            self.assertEqual(brain.complete([{"role": "user", "content": "3"}])["text"], "a3")
        sleep.assert_not_called()
        models = [call.args[0][call.args[0].index("--model") + 1] for call in run.call_args_list]
        self.assertEqual(models, ["opencode/a-free", "opencode/b-free", "opencode/b-free",
                                  "opencode/b-free", "opencode/a-free"])

    def test_text_in_a_json_event_is_never_read_as_a_limit(self):
        tool = {"type": "tool_use", "part": {"type": "tool", "tool": "read", "state": {
            "output": 'HTTP 429 rate limit "status":429 FreeUsageLimit'}}}
        broken = mock.Mock(stdout=json.dumps(tool), stderr="model crashed", returncode=1)
        self.assertEqual(opencode_limit([], broken.stdout, broken.stderr), (False, None))
        brain = OpenCodeLLM(model="opencode/x-free")
        with mock.patch("subprocess.run", return_value=broken), \
                mock.patch("time.sleep") as sleep, mock.patch("sys.stderr"), \
                self.assertRaises(LLMError) as caught:
            brain.complete([{"role": "user", "content": "hi"}])
        self.assertNotIsInstance(caught.exception, LLMQuotaError)
        self.assertIn("model crashed", str(caught.exception))
        sleep.assert_not_called()

    def test_the_whole_stderr_is_read(self):
        stderr = '{"status":429} FreeUsageLimit' + " log line" * 200  # past the old 400 chars
        self.assertEqual(opencode_limit([], "", stderr), (True, None))
        self.assertEqual(opencode_limit([], "", 'x "retryAfterMs": 5000 FreeUsageLimit'),
                         (True, 5.0))


class TestClaudeQuota(Case):
    def brain(self):
        brain_dir = os.path.join(self.tmp, "brain")
        os.makedirs(os.path.join(brain_dir, ".git"), exist_ok=True)
        return ClaudeCodeLLM(brain_dir=brain_dir, backoff=0)

    def test_the_plan_limit_raises_a_quota_error_without_retrying(self):
        limited = claude_stream({"type": "system", "model": "claude-haiku-x"},
                                {"type": "result", "is_error": True,
                                 "result": "You've hit your limit · resets 3pm (Europe/Prague)"})
        with mock.patch.object(llm_mod.subprocess, "run", return_value=limited) as run, \
                mock.patch.object(llm_mod.time, "sleep") as sleep, \
                self.assertRaises(LLMQuotaError) as caught:
            self.brain().complete([{"role": "user", "content": "x"}])
        self.assertEqual(run.call_count, 1)
        sleep.assert_not_called()
        self.assertIsNone(caught.exception.retry_after_s)

    def test_a_limit_notice_in_an_ordinary_reply_is_a_quota_too(self):
        notice = mock.Mock(stdout=json.dumps({"type": "result", "is_error": False,
                                              "result": "You've hit your limit · resets 3pm"}),
                           stderr="", returncode=0)
        with mock.patch.object(llm_mod.subprocess, "run", return_value=notice), \
                self.assertRaises(LLMQuotaError):
            self.brain().complete([{"role": "user", "content": "x"}])
        # an action that merely mentions a limit is an action
        action = json.dumps({"thought": "the sign says usage limit reached", "command": "x"})
        reply = mock.Mock(stdout=json.dumps({"type": "result", "is_error": False,
                                             "result": action}), stderr="", returncode=0)
        with mock.patch.object(llm_mod.subprocess, "run", return_value=reply):
            self.assertEqual(self.brain().complete([{"role": "user", "content": "x"}])["text"],
                             action)

    def test_reset_times_date_the_limit(self):
        now = time.time()
        rejected = {"type": "rate_limit_event",
                    "rate_limit_info": {"status": "rejected", "resetsAt": int(now) + 3600}}
        limited = claude_stream(rejected, {"type": "result", "is_error": True,
                                           "result": "Usage limit reached"})
        with mock.patch.object(llm_mod.subprocess, "run", return_value=limited), \
                self.assertRaises(LLMQuotaError) as caught:
            self.brain().complete([{"role": "user", "content": "x"}])
        self.assertAlmostEqual(caught.exception.retry_after_s, 3600, delta=5)
        legacy = claude_quota(f"Claude AI usage limit reached|{int(now) + 7200}")
        self.assertAlmostEqual(legacy, 7200, delta=5)

    def test_rate_limit_frames_of_a_normal_call_are_no_quota(self):
        frame = {"type": "rate_limit_event",
                 "rate_limit_info": {"status": "rejected", "resetsAt": int(time.time()) + 60}}
        fine = mock.Mock(stdout="\n".join(json.dumps(event) for event in (
            frame, {"type": "result", "is_error": False, "result": "{}",
                    "total_cost_usd": 0.001})), stderr="", returncode=0)
        with mock.patch.object(llm_mod.subprocess, "run", return_value=fine):
            self.assertEqual(self.brain().complete([{"role": "user", "content": "x"}])["text"],
                             "{}")
        self.assertIsNone(claude_quota("Server is temporarily limiting requests (not your "
                                       "usage limit)"))
        self.assertIsNone(claude_quota("API Error: 529 overloaded"))

    def test_a_claude_quota_ends_the_run_invalid(self):
        limited = claude_stream({"type": "result", "is_error": True,
                                 "result": "You've hit your usage limit"})
        with mock.patch.object(llm_mod.subprocess, "run", return_value=limited):
            final = run_agent(self.image, self.out, max_steps=3, llm=self.brain(), prelude=(),
                              execute=lambda tokens: {"ok": True})
        self.assertEqual(final["invalid"], "quota")
        self.assertIsNone(final["retry_after_s"])


class TestBrainCallRecords(Case):
    def test_each_brain_call_records_seconds_wait_and_model(self):
        brain = ScriptedLLM([command('geocode-name "Testplace"'), done("NONE")], wait_s=12.5)
        run_agent(self.image, self.out, max_steps=3, llm=brain, prelude=(),
                  execute=lambda tokens: {"hits": []})
        calls = [entry for entry in trace(self.out) if entry["phase"] in ("thought", "final")]
        self.assertEqual(len(calls), 2)
        for entry in calls:
            self.assertEqual(entry["model"], "fake")
            self.assertEqual(entry["wait_s"], 12.5)
            self.assertIsInstance(entry["seconds"], float)

    def test_a_backend_gets_the_budget_as_its_deadline(self):
        brain = ScriptedLLM([done("NONE")])
        brain.deadline = None
        began = time.time()
        run_agent(self.image, self.out, max_steps=2, llm=brain, prelude=(),
                  execute=lambda tokens: {}, max_seconds=900)
        self.assertAlmostEqual(brain.deadline, began + 900, delta=2)


# --------------------------------------------------------------------------- T6


# recurring page names that geocode far from the lead, other continents (seen on a development photo)
FAR_NAMES = [{"name": "Telecast", "count": 5, "lat": 22.7, "lon": 75.9},
             {"name": "Viewhill", "count": 4, "lat": 55.1, "lon": -3.6}]


def ris_result(verified=4, same=0, leads=(), names=FAR_NAMES):
    return {"status": "ok", "page": "/tmp/page.html", "rows": 200, "table": "row ...",
            "counts": {"rows": 12, "downloaded": 9, "verified": verified,
                       "same_place": same},
            "leads": [{"place": "Testovaya ulitsa", "lat": lat, "lon": lon, "rows": [3, 4],
                       "query": "Testovaya ulitsa 7, Primersk", "label": "Testovaya ulitsa"}
                      for lat, lon in leads],
            "candidate_places": list(names), "top": []}


class TestSitesGate(unittest.TestCase):
    def test_look_alike_pages_and_placed_rows_skip_sites(self):
        self.assertIn("look-alikes", sites_skip_reason({"ris": ris_result(4, 0)}))
        placed = sites_skip_reason({"ris": ris_result(4, 3, [LEAD])})
        self.assertIn("already placed", placed)
        self.assertIn(f"{LEAD[0]},{LEAD[1]}", placed)
        self.assertIn("Yandex search failed", sites_skip_reason({"ris": {"status": "captcha"}}))
        self.assertIn("before saving", sites_skip_reason({"ris": {"error": "boom"}}))

    def test_a_page_whose_matched_rows_all_scored_at_noise_skips_sites(self):
        def ris(frac50s, **row):
            result = ris_result(0, 0)
            result["top"] = [{"row": index, "frac50": value, **row}
                             for index, value in enumerate(frac50s, 1)]
            result["top"].append({"row": 99, "error": "HTTP 404"})  # not downloaded
            return result
        reason = sites_skip_reason({"ris": ris([0.0, 0.0, 0.0005, 0.0])})
        self.assertIn("all 4 matched similar images share no structure", reason)
        self.assertIn("all 1 matched", sites_skip_reason({"ris": ris([0.0])}))  # one is enough
        self.assertIsNone(sites_skip_reason({"ris": ris([])}))           # nothing matched
        self.assertIsNone(sites_skip_reason({"ris": ris([0.0, 0.0, 0.02])}))  # one above
        self.assertIsNone(sites_skip_reason({"ris": ris([0.0, 0.0, 0.0],
                                                        verify_error="boom")}))

    def test_a_ris_that_failed_after_saving_its_page_leaves_sites_that_page(self):
        with tempfile.TemporaryDirectory(dir=TMP) as out:
            crashed = {"error": "ris exceeded 1200s"}  # e.g. the matcher of --match
            self.assertIn("before saving", sites_skip_reason({"ris": crashed}, out=out))
            os.makedirs(os.path.join(out, "ris"))
            with open(os.path.join(out, "ris", "page.html"), "w") as handle:
                handle.write("<html>results</html>")
            self.assertIsNone(sites_skip_reason({"ris": crashed}, out=out))  # sites rereads it
            captcha = {"status": "captcha", "page": os.path.join(out, "ris", "page.html")}
            self.assertIn("Yandex search failed", sites_skip_reason({"ris": captcha}, out=out))

    def test_a_page_name_next_to_the_lead_keeps_sites(self):
        # a landmark: the same_place rows geocode to it and the page's recurring names too
        broch = {"name": "Testfield Broch", "count": 9, "lat": LEAD[0] + 0.01,
                 "lon": LEAD[1] + 0.01, "point_feature": True}
        self.assertIsNone(sites_skip_reason({"ris": ris_result(4, 3, [LEAD],
                                                               FAR_NAMES + [broch])}))
        unplaced = {"name": "Nowhere", "count": 3, "lat": None, "lon": None}
        self.assertIn("already placed", sites_skip_reason(
            {"ris": ris_result(4, 3, [LEAD], FAR_NAMES + [unplaced])}))

    def test_sites_runs_when_it_has_rows_ris_did_not_test(self):
        self.assertIsNone(sites_skip_reason({"ris": ris_result(4, 2)}))  # unplaced rows
        self.assertIsNone(sites_skip_reason({"ris": ris_result(0, 0)}))  # nothing verified
        no_match = {"status": "ok", "page": "/tmp/page.html", "rows": 80, "top": []}
        self.assertIsNone(sites_skip_reason({"ris": no_match}))          # cannot judge
        self.assertIsNone(sites_skip_reason({}))                         # no ris at all
        google = {"status": "ok", "best_guess": ["Test Tower"], "entities": [], "pages": []}
        self.assertIsNone(sites_skip_reason({"ris": ris_result(4, 0), "lens": google}))
        wise = {"result": {"status": "ok", "rows": [{"title": "File:Test.jpg"}]},
                "text": "table"}
        self.assertIsNone(sites_skip_reason({"ris": {"status": "captcha"}, "wise": wise}))

    def test_prelude_items(self):
        self.assertEqual(prelude_item("sites:auto"), ("sites", True))
        self.assertEqual(prelude_item(" exif "), ("exif", False))
        self.assertEqual(PRELUDE_TOOLS, ("exif", "country", "ocr", "ris", "lens"))
        default = cli.build_parser().parse_args(["agent", "q.jpg", "--out", "o"])
        self.assertEqual(tuple(default.prelude.split(",")), PRELUDE_TOOLS)
        self.assertFalse(default.parallel_prelude)


class TestFastPrelude(Case):
    # the gate tests keep sites:auto, which left the default prelude on 2026-12-11
    WITH_SITES = PRELUDE_TOOLS + ("sites:auto",)

    def run_prelude(self, ris, prelude=WITH_SITES, replies=None, **kwargs):
        calls = []

        def execute(tokens):
            calls.append(tokens[0])
            return ris if tokens[0] == "ris" else {"ok": True, "tool": tokens[0]}
        brain = ScriptedLLM(replies or [done("NONE")])
        with mock.patch.object(loop, "_ocr_available", return_value=True), \
                mock.patch.object(loop, "_lens_available", return_value=False):
            final = run_agent(self.image, self.out, max_steps=8, llm=brain, prelude=prelude,
                              execute=execute, registry=brain_registry(vision=False), **kwargs)
        return final, calls, brain

    def test_prelude_sites_obeys_the_time_gate(self):
        # 400 s budget: sites (usual 380 s + 60 s margin) cannot fit, so it is not started
        final, calls, brain = self.run_prelude(ris_result(0, 0), max_seconds=400)
        self.assertNotIn("sites", calls)
        skipped = [entry for entry in trace(self.out) if entry["phase"] == "prelude_skipped"]
        reason = next(entry["reason"] for entry in skipped if entry["tool"] == "sites")
        self.assertIn("too little time left for sites", reason)
        self.assertIn("- sites: too little time", brain.prompts[0][1]["content"])

    def test_cheap_tools_first_and_sites_skipped_when_ris_placed_its_rows(self):
        final, calls, brain = self.run_prelude(
            ris_result(4, 3, [LEAD]), replies=[command("sites IMAGE --out OUT/sites"),
                                               done("NONE")])
        # the prelude: no lens without a key, no sites after a placed ris lead; the brain
        # may still run sites itself (it never ran, so it is no repeat)
        self.assertEqual(calls, ["exif", "country", "ocr", "ris", "sites"])
        skipped = [entry for entry in trace(self.out) if entry["phase"] == "prelude_skipped"]
        self.assertEqual([entry["tool"] for entry in skipped], ["lens", "sites"])
        self.assertIn("already placed", skipped[1]["reason"])
        self.assertIn("sites IMAGE --out OUT/sites", skipped[1]["hint"])
        prompt = brain.prompts[0][1]["content"]
        self.assertIn("PRELUDE SKIPPED:", prompt)
        self.assertIn("- sites: ris already placed", prompt)
        steps = [entry["step"] for entry in trace(self.out) if entry["phase"] == "prelude"]
        self.assertEqual(steps, [0, 1, 2, 3])  # a skip costs no step
        self.assertNotIn("repeat", [entry["phase"] for entry in trace(self.out)])

    def test_sites_runs_when_ris_left_it_something(self):
        _final, calls, _brain = self.run_prelude(ris_result(4, 2))
        self.assertEqual(calls[-1], "sites")

    def test_a_bare_sites_always_runs(self):
        _final, calls, _brain = self.run_prelude(ris_result(4, 0), prelude=("ris", "sites"))
        self.assertEqual(calls, ["ris", "sites"])

    def test_prelude_final_is_the_answer_of_the_prelude_alone(self):
        lead_ris = {"status": "ok", "page": "/tmp/page.html", "table": "t",
                    "counts": {"verified": 1, "same_place": 1},
                    "top": [{"row": 3, "same_place": True, "frac50": 0.2}],
                    "leads": [{"place": "Testovaya", "lat": LEAD[0], "lon": LEAD[1],
                               "rows": [3], "query": "Testovaya 7, Primersk",
                               "label": "Testovaya"}]}
        brain = ScriptedLLM([command("ris IMAGE --out OUT/ris --match"), done("LEAD")])
        final = run_agent(self.image, self.out, max_steps=4, llm=brain, prelude=("exif",),
                          execute=lambda tokens: lead_ris if tokens[0] == "ris" else {})
        self.assertEqual(final["prelude_final"]["verdict"], "NONE")  # before the brain's ris
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), LEAD)
        entry = next(entry for entry in trace(self.out) if entry["phase"] == "prelude_final")
        self.assertEqual(entry["verdict"], "NONE")


class FakeJob:
    def __init__(self, log, tokens, result):
        self.log, self.tokens, self.result = log, tokens, result
        self.started = time.time()
        self.cancelled = False
        log.append(("start", tokens[0]))

    def wait(self, timeout=None):
        self.log.append(("wait", self.tokens[0], timeout))
        return self.result

    def cancel(self):
        self.cancelled = True


DEFAULT_PARALLEL_PRELUDE = loop.PARALLEL_PRELUDE  # before any patch


class TestParallelPrelude(Case):
    # PARALLEL_PRELUDE is empty since the `prior` tool was retired: the machinery is
    # tested with a stand-in member (ocr)
    def setUp(self):
        super().setUp()
        for patcher in (mock.patch.object(loop, "PARALLEL_PRELUDE", ("ocr",)),
                        mock.patch.object(loop, "_ocr_available", return_value=True),
                        mock.patch.object(loop, "_lens_available", return_value=False)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_child_starts_once_country_has_run_and_is_read_in_order(self):
        # country decides the orientation, so the children (which read pixels) wait for it
        log, jobs = [], []

        def start(tokens):
            jobs.append(FakeJob(log, tokens, {"items": [], "tool": tokens[0]}))
            return jobs[-1]

        def execute(tokens):
            log.append(("run", tokens[0]))
            return {"ok": True}
        run_agent(self.image, self.out, max_steps=2, llm=ScriptedLLM([done("NONE")]),
                  execute=execute, prelude=("exif", "country", "ris", "ocr"),
                  parallel_prelude=True, background=start, tool_timeout=900,
                  registry=brain_registry(vision=False))
        self.assertEqual([entry[:2] for entry in log],
                         [("run", "exif"), ("run", "country"), ("start", "ocr"),
                          ("run", "ris"), ("wait", "ocr")])
        self.assertLessEqual(log[4][2], 900)
        entries = [entry for entry in trace(self.out) if entry["phase"] == "prelude"]
        self.assertEqual([entry["command"].split()[0] for entry in entries],
                         ["exif", "country", "ris", "ocr"])
        self.assertTrue(entries[3]["parallel"])
        self.assertEqual([entry["step"] for entry in entries], [0, 1, 2, 3])

    def test_the_default_list_starts_no_child(self):
        self.assertEqual(DEFAULT_PARALLEL_PRELUDE, ())
        log = []
        with mock.patch.object(loop, "PARALLEL_PRELUDE", DEFAULT_PARALLEL_PRELUDE):
            run_agent(self.image, self.out, max_steps=1, llm=ScriptedLLM([done("NONE")]),
                      execute=lambda tokens: log.append(("run", tokens[0])) or {},
                      parallel_prelude=True,
                      background=lambda tokens: log.append(("start", tokens[0])),
                      registry=brain_registry(vision=False))
        self.assertEqual(log, [("run", name) for name in PRELUDE_TOOLS if name != "lens"])

    def test_an_uncollected_child_is_stopped(self):
        log, jobs = [], []

        def start(tokens):
            jobs.append(FakeJob(log, tokens, {}))
            return jobs[-1]

        def slow(tokens):
            time.sleep(0.4)
            return {}
        run_agent(self.image, self.out, max_steps=1, llm=ScriptedLLM([done("NONE")]),
                  execute=slow, prelude=("ris", "ocr"), parallel_prelude=True,
                  background=start, max_seconds=0.3, registry=brain_registry(vision=False))
        self.assertTrue(jobs[0].cancelled)

    def test_injected_tools_without_a_starter_run_in_order(self):
        calls = []
        run_agent(self.image, self.out, max_steps=1, llm=ScriptedLLM([done("NONE")]),
                  execute=lambda tokens: calls.append(tokens[0]) or {},
                  prelude=("country", "exif"), parallel_prelude=True,
                  registry=brain_registry(vision=False))
        self.assertEqual(calls, ["country", "exif"])

    def test_children_run_without_the_gpu_unless_one_is_named(self):
        with mock.patch.dict(os.environ, {"GEOCHAL_AUX_GPU": ""}):
            self.assertEqual(isolated_env()["CUDA_VISIBLE_DEVICES"], "")
        with mock.patch.dict(os.environ, {"GEOCHAL_AUX_GPU": "1"}):
            self.assertEqual(isolated_env()["CUDA_VISIBLE_DEVICES"], "1")

    def test_a_real_child_returns_its_json(self):
        job = IsolatedRun(["clues-to-countries", "--fact", "script=cyrillic"])
        result = job.wait(timeout=120)
        self.assertNotIn("error", result)
        self.assertIn("ranking", result)

    def test_a_child_over_its_limit_is_killed(self):
        import subprocess
        proc = mock.Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("x", 5), 0]
        job = IsolatedRun(["ocr", "q.jpg"], popen=lambda *args, **kwargs: proc)
        self.assertIn("exceeded 5s", job.wait(timeout=5)["error"])
        proc.kill.assert_called_once()


# --------------------------------------------------------------------------- T7


class TestPrompt(Case):
    def state(self, **extra):
        return {"image": self.image, "out": self.out, "step": 3, "hypotheses": [],
                "evidence": [], "history": [], **extra}

    def test_the_rules_go_out_once_and_the_catalog_uses_placeholders(self):
        system, user = _prompt(self.state(), brain_registry(vision=False), 8)
        self.assertEqual(system["content"], RULES)
        self.assertNotIn("HOUSE RULES", user["content"])
        self.assertIn("- [high] sites IMAGE --out OUT/sites", user["content"])
        self.assertIn(f"QUERY IMAGE (IMAGE in commands): {self.image}", user["content"])
        self.assertEqual(user["content"].count(self.image), 1)

    def test_the_last_result_is_shown_once(self):
        result = {"verdict": "NONE", "detail": "x" * 40}
        prelude_entry = {"step": 0, "command": "exif q", "phase": "prelude",
                         "result": json.dumps(result)}
        after_prelude = _prompt(self.state(prelude=[prelude_entry], last_result=result,
                                           last_entry=prelude_entry),
                                brain_registry(vision=False), 8)[1]["content"]
        self.assertNotIn("FULL RESULT OF THE LAST COMMAND", after_prelude)
        decision = {"step": 4, "command": "osm --lat 1 --lon 2", "summary": "SUMMARY-TEXT",
                    "phase": "decision"}
        refused = {"step": 5, "command": "solve x", "summary": "not executed: no"}
        after_step = _prompt(self.state(history=[decision, refused], last_result=result,
                                        last_entry=decision),
                             brain_registry(vision=False), 8)[1]["content"]
        self.assertIn("FULL RESULT OF THE LAST COMMAND", after_step)
        self.assertNotIn("SUMMARY-TEXT", after_step)
        self.assertIn("(full result below)", after_step)
        self.assertIn("not executed: no", after_step)

    def test_time_line(self):
        line = time_line(412.4, 1500)
        self.assertIn("TIME: 412 s used, 1088 s left of 1500 s", line)
        for cost in ("solve ~600 s", "corridor ~600-1200 s", "sites ~300-1000 s"):
            self.assertIn(cost, line)
        self.assertIn("refused when less than its usual cost + 60 s is left (solve 660 s, "
                      "corridor 660 s, sites 960 s)", line)
        self.assertIn("no wall-clock budget", time_line(30))
        brain = ScriptedLLM([done("NONE")])
        run_agent(self.image, self.out, max_steps=2, llm=brain, prelude=(),
                  execute=lambda tokens: {}, max_seconds=1500)
        self.assertIn("TIME: 0 s used, 1500 s left of 1500 s", brain.prompts[0][1]["content"])

    def test_prompt_is_smaller(self):
        # every brain call used to carry the house rules twice (system and user message)
        prelude = [{"step": n, "command": f"tool{n} {self.image}", "phase": "prelude",
                    "result": "r" * 2500} for n in range(6)]
        system, user = _prompt(self.state(prelude=prelude), brain_registry(vision=False), 8)
        self.assertEqual(system["content"].count("HOUSE RULES"), 1)
        self.assertEqual(user["content"].count("HOUSE RULES"), 0)
        # the user message is its parts and little else: a second copy of the rules or of a
        # result would push it past this bound
        parts = (len(catalog_text("IMAGE", "OUT", brain_registry(vision=False)))
                 + len(ACTION_FORMAT)
                 + sum(len(entry["command"]) + len(entry["result"]) + 3 for entry in prelude))
        self.assertGreater(len(RULES), 1000)
        self.assertLess(len(user["content"]), parts + 1000)

    def test_an_empty_last_result_keeps_its_summary(self):
        decision = {"step": 4, "command": "osm --lat 1 --lon 2", "summary": "{}",
                    "phase": "decision"}
        user = _prompt(self.state(history=[decision], last_result={}, last_entry=decision),
                       brain_registry(vision=False), 8)[1]["content"]
        self.assertNotIn("(full result below)", user)  # nothing below would follow it
        self.assertNotIn("FULL RESULT OF THE LAST COMMAND", user)


class TestTimeGate(Case):
    def test_refusal_rule(self):
        self.assertIsNone(time_refusal("solve", 660))
        self.assertIn("not run: solve takes ~600 s", time_refusal("solve", 659))
        self.assertIn("finish now", time_refusal("corridor", 300))
        self.assertIsNone(time_refusal("sites", 960))  # 900 s usual: 5 of 7 runs 2026-12-11
        self.assertIn("it needs 960 s", time_refusal("sites", 959))
        self.assertIsNone(time_refusal("geocode-name", 1))
        self.assertIsNone(time_refusal("solve", None))  # no budget: never refused

    def test_a_slow_tool_is_refused_and_a_cheap_one_runs(self):
        calls = []
        brain = ScriptedLLM([command("sites IMAGE --out OUT/sites"),
                             command("solve IMAGE --bbox 47.0,9.0,47.1,9.1 --out OUT/solve"),
                             done("NONE")])
        run_agent(self.image, self.out, max_steps=4, llm=brain, prelude=(),
                  execute=lambda tokens: calls.append(tokens[0]) or {"rows": []},
                  max_seconds=800)
        self.assertEqual(calls, ["solve"])  # sites needs 960 s, solve 660 s
        refused = next(entry for entry in trace(self.out) if entry["phase"] == "time_refused")
        self.assertTrue(refused["command"].startswith("sites"))
        warning = brain.prompts[1][1]["content"].split("WARNING: ")[1]
        self.assertTrue(warning.startswith("not run: sites takes ~300-1000 s"))

    def test_a_partial_corridor_with_no_time_left_is_reported_not_rerun(self):
        clock = Clock()
        partial = {"verdict": "LEAD", "partial": True, "unlisted_sites": 4,
                   "error": "matcher error", "table": "t",
                   "candidate": {"site": "Testov halt", "lat": LEAD[0], "lon": LEAD[1],
                                 "accepted": 1, "verified": 3}, "rows": []}
        calls = []

        def execute(tokens):
            calls.append(tokens)
            clock.advance(560)  # the corridor took most of the budget
            return partial
        brain = ScriptedLLM([command("corridor IMAGE --clue Testov --out OUT/corridor"),
                             command("corridor IMAGE --clue Testov --out OUT/corridor2"),
                             done("LEAD")])
        with mock.patch.object(loop, "time", types.SimpleNamespace(time=clock.time)):
            final = run_agent(self.image, self.out, max_steps=5, llm=brain, prelude=(),
                              execute=execute, max_seconds=1200)
        self.assertEqual(len(calls), 1)
        nudge = brain.prompts[1][1]["content"].split("WARNING: ")[1]
        self.assertIn("too little time is left for the rerun", nudge)
        self.assertIn("4 sites stayed unlisted", nudge)
        self.assertNotIn("The rerun:", nudge)
        self.assertIn("not run: corridor", brain.prompts[2][1]["content"])
        self.assertEqual(final["verdict"], "LEAD")

    def test_inside_the_reserve_the_brain_gets_one_call_to_finish(self):
        clock = Clock()
        calls = []

        def execute(tokens):
            calls.append(tokens[0])
            clock.advance(560)  # 600 s budget: 40 s left, inside the 60 s reserve
            return {"hits": []}
        brain = ScriptedLLM([command('geocode-name "Testplace"'),
                             command('geocode-name "Otherplace"'), done("NONE")])
        with mock.patch.object(loop, "time", types.SimpleNamespace(time=clock.time)):
            final = run_agent(self.image, self.out, max_steps=6, llm=brain, prelude=(),
                              execute=execute, max_seconds=600)
        self.assertEqual(calls, ["geocode-name"])
        self.assertIn("TIME IS UP", brain.prompts[1][1]["content"])
        self.assertEqual(len(brain.prompts), 2)  # the command it asked for ended the run
        self.assertIn("wall-clock budget exhausted", final["thought"])
        self.assertIn("time_refused", [entry["phase"] for entry in trace(self.out)])

    def test_tools_stop_before_the_reserve(self):
        clock = Clock()
        limits = []

        def fake_limit(seconds, repeat=None):
            limits.append(seconds)
            return mock.MagicMock()
        brain = ScriptedLLM([command('geocode-name "Testplace"'), done("NONE")])
        with mock.patch.object(loop, "time", types.SimpleNamespace(time=clock.time)), \
                mock.patch.object(loop, "time_limit", fake_limit):
            run_agent(self.image, self.out, max_steps=3, llm=brain, prelude=(),
                      execute=lambda tokens: {"hits": []}, max_seconds=1000,
                      tool_timeout=5000)
        self.assertEqual(limits, [940])  # 1000 s budget minus the 60 s reserve


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- review fixes


def claude_brain(folder):
    brain_dir = os.path.join(folder, "brain")
    os.makedirs(os.path.join(brain_dir, ".git"), exist_ok=True)
    return ClaudeCodeLLM(brain_dir=brain_dir, backoff=0)


class TestClaudeLimitWording(Case):
    """The claude CLI's limit notices (claude 2.1.341 strings) are quotas; hiccups are not."""
    LIMITS = ("You've hit your session limit · resets 3pm",
              "You've hit your monthly spend limit · /usage-credits to raise it.",
              "You've hit your channel's monthly spend limit.",
              "You've hit your fast limit",
              "You've reached your Fable limit for this week.",
              "You're out of usage credits. Run /usage-credits to keep using",
              "You're out of extra usage",
              "Your org is out of usage · contact your admin",
              "Credit balance too low · Add funds",
              "Spend limit: spend limit reached · resets 1am",
              "Usage is paused for your organization. For help, please contact support.")
    NOT_LIMITS = ("Server is temporarily limiting requests (not your usage limit)",
                  "Claude is temporarily limiting requests to the usage page (not your usage "
                  "limit). Try again in a moment.",
                  "Approaching usage limit", "Your usage limit has reset",
                  "You're now using extra usage", "API Error: 529 overloaded",
                  "rate limit exceeded, retry later")

    def test_limit_notices_and_hiccups(self):
        for text in self.LIMITS:
            self.assertEqual(claude_quota(text), "unknown", text)
        for text in self.NOT_LIMITS:
            self.assertIsNone(claude_quota(text), text)

    def test_a_session_limit_ends_the_run_invalid_after_one_call(self):
        for text in self.LIMITS[:2]:
            limited = claude_stream({"type": "result", "is_error": True, "result": text})
            out = os.path.join(self.tmp, f"run{len(text)}")
            with mock.patch.object(llm_mod.subprocess, "run", return_value=limited) as run, \
                    mock.patch.object(llm_mod.time, "sleep") as sleep:
                final = run_agent(self.image, out, max_steps=4, llm=claude_brain(self.tmp),
                                  prelude=(), execute=lambda tokens: {})
            self.assertEqual(run.call_count, 1)
            sleep.assert_not_called()
            self.assertEqual(final["invalid"], "quota")


class TestZeroRetryTime(Case):
    def test_a_zero_retry_time_still_waits_and_gives_up(self):
        brain = OpenCodeLLM(model="opencode/x-free")  # no deadline: only the wait cap stops it
        with mock.patch("subprocess.run", return_value=opencode_quota(0)) as run, \
                mock.patch("time.sleep") as sleep, self.assertRaises(LLMQuotaError):
            brain.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(run.call_count, 5)  # the first try, then one after each of 4 waits
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(len(delays), 4)
        for delay in delays:
            self.assertGreaterEqual(delay, llm_mod.QUOTA_RETRY_MIN_S - 0.1)
            self.assertLessEqual(delay, llm_mod.QUOTA_RETRY_MIN_S * 1.2 + 0.1)


def _gone(pid, seconds=10.0):
    """True once ``pid`` has exited (gone, or a zombie waiting for init)."""
    end = time.time() + seconds
    while time.time() < end:
        try:
            with open(f"/proc/{pid}/stat") as handle:
                if handle.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except (OSError, IndexError):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
        time.sleep(0.05)
    return False


@unittest.skipUnless(sys.platform.startswith("linux"), "process groups and /proc: Linux")
class TestParallelChildCleanup(Case):

    def test_sigterm_lets_the_agent_clean_up_its_children(self):
        import subprocess
        marker = os.path.join(self.tmp, "cleaned")
        code = ("import os, signal, sys, time\n"
                "from geochallenge.cli import _exit_on_sigterm\n"
                "_exit_on_sigterm()\n"
                "try:\n"
                "    os.kill(os.getpid(), signal.SIGTERM)\n"
                "    time.sleep(5)\n"
                "finally:\n"
                "    open(sys.argv[1], 'w').write('cleaned')\n")
        proc = subprocess.run([sys.executable, "-c", code, marker], timeout=30)
        self.assertEqual(proc.returncode, 128 + 15)
        self.assertTrue(os.path.exists(marker))  # the finally block ran
    def test_a_stopped_child_takes_its_own_children_along(self):
        import signal
        import subprocess
        pidfile = os.path.join(self.tmp, "grandchild.pid")
        child = ("import subprocess, sys; "
                 "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                 f"open({pidfile!r} + '.tmp', 'w').write(str(p.pid)); "
                 f"__import__('os').replace({pidfile!r} + '.tmp', {pidfile!r}); p.wait()")

        def popen(argv, **kwargs):  # the same Popen call, a two-level child instead of a tool
            return subprocess.Popen([sys.executable, "-c", child], **kwargs)

        for stop in (lambda job: job.cancel(), lambda job: job.wait(timeout=0.2)):
            if os.path.exists(pidfile):
                os.remove(pidfile)
            job = IsolatedRun(["ocr", "q.jpg"], popen=popen)
            end = time.time() + 20
            while not os.path.exists(pidfile) and time.time() < end:
                time.sleep(0.05)
            with open(pidfile) as handle:
                grandchild = int(handle.read())
            self.addCleanup(lambda pid=grandchild: _kill_quietly(pid, signal.SIGKILL))
            stop(job)
            self.assertTrue(_gone(grandchild), "the grandchild outlived its stopped parent")


def _kill_quietly(pid, sig):
    try:
        os.kill(pid, sig)
    except OSError:
        pass


class TestSessionWithTheFastLoop(Case):
    """--llm session and session mode after the merge with main."""

    def play(self, replies):
        import threading

        def run():
            for turn, reply in enumerate(replies, 1):
                path = os.path.join(self.out, "session", f"turn_{turn:03d}")
                end = time.time() + 10
                while not os.path.exists(path + ".prompt.txt") and time.time() < end:
                    time.sleep(0.01)
                with open(path + ".reply.txt.tmp", "w") as handle:
                    handle.write(reply)
                os.replace(path + ".reply.txt.tmp", path + ".reply.txt")
        thread = threading.Thread(target=run)
        thread.start()
        return thread

    def prompt(self, turn):
        with open(os.path.join(self.out, "session", f"turn_{turn:03d}.prompt.txt")) as handle:
            return handle.read()

    def test_turn_one_carries_the_house_rules_and_later_turns_the_time(self):
        brain = llm_mod.SessionLLM(out=self.out, poll=0.01, timeout=10)
        player = self.play([command('geocode-name "Testplace"'), done("NONE")])
        run_agent(self.image, self.out, max_steps=3, llm=brain, prelude=(),
                  execute=lambda tokens: {"hits": []}, max_seconds=1500)
        player.join()
        one, two = self.prompt(1), self.prompt(2)
        self.assertIn("HOUSE RULES", one)  # the system message: only turn 1 carries it
        self.assertIn(RULES.splitlines()[3], one)
        self.assertIn("TIME: ", one)
        self.assertNotIn("HOUSE RULES", two)
        self.assertIn("TIME: ", two)
        self.assertIn("COMMANDS ALREADY RUN", two)

    def test_after_the_inventory_turn_later_turns_point_at_the_first_decision_prompt(self):
        from PIL import Image
        Image.new("RGB", (64, 48), (90, 120, 160)).save(self.image, "JPEG")
        brain = llm_mod.SessionLLM(out=self.out, poll=0.01, timeout=10)
        player = self.play(['{"text": [], "countries": []}', command('geocode-name "Testplace"'),
                            command('geocode-name "Otherplace"'), done("NONE")])
        run_agent(self.image, self.out, max_steps=4, llm=brain, prelude=("exif",),
                  execute=lambda tokens: {"hits": []}, max_seconds=1500, vision=True,
                  inventory=True)
        player.join()
        inventory, first, later = self.prompt(1), self.prompt(2), self.prompt(3)
        self.assertNotIn("HOUSE RULES", inventory)     # turn 1 is the visual inventory
        self.assertIn("HOUSE RULES", first)            # the first decision prompt is whole
        self.assertIn("PRELUDE RESULTS", first)
        self.assertIn("geocode-name", first)           # the catalog
        self.assertNotIn("HOUSE RULES", later)
        self.assertIn("see turn_002.prompt.txt", later)  # not the inventory's file
        self.assertNotIn("turn_001.prompt.txt", later)

    def test_the_wait_for_a_reply_ends_with_the_budget(self):
        brain = llm_mod.SessionLLM(out=self.out, poll=0.01, timeout=600)
        brain.deadline = time.time() + 1.5
        began = time.time()
        with self.assertRaises(LLMError):
            brain.complete([{"role": "user", "content": "STEP 1 of 2"}])
        self.assertLess(time.time() - began, 5)
        brain.deadline = time.time() - 1  # used up: no prompt goes out at all
        with self.assertRaises(LLMError):
            brain.complete([{"role": "user", "content": "STEP 2 of 2"}])
        self.assertTrue(os.path.exists(os.path.join(self.out, "session",
                                                    "turn_001.prompt.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "session",
                                                     "turn_002.prompt.txt")))

    def start(self, ris, out):
        from geochallenge.agent import session
        ran = []

        def tools(tokens):
            ran.append(tokens[0])
            return ris if tokens[0] == "ris" else {"sites": []}
        with mock.patch.object(loop, "_lens_available", return_value=False):
            text = session.start(self.image, out, prelude=("ris", "lens", "sites:auto"),
                                 executor=tools)
        return ran, text

    def test_session_start_follows_the_sites_gate(self):
        ran, text = self.start(ris_result(4, 0), os.path.join(self.tmp, "a"))
        self.assertEqual(ran, ["ris"])
        self.assertIn("[skipped] sites: none of the 4 verified similar images", text)
        self.assertIn("run `sites IMAGE --out OUT/sites` yourself", text)
        self.assertNotIn("not registered", text)
        no_match = {"status": "ok", "page": "/tmp/page.html", "rows": 80, "top": []}
        ran, _text = self.start(no_match, os.path.join(self.tmp, "b"))
        self.assertEqual(ran, ["ris", "sites"])

    def test_session_start_default_is_the_agent_prelude(self):
        args = cli.build_parser().parse_args(["session", "start", "q.jpg"])
        self.assertEqual(tuple(args.prelude.split(",")), PRELUDE_TOOLS)
