"""Free session mode: a session runs the tools itself; the code judges its answer."""
import json
import os
import tempfile
import unittest
from unittest import mock

from geochallenge.agent import loop, session
from geochallenge.cli import build_parser

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
FOUND = {"top": [{"verdict": "FOUND", "lat": -22.5, "lon": -61.0, "z": 9.2, "consistency": 2}]}


class FakeTools:
    """Answers each tool by name; records what ran."""

    def __init__(self, answers=None):
        self.answers = answers or {}
        self.ran = []

    def __call__(self, tokens):
        self.ran.append(tokens)
        return self.answers.get(tokens[0], {"items": []})


class TestSessionMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.out = os.path.join(self.tmp.name, "run")
        self.image = os.path.join(self.tmp.name, "query.jpg")
        with open(self.image, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0fake")

    def tearDown(self):
        self.tmp.cleanup()

    def test_start_logs_the_prelude_and_refuses_a_second_start(self):
        tools = FakeTools()
        with mock.patch.object(loop, "_ocr_available", return_value=True):  # any machine
            text = session.start(self.image, self.out, prelude=("exif", "ocr"), executor=tools)
        self.assertEqual([tokens[0] for tokens in tools.ran], ["exif", "ocr"])
        self.assertIn("$ exif", text)
        self.assertEqual(len(session._entries(self.out)), 2)
        with self.assertRaises(SystemExit):
            session.start(self.image, self.out, prelude=("exif",), executor=tools)

    def test_a_claim_without_a_confirming_record_is_downgraded(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["ocr", self.image], executor=FakeTools())
        final = session.final(self.out, {"done": True, "verdict": "CONFIRMED",
                                         "location": {"name": "Example Gate",
                                                      "lat": -22.5, "lon": -61.0}},
                              reverse_geocoder=None)
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIsNone(final["location"].get("lat"))  # typed coordinates are dropped
        with open(os.path.join(self.out, "final.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["verdict"], "LEAD")

    def test_a_lead_keeps_coordinates_it_copied_from_a_tool_result(self):
        # e.g. the brain read "Testova 26" on a house and geocoded it
        hit = {"hits": [{"name": "Testova 26, Primersk", "lat": 56.0412, "lon": 92.9087}]}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["geocode-name", "Testova 26, Primersk"],
                         executor=FakeTools({"geocode-name": hit}))
        final = session.final(self.out, {"verdict": "LEAD", "radius_km": 1,
                                         "location": {"name": "Testova 26",
                                                      "lat": 56.0412, "lon": 92.9087}},
                              reverse_geocoder=None)
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]),
                         (56.0412, 92.9087))
        self.assertEqual(final["location"]["uncertainty_km"], 1)
        # coordinates no tool returned are typed, not copied: dropped
        typed = session.final(self.out, {"verdict": "LEAD", "location": {
            "name": "Somewhere", "lat": 50.0, "lon": 10.0}}, reverse_geocoder=None)
        self.assertIsNone(typed["location"].get("lat"))
        # nor are points a tool returned around coordinates that were typed in
        near = {"items": [{"name": "Cafe", "lat": 50.0001, "lon": 10.0001}]}
        session.run_tool(self.out, ["osm", "--lat", "50.0", "--lon", "10.0", "--radius", "250"],
                         executor=FakeTools({"osm": near}))
        laundered = session.final(self.out, {"verdict": "LEAD", "location": {
            "name": "Cafe", "lat": 50.0001, "lon": 10.0001}}, reverse_geocoder=None)
        self.assertIsNone(laundered["location"].get("lat"))

    def _scan_then_solve(self, solved_boxes, none_box):
        """A ring scan of three ranked tiles and an empty one, solves of SOLVED_BOXES, then a
        NONE on NONE_BOX; returns that NONE's logged result."""
        tiles = {"tiles": [{"cell": [20.03, 30.10], "bbox": "19.97,30.04,20.09,30.16", "top": 0.147},
                           {"cell": [20.03, 29.98], "bbox": "19.97,29.92,20.09,30.04", "top": 0.140},
                           {"cell": [20.15, 29.98], "bbox": "20.09,29.92,20.21,30.04", "top": 0.124},
                           {"cell": [20.39, 29.86], "bbox": "20.33,29.8,20.45,29.92", "top": None}]}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["scan", self.image, "--cell", "10.18,40.10"],
                         executor=FakeTools({"scan": {"tiles": [
                             {"cell": [10.18, 40.10], "bbox": "10.12,40.04,10.24,40.16",
                              "top": 0.113}]}}))
        session.run_tool(self.out, ["scan", self.image, "--area", "19.85,29.80,20.45,30.40"],
                         executor=FakeTools({"scan": tiles}))
        none = {"verdict": "NONE", "reading": "NONE: no view reached a match score of 0.003"}
        for box in solved_boxes:
            session.run_tool(self.out, ["solve", self.image, "--bbox", box, "--out",
                                        os.path.join(self.out, "s" + box[:5])],
                             executor=FakeTools({"solve": none}))
        return session.run_tool(self.out, ["solve", self.image, "--bbox", none_box, "--out",
                                           os.path.join(self.out, "solve1")],
                                executor=FakeTools({"solve": none}))["result"]

    def test_a_scan_prints_ready_solve_lines_for_its_best_tiles(self):
        # a benchmark session retyped the best tile's box 0.036 deg off and solved a box that
        # left the place outside; copied lines keep the scan's exact boxes
        tiles = {"tiles": [{"cell": [20.03, 30.10], "bbox": "19.97,30.04,20.09,30.16", "top": 0.147},
                           {"cell": [20.03, 29.98], "bbox": "19.97,29.92,20.09,30.04", "top": 0.140},
                           {"cell": [20.15, 29.98], "bbox": "20.09,29.92,20.21,30.04", "top": 0.124},
                           {"cell": [20.27, 29.98], "bbox": "20.21,29.92,20.33,30.04", "top": 0.101},
                           {"cell": [20.39, 29.86], "bbox": "20.33,29.8,20.45,29.92", "top": None}]}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["solve", self.image, "--bbox", "19.97,29.92,20.09,30.04"],
                         executor=FakeTools({"solve": {"verdict": "NONE"}}))
        result = session.run_tool(self.out, ["scan", self.image, "--area", "19.85,29.80,20.45,30.40"],
                                  executor=FakeTools({"scan": tiles}))["result"]
        lines = result["solve_lines"]
        self.assertEqual([line.split("--bbox ")[1].split()[0] for line in lines],
                         ["19.97,30.04,20.09,30.16", "20.09,29.92,20.21,30.04",
                          "20.21,29.92,20.33,30.04"])  # the solved second tile is skipped
        self.assertTrue(all(line.startswith(f"solve {self.image} --bbox ") for line in lines))
        self.assertTrue(all("--out " + self.out in line for line in lines))

    def test_a_result_with_a_text_field_is_shown_whole(self):
        # word-hint repeats the words asked for, lens gives the page's text beside its rows:
        # only the executor's envelope ({"result", "text"}) stands for a tool's own print
        lens = {"status": "ok", "text": "page words", "rows": [{"title": "Fortville halt"}]}
        self.assertEqual(session._shown(lens), lens)
        self.assertEqual(session._shown({"result": lens, "text": "a table"}), "a table")

    def test_a_big_scan_prints_its_solve_lines_before_the_cut(self):
        tiles = {"tiles": [{"cell": [20.0 + k * 0.12, 30.0], "top": 0.2 - k / 1000,
                            "bbox": f"{19.94 + k * 0.12:g},29.94,{20.06 + k * 0.12:g},30.06",
                            "panos": 9000, "scanned": 125, "spacing_m": 640.0,
                            "top_pano": {"panoid": "x" * 22, "lat": 20.0, "lon": 30.0}}
                           for k in range(60)]}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        entry = session.run_tool(self.out, ["scan", self.image, "--area", "19.9,29.9,27.1,30.1"],
                                 executor=FakeTools({"scan": tiles}))
        text = json.dumps(session._shown(entry["result"]), ensure_ascii=False)
        self.assertGreater(len(text), session.PRINT_CHARS)
        self.assertLess(text.index('"solve_lines"'), session.PRINT_CHARS)

    def test_a_scan_without_scored_tiles_prints_no_solve_lines(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        result = session.run_tool(self.out, ["scan", self.image, "--cell", "10.18,40.10"],
                                  executor=FakeTools({"scan": {"tiles": [
                                      {"cell": [10.18, 40.10], "bbox": "10.12,40.04,10.24,40.16",
                                       "note": "no Street View coverage in this tile"}]}}))["result"]
        self.assertNotIn("solve_lines", result)

    def test_a_none_names_the_next_tile_of_the_scan_that_proposed_it(self):
        # a pilot session (2026-12-13) read "solve the scan's next tile" as its first cell
        # scan's second tile, far away; the place was the ring's third tile
        result = self._scan_then_solve([], "19.97,30.04,20.09,30.16")
        self.assertIn("--bbox 19.97,29.92,20.09,30.04", result["next"])
        self.assertTrue(result["next"].startswith(f"solve {self.image} --bbox"))

    def test_the_next_tile_skips_tiles_already_solved(self):
        result = self._scan_then_solve(["19.97,30.04,20.09,30.16"], "19.97,29.920,20.09,30.04")
        self.assertIn("--bbox 20.09,29.92,20.21,30.04", result["next"])

    def test_no_next_tile_once_every_scored_tile_was_solved(self):
        result = self._scan_then_solve(["19.97,30.04,20.09,30.16", "19.97,29.92,20.09,30.04"],
                                       "20.09,29.92,20.21,30.04")
        self.assertNotIn("next", result)

    def test_a_solve_no_scan_proposed_gets_no_next_tile(self):
        result = self._scan_then_solve([], "10.0,10.0,10.12,10.12")
        self.assertNotIn("next", result)

    def test_a_final_with_an_unrun_next_tile_is_judged_at_once(self):
        # the next line is a suggestion: a final is never held back for it
        result = self._scan_then_solve([], "19.97,30.04,20.09,30.16")
        self.assertIn("next", result)
        claim = {"verdict": "LEAD", "location": {"name": "x", "lat": 20.0, "lon": 30.0}}
        final = session.final(self.out, claim, reverse_geocoder=None)
        self.assertEqual(final["verdict"], "LEAD")
        self.assertNotIn("refused", final)
        self.assertTrue(os.path.exists(os.path.join(self.out, "final.json")))

    def test_cli_final_prints_the_verdict_with_an_unrun_next_tile(self):
        self._scan_then_solve([], "19.97,30.04,20.09,30.16")
        args = build_parser().parse_args(["session", "final", self.out, "--claim",
                                          '{"verdict": "NONE"}'])
        with mock.patch.object(session, "reverse_geocoder_cached", None):
            obj, _text = session.cmd_session(args)
        self.assertEqual(obj["verdict"], "NONE")
        self.assertNotIn("refused", obj)

    def test_a_stronger_record_still_beats_a_copied_point(self):
        hit = {"hits": [{"name": "Elsewhere", "lat": -20.0, "lon": -60.0}]}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["geocode-name", "Elsewhere"],
                         executor=FakeTools({"geocode-name": hit}))
        session.run_tool(self.out, ["solve", self.image, "--bbox", "-22.6,-61.1,-22.4,-60.9",
                                    "--out", os.path.join(self.out, "solve")],
                         executor=FakeTools({"solve": FOUND}))
        final = session.final(self.out, {"verdict": "LEAD", "location": {
            "name": "Elsewhere", "lat": -20.0, "lon": -60.0}}, reverse_geocoder=None)
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), (-22.5, -61.0))

    def test_a_logged_solve_found_on_the_query_confirms(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["solve", self.image, "--bbox", "-22.6,-61.1,-22.4,-60.9",
                                    "--out", os.path.join(self.out, "solve")],
                         executor=FakeTools({"solve": FOUND}))
        final = session.final(self.out, {"done": True, "verdict": "CONFIRMED",
                                         "location": {"name": "Example Gate"}},
                              reverse_geocoder=None)
        self.assertEqual(final["verdict"], "CONFIRMED")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), (-22.5, -61.0))
        self.assertEqual(final["evidence"][0]["kind"], "solver_found")

    def test_a_solve_on_another_image_confirms_nothing(self):
        other = os.path.join(self.tmp.name, "reference.jpg")
        with open(other, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0other")
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        session.run_tool(self.out, ["solve", other, "--bbox", "-22.6,-61.1,-22.4,-60.9",
                                    "--out", os.path.join(self.out, "solve")],
                         executor=FakeTools({"solve": FOUND}))
        final = session.final(self.out, {"done": True, "verdict": "CONFIRMED",
                                         "location": {"name": "Example Gate"}},
                              reverse_geocoder=None)
        self.assertEqual(final["verdict"], "LEAD")

    def test_an_unregistered_command_is_logged_as_an_error_not_run(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        tools = FakeTools()
        entry = session.run_tool(self.out, ["rm", "-rf", "/"], executor=tools)
        self.assertEqual(tools.ran, [])
        self.assertIn("error", entry["result"])

    def test_help_returns_the_tools_own_help_and_runs_nothing(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        tools = FakeTools()
        entry = session.run_tool(self.out, ["scan", "--help"], executor=tools)
        self.assertEqual(tools.ran, [])
        self.assertIn("--cell", entry["result"]["help"])

    def test_bad_arguments_come_back_with_the_usage_line(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())

        def exits(command):
            raise SystemExit(2)
        entry = session.run_tool(self.out, ["scan", self.image, "--cell", "1,2"], executor=exits)
        self.assertIn("usage:", entry["result"]["error"])
        self.assertIn("--cell", entry["result"]["error"])

    def test_a_running_tool_leaves_a_marker_until_its_result_is_logged(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        marker = session._running_path(self.out)
        seen = []

        def tool(tokens):
            seen.append(json.load(open(marker))["command"])
            return {"tiles": []}
        session.run_tool(self.out, ["scan", self.image, "--cell", "1,2"], executor=tool)
        self.assertTrue(seen[0].startswith("scan "))
        self.assertFalse(os.path.exists(marker))
        status = session.wait(self.out, max_seconds=0)  # nothing running: the last step
        self.assertEqual((status["status"], status["step"]), ("idle", 0))
        self.assertEqual(status["result"], {"tiles": []})

    def test_wait_reports_running_lost_and_done(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        marker = session._running_path(self.out)
        with open(marker, "w") as handle:  # this test process stands in for a live tool
            json.dump({"command": "solve q --bbox 1,2,3,4", "pid": os.getpid(), "began": 0}, handle)
        self.assertEqual(session.wait(self.out, max_seconds=0)["status"], "running")
        ticks = []

        def finish(_seconds):  # the tool logs its step while we wait
            ticks.append(1)
            session.run_tool(self.out, ["ocr", self.image], executor=FakeTools())
        status = session.wait(self.out, max_seconds=60, sleep=finish)
        self.assertEqual((status["status"], status["command"].split()[0]), ("done", "ocr"))
        with open(marker, "w") as handle:  # a process id that cannot be alive
            json.dump({"command": "scan q", "pid": 2 ** 22 + 12345, "began": 0}, handle)
        self.assertEqual(session.wait(self.out, max_seconds=60)["status"], "lost")
        self.assertFalse(os.path.exists(marker))

    def test_cli_wait_takes_max_wait_after_the_target(self):
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        args = build_parser().parse_args(["session", "wait", self.out, "--max-wait", "0"])
        obj, text = session.cmd_session(args)
        self.assertEqual(obj["status"], "idle")
        self.assertIn("no session tool has run yet", text)

    def test_a_long_result_prints_its_short_fields_before_the_long_ones(self):
        # a benchmark run (2026-12-12): solve's verdict, top and gate checks came after 140 KB of
        # rows, past the print limit; the session saw only "partial" and filed the country
        # point, 56 km off, while the solve's top was 0.26 km off
        rows = [{"panoid": f"p{index}", "lat": 61.5, "lon": 23.23, "frac50": 0.01}
                for index in range(400)]
        solve = {"error": "ran out of time, result is partial", "partial": True,
                 "stages": {"log": rows[:100]}, "rows": rows, "verdict": "LEAD",
                 "top": {"panoid": "TOPPANO", "lat": 61.504, "lon": 23.2232},
                 "gate_checks": {"top": True, "far": False}}
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        args = build_parser().parse_args(
            ["session", "run", self.out, "--", "solve", "q.jpg", "--bbox", "1,2,3,4"])
        with mock.patch.object(session, "Executor") as executor:
            executor.return_value.run = FakeTools({"solve": solve})
            _obj, text = session.cmd_session(args)
        for shown in ('"verdict": "LEAD"', "TOPPANO", '"gate_checks"', "ran out of time"):
            self.assertIn(shown, text)
        args = build_parser().parse_args(["session", "wait", self.out, "--max-wait", "0"])
        _obj, text = session.cmd_session(args)
        for shown in ('"verdict": "LEAD"', "TOPPANO", '"gate_checks"'):
            self.assertIn(shown, text)

    def test_cli_parses_tool_args_after_the_separator(self):
        args = build_parser().parse_args(
            ["session", "run", "OUT", "--", "solve", "q.jpg", "--bbox", "1,2,3,4", "--out", "x"])
        self.assertEqual((args.action, args.target), ("run", "OUT"))
        self.assertEqual(args.rest[-6:], ["solve", "q.jpg", "--bbox", "1,2,3,4", "--out", "x"])
        self.assertIsNone(args.out)  # the tool's --out is not the session's

    def test_cli_start_and_final_take_their_options_after_the_target(self):
        from unittest import mock
        args = build_parser().parse_args(["session", "start", self.image, "--out", self.out,
                                          "--prelude", ""])
        with mock.patch.object(session, "start", return_value="") as start:
            session.cmd_session(args)
        self.assertEqual(start.call_args[0][:2], (self.image, self.out))
        self.assertEqual(start.call_args[1]["prelude"], ())
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        args = build_parser().parse_args(["session", "final", self.out, "--claim",
                                          '{"done": true, "verdict": "NONE"}'])
        with mock.patch.object(session, "reverse_geocoder_cached", None):
            obj, _text = session.cmd_session(args)
        self.assertEqual(obj["claimed_verdict"], "NONE")


class TestSolveOverlap(unittest.TestCase):
    """A solve box mostly inside one already solved searches the same views again. A user
    session (2026-12-17) scanned two cells 0.8 km apart; the NONE's next line named the
    second tile, 90 % inside the first, and the session paid ten minutes for it.
    Made-up coordinates."""
    BOX = "30.0,50.0,30.12,50.12"
    NUDGED = "30.007,50.008,30.127,50.128"  # ~88 % inside BOX
    HALF_OFF = "30.0,50.07,30.12,50.19"      # 42 % inside BOX
    FAR = "30.12,50.0,30.24,50.12"          # BOX's northern neighbour
    NONE = {"verdict": "NONE", "reading": "NONE: no view reached a match score of 0.003"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "run")
        self.image = os.path.join(self.tmp.name, "query.jpg")
        with open(self.image, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0fake")
        session.start(self.image, self.out, prelude=(), executor=FakeTools())

    def solve(self, box, answer=None):
        tools = FakeTools({"solve": answer or self.NONE})
        entry = session.run_tool(self.out, ["solve", self.image, "--bbox", box, "--out",
                                            os.path.join(self.out, "solve_" + box[:12])],
                                 executor=tools)
        return entry["result"], tools.ran

    def scan(self, *boxes):
        tiles = [{"cell": [0, 0], "bbox": box, "top": 0.2 - k / 100}
                 for k, box in enumerate(boxes)]
        return session.run_tool(self.out, ["scan", self.image, "--cell", "30.06,50.06"],
                                executor=FakeTools({"scan": {"tiles": tiles}}))["result"]

    def test_a_solve_mostly_inside_a_solved_box_is_refused_unrun(self):
        self.solve(self.BOX)
        result, ran = self.solve(self.NUDGED)
        self.assertEqual(ran, [])
        self.assertIn("inside", result["error"])
        self.assertIn(self.BOX, result["error"])  # names the solve that covered it

    def test_a_solve_at_most_half_inside_runs(self):
        self.solve(self.BOX)
        _result, ran = self.solve(self.HALF_OFF)
        self.assertEqual(len(ran), 1)

    def test_a_partial_solve_does_not_block_its_retry(self):
        # a matcher crash leaves views unscored: that box was not searched
        self.solve(self.BOX, {"verdict": "NONE", "partial": True, "error": "matcher died"})
        _result, ran = self.solve(self.NUDGED)
        self.assertEqual(len(ran), 1)

    def test_a_refusal_offers_the_next_unsearched_tile(self):
        self.scan(self.BOX, self.NUDGED, self.FAR)
        self.solve(self.BOX)
        result, ran = self.solve(self.NUDGED)
        self.assertEqual(ran, [])
        self.assertIn(f"--bbox {self.FAR} ", result["next"])

    def test_the_next_tile_skips_a_tile_mostly_inside_the_solved_box(self):
        self.scan(self.BOX, self.NUDGED, self.FAR)
        result, _ran = self.solve(self.BOX)
        self.assertIn(f"--bbox {self.FAR} ", result["next"])

    def test_the_refusal_says_how_far_to_shift(self):
        self.solve(self.BOX)
        result, _ran = self.solve(self.NUDGED)
        self.assertIn("less than half inside", result["error"])

    def test_a_skyline_solve_and_a_tile_solve_never_block_each_other(self):
        # --landmark/--crest fit a skyline: another search than the tile's Street View
        self.solve(self.BOX)
        crest = FakeTools({"solve": self.NONE})
        session.run_tool(self.out, ["solve", self.image, "--bbox", self.NUDGED, "--crest",
                                    "--out", os.path.join(self.out, "crest")], executor=crest)
        self.assertEqual(len(crest.ran), 1)
        _result, ran = self.solve("30.003,50.003,30.123,50.123")  # inside the crest box only
        self.assertEqual(ran, [])  # refused by BOX, the tile solve
        session.run_tool(self.out, ["solve", self.image, "--bbox", self.FAR, "--landmark",
                                    "Example Peak", "--out", os.path.join(self.out, "lm")],
                         executor=FakeTools({"solve": self.NONE}))
        _result, ran = self.solve("30.125,50.0,30.245,50.12")  # inside the landmark box
        self.assertEqual(len(ran), 1)

    def test_an_unreadable_bbox_is_never_refused(self):
        self.solve(self.BOX)
        _result, ran = self.solve("30.0,50.0,30.12")
        self.assertEqual(len(ran), 1)

    def test_box_share_edges(self):
        from geochallenge.util import box_share
        tile = (30.0, 50.0, 30.12, 50.12)
        self.assertEqual(box_share(tile, tile), 1.0)
        self.assertEqual(box_share((30.0, 50.12, 30.12, 50.24), tile), 0.0)  # touching
        self.assertEqual(box_share((30.03, 50.03, 30.09, 50.09), tile), 1.0)  # inside it
        self.assertAlmostEqual(box_share(tile, (30.03, 50.03, 30.09, 50.09)), 0.25)
        self.assertEqual(box_share((30.0, 50.0, 30.0, 50.12), tile), 0.0)    # no area

    def test_solve_lines_skip_a_tile_mostly_inside_a_better_one(self):
        lines = self.scan(self.BOX, self.NUDGED, self.FAR)["solve_lines"]
        self.assertEqual([line.split("--bbox ")[1].split()[0] for line in lines],
                         [self.BOX, self.FAR])


class TestRetiredPrior(unittest.TestCase):
    """GeoCLIP's `prior` tool was retired; logs of earlier runs still hold its steps.
    Made-up coordinates: the prior's points lie hundreds of km from the country point."""
    COUNTRY_POINT = (-10.0, -75.0)
    PRIOR_CELL = (-14.0, -70.0)
    PRIOR_COUNTRY_POINT = (-15.0, -66.0)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "run")
        self.image = os.path.join(self.tmp.name, "query.jpg")
        with open(self.image, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0fake")

    def old_log(self):
        """A session whose log holds a country step and a prior step of an earlier run."""
        session.start(self.image, self.out, prelude=(), executor=FakeTools())
        country = {"top": {self.image: [{"country": "Colombia", "prob": 0.8,
                                         "lat": self.COUNTRY_POINT[0],
                                         "lon": self.COUNTRY_POINT[1]}]}}
        prior = {"image": self.image, "source": "gallery (6 crops)",
                 "top": [{"lat": self.PRIOR_CELL[0], "lon": self.PRIOR_CELL[1],
                          "prob": 0.3}],
                 "top1000_centroid": [-13.0, -69.0],
                 "cumulative_mass": [["BO", 0.6], ["PE", 0.2]],
                 "country_points": [{"country": "BO", "mass": 0.6,
                                     "lat": self.PRIOR_COUNTRY_POINT[0],
                                     "lon": self.PRIOR_COUNTRY_POINT[1],
                                     "cells": 40, "expected_km": 210.0}]}
        log_path = os.path.join(self.out, "session", "log.jsonl")
        with open(log_path, "a", encoding="utf-8") as handle:
            for step, (command, result) in enumerate(((f"country {self.image}", country),
                                                      (f"prior {self.image}", prior))):
                handle.write(json.dumps({"step": step, "phase": "prelude",
                                         "command": command, "seconds": 1.0,
                                         "result": result}) + "\n")

    def test_a_logged_prior_step_gives_no_point_and_no_region_row(self):
        self.old_log()
        for point in (self.PRIOR_CELL, self.PRIOR_COUNTRY_POINT):
            final = session.final(self.out, {"verdict": "LEAD", "radius_km": 30, "location": {
                "name": "a prior cell", "lat": point[0], "lon": point[1]}},
                reverse_geocoder=None)
            self.assertEqual(final["verdict"], "LEAD")
            # the claim copied a retired tool's point: dropped; the country point stands
            self.assertEqual((final["location"]["lat"], final["location"]["lon"]),
                             self.COUNTRY_POINT)
            region = final["region"]
            self.assertEqual(region["country"], "Colombia")
            self.assertEqual([entry["country"] for entry in region["table"]], ["Colombia"])
            self.assertEqual(region["table"][0]["sources"], ["country"])
            self.assertEqual(final["steps"], 2)
        # no claim at all: the region cell is the country point, not the prior's
        final = session.final(self.out, {}, reverse_geocoder=None)
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]),
                         self.COUNTRY_POINT)
        self.assertEqual(loop.tool_points({"top": [{"lat": 1.0, "lon": 2.0}]}, [],
                                          ["prior", self.image]), [])

    def test_prior_is_no_longer_a_tool(self):
        with self.assertRaises(SystemExit), \
                mock.patch("sys.stderr"):  # argparse prints its usage error
            build_parser().parse_args(["prior", self.image])
        tools = FakeTools()
        text = session.start(self.image, self.out, prelude=("exif", "prior"), executor=tools)
        self.assertEqual([tokens[0] for tokens in tools.ran], ["exif"])
        self.assertIn("[skipped] prior: not registered", text)
        entry = session.run_tool(self.out, ["prior", self.image], executor=tools)
        self.assertIn("error", entry["result"])
        self.assertEqual(len(tools.ran), 1)


if __name__ == "__main__":
    unittest.main()
