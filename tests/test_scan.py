"""scan: VPR-only ranking of candidate solve tiles."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from geochallenge import cli, tilesolve
from geochallenge.agent import loop
from geochallenge.agent.loop import time_limit
from geochallenge.agent.registry import brain_registry, check_command
from geochallenge.clues import deepmatch
from geochallenge.util import haversine_km


class Session:
    def __init__(self, image):
        self.closed = False

    def close(self):
        self.closed = True


# a scan that ends may leave the look-up of its next tile running, past a test's stand-ins
NO_NETWORK = mock.patch("geochallenge.providers.streetview_web.http_bytes_keepalive",
                        side_effect=OSError("no network in tests"))


def setUpModule():
    NO_NETWORK.start()


def tearDownModule():
    NO_NETWORK.stop()


def fake_pipeline(scores):
    """tilesolve stand-ins: a tile centred near each key latitude gets those VPR scores."""
    def coverage(box, **kwargs):
        centre = round((box[0] + box[2]) / 2, 2)
        return [] if scores.get(centre) is None else [{"lat": centre}] * 12

    def coarse(panos, n_max=600):
        return panos[:5], 80.0

    def headings(coarse_panos, cache):
        return coarse_panos

    def rank(groups, session, errors=None):
        centre = groups[0]["lat"]
        return [{"best": (score, 0, f"v{index}"), "pano": {"lat": centre}}
                for index, score in enumerate(scores[centre])]
    return coverage, coarse, headings, rank


class TestScan(unittest.TestCase):
    def run_scan(self, argv, scores, coverage=None, rank=None):
        default, coarse, headings, default_rank = fake_pipeline(scores)
        coverage, rank = coverage or default, rank or default_rank
        args = cli.build_parser().parse_args(["scan", "q.jpg", *argv])
        from geochallenge.providers import streetview_web as sv
        with mock.patch.object(deepmatch, "MatchSession", Session), \
                mock.patch.object(sv, "tile_has_coverage", lambda box: True), \
                mock.patch.object(tilesolve, "coverage_panos", coverage), \
                mock.patch.object(tilesolve, "adaptive_coarse", coarse), \
                mock.patch.object(tilesolve, "fetch_headings", headings), \
                mock.patch.object(tilesolve, "rank_by_vpr", rank), \
                mock.patch("geochallenge.sweep.ViewCache", lambda: None):
            return cli.cmd_scan(args)[0]

    def test_the_best_single_view_ranks_tiles_not_the_mean(self):
        # the true tile has the best view, a look-alike valley the better mean (made-up places)
        result = self.run_scan(["--cell", "52.34,14.82", "--cell", "52.14,13.52"],
                               {52.34: [0.15, 0.14, 0.14, 0.13], 52.14: [0.18, 0.11, 0.10]})
        self.assertEqual(result["tiles"][0]["cell"], [52.14, 13.52])

    def test_tiles_rank_by_vpr_and_empty_tiles_go_last(self):
        result = self.run_scan(
            ["--cell", "44.42,20.07", "--cell", "43.86,20.86", "--cell", "40.0,20.0"],
            {44.42: [0.09, 0.08, 0.07], 43.86: [0.19, 0.17, 0.16], 40.0: None})
        self.assertEqual([tile["cell"] for tile in result["tiles"]],
                         [[43.86, 20.86], [44.42, 20.07], [40.0, 20.0]])
        self.assertEqual(result["best_bbox"], "43.8,20.8,43.92,20.92")
        self.assertEqual(result["tiles"][0]["top"], 0.19)
        self.assertIn("no Street View coverage", result["tiles"][2]["note"])
        self.assertIn("never a confirmation", result["note"])

    def test_a_repeated_cell_is_scanned_once(self):
        # a pilot session (2026-12-13) passed one cell twice and paid for the tile twice
        result = self.run_scan(["--cell", "49.188,-2.1049", "--cell", "52.14,13.52",
                                "--cell", "49.1880,-2.1049"],
                               {49.188: [0.11], 52.14: [0.18]})
        self.assertEqual(sorted(tile["cell"] for tile in result["tiles"]),
                         [[49.188, -2.1049], [52.14, 13.52]])

    def test_a_cell_whose_tile_is_mostly_inside_an_earlier_one_is_not_scanned(self):
        # a user session (2026-12-17) passed two cells 0.8 km apart and paid for both tiles
        listed = []

        def coverage(box, **kwargs):
            listed.append(box)
            return [{"panoid": "p", "lat": round((box[0] + box[2]) / 2, 4),
                     "lon": (box[1] + box[3]) / 2}]
        result = self.run_scan(["--cell", "52.14,13.52", "--cell", "52.1434,13.5114"],
                               {52.14: [0.18]}, coverage=coverage)
        self.assertEqual(len(listed), 1)
        skipped = next(tile for tile in result["tiles"] if tile["cell"] == [52.1434, 13.5114])
        self.assertIn("inside", skipped["note"])
        self.assertIsNone(skipped.get("top"))

    def test_a_cell_scan_points_to_its_ring_before_any_solve(self):
        # a session (2026-12-13) solved the best cell, as the note said, and skipped around_best;
        # the place was 1.5 tiles away, in the ring
        result = self.run_scan(["--cell", "52.34,14.82", "--cell", "52.14,13.52"],
                               {52.34: [0.15], 52.14: [0.18]})
        self.assertIn("around_best", result["note"])
        self.assertNotIn("on the first tile", result["note"])
        self.assertIn("never a confirmation", result["note"])

    def test_an_area_scan_says_to_solve_its_first_tile(self):
        result = self.run_scan(["--area", "10,10,10.24,10.24"],
                               {10.06: [0.15], 10.18: [0.12]})
        self.assertIn("solve", result["note"])
        self.assertIn("first tile", result["note"])
        self.assertNotIn("around_best", result)


    def test_a_cell_scan_offers_the_tiles_around_its_best_one(self):
        # benchmark runs (2026-12-12): over 61 scans the place was in the 5 x 5 tiles around
        # the best scanned tile 24 times, in the scanned tiles themselves only 10 times
        result = self.run_scan(["--cell", "44.42,20.07", "--cell", "43.86,20.86"],
                               {44.42: [0.09], 43.86: [0.19]})
        self.assertEqual(result["around_best"], "scan q.jpg --area 43.56,20.56,44.16,21.16")
        cells, error = cli.area_cells("43.56,20.56,44.16,21.16")
        self.assertIsNone(error)
        self.assertEqual(len(cells), 25)
        self.assertIn((43.86, 20.86), cells)  # the grid is centred on the best tile
        self.assertIn("around_best", result["around_note"])

    def test_an_area_scan_offers_no_ring(self):
        result = self.run_scan(["--area", "43.8,20.8,43.92,20.92"], {43.86: [0.19]})
        self.assertNotIn("around_best", result)

    def test_a_scan_lists_half_the_coverage_map_tiles(self):
        scores = {10.0: [0.1]}
        default, asked = fake_pipeline(scores)[0], []

        def coverage(box, **kwargs):
            asked.append(kwargs)
            return default(box)
        self.run_scan(["--cell", "10,0"], scores, coverage=coverage)
        self.assertEqual(asked, [{"half": True}])

    def test_the_next_tile_is_fetched_while_this_one_is_ranked(self):
        # coverage and views are network work, VPR is GPU work: they overlap
        import threading
        scores = {10.0: [0.1], 11.0: [0.2]}
        default, _coarse, _headings, rank = fake_pipeline(scores)
        second_listed, seen = threading.Event(), []

        def coverage(box, **kwargs):
            if round((box[0] + box[2]) / 2, 2) == 11.0:
                second_listed.set()
            return default(box)

        def ranking(groups, session, errors=None):
            if groups[0]["lat"] == 10.0:  # tile 1: has tile 2's listing started meanwhile?
                seen.append(second_listed.wait(5))
            return rank(groups, session, errors)
        result = self.run_scan(["--cell", "10,0", "--cell", "11,0"], scores,
                               coverage=coverage, rank=ranking)
        self.assertEqual(seen, [True])
        self.assertEqual([tile["top"] for tile in result["tiles"]], [0.2, 0.1])

    def test_a_failing_prefetched_tile_keeps_its_error_in_its_own_row(self):
        import threading
        scores = {10.0: [0.1], 11.0: [0.2]}
        default, _coarse, _headings, rank = fake_pipeline(scores)
        second_failed, seen = threading.Event(), []

        def coverage(box, **kwargs):
            if round((box[0] + box[2]) / 2, 2) == 11.0:
                second_failed.set()
                raise RuntimeError("request failed")
            return default(box)

        def ranking(groups, session, errors=None):
            seen.append(second_failed.wait(5))  # tile 2 failed while tile 1 was ranked
            return rank(groups, session, errors)
        result = self.run_scan(["--cell", "10,0", "--cell", "11,0"], scores,
                               coverage=coverage, rank=ranking)
        self.assertEqual(seen, [True])
        self.assertEqual(result["tiles"][0]["top"], 0.1)
        self.assertIn("request failed", result["tiles"][1]["error"])

    def test_tiles_past_the_time_budget_are_listed_unscanned(self):
        now = [1000.0]
        coverage = fake_pipeline({43.86: [0.19, 0.17], 44.42: [0.09]})[0]

        def slow_coverage(box, **kwargs):  # the first tile takes 600 s: a second would not fit
            if round((box[0] + box[2]) / 2, 2) == 43.86:  # only the first tile's listing
                now[0] += 600.0
            return coverage(box)
        with mock.patch("time.time", lambda: now[0]):
            result = self.run_scan(["--cell", "43.86,20.86", "--cell", "44.42,20.07"],
                                   {43.86: [0.19, 0.17], 44.42: [0.09]},
                                   coverage=slow_coverage)
        self.assertEqual(result["tiles"][0]["cell"], [43.86, 20.86])
        self.assertIn("not scanned", result["tiles"][1]["note"])
        self.assertEqual(result["best_bbox"], "43.8,20.8,43.92,20.92")

    def test_a_scan_stops_before_the_runs_clock_does(self):
        # cut by the alarm it would return nothing, not even the tiles it had ranked
        scores = {43.86: [0.19, 0.17], 44.42: [0.09]}
        coverage = fake_pipeline(scores)[0]
        for limit, scanned in ((None, 2), (500, 1)):
            now = [1000.0]

            def slow_coverage(box, **kwargs):
                if round((box[0] + box[2]) / 2, 2) == 43.86:  # only the first tile's listing
                    now[0] += 300.0
                return coverage(box)
            with time_limit(limit), mock.patch("time.time", lambda: now[0]):
                tiles = self.run_scan(["--cell", "43.86,20.86", "--cell", "44.42,20.07"], scores,
                                      coverage=slow_coverage)["tiles"]
            self.assertEqual(sum("top" in tile for tile in tiles), scanned, limit)

    def test_the_matcher_start_does_not_count_as_a_slow_tile(self):
        # a benchmark rerun (2026-12-11): a 540 s GPU wait in tile 1 skipped the other 7 tiles
        now = [1000.0]
        scores = {10.0: [0.1], 11.0: [0.2], 12.0: [0.15], 13.0: [0.12]}
        default, coarse, headings, _rank = fake_pipeline(scores)
        made = []

        class LoadingSession(Session):
            def __init__(self, image):
                super().__init__(image)
                self.load_seconds = None
                made.append(self)

        def rank(groups, session, errors=None):
            if session.load_seconds is None:  # the first call starts the worker
                now[0] += 540.0
                session.load_seconds = 540.0
            now[0] += 20.0
            centre = groups[0]["lat"]
            return [{"best": (score, 0, "v"), "pano": {"lat": centre}}
                    for score in scores[centre]]
        args = cli.build_parser().parse_args(
            ["scan", "q.jpg", "--cell", "10,0", "--cell", "11,0", "--cell", "12,0",
             "--cell", "13,0"])
        with mock.patch("time.time", lambda: now[0]), \
                mock.patch.object(deepmatch, "MatchSession", LoadingSession), \
                mock.patch.object(tilesolve, "coverage_panos", default), \
                mock.patch.object(tilesolve, "adaptive_coarse", coarse), \
                mock.patch.object(tilesolve, "fetch_headings", headings), \
                mock.patch.object(tilesolve, "rank_by_vpr", rank), \
                mock.patch("geochallenge.sweep.ViewCache", lambda: None):
            result = cli.cmd_scan(args)[0]
        self.assertEqual([tile.get("top") for tile in result["tiles"]], [0.2, 0.15, 0.12, 0.1])
        first = [tile for tile in result["tiles"] if tile["cell"] == [10.0, 0.0]][0]
        self.assertEqual((first["seconds"], first["work_s"]), (560.0, 20.0))

    def test_out_keeps_a_copy(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "scan")
            result = self.run_scan(["--cell", "43.86,20.86", "--out", out],
                                   {43.86: [0.19]})
            with open(os.path.join(out, "scan.json")) as handle:
                self.assertEqual(json.load(handle)["best_bbox"], result["best_bbox"])

    def test_bad_cells_are_refused_before_any_work(self):
        self.assertIn("not LAT,LON", self.run_scan(["--cell", "Somewhere"], {})["error"])
        self.assertIn("needs --cell", self.run_scan([], {})["error"])
        many = [arg for index in range(9) for arg in ("--cell", f"{index},{index}")]
        self.assertIn("at most 8", self.run_scan(many, {})["error"])

    def test_registered_and_only_its_panoramas_are_tool_points(self):
        self.assertIn("scan", [tool.name for tool in brain_registry()])
        self.assertIsNone(check_command("scan q.jpg --cell 43.8,20.8 --cell 44.4,20.1")[1])
        points = []
        loop.tool_points({"tiles": [{"cell": [43.86, 20.86], "bbox": "43.8,20.8,43.92,20.92",
                                     "top_pano": {"panoid": "p", "lat": 43.87, "lon": 20.85}}]},
                         points, ["scan", "q.jpg", "--cell", "43.86,20.86"])
        self.assertEqual(points, [(43.87, 20.85)])  # the typed cell is not a point

    def test_solve_rows_are_tool_points_other_coordinate_commands_are_not(self):
        rows = {"verdict": "NONE", "rows": [{"panoid": "a", "lat": 26.05, "lon": -6.38}]}
        points = []
        loop.tool_points(rows, points, ["solve", "q.jpg", "--bbox", "25.94,-6.46,26.06,-6.34"])
        self.assertEqual(points, [(26.05, -6.38)])
        echoed = []
        loop.tool_points({"lat": 26.05, "lon": -6.38}, echoed,
                         ["osm", "--lat", "26.05", "--lon", "-6.38"])
        self.assertEqual(echoed, [])


class TestFindOfficial(unittest.TestCase):
    def test_only_a_type_2_reply_counts(self):
        from geochallenge.providers import photospheres, streetview_web as sv
        official = [[0], [[1], [2, "O" * 22], None, None, None,
                          [[[1], [[None, None, 13.46, 104.69]]]], [0, 0, 0, 0, 0, 0, 0, [2014, 6]]]]
        user = [[0], [[1], [10, "CIHM0og"], None, None, None, [[[1], [[None, None, 1.0, 2.0]]]]]]
        empty = [[5, "generic", "Search returned no images."]]
        with mock.patch.object(photospheres, "_post", return_value=official):
            self.assertEqual(sv.find_official(13.46, 104.69, 500)["date"], "2014-6")
        for reply in (user, empty):
            with mock.patch.object(photospheres, "_post", return_value=reply):
                self.assertIsNone(sv.find_official(1.0, 2.0, 500)["panoid"])

    def test_the_reply_s_official_neighbours_come_back_too(self):
        # a benchmark photo (2026-12-12): every lookup reply lists its official neighbours 16-32 m
        # apart; the panorama 16 m from the place was one of them and was dropped
        from geochallenge.providers import photospheres, streetview_web as sv

        def link(kind, panoid, lat, lon):
            return [[kind, panoid], None, [[None, None, lat, lon], [13.0], [18.0, 89.8, 2.5]]]
        here = "K" * 22
        links = [[link(2, here, 13.4574, 104.6890), link(2, "N" * 22, 13.4575, 104.6891),
                  link(10, "CIHM0og", 13.4574, 104.6890)]]
        reply = [[0], [[1], [2, here], None, None, None,
                       [[[1], [[None, None, 13.4574, 104.6890]], None, links]],
                       [0, 0, 0, 0, 0, 0, 0, [2014, 6]]]]
        with mock.patch.object(photospheres, "_post", return_value=reply):
            found = sv.find_official(13.4574, 104.6890, 50)
        self.assertEqual(found["panoid"], here)
        self.assertEqual([pano["panoid"] for pano in found["neighbours"]], ["N" * 22])

    def test_older_captures_of_the_spot_are_not_neighbours(self):
        # a live reply (2026-12-12): its last two links were the 2022 and 2017 captures
        # 8-11 m from the current panorama, listed by index under [8]
        from geochallenge.providers import photospheres, streetview_web as sv

        def link(kind, panoid, lat, lon):
            return [[kind, panoid], None, [[None, None, lat, lon], [13.0], [18.0, 89.8, 2.5]]]
        here = "K" * 22
        links = [[link(2, here, 13.4574, 104.6890), link(2, "N" * 22, 13.4575, 104.6891),
                  link(2, "H" * 22, 13.4574, 104.6890)]]
        history = [[2, [2017, 6], None, None, None, 2]]
        reply = [[0], [[1], [2, here], None, None, None,
                       [[[1], [[None, None, 13.4574, 104.6890]], None, links,
                         None, None, None, None, history]],
                       [0, 0, 0, 0, 0, 0, 0, [2014, 6]]]]
        with mock.patch.object(photospheres, "_post", return_value=reply):
            found = sv.find_official(13.4574, 104.6890, 50)
        self.assertEqual([pano["panoid"] for pano in found["neighbours"]], ["N" * 22])
        # listed apart: stage C refines them (an older capture can be the photo's)
        self.assertEqual(found["older"], [{"panoid": "H" * 22, "lat": 13.4574,
                                           "lon": 104.6890, "date": "2017-6"}])


class TestPano(unittest.TestCase):
    def test_no_panorama_is_an_answer_and_pano_is_offered_to_the_brain(self):
        from geochallenge.providers import streetview_web as sv
        args = cli.build_parser().parse_args(["pano", "--lat", "15.3", "--lon", "-61.4",
                                              "--radius", "3000"])
        with mock.patch.object(sv, "find_official",
                               return_value={"found": False, "panoid": None}):
            result = cli.cmd_pano(args)[0]
        self.assertFalse(result["found"])
        self.assertIn("3000 m", result["note"])
        self.assertIn("pano", [tool.name for tool in brain_registry()])
        self.assertIsNone(check_command("pano --lat 15.3 --lon -61.4 --radius 1000")[1])

    def test_a_lookup_that_failed_is_not_told_as_no_street_view(self):
        from geochallenge.providers import streetview_web as sv
        point = ["--lat", "15.3", "--lon", "-61.4"]
        look = ["look", *point, "--yaw", "0", "--out", "o"]  # asks for any, then an official one
        lost, none = {"error": "request failed after 1 attempts"}, {"found": False, "panoid": None}
        for words in (["pano", *point], ["streetview", *point, "--out", "o"], look):
            for near, official, status in ((lost, lost, 1), (none, none, 0),
                                           *([(lost, none, 1), (none, lost, 1)]
                                             if words is look else [])):
                with mock.patch.object(sv, "find", return_value=dict(near)), \
                        mock.patch.object(sv, "find_official", return_value=dict(official)), \
                        contextlib.redirect_stdout(io.StringIO()) as printed:
                    self.assertEqual(cli.main([*words, "--json"]), status, words)
                told = json.loads(printed.getvalue())
                self.assertEqual("error" in told, status == 1, told)
                self.assertEqual("no" in told.get("note", "").split(), status == 0, told)


class TestSolveDeadline(unittest.TestCase):
    """A chunk starts only if one as slow as the slowest so far ends before the deadline."""

    def run_chunks(self, seconds_per_chunk, deadline, matcher_kind="roma"):
        now = [0.0]

        class Matcher:
            def roma(self, chunk):
                now[0] += seconds_per_chunk
                return {"results": [{"image": path, "certainty_fraction_masked": 0.01}
                                    for path in chunk]}

            def vpr(self, chunk):
                now[0] += seconds_per_chunk
                return {"similarities": [0.1] * len(chunk)}
        errors = []
        with mock.patch("time.time", lambda: now[0]):
            if matcher_kind == "roma":
                out = tilesolve.roma_frac50(Matcher(), [f"v{i}" for i in range(80)],
                                            errors=errors, deadline=deadline)
            else:
                groups = [{"pano": {"panoid": f"p{i}"}, "views": [{"path": f"v{i}", "yaw": 0}]}
                          for i in range(2000)]
                out = tilesolve.rank_by_vpr(groups, Matcher(), errors=errors,
                                            deadline=deadline)
        return out, errors, now[0]

    def test_a_slow_roma_chunk_is_not_started_when_it_would_end_past_the_deadline(self):
        out, errors, ended = self.run_chunks(300.0, 1050.0)
        self.assertEqual(len(out), 24)  # chunks end at 300, 600, 900; a fourth would end 1200
        self.assertLessEqual(ended, 1050.0)
        self.assertTrue(errors[0].startswith("out of time (24/80"))

    def test_fast_chunks_all_run(self):
        out, errors, _ended = self.run_chunks(1.0, 1050.0)
        self.assertEqual((len(out), errors), (80, []))

    def test_a_lost_gpu_is_a_matcher_failure_and_one_bad_view_is_not(self):
        # it answers with an error per view and none for the call: no reason to say "no match"
        class LosesItsGpu:
            def roma(self, chunk):
                return {"results": [{"image": path, "error": "CUDA error: device lost"}
                                    if path == "v3" or int(path[1:]) >= 8 else
                                    {"image": path, "certainty_fraction_masked": 0.01}
                                    for path in chunk]}
        errors = []
        out = tilesolve.roma_frac50(LosesItsGpu(), [f"v{i}" for i in range(32)], errors=errors)
        self.assertEqual(len(out), 7)
        self.assertEqual(errors, ["roma: CUDA error: device lost (7/32 views scored)"])

    def test_a_view_is_in_the_cache_whole_or_not_at_all(self):
        # any file under its final name is reused, so half a view would stay for good
        from geochallenge.providers import streetview_web as sv
        out = os.path.join(tempfile.mkdtemp(), "view.jpg")
        with mock.patch.object(sv, "http_bytes_keepalive", lambda url, timeout: b"half"), \
                mock.patch("os.replace", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            sv.thumb("pano", 0, out)
        self.assertFalse(os.path.exists(out))

    def test_unreadable_files_are_no_lost_matcher(self):
        # a killed download left them: the next chunk and the next spot are still scored
        class Matcher:
            def roma(self, chunk):
                return {"results": [{"image": path, "error": "cannot read image"}
                                    if int(path[1:]) < 8 else
                                    {"image": path, "certainty_fraction_masked": 0.01}
                                    for path in chunk]}
        errors = []
        out = tilesolve.roma_frac50(Matcher(), [f"v{i}" for i in range(10)], errors=errors)
        self.assertEqual((sorted(out), errors), (["v8", "v9"], []))

    def test_on_the_cpu_the_first_roma_chunk_is_costed_before_it_starts(self):
        class CpuMatcher:
            device = "cpu"

            def roma(self, chunk):
                raise AssertionError("no time for a CPU chunk: it must not start")
        errors = []
        with mock.patch("time.time", lambda: 900.0):
            out = tilesolve.roma_frac50(CpuMatcher(), ["v0", "v1"], errors=errors,
                                        deadline=1050.0)
        self.assertEqual(out, {})
        self.assertTrue(errors[0].startswith("out of time (0/2"))

    def test_the_worker_start_inside_the_first_vpr_chunk_is_not_a_slow_chunk(self):
        now = [0.0]

        class Matcher:
            load_seconds = None

            def vpr(self, chunk):
                if self.load_seconds is None:
                    now[0] += 540.0  # GPU lock wait and model load
                    self.load_seconds = 540.0
                now[0] += 10.0
                return {"similarities": [0.1] * len(chunk)}
        groups = [{"pano": {"panoid": f"p{i}"}, "views": [{"path": f"v{i}", "yaw": 0}]}
                  for i in range(2000)]
        errors = []
        with mock.patch("time.time", lambda: now[0]):
            ranked = tilesolve.rank_by_vpr(groups, Matcher(), errors=errors, deadline=1050.0)
        self.assertEqual((len(ranked), errors), (2000, []))

    def test_vpr_stops_between_chunks_and_ranks_what_it_embedded(self):
        ranked, errors, ended = self.run_chunks(400.0, 1050.0, matcher_kind="vpr")
        self.assertEqual(len(ranked), 1024)  # 2 chunks of 512 end at 800; a third at 1200
        self.assertLessEqual(ended, 1050.0)
        self.assertIn("out of time in VPR (1024/2000", errors[0])


class TestTerrainBox(unittest.TestCase):
    def test_a_box_too_large_for_the_grid_is_refused(self):
        self.assertIn("~9", cli.terrain_box_error((61.35, 22.30, 62.45, 23.80)))
        self.assertIn("~2066", cli.terrain_box_error((46.95, 39.15, 47.30, 39.85)))
        self.assertIsNone(cli.terrain_box_error((61.9, 23.0, 62.2, 23.4)))  # ~700 km2
        self.assertIn("S < N", cli.terrain_box_error((62.0, 23.0, 61.0, 24.0)))


class TestPointSearch(unittest.TestCase):
    """Coverage the tile index misses (2026-12-11) is found point by point."""

    def setUp(self):
        import tempfile
        from geochallenge.providers import streetview_web as sv
        self.sv = sv
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict("os.environ", {"GEOCHALLENGE_CACHE": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def find_near(self, panos):
        calls = []

        def find(lat, lon, radius=50, timeout=30):
            calls.append((lat, lon, radius))
            for panoid, plat, plon in panos:
                if abs(plat - lat) * 111320 <= radius and abs(plon - lon) * 108000 <= radius:
                    return {"found": True, "panoid": panoid, "lat": plat, "lon": plon}
            return {"found": False, "panoid": None, "lat": None, "lon": None}
        return find, calls

    def test_an_empty_index_with_coverage_is_searched_point_by_point(self):
        find, calls = self.find_near([("A" * 22, 13.458, 104.689), ("B" * 22, 13.47, 104.70)])
        with mock.patch.object(self.sv, "coverage_tile", return_value=[]), \
                mock.patch.object(self.sv, "find_official", find):
            panos = self.sv.coverage_panos((13.40, 104.64, 13.52, 104.76))
        self.assertEqual(sorted(pano["panoid"][0] for pano in panos), ["A", "B"])
        self.assertTrue(all(pano["source"] == "search" for pano in panos))
        self.assertGreater(len(calls), 9)  # the probe found coverage, so the grid ran

    def test_no_tile_is_asked_for_beyond_the_edge_of_the_map(self):
        # a look at the South Pole would have listed 28 million tiles: the map ends at 85 degrees
        for box in ((-90.0, -0.06, -89.94, 0.06), (85.2, 10.0, 85.3, 10.1),
                    (84.9, 10.0, 89.0, 10.1), (-16.9, 179.88, -16.78, 180.0)):
            with mock.patch.object(self.sv, "coverage_tile", return_value=[]) as tile, \
                    mock.patch.object(self.sv, "find_official", return_value={}):
                self.assertEqual(self.sv.coverage_panos(box), [])
            self.assertLess(tile.call_count, 30000, box)
            for x, y in (call.args[:2] for call in tile.call_args_list):
                self.assertTrue(0 <= x < 2 ** 17 and 0 <= y < 2 ** 17, box)

    def test_a_search_keeps_each_reply_s_neighbours_inside_the_box(self):
        box = (13.40, 104.64, 13.42, 104.66)

        def find(lat, lon, radius=50, timeout=30):
            return {"found": True, "panoid": "E" * 22, "lat": 13.41, "lon": 104.65,
                    "neighbours": [{"panoid": "F" * 22, "lat": 13.4101, "lon": 104.65},
                                   {"panoid": "G" * 22, "lat": 13.50, "lon": 104.65}]}
        with mock.patch.object(self.sv, "find_official", find):
            panos = self.sv.search_panos(box)
        self.assertEqual(sorted(pano["panoid"][0] for pano in panos), ["E", "F"])

    def test_an_empty_index_without_coverage_costs_nine_probes(self):
        find, calls = self.find_near([])
        with mock.patch.object(self.sv, "coverage_tile", return_value=[]), \
                mock.patch.object(self.sv, "find_official", find):
            self.assertEqual(self.sv.coverage_panos((13.40, 104.64, 13.52, 104.76)), [])
        self.assertEqual(len(calls), 9)

    def test_a_listed_tile_never_probes(self):
        listed = [{"panoid": "C" * 22, "lat": 13.45, "lon": 104.70, "links": []}]
        find, calls = self.find_near([])
        with mock.patch.object(self.sv, "coverage_tile", return_value=listed), \
                mock.patch.object(self.sv, "find_official", find):
            self.assertEqual(len(self.sv.coverage_panos((13.40, 104.64, 13.52, 104.76))), 1)
        self.assertEqual(calls, [])

    def test_a_scan_listing_asks_for_one_checkerboard_colour(self):
        # a road crosses map tiles edge to edge, so half the tiles still find it
        listed = [{"panoid": "C" * 22, "lat": 13.45, "lon": 104.70, "links": []}]
        asked = []

        def tile(x, y, zoom=17):
            asked.append((x, y))
            return listed
        box = (13.40, 104.64, 13.52, 104.76)
        with mock.patch.object(self.sv, "coverage_tile", tile):
            self.sv.coverage_panos(box)
            every = list(asked)
            asked.clear()
            self.sv.coverage_panos(box, half=True)
        self.assertEqual(sorted(asked), sorted(t for t in every if (t[0] + t[1]) % 2 == 0))
        self.assertLess(len(asked), len(every) * 0.55)

    def test_an_empty_half_lists_the_other_half_before_probing(self):
        listed = [{"panoid": "D" * 22, "lat": 13.45, "lon": 104.70, "links": []}]
        find, calls = self.find_near([])

        def tile(x, y, zoom=17):
            return listed if (x + y) % 2 else []
        with mock.patch.object(self.sv, "coverage_tile", tile), \
                mock.patch.object(self.sv, "find_official", find):
            got = self.sv.coverage_panos((13.40, 104.64, 13.52, 104.76), half=True)
        self.assertEqual([pano["panoid"] for pano in got], ["D" * 22])
        self.assertEqual(calls, [])

    def test_a_search_full_of_network_errors_is_not_cached_as_empty(self):
        def failing(lat, lon, radius=50, timeout=30):
            return {"error": "HTTP 503"}
        box = (13.40, 104.64, 13.42, 104.66)
        with mock.patch.object(self.sv, "find_official", failing):
            self.assertEqual(self.sv.search_panos(box), [])
        find, calls = self.find_near([("D" * 22, 13.41, 104.65)])
        with mock.patch.object(self.sv, "find_official", find):
            self.assertEqual(len(self.sv.search_panos(box)), 1)  # asked again, not cached


if __name__ == "__main__":
    unittest.main()


class TestReferenceImages(unittest.TestCase):
    """verify/match/vpr take local files or Wikimedia URLs; anything else is an error."""

    def test_a_missing_file_is_an_error_not_a_noise_verdict(self):
        result, _ = cli.cmd_verify(cli.build_parser().parse_args(
            ["verify", __file__, "/nonexistent/ref.jpg"]))
        self.assertIn("image not found", result["error"])

    def test_a_pair_that_was_not_compared_is_an_error_too(self):
        """A script would read "same_place": false as a real no."""
        for reasons, failed in ((["backend error: worker died"], True),
                                (["low confident match share"], False)):
            outcome = {"same_place": False, "band": "noise", "frac50": 0.0, "reasons": reasons}
            with mock.patch("geochallenge.clues.verify.verify_pair", return_value=outcome):
                result, _ = cli.cmd_verify(cli.build_parser().parse_args(
                    ["verify", __file__, __file__]))
            self.assertEqual(result, {"error": reasons[0]} if failed else outcome)

    def test_only_wikimedia_urls_are_downloaded(self):
        paths, error = cli.local_images(["https://example.com/a.jpg"])
        self.assertIsNone(paths)
        self.assertIn("only Wikimedia", error)

    def test_a_commons_url_is_downloaded_once_into_the_cache(self):
        import tempfile
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict("os.environ", {"GEOCHALLENGE_CACHE": tmp}), \
                mock.patch("geochallenge.sites._download",
                           lambda url, path: calls.append(url) or path):
            url = "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/X.jpg/1280px-X.jpg"
            paths, error = cli.local_images([url])
        self.assertIsNone(error)
        self.assertTrue(paths[0].endswith(".jpg"))
        self.assertIn("refs", paths[0])
        self.assertEqual(calls, [url])


class TestStreetviewViews(unittest.TestCase):
    """streetview saves the official panorama's views at a point for the brain to look at."""

    def run_streetview(self, argv, found):
        import tempfile
        from geochallenge.providers import streetview_web as sv
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sv, "find_official", lambda lat, lon, radius=50: found), \
                mock.patch.object(sv, "thumb",
                                  lambda panoid, yaw, path, **kw: {"path": path}):
            args = cli.build_parser().parse_args(["streetview", *argv, "--out", tmp])
            result, _ = cli.cmd_streetview(args)
            return result, tmp

    def test_registered_and_checked(self):
        self.assertIn("streetview", [tool.name for tool in brain_registry()])
        self.assertIsNone(check_command("streetview --lat 1 --lon 2 --out o/sv1")[1])

    def test_no_panorama_is_an_answer(self):
        result, _ = self.run_streetview(["--lat", "1", "--lon", "2"],
                                        {"found": False, "panoid": None})
        self.assertFalse(result["found"])
        self.assertEqual(result["files"], [])

    def test_views_of_a_given_panorama_go_under_out(self):
        result, tmp = self.run_streetview(["--panoid", "abc", "--yaw", "0,180"], {})
        self.assertEqual([f["yaw"] for f in result["files"]], ["0", "180"])
        self.assertTrue(all(f["path"].startswith(tmp) for f in result["files"]))

    def test_the_names_of_the_files_hold_no_path(self):  # they would lead out of --out
        for words in (["--panoid", "abc", "--yaw", "0,1/../../x"],
                      ["--panoid", "a/../../x", "--yaw", "0"]):
            result, _tmp = self.run_streetview(words, {})
            self.assertEqual(list(result), ["error"], words)
        result, _tmp = self.run_streetview(["--panoid", "a-_9", "--yaw", "0, 22.5,-90"], {})
        self.assertEqual([f["yaw"] for f in result["files"]], ["0", "22.5", "-90"])


class TestScanArea(unittest.TestCase):
    """--area covers a small island with 0.12-degree tiles instead of chosen cells."""

    def test_an_island_sized_box_is_tiled(self):
        cells, error = cli.area_cells("13.24,104.62,13.66,104.96")
        self.assertIsNone(error)
        self.assertEqual(len(cells), 4 * 3)  # 0.42 x 0.34 degrees
        self.assertIn((13.27, 104.67), cells)
        lats = sorted({lat for lat, _ in cells})
        self.assertAlmostEqual(lats[1] - lats[0], 0.12, places=6)

    def test_the_tiles_nearest_the_middle_come_first(self):
        # one run scans 16 tiles: a box around a likely spot must not start in its corner
        cells, _ = cli.area_cells("47.8752,11.2634,48.3248,11.9366")
        self.assertEqual(len(cells), 4 * 6)
        away = [round(haversine_km(48.1, 11.6, *cell), 6) for cell in cells]
        self.assertEqual(away, sorted(away))
        self.assertLess(max(away[:4]), 9)

    def test_a_box_needing_too_many_tiles_is_refused(self):
        _cells, error = cli.area_cells("10,10,13,13")  # 25 x 25 tiles
        self.assertIn(f"at most {cli.SCAN_MAX_AREA_BOX_TILES}", error)

    def test_an_archipelago_sized_box_is_accepted(self):
        # a benchmark photo (2026-12-12): an island group's box needed 130 tiles, most of
        # them sea, and two brains' 16-tile pieces never reached the southern island
        cells, error = cli.area_cells("10,10,11,11")
        self.assertIsNone(error)
        self.assertEqual(len(cells), 81)

    def test_only_covered_tiles_are_scanned_and_the_rest_get_ready_lines(self):
        cells, _ = cli.area_cells("10,10,11,11")
        covered = {(round(lat, 2), round(lon, 2)) for index, (lat, lon) in enumerate(cells)
                   if (index // 9 + index % 9) % 4 == 0}
        scores = {lat: [0.1 + lat / 1000] for lat, _ in covered}
        default, coarse, headings, rank = fake_pipeline(scores)
        probed = []

        def has_coverage(box):
            probed.append(box)
            centre = (round((box[0] + box[2]) / 2, 2), round((box[1] + box[3]) / 2, 2))
            return centre in covered
        args = cli.build_parser().parse_args(["scan", "q.jpg", "--area", "10,10,11,11"])
        from geochallenge.providers import streetview_web as sv
        with mock.patch.object(deepmatch, "MatchSession", Session), \
                mock.patch.object(sv, "tile_has_coverage", has_coverage), \
                mock.patch.object(tilesolve, "coverage_panos", default), \
                mock.patch.object(tilesolve, "adaptive_coarse", coarse), \
                mock.patch.object(tilesolve, "fetch_headings", headings), \
                mock.patch.object(tilesolve, "rank_by_vpr", rank), \
                mock.patch("geochallenge.sweep.ViewCache", lambda: None):
            result = cli.cmd_scan(args)[0]
        self.assertEqual(len(probed), 81)
        scanned = [tuple(tile["cell"]) for tile in result["tiles"]]
        self.assertEqual(len(covered), 21)
        self.assertEqual(len(scanned), cli.SCAN_MAX_AREA_TILES)
        self.assertTrue(set(scanned) <= covered)
        self.assertEqual(result["area"]["no_coverage"], 81 - 21)
        rest = result["area"]["more"]
        self.assertEqual(sum(line.count("--cell") for line in rest), 21 - 16)
        self.assertTrue(all(line.startswith("scan q.jpg --cell") for line in rest))


    def test_an_area_without_any_coverage_says_so_instead_of_a_usage_error(self):
        # a session (2026-12-13) got "scan needs --cell LAT,LON or --area S,W,N,E" for a box
        # whose every tile had no Street View, and retried it three times with other syntax
        default, coarse, headings, rank = fake_pipeline({})
        args = cli.build_parser().parse_args(["scan", "q.jpg", "--area", "10,10,10.36,10.36"])
        from geochallenge.providers import streetview_web as sv
        with mock.patch.object(deepmatch, "MatchSession", Session), \
                mock.patch.object(sv, "tile_has_coverage", lambda box: False), \
                mock.patch.object(tilesolve, "coverage_panos", default), \
                mock.patch("geochallenge.sweep.ViewCache", lambda: None):
            result = cli.cmd_scan(args)[0]
        self.assertNotIn("error", result)
        self.assertEqual(result["tiles"], [])
        self.assertEqual(result["area"]["tiles"], 9)
        self.assertEqual(result["area"]["no_coverage"], 9)
        self.assertIn("no official Street View", result["note"])



class TestTileCoverage(unittest.TestCase):
    """One lookup from a tile's centre reaches its corners; the quarters settle a miss."""

    def probe(self, replies):
        from geochallenge.providers import streetview_web as sv
        asked = []

        def find(lat, lon, radius=50):
            asked.append((round(lat, 3), round(lon, 3), radius))
            return replies[len(asked) - 1]
        with mock.patch.object(sv, "find_official", find):
            return sv.tile_has_coverage((10.0, 20.0, 10.12, 20.12)), asked

    def test_a_panorama_inside_settles_it_in_one_lookup(self):
        found, asked = self.probe([{"panoid": "x", "lat": 10.05, "lon": 20.07}])
        self.assertTrue(found)
        self.assertEqual(len(asked), 1)
        self.assertGreater(asked[0][2], 9300)  # the centre-to-corner distance

    def test_none_within_reach_is_no_coverage(self):
        found, _ = self.probe([{"found": False, "panoid": None, "lat": None, "lon": None}])
        self.assertFalse(found)

    def test_a_nearest_panorama_outside_asks_the_quarters(self):
        outside = {"panoid": "y", "lat": 9.99, "lon": 20.06}
        found, asked = self.probe([outside, outside, outside,
                                   {"panoid": "z", "lat": 10.1, "lon": 20.1}, outside])
        self.assertTrue(found)
        self.assertEqual(len(asked), 4)

    def test_a_failed_lookup_is_unknown(self):
        found, _ = self.probe([{"error": "timeout"}])
        self.assertIsNone(found)

    def test_bad_boxes_are_refused(self):
        self.assertIn("S < N", cli.area_cells("14,104,13,105")[1])
        self.assertIn("not S,W,N,E", cli.area_cells("13,104")[1])

    def test_a_single_tile_area_is_one_cell(self):
        cells, error = cli.area_cells("52.06,14.46,52.18,14.58")
        self.assertEqual((cells, error), ([(52.12, 14.52)], None))


class TestCountryStreetView(unittest.TestCase):
    """StreetCLIP rows say whether official Street View exists at their city point."""

    def test_rows_are_marked_and_a_failed_lookup_is_unknown(self):
        from geochallenge.providers import streetview_web as sv
        replies = {59.46: {"found": False, "panoid": None}, 64.15: {"panoid": "x"},
                   1.0: {"error": "timeout"}}
        rows = [{"country": "Southland", "lat": 59.46, "lon": 7.46},
                {"country": "Northland", "lat": 64.15, "lon": 15.52},
                {"country": "Somewhere", "lat": 1.0, "lon": 1.0},
                {"country": "No point"}]
        with mock.patch.object(sv, "find_official",
                               lambda lat, lon, radius=50: replies[lat]):
            self.assertTrue(cli.mark_street_view(rows))
        self.assertEqual([row.get("street_view", "-") for row in rows],
                         [False, True, None, "-"])
        # covered and unknown points go to the scan line; no-coverage and pointless rows do not
        self.assertEqual(cli.scan_line("q.jpg", rows),
                         "scan q.jpg --cell 64.1500,15.5200 --cell 1.0000,1.0000")
        self.assertIsNone(cli.scan_line("q.jpg", rows[:1]))

    def test_covered_countries_below_the_top_rows_are_listed_and_scanned(self):
        # a benchmark photo (2026-12-12): StreetCLIP's top five had no coverage and the
        # right country was sixth; among the covered rows of its top 30 it was first
        from geochallenge.providers import streetview_web as sv
        from geochallenge.clues import country
        asked = []

        class Session:
            def rank(self, image, top=5, hierarchy=True):
                asked.append(top)
                return {"countries": [{"country": f"C{index}", "prob": 0.5 / index,
                                       "lat": float(index), "lon": float(index)}
                                      for index in range(1, top + 1)]}

            def close(self):
                pass
        covered = {6.0, 9.0}
        args = cli.build_parser().parse_args(["country", "q.jpg"])
        with mock.patch.object(country, "CountrySession", Session), \
                mock.patch("geochallenge.util.upright_path", lambda path: path), \
                mock.patch.object(sv, "find_official", lambda lat, lon, radius=50:
                                  {"panoid": "x" if lat in covered else None}):
            result, _text = cli.cmd_country(args)
        self.assertGreaterEqual(asked[0], 30)
        self.assertEqual([row["country"] for row in result["top"]["q.jpg"]],
                         ["C1", "C2", "C3", "C4", "C5"])
        self.assertTrue(all(row["street_view"] is False for row in result["top"]["q.jpg"]))
        self.assertEqual([(row["country"], row["rank"]) for row in result["covered"]["q.jpg"]],
                         [("C6", 6), ("C9", 9)])
        self.assertEqual(result["scan"]["q.jpg"],
                         "scan q.jpg --cell 6.0000,6.0000 --cell 9.0000,9.0000")
        self.assertIn("covered", result["covered_note"])

    def test_a_failed_top_lookup_keeps_its_place_on_the_scan_line(self):
        # scan_line takes unknown (failed-lookup) rows as well as covered ones, so the room
        # left for covered rows below the top must count them too
        rows = [{"country": f"C{index}", "rank": index, "lat": float(index),
                 "lon": float(index), "street_view": state}
                for index, state in enumerate([None, None, False, False, False, True, True,
                                               True, True], start=1)]
        below = cli.covered_below(rows, 5)
        self.assertEqual([row["country"] for row in below], ["C6", "C7"])
        line = cli.scan_line("q.jpg", rows[:5] + below)
        self.assertEqual(line.count("--cell"), 4)

    def test_rows_below_the_top_are_looked_up_only_until_the_scan_line_is_full(self):
        # every country covered: the top 5 fill one place each... the scan line takes 4,
        # so the rows below need no lookup past the first batch; a second photo with the
        # same city points asks nothing again
        from geochallenge.providers import streetview_web as sv
        from geochallenge.clues import country
        asked = []

        class Session:
            def rank(self, image, top=5, hierarchy=True):
                return {"countries": [{"country": f"C{index}", "prob": 0.5 / index,
                                       "lat": float(index), "lon": float(index)}
                                      for index in range(1, top + 1)]}

            def close(self):
                pass

        def lookup(lat, lon, radius=50):
            asked.append(lat)
            return {"panoid": None}  # nothing covered: the worst case asks the most
        args = cli.build_parser().parse_args(["country", "q.jpg", "r.jpg"])
        with mock.patch.object(country, "CountrySession", Session), \
                mock.patch("geochallenge.util.upright_path", lambda path: path), \
                mock.patch.object(sv, "find_official", lookup):
            cli.cmd_country(args)
        self.assertEqual(len(asked), len(set(asked)))  # one lookup per city point
        asked.clear()
        with mock.patch.object(country, "CountrySession", Session), \
                mock.patch("geochallenge.util.upright_path", lambda path: path), \
                mock.patch.object(sv, "find_official",
                                  lambda lat, lon, radius=50: asked.append(lat) or {"panoid": "x"}):
            result, _text = cli.cmd_country(cli.build_parser().parse_args(["country", "q.jpg"]))
        self.assertLessEqual(len(asked), 5 + 8)  # the top rows, then one batch below
        self.assertEqual(result["scan"]["q.jpg"].count("--cell"), 4)


class TestViewCacheSave(unittest.TestCase):
    def test_a_reader_never_sees_a_half_written_index(self):
        # a scan's leftover prefetch and a later tool can save the same panos.json
        import json
        import tempfile
        import threading
        from geochallenge import sweep
        root = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        with mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": root}):
            cache = sweep.ViewCache()
        cache.meta = {"old": {"panoid": "A"}}
        cache.save()
        halfway, resume = threading.Event(), threading.Event()
        real_dump = json.dump

        def slow_dump(obj, handle, **kwargs):
            text = json.dumps(obj, **kwargs)
            handle.write(text[:5])
            handle.flush()
            halfway.set()
            resume.wait(5)
            handle.write(text[5:])
        cache.meta = {"new": {"panoid": "B"}}
        with mock.patch.object(sweep.json, "dump", slow_dump):
            writer = threading.Thread(target=cache.save)
            writer.start()
            halfway.wait(5)
            with open(cache.meta_path) as handle:
                seen = json.load(handle)  # mid-save: the old index, whole
            resume.set()
            writer.join(5)
        self.assertEqual(seen, {"old": {"panoid": "A"}})
        with open(cache.meta_path) as handle:
            self.assertEqual(json.load(handle), {"new": {"panoid": "B"}})
        self.assertEqual([name for name in os.listdir(cache.root) if name.endswith(".tmp")], [])
        self.assertIs(json.dump, real_dump)
