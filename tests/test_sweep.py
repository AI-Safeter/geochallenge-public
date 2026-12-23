import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

from geochallenge.cli import build_parser
from geochallenge.providers import overpass, streetview_web

CACHE_TMP = os.environ.get("TMPDIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "tmp")
os.makedirs(CACHE_TMP, exist_ok=True)


class TestStreetViewWeb(unittest.TestCase):
    RAW = (')]}\'\n[[[[2,"AbCdEfGhIjKlMnOpQrStUv"]],'
           '[[null,null,-22.5206,-60.9613],[2023,5],[2019,11],'
           '[["Calle Principal","es"]],[["Calle Corta","en"]]]]')

    def test_find_parses_photometa(self):
        with mock.patch.object(streetview_web, "http_request", return_value=self.RAW):
            meta = streetview_web.find(-22.5206, -60.9613, radius=60)
        self.assertEqual(meta["panoid"], "AbCdEfGhIjKlMnOpQrStUv")
        self.assertAlmostEqual(meta["lat"], -22.5206)
        self.assertAlmostEqual(meta["lon"], -60.9613)
        self.assertEqual(meta["dates"], [("2019", "11"), ("2023", "5")])
        self.assertEqual(meta["labels"], ["Calle Principal", "Calle Corta"])

    def test_find_returns_error_instead_of_raising(self):
        with mock.patch.object(streetview_web, "http_request",
                               side_effect=RuntimeError("boom")):
            meta = streetview_web.find(0, 0)
        self.assertIn("error", meta)
        self.assertIn("boom", meta["error"])


class TestOverpassQuery(unittest.TestCase):
    def setUp(self):
        # overpass keeps per-server marks and daily counts under the cache: each test gets
        # a fresh one, and a GEOCHALLENGE_OVERPASS of the shell does not change the list
        self._tmp = tempfile.TemporaryDirectory(dir=CACHE_TMP)
        self._env = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self._tmp.name})
        self._env.start()
        os.environ.pop("GEOCHALLENGE_OVERPASS", None)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_query_sends_accept_header(self):
        seen = {}

        def fake(url, **kwargs):
            seen.update({"url": url, **kwargs})
            return '{"elements": []}'

        with mock.patch.object(overpass, "http_request", fake):
            data = overpass.query("[out:json];", use_cache=False)
        self.assertEqual(data, {"elements": []})
        self.assertIn(seen["url"], overpass.ENDPOINTS)
        self.assertEqual(seen["headers"], {"Accept": "*/*"})

    def test_query_retries_the_endpoint_list(self):
        calls = []

        def fake(url, **kwargs):
            calls.append(url)
            if len(calls) < len(overpass.ENDPOINTS) + 1:
                raise RuntimeError("busy")
            return '{"elements": []}'

        with mock.patch.object(overpass, "http_request", fake), \
                mock.patch.object(overpass.time, "sleep") as sleep:
            overpass.query("[out:json];", use_cache=False)
        self.assertEqual(len(calls), len(overpass.ENDPOINTS) + 1)  # one round, then again
        sleep.assert_called_once()

    def test_query_caches_responses(self):
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as cache_root, \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": cache_root}), \
                mock.patch.object(overpass, "http_request",
                                  return_value='{"elements": []}') as http:
            overpass.query("cache-test-query")
            overpass.query("cache-test-query")
        self.assertEqual(http.call_count, 1)


class TestCoverageTiles(unittest.TestCase):
    def test_coverage_tile_parses_and_caches(self):
        import json as jsonlib
        from geochallenge.providers import streetview_web
        raw_pano = [[[0, "A" * 22], None, [[None, None, -22.5, -60.9]]], [1, 2]]
        payload = ")]}'\n" + jsonlib.dumps([None, [None, [raw_pano]]])
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as cache_root, \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": cache_root}), \
                mock.patch.object(streetview_web, "http_bytes_keepalive",
                                  return_value=payload.encode()) as http:
            first = streetview_web.coverage_tile(1, 2)
            second = streetview_web.coverage_tile(1, 2)
        self.assertEqual(http.call_count, 1)  # second call came from disk
        self.assertEqual(first, second)
        self.assertEqual(first[0]["panoid"], "A" * 22)
        self.assertEqual(first[0]["links"], [1, 2])
        self.assertAlmostEqual(first[0]["lat"], -22.5)


class TestCliCommands(unittest.TestCase):
    def test_parser_accepts_new_commands(self):
        parser = build_parser()
        pano = parser.parse_args(["pano", "--lat", "-22.5", "--lon", "-60.9"])
        self.assertEqual(pano.command, "pano")
        self.assertEqual(pano.radius, 50)
        look = parser.parse_args(["look", "--lat", "1", "--lon", "2",
                                  "--yaw", "0,90", "--out", "shots/x"])
        self.assertEqual(look.yaw, "0,90")
        self.assertEqual(look.fov, 70)
        # negative coordinates must parse as values, not options
        solve = parser.parse_args(["solve", "q.jpg", "--bbox", "-22.5,-60.9,-22.4,-60.8",
                                   "--out", "o"])
        self.assertEqual(solve.bbox, "-22.5,-60.9,-22.4,-60.8")

    def test_look_finds_the_official_panorama_behind_a_visitors_own(self):
        none = {"found": False, "panoid": None, "lat": 1.0, "lon": 2.0}
        official = {"found": True, "panoid": "A" * 22, "lat": 1.0, "lon": 2.0, "neighbours": [9]}
        args = build_parser().parse_args(["look", "--lat", "1", "--lon", "2", "--yaw", "0,90",
                                          "--out", "shots/x"])
        with mock.patch.object(streetview_web, "find", return_value=none), \
                mock.patch.object(streetview_web, "find_official") as asked, \
                mock.patch.object(streetview_web, "thumb", return_value={}):
            asked.return_value = official
            told = args.func(args)[0]
            self.assertEqual((told["panoid"], len(told["files"])), ("A" * 22, 2))
            self.assertNotIn("neighbours", told)
            asked.return_value = {**none, "lat": None, "lon": None}
            with contextlib.redirect_stdout(io.StringIO()) as printed, \
                    self.assertRaises(SystemExit):
                args.func(args)
            self.assertIn("no Street View panorama within 50 m", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
