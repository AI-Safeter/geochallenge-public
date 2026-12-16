import unittest
from types import SimpleNamespace
from unittest import mock

from geochallenge.providers.landmark import (angle_diff, candidates_for_solve, px_offset_deg,
                                            streets_for_landmark)
from geochallenge.util import bearing_deg, distance_m


def _roads(*ways):
    return {"elements": [
        {"type": "way", "id": index, "tags": tags,
         "geometry": [{"lat": lat, "lon": lon} for lat, lon in geometry]}
        for index, (tags, geometry) in enumerate(ways)]}


class TestGeometry(unittest.TestCase):
    def test_bearing_cardinal(self):  # the shared helper landmark walks the streets with
        self.assertAlmostEqual(bearing_deg(0.0, 0.0, 0.1, 0.0), 0.0, delta=0.1)
        self.assertAlmostEqual(bearing_deg(0.0, 0.0, 0.0, 0.1), 90.0, delta=0.1)
        self.assertAlmostEqual(bearing_deg(0.0, 0.0, -0.1, 0.0), 180.0, delta=0.1)

    def test_meters(self):
        self.assertEqual(distance_m(52.0, 4.0, 52.0, 4.0), 0.0)
        self.assertAlmostEqual(distance_m(52.0, 4.0, 52.0, 4.01), 684.0, delta=15)

    def test_px_offset(self):
        self.assertAlmostEqual(px_offset_deg(611, 520, 65, 1261), 4.69, delta=0.02)
        self.assertEqual(px_offset_deg(520, 520, 65, 1261), 0.0)
        with self.assertRaises(ValueError):
            px_offset_deg(1, 0, 65, 0)

    def test_angle_diff(self):
        self.assertEqual(angle_diff(10, 350), 20)
        self.assertEqual(angle_diff(0, 180), -180)


class TestStreets(unittest.TestCase):
    def test_street_sees_landmark_ahead(self):
        # street running south from lat .03 to .01 at lon 0; landmark at origin
        roads = _roads(({"name": "Main", "highway": "residential"},
                        [(0.03, 0.0), (0.01, 0.0)]))
        rows = streets_for_landmark((0.0, 0.0), 0.0, tol=1.0, dmin=100, dmax=10000,
                                    roads=roads, yaw_offset=0.0)
        self.assertTrue(rows)
        self.assertAlmostEqual(rows[0]["yaw"], 180.0, delta=0.5)
        self.assertAlmostEqual(rows[0]["distance_m"], 3336, delta=60)

    def test_offset_tolerance_filters(self):
        roads = _roads(({"name": "Main"}, [(0.03, 0.0), (0.01, 0.0)]))
        self.assertEqual(streets_for_landmark((0.0, 0.0), 10.0, tol=1.0, dmin=100,
                                              dmax=10000, roads=roads), [])
        self.assertTrue(streets_for_landmark((0.0, 0.0), 10.0, tol=12.0, dmin=100,
                                             dmax=10000, roads=roads))

    def test_distance_window(self):
        roads = _roads(({"name": "Main"}, [(0.03, 0.0), (0.01, 0.0)]))
        self.assertEqual(streets_for_landmark((0.0, 0.0), 0.0, tol=1.0, dmin=100,
                                              dmax=1000, roads=roads), [])

    def test_candidates_for_solve_shape(self):
        roads = _roads(({"name": "Main"}, [(0.03, 0.0), (0.01, 0.0)]))
        candidates = candidates_for_solve((0.0, 0.0), 0.0, bbox=None, roads=roads,
                                          yaw_offset=0.0)
        self.assertTrue(candidates)
        self.assertEqual(sorted(candidates[0]),
                         ["landmark_distance_m", "pos", "road", "yaw"])


class TestSolveLandmarkOption(unittest.TestCase):
    def test_parser_accepts_landmark(self):
        from geochallenge.cli import build_parser
        args = build_parser().parse_args([
            "solve", "q.png", "--bbox", "-22.56,-61.00,-22.50,-60.90", "--out", "out",
            "--landmark", "-22.54137,-60.96871", "--landmark-px", "611"])
        self.assertEqual(args.landmark, "-22.54137,-60.96871")
        self.assertEqual(args.landmark_px, 611)
        self.assertEqual(args.axis_px, 520)
        self.assertEqual(args.width, 1261)

    def test_candidate_source_uses_landmark(self):
        from geochallenge.cli import _solve_candidates
        args = SimpleNamespace(landmark="-22.54137,-60.96871", landmark_px=611, axis_px=520,
                               lm_fov=65, width=1261, bbox="-22.56,-61.00,-22.50,-60.90",
                               lm_tol=2, lm_dmin=300, lm_dmax=6000)
        with mock.patch("geochallenge.providers.landmark.candidates_for_solve",
                        return_value=[{"pos": [1.0, 2.0], "yaw": 3.0}]) as patched:
            stages = {}
            rows = _solve_candidates(args, stages)
        self.assertEqual(rows, [{"pos": [1.0, 2.0], "yaw": 3.0}])
        self.assertAlmostEqual(stages["landmark_offset_deg"], 4.69, delta=0.02)
        _landmark, offset = patched.call_args[0][:2]
        self.assertAlmostEqual(offset, 4.69, delta=0.02)

    def test_landmark_without_px_is_an_error(self):
        from geochallenge.cli import _solve_candidates
        args = SimpleNamespace(landmark="-22.54137,-60.96871", landmark_px=None,
                               bbox="-22.56,-61.00,-22.50,-60.90")
        with self.assertRaises(ValueError):
            _solve_candidates(args, {})


if __name__ == "__main__":
    unittest.main()
