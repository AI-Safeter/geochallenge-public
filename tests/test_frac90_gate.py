"""frac90 gate: diffuse (foliage) matches never confirm a place (a development photo's
false FOUND on a forest road)."""
import unittest
from unittest import mock

from geochallenge.clues import ranking, verify
from geochallenge.clues.vmatch import FRAC90_MIN, sharp


def _row(lat, lon, panoid, frac50, frac90):
    return {"lat": lat, "lon": lon, "panoid": panoid, "yaw": 270.0,
            "frac50": frac50, "frac50_masked": frac50, "frac90": frac90}


class TestSharp(unittest.TestCase):
    def test_threshold_and_old_records(self):
        self.assertFalse(sharp(0.0))
        self.assertTrue(sharp(FRAC90_MIN))
        self.assertTrue(sharp(None))  # records written before the gate


class TestPlaceVerdict(unittest.TestCase):
    def test_forest_cluster_is_not_found(self):
        # numbers of a development run's solve: top 0.0101, a neighbour pano 0.0085, all frac90 = 0
        rows = [_row(49.559944, 14.310676, "p1", 0.0101, 0.0),
                _row(49.559946, 14.310813, "p2", 0.0085, 0.0)]
        gate = ranking.place_verdict(rows)
        self.assertEqual(gate["verdict"], "LEAD")
        self.assertFalse(gate["checks"]["sharp"])

    def test_sharp_cluster_is_found(self):
        rows = [_row(49.4189, 14.3672, "a", 0.0101, 0.004),
                _row(49.41891, 14.36725, "b", 0.0085, 0.002)]
        self.assertEqual(ranking.place_verdict(rows)["verdict"], "FOUND")

    def test_diffuse_neighbour_does_not_count_as_second_view(self):
        rows = [_row(49.4189, 14.3672, "a", 0.0101, 0.004),
                _row(49.41891, 14.36725, "b", 0.0085, 0.0)]
        self.assertEqual(ranking.place_verdict(rows)["verdict"], "LEAD")


class TestVerifyBand(unittest.TestCase):
    def _verify(self, frac50, frac90):
        session = mock.Mock()
        session.query = "q.jpg"  # same query: verify_pair must reuse this session
        session.roma.return_value = {"results": [{
            "image": "ref.jpg", "certainty_fraction": frac50, "certainty_frac90": frac90}]}
        return verify.verify_pair("q.jpg", "ref.jpg", session=session, diagnostics=False)

    def test_diffuse_pair_is_not_same_place(self):
        result = self._verify(0.0102, 0.0)
        self.assertFalse(result["same_place"])
        self.assertEqual(result["band"], "diffuse")
        self.assertIn("diffuse", result["reasons"][0])

    def test_sharp_pair_is_same_place(self):
        result = self._verify(0.0085, 0.0054)
        self.assertTrue(result["same_place"])
        self.assertEqual(result["band"], "same")


if __name__ == "__main__":
    unittest.main()


class TestBrokenCommandsFixed(unittest.TestCase):
    """terrain-locate and shadow used names that never existed (NameError / KeyError)."""

    def test_terrain_constants_exist_and_flat_skylines_are_refused(self):
        from unittest import mock
        from geochallenge import cli
        self.assertEqual(cli.FOV_LADDER[0], 12)
        self.assertEqual(cli.FOV_LADDER[-1], 86)
        overlay = {"photo_relief_deg": 1.0, "rmse_deg": 0.1, "rmse_px": 1.0, "fit": {},
                   "ground_m": 100.0}
        with mock.patch("geochallenge.render.render_skyline", return_value=overlay):
            row = cli._judge_overlay("q.jpg", {"lat": 45.0, "lon": 6.0, "heading": 90.0,
                                               "fov": 50.0})
        self.assertIn("flat skyline", row["refused"])

    def test_shadow_prints_its_map(self):
        from geochallenge import cli
        args = cli.build_parser().parse_args(
            ["shadow", "--date", "2024-06-21", "--time", "12:00", "--utc-offset", "2",
             "--bearing", "0", "--ratio", "1.0"])
        result, text = cli.cmd_shadow(args)
        self.assertNotIn("map", result)
        self.assertIn("full match", text)
