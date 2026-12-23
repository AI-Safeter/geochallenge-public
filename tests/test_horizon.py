import math
import os
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

from geochallenge import horizon_verify as hv


def _np():
    import numpy as np
    return np


class TestProjection(unittest.TestCase):
    def test_centre_pixel(self):
        x, y = hv.project_points([0.0], [0.0], {"yaw": 0.0, "fov": 60.0}, 1000, 600)
        self.assertAlmostEqual(float(x[0]), 500.0, delta=0.5)
        self.assertAlmostEqual(float(y[0]), 300.0, delta=0.5)

    def test_bearing_roundtrip(self):
        for x in (300, 630, 900):
            bearing = 40.0 + math.degrees(math.atan2(x - 1261 / 2.0, hv.camera_focal(1261, 60.0)))
            x2, _ = hv.project_points([bearing], [1.0], {"yaw": 40.0, "fov": 60.0}, 1261, 800)
            self.assertAlmostEqual(float(x2[0]), x, delta=0.5)


class TestProfileScore(unittest.TestCase):
    """Properties the new skyline score guarantees (the old rmse did not)."""

    def test_relief_penalty_prefers_matching_relief(self):
        np = _np()
        from geochallenge.solver import profile_score
        t = np.linspace(0.0, 2.0 * math.pi, 120)
        expected = 5.0 * np.sin(t)
        matching = 5.0 * np.sin(t + 0.05)          # right relief, tiny phase shift
        flattened = 0.5 * np.sin(t)                 # narrower fov: flattened prediction
        self.assertLess(profile_score(expected, matching), profile_score(expected, flattened))

    def test_shape_agreement_beats_equal_rmse(self):
        np = _np()
        from geochallenge.solver import profile_score
        t = np.linspace(0.0, 2.0 * math.pi, 120)
        expected = 5.0 * np.sin(t)
        aligned = 5.0 * np.sin(t) + 1.5             # same shape, offset
        crossed = 5.0 * np.cos(t) + 1.5             # same rmse-ish amplitude, wrong phase
        self.assertLess(profile_score(expected, aligned), profile_score(expected, crossed))

    def test_normalised_rmse_is_scale_aware(self):
        np = _np()
        from geochallenge.solver import profile_score
        t = np.linspace(0.0, 2.0 * math.pi, 120)
        expected = 5.0 * np.sin(t)
        # doubling the photo amplitude must not be cancelled by mean removal alone
        stronger = 10.0 * np.sin(t)
        self.assertGreater(profile_score(stronger, 5.0 * np.sin(t)),
                           profile_score(expected, 5.0 * np.sin(t)))


class TestCopernicusTile(unittest.TestCase):
    """One degree of heights; north of 50 degrees a tile has fewer columns than rows."""

    def test_a_tile_is_read_with_pillow_alone_and_by_its_own_width(self):
        np = _np()
        heights = np.arange(24, dtype=np.float32).reshape(6, 4)
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(heights).save(os.path.join(folder, "N52_00_E013_00_copernicus.tif"))
            with mock.patch.object(hv, "cache_dir", return_value=folder), \
                    mock.patch.object(hv, "http_bytes", side_effect=AssertionError), \
                    mock.patch.dict(sys.modules, {"tifffile": None}):  # setup.sh has none
                tile = hv.copernicus_tile(52.5, 13.4)
        self.assertEqual(tile.shape, (3601, 3601))
        self.assertEqual([tile[row, column] for row in (0, -1) for column in (0, -1)],
                         [0, 3, 20, 23])  # the four corners
        self.assertEqual(tile[1800, 1800], 10)  # row 2 of 6, column 2 of 4


if __name__ == "__main__":
    unittest.main()
