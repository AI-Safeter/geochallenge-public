import os
import unittest
from unittest import mock

import numpy as np

from geochallenge.terrain import CURVATURE_K, horizon, tile_name


class TestTiles(unittest.TestCase):
    def test_tile_name(self):
        self.assertEqual(tile_name(-22.52, -60.96), "S23W061")
        self.assertEqual(tile_name(52.37, 4.9), "N52E004")
        self.assertEqual(tile_name(0.5, -0.5), "N00W001")

    def test_cache_is_repo_local_and_overridable(self):
        from geochallenge import terrain
        from geochallenge.util import PROJECT_ROOT
        self.assertEqual(terrain.cache_dir(), os.path.join(PROJECT_ROOT, ".cache", "dem"))
        with mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": "/elsewhere"}):
            self.assertEqual(terrain.cache_dir(), "/elsewhere/dem")

    def test_default_dem_and_venv_paths_live_in_repo(self):
        from geochallenge import terrain
        from geochallenge.clues import deepmatch
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in (terrain.cache_dir(), deepmatch.VENV):
            self.assertTrue(os.path.abspath(path).startswith(root + os.sep), path)


class TestHorizon(unittest.TestCase):
    def test_single_ridge_returns_expected_elevation(self):
        dem = np.zeros((3601, 3601), dtype=np.int16)
        dem[int(round((1 - 0.01) * 3600)), :] = 100  # 100 m ridge one km north
        distances = np.arange(100, 2000, 10.0)
        result = horizon(0.0, 0.0, dem=dem, distances=distances)
        d = 1100.0  # nearest sampled range that hits the ridge
        expected = np.degrees(np.arctan2(100 - 1.6 - d * d / CURVATURE_K, d))
        self.assertAlmostEqual(float(result["elevations"][0]), expected, delta=0.2)
        self.assertLess(float(result["elevations"][180]), 1.0)  # nothing south

    def test_horizon_without_terrain_is_negative(self):
        dem = np.zeros((3601, 3601), dtype=np.int16)
        result = horizon(0.0, 0.0, dem=dem, distances=np.arange(100, 2000, 10.0))
        self.assertTrue(np.all(np.asarray(result["elevations"]) < 0))


class TestSkyline(unittest.TestCase):
    def test_synthetic_photo_boundary(self):
        import tempfile
        from PIL import Image
        from geochallenge.terrain import skyline_from_photo

        cache_tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 ".cache", "tmp")
        os.makedirs(cache_tmp, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_tmp) as tmp:
            path = os.path.join(tmp, "scene.png")
            image = Image.new("RGB", (200, 100), (200, 220, 245))  # sky
            for y in range(60, 100):  # ground
                for x in range(200):
                    image.putpixel((x, y), (40, 60, 30))
            image.save(path)
            result = skyline_from_photo(path, 0, 200)
        self.assertEqual(result["width"], 200)
        self.assertEqual(result["height"], 100)
        self.assertEqual(len(result["xs"]), 200)
        for y in result["ys"]:
            self.assertAlmostEqual(y, 59, delta=3)


if __name__ == "__main__":
    unittest.main()
