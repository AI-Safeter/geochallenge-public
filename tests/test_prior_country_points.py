"""GeoCLIP prior: a per-country median point for runs that only know the country."""
import importlib.util
import unittest

from geochallenge import prior


@unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not installed")
class TestCountryPoints(unittest.TestCase):
    def test_the_medoid_sits_among_the_mass_not_at_the_top_cell(self):
        import numpy as np
        # one high cell far west, a cluster of four lighter cells in the east of country A
        coords = np.array([[40.0, -120.0], [40.0, -90.0], [40.1, -90.1], [39.9, -89.9],
                           [40.0, -90.2], [10.0, 10.0]], dtype="float32")
        probs = np.array([0.30, 0.15, 0.15, 0.15, 0.15, 0.10], dtype="float32")
        codes = ["A", "A", "A", "A", "A", "B"]
        mass = {"A": 0.90, "B": 0.10}
        points = prior._country_points(codes, coords, probs, mass)
        self.assertEqual([point["country"] for point in points], ["A", "B"])
        a = points[0]
        self.assertAlmostEqual(a["lon"], -90.0, delta=0.25)  # the cluster, not the top cell
        self.assertEqual(a["cells"], 5)
        self.assertGreater(a["expected_km"], 0)
        self.assertEqual((points[1]["lat"], points[1]["lon"]), (10.0, 10.0))  # one cell

    def test_at_most_the_top_countries_by_mass(self):
        import numpy as np
        codes = [f"C{index}" for index in range(10)]
        coords = np.array([[index, index] for index in range(10)], dtype="float32")
        probs = np.full(10, 0.1, dtype="float32")
        mass = {code: 0.1 + index / 100 for index, code in enumerate(codes)}
        points = prior._country_points(codes, coords, probs, mass)
        self.assertEqual(len(points), prior.COUNTRY_POINTS)
        self.assertEqual(points[0]["country"], "C9")


if __name__ == "__main__":
    unittest.main()
