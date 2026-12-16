import unittest

from geochallenge.cli import _terrain_verdict


def row(norm, roll=1.0, scale=1.0):
    return {"norm_residual": norm, "fitted": {"roll_deg": roll, "fov_scale": scale}}


class TestTerrainVerdict(unittest.TestCase):
    def test_confirmed_needs_margin(self):
        self.assertEqual(_terrain_verdict(row(0.02), row(0.10), 0.05, 2.0), "CONFIRMED-TERRAIN")
        self.assertEqual(_terrain_verdict(row(0.02), row(0.03), 0.05, 2.0), "LEAD")
        self.assertEqual(_terrain_verdict(row(0.06), row(0.2), 0.05, 2.0), "LEAD")
        self.assertEqual(_terrain_verdict(row(0.2), None, 0.05, 2.0), "NONE")

    def test_insane_fit_never_confirms(self):
        self.assertNotEqual(_terrain_verdict(row(0.02, roll=20), row(0.2), 0.05, 2.0),
                            "CONFIRMED-TERRAIN")
        self.assertNotEqual(_terrain_verdict(row(0.02, scale=1.3), row(0.2), 0.05, 2.0),
                            "CONFIRMED-TERRAIN")

    def test_flat_or_missing_refused(self):
        self.assertEqual(_terrain_verdict({"norm_residual": None}, None, 0.05, 2.0), "NONE")
        self.assertEqual(_terrain_verdict(None, None, 0.05, 2.0), "NONE")


class TestRegistry(unittest.TestCase):
    def test_terrain_tools_registered(self):
        from geochallenge.agent.registry import by_name
        self.assertIsNotNone(by_name("terrain_locate"))
        # terrain_scan was pruned: no verdict, broken in-process
        self.assertIsNone(by_name("terrain_scan"))
        purpose = by_name("terrain_locate").purpose
        self.assertIn("mountain skyline", purpose)
        self.assertIn("no street-level structure", purpose)


if __name__ == "__main__":
    unittest.main()
