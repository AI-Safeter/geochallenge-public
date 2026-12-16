import unittest

from geochallenge.clues.exif import fov_from_focal_35mm, fov_from_sensor
from geochallenge.peaks import peak_geometry


class TestExifFov(unittest.TestCase):
    def test_focal_35mm(self):
        # 50 mm equivalent on a 3:2 frame is ~39.6 deg horizontal
        self.assertAlmostEqual(fov_from_focal_35mm(50, 3000, 2000), 39.6, delta=0.5)

    def test_focal_35mm_wide(self):
        self.assertGreater(fov_from_focal_35mm(24, 3000, 2000),
                           fov_from_focal_35mm(50, 3000, 2000))

    def test_sensor(self):
        # real GeoPose3K camera: 105 mm, 5315 px/inch, 4752 px wide -> 12.34 deg
        self.assertAlmostEqual(fov_from_sensor(105.0, 5315.436241610738, 2, 4752),
                               12.34, delta=0.2)

    def test_sensor_unit_cm(self):
        inches = fov_from_sensor(24.0, 300.0, 2, 3000)
        centimetres = fov_from_sensor(24.0, 300.0 / 2.54, 3, 3000)
        self.assertAlmostEqual(inches, centimetres, delta=0.05)


class TestPeakGeometry(unittest.TestCase):
    def test_above_horizon_is_visible(self):
        result = peak_geometry(ground_m=1000, horizon_angle_deg=2.0,
                               peak_ele_m=2000, distance_m=5000)
        self.assertTrue(result["visible"])
        self.assertGreater(result["elev_angle_deg"], 2.0)

    def test_below_horizon_is_hidden(self):
        result = peak_geometry(ground_m=1000, horizon_angle_deg=10.0,
                               peak_ele_m=1200, distance_m=5000)
        self.assertFalse(result["visible"])

    def test_curvature_lowers_far_peaks(self):
        near = peak_geometry(1000, 0.0, 1500, 2000)
        far = peak_geometry(1000, 0.0, 1500, 20000)
        self.assertLess(far["elev_angle_deg"], near["elev_angle_deg"])


class TestVerdictFovGate(unittest.TestCase):
    @staticmethod
    def row(norm):
        return {"norm_residual": norm, "fitted": {"roll_deg": 1.0, "fov_scale": 1.0}}

    def test_no_confirmation_without_known_fov(self):
        from geochallenge.cli import _terrain_verdict
        self.assertEqual(_terrain_verdict(self.row(0.02), self.row(0.2), 0.05, 2.0,
                                          fov_known=False), "LEAD")
        self.assertEqual(_terrain_verdict(self.row(0.02), self.row(0.2), 0.05, 2.0,
                                          fov_known=True), "CONFIRMED-TERRAIN")


class TestProjection(unittest.TestCase):
    def test_peak_at_heading_is_centred(self):
        from geochallenge.horizon_verify import project_points
        x, _y = project_points([135.0], [5.0],
                               {"yaw": 135.0, "fov": 70.0, "pitch": 0.0, "roll": 0.0},
                               1261, 946)
        self.assertAlmostEqual(float(x[0]), 1261 / 2.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
