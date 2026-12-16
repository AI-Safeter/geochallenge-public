import unittest

from geochallenge.providers.refphotos import _from_3857, _to_3857
from geochallenge.util import distance_m


class TestRefGeom(unittest.TestCase):
    def test_distance(self):
        self.assertAlmostEqual(distance_m(53.2484, -7.9195, 53.2484, -7.9195), 0.0)
        self.assertAlmostEqual(distance_m(0.0, 0.0, 0.0, 0.01), 1113.0, delta=5)

    def test_3857_roundtrip(self):
        lat, lon = 33.531, -21.516
        x, y = _to_3857(lat, lon)
        back = _from_3857(x, y)
        self.assertAlmostEqual(back[0], lat, delta=1e-6)
        self.assertAlmostEqual(back[1], lon, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
