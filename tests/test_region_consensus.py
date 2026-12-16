"""Region consensus: when StreetCLIP's top country decides, and when it is outvoted."""
import unittest

from geochallenge.agent.region import consensus


class TestCountryAuthority(unittest.TestCase):
    # StreetCLIP #1 is A (0.49) and #2 is B (0.32); most prior cells and a (noise-level)
    # sites row are in B
    ROWS = [
        {"source": "country", "country": "Kazakhstan", "weight": 0.49, "lat": 47.8, "lon": 67.7},
        {"source": "country", "country": "Russia", "weight": 0.32, "lat": 58.6, "lon": 49.7},
        {"source": "prior", "country": "Russia", "weight": 0.025, "lat": 57.6, "lon": 45.1},
        {"source": "prior", "country": "Russia", "weight": 0.020, "lat": 57.4, "lon": 44.6},
        {"source": "prior", "country": "Kazakhstan", "weight": 0.010, "lat": 49.9, "lon": 66.2},
        {"source": "prior", "country": "Russia", "weight": 0.76},
        {"source": "sites", "country": "Russia", "weight": 0.2, "score": 0.0,
         "lat": 58.1, "lon": 47.3, "site": "Example Street"},
    ]

    def test_a_country_backed_by_more_sources_and_weight_outvotes_streetclip_top(self):
        region = consensus(self.ROWS)
        self.assertEqual(region["country"], "Russia")
        self.assertEqual(region["agreement"], "multi-source")
        self.assertEqual(region["cell"], {"lat": 58.1, "lon": 47.3})
        self.assertEqual(region["radius_km"], 300.0)  # a noise-level site is not a site fix

    def test_streetclip_top_still_wins_without_a_clear_majority(self):
        # one more source but less weight: StreetCLIP's top country stays the authority
        rows = [{"source": "country", "country": "Australia", "weight": 0.41, "lat": -35.3, "lon": 149.1},
                {"source": "prior", "country": "Canada", "weight": 0.08, "lat": 52.1, "lon": -106.4},
                {"source": "sites", "country": "Canada", "weight": 0.2, "score": 0.0,
                 "lat": 50.5, "lon": -104.6, "site": "Example Gate"}]
        region = consensus(rows)
        self.assertEqual(region["country"], "Australia")
        self.assertEqual(region["cell"], {"lat": -35.3, "lon": 149.1})


if __name__ == "__main__":
    unittest.main()
