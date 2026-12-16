"""Region consensus: when StreetCLIP's top country decides, and when it is outvoted."""
import unittest

from geochallenge.agent.region import consensus


class TestCountryAuthority(unittest.TestCase):
    # StreetCLIP #1 is A (0.49) and #2 is B (0.32); the clue tables and a (noise-level)
    # sites row point to B. Made-up coordinates.
    ROWS = [
        {"source": "country", "country": "Colombia", "weight": 0.49, "lat": -10.0, "lon": -75.0},
        {"source": "country", "country": "Brazil", "weight": 0.32, "lat": -17.0, "lon": -65.0},
        {"source": "clues", "country": "Brazil", "weight": 0.4},
        {"source": "sites", "country": "Brazil", "weight": 0.2, "score": 0.0,
         "lat": -17.5, "lon": -65.5, "site": "Example Street"},
    ]

    def test_a_country_backed_by_more_sources_and_weight_outvotes_streetclip_top(self):
        region = consensus(self.ROWS)
        self.assertEqual(region["country"], "Brazil")
        self.assertEqual(region["agreement"], "multi-source")
        self.assertEqual(region["cell"], {"lat": -17.5, "lon": -65.5})
        self.assertEqual(region["radius_km"], 300.0)  # a noise-level site is not a site fix

    def test_more_sources_without_more_weight_do_not_outvote(self):
        # Brazil keeps its two sources (country, sites) but loses the clue row: less weight
        # than Colombia (0.32 * 1.2 + 0.2 * 0.7 < 0.49 * 1.2), so StreetCLIP's top stays
        region = consensus([row for row in self.ROWS if row["source"] != "clues"])
        self.assertEqual(region["country"], "Colombia")
        self.assertEqual(region["cell"], {"lat": -10.0, "lon": -75.0})

    def test_streetclip_top_still_wins_without_a_clear_majority(self):
        # one more source but less weight: StreetCLIP's top country stays the authority
        rows = [{"source": "country", "country": "Turkey", "weight": 0.41,
                 "lat": -30.5, "lon": 140.5},
                {"source": "clues", "country": "Hungary", "weight": 0.08},
                {"source": "plate", "country": "Hungary", "weight": 0.2}]
        region = consensus(rows)
        self.assertEqual(region["table"][0]["country"], "Hungary")
        self.assertEqual(region["country"], "Turkey")
        self.assertEqual(region["cell"], {"lat": -30.5, "lon": 140.5})


if __name__ == "__main__":
    unittest.main()
