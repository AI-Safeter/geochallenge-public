"""A contested country widens a region-level LEAD's radius to the runner-up's point.

Made-up countries and coordinates throughout."""
import unittest

from geochallenge.agent import loop
from geochallenge.agent.loop import tool_points, validate_final
from geochallenge.agent.region import CONTESTED_PROB, consensus
from geochallenge.util import haversine_km

TOP = (10.0, 20.0)      # the country model's first country point
RIVAL = (14.0, 20.0)    # its runner-up's point, ~445 km north


def country_result(first_prob, second_prob=0.2):
    return {"top": {"q.jpg": [
        {"country": "Colombia", "prob": first_prob, "lat": TOP[0], "lon": TOP[1]},
        {"country": "Brazil", "prob": second_prob, "lat": RIVAL[0], "lon": RIVAL[1]}]}}


def region_for(first_prob):
    from geochallenge.agent.region import rows_from
    return consensus(rows_from("country q.jpg", country_result(first_prob)))


class TestContested(unittest.TestCase):
    def test_a_weak_top_country_is_contested_by_the_next_other_country(self):
        contested = region_for(CONTESTED_PROB - 0.1)["contested"]
        self.assertEqual(contested["country"], "Colombia")
        self.assertEqual(contested["rival"], "Brazil")
        self.assertEqual([(cell["lat"], cell["lon"]) for cell in contested["cells"]],
                         [TOP, RIVAL])

    def test_a_confident_top_country_is_not_contested(self):
        self.assertIsNone(region_for(CONTESTED_PROB + 0.1)["contested"])

    def test_without_country_rows_nothing_is_contested(self):
        self.assertIsNone(consensus([{"source": "sites", "country": "Colombia", "weight": 0.5,
                                      "lat": 1.0, "lon": 2.0, "site": "x"}])["contested"])


class TestPointTools(unittest.TestCase):
    def test_each_point_records_the_tools_that_gave_it(self):
        points, tools = [], {}
        tool_points({"lat": 1.0, "lon": 2.0}, points, ["country", "q.jpg"], tools)
        tool_points({"rows": [{"lat": 1.0, "lon": 2.0}]}, points,
                    ["solve", "q.jpg", "--bbox", "0.9,1.9,1.1,2.1"], tools)
        self.assertEqual(tools[(1.0, 2.0)], {"country", "solve"})


class TestContestedRadius(unittest.TestCase):
    def claim(self, point, radius=50):
        return {"verdict": "LEAD", "radius_km": radius,
                "location": {"name": "x", "lat": point[0], "lon": point[1]}}

    def final(self, point, tool, first_prob, radius=50):
        points, tools = [], {}
        tool_points({"lat": point[0], "lon": point[1]}, points, [tool, "q.jpg"], tools)
        return validate_final(self.claim(point, radius), [], [],
                              region=region_for(first_prob), points=points,
                              point_tools=tools)

    def test_a_region_tool_point_reaches_the_rival_when_contested(self):
        final = self.final(TOP, "country", CONTESTED_PROB - 0.1)
        reach = haversine_km(TOP[0], TOP[1], RIVAL[0], RIVAL[1])
        self.assertAlmostEqual(final["location"]["uncertainty_km"], round(reach, 1))

    def test_a_region_tool_point_keeps_its_radius_when_not_contested(self):
        final = self.final(TOP, "country", CONTESTED_PROB + 0.1)
        self.assertEqual(final["location"]["uncertainty_km"], 50.0)

    def scan_then_solve(self, verdict):
        points, tools = [], {}
        tool_points({"tiles": [{"top_pano": {"lat": TOP[0], "lon": TOP[1]}}]}, points,
                    ["scan", "q.jpg"], tools)
        tool_points({"verdict": verdict, "rows": [{"lat": TOP[0], "lon": TOP[1]}]}, points,
                    ["solve", "q.jpg", "--bbox", "9.94,19.94,10.06,20.06"], tools)
        return validate_final(self.claim(TOP), [], [],
                              region=region_for(CONTESTED_PROB - 0.1), points=points,
                              point_tools=tools)

    def test_a_point_a_matching_solve_also_gave_keeps_its_radius(self):
        final = self.scan_then_solve("LEAD")
        self.assertEqual(final["location"]["uncertainty_km"], 50.0)

    def test_a_point_only_a_none_solve_also_gave_is_still_a_region_hint(self):
        final = self.scan_then_solve("NONE")
        self.assertGreater(final["location"]["uncertainty_km"], 400.0)

    def test_the_reach_stops_at_the_largest_radius(self):
        far = {"top": {"q.jpg": [
            {"country": "Colombia", "prob": 0.4, "lat": TOP[0], "lon": TOP[1]},
            {"country": "Brazil", "prob": 0.3, "lat": -40.0, "lon": 120.0}]}}
        from geochallenge.agent.region import rows_from
        points, tools = [], {}
        tool_points({"lat": TOP[0], "lon": TOP[1]}, points, ["country", "q.jpg"], tools)
        final = validate_final(self.claim(TOP), [], [],
                               region=consensus(rows_from("country q.jpg", far)),
                               points=points, point_tools=tools)
        self.assertEqual(final["location"]["uncertainty_km"], loop.RADIUS_MAX_KM)

    def test_a_wider_claimed_radius_is_kept(self):
        final = self.final(TOP, "scan", CONTESTED_PROB - 0.1, radius=900)
        self.assertEqual(final["location"]["uncertainty_km"], 900.0)

    def test_the_region_fallback_reaches_the_rival_when_contested(self):
        region = region_for(CONTESTED_PROB - 0.1)
        location, radius = loop._lead_location({}, [], [], region)
        reach = max(haversine_km(location["lat"], location["lon"], cell["lat"], cell["lon"])
                    for cell in region["contested"]["cells"])
        self.assertAlmostEqual(radius, round(max(region["radius_km"], reach), 1))
        self.assertEqual(location["uncertainty_km"], radius)

    def test_a_site_region_cell_keeps_its_radius_when_contested(self):
        region = dict(region_for(CONTESTED_PROB - 0.1), site="Example Halt",
                      cell={"lat": 10.1, "lon": 20.1}, radius_km=25.0)
        location, radius = loop._lead_location({}, [], [], region)
        self.assertEqual(radius, 25.0)


if __name__ == "__main__":
    unittest.main()
