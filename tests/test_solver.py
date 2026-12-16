import unittest

from geochallenge import solver


class TestScoreVerdict(unittest.TestCase):
    def test_score_formula(self):
        self.assertAlmostEqual(solver.final_score(6.0, 2), 6.0 * (1 + 0.5 * 2))

    def test_z_score(self):
        self.assertAlmostEqual(solver.z_score(20, 10, 5), 10 / (1.4826 * 5))
        self.assertGreater(solver.z_score(11, 10, 0), 6)  # zero MAD still separates


class TestGate(unittest.TestCase):
    def _ranking(self, score=100.0, frac50=0.5, neighbour_frac50=0.5):
        return [
            {"lat": 0.0, "lon": 0.0, "score": score, "z": 7.0,
             "frac50": frac50, "neighbour_frac50": neighbour_frac50},
            {"lat": 0.0005, "lon": 0.0, "score": 90.0, "z": 6.0},  # ~56 m
            {"lat": 0.001, "lon": 0.0, "score": 20.0, "z": 2.0},   # ~111 m
        ]

    def test_found_ignores_a_same_place_runner_up(self):
        ranking = solver.gate_ranking(self._ranking())
        self.assertEqual(ranking[0]["verdict"], "FOUND")
        self.assertEqual(ranking[0]["margin"], 5.0)  # false level is 20, not the 56 m row
        self.assertEqual(ranking[0]["gate"],
                         {"frac50": True, "neighbour_frac50": True, "margin": True})
        self.assertEqual(ranking[1]["verdict"], "NONE")

    def test_sky_rmse_is_information_only(self):
        ranking = self._ranking()
        for row in ranking:
            row["sky_rmse"] = 99.0
        self.assertEqual(solver.gate_ranking(ranking)[0]["verdict"], "FOUND")

    def test_weak_pair_is_never_found(self):
        # frac50 must clear the threshold on the view AND its neighbour
        self.assertNotEqual(solver.gate_ranking(self._ranking(frac50=0.001))[0]["verdict"],
                            "FOUND")
        self.assertNotEqual(solver.gate_ranking(
            self._ranking(neighbour_frac50=0.001))[0]["verdict"], "FOUND")

    def test_a_false_positive_regression(self):
        # an examiner's row: huge relative score but frac50 = 0.0 (made-up
        # coordinates; the runner-up stays ~5.4 km away)
        ranking = [{**self._ranking(score=3284.0, frac50=0.0, neighbour_frac50=0.0)[0],
                    "lat": 48.456799, "lon": 67.765819, "yaw": 201}]
        ranking.append({"lat": 48.50, "lon": 67.80, "score": 778.76, "z": 2.0})
        top = solver.gate_ranking(ranking)[0]
        self.assertIn(top["verdict"], ("LEAD", "NONE"))
        self.assertFalse(top["gate"]["frac50"])

    def test_lead_and_none(self):
        self.assertEqual(solver.gate_ranking(
            self._ranking(frac50=0.001))[0]["verdict"], "LEAD")  # margin only
        self.assertEqual(solver.gate_ranking(
            self._ranking(score=22.0))[0]["verdict"], "LEAD")    # frac50s only
        self.assertEqual(solver.gate_ranking(
            self._ranking(score=22.0, frac50=0.001, neighbour_frac50=0.001))[0]["verdict"],
            "NONE")


class TestCandidateSky(unittest.TestCase):
    def test_cell_prior_only_when_aligned(self):
        cells = [{"lat": 0.0, "lon": 0.0, "azimuth": 90.0, "fov": 58.0,
                  "rmse": 0.35, "p_sky": 0.367}]
        aligned = solver.candidate_sky({"pos": [0.0, 0.0], "yaw": 95}, cells, {})
        self.assertAlmostEqual(aligned["sky"], 0.367, places=3)
        misaligned = solver.candidate_sky({"pos": [0.0, 0.0], "yaw": 10}, cells, {})
        self.assertAlmostEqual(misaligned["sky"], 0.05, places=3)


class TestCities(unittest.TestCase):
    def test_rank_cities_by_cluster_rmse(self):
        def fake_search(image, bbox, step=0.0015, fovs=None, x0=None, x1=None):
            base = bbox[0]  # city bbox south encodes its terrain quality
            cells = []
            for i in range(4):
                for j in range(4):
                    cells.append({"lat": bbox[0] + i * step, "lon": bbox[1] + j * step,
                                  "azimuth": 0.0, "fov": 58.0,
                                  "rmse": base + 0.01 * (i + j), "p_sky": 0.0})
            cells.sort(key=lambda cell: cell["rmse"])
            return {"cells": cells}

        cities = [{"name": "Far", "bbox": [3.0, 0, 3.003, 0.003]},
                  {"name": "Near", "bbox": [0.3, 0, 0.303, 0.003]},
                  {"name": "Mid", "bbox": [1.0, 0, 1.003, 0.003]}]
        result = solver.rank_cities(cities, "q.jpg", search=fake_search)
        self.assertEqual([row["name"] for row in result["ranking"]],
                         ["Near", "Mid", "Far"])
        self.assertLess(result["ranking"][0]["cluster_rmse"], 0.4)


class TestCli(unittest.TestCase):
    def test_parser_accepts_solve(self):
        from geochallenge.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["solve", "q.jpg", "--bbox", "0,0,0.01,0.01",
                                  "--out", "dir", "--plate", "ABC-123",
                                  "--text", "botica", "--text", "yape"])
        self.assertEqual(args.command, "solve")
        self.assertEqual(args.limit, 600)
        self.assertEqual(args.top, 15)
        self.assertEqual(args.text, ["botica", "yape"])
        args = parser.parse_args(["solve", "q.jpg", "--out", "dir",
                                  "--cities", "cities.json"])
        self.assertEqual(args.cities, "cities.json")


if __name__ == "__main__":
    unittest.main()
