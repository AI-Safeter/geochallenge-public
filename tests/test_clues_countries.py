import contextlib
import importlib.util
import io
import unittest

from geochallenge.cli import build_parser
from geochallenge.clues import countries
from geochallenge.clues.countries import clue_search_many, clues_to_countries

CASES = [
    ("letter ї", [["letter", "ї"]], "Ukraine"),
    ("phone +51 82", [["phone", "+51 82"]], "Peru"),
    ("domain .co.za", [["domain", ".co.za"]], "South Africa"),
    ("driving left + plate rear yellow",
     [["driving_side", "left"], ["plate_colour", "yellow rear"]], "United Kingdom"),
    ("street word jalan", [["street_word", "jalan"]], "Indonesia"),
    ("brand 8 à Huit", [["brand", "8 à Huit"]], "France"),
    ("script hangul", [["script", "hangul"]], "South Korea"),
    ("currency ₴", [["currency_symbol", "₴"]], "Ukraine"),
    ("language uk", [["language", "uk"]], "Ukraine"),
    ("plate AA11 AAA", [["plate_format", "AA11 AAA"]], "United Kingdom"),
    ("postcode SW1A 1AA", [["postcode", "SW1A 1AA"]], "United Kingdom"),
    ("domain .uk + driving left",
     [["domain", ".uk"], ["driving_side", "left"]], "United Kingdom"),
]


class TestClueTables(unittest.TestCase):
    def test_twelve_fact_sets(self):
        """Acceptance: >= 10 of 12 fact sets put the right country in the top 3."""
        misses = []
        for label, facts, expected in CASES:
            result = clues_to_countries(facts)
            top = [row["country"] for row in result["ranking"][:3]]
            if expected not in top:
                misses.append((label, expected, top))
        passed = len(CASES) - len(misses)
        print(f"\nclue acceptance: {passed}/{len(CASES)}; misses: {misses}")
        self.assertGreaterEqual(passed, 10, misses)

    def test_no_coverage_and_matched_nothing(self):
        result = clues_to_countries([["plug", "type_g"], ["script", "klingon"]])
        self.assertIn("script=klingon", result["matched_nothing"])
        self.assertTrue(result["no_coverage"] or result["matched_nothing"])

    def test_scores_are_additive_not_a_filter(self):
        one = {row["country"]: row["score"] for row in
               clues_to_countries([["script", "hangul"]])["ranking"]}
        two = {row["country"]: row["score"] for row in
               clues_to_countries([["script", "hangul"],
                                   ["driving_side", "right"]])["ranking"]}
        self.assertIn("North Korea", two)  # nothing is filtered out
        self.assertGreater(two["South Korea"], one["South Korea"])  # a fact adds evidence
        self.assertIsNone(one.get("Andorra"))
        self.assertGreater(two["Andorra"], 0)  # the new fact's countries join, not replace

    def test_phone_fact_reports_area(self):
        countries._ensure_pylib()
        if importlib.util.find_spec("phonenumbers") is None:
            self.skipTest("phonenumbers is installed by setup.sh into .cache/pylib")
        result = clues_to_countries([["phone", "+51 82"]])
        self.assertEqual(result["facts"][0].get("area"), "Madre de Dios")

    # guidebook.json is not shipped (unclear rights): the search runs on a tiny stand-in
    GUIDEBOOK = [
        {"text": "Maltese licence plates carry a small country band on the left.",
         "countries": []},
        {"text": "In the southern hemisphere the sun is in the north at midday.",
         "countries": ["AU"]},
        {"text": "Bollards in this country have a red reflector.", "countries": ["FR"]},
    ]

    def _with_guidebook(self, rows, image_clue=()):
        """The tip tables as given (the locally built ones must not leak in)."""
        for name, value in (("guidebook.json", rows), ("image_clue.json", list(image_clue))):
            saved = countries._TABLES.get(name)
            countries._TABLES[name] = value
            self.addCleanup(lambda name=name, saved=saved:
                            countries._TABLES.__setitem__(name, saved) if saved is not None
                            else countries._TABLES.pop(name, None))

    def test_clue_search_fills_countries_from_text(self):
        self._with_guidebook(self.GUIDEBOOK)
        result = clue_search_many(["maltese licence plates"])
        self.assertTrue(result["results"])
        self.assertIn("MT", result["results"][0]["countries"])

    def test_clue_search(self):
        self._with_guidebook(self.GUIDEBOOK)
        result = clue_search_many(["northern hemisphere sun southern hemisphere"])
        self.assertGreater(result["count"], 0)
        self.assertLessEqual(len(result["results"]), 5)
        self.assertIn("AU", result["results"][0]["countries"])
        self.assertIn("never evidence", result["note"])

    def test_clue_search_ranks_countries_over_one_query_per_feature(self):
        self._with_guidebook(self.GUIDEBOOK + [
            {"text": "Yellow centre lines are common in this country.", "countries": ["FR"]},
            {"text": "Yellow centre lines and red soil.", "countries": ["AU", "BR"]}])
        result = clue_search_many(["red reflector bollards", "yellow centre lines"])
        ranking = result["countries"]
        self.assertEqual(ranking[0]["code"], "FR")  # both features name France
        self.assertEqual(ranking[0]["features"],
                         ["red reflector bollards", "yellow centre lines"])
        self.assertEqual([item["query"] for item in result["features"]],
                         ["red reflector bollards", "yellow centre lines"])
        # each feature's votes sum to 1: the totals equal the number of features
        self.assertAlmostEqual(sum(item["score"] for item in ranking), 2.0, places=2)
        single = clue_search_many(["yellow centre lines"])
        self.assertEqual(single["query"], "yellow centre lines")  # the old shape
        self.assertTrue(single["results"])

    def test_clue_search_takes_several_quoted_features_on_the_command_line(self):
        from geochallenge.cli import build_parser
        args = build_parser().parse_args(["clue-search", "yellow centre line", "red soil"])
        self.assertEqual(args.query, ["yellow centre line", "red soil"])

    def test_country_tips_lists_the_tips_that_single_out_a_country(self):
        self._with_guidebook(self.GUIDEBOOK + [
            {"text": "The UAE often has black and yellow curbs.", "countries": []},
            {"text": "Yellow lines: France, Spain, Italy, Portugal and Greece.",
             "countries": []}],
            image_clue=[{"text": "French bollards have a red reflector.", "countries": []}])
        result = countries.country_tips(["fr", "AE"])
        france, emirates = result["countries"]
        self.assertEqual(france["code"], "FR")
        self.assertIn("Bollards in this country have a red reflector.", france["tips"])
        self.assertIn("French bollards have a red reflector.", france["tips"])  # 2nd table
        self.assertNotIn("Yellow lines: France, Spain, Italy, Portugal and Greece.",
                         france["tips"])  # five countries: says little about one
        self.assertEqual(emirates["tips"], ["The UAE often has black and yellow curbs."])

    def test_kerb_finds_curb_and_short_names_count(self):
        self._with_guidebook([{"text": "The USA often has black and yellow curbs.",
                               "countries": []}])
        result = countries.clue_search_many(["black and yellow kerb"])
        self.assertEqual(result["countries"][0]["code"], "US")

    def test_clue_search_without_the_table_says_how_to_build_it(self):
        self._with_guidebook({})
        result = clue_search_many(["anything"])
        self.assertEqual(result["results"], [])
        self.assertIn("build_clue_tables.py guidebook", result["note"])


class TestHelp(unittest.TestCase):
    def test_it_names_every_kind_of_fact(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), self.assertRaises(SystemExit):
            build_parser().parse_args(["clues-to-countries", "--help"])
        for kind in countries.FACT_TABLES:
            self.assertIn(kind, printed.getvalue())


if __name__ == "__main__":
    unittest.main()
