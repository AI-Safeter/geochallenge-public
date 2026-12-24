import contextlib
import importlib.util
import io
import unittest
import unittest.mock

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

    # --- the region behind the first characters of a postcode -------------------------------

    REGIONS = {"DE|803": ["Glenmoor", 1.0], "FR|803": ["Oakford", 0.67],
               "IT|803": ["Kelmora", 0.9], "DE|1AB": ["Lindenau", 1.0]}

    def _with_regions(self, rows):
        saved = countries._TABLES.get("postcode_region.json")
        countries._TABLES["postcode_region.json"] = rows
        self.addCleanup(lambda: countries._TABLES.__setitem__("postcode_region.json", saved)
                        if saved is not None
                        else countries._TABLES.pop("postcode_region.json", None))

    def test_a_postcode_names_the_region_of_its_first_three_characters(self):
        self._with_regions(self.REGIONS)
        fact, = clues_to_countries([["postcode", "80331"]])["facts"]
        self.assertEqual(fact["regions"], [  # in the order of the ranking, here by code
            {"code": "DE", "region": "Glenmoor", "share": 1.0},
            {"code": "FR", "region": "Oakford", "share": 0.67},
            {"code": "IT", "region": "Kelmora", "share": 0.9}])
        self.assertIn("only if the country is right", fact["regions_note"])
        self.assertIn('geocode-name "REGION, COUNTRY"', fact["regions_note"])
        self.assertEqual(list(fact)[-2:], ["regions", "regions_note"])

    def test_the_regions_follow_the_ranking_and_are_few(self):
        self._with_regions(self.REGIONS)
        result = clues_to_countries([["postcode", "80331"], ["domain", ".fr"]])
        fact = next(row for row in result["facts"] if row["fact"].startswith("postcode"))
        self.assertEqual([row["code"] for row in fact["regions"]], ["FR", "DE", "IT"])
        with unittest.mock.patch.object(countries, "POSTCODE_REGIONS_MAX", 2):
            fact, = clues_to_countries([["postcode", "80331"]])["facts"]
        self.assertEqual([row["code"] for row in fact["regions"]], ["DE", "FR"])

    def test_the_regions_move_no_country(self):
        """The region says where in a country, never which country: scores stay."""
        facts = [["postcode", "80331"], ["domain", ".fr"], ["postcode", "1AB 2CD"]]
        self._with_regions({})
        before = clues_to_countries(facts)
        self.assertFalse(any("regions" in row for row in before["facts"]))
        self._with_regions(self.REGIONS)
        after = clues_to_countries(facts)
        self.assertTrue(any("regions" in row for row in after["facts"]))
        for row in after["facts"]:
            row.pop("regions", None), row.pop("regions_note", None)
        self.assertEqual(after, before)
        alone = clues_to_countries([["postcode", "80331"]])  # one fact: every country it fits
        self.assertEqual(len({row["score"] for row in alone["ranking"]}), 1)  # scores alike

    def test_a_postcode_as_written_and_one_the_table_does_not_know(self):
        self._with_regions(self.REGIONS)
        for written in ("80331", "803 31", "803-31", " 80331 "):
            self.assertEqual(countries.postcode_regions(written, ["DE"]),
                             [{"code": "DE", "region": "Glenmoor", "share": 1.0}], written)
        self.assertEqual(countries.postcode_regions("1ab 2cd", ["DE", "FR"]),
                         [{"code": "DE", "region": "Lindenau", "share": 1.0}])
        for written, codes in (("99999", ["DE"]), ("80331", ["AT"]), ("80", ["DE"]), ("", ["DE"]),
                               ("80331", [])):
            self.assertEqual(countries.postcode_regions(written, codes), [], written)
        self._with_regions({"DE|803": "not a row", "FR|803": ["Oakford"], "IT|803": [7, 1.0]})
        self.assertEqual(countries.postcode_regions("80331", ["DE", "FR", "IT"]), [])
        fact, = clues_to_countries([["postcode", "99999"]])["facts"]
        self.assertNotIn("regions", fact)

    def test_the_shipped_table_of_regions(self):
        countries._TABLES.pop("postcode_region.json", None)
        shipped = countries.table("postcode_region.json")
        self.assertGreater(len(shipped), 20000)
        for key, row in shipped.items():
            code, _, prefix = key.partition("|")
            self.assertRegex(code, r"^[A-Z]{2}$", key)
            self.assertRegex(prefix, r"^[0-9A-Z]{1,3}$", key)
            self.assertEqual(len(row), 2, key)  # a name and a share: no coordinates
            self.assertTrue(isinstance(row[0], str) and row[0].strip(), key)
            self.assertTrue(0 < row[1] <= 1, key)
        self.assertEqual(countries.postcode_regions("80331", ["DE"])[0]["code"], "DE")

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
