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

    # --- the region behind the beginning of a postcode -------------------------------------

    REGIONS = {"DE|5|803": ["Glenmoor", 1.0], "FR|5|803": ["Oakford", 0.67],
               "IT|5|803": ["Kelmora", 0.9], "GB|W2": ["Lindenau", 1.0],
               "GB|CH65": ["Fortville", 0.8], "GB|CH6": ["Glenmoor", 0.9],
               "SE|5|114": ["Kelmora", 1.0], "FR|5|750": ["Oakford", 1.0],
               "DE|5|750": ["Glenmoor", 1.0]}

    def _with_regions(self, rows):
        saved = countries._TABLES.get("postcode_region.json")
        countries._TABLES["postcode_region.json"] = rows
        self.addCleanup(lambda: countries._TABLES.__setitem__("postcode_region.json", saved)
                        if saved is not None
                        else countries._TABLES.pop("postcode_region.json", None))

    def _fitting(self, value):
        return clues_to_countries([["postcode", value]])["facts"][0]["countries"]

    def test_a_postcode_alone_names_no_region_of_a_wide_tie(self):
        """It fits many countries and ranks them alike: five by alphabet would say nothing."""
        self._with_regions(self.REGIONS)
        result = clues_to_countries([["postcode", "80331"]])
        self.assertGreater(self._fitting("80331"), 5)
        self.assertEqual(result["postcode_regions"],
                         [{"postcode": "80331", "regions": [], "more": self._fitting("80331")}])

    def test_the_countries_on_top_get_their_region_and_no_other(self):
        self._with_regions(self.REGIONS)
        result = clues_to_countries([["postcode", "80331"], ["domain", ".fr"]])
        entry, = result["postcode_regions"]
        self.assertEqual(entry["regions"], [
            {"code": "FR", "country": "France", "region": "Oakford", "share": 0.67}])
        self.assertEqual(entry["more"], self._fitting("80331") - 1)
        self.assertIn("only if the country is right", result["postcode_regions_note"])
        self.assertIn("null", result["postcode_regions_note"])
        # a country that leads the ranking but does not write such codes gets no region
        result = clues_to_countries([["postcode", "W2 1JU"], ["domain", ".fr"], ["phone", "+33"]])
        self.assertEqual(result["ranking"][0]["code"], "FR")
        self.assertEqual([row["code"] for row in result["postcode_regions"][0]["regions"]], ["GB"])

    def test_a_tie_on_top_is_told_whole_or_not_at_all(self):
        """Up to five countries that share the top are all listed; more are none of them."""
        self._with_regions(self.REGIONS)
        fits, _matched = countries.country_set("postcode", "114 55")
        self.assertTrue(1 < len(fits) <= 5, fits)
        entry, = clues_to_countries([["postcode", "114 55"]])["postcode_regions"]
        self.assertEqual([row["code"] for row in entry["regions"]], sorted(fits))
        self.assertNotIn("more", entry)
        self.assertEqual([row["region"] for row in entry["regions"] if row["code"] == "SE"],
                         ["Kelmora"])
        entry, = clues_to_countries([["postcode", "114 55"], ["domain", ".se"]])["postcode_regions"]
        self.assertEqual([row["code"] for row in entry["regions"]], ["SE"])  # the tie is below
        self.assertEqual(entry["more"], len(fits) - 1)
        for most, shown in ((len(fits), len(fits)), (len(fits) - 1, 0)):
            with unittest.mock.patch.object(countries, "POSTCODE_REGIONS_MAX", most):
                entry, = clues_to_countries([["postcode", "114 55"]])["postcode_regions"]
            self.assertEqual(len(entry["regions"]), shown, most)
        self.assertEqual(countries.POSTCODE_REGIONS_MAX, 5)

    def test_a_tie_is_one_whatever_the_order_of_the_facts(self):
        """Sums of the same numbers in another order differ in the last bit: the scores are
        compared as the ranking shows them."""
        self._with_regions(self.REGIONS)
        facts = [["domain", ".fr"], ["driving_side", "right"], ["postcode", "75001"],
                 ["domain", ".de"]]
        for order in (facts, facts[::-1], [facts[3], facts[1], facts[2], facts[0]]):
            result = clues_to_countries(order)
            self.assertEqual([row["score"] for row in result["ranking"][:2]],
                             [result["ranking"][0]["score"]] * 2)
            self.assertEqual([row["code"] for row in result["postcode_regions"][0]["regions"]],
                             ["DE", "FR"], order)

    def test_a_country_a_little_behind_the_best_is_not_on_top(self):
        self._with_regions(self.REGIONS)
        result = clues_to_countries([["postcode", "114 55"], ["domain", ".se"],
                                     ["language", "cs"]])  # one country, then two
        scores = {row["code"]: row["score"] for row in result["ranking"]}
        self.assertLess(scores["SE"] - scores["CZ"], 1)
        entry, = result["postcode_regions"]
        self.assertEqual([(row["code"], row["region"]) for row in entry["regions"]],
                         [("SE", "Kelmora")])
        self.assertEqual(entry["more"], 3)

    def test_a_country_on_top_without_a_row_is_told_as_unknown(self):
        self._with_regions({"DE|5|803": ["Glenmoor", 1.0]})
        result = clues_to_countries([["postcode", "80331"], ["domain", ".fr"]])
        self.assertEqual(result["postcode_regions"][0]["regions"],
                         [{"code": "FR", "country": "France", "region": None, "share": None}])

    def test_each_postcode_is_looked_up_in_its_own_countries(self):
        self._with_regions(self.REGIONS)
        result = clues_to_countries([["postcode", "W2 1JU"], ["postcode", "80331"],
                                     ["domain", ".de"], ["postcode", "not a code"]])
        first, second = result["postcode_regions"]  # the one that fits no country: no entry
        self.assertEqual((first["postcode"], [row["code"] for row in first["regions"]]),
                         ("W2 1JU", ["GB"]))
        self.assertEqual((second["postcode"], [row["region"] for row in second["regions"]]),
                         ("80331", ["Glenmoor"]))
        self.assertNotIn("postcode_regions", clues_to_countries([["postcode", "not a code"]]))

    def test_the_regions_change_nothing_that_was_there(self):
        """Scores and ranking stay, and so does every character of the answer as it was:
        the brain of an automatic run sees only the beginning of an answer."""
        import json
        facts = [["postcode", "80331"], ["domain", ".fr"], ["postcode", "W2 1JU"],
                 ["postcode", "80335"], ["script", "latin"], ["colour", "red"]]
        self._with_regions({})
        before = clues_to_countries(facts)
        self.assertNotIn("postcode_regions", before)
        self._with_regions(self.REGIONS)
        after = clues_to_countries(facts)
        self.assertEqual(len(after["postcode_regions"]), 3)
        text = json.dumps(before, ensure_ascii=False)
        self.assertTrue(json.dumps(after, ensure_ascii=False).startswith(text[:-1]))
        self.assertEqual(list(after)[-2:], ["postcode_regions", "postcode_regions_note"])
        after.pop("postcode_regions"), after.pop("postcode_regions_note")
        self.assertEqual(after, before)

    def test_a_session_reads_the_answer_as_it_was_and_the_regions_after_it(self):
        """A session's view puts short fields in front of long ones once an answer is long:
        the regions never go in front, and never make an answer long that was not."""
        import json
        from geochallenge.agent import session
        self._with_regions(self.REGIONS)
        facts = [["postcode", "80331"], ["domain", ".fr"], ["postcode", "W2 1JU"],
                 ["script", "latin"], ["colour", "red"]]
        after = clues_to_countries(facts)
        before = {key: value for key, value in after.items()
                  if not key.startswith("postcode_regions")}
        size = len(json.dumps(before, ensure_ascii=False))
        for limit in (size + 60, size - 200):  # just short enough, then too long
            with unittest.mock.patch.object(session, "PRINT_CHARS", limit), \
                    unittest.mock.patch.object(session, "SHORT_FIELD_CHARS", 300):
                was, now = session._shown(before), session._shown(after)
            self.assertEqual(list(now)[:len(was)], list(was), limit)
            self.assertEqual(list(now)[len(was):],
                             ["postcode_regions", "postcode_regions_note"], limit)

    def test_a_code_is_cut_where_the_list_cuts_it(self):
        self._with_regions(self.REGIONS)
        key = countries.postcode_key
        for written in ("80331", "803 31", "803-31", " 80331 ", "\uff18\uff10\uff13\uff13\uff11",
                        "\u09ee\u09e6\u09e9\u09e9\u09e7"):  # full-width and Bengali digits
            self.assertEqual(key("DE", written), "5|803", written)
        self.assertEqual(key("DE", "8033"), "4|803")  # another length is another numbering
        # where only the first part of a code is listed, that part is the key
        for code, written, part in (("GB", "W2 1JU", "W2"), ("GB", "w21ju", "W2"),
                                    ("GB", "CH65 1AA", "CH65"), ("GB", "CH6 5AA", "CH6"),
                                    ("GB", "SW1A 1AA", "SW1A"), ("JE", "JE2 3AB", "6|JE2"),
                                    ("CA", "K1A 0B6", "K1A"), ("IE", "D02 AF30", "D02"),
                                    ("MT", "ATD 1234", "ATD"), ("NL", "1012 AB", "101")):
            self.assertEqual(key(code, written), part, written)
        self.assertEqual(countries.postcode_region("GB", "CH65 1AA"), ["Fortville", 0.8])
        self.assertEqual(countries.postcode_region("GB", "CH6 5AA"), ["Glenmoor", 0.9])
        self.assertEqual(key("LV", "LV-1001"), "4|100")  # what a country writes in front
        self.assertEqual(countries.POSTCODE_FRONT, {"LV": "LV"})  # the one front dropped
        self.assertEqual(key("DE", "LV1001"), "6|LV1")  # only where the country writes it
        # a longer written form of a listed code is that code: ZIP+4. A lettered Argentine
        # code is not its digits (the letter is the province), nor an old Armenian code a new
        for code, written, part in (("US", "80301-1234", "5|803"), ("PR", "00601 1234", "5|006"),
                                    ("AR", "A4123XAB", "8|A41"), ("AR", "4123XAB", "7|412"),
                                    ("AR", "4123", "4|412"), ("AM", "375010", "6|375"),
                                    ("DE", "803011234", "9|803"), ("US", "8030112", "7|803")):
            self.assertEqual(key(code, written), part, written)

    def test_a_table_of_odd_shapes_gives_no_region_and_no_crash(self):
        for odd in ([], None, "text", {"DE|5|803": "not a row"}, {"DE|5|803": ["Oakford"]},
                    {"DE|5|803": [7, 1.0]}, {"DE|5|803": ["", 1.0]},
                    {"DE|5|803": ["Oakford", True]}, {"DE|5|803": ["Oakford", float("nan")]},
                    {"DE|5|803": ["Oakford", -3]}, {"DE|5|803": ["Oakford", 1.5]},
                    {"DE|5|803": ["Oakford", 0.5]}):  # "most" is more than half
            self._with_regions(odd)
            self.assertIsNone(countries.postcode_region("DE", "80331"), odd)
            result = clues_to_countries([["postcode", "80331"], ["domain", ".de"]])
            for entry in result.get("postcode_regions") or []:  # an empty table tells nothing
                self.assertEqual(entry["regions"][0]["region"], None, odd)

    def test_the_shipped_table_of_regions(self):
        countries._TABLES.pop("postcode_region.json", None)
        self.addCleanup(countries._TABLES.pop, "postcode_region.json", None)
        shipped, formats = countries.table("postcode_region.json"), countries.table("postcode.json")
        self.assertGreater(len(shipped), 20000)
        lengths = {}
        for key, row in shipped.items():
            code, _, part = key.partition("|")
            self.assertIn(code, formats, key)  # a country without a format is never asked
            if code in countries.POSTCODE_FIRST_PART:
                self.assertRegex(part, r"^[0-9A-Z]{2,4}$", key)
            else:
                self.assertRegex(part, r"^\d{1,2}\|[0-9A-Z]{1,3}$", key)
                lengths.setdefault(code, set()).add(part.partition("|")[0])
            self.assertEqual(len(row), 2, key)  # a name and a share: no coordinates
            self.assertTrue(isinstance(row[0], str) and len(row[0].strip()) > 2, key)
            self.assertTrue(0.5 < row[1] <= 1, key)  # "most" is said of more than half
            self.assertNotRegex(key, r"^GB\|(GY|JE|IM)\d", key)  # no part of the country named
        for code, found in lengths.items():
            self.assertEqual(len(found), 1, code)  # one numbering a country

    def test_written_codes_find_the_shipped_rows(self):
        """Through the real formats and the real table, as a code read in a photo goes."""
        countries._TABLES.pop("postcode_region.json", None)
        self.addCleanup(countries._TABLES.pop, "postcode_region.json", None)
        shipped = countries.table("postcode_region.json")
        for code, written, key in (
                ("GB", "W2 1JU", "GB|W2"), ("GB", "M1 1AE", "GB|M1"),
                ("GB", "CH65 1AA", "GB|CH65"), ("LU", "1009", "LU|4|100"),
                ("AZ", "1000", "AZ|4|100"), ("DE", "80331", "DE|5|803"),
                ("CA", "K1A 0B6", "CA|K1A"), ("NL", "1012 AB", "NL|101"),
                ("JP", "154-0023", "JP|7|154"), ("PT", "2725-079", "PT|7|272"),
                ("SE", "114 55", "SE|5|114"), ("LV", "LV-1001", "LV|4|100"),
                ("US", "80301-1234", "US|5|803"), ("PR", "00901-1234", "PR|5|009")):
            fits, _matched = countries.country_set("postcode", written)
            self.assertIn(code, fits, written)
            self.assertIn(key, shipped, written)
            self.assertEqual(countries.postcode_region(code, written), shipped[key], written)
        # a code of another length than the listed ones of its country finds no row
        # nor does the code of a territory with a country code of its own, read as its
        # mother country's
        for code, written in (("CR", "2010"), ("AM", "370010"), ("PY", "1209"),
                              ("US", "96910"), ("US", "96960"), ("AR", "B8000ABC")):
            fits, _matched = countries.country_set("postcode", written)
            self.assertIn(code, fits, written)
            self.assertIsNone(countries.postcode_region(code, written), written)

    def test_a_table_is_read_as_utf8_whatever_the_locale(self):
        import os, subprocess, sys
        env = {**os.environ, "PYTHONUTF8": "0", "LC_ALL": "C", "LANG": "C",
               "PYTHONDONTWRITEBYTECODE": "1"}
        out = subprocess.run(
            [sys.executable, "-c", "from geochallenge.clues import countries; "
             "print(len(countries.table('postcode_region.json')))"],
            env=env, capture_output=True, text=True, timeout=60,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertGreater(int(out.stdout.strip() or 0), 20000, out.stderr[-300:])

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
