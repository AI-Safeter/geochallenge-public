import re
import unittest

from geochallenge.providers.commons import _clean
from geochallenge.providers.overpass import _filter


class TestProviders(unittest.TestCase):
    def test_overpass_filter(self):
        self.assertEqual(_filter("amenity=parking"), 'nwr["amenity"="parking"]')
        self.assertEqual(_filter("shop"), 'nwr["shop"]')
        self.assertEqual(_filter("name~Lidl"), 'nwr["name"~"Lidl"]')
        self.assertEqual(_filter("amenity=~parking"), 'nwr["amenity"~"parking"]')

    def test_commons_clean(self):
        self.assertEqual(_clean("<b>Lidl</b> in   Delft"), "Lidl in Delft")
        self.assertIsNone(_clean(None))


class TestTextOutput(unittest.TestCase):
    def test_emit_is_compact_by_default(self):
        import contextlib
        import io
        from geochallenge import util
        buffer = io.StringIO()
        old = util.PRETTY
        util.PRETTY = False
        try:
            with contextlib.redirect_stdout(buffer):
                util.emit({"a": [1, 2], "b": "x"})
        finally:
            util.PRETTY = old
        self.assertEqual(buffer.getvalue().strip(), '{"a":[1,2],"b":"x"}')

    def test_a_plate_answer_says_which_countries_it_knows(self):  # an Italian plate fits
        from geochallenge.clues.plate import FORMATS, match
        for text in ("AB 123 CD", "ZZZZ"):
            told = match(text)["covers"]
            for known in FORMATS:
                self.assertIn(known["country"], told)
        self.assertEqual([row["code"] for row in match("AB 123 CD")["candidates"]], ["AR"])

    def test_a_plate_answer_tells_its_two_tables_apart(self):
        """"no coverage" stood beside a ranking that named the right country."""
        from geochallenge import cli
        args = cli.build_parser().parse_args(["plate", "AB12 CDE"])
        told = cli.cmd_plate(args)[0]
        self.assertEqual((told["candidates"], told["clue_ranking"][0]["country"]),
                         ([], "United Kingdom"))
        self.assertIn("`candidates`: only Colombia", told["covers"])
        self.assertEqual(told["note"], "none of the formats behind `candidates` fits")

    def test_a_plate_answer_names_the_countries_that_its_ranking_can_name(self):
        """Its table holds a line of prose for most countries, where a format should stand."""
        from geochallenge import cli
        from geochallenge.clues import countries
        from geochallenge.clues.plate import FORMATS

        def plate(text):
            return cli.cmd_plate(cli.build_parser().parse_args(["plate", text]))[0]
        found = set()
        for entry in countries.table("plate.json").values():
            for text in re.split("[,&/]", entry.get("serial_format") or ""):
                if re.fullmatch(r"[A-Z0-9 -]*\d[A-Z0-9 -]*", text.strip()):
                    found |= {row["country"] for row in plate(text.strip())["clue_ranking"]}
        ranking = plate("x")["covers"].split("`clue_ranking`: ")[1]
        self.assertEqual({name for name in countries.country_names()
                          if re.search(rf"\b{re.escape(name)}\b", ranking)}, found)
        six = found - {known["country"] for known in FORMATS}  # as the help and README.md say
        self.assertEqual(len(six), 6)
        for text in ("12-ABC-3", "ABC-12-D", "1-AB-234"):
            self.assertEqual([row["country"] for row in plate(text)["clue_ranking"]],
                             ["Netherlands"], text)

    def test_word_hint_says_that_it_knows_no_such_word(self):  # beside a ranking of its own
        from geochallenge.clues.vocab import hint
        self.assertIn("none of its Spanish words", hint("nothing matching")["note"])

    def test_commons_helpers(self):
        from geochallenge.providers.commons import _series_key, _short
        self.assertEqual(_series_key("Testfield Tower 2.jpg"), "testfield tower")
        self.assertTrue(_short("x" * 100).endswith("..."))

    def test_shared_bearing(self):  # commons, overpass, wikipedia, refphotos round it to 0.1
        from geochallenge.util import bearing_deg
        self.assertEqual(round(bearing_deg(0, 0, 0, 1), 1), 90.0)
        self.assertEqual(round(bearing_deg(0, 0, 1, 0), 1), 0.0)
        self.assertEqual(bearing_deg(0, 0, 1, -1e-17), 0.0)  # [0, 360): never 360.0


class TestCli(unittest.TestCase):
    def test_parser_roundtrip(self):
        from geochallenge.cli import build_parser
        args = build_parser().parse_args(
            ["shadow", "--date", "2024-06-21", "--time", "14:00", "--bearing", "0", "--ratio", "1"])
        self.assertEqual(args.command, "shadow")
        self.assertTrue(build_parser().parse_args(["--json", "exif", "a.jpg"]).json)
        self.assertTrue(build_parser().parse_args(["exif", "a.jpg", "--json"]).json)
        self.assertFalse(build_parser().parse_args(["exif", "a.jpg"]).json)

    def test_the_help_of_a_command_says_what_it_does(self):  # not only how to write it
        import argparse
        from geochallenge.cli import build_parser
        commands = next(action for action in build_parser()._actions
                        if isinstance(action, argparse._SubParsersAction))
        for listed in commands._choices_actions:
            told = " ".join(commands.choices[listed.dest].format_help().split())
            self.assertIn(" ".join(listed.help.split()), told, listed.dest)


if __name__ == "__main__":
    unittest.main()
