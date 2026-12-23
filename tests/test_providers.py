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
        from geochallenge.clues.plate import FORMATS, match   # the Mercosur format
        for text in ("AB 123 CD", "ZZZZ"):
            told = match(text)["covers"]
            for known in FORMATS:
                self.assertIn(known["country"], told)
        self.assertEqual([row["code"] for row in match("AB 123 CD")["candidates"]], ["AR"])

    def test_plate_and_word_hint_say_no_coverage(self):
        from geochallenge.clues.plate import match
        from geochallenge.clues.vocab import hint
        self.assertEqual(match("ZZZZ")["note"], "no coverage for this region")
        self.assertEqual(hint("nothing matching")["note"], "no coverage for this region")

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


if __name__ == "__main__":
    unittest.main()
