import argparse
import importlib.util
import io
import json
import os
import random
import struct
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

from PIL import Image, ImageDraw, PngImagePlugin

from geochallenge import cli
from geochallenge.agent.region import rows_from
from geochallenge.clues import exif
from geochallenge.clues import plate as plate_module
from geochallenge.clues.plate import german_districts, match, region_table
from geochallenge.clues.vocab import hint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# a made-up table: F and FO start alike, F has two districts of one name, KÜ has an umlaut
REGIONS = {"DE": {
    "F": [["Fortville", "90001", "Kreisfreie Stadt"], ["Fortville", "90002", "Landkreis"]],
    "FO": [["Oakford", "90003", "Landkreis"]],
    "GLE": [["Glenmoor", "90004", "Landkreis"], ["Lindenau", "90005", "Kreis"]],
    "KÜ": [["Kelmora", "90006", "Kreis"]]}}
FORTVILLE = [{"name": "Fortville", "ars": "90001", "kind": "Kreisfreie Stadt"},
             {"name": "Fortville", "ars": "90002", "kind": "Landkreis"}]
OAKFORD = [{"name": "Oakford", "ars": "90003", "kind": "Landkreis"}]

def _before(text):
    """What `plate` answers without any district table: the answer of before."""
    with mock.patch.object(plate_module, "region_table", return_value={}):
        return _plate(text)


def _plate(text):
    return cli.cmd_plate(cli.build_parser().parse_args(["plate", text]))[0]


class TestPlate(unittest.TestCase):
    def test_three_letters_three_digits(self):
        codes = [candidate["code"] for candidate in match("BSK-261")["candidates"]]
        self.assertIn("CO", codes)
        self.assertIn("PE", codes)
        self.assertNotIn("AR", codes)
        self.assertNotIn("BR", codes)

    def test_mercosur_argentina(self):
        codes = [candidate["code"] for candidate in match("AB 123 CD")["candidates"]]
        self.assertIn("AR", codes)

    def test_bolivia_digits_first(self):
        codes = [candidate["code"] for candidate in match("261 BSK")["candidates"]]
        self.assertIn("BO", codes)

    def test_peru_two_letters_four_digits(self):
        codes = [candidate["code"] for candidate in match("AB 1234")["candidates"]]
        self.assertIn("PE", codes)


class TestGermanDistricts(unittest.TestCase):
    def codes(self, text):
        found = german_districts(text, REGIONS["DE"])
        return found and [found["code"]]

    def test_the_letters_before_the_first_gap_name_the_districts(self):
        found = german_districts("F AB 1234", REGIONS["DE"])
        self.assertEqual((found["code"], found["districts"]), ("F", FORTVILLE))
        self.assertEqual(list(found), ["note", "code", "districts"])
        found = german_districts("FO-A 1", REGIONS["DE"])
        self.assertEqual((found["code"], found["districts"]), ("FO", OAKFORD))
        self.assertIn("registered, not where the photo was taken", found["note"])
        self.assertIn('geocode-name "NAME, Germany"', found["note"])

    def test_a_dash_an_umlaut_small_letters_and_the_e_or_h_at_the_end(self):
        for text, code in (("F-AB 1234", "F"), ("FO-A 1", "FO"), ("fo a 12", "FO"),
                           ("KÜ-A 12", "KÜ"), ("kü a 12", "KÜ"), ("GLE X 123", "GLE"),
                           ("F AB 123E", "F"), ("F AB 123 H", "F"), ("F-AB1234", "F"),
                           (" F  AB 1234 ", "F"),
                           ("KU\u0308-A 12", "KÜ"), ("ku\u0308 a 12", "KÜ")):  # U + two dots
            self.assertEqual(self.codes(text), [code], text)
        self.assertIsNone(self.codes("F AB 12\u0663"))  # a digit of another script

    def test_only_a_german_shape_with_a_code_of_the_table(self):
        for text in ("BSK-261", "AB 123 CD", "261 BSK", "AB12 CDE", "ZZZZ", "", "F", "F AB",
                     "F 1234",            # no letters after the code
                     "F ABC 123",         # three letters after the code
                     "F AB 12345",        # five digits
                     "F AB 0123",         # a number never starts with 0
                     "GLE AB 1234",       # nine characters, a plate has at most eight
                     "GLE AB 123E",
                     "FOB-1234", "FOB 1234",  # no German plate is written like this
                     "F AB 1234 X", "X F AB 1234",
                     "ZZ AB 123", "ZZAB123",  # not a code of the table
                     # no gap or dash after the code: nothing says where the code ends, and
                     # plates of many countries are letters and digits in a row
                     "FAB1234", "FOB1234", "FOB123", "FOBX123", "FO1234", "GLEA12", "KÜA12E"):
            self.assertIsNone(german_districts(text, REGIONS["DE"]), text)
        self.assertIsNone(german_districts("F AB 1234", {}))


class TestPlateDistricts(unittest.TestCase):
    """`districts` is the only thing a German plate adds: the rest is what it was."""

    def setUp(self):
        patcher = mock.patch.object(plate_module, "region_table", return_value=REGIONS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_german_plate_adds_districts_and_changes_nothing_else(self):
        for text, code in (("F AB 1234", "F"), ("KÜ-A 12", "KÜ")):
            told, before = _plate(text), _before(text)
            self.assertEqual(told["districts"]["code"], code, text)
            without = {key: value for key, value in told.items() if key != "districts"}
            self.assertEqual(without, before, text)
            # a brain is shown the start of the answer: that start is the old answer, whole
            self.assertTrue(json.dumps(told, ensure_ascii=False).startswith(
                json.dumps(before, ensure_ascii=False)[:-1] + ', "districts": {"note": '), text)
            self.assertEqual(rows_from("plate", told), rows_from("plate", before), text)
        self.assertTrue(rows_from("plate", _plate("F AB 1234")))  # the rows are compared

    def test_a_plate_of_no_german_shape_is_answered_as_before(self):
        """Also one written without a gap, whose first letters are a code of the table: the
        automatic run sends the plates of every country here."""
        for text in ("FOB1234", "FOB123", "FAB12", "KÜA12E", "BSK-261", "261 BSK", "ZZZZ",
                     "AB12 CDE"):
            told, before = _plate(text), _before(text)
            self.assertEqual(told, before, text)
            self.assertEqual(list(told), list(before), text)
            self.assertEqual(rows_from("plate", told), rows_from("plate", before), text)

    def test_a_german_shape_without_a_known_code_is_answered_as_before(self):
        self.assertEqual(_plate("ZZ AB 123"), _before("ZZ AB 123"))
        self.assertNotIn("districts", match("F AB 1234", regions={}))


class TestPlateRegionFile(unittest.TestCase):
    """The shipped snapshot of the official German table."""

    def test_its_shape(self):
        codes = region_table()["DE"]
        self.assertGreaterEqual(len(codes), 700)
        self.assertEqual(list(codes), sorted(codes))
        for code, rows in codes.items():
            self.assertRegex(code, r"^[A-ZÄÖÜ]{1,3}$")
            self.assertTrue(rows, code)
            for row in rows:
                self.assertEqual([type(value) for value in row], [str, str, str], code)
                self.assertRegex(row[1], r"^\d{5}(\d{7})?$")   # the district key, no point
            self.assertEqual(len({(row[0], row[2]) for row in rows}), len(rows), code)

    def test_one_code_a_line(self):
        with open(os.path.join(ROOT, "data", "clues", "plate_region.json"),
                  encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(len(lines), len(region_table()["DE"]) + 2)

    def test_a_code_of_several_districts_returns_them_all(self):
        codes = region_table()["DE"]
        shared = next(code for code, rows in codes.items() if len(rows) > 1)
        found = german_districts(f"{shared} A 1", codes)
        self.assertEqual(found["code"], shared)
        self.assertGreater(len(found["districts"]), 1)
        self.assertEqual(len(_plate(f"{shared} A 1")["districts"]["districts"]),
                         len(codes[shared]))

    def test_no_code_of_it_is_read_out_of_a_text_without_a_gap(self):
        for code in region_table()["DE"]:
            for text in (f"{code}A1", f"{code}AB123", f"{code}A 123", f"{code}-123"):
                self.assertNotIn("districts", match(text), text)


class TestPostcodeRegionBuilder(unittest.TestCase):
    """tools/build_clue_tables.py reads the postcode file of GeoNames; here a made-up one."""

    @classmethod
    def setUpClass(cls):
        TestPlateRegionBuilder.setUpClass.__func__(cls)

    def archive(self, rows, name="allCountries.txt", how=zipfile.ZIP_STORED, text="utf-8"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", how) as made:
            made.writestr(name, "".join("\t".join(row) + "\n" for row in rows).encode(text))
        return buffer.getvalue()

    @staticmethod
    def row(country, code, region, unit="", place=None):
        return [country, code, place or f"a place of {country}", region, unit, "", "", "", "",
                "1.5", "2.5", "4"]

    FORMATS = {"DE": r"\d{5}", "FR": r"\d{5}", "LV": r"LV-\d{4}", "LU": r"\d{4}",
               "AZ": r"\d{4}", "HT": r"\d{4}", "MD": r"\d{4}",
               "CR": r"\d{4,5}", "GB": r"[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}",
               "NL": r"\d{4} ?[A-Z]{2}", "CA": r"[A-Z]\d[A-Z] ?\d[A-Z]\d",
               "IN": r"\d{6}", "MT": r"[A-Z]{3} ?\d{2,4}", "XX": "((",
               "US": r"(\d{5})(?:[ \-](\d{4}))?"}

    def table(self, rows, **more):
        more.setdefault("least", 1), more.setdefault("least_countries", 1)
        return self.tool.postcode_region_table(self.archive(rows), self.FORMATS, **more)

    def test_the_region_of_most_codes_of_each_beginning_and_no_point(self):
        row = self.row
        table = self.table([
            row("DE", "80331", "Glenmoor", "G"), row("DE", "80335", "Glenmoor", "G"),
            row("DE", "80399", "Oakford", "O"),
            row("DE", "80336", "Glenmoor", "G")[:4],  # a line that ends with the region
            row("LV", "LV-1001", "Kelmora", "K"), row("LU", "L-1001", "Kelmora", "K"),
            # what only the list writes in front of a code
            row("AZ", "AZ 1001", "Kelmora"), row("HT", "HT6110", "Kelmora"),
            row("MD", "MD-2012", "Kelmora"), row("DE", "DE-90402", "Kelmora"),
            row("ZZ", "80331", "Glenmoor", "G"),  # a country without a format: never asked
            row("XX", "80331", "Glenmoor", "G"),  # a format that is no pattern
            ["a broken line"]])
        self.assertEqual(table, {"AZ|4|100": ["Kelmora", 1.0], "DE|5|803": ["Glenmoor", 0.75],
                                 "HT|4|611": ["Kelmora", 1.0], "LU|4|100": ["Kelmora", 1.0],
                                 "LV|4|100": ["Kelmora", 1.0], "MD|4|201": ["Kelmora", 1.0]})
        self.assertEqual(list(table), sorted(table))

    def test_only_codes_the_country_s_own_format_reads_make_rows(self):
        row = self.row
        table = self.table([
            row("DE", "803311", "Glenmoor"),  # six digits: another numbering
            row("FR", "80331 CEDEX 01", "Oakford"),  # no code a person writes
            row("CR", "20101", "Kelmora"), row("CR", "20102", "Kelmora")])
        self.assertEqual(table, {"CR|5|201": ["Kelmora", 1.0]})
        from geochallenge.clues import countries
        self.assertEqual(countries.postcode_key("CR", "2010"), "4|201")  # finds no such row

    def test_codes_are_counted_not_places_and_a_region_by_its_name(self):
        row = self.row
        table = self.table([  # one code with five villages against three codes
            *[row("DE", "80331", "Glenmoor", "G", f"village {n}") for n in range(5)],
            row("DE", "80332", "Oakford", "O"), row("DE", "80333", "Oakford", "O"),
            row("DE", "80334", "Oakford", "O"),
            # one unit code used for two regions: the name of the rows themselves counts
            row("FR", "25001", "Kelmora", "22"), row("FR", "25002", "Kelmora", "22"),
            row("FR", "23001", "Fortville", "22"), row("FR", "23002", "Fortville", "22"),
            row("FR", "23003", "Fortville", "22"),
            # a region under its unit code and under no code is one region
            row("FR", "19001", "Lindenau", "27"), row("FR", "19002", "Lindenau", "27"),
            row("FR", "19003", "Lindenau", "")])
        self.assertEqual(table, {"DE|5|803": ["Oakford", 0.75], "FR|5|190": ["Lindenau", 1.0],
                                 "FR|5|230": ["Fortville", 1.0], "FR|5|250": ["Kelmora", 1.0]})

    def test_a_place_whose_unit_code_is_not_that_of_its_region_lies_in_none(self):
        row = self.row  # a part of a region that became one of its own: old name, new code
        table = self.table([
            *[row("FR", f"1900{n}", "Lindenau", "27") for n in range(1, 5)],
            row("FR", "19005", "Lindenau", "M"),
            row("FR", "31001", "Lindenau", "M"), row("FR", "31002", "Lindenau", "M"),
            # the code a name mostly has is that of its own country
            row("DE", "57501", "Lindenau", "M"), row("DE", "57502", "Lindenau", "M"),
            # two codes as often as each other: neither is that of the region
            row("FR", "41001", "Oakford", "A"), row("FR", "42001", "Oakford", "B")])
        self.assertEqual(table, {"FR|5|190": ["Lindenau", 0.8], "DE|5|575": ["Lindenau", 1.0]})

    def test_the_share_is_of_all_the_codes_that_begin_so(self):
        row = self.row
        table = self.table([
            # a code lying in two regions counts for each by the part of its places there:
            # 1/2 + 1 + 1 + 1/3 + 1 of 5 codes
            row("DE", "41401", "Glenmoor"), row("DE", "41401", "Oakford"),
            row("DE", "41402", "Glenmoor"), row("DE", "41403", "Glenmoor"),
            row("DE", "41404", "Oakford", place="a"), row("DE", "41404", "Oakford", place="b"),
            row("DE", "41404", "Glenmoor"), row("DE", "41405", "Glenmoor"),
            row("DE", "51501", "Glenmoor"), row("DE", "51501", "Oakford"),  # alone: no row
            row("DE", "61601", "Oakford"), row("DE", "61601", "Glenmoor"),
            row("DE", "61602", "Glenmoor"), row("DE", "61602", "Oakford"),
            # the largest of three regions of one code holds half of its places: no row
            row("DE", "52501", "Glenmoor", place="a"), row("DE", "52501", "Glenmoor", place="b"),
            row("DE", "52501", "Oakford"), row("DE", "52501", "Kelmora"),
            row("DE", "53501", "Glenmoor", place="a"), row("DE", "53501", "Glenmoor", place="b"),
            row("DE", "53501", "Glenmoor", place="c"), row("DE", "53501", "Oakford"),
            # places without a region are places of the code too
            row("DE", "54501", "Glenmoor"), *[row("DE", "54501", "", place=p) for p in "abc"],
            row("DE", "55501", ""), *[row("DE", "55501", "Glenmoor", place=p) for p in "abc"],
            # nine codes with 4 of 9 places there and one whole code are 5 of 10, to the dot
            *[row("DE", f"5600{n}", "Glenmoor", place=p) for n in range(1, 10) for p in "abcd"],
            *[row("DE", f"5600{n}", "Oakford", place=p) for n in range(1, 10) for p in "efghi"],
            row("DE", "56010", "Glenmoor"),
            # a line cut off after the place, or after the code, is a place without a region
            row("DE", "57501", "Glenmoor"), row("DE", "57502", "")[:3],
            row("DE", "57503", "")[:2], row("DE", "57504", "Glenmoor"),
            # codes without a region count too: 2 of 5 is no majority, 3 of 5 is one
            row("DE", "81101", "Kelmora"), row("DE", "81102", "Kelmora"),
            row("DE", "81103", ""), row("DE", "81104", ""), row("DE", "81105", ""),
            row("DE", "82101", "Kelmora"), row("DE", "82102", "Kelmora"),
            row("DE", "82103", "Kelmora"), row("DE", "82104", ""), row("DE", "82105", ""),
            row("DE", "80331", "Glenmoor"), row("DE", "80332", "Oakford"),  # 1 : 1
            row("DE", "90331", "De")])  # the country's code as a name
        self.assertEqual(table, {"DE|5|414": ["Glenmoor", 0.76], "DE|5|535": ["Glenmoor", 0.75],
                                 "DE|5|555": ["Glenmoor", 0.75], "DE|5|821": ["Kelmora", 0.6]})
        many = self.table([*[row("DE", f"70{n:03d}", "Glenmoor") for n in range(1, 100)],
                           *[row("DE", f"70{n:03d}", "Glenmoor", place="b") for n in range(1, 100)],
                           row("DE", "70000", "Oakford")])
        self.assertEqual(many, {"DE|5|700": ["Glenmoor", 0.99]})  # 99 of 100 is not told as all
        close = self.table([*[row("IN", f"700{n:03d}", "Glenmoor") for n in range(101)],
                            *[row("IN", f"700{n:03d}", "Oakford") for n in range(101, 200)]])
        self.assertEqual(close, {"IN|6|700": ["Glenmoor", 0.51]})  # 101 of 200, not "0.5"
        cut = self.table([*[row("IN", f"701{n:03d}", "Glenmoor") for n in range(57)],
                          *[row("IN", f"701{n:03d}", "Oakford") for n in range(57, 100)]])
        self.assertEqual(cut, {"IN|6|701": ["Glenmoor", 0.57]})  # 57 of 100 is 0.57, not 0.56

    def test_where_only_the_first_part_is_listed_it_is_the_key(self):
        row = self.row
        table = self.table([row("GB", "CH6", "Glenmoor"), row("GB", "CH65", "Oakford"),
                            row("GB", "W2", "Lindenau"), row("NL", "1012", "Kelmora"),
                            row("NL", "1013", "Kelmora"), row("CA", "K1A", "Fortville"),
                            row("CA", "T3T 0A1", "Lindenau"),  # one listed in full
                            row("CA", "T3T0A", "Oakford"),  # neither a part nor a code
                            row("CA", "T3T0B", "Oakford"),
                            row("CA", "K1", "Oakford"),  # shorter than the part of a code
                            # islands with country codes of their own, filed under GB too
                            row("GB", "gy2", "Glenmoor"), row("GB", "JE3", "Glenmoor"),
                            row("GB", "IM9", "Glenmoor"),
                            row("MT", "IMS", "Kelmora"),  # only GB has such islands
                            # and the islands the list files under US as a state "MH"
                            row("US", "96960", "Kelmora", "MH"),
                            row("US", "96970", "Kelmora", "MH"),
                            row("DE", "96960", "Kelmora", "MH")])  # a unit code like any other
        self.assertEqual(table, {"CA|K1A": ["Fortville", 1.0], "CA|T3T": ["Lindenau", 1.0],
                                 "DE|5|969": ["Kelmora", 1.0], "GB|CH6": ["Glenmoor", 1.0],
                                 "GB|CH65": ["Oakford", 1.0], "GB|W2": ["Lindenau", 1.0],
                                 "MT|IMS": ["Kelmora", 1.0], "NL|101": ["Kelmora", 1.0]})

    def test_a_written_code_finds_the_row_of_its_listed_form(self):
        from geochallenge.clues import countries
        for code, written, listed in (
                ("DE", "803 31", "80331"), ("LV", "LV-1001", "LV-1001"), ("LU", "1009", "L-1009"),
                ("GB", "W2 1JU", "W2"), ("GB", "ch65 1aa", "CH65"), ("NL", "1012 AB", "1012"),
                ("CA", "K1A 0B6", "K1A"), ("CR", "20101", "20101"),
                ("DE", "\uff18\uff10\uff13\uff13\uff11", "80331")):
            table = self.table([self.row(code, listed, "Glenmoor")])
            self.assertEqual(list(table), [f"{code}|{countries.postcode_key(code, written)}"],
                             (code, written))
        for code, written in (("DE", "803 31"), ("LV", "LV-1001"), ("GB", "W2 1JU"),
                              ("NL", "1012 AB"), ("AR", "C1425ABC"), ("DE", ""), ("IT", "12"),
                              ("US", "80301-1234"), ("AM", "370010"), ("AR", "4123"),
                              ("AR", "A4123"), ("PR", "00601 1234"), ("MH", "96960-1234"),
                              ("DE", "\u09ee\u09e6\u09e9\u09e9\u09e7"), ("LU", "L-1009")):
            self.assertEqual(self.tool.postcode_key(code, written),
                             countries.postcode_key(code, written), (code, written))
        self.assertEqual(self.tool.POSTCODE_FRONT, countries.POSTCODE_FRONT)
        self.assertEqual(self.tool.POSTCODE_FIRST_PART, countries.POSTCODE_FIRST_PART)
        self.assertEqual(self.tool.POSTCODE_LISTED, countries.POSTCODE_LISTED)

    def test_one_beginning_a_line_that_json_reads_back(self):
        table = self.table([self.row("DE", "80331", "Glenmoor"),
                            self.row("FR", "80331", "Oakford")])
        text = self.tool.postcode_region_text(table)
        self.assertEqual(json.loads(text), table)
        self.assertEqual(text.splitlines()[1], '"DE|5|803": ["Glenmoor", 1.0],')
        self.assertEqual(len(text.splitlines()), 4)

    def test_what_is_not_the_whole_file_is_refused(self):
        rows = [self.row("DE", "80331", "Glenmoor")]
        good, small = self.archive(rows), {"least": 1, "least_countries": 1}
        packed = self.archive(rows * 400, how=zipfile.ZIP_DEFLATED)
        self.assertEqual(self.tool.postcode_region_table(packed, self.FORMATS, **small),
                         {"DE|5|803": ["Glenmoor", 1.0]})
        cut, flipped = packed[:len(packed) * 2 // 3], bytearray(packed)
        flipped[60] ^= 0xFF  # inside the packed text
        latin = self.archive([self.row("DE", "80331", "Glenm\u00f6r")], text="latin-1")
        method, locked = bytearray(good), bytearray(good)
        central = good.index(b"PK\x01\x02")
        method[8], method[central + 10] = 99, 99  # a way of packing no reader knows
        locked[central + 8] |= 1  # marked as locked with a password
        for raw in (b"<html>not found</html>", self.archive(rows, name="other.txt"),
                    good[:len(good) // 2], cut, bytes(flipped), latin, bytes(method),
                    bytes(locked), self.archive(rows, how=zipfile.ZIP_BZIP2),
                    self.archive(rows, how=zipfile.ZIP_LZMA)):
            with self.assertRaises(ValueError):
                self.tool.postcode_region_table(raw, self.FORMATS, **small)
        for more in ({"least": 2, "least_countries": 1}, {"least": 1, "least_countries": 2}, {}):
            with self.assertRaises(ValueError):  # too few beginnings or countries
                self.tool.postcode_region_table(good, self.FORMATS, **more)
        import inspect
        defaults = inspect.signature(self.tool.postcode_region_table).parameters
        self.assertEqual((defaults["least"].default, defaults["least_countries"].default),
                         (28000, 78))  # the list of 2026: 29,644 keys, 79 countries
        marked = b"\xef\xbb\xbf" + ("\t".join(rows[0]) + "\n").encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as made:
            made.writestr("allCountries.txt", marked)
        self.assertEqual(self.tool.postcode_region_table(buffer.getvalue(), self.FORMATS, **small),
                         {"DE|5|803": ["Glenmoor", 1.0]})  # a byte order mark loses no line
        twice = io.BytesIO()
        with zipfile.ZipFile(twice, "w") as made:
            for folder in ("a", "b"):
                made.writestr(f"{folder}/allCountries.txt", "\t".join(rows[0]) + "\n")
        with self.assertRaises(ValueError):
            self.tool.postcode_region_table(twice.getvalue(), self.FORMATS, **small)
        damaged = bytearray(good)
        at = damaged.index(b"80331")
        damaged[at:at + 5] = b"80332"  # the stored check sum no longer fits
        with self.assertRaises(ValueError):
            self.tool.postcode_region_table(bytes(damaged), self.FORMATS, **small)
        with mock.patch.object(self.tool, "POSTCODE_FILE_MAX", 10), self.assertRaises(ValueError):
            self.tool.postcode_region_table(good, self.FORMATS, **small)

    def test_a_refused_download_stays_in_the_cache_and_is_named(self):
        """The cache may hold the only copy of a source that is withdrawn later."""
        with tempfile.TemporaryDirectory() as folder:
            kept = os.path.join(folder, "geonames_postcodes_allCountries.zip")
            with open(kept, "wb") as handle:
                handle.write(b"not a zip")
            with mock.patch.object(self.tool, "CACHE", folder), \
                    mock.patch.object(self.tool, "fetch", lambda url, name: b"not a zip"), \
                    self.assertRaises(ValueError) as refused:
                self.tool.build_postcode_region()
            self.assertTrue(os.path.exists(kept))
            self.assertIn(kept, str(refused.exception))


class TestPlateRegionBuilder(unittest.TestCase):
    """tools/build_clue_tables.py reads the official zip; here a made-up one."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "build_clue_tables", os.path.join(ROOT, "tools", "build_clue_tables.py"))
        cls.tool = importlib.util.module_from_spec(spec)
        # on import the tool makes its cache folders and puts .cache/pylib first on sys.path
        with mock.patch.object(sys, "path", list(sys.path)), mock.patch("os.makedirs"):
            spec.loader.exec_module(cls.tool)

    def archive(self, rows, state="2022-11\n\nKFZ-Kennzeichen 11.01.2022\n",
                head="DEBKGID;NNID;NAME;ARS;OBA;KFZ;GEOLA;GEOBR"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as made:
            made.writestr("kfz250.utm32s.csv/kfz250/KFZ250.csv",
                          ("\ufeff" + "\n".join([head] + rows) + "\n").encode("utf-8"))
            made.writestr("kfz250.utm32s.csv/aktualitaet.txt", state)
        return buffer.getvalue()

    ROWS = ["X1;1;Fortville;90002;AX_KreisRegion (Landkreis);F  FO;1;2",
            "X2;2;Fortville;90001;AX_KreisRegion (Kreisfreie Stadt);F;1;2",
            "X3;3;Kelmora;900060000000;AX_Gemeinde;KÜ;1;2"]

    def test_codes_with_all_their_districts_and_no_point(self):
        table, state = self.tool.plate_region_table(self.archive(self.ROWS), least=3)
        self.assertEqual(table, {
            "F": [["Fortville", "90001", "Kreisfreie Stadt"], ["Fortville", "90002", "Landkreis"]],
            "FO": [["Fortville", "90002", "Landkreis"]],
            "KÜ": [["Kelmora", "900060000000", "Gemeinde"]]})
        self.assertEqual(state, "11.01.2022")

    def test_what_is_no_zip_or_holds_too_large_a_file_is_refused(self):
        with self.assertRaises(ValueError):
            self.tool.plate_region_table(b"<html>not found</html>")
        with mock.patch.object(self.tool, "ZIP_MEMBER_MAX", 40), self.assertRaises(ValueError):
            self.tool.plate_region_table(self.archive(self.ROWS), least=3)

    def test_one_code_a_line_that_json_reads_back(self):
        table, _ = self.tool.plate_region_table(self.archive(self.ROWS), least=3)
        text = self.tool.plate_region_text({"DE": table})
        self.assertEqual(json.loads(text), {"DE": table})
        self.assertEqual(text.splitlines()[1],
                         '"F": [["Fortville", "90001", "Kreisfreie Stadt"], '
                         '["Fortville", "90002", "Landkreis"]],')
        self.assertEqual(len(text.splitlines()), 5)

    def test_a_file_that_is_not_the_table_is_refused(self):
        for raw, told in (
                (self.archive(self.ROWS), "3 codes"),                      # too few: cut short
                (self.archive(self.ROWS, head="A;B;NAME;ARS;OBA;CODE;G;H"), "KFZ"),
                (self.archive(self.ROWS, state="2022-11\n"), "aktualitaet"),
                (self.archive(self.ROWS + ["X4;4;Oakford;90003;AX_Gemeinde;F1;1;2"]), "F1"),
                (self.archive(self.ROWS + ["X4;4;;90003;AX_Gemeinde;GL;1;2"]), "GL")):
            with self.assertRaises(ValueError) as caught:
                self.tool.plate_region_table(raw, **({"least": 3} if told != "3 codes" else {}))
            self.assertIn(told, str(caught.exception))


class TestVocab(unittest.TestCase):
    def test_botica_and_yape_point_to_peru(self):
        result = hint("Botica San Juan, aceptamos Yape")
        self.assertEqual(result["ranking"][0]["country"], "Peru")

    def test_no_known_terms(self):
        self.assertEqual(hint("hello world")["ranking"], [])


class TestTriage(unittest.TestCase):
    def test_peru_leads_on_combined_evidence(self):
        import argparse
        from geochallenge.cli import cmd_triage
        args = argparse.Namespace(plate="BSK-261", text=["HOSPEDAJE Botica"])
        result, _ = cmd_triage(args)
        self.assertEqual(result["ranking"][0]["country"], "Peru")
        self.assertEqual(len(result["evidence"]), 2)


MARKERS = ("BYLINE-MARK", "CREDIT-MARK", "COPYRIGHT-MARK", "CONTACT-MARK", "SERIAL-MARK",
           "CREATOR-MARK")
XMP = """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>
<rdf:Description rdf:about="" photoshop:City="Fortville" photoshop:Credit="CREDIT-MARK"
  Iptc4xmpCore:CountryCode='XX' aux:SerialNumber="SERIAL-MARK">
 <photoshop:State> Glenmoor &amp; Oakford&#27;[0m </photoshop:State>
 <photoshop:Country>%s</photoshop:Country>
 <Iptc4xmpCore:Location>Lindenau quay</Iptc4xmpCore:Location>
 <dc:creator><rdf:Seq><rdf:li>CREATOR-MARK</rdf:li></rdf:Seq></dc:creator>
 <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">COPYRIGHT-MARK</rdf:li></rdf:Alt></dc:rights>
 <dc:title>
  <rdf:Alt><rdf:li xml:lang="x-default">Market square of Fortville</rdf:li></rdf:Alt></dc:title>
 <dc:description><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:description>
</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>""" % ("Kelmora " * 40, "long " * 30)
XMP_PLACE = {"city": "Fortville", "state": "Glenmoor & Oakford[0m",  # without the escape sign
             "country": ("Kelmora " * 15).strip(), "location": "Lindenau quay",
             "country_code": "XX"}  # the title and the description are free text: not read


def iptc_block(*fields, data=b""):
    """A JPEG APP13 segment whose IPTC block holds the (record, dataset, value) fields."""
    data += b"".join(bytes([0x1C, record, dataset]) + struct.pack(">H", len(value)) + value
                     for record, dataset, value in fields)
    block = (b"Photoshop 3.0\0" + b"8BIM" + struct.pack(">HHI", 0x0404, 0, len(data)) + data
             + b"\0" * (len(data) % 2))
    return b"\xff\xed" + struct.pack(">H", len(block) + 2) + block


IPTC = iptc_block(
    (1, 90, b"\x1b%G"), (2, 90, b"Fortville"), (2, 92, b"Oakford\tquay\0"),
    (2, 95, "Glenm\xf6\xf6r".encode("latin-1")), (2, 100, b"KEL"), (2, 101, "Kelm\xf6ra".encode()),
    (2, 80, b"BYLINE-MARK"), (2, 110, b"CREDIT-MARK"), (2, 116, b"COPYRIGHT-MARK"),
    (2, 118, b"CONTACT-MARK"), (2, 120, b"CREATOR-MARK"))
IPTC_PLACE = {"city": "Fortville", "sublocation": "Oakford quay", "state": "Glenm\xf6\xf6r",
              "country": "Kelm\xf6ra", "country_code": "KEL"}


def scene(seed, size=(640, 480)):
    """A picture with something in it: a flat one looks like every other flat one."""
    rng = random.Random(seed)
    picture = Image.new("RGB", size, (rng.randrange(256),) * 3)
    draw = ImageDraw.Draw(picture)
    for _ in range(12):
        left, top = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle((left, top, left + rng.randrange(40, 300), top + rng.randrange(40, 300)),
                       fill=tuple(rng.randrange(256) for _ in range(3)))
    return picture


def jpeg_bytes(picture, **how):
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", **how)
    return buffer.getvalue()


class TestExifFileCheck(unittest.TestCase):
    """Three more things a file can hold about where it was taken, and nothing for a file that
    holds none of them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def path(self, name, data=None):
        path = os.path.join(self.folder, name)
        if data is not None:
            with open(path, "wb") as handle:
                handle.write(data)
        return path

    def photo(self, name="a.jpg", segment=b"", **how):
        """A small picture; `segment` goes into the header of a JPEG, and so does its XMP
        packet (an older Pillow writes none into a JPEG)."""
        path = self.path(name)
        if name.endswith(".jpg") and "xmp" in how:
            packet = b"http://ns.adobe.com/xap/1.0/\0" + how.pop("xmp")
            segment += b"\xff\xe1" + struct.pack(">H", len(packet) + 2) + packet
        Image.new("RGB", (64, 48), (90, 120, 150)).save(path, **how)
        if segment:
            with open(path, "rb") as handle:
                data = handle.read()
            self.path(name, data[:2] + segment + data[2:])
        return path

    def with_offsets(self, **offsets):
        tags = {"original": 0x9011, "plain": 0x9010, "digitized": 0x9012}
        block = Image.Exif()
        for name, value in offsets.items():
            block.get_ifd(0x8769)[tags[name]] = value
        return exif.read(self.photo(exif=block))

    def told(self, path, out=None):
        from geochallenge.cli import cmd_exif
        return cmd_exif(argparse.Namespace(image=path, out=out))[0]

    def with_preview(self, picture, preview, name="p.jpg"):
        """What `exif --out` tells of a JPEG of `picture` whose header holds `preview`."""
        small = jpeg_bytes(preview, quality=30)
        data = jpeg_bytes(picture, quality=90)
        path = self.path(name, data[:2] + b"\xff\xe7" + struct.pack(">H", len(small) + 2) + small
                         + data[2:])
        return self.told(path, os.path.join(self.folder, "out-" + name))

    # --- a file with none of the three ---------------------------------------------------------

    def test_a_file_with_none_of_them_tells_what_it_told_before(self):
        for name, kind in (("a.jpg", "JPEG"), ("a.png", "PNG"), ("a.webp", "WEBP")):
            path = self.photo(name)
            self.assertEqual(exif.read(path), {"image": path, "size": [64, 48], "format": kind})
            self.assertEqual(list(self.told(path, os.path.join(self.folder, "o-" + name))),
                             ["image", "size", "format", "preview"])
        block = Image.Exif()
        block[0x010F] = "Fortville Cameras"
        block.get_ifd(0x8769).update({0x9003: "2026:08:02 10:00:00", 0xA405: 26})
        block.get_ifd(0x8825).update({1: "N", 2: (10.0, 0.0, 0.0), 3: "E", 4: (20.0, 30.0, 0.0),
                                      7: (8.0, 0.0, 0.0), 29: "2026:08:02"})
        path = self.photo("camera.jpg", exif=block)
        before = {  # what `exif` told of this file before it read any of the three
            "image": path, "size": [64, 48], "format": "JPEG",
            "camera_make": "Fortville Cameras", "datetime_original": "2026:08:02 10:00:00",
            "focal_35mm": "26", "fov_h_deg": 67.3, "fov_source": "focal_35mm",
            "gps": {"lat": 10.0, "lon": 20.5, "gps_datetime": "2026-08-02 08:00 UTC",
                    "maps": "https://www.google.com/maps?q=10.0,20.5"},
            "timezone_hint": "derive from datetime_original vs gps_datetime (UTC)"}
        self.assertEqual(json.dumps(exif.read(path)), json.dumps(before))  # the order as well

    def test_a_benchmark_frame_holds_none_of_them(self):
        from geochallenge.bench import build
        block = Image.Exif()
        block.get_ifd(0x8769)[0x9011] = "+02:00"
        full = self.photo(exif=block, xmp=XMP.encode(), segment=IPTC)
        self.assertEqual(list(exif.read(full))[3:], ["offset_time_original", "timezone_hint",
                                                     "utc_offset_band", "place_fields"])
        with open(full, "rb") as handle:
            frame = self.path("frame.jpg", build.reencode(handle.read()))
        self.assertEqual(exif.read(frame), {"image": frame, "size": [64, 48], "format": "JPEG"})

    def test_the_new_fields_change_nothing_the_agent_gathers(self):
        from geochallenge.agent.loop import evidence_from
        block = Image.Exif()
        block.get_ifd(0x8769)[0x9011] = "+02:00"
        block.get_ifd(0x8825).update({1: "N", 2: (10.0, 0.0, 0.0), 3: "E", 4: (20.0, 30.0, 0.0)})
        bare = exif.read(self.photo("bare.jpg", exif=block))
        full = exif.read(self.photo("full.jpg", exif=block, xmp=XMP.encode(), segment=IPTC))
        self.assertEqual(set(full) - set(bare), {"place_fields"})
        self.assertEqual(evidence_from("exif PHOTO", full), evidence_from("exif PHOTO", bare))
        self.assertEqual(len(evidence_from("exif PHOTO", full)), 1)  # the GPS position, alone

    # --- 1. the UTC offset as a band of longitudes ---------------------------------------------

    def test_an_offset_gives_a_band_of_longitudes(self):
        for offset, centre, west, east in (("+08:00", 120, 65, 140), ("+05:30", 83, 28, 103),
                                           ("+05:45", 86, 31, 106), ("-03:30", -52, -107, -32),
                                           ("+00:00", 0, -55, 20), ("-10:00", -150, 155, -130),
                                           ("+13:00", -165, 140, -145), ("+0100", 15, -40, 35)):
            band = exif.utc_offset_band(offset)
            self.assertEqual((band["offset"], band["centre_lon"], band["west_lon"],
                              band["east_lon"]), (offset, centre, west, east))
            self.assertIn("not a location", band["note"])
        for offset in ("", "   :  ", "+25:00", "+14:15", "-12:30", "+05:20", "0530", "+5", "east"):
            self.assertIsNone(exif.utc_offset_band(offset), offset)

    def test_the_band_holds_the_places_furthest_from_its_centre(self):
        # wide countries on one time, daylight saving: clocks run up to 3.6 hours ahead of the sun
        for offset, lon in (("+08:00", 73.5), ("+02:00", -9.3), ("-03:00", -73.6),
                            ("-08:00", -165.4), ("-01:00", -69.2), ("+05:30", 97.4),
                            ("-05:00", -61.3), ("+12:00", -169.6)):
            band = exif.utc_offset_band(offset)
            self.assertLess((lon - band["west_lon"]) % 360,
                            (band["east_lon"] - band["west_lon"]) % 360, (offset, lon))
            self.assertEqual((band["east_lon"] - band["west_lon"]) % 360, 75)

    def test_the_band_follows_the_offset_the_file_holds(self):
        told = self.with_offsets(original="+05:45", plain="+01:00", digitized="-03:00")
        self.assertEqual((told["timezone_hint"], told["utc_offset_band"]["offset"]),
                         ("+05:45", "+05:45"))
        told = self.with_offsets(plain="+01:00", digitized="-03:00")  # the camera's, not the
        self.assertEqual((told["timezone_hint"], told["utc_offset_band"]["centre_lon"]),
                         ("+01:00", -45))  # file's last change; the hint stays as it was
        told = self.with_offsets(plain="+01:00")
        self.assertEqual(told["utc_offset_band"]["centre_lon"], 15)
        told = self.with_offsets(digitized="-03:00")  # no hint before, none now: a new key only
        self.assertEqual(list(told), ["image", "size", "format", "utc_offset_band"])
        self.assertEqual(told["utc_offset_band"]["centre_lon"], -45)
        self.assertEqual(list(self.with_offsets(digitized="   :  ")), ["image", "size", "format"])
        told = self.with_offsets(original="   :  ")  # a camera that does not know
        self.assertEqual(list(told), ["image", "size", "format", "offset_time_original",
                                      "timezone_hint"])
        told = self.with_offsets(original="   :  ", plain="+09:30")  # the hint stays as it was
        self.assertEqual((told["timezone_hint"], told["utc_offset_band"]["offset"]),
                         ("   :  ", "+09:30"))

    # --- 2. place fields written into the file -------------------------------------------------

    def test_place_fields_of_iptc_and_xmp_are_told_as_unverified(self):
        told = exif.read(self.photo(xmp=XMP.encode(), segment=IPTC))
        self.assertEqual(told["place_fields"], {
            "note": "written into the file, unverified: a lead, never a confirmation",
            "iptc": IPTC_PLACE, "xmp": XMP_PLACE})
        self.assertEqual(list(told), ["image", "size", "format", "place_fields"])

    def test_a_title_and_a_description_are_no_place_fields(self):
        """A camera writes its default caption there, people write names: free text."""
        packet = ("<rdf:Description><dc:description><rdf:Alt><rdf:li>%s</rdf:li></rdf:Alt>"
                  "</dc:description><dc:title><rdf:Alt><rdf:li>%s</rdf:li></rdf:Alt></dc:title>"
                  "</rdf:Description>")
        for caption in ("CAMERA DEFAULT CAPTION", "Photo by NAME-MARK"):
            told = exif.read(self.photo(xmp=(packet % (caption, caption)).encode()))
            self.assertEqual(list(told), ["image", "size", "format"], caption)
        self.assertNotIn("Market square", json.dumps(exif.read(self.photo(xmp=XMP.encode()))))

    def test_the_first_value_that_says_something_is_told(self):
        packet = '<rdf:Description photoshop:City="" /><rdf:Description photoshop:City="Oakford"/>'
        self.assertEqual(exif.read(self.photo(xmp=packet.encode()))["place_fields"]["xmp"],
                         {"city": "Oakford"})
        block = iptc_block((2, 90, "S\x9cur \x93Kelmora\x94".encode("latin-1")))
        self.assertEqual(exif.read(self.photo(segment=block))["place_fields"]["iptc"],
                         {"city": "S\u0153ur \u201cKelmora\u201d"})  # Windows-1252, as written

    def test_who_made_the_photo_is_never_told(self):
        text = json.dumps(exif.read(self.photo(xmp=XMP.encode(), segment=IPTC)))
        for marker in MARKERS:
            self.assertIn(marker, IPTC.decode("latin-1") + XMP)  # the file holds it
            self.assertNotIn(marker, text)

    def test_a_png_a_webp_and_a_tiff(self):
        note = PngImagePlugin.PngInfo()
        note.add_itxt("XML:com.adobe.xmp", XMP)
        for path in (self.photo("a.png", pnginfo=note), self.photo("a.webp", xmp=XMP.encode())):
            self.assertEqual(exif.read(path)["place_fields"],
                             {"note": exif.PLACE_NOTE, "xmp": XMP_PLACE}, path)
        fields = b"\x1c\x02\x5a\0\x09Fortville\x1c\x02\x65\0\x07Kelmora"  # as in `iptc_block`
        told = exif.read(self.photo("a.tif", tiffinfo={700: XMP.encode(), 33723: fields}))
        self.assertEqual(told["place_fields"], {
            "note": exif.PLACE_NOTE, "iptc": {"city": "Fortville", "country": "Kelmora"},
            "xmp": XMP_PLACE})

    def test_a_value_is_one_short_line_and_no_entity_is_expanded(self):
        bomb = ('<!DOCTYPE x [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>'
                '<rdf:Description photoshop:City="&b;&b;" photoshop:State="a\x07b&#8238;c&#10;d"'
                ' Xphotoshop:Country="Kelmora" photoshop:Country = "it&apos;s &quot;Kelmora&quot;">'
                "<dc:title><rdf:Alt><rdf:li>%s</rdf:li></rdf:Alt></dc:title>" % ("t" * 121))
        told = exif.read(self.photo(xmp=bomb.encode()))["place_fields"]["xmp"]
        self.assertEqual(told, {"city": "&b;&b;", "state": "a b c d",
                                "country": 'it\'s "Kelmora"'})
        far = b"<x>" + b" " * 65536 + b'<rdf:Description photoshop:City="Fortville"/>'
        told = exif.read(self.photo("far.webp", xmp=far))  # past the first 64 KB: not read
        self.assertEqual(list(told), ["image", "size", "format"])
        told = exif.read(self.photo("near.webp", xmp=far[1000:]))
        self.assertEqual(told["place_fields"]["xmp"], {"city": "Fortville"})
        long_city = self.photo("long.jpg", segment=iptc_block((2, 90, b"Fortville " * 50),
                                                              (2, 101, b"")))
        self.assertEqual(exif.read(long_city)["place_fields"]["iptc"],
                         {"city": ("Fortville " * 12).strip()})

    def test_a_damaged_block_costs_only_itself(self):
        for data in (b"junk" * 5, b"\x1c\x02\x5a\xff\xffab"):  # no field; a field of 64 KB
            told = exif.read(self.photo(segment=iptc_block(data=data), xmp=XMP.encode()))
            self.assertEqual((told["size"], told["place_fields"]),
                             ([64, 48], {"note": exif.PLACE_NOTE, "xmp": XMP_PLACE}))
        told = exif.read(self.photo(segment=IPTC, xmp=bytes(range(256)) * 4))
        self.assertEqual(told["place_fields"], {"note": exif.PLACE_NOTE, "iptc": IPTC_PLACE})

    # --- 3. a preview that is not the picture --------------------------------------------------

    def test_a_preview_of_the_same_picture_says_nothing(self):
        for seed in range(6):
            picture = scene(seed)
            for size, quality in (((160, 120), 30), ((120, 90), 15)):
                preview = Image.open(io.BytesIO(jpeg_bytes(picture.resize(size), quality=quality)))
                told = self.with_preview(picture, preview, f"same{seed}-{quality}.jpg")
                self.assertTrue(told["preview"].endswith("preview.jpg"))
                self.assertNotIn("preview_differs", told, (seed, size))

    def test_a_camera_preview_with_black_bars_says_nothing(self):
        picture = scene(3, (720, 480))  # 3:2, its preview 4:3 with a bar above and below
        preview = Image.new("RGB", (160, 120))
        preview.paste(picture.resize((160, 107)), (0, 6))
        self.assertNotIn("preview_differs", self.with_preview(picture, preview))

    def test_a_preview_of_another_or_a_cropped_picture_is_told(self):
        for seed in range(6):
            picture = scene(seed)
            cases = {"another": scene(seed + 50), "cropped": picture.crop((160, 120, 640, 480)),
                     "square": picture.crop((80, 0, 560, 480))}
            for name, shown in cases.items():
                told = self.with_preview(shown, picture.resize((160, 120)), f"{name}{seed}.jpg")
                self.assertRegex(told.get("preview_differs", ""),
                                 "may have been cropped or edited after the camera wrote it",
                                 (name, seed))
        self.assertIn("shape", told["preview_differs"])  # the square one

    def test_what_is_no_preview_is_not_compared(self):
        picture = scene(1)
        appended = self.path("appended.jpg", jpeg_bytes(picture) + jpeg_bytes(scene(2)))
        told = self.told(appended, os.path.join(self.folder, "o1"))  # a gain or depth map
        self.assertEqual(list(told), ["image", "size", "format", "preview"])
        broken = self.path("broken.jpg", jpeg_bytes(picture)[:2] + b"\xff\xe7\0\x12"
                           + b"\xff\xd8\xff no picture\xff\xd9" + jpeg_bytes(picture)[2:])
        told = self.told(broken, os.path.join(self.folder, "o2"))
        self.assertEqual(list(told), ["image", "size", "format", "preview"])
        self.assertNotIn("preview_differs", self.told(self.photo()))  # without --out: not looked at


if __name__ == "__main__":
    unittest.main()
