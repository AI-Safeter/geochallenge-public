import unittest

from geochallenge.clues.plate import match
from geochallenge.clues.vocab import hint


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


if __name__ == "__main__":
    unittest.main()
