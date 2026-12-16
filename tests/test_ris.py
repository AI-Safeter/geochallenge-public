import os
import unittest

from geochallenge.providers.ris_yandex import is_captcha, parse_results

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "runs", "ris", "y_full", "page.html")


@unittest.skipUnless(os.path.exists(PAGE), "saved Yandex page missing")
class TestYandexParsing(unittest.TestCase):
    def setUp(self):
        with open(PAGE, encoding="utf-8", errors="replace") as handle:
            self.html = handle.read()

    def test_parses_similar_image_urls(self):
        rows = parse_results(self.html)
        urls = [row for row in rows if row["url"]]
        commons = [row for row in rows if row["page"]]
        self.assertGreater(len(urls), 40)
        self.assertGreaterEqual(len(commons), 5)
        titles = " ".join(row["title"] or "" for row in commons)
        self.assertIn("Peru (47518421432)", titles)

    def test_rows_have_expected_shape(self):
        for row in parse_results(self.html)[:5]:
            self.assertEqual(sorted(row), ["page", "title", "url"])

    def test_captcha_detection(self):
        self.assertFalse(is_captcha(self.html))
        self.assertTrue(is_captcha("<html>showcaptcha</html>"))
        self.assertTrue(is_captcha("<div class='SmartCaptcha'></div>"))


if __name__ == "__main__":
    unittest.main()

class TestRisNames(unittest.TestCase):
    def test_proper_names_prefers_recurring_place(self):
        from geochallenge.names import proper_names
        names = proper_names(["Testfield Tower - Google Haritalar",
                              "Testfield Tower walk", "Northgate Mill",
                              "Testfield Tower exterior"])
        self.assertEqual(names[0]["name"], "Testfield Tower")

    def test_type_word_alone_is_dropped(self):
        from geochallenge.names import proper_names
        names = proper_names(["Tower", "Tower", "Tower of Northgate"])
        self.assertNotIn("Tower", [row["name"] for row in names])

    def test_title_cleanup(self):
        from geochallenge.names import strip_title
        self.assertEqual(strip_title("File:Testfield exterior.JPG - Wikimedia Commons"),
                         "Testfield exterior")


class TestRisCommand(unittest.TestCase):
    PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "runs", "q3", "ris", "page.html")

    @unittest.skipUnless(os.path.exists(PAGE), "saved Yandex page missing")
    def test_rows_names_and_no_matching(self):
        import tempfile
        from types import SimpleNamespace
        from geochallenge.cli import cmd_ris
        args = SimpleNamespace(image="runs/q3/query.png",
                               out=tempfile.mkdtemp(), page=self.PAGE,
                               max_images=4, backend="sift", no_geocode=True,
                               match=False)
        result, text = cmd_ris(args)
        self.assertIsNone(text)
        self.assertEqual(result["rows"], 74)
        self.assertTrue(any(row["domain"] for row in result["row_details"]))
        self.assertTrue(result["name_frequencies"])
        # the saved page is a local benchmark run: its place names are not spelled out here
        self.assertTrue(all(isinstance(row["name"], str) and row["name"].strip()
                            for row in result["name_frequencies"]))
        self.assertEqual(result["candidate_places"], [])
        self.assertEqual(result["top"], [])


if __name__ == "__main__":
    unittest.main()
