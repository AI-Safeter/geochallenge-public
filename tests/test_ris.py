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

    def test_site_and_brand_names_are_never_places(self):
        # Lens tiles read "<site> <page title>"; a user photo's pages put Tripadvisor and
        # Instagram above the town they named (made-up town here)
        from geochallenge.names import proper_names
        names = [row["name"].lower() for row in proper_names([
            "Instagram Fortville, la ciudad amurallada", "Instagram Fortville d'estate",
            "Tripadvisor PANORAMA CAFE, Fortville - Reviews", "Tripadvisor Fortville walls",
            "Trip.com Fortville travel guide", "www.booking.com Fortville citadel rooms",
            "YouTube", "TikTok", "Facebook Fortville", "Mapillary", "Mapillary", "News"])]
        self.assertEqual(names[0], "fortville")
        for brand in ("instagram", "tripadvisor", "trip.com", "booking.com", "youtube",
                      "tiktok", "facebook", "mapillary", "news"):
            self.assertFalse(any(brand in name for name in names), (brand, names))

    def test_road_words_letters_and_bare_prefixes_are_not_names(self):
        from geochallenge.names import proper_names
        names = [row["name"] for row in proper_names([
            "Roads of Kelmora", "Kelmora", "Highway Route State", "X", "K K", "Roads", "Desert", "Palm",
            "San Telvaro de la Sierra town hall", "San Telvaro walls", "San Pedrito"])]
        for noise in ("Roads", "Highway", "Route", "State", "X", "K", "San", "Desert", "Palm"):
            self.assertNotIn(noise, names)
        self.assertIn("Kelmora", names)
        self.assertIn("San Telvaro", names)

    def test_a_rare_point_feature_does_not_outrank_a_frequent_town(self):
        # a geocoded shop or office (a point) once beat the town named twice as often
        from unittest import mock
        from geochallenge import cli, sites
        hits = {"Fortville": {"lat": 1.0, "lon": 2.0, "class": "boundary",
                              "type": "administrative"},
                "Glenmoor Inn": {"lat": 3.0, "lon": 4.0, "class": "tourism", "type": "hotel"}}
        with mock.patch.object(sites, "geocode_name",
                               side_effect=lambda name: {"hits": [hits[name]]}):
            _names, places = cli._names_and_places(["Fortville"] * 10 + ["Glenmoor Inn"] * 4)
        self.assertEqual([place["name"] for place in places], ["Fortville", "Glenmoor Inn"])
        with mock.patch.object(sites, "geocode_name",
                               side_effect=lambda name: {"hits": [hits[name]]}):
            _names, places = cli._names_and_places(["Fortville"] * 5 + ["Glenmoor Inn"] * 4)
        self.assertEqual(places[0]["name"], "Glenmoor Inn")  # close counts: the point wins

    def test_city_names_that_look_like_noise_stay_names(self):
        from geochallenge.names import proper_names
        cities = ("Tours", "Porto", "A Coruña", "Free State", "State College", "An Giang",
                  "Show Low", "Amazon River", "Getty Center", "Real de Catorce")
        names = [row["name"] for row in proper_names([city + " photo" for city in cities])]
        for city in cities:
            self.assertIn(city, names)

    def test_a_name_with_no_geocode_hit_sorts_last(self):
        from unittest import mock
        from geochallenge import cli, sites
        hits = {"Fortville": {"lat": 1.0, "lon": 2.0, "class": "boundary",
                              "type": "administrative"}}
        with mock.patch.object(sites, "geocode_name",
                               side_effect=lambda name: {"hits": [hits[name]] if name in hits
                                                         else []}):
            _names, places = cli._names_and_places(["Zorblat Quex"] * 9 + ["Fortville"] * 4)
        self.assertEqual([place["name"] for place in places], ["Fortville", "Zorblat Quex"])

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
