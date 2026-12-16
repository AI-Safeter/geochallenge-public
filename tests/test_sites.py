import json
import os
import tempfile
import unittest

from geochallenge.sites import (clean_title, extract_place_queries, format_table,
                                merge_sites, ris_rows_from_html, sites)

PAGE = """
<html><script>
var data = {"thumb":{"title":"Testfield Tower - Google Haritalar",
 "description":"Testfield Tower Exampleton ZZ7 6TF, İrlanda",
 "url":"https://www.google.com/maps/place/data=1"}};
var more = {"title":"File:Testfield exterior.JPG - Wikimedia Commons",
 "description":"File:Testfield exterior.JPG",
 "url":"https://commons.wikimedia.org/wiki/File:Testfield_exterior.JPG"};
var cat = {"title":"Category:Testfield Tower - Wikimedia Commons",
 "description":"Media in category Testfield Tower",
 "url":"https://commons.wikimedia.org/wiki/Category:Testfield_Tower"};
</script></html>
"""


class TestTitles(unittest.TestCase):
    def test_clean_title_strips_file_noise(self):
        self.assertEqual(clean_title("File:Testfield exterior.JPG - Wikimedia Commons"),
                         "Testfield exterior")
        self.assertEqual(clean_title("Tower 20110527 interior from south.jpg - Wikipedia"),
                         "Tower interior from south")
        self.assertEqual(clean_title("Testfield Tower - Google Haritalar"),
                         "Testfield Tower")

    def test_clean_title_rejects_generic(self):
        self.assertIsNone(clean_title("Wikimedia Commons"))
        self.assertIsNone(clean_title(""))
        self.assertIsNone(clean_title("480 x 320"))

    def test_rows_and_queries_from_page(self):
        rows = ris_rows_from_html(PAGE)
        titles = [row["title"] for row in rows]
        self.assertIn("Testfield Tower - Google Haritalar", titles)
        queries = extract_place_queries(rows)
        names = [entry["query"] for entry in queries]
        self.assertTrue(any("Testfield" in name for name in names))

    def test_query_limit(self):
        rows = [{"title": f"Place Number {index}", "description": None, "url": None}
                for index in range(10)]
        self.assertEqual(len(extract_place_queries(rows, limit=4)), 4)


class TestMerge(unittest.TestCase):
    def test_nearby_hits_merge_and_vote(self):
        hits = [
            {"query": "Testfield Tower", "lat": 53.2484, "lon": -7.9195,
             "label": "Testfield", "source": "nominatim"},
            {"query": "Testfield", "lat": 53.2500, "lon": -7.9200,
             "label": "Testfield", "source": "commons"},
            {"query": "Northgate Fort", "lat": 54.2239, "lon": -7.4216,
             "label": "Northgate", "source": "nominatim"},
        ]
        merged = merge_sites(hits)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["votes"], 2)
        self.assertEqual(merged[0]["lat"], 53.2484)

    def test_names_keep_shortest(self):
        hits = [{"query": "Long Testfield Tower Name", "lat": 1.0, "lon": 1.0,
                 "source": "a"}, {"query": "Testfield", "lat": 1.001, "lon": 1.001,
                                  "source": "b"}]
        self.assertEqual(merge_sites(hits)[0]["name"], "Testfield")


class TestTable(unittest.TestCase):
    def test_table_columns(self):
        table = format_table([{"name": "Testfield Tower", "best": 1300.0,
                               "second": 1140.0, "lat": 53.2484, "lon": -7.9195,
                               "margin_next": 59.9}])
        self.assertIn("Testfield Tower", table)
        self.assertIn("1300.0", table)
        self.assertIn("53.2484,-7.9195", table)
        self.assertIn("59.9", table)


class TestVerifyColumn(unittest.TestCase):
    def test_table_shows_frac50(self):
        table = format_table([{
            "name": "Testfield Tower", "best": 1140.1, "second": 401.0,
            "lat": 53.2484, "lon": -7.9195, "margin_next": 28.66,
            "scores": [{"score": 1140.1}, {"score": 401.0}],
            "verify": [{"same_place": True, "frac50": 0.024},
                       {"same_place": True, "frac50": 0.041},
                       {"same_place": False, "frac50": 0.0}],
            "verified": True}])
        self.assertIn("2/3", table)
        self.assertIn("0.041", table)
        self.assertIn("*", table)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "query.png")
        open(self.image, "wb").close()
        self.page = os.path.join(self.tmp, "page.html")
        with open(self.page, "w") as handle:
            handle.write(PAGE)

    def test_offline_pipeline(self):
        def geocoder(query):
            return [{"query": query, "lat": 53.2484, "lon": -7.9195,
                     "label": "Testfield Tower, Ireland", "source": "test"}]

        def photo_fetcher(site, out, per_site=8, radius=1500):
            folder = os.path.join(out, "photos")
            os.makedirs(folder, exist_ok=True)
            return [os.path.join(folder, f"{site['name'][:6]}_{i}.jpg")
                    for i in range(3)]

        scores = {}

        def match(image, images, backend="auto"):
            rows = []
            for index, path in enumerate(images):
                score = 100.0 - index * 10
                scores[path] = score
                rows.append({"image": path, "score": score, "inliers": int(score),
                             "verdict": "candidate"})
            return sorted(rows, key=lambda row: -row["score"])

        result = sites(self.image, out=os.path.join(self.tmp, "out"),
                       page=self.page, geocoder=geocoder,
                       photo_fetcher=photo_fetcher, match=match, verify=False)
        self.assertNotIn("error", result)
        self.assertTrue(result["sites"])
        top = result["sites"][0]
        self.assertEqual(top["name"], "Testfield Tower")
        self.assertEqual(top["best"], 100.0)
        self.assertEqual(top["second"], 90.0)
        self.assertIn("Testfield Tower", result["table"])
        with open(os.path.join(result["out"], "sites.json")) as handle:
            stored = json.load(handle)
        self.assertEqual(stored["image"], self.image)

    def test_verify_sites_needs_two_references(self):
        from unittest import mock
        from geochallenge.sites import verify_sites
        site = {"name": "X", "scores": [{"image": "a.jpg"}, {"image": "b.jpg"},
                                       {"image": "c.jpg"}]}
        outcomes = iter([{"same_place": True, "score": 1.0, "frac50": 0.02},
                         {"same_place": True, "score": 1.0, "frac50": 0.01},
                         {"same_place": False, "score": 0.0, "frac50": 0.0}])
        with mock.patch("geochallenge.clues.verify.verify_pair",
                        side_effect=lambda q, r, session=None, **kw: next(outcomes)):
            verify_sites("q.png", [site], session=object(), max_refs=3)
        self.assertTrue(site["verified"])
        self.assertEqual(len(site["verify"]), 3)

    def test_verify_sites_rival_above_weak_band_blocks(self):
        from unittest import mock
        from geochallenge.sites import verify_sites
        winner = {"name": "W", "scores": [{"image": "a.jpg"}, {"image": "b.jpg"}]}
        rival = {"name": "R", "scores": [{"image": "r.jpg"}]}
        outcomes = iter([{"same_place": True, "frac50": 0.02},
                         {"same_place": True, "frac50": 0.01},
                         {"same_place": False, "frac50": 0.002}])
        with mock.patch("geochallenge.clues.verify.verify_pair",
                        side_effect=lambda q, r, session=None, **kw: next(outcomes)):
            verify_sites("q.png", [winner, rival], session=object())
        self.assertFalse(winner["verified"])
        self.assertEqual(winner["rival_frac50_max"], 0.002)

    def test_no_photos_reports_error(self):
        def match(image, images, backend="auto"):
            raise AssertionError("must not be called without photos")

        result = sites(self.image, out=os.path.join(self.tmp, "out2"), page=self.page,
                       geocoder=lambda query: [], photo_fetcher=lambda *a, **k: [],
                       match=match)
        self.assertEqual(result["sites"], [])
        self.assertIn("error", result["match"])


if __name__ == "__main__":
    unittest.main()
