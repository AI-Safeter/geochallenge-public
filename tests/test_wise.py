"""WISE visual search over Commons: reply parsing, EXIF hygiene, Commons batch lookup,
300 m clusters, fail-soft errors, the sites merge and the agent tool. No network."""
import io
import json
import os
import tempfile
import unittest
import urllib.parse
from unittest import mock

from geochallenge.providers import commons, wise
from geochallenge.util import distance_m

# Shape of a real reply (2026-12): title and external_metadata empty, link relative.
REPLY = {"time": 1.2, "query": [], "video_results": None, "video_audio_results": None,
         "image_results": {"total": 300, "vectors": [
             {"vector_id": "3", "media_id": "3", "link": "media/3",
              "thumbnail": "thumbnail?media_id=3", "bbox": None, "distance": 41.2},
             {"vector_id": "1", "media_id": "1", "link": "media/1",
              "thumbnail": "thumbnail?media_id=1", "bbox": None, "distance": 37.282},
             {"vector_id": "2", "media_id": "2", "link": "media/2",
              "thumbnail": "thumbnail?media_id=2", "bbox": None, "distance": 37.611},
             {"vector_id": "1b", "media_id": "1", "link": "media/1",  # same file twice
              "thumbnail": "thumbnail?media_id=1", "bbox": None, "distance": 39.0},
             {"vector_id": "4", "media_id": "4", "link": "media/4",
              "thumbnail": "thumbnail?media_id=4", "bbox": None, "distance": 42.0},
             {"vector_id": "5", "media_id": "5", "link": "media/5",  # no image entry
              "thumbnail": "thumbnail?media_id=5", "bbox": None, "distance": 43.0}],
             "images": {
                 "1": {"id": "1", "filename": "Haltepunkt_Testau-Kühlmühle_Zugang.jpg",
                       "title": "", "external_metadata": {}},
                 "2": {"id": "2", "filename": "Haltepunkt_Testau-Kühlmühle.jpg",
                       "title": "", "external_metadata": {}},
                 "3": {"id": "3", "filename": "Großraming-Bf-02.jpg", "title": "",
                       "external_metadata": {}},
                 "4": {"id": "4", "filename": "Old_name_of_a_halt.jpg", "title": "",
                       "external_metadata": {}}}}}

HALT = "Haltepunkt Testau-Kühlmühle"


def commons_reply(params):
    """A Commons API reply for the REPLY titles (formatversion 2)."""
    titles = params["titles"].split("|")
    pages = []
    for title in titles:
        if "Zugang" in title:
            pages.append({"title": title, "coordinates": [{"lat": 50.7905, "lon": 13.2270,
                                                           "primary": True}],
                          "categories": [{"title": "Category:" + HALT},
                                         {"title": "Category:Railway stations in Saxony"},
                                         {"title": "Category:Photographs taken on 2019-07-05"}]})
        elif title == "File:Haltepunkt Testau-Kühlmühle.jpg":
            pages.append({"title": title, "coordinates": [{"lat": 50.7900, "lon": 13.2263}],
                          "categories": [{"title": "Category:" + HALT},
                                         {"title": "Category:Railway stations in Saxony"}]})
        elif title.startswith("File:Großraming"):
            pages.append({"title": title, "coordinates": [{"lat": 47.8890, "lon": 14.5440}],
                          "categories": [{"title": "Category:Bahnhof Großraming"},
                                         {"title": "Category:Railway stations in Saxony"}]})
    reply = {"batchcomplete": True, "query": {"pages": pages}}
    if "File:Old name of a halt.jpg" in titles:
        reply["query"]["redirects"] = [{"from": "File:Old name of a halt.jpg",
                                        "to": "File:New name.jpg"}]
        pages.append({"title": "File:New name.jpg", "categories": [{"title": "Category:Kautenbach"}]})
    return reply


class TestReply(unittest.TestCase):
    def test_rows_are_ranked_by_distance_and_deduplicated(self):
        rows = wise.parse_reply(REPLY)
        self.assertEqual([row["media_id"] for row in rows], ["1", "2", "3", "4"])
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3, 4])
        self.assertEqual(rows[0]["title"], "File:Haltepunkt Testau-Kühlmühle Zugang.jpg")
        self.assertEqual(rows[0]["distance"], 37.282)
        self.assertTrue(rows[0]["url"].startswith(
            "https://commons.wikimedia.org/wiki/File:Haltepunkt_Testau-K"))
        self.assertEqual(urllib.parse.unquote(rows[0]["url"]).split("/wiki/")[1],
                         "File:Haltepunkt_Testau-Kühlmühle_Zugang.jpg")
        self.assertEqual(len(wise.parse_reply(REPLY, top=2)), 2)

    def test_a_reply_without_image_results_is_an_error(self):
        with self.assertRaises(ValueError):
            wise.parse_reply({"image_results": None})

    def test_generic_categories(self):
        for name in ("Photographs taken on 2019-07-05", "2019 in rail transport in Germany",
                     "CC-BY-SA-4.0", "Media with locations", "Taken with Canon EOS 80D",
                     "Images from Geograph Britain and Ireland", "Quality images",
                     "Trains in Austria in 2019"):
            self.assertTrue(wise.generic_category(name), name)
        for name in (HALT, "Railway stations in Saxony", "Bzučivá (zastávka)",
                     "Bahnhof Großraming"):
            self.assertFalse(wise.generic_category(name), name)


class TestQuery(unittest.TestCase):
    def test_the_upload_has_no_exif_and_the_request_is_a_single_attempt(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "q.jpg")
            exif = Image.Exif()
            exif[0x010F] = "Camera"
            exif[0x8825] = {1: "N", 2: (50.0, 47.0, 26.0), 3: "E", 4: (13.0, 13.0, 37.0)}
            Image.new("RGB", (64, 48), "green").save(image, exif=exif,
                                                    comment=b"MARKER-COMMENT-OWNER")
            with Image.open(image) as original:
                self.assertTrue(original.getexif())  # the fixture really carries EXIF/GPS
            with mock.patch("geochallenge.util.http_bytes",
                            return_value=json.dumps(REPLY).encode()) as post:
                result = wise.search(image, tmp, top=30,
                                     fetch=lambda url, params: commons_reply(params))
        self.assertEqual(result["status"], "ok")
        post.assert_called_once()
        url = post.call_args[0][0]
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(query["feature_extractor_id"], [wise.FEATURE_EXTRACTOR])
        self.assertEqual(query["end"], ["30"])
        self.assertEqual(query["search_in"], ["image"])
        self.assertEqual(post.call_args.kwargs["retries"], 1)
        body = post.call_args.kwargs["data"]
        content_type = post.call_args.kwargs["headers"]["Content-Type"]
        self.assertIn('name="image_file_queries"', body.decode("latin-1"))
        self.assertNotIn(b"MARKER-COMMENT-OWNER", body)  # the JPEG comment stays home
        boundary = content_type.split("boundary=")[1]
        part = body.split(b"\r\n\r\n", 1)[1].rsplit(f"\r\n--{boundary}--".encode(), 1)[0]
        with Image.open(io.BytesIO(part)) as sent:
            self.assertEqual(sent.format, "JPEG")
            self.assertEqual(len(sent.getexif()), 0)


class TestCommons(unittest.TestCase):
    def test_batches_by_count_and_length(self):
        titles = [f"File:Photo {index}.jpg" for index in range(120)]
        self.assertEqual([len(batch) for batch in commons.title_batches(titles)], [50, 50, 20])
        long_titles = ["File:" + "Ž" * 150 + f"{index}.jpg" for index in range(20)]
        batches = list(commons.title_batches(long_titles))
        self.assertGreater(len(batches), 1)
        for batch in batches:
            self.assertLessEqual(sum(len(urllib.parse.quote(t)) + 3 for t in batch),
                                 commons.TITLE_CHARS_PER_CALL)

    def test_lookup_maps_normalised_redirected_missing_and_continued_pages(self):
        calls = []
        sent = ["File:A b.jpg", "File:old.jpg", "File:Gone.jpg"]

        def fetch(url, params):
            calls.append(dict(params))
            if "clcontinue" not in params:
                return {"continue": {"clcontinue": "1|x", "continue": "||coordinates"},
                        "query": {
                            "normalized": [{"from": "File:old.jpg", "to": "File:Old.jpg"}],
                            "redirects": [{"from": "File:Old.jpg", "to": "File:New.jpg"}],
                            "pages": [{"title": "File:A b.jpg",
                                       "coordinates": [{"lat": 49.1, "lon": 14.2}],
                                       "categories": [{"title": "Category:Bzučivá"}]},
                                      {"title": "File:New.jpg",
                                       "coordinates": [{"lat": 48.0, "lon": 13.0}]},
                                      {"title": "File:Gone.jpg", "missing": True}]}}
            return {"query": {"pages": [{"title": "File:A b.jpg",
                                         "categories": [{"title": "Category:Railway stops"}]}]}}

        meta = commons.file_metadata(sent, fetch=fetch)
        self.assertEqual(len(calls), 2)
        first = calls[0]
        self.assertEqual((first["cllimit"], first["colimit"], first["clshow"], first["redirects"]),
                         ("max", "max", "!hidden", 1))
        self.assertEqual(first["prop"], "coordinates|categories")
        self.assertEqual(calls[1]["clcontinue"], "1|x")
        self.assertEqual(meta["File:A b.jpg"]["categories"], ["Bzučivá", "Railway stops"])
        self.assertEqual((meta["File:A b.jpg"]["lat"], meta["File:A b.jpg"]["lon"]), (49.1, 14.2))
        self.assertEqual(meta["File:old.jpg"]["lat"], 48.0)  # back through redirect + case
        self.assertTrue(meta["File:Gone.jpg"]["missing"])

    def test_an_api_error_reply_raises(self):
        with self.assertRaises(RuntimeError):
            commons.file_metadata(["File:A.jpg"],
                                  fetch=lambda url, params: {"error": {"code": "ratelimited"}})


class TestClusters(unittest.TestCase):
    ROWS = [
        # live case: a sky category ties with the halt's category on both photos
        {"rank": 1, "distance": 37.3, "title": "File:A.jpg", "lat": 50.7905, "lon": 13.2270,
         "categories": ["Gray sky in Saxony", HALT]},
        {"rank": 2, "distance": 37.6, "title": "File:B.jpg", "lat": 50.7900, "lon": 13.2263,
         "categories": ["Gray sky in Saxony", HALT]},
        {"rank": 3, "distance": 39.0, "title": "File:Großraming-Bf-02.jpg", "lat": None,
         "lon": None, "categories": ["Bahnhof Großraming", "Railway stations in Saxony"]},
        {"rank": 4, "distance": 41.0, "title": "File:Bahnhof Kautenbach (102).jpg",
         "lat": 50.7990, "lon": 13.2263, "categories": ["Railway stations in Saxony"]},
        {"rank": 5, "distance": 42.0, "title": "File:Erdmannsdorf.jpg", "lat": 50.8,
         "lon": 13.1, "categories": ["DBAG Class 642", "Haltepunkt Erdmannsdorf-Augustusburg",
                                     "Railway stations in Saxony"]}]

    def test_hits_within_300_m_group_and_farther_ones_do_not(self):
        self.assertGreater(distance_m(50.7905, 13.2270, 50.7990, 13.2263), 900)
        self.assertLess(distance_m(50.7905, 13.2270, 50.7900, 13.2263), 300)
        clusters = wise.cluster_hits(self.ROWS)
        self.assertEqual([(c["count"], c["best_rank"]) for c in clusters],
                         [(2, 1), (1, 4), (1, 5)])
        self.assertEqual(clusters[0]["ranks"], [1, 2])
        self.assertAlmostEqual(clusters[0]["lat"], 50.79025)

    def test_cluster_names_prefer_places_over_topics(self):
        clusters = wise.cluster_hits(self.ROWS)
        self.assertEqual(clusters[0]["name"], HALT)  # not "Gray sky in Saxony"
        # only a topic category: the cleaned file title names the place
        self.assertEqual((clusters[1]["name"], clusters[1]["name_source"]),
                         ("Bahnhof Kautenbach", "title"))
        # two place-like categories once each: the longer, more descriptive one
        self.assertEqual(clusters[2]["name"], "Haltepunkt Erdmannsdorf-Augustusburg")

    def test_topic_categories(self):
        for name in ("Gray sky in Saxony", "Railway stations in Saxony", "Trains in Austria",
                     "Rolling stock of TER Auvergne-Rhône-Alpes", "Transport in Korno",
                     "Track numbered 1 (railway stations in Switzerland)"):
            self.assertTrue(wise.topic_category(name), name)
        for name in (HALT, "Bahnhof Weißenkirchen in der Wachau", "Milik train stop",
                     "Gare de Saint-Rambert-en-Bugey", "Bahnhof Spital am Semmering",
                     "Kirchberg in Tirol", "Tower of London", "Church of St Nicholas",
                     "Port of Hamburg"):
            self.assertFalse(wise.topic_category(name), name)

    def test_place_names_order(self):
        clusters = wise.cluster_hits(self.ROWS)
        names = wise.place_names(clusters, self.ROWS)
        self.assertEqual([(n["name"], n["source"]) for n in names], [
            (HALT, "cluster"),                      # >= 2 geotagged hits
            ("Bahnhof Großraming", "category"),         # rank 3, not geotagged
            ("Bahnhof Kautenbach", "title"),            # rank 4
            ("Haltepunkt Erdmannsdorf-Augustusburg", "category"),
            ("Railway stations in Saxony", "topic"),    # shared region topic, last
            ("Gray sky in Saxony", "topic")])
        self.assertEqual((names[2]["lat"], names[2]["lon"]), (50.7990, 13.2263))
        self.assertNotIn("lat", names[1])

    def test_untagged_cluster_falls_back_to_the_file_title(self):
        rows = [{"rank": 1, "distance": 30.0, "title": "File:Bahnhof Eyach (DB) III.jpg",
                 "lat": 48.4, "lon": 8.7, "categories": []}]
        cluster = wise.cluster_hits(rows)[0]
        self.assertEqual((cluster["name"], cluster["name_source"]), ("Bahnhof Eyach III", "title"))


class TestSearch(unittest.TestCase):
    def _image(self, tmp):
        from PIL import Image
        path = os.path.join(tmp, "q.jpg")
        Image.new("RGB", (40, 30), "green").save(path)
        return path

    def test_end_to_end_with_mocked_services(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = wise.search(self._image(tmp), os.path.join(tmp, "wise"),
                                 query=lambda jpeg, top: REPLY,
                                 fetch=lambda url, params: commons_reply(params))
            with open(os.path.join(tmp, "wise", "wise.json"), encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertFalse([name for name in os.listdir(os.path.join(tmp, "wise"))
                              if name.endswith(".part")])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(saved["status"], "ok")
        self.assertEqual(result["geotagged"], 3)
        top = result["clusters"][0]
        self.assertEqual((top["name"], top["count"], top["best_rank"]), (HALT, 2, 1))
        self.assertEqual(result["place_names"][0]["name"], HALT)
        first = result["rows"][0]
        self.assertNotIn("Photographs taken on 2019-07-05", first["categories"])  # generic
        self.assertEqual(result["rows"][3]["categories"], ["Kautenbach"])  # via redirect
        self.assertIn(HALT, result["table"])
        self.assertIn("UNVERIFIED", result["note"])

    def test_wise_failure_is_reported_and_saved(self):
        def down(jpeg, top):
            raise RuntimeError("request failed after 1 attempts: HTTP Error 502")
        with tempfile.TemporaryDirectory() as tmp:
            result = wise.search(self._image(tmp), tmp, query=down,
                                 fetch=lambda *a: self.fail("no Commons call after a failure"))
            with open(result["json"], encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["status"], "error")
        self.assertEqual(result["status"], "error")
        self.assertIn("502", result["error"])

    def test_bad_json_and_null_results_are_errors(self):
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(util, "http_bytes", return_value=b"<html>busy</html>"):
                self.assertEqual(wise.search(self._image(tmp), tmp)["status"], "error")
            result = wise.search(self._image(tmp), tmp,
                                 query=lambda jpeg, top: {"image_results": None})
        self.assertEqual(result["status"], "error")

    def test_a_commons_failure_keeps_the_rows(self):
        def broken(url, params):
            raise RuntimeError("request failed after 5 tries")
        with tempfile.TemporaryDirectory() as tmp:
            result = wise.search(self._image(tmp), tmp, query=lambda jpeg, top: REPLY,
                                 fetch=broken)
        self.assertEqual(result["status"], "ok")
        self.assertIn("5 tries", result["commons_error"])
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(result["clusters"], [])
        self.assertEqual(result["place_names"][0]["source"], "title")

    def test_default_fetch_is_the_polite_commons_helper(self):
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(util, "polite_json",
                                  side_effect=lambda url, params: commons_reply(params)) as polite:
            result = wise.search(self._image(tmp), tmp, query=lambda jpeg, top: REPLY)
        self.assertEqual(polite.call_count, 1)  # 4 titles: one batch
        self.assertEqual(polite.call_args[0][0], commons.API)
        self.assertEqual(result["clusters"][0]["name"], HALT)


class TestSitesMerge(unittest.TestCase):
    def _save(self, root, data):
        os.makedirs(os.path.join(root, "wise"), exist_ok=True)
        with open(os.path.join(root, "wise", "wise.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def test_each_hit_becomes_a_row_with_its_place_categories(self):
        from geochallenge import sites
        hits = [{"title": "File:Haltepunkt Testau-Kühlmühle.jpg",
                 "categories": [HALT, "Railway stations in Saxony", "Mulde", "x"]},
                {"title": "File:Gone.jpg", "missing": True, "categories": []},
                {"title": "File:Bahnhof Großraming.jpg", "categories": []}, {"title": None}]
        with tempfile.TemporaryDirectory() as tmp:
            self._save(tmp, {"status": "ok", "rows": hits})
            rows = sites._wise_rows(os.path.join(tmp, "sites_wise"))  # sibling ../wise
            self.assertEqual(sites._wise_rows(tmp), rows)          # OUT/wise
            self.assertEqual(len(sites._wise_rows(tmp, limit=1)), 1)
        self.assertEqual(rows, [
            {"title": "File:Haltepunkt Testau-Kühlmühle.jpg",
             "description": HALT + ", Railway stations in Saxony, Mulde", "url": None},
            {"title": "File:Bahnhof Großraming.jpg", "description": None, "url": None}])

    def test_error_results_and_missing_files_give_no_rows(self):
        from geochallenge import sites
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sites._wise_rows(os.path.join(tmp, "sites")), [])
            self._save(tmp, {"status": "error", "error": "down",
                             "rows": [{"title": "File:X.jpg"}]})
            self.assertEqual(sites._wise_rows(os.path.join(tmp, "sites")), [])

    def test_another_photos_results_are_never_mixed_in(self):
        from geochallenge import sites
        from geochallenge.util import file_digest
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "q.jpg")
            with open(image, "wb") as handle:
                handle.write(b"this photo")
            hits = [{"title": "File:Bzučivá zastávka 01.jpg", "categories": []}]
            self._save(tmp, {"status": "ok", "image_sha1": "0" * 40, "rows": hits})
            self.assertEqual(sites._wise_rows(tmp, image), [])
            self._save(tmp, {"status": "ok", "image_sha1": file_digest(image), "rows": hits})
            self.assertEqual(len(sites._wise_rows(tmp, image)), 1)

    def test_a_full_yandex_page_does_not_crowd_out_the_wise_names(self):
        """~200 page phrases used to fill all 30 query slots before any WISE name."""
        from geochallenge import sites
        asked, fetched = [], []

        def geocoder(query):
            asked.append(query)
            if query.startswith("Bzučivá zastávka"):
                return [{"query": query, "lat": 10.0, "lon": 20.0, "source": "test",
                         "label": "Bzučivá zastávka, Test"}]
            return []

        with tempfile.TemporaryDirectory() as tmp:
            self._save(tmp, {"status": "ok", "rows": [
                {"title": "File:Bzučivá zastávka 01.jpg", "categories": []},
                {"title": "File:Bzučivá zastávka 02.jpg", "categories": []}]})
            page = os.path.join(tmp, "page.html")
            towns = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf",
                     "Hotel", "India", "Juliett", "Kilo", "Lima", "Mike", "November"]
            with open(page, "w", encoding="utf-8") as handle:
                handle.write(" ".join(json.dumps({"title": f"{a} {b} railway station"})
                                      for a in towns for b in towns[:5]))  # 70 phrases
            sites.sites(os.path.join(tmp, "q.jpg"), out=os.path.join(tmp, "sites_wise"),
                        page=page, geocoder=geocoder, verify=False,
                        photo_fetcher=lambda site, *a, **k: fetched.append(site["name"]) or [],
                        match=lambda *a, **k: self.fail("no photos, no match"))
        self.assertEqual(sum(1 for query in asked if "railway station" in query), 24)
        self.assertTrue(any(query.startswith("Bzučivá zastávka") for query in asked))
        # two hits name it: support 2, so it passes rank_candidates' support filter
        self.assertTrue(any(name.startswith("Bzučivá") for name in fetched), fetched)


class TestGoogleOnly(unittest.TestCase):
    def test_without_a_yandex_page_google_rows_keep_the_whole_budget(self):
        from geochallenge import sites
        asked = []
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "lens"))
            with open(os.path.join(tmp, "lens", "lens.json"), "w", encoding="utf-8") as handle:
                json.dump({"status": "ok", "rows": [
                    {"title": f"Town{chr(65 + i // 26)}{chr(65 + i % 26)} railway station",
                     "url": "https://example.org/%d" % i} for i in range(40)]}, handle)
            with mock.patch("geochallenge.providers.ris_yandex.search",
                            return_value={"status": "captcha"}):
                sites.sites(os.path.join(tmp, "q.jpg"), out=os.path.join(tmp, "sites"),
                            geocoder=lambda query: asked.append(query) or [],
                            photo_fetcher=lambda *a, **k: [], verify=False,
                            match=lambda *a, **k: self.fail("no photos, no match"))
        self.assertEqual(len(asked), 24 + 8)  # the page's unused 24 plus the extra 8


class TestGeocodeQueries(unittest.TestCase):
    def test_only_commons_file_links_are_looked_up_on_commons(self):
        from geochallenge import sites
        with mock.patch.object(sites, "commons_coords", return_value=[]) as commons, \
                mock.patch.object(sites, "geocode", return_value=[]), \
                mock.patch.object(sites, "wikidata_coords", return_value=[]):
            sites._geocode_queries([{"query": "Bzuciva", "url": "https://www.example.com/x"},
                                    {"query": "Kvikalka", "url": None},
                                    {"query": "Chrupavnik", "url":
                                     "https://commons.wikimedia.org/wiki/File%3AD.jpg"}],
                                   20, cache=mock.Mock())
        self.assertEqual(commons.call_count, 1)

    def test_a_linked_commons_file_keeps_its_geotag_next_to_the_name(self):
        from geochallenge import sites
        tagged = [{"query": "File:P.jpg", "lat": 10.0, "lon": 20.0, "label": "File:P.jpg",
                   "source": "commons"}]
        named = [{"query": "Bzuciva", "lat": 10.1, "lon": 20.1, "label": "Bzuciva",
                  "source": "nominatim"}]
        with mock.patch.object(sites, "commons_coords", return_value=tagged), \
                mock.patch.object(sites, "geocode", return_value=named), \
                mock.patch.object(sites, "wikidata_coords", return_value=[]):
            hits, used = sites._geocode_queries(
                [{"query": "Bzuciva", "url": "https://commons.wikimedia.org/wiki/File:P.jpg"}],
                5, cache=mock.Mock())
        self.assertEqual([hit["source"] for hit in hits], ["commons", "nominatim"])
        self.assertEqual(used, 1)


class TestAgentAndCli(unittest.TestCase):
    def test_registered_but_pruned_from_the_brain_and_outside_the_prelude(self):
        from geochallenge import cli
        from geochallenge.agent import loop
        from geochallenge.agent.registry import (PRUNED, REGISTRY, brain_registry,
                                                 check_command)
        tool = next(t for t in REGISTRY if t.name == "wise")
        self.assertEqual(tool.render("q.jpg", "out"), "wise q.jpg --out out/wise")
        self.assertIn("UNVERIFIED", tool.purpose)
        self.assertIn("wise", PRUNED)  # measured: median 2563 km on 64 street photos
        self.assertNotIn("wise", [t.name for t in brain_registry()])
        self.assertNotIn("wise", [t.name for t in brain_registry(vision=False)])
        self.assertIsNotNone(check_command("wise q.jpg --out out/wise",
                                           brain_registry())[1])
        self.assertNotIn("wise", loop.PRELUDE_TOOLS)
        prelude = cli.build_parser().parse_args(["agent", "q.jpg", "--out", "o"]).prelude
        self.assertNotIn("wise", prelude.split(","))

    def test_cli_parses_and_prints_a_compact_view(self):
        from geochallenge import cli
        args = cli.build_parser().parse_args(["wise", "q.jpg", "--out", "o", "--top", "30"])
        self.assertIs(args.func, cli.cmd_wise)
        self.assertEqual(args.top, 30)
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "q.jpg")
            from PIL import Image
            Image.new("RGB", (40, 30), "green").save(image)
            real_search = wise.search
            with mock.patch.object(wise, "search", side_effect=lambda img, out, top: real_search(
                    img, out, top=top, query=lambda jpeg, n: REPLY,
                    fetch=lambda url, params: commons_reply(params))):
                view, text = cli.cmd_wise(cli.build_parser().parse_args(
                    ["wise", image, "--out", tmp]))
        self.assertEqual(view["status"], "ok")
        self.assertEqual(list(view)[:2], ["table", "status"])  # table first for summaries
        self.assertEqual(view["place_names"][0], HALT)
        self.assertEqual(text, view["table"])
        self.assertNotIn("categories", view["rows"][0])  # full rows stay in wise.json

    def test_cli_reports_an_error_without_rows(self):
        from geochallenge import cli
        with mock.patch.object(wise, "search", return_value={
                "status": "error", "engine": "wise", "error": "HTTP 502", "json": "x"}):
            view, text = cli.cmd_wise(cli.build_parser().parse_args(["wise", "q.jpg",
                                                                     "--out", "o"]))
        self.assertEqual(view, {"status": "error", "engine": "wise", "error": "HTTP 502",
                                "json": "x"})
        self.assertIsNone(text)


if __name__ == "__main__":
    unittest.main()
