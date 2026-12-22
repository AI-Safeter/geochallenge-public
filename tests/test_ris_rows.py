"""ris --match: the top similar-image rows downloaded, ranked, verified and read (offline).

Every place, street and host here is made up; nothing touches the network, the matcher
or a geocoder (fakes stand in for all three).
"""
import html
import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from geochallenge import ris_rows
from geochallenge.agent.loop import (_lead_location, budget_final, evidence_from,
                                     run_agent, summarize, text_clues, validate_final,
                                     RunFiles)
from geochallenge.providers.ris_yandex import similar_rows
from geochallenge.ris_rows import (download_rows, host_word, match_rows, place_queries,
                                   url_words)

SLUG_URL = ("https://img.example.ru/cache/cian/97/231/141/"
            "kvartira-testgorod-12-y-primernoy-brigady-ulica-1411327928_1200_800_p.jpg")
STREET = "ул 12 Примерной бригады"
CITY = "Примерск"
LABEL = "улица 12-й Примерной Бригады, Новый район, Примерск, Примерская область, Россия"
PLACE = (61.2345, 101.5432)


def image_bytes(fmt="JPEG", size=(200, 150), orientation=None):
    from PIL import Image
    image = Image.new("RGB", size, (120, 80, 40))
    buffer = io.BytesIO()
    if orientation:
        exif = Image.Exif()
        exif[274] = orientation
        image.save(buffer, fmt, exif=exif)
    else:
        image.save(buffer, fmt)
    return buffer.getvalue()


def yandex_page(thumbs, sites=()):
    """A results page as Yandex serves it: the state JSON HTML-escaped in an attribute."""
    state = {"cbirSimilar": {"thumbs": [
        {"imageUrl": f"//avatars.example.net/i?id={index}", "width": 427, "height": 320,
         "title": title, "linkUrl": "/images/search?url=x&img_url="
                                    + urllib.parse.quote(url, safe="") + "&cbir_page=similar"}
        for index, (url, title) in enumerate(thumbs)]},
        "cbirSites": {"sites": [
            {"title": title, "description": description, "domain": domain,
             "url": page + "?utm_medium=organic&utm_source=yandexsmartcamera&id=7",
             "originalImage": {"url": url}}
            for url, page, domain, title, description in sites]}}
    return ('<html><body><div data-state="' + html.escape(json.dumps(state, ensure_ascii=False))
            + '"></div></body></html>')


def fake_fetch(responses):
    calls = []

    def fetch(url):
        calls.append(url)
        value = responses[url]
        if isinstance(value, Exception):
            raise value
        return value
    fetch.calls = calls
    return fetch


def row_number(path):
    return int(os.path.basename(path).split("_")[1])


def fake_matcher(frac50):
    """match(): dense rows sorted by score, as vmatch returns them."""
    def matcher(_query, paths):
        rows = [{"image": path, "vpr_similarity": 0.3, "frac50": frac50[row_number(path)],
                 "frac90": frac50[row_number(path)] / 4, "score": frac50[row_number(path)],
                 "verdict": "candidate", "backend": "auto"} for path in paths]
        return sorted(rows, key=lambda row: -row["score"])
    matcher.calls = []
    return matcher


def fake_verifier(same, calls):
    def verifier(_query, path):
        calls.append(row_number(path))
        passed = row_number(path) in same
        return {"same_place": passed, "frac50": 0.1 if passed else 0.0005,
                "band": "same" if passed else "noise",
                "reasons": [] if passed else ["low confident-certainty fraction"]}
    return verifier


def fake_geocoder(answers, calls=None):
    def geocoder(query):
        if calls is not None:
            calls.append(query)
        return answers.get(query, [])
    return geocoder


HIT = {"lat": PLACE[0], "lon": PLACE[1], "label": LABEL, "source": "nominatim",
       "class": "highway", "type": "tertiary"}


class TestUrlWords(unittest.TestCase):
    def test_transliterated_slug_keeps_place_words(self):
        self.assertEqual(url_words(SLUG_URL),
                         ["testgorod", "12", "y", "primernoy", "brigady", "ulica"])

    def test_cyrillic_slug_is_decoded_and_kept(self):
        url = ("https://cdn.example.ru/foto/"
               + urllib.parse.quote("улица-примерная-5") + "/img.jpg")
        self.assertEqual(url_words(url), ["улица", "примерная", "5"])

    def test_ids_sizes_and_hashes_are_dropped(self):
        for url in ("https://img.example.ru/c960x640q80/vitrina/owner/07/2d/"
                    "072db03b0166480b97c54560191dc10f.jpg",
                    "https://93.img.example.st/image/1/1.QmZxTvKpLrWa8Yb2Nc4Df-.zYxWvUtSr"
                    "QpOnMlKjIh0g9f",
                    "https://shop.example.ru/wp-content/uploads/2022/08/20220825_160210.jpg",
                    "https://files.example.media/7ac5ee5bc40822717f4f285a2bd50e36a926503b/"
                    "c:1500:1125:nowe:0:0/721bebfe84ed2eb93ec34ec82d226785.webp"):
            self.assertEqual(url_words(url), [], url)

    def test_page_url_words_lead_with_a_city_host(self):
        page = "https://testgorod.example.ru/ul-12-primernoy/26/sale-flat/newbuild/two-rooms"
        self.assertEqual(url_words(page, with_host=True),
                         ["testgorod", "ul", "12", "primernoy"])
        self.assertEqual(host_word(page), "testgorod")
        self.assertIsNone(host_word("https://img.example.ru/a.jpg"))
        self.assertIsNone(host_word("https://i4.example.ru/a.jpg"))
        self.assertIsNone(host_word("https://example.ru/a.jpg"))


class TestPlaceQueries(unittest.TestCase):
    def test_city_first_address_gives_street_with_city_then_alone(self):
        queries = place_queries({"description": f"{CITY}, ул. 12 Примерной бригады, "
                                                f"д. 26, 80 м2, 2/9 этаж"})
        self.assertEqual(queries[:2], [f"{STREET}, {CITY}", STREET])

    def test_address_marker_comes_first(self):
        title = (f"Купить 2-комнатную квартиру, 63.19 м² по адресу {CITY}, Новый м-н, "
                 "12 Примерной Бригады улица, 26, 2 этаж")
        queries = place_queries({"title": title,
                                 "description": "На улице Тестовой рядом парк"})
        self.assertEqual(queries[0], f"12 Примерной Бригады улица, {CITY}")
        self.assertIn("улица Тестовой", queries)

    def test_inflected_street_word_is_folded(self):
        queries = place_queries({"title": "Апартаменты на улице Примерной в Примерске"})
        self.assertEqual(queries, ["улица Примерной"])

    def test_listing_prose_is_not_a_street(self):
        self.assertEqual(place_queries({"description": "Этаж:2. Площадь кухни:14 м²."}), [])

    def test_slug_words_reach_the_geocoder(self):
        row = {"description": f"{CITY}, ул. 12 Примерной бригады, д. 26",
               "title": "Продажа: улица Новая; проспект Тестовый",
               "slug": "testgorod 12 y primernoy brigady ulica"}
        queries = place_queries(row)
        self.assertEqual(len(queries), 4)
        self.assertEqual(queries[-1], "testgorod 12 y primernoy brigady ulica")


class TestSimilarRows(unittest.TestCase):
    def test_thumb_titles_and_the_page_that_uses_the_image(self):
        page = yandex_page(
            [(SLUG_URL, "Объявление - продажа квартиры"),
             ("https://cdn.example.org/p/1.webp", "Новости")],
            [(SLUG_URL, "https://testgorod.example.ru/view/76/", "testgorod.example.ru",
              "Объявление", f"{CITY}, ул. 12 Примерной бригады, д. 26")])
        rows = similar_rows(page)
        self.assertEqual([row["url"] for row in rows],
                         [SLUG_URL, "https://cdn.example.org/p/1.webp"])
        self.assertEqual(rows[0]["title"], "Объявление - продажа квартиры")
        self.assertEqual(rows[0]["page"], "https://testgorod.example.ru/view/76/?id=7")
        self.assertIn(CITY, rows[0]["description"])
        self.assertIsNone(rows[1]["page"])

    def test_without_the_similar_block_the_img_url_links(self):
        page = ('<a href="/images/search?img_url=https%3A%2F%2Fa.example.org%2F1.jpg&x=1">'
                '</a><a href="/images/search?img_url=https%3A%2F%2Fb.example.org%2F2.jpg">')
        rows = similar_rows(page)
        self.assertEqual([row["url"] for row in rows],
                         ["https://a.example.org/1.jpg", "https://b.example.org/2.jpg"])
        self.assertIsNone(rows[0]["title"])


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def test_saved_upright_webp_converted_failures_recorded(self):
        from PIL import Image
        urls = {1: "https://a.example.org/1.jpg", 2: "https://b.example.org/2.webp",
                3: "https://c.example.org/3.jpg", 4: "https://d.example.org/4.jpg",
                5: "https://e.example.org/5.jpg", 6: "https://f.example.org/6.png",
                7: "//no-scheme.example.org/7.jpg"}
        fetch = fake_fetch({
            urls[1]: image_bytes(),
            urls[2]: image_bytes("WEBP"),
            urls[3]: urllib.error.HTTPError(urls[3], 404, "Not Found", None, None),
            urls[4]: b"<html><body>gone</body></html>",
            urls[5]: image_bytes(size=(200, 100), orientation=6),
            urls[6]: image_bytes("PNG", size=(10, 10))})
        rows = [{"row": number, "url": url} for number, url in urls.items()]
        download_rows(rows, self.folder, fetch=fetch)
        by = {row["row"]: row for row in rows}
        self.assertTrue(by[1]["file"].endswith(".jpg"))
        self.assertEqual(os.path.dirname(by[1]["file"]), self.folder)
        with Image.open(by[2]["file"]) as image:
            self.assertEqual(image.format, "JPEG")  # WebP re-encoded for the matcher
        self.assertTrue(by[2]["file"].endswith(".jpg"))
        self.assertEqual(by[3]["error"], "HTTP 404")
        self.assertTrue(by[4]["error"].startswith("not an image"))
        with Image.open(by[5]["file"]) as image:
            self.assertEqual(image.size, (100, 200))  # Orientation 6 turned upright
        self.assertTrue(by[6]["error"].startswith("too small"))
        self.assertEqual(by[7]["error"], "not an http(s) URL")
        for number in (3, 4, 6, 7):
            self.assertNotIn("file", by[number])
        # a rerun reuses the saved files: no second download
        again = [{"row": 1, "url": urls[1]}]
        download_rows(again, self.folder, fetch=fake_fetch({}))
        self.assertEqual(again[0]["file"], by[1]["file"])

    def test_a_raising_fetch_is_recorded_not_raised(self):
        def fetch(_url):
            raise RuntimeError("request failed after 2 tries: https://a.example.org/1.jpg "
                               "(timed out)")
        rows = [{"row": 1, "url": "https://a.example.org/1.jpg"}]
        download_rows(rows, self.folder, fetch=fetch)
        self.assertEqual(rows[0]["error"], "timed out")


def six_rows():
    """Six similar-image rows: rows 2-3 carry a geocodable address, 5 has no text."""
    rows = [{"url": f"https://img{n}.example.org/p/{n}.jpg", "title": None,
             "description": None, "page": None} for n in range(1, 7)]
    rows[1].update(url=SLUG_URL, description=f"{CITY}, ул. 12 Примерной бригады, д. 26")
    rows[2].update(title=f"Квартира по адресу {CITY}, ул. 12 Примерной бригады, 4")
    return rows


FRAC50 = {1: 0.0008, 2: 0.24, 3: 0.16, 4: 0.13, 5: 0.084, 6: 0.042}


class TestMatchRows(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.fetch = fake_fetch({row["url"]: image_bytes() for row in six_rows()})

    def run_rows(self, **kw):
        verified = []
        options = dict(fetch=self.fetch, matcher=fake_matcher(FRAC50),
                       verifier=fake_verifier({2, 3, 5}, verified),
                       geocoder=fake_geocoder({f"{STREET}, {CITY}": [HIT]}))
        options.update(kw)
        return match_rows("query.jpg", six_rows(), self.out, **options), verified

    def test_ranked_verified_and_placed(self):
        result, verified = self.run_rows()
        rows = {row["row"]: row for row in result["rows"]}
        self.assertTrue(all(os.path.dirname(row["file"]) == os.path.join(self.out, "rows")
                            for row in result["rows"]))
        # verify_pair on the best four above the noise level, best first
        self.assertEqual(verified, [2, 3, 4, 5])
        self.assertNotIn("same_place", rows[1])  # noise: never verified
        self.assertNotIn("same_place", rows[6])  # fifth above noise: over the cap
        self.assertEqual([rows[n]["same_place"] for n in (2, 3, 4, 5)],
                         [True, True, False, True])
        # rows 2 and 3 geocode to one place: one lead; row 5 has no text: no coordinates
        self.assertEqual(len(result["leads"]), 1)
        lead = result["leads"][0]
        self.assertEqual((lead["lat"], lead["lon"]), PLACE)
        self.assertEqual(lead["rows"], [2, 3])
        self.assertEqual(lead["query"], f"{STREET}, {CITY}")
        self.assertNotIn("place", rows[5])
        self.assertEqual(result["counts"]["same_place"], 3)
        self.assertIn("total", result["timings"])

    def test_a_page_of_matches_on_vehicles_does_not_keep_sites_from_running(self):
        from geochallenge.agent.loop import sites_skip_reason
        for band, skipped in (("vehicle", False), ("diffuse", True)):
            result, _verified = self.run_rows(verifier=lambda _q, _p, band=band: {
                "same_place": False, "band": band, "reasons": ["diffuse match"]})
            ris = {"status": "ok", "page": "p.html", "counts": result["counts"],
                   "top": result["rows"]}
            self.assertEqual(sites_skip_reason({"ris": ris}) is not None, skipped, band)

    def test_table_puts_same_place_rows_first(self):
        result, _verified = self.run_rows()
        lines = result["table"].splitlines()
        header = next(index for index, line in enumerate(lines) if line.startswith("row"))
        body = [line for line in lines[header + 1:] if line[:3].strip().isdigit()]
        self.assertEqual([int(line[:3]) for line in body], [2, 3, 5, 4, 6, 1])
        self.assertIn("yes", body[0])
        self.assertIn("testgorod 12 y primernoy brigady ulica", body[0])
        self.assertIn(f"-> {PLACE[0]:.4f},{PLACE[1]:.4f}", body[0])
        self.assertIn(" no ", body[3])
        self.assertIn("lead: rows 2,3", result["table"])

    def test_matcher_error_is_recorded_never_fatal(self):
        verified = []
        result, _ = self.run_rows(matcher=lambda _q, _p: {"error": "worker died"},
                                  verifier=fake_verifier({2}, verified))
        self.assertEqual(verified, [])
        self.assertEqual(result["leads"], [])
        self.assertTrue(any(error.startswith("matcher: worker died")
                            for error in result["errors"]))
        self.assertIn("errors: matcher: worker died", result["table"])
        self.assertEqual(result["counts"]["downloaded"], 6)

    def test_a_spent_budget_still_verifies_the_best_row_and_keeps_the_ranking(self):
        # a user photo (2026-12-17): 515 s waiting for the GPU spent the budget, and the
        # best row, the very spot, went unverified
        result, verified = self.run_rows(budget_s=0)
        self.assertEqual(verified, [2])
        self.assertEqual(result["counts"]["matched"], 6)
        self.assertTrue(any("verify skipped for row 3: step budget" in error
                            for error in result["errors"]))
        self.assertIn("0.2400", result["table"])

    def test_unscored_verify_is_neither_pass_nor_fail(self):
        def broken(_query, _path):
            return {"same_place": False, "frac50": 0.0, "band": "noise",
                    "reasons": ["backend error: worker exited"]}
        result, _ = self.run_rows(verifier=broken)
        rows = {row["row"]: row for row in result["rows"]}
        self.assertIsNone(rows[2]["same_place"])
        self.assertIn("worker exited", rows[2]["verify_error"])
        self.assertEqual(result["leads"], [])

    def test_ungeocodable_or_ambiguous_text_gives_no_lead(self):
        far = dict(HIT, lat=40.0, lon=20.0)
        result, _ = self.run_rows(geocoder=fake_geocoder({f"{STREET}, {CITY}": [HIT, far]}))
        self.assertEqual(result["leads"], [])
        rows = {row["row"]: row for row in result["rows"]}
        self.assertTrue(any("ambiguous" in miss for miss in rows[2]["place_misses"]))

    def test_label_that_shares_no_word_is_refused(self):
        stray = dict(HIT, label="Северный проезд, Другой город, Россия")
        result, _ = self.run_rows(geocoder=fake_geocoder({f"{STREET}, {CITY}": [stray]}))
        self.assertEqual(result["leads"], [])

    def test_a_street_without_a_town_needs_a_second_row(self):
        street = "проспект Тестовый"
        hit = dict(HIT, label=f"{street}, Примерск, Россия")
        near = dict(hit, lat=PLACE[0] + 0.01)  # 1 km on: one town, not ambiguous
        lone = [{"row": 1, "same_place": True, "score": 0.3, "queries": [street]},
                {"row": 2, "same_place": True, "score": 0.2, "queries": ["junk"]}]
        geocoder = fake_geocoder({street: [hit, near]})
        ris_rows.resolve_rows(lone, geocoder)
        self.assertEqual(lone[0]["place"]["lat"], PLACE[0])  # placed in the table...
        self.assertFalse(lone[0]["place"]["with_city"])
        self.assertEqual(ris_rows.leads_from(lone), [])      # ...but no lead
        self.assertIn("(no town)", ris_rows.format_table(
            [dict(lone[0], file="f", domain="example.org", text=street)], "s"))
        pair = [dict(lone[0], place=None), {"row": 2, "same_place": True, "score": 0.2,
                                            "queries": [street]}]
        ris_rows.resolve_rows(pair, geocoder)
        self.assertEqual([lead["rows"] for lead in ris_rows.leads_from(pair)], [[1, 2]])

    def test_a_match_refused_for_its_vehicle_says_so_in_the_table(self):
        row = {"row": 1, "file": "f", "domain": "example.org", "text": "A bus",
               "frac50": 0.05, "same_place": False}
        self.assertIn("no   (on a vehicle) A bus",
                      ris_rows.format_table([dict(row, band="vehicle")], "s"))
        self.assertIn("no   A bus", ris_rows.format_table([dict(row, band="weak")], "s"))

    def test_junk_text_of_the_best_row_cannot_spend_the_budget(self):
        calls = []
        rows = [{"row": 1, "same_place": True, "score": 0.3,
                 "queries": ["junk one", "junk two", "junk three"]},
                {"row": 2, "same_place": True, "score": 0.2,
                 "queries": [f"{STREET}, {CITY}"]}]
        used = ris_rows.resolve_rows(rows, fake_geocoder({f"{STREET}, {CITY}": [HIT]},
                                                         calls), lookups=2)
        self.assertEqual(calls, ["junk one", f"{STREET}, {CITY}"])
        self.assertEqual(used, 2)
        self.assertEqual((rows[1]["place"]["lat"], rows[1]["place"]["lon"]), PLACE)
        self.assertIn("junk two: lookup budget spent", rows[0]["place_misses"])

    def test_geocoder_calls_are_capped(self):
        calls = []
        result, _ = self.run_rows(geocoder=fake_geocoder({}, calls))
        self.assertLessEqual(len(calls), ris_rows.GEOCODE_LOOKUPS)
        self.assertEqual(len(calls), len(set(calls)))  # a shared query is asked once
        self.assertEqual(result["leads"], [])


class TestRisCommandShape(unittest.TestCase):
    """cmd_ris on a saved page: the old shape without --match, the table first with it."""

    def setUp(self):
        from types import SimpleNamespace
        self.folder = tempfile.mkdtemp()
        rows = six_rows()
        page = os.path.join(self.folder, "page.html")
        with open(page, "w", encoding="utf-8") as handle:
            handle.write(yandex_page([(row["url"], row["title"] or "Объявление")
                                      for row in rows]))
        self.args = SimpleNamespace(image="query.jpg", out=os.path.join(self.folder, "ris"),
                                    page=page, max_images=12, backend="auto",
                                    no_geocode=True, match=False)

    def test_without_match_the_old_shape(self):
        from geochallenge.cli import cmd_ris
        result, _text = cmd_ris(self.args)
        self.assertEqual(list(result), ["status", "page", "rows", "row_details",
                                        "name_frequencies", "candidate_places",
                                        "downloaded", "top"])
        self.assertEqual((result["downloaded"], result["top"]), (0, []))

    def test_with_match_the_table_leads(self):
        from geochallenge import cli
        self.args.match = True
        seen = {}

        def fake_match_rows(image, rows, out, **kw):
            seen.update(image=image, urls=[row["url"] for row in rows], out=out, **kw)
            return {"rows": [], "leads": [], "table": "ris rows matched: 0/0", "counts":
                    {"downloaded": 0}, "errors": [], "timings": {}}
        with mock.patch.object(ris_rows, "match_rows", fake_match_rows):
            result, _text = cli.cmd_ris(self.args)
        self.assertEqual(list(result)[:4], ["status", "page", "rows", "table"])
        self.assertEqual(list(result)[-1], "row_details")
        self.assertEqual(seen["urls"], [row["url"] for row in six_rows()])
        self.assertEqual((seen["limit"], seen["geocode"]), (12, False))


COMMONS = "https://upload.wikimedia.org/wikipedia/commons"


class TestCommonsRows(unittest.TestCase):
    def test_a_commons_image_url_names_its_file(self):
        self.assertEqual(ris_rows.commons_file(f"{COMMONS}/6/67/Fortville_ramparts_tower.jpg"),
                         "File:Fortville ramparts tower.jpg")
        self.assertEqual(ris_rows.commons_file(
            f"{COMMONS}/thumb/6/67/Fortville_%C3%A9cho.jpg/1200px-Fortville_%C3%A9cho.jpg"),
            "File:Fortville écho.jpg")
        for url in ("https://img1.example.org/p/1.jpg",
                    "https://upload.wikimedia.org/wikipedia/en/6/67/Local_file.jpg", None):
            self.assertIsNone(ris_rows.commons_file(url))

    def test_a_spent_budget_still_places_a_passing_commons_file_by_its_geotag(self):
        rows = [{"row": 7, "url": f"{COMMONS}/6/67/Fortville_tower.jpg", "title": None,
                 "description": None, "page": None}]
        verified = []
        with mock.patch("geochallenge.sites.commons_coords",
                        return_value=[{"lat": 10.5, "lon": 20.25, "source": "commons"}]):
            result = match_rows("query.jpg", rows, tempfile.mkdtemp(), budget_s=0,
                                fetch=fake_fetch({rows[0]["url"]: image_bytes()}),
                                matcher=lambda _q, paths: [{"image": paths[0], "frac50": 0.2,
                                                            "score": 0.2}],
                                verifier=lambda _q, _p: {"same_place": True, "band": "same"},
                                geocoder=fake_geocoder({}))
        self.assertEqual([(lead["lat"], lead["lon"], lead["rows"]) for lead in result["leads"]],
                         [(10.5, 20.25, [7])])  # the page's row number kept as well

    def test_a_raster_original_is_fetched_and_the_thumbnail_is_the_fallback(self):
        thumb = f"{COMMONS}/thumb/6/67/Fortville_tower.jpg/240px-Fortville_tower.jpg"
        original = f"{COMMONS}/6/67/Fortville_tower.jpg"
        svg = f"{COMMONS}/thumb/1/1a/Fortville_map.svg/1280px-Fortville_map.svg.png"
        self.assertEqual(ris_rows.commons_original(thumb), original)
        self.assertEqual(ris_rows.commons_original(svg), svg)  # no raster original
        fetch = fake_fetch({original: ValueError("too large"), thumb: image_bytes()})
        rows = download_rows([{"row": 1, "url": thumb}], tempfile.mkdtemp(), fetch=fetch)
        self.assertTrue(rows[0].get("file"), rows[0])
        self.assertEqual(fetch.calls, [original, thumb])

    def test_a_commons_thumbnail_is_downloaded_from_its_original_file(self):
        # Wikimedia refuses non-standard thumbnail widths (HTTP 400, 2026), and a standard
        # width wider than the original is a 404: the original always exists
        thumb = f"{COMMONS}/thumb/6/67/Fortville_tower.jpg/240px-Fortville_tower.jpg"
        fetch = fake_fetch({f"{COMMONS}/6/67/Fortville_tower.jpg": image_bytes()})
        rows = download_rows([{"row": 1, "url": thumb}], tempfile.mkdtemp(), fetch=fetch)
        self.assertTrue(rows[0].get("file"), rows[0])
        self.assertEqual(fetch.calls, [f"{COMMONS}/6/67/Fortville_tower.jpg"])

    def test_a_passing_commons_file_is_placed_by_its_own_geotag(self):
        rows = [{"url": f"{COMMONS}/6/67/Fortville_tower.jpg", "title": None,
                 "description": None, "page": None},
                {"url": f"{COMMONS}/6/68/Glenmoor_road.jpg", "title": None,
                 "description": None, "page": None}]
        geotags = {"File:Fortville tower.jpg": [{"lat": 10.5, "lon": 20.25, "source": "commons",
                                                 "label": "File:Fortville tower.jpg"}]}
        verified = []
        with mock.patch("geochallenge.sites.commons_coords",
                        side_effect=lambda title: geotags.get(title, [])):
            result = match_rows("query.jpg", rows, tempfile.mkdtemp(),
                                fetch=fake_fetch({row["url"]: image_bytes() for row in rows}),
                                matcher=fake_matcher({1: 0.2, 2: 0.1}),
                                verifier=fake_verifier({1, 2}, verified),
                                geocoder=fake_geocoder({}))
        self.assertEqual(len(result["leads"]), 1)  # row 2 has no geotag and no town
        lead = result["leads"][0]
        self.assertEqual((lead["lat"], lead["lon"], lead["rows"], lead["source"]),
                         (10.5, 20.25, [1], "commons"))
        from geochallenge.agent import loop
        record = loop._ris_records({"leads": result["leads"], "top": result["rows"]})[0]
        self.assertIn("placed by the Commons file's own geotag", record["detail"])
        self.assertNotIn("page text", loop._gap(record))

    def test_without_match_the_commons_rows_on_top_are_checked(self):
        from types import SimpleNamespace
        from geochallenge import cli
        urls = [f"https://img{n}.example.org/p/{n}.jpg" for n in range(1, 30)]
        for n in (2, 4, 5, 6, 25):  # page rows that are Commons files
            urls[n - 1] = f"{COMMONS}/thumb/1/1{n}/Fortville_{n}.jpg/500px-Fortville_{n}.jpg"
        folder = tempfile.mkdtemp()
        page = os.path.join(folder, "page.html")
        with open(page, "w", encoding="utf-8") as handle:
            handle.write(yandex_page([(url, "Fortville") for url in urls]))
        args = SimpleNamespace(image="query.jpg", out=os.path.join(folder, "ris"), page=page,
                               max_images=12, backend="auto", no_geocode=True, match=False)
        seen = {}

        def fake_match_rows(image, rows, out, **kw):
            seen.update(rows=[row["row"] for row in rows], **kw)
            return {"rows": rows, "leads": [], "table": "ris rows matched: 3/3",
                    "counts": {"downloaded": 3}, "errors": [], "timings": {}}
        with mock.patch.object(ris_rows, "match_rows", fake_match_rows):
            result, _text = cli.cmd_ris(args)
        self.assertEqual(seen["rows"], [2, 4, 5][:ris_rows.COMMONS_MAX])
        self.assertEqual(list(result)[:3], ["status", "page", "table"])
        self.assertNotIn("counts", result)  # the page as a whole was not matched
        self.assertEqual([row["row"] for row in result["top"]], seen["rows"])

    def commons_page(self, commons_rows):
        from types import SimpleNamespace
        urls = [f"https://img{n}.example.org/p/{n}.jpg" for n in range(1, 30)]
        for n in commons_rows:
            urls[n - 1] = f"{COMMONS}/1/1{n}/Fortville_{n}.jpg"
        folder = tempfile.mkdtemp()
        page = os.path.join(folder, "page.html")
        with open(page, "w", encoding="utf-8") as handle:
            handle.write(yandex_page([(url, "Fortville") for url in urls]))
        return SimpleNamespace(image="query.jpg", out=os.path.join(folder, "ris"), page=page,
                               max_images=12, backend="auto", no_geocode=True, match=False)

    def test_a_commons_row_below_the_top_ten_is_not_checked(self):
        from geochallenge import cli
        seen = {}

        def fake_match_rows(image, rows, out, **kw):
            seen["rows"] = [row["row"] for row in rows]
            return {"rows": rows, "leads": [], "table": "t", "counts": {"downloaded": 1},
                    "errors": [], "timings": {}}
        with mock.patch.object(ris_rows, "match_rows", fake_match_rows):
            cli.cmd_ris(self.commons_page([2, 11]))
        self.assertEqual(seen["rows"], [2])

    def test_a_failing_commons_check_keeps_the_plain_result(self):
        from geochallenge import cli

        def broken(*_args, **_kw):
            raise RuntimeError("matcher worker died")
        with mock.patch.object(ris_rows, "match_rows", broken):
            result, _text = cli.cmd_ris(self.commons_page([2]))
        self.assertEqual((result["status"], result["rows"]), ("ok", 29))
        self.assertIn("candidate_places", result)
        self.assertIn("matcher worker died", result["errors"][0])


def ris_result(leads, top):
    return {"status": "ok", "page": "OUT/ris/page.html", "rows": 55, "table": "t",
            "leads": leads, "top": top}


LEAD = {"place": "улица 12-й Примерной Бригады", "lat": PLACE[0], "lon": PLACE[1],
        "label": LABEL, "query": f"{STREET}, {CITY}", "rows": [2, 3], "best_frac50": 0.24}
TOP = [{"row": 2, "same_place": True}, {"row": 3, "same_place": True},
       {"row": 5, "same_place": True}]


class TestRisEvidence(unittest.TestCase):
    def test_geocoded_same_place_rows_are_a_lead_never_a_confirmation(self):
        found = evidence_from("ris q.jpg --out o/ris --match", ris_result([LEAD], TOP))
        self.assertEqual([record["kind"] for record in found], ["ris_match_lead"])
        self.assertEqual((found[0]["lat"], found[0]["lon"]), PLACE)
        self.assertIn("not a confirmation", found[0]["detail"])
        claim = {"verdict": "CONFIRMED",
                 "location": {"name": "x", "lat": PLACE[0], "lon": PLACE[1]}}
        final = validate_final(claim, found, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), PLACE)
        self.assertIn("unverified page text", final["missing"])
        self.assertEqual(budget_final(found, [])["verdict"], "LEAD")

    def test_no_coordinates_without_geocoded_text(self):
        self.assertEqual(evidence_from("ris q.jpg --match", ris_result([], TOP)), [])
        unplaced = dict(LEAD, lat=None, lon=None)
        self.assertEqual(evidence_from("ris q.jpg --match", ris_result([unplaced], TOP)), [])

    def test_a_lead_without_a_same_place_row_is_dropped(self):
        top = [{"row": 2, "same_place": False}, {"row": 3}]
        self.assertEqual(evidence_from("ris q.jpg --match", ris_result([LEAD], top)), [])

    def test_ranked_between_accepted_references_and_a_site_margin(self):
        ris = {"kind": "ris_match_lead", "place": "R", "lat": 10.0, "lon": 10.0}
        corridor = {"kind": "corridor_lead", "place": "C", "lat": 20.0, "lon": 20.0}
        verify = {"kind": "verify_lead", "place": "V", "lat": 25.0, "lon": 25.0}
        margin = {"kind": "site_margin", "place": "M", "lat": 30.0, "lon": 30.0}
        for later in (corridor, verify):  # ris runs first in the prelude: still loses
            location, _ = _lead_location({}, [], [ris, later])
            self.assertEqual(location["lat"], later["lat"])
        location, _ = _lead_location({}, [], [margin, ris])
        self.assertEqual(location["lat"], 10.0)

    def test_ris_on_another_image_says_nothing_about_the_query(self):
        folder = tempfile.mkdtemp()
        query = os.path.join(folder, "q.jpg")
        other = os.path.join(folder, "other.jpg")
        for path, color in ((query, 10), (other, 200)):
            from PIL import Image
            Image.new("RGB", (80, 80), (color, color, color)).save(path)
        files = RunFiles(query, folder)
        found = evidence_from(f"ris {other} --out {folder}/ris2 --match",
                              ris_result([LEAD], TOP), files=files)
        self.assertEqual([record["kind"] for record in found], ["not_query_image"])
        found = evidence_from(f"ris {query} --out {folder}/ris --match",
                              ris_result([LEAD], TOP), files=files)
        self.assertEqual([record["kind"] for record in found], ["ris_match_lead"])

    def test_geocoded_leads_are_text_clues_for_a_solve_box(self):
        clues = text_clues("ris q.jpg --match", ris_result([LEAD], TOP))
        self.assertIn({"source": "ris_rows", "name": LEAD["query"],
                       "lat": PLACE[0], "lon": PLACE[1]}, clues)


def long_rows(count=12):
    """Realistic rows: long CDN URLs, long listing titles; the matches sit low in the list."""
    rows = []
    for n in range(1, count + 1):
        rows.append({"url": f"https://cdn{n}.static-images.example.org/vitrina/owner/{n:02x}/"
                            f"{n:02x}/{'%032x' % (n * 7919)}.jpg?{n * 1748513025}",
                     "title": f"Купить {n}-комнатную квартиру, {40 + n}.5 м² в жилом комплексе "
                              f"номер {n} - продажа квартир, цены, планировки и фото",
                     "description": None, "page": None})
    rows[8].update(url=SLUG_URL, description=f"{CITY}, ул. 12 Примерной бригады, д. 26")
    rows[10]["title"] = f"Квартира по адресу {CITY}, ул. 12 Примерной бригады, 4"
    return rows


LONG_FRAC50 = {n: 0.0001 * n for n in range(1, 13)}  # noise level, at most 0.001
LONG_FRAC50.update({9: 0.21, 11: 0.12, 12: 0.05})


class TestRisPrelude(unittest.TestCase):
    """The agent prelude runs ris --match; the brain reads the table inside the cut."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.out = os.path.join(self.folder, "agent")
        self.image = os.path.join(self.folder, "query.jpg")
        with open(self.image, "wb") as handle:
            handle.write(image_bytes(size=(320, 240)))
        rows = long_rows()
        self.page = yandex_page([(row["url"], row["title"]) for row in rows],
                                [(rows[8]["url"], "https://testgorod.example.ru/view/1/",
                                  "testgorod.example.ru", "Объявление", rows[8]["description"])])
        self.fetch = fake_fetch({row["url"]: image_bytes() for row in rows})

    def fake_search(self, _image, out_dir, *args, **kw):
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "page.html")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.page + "".join(
                f'<a href="/images/search?img_url={urllib.parse.quote(row["url"], safe="")}">'
                for row in long_rows()) * 4)
        return {"status": "ok", "page": path}

    def test_the_prelude_runs_ris_without_the_matcher(self):
        # 2026-12-11: 39 prelude ris --match runs, 15,782 s, 0 verified, 0 same_place
        from geochallenge.clues import deepmatch, verify, vmatch

        class Session:
            def __init__(self, query):
                self.query = query

            def close(self):
                pass
        verified = []
        geocoded = []
        reply = json.dumps({"thought": "lead only", "done": True, "verdict": "CONFIRMED",
                            "location": {"name": "x", "lat": PLACE[0], "lon": PLACE[1]}})

        class LLM:
            prompts = []

            def complete(self, messages, tools=None):
                self.prompts.append(messages)
                return {"text": reply, "backend": "scripted", "model": "fake"}
        llm = LLM()
        with mock.patch("geochallenge.providers.ris_yandex.search", self.fake_search), \
                mock.patch.object(ris_rows, "_default_fetch", self.fetch), \
                mock.patch.object(ris_rows, "_default_geocoder",
                                  lambda: fake_geocoder({f"{STREET}, {CITY}": [HIT]},
                                                        geocoded)), \
                mock.patch.object(deepmatch, "MatchSession", Session), \
                mock.patch.object(vmatch, "match",
                                  lambda query, paths, backend="auto", session=None:
                                  fake_matcher(LONG_FRAC50)(query, paths)), \
                mock.patch.object(verify, "verify_pair",
                                  lambda query, path, session=None, diagnostics=True:
                                  fake_verifier({9, 11, 12}, verified)(query, path)), \
                mock.patch("geochallenge.sites.geocode_name", return_value={"hits": []}):
            final = run_agent(self.image, self.out, max_steps=2, llm=llm, prelude=("ris",))
        self.assertEqual(verified, [])  # no row was downloaded or matched
        self.assertFalse(os.path.isdir(os.path.join(self.out, "ris", "rows")))
        self.assertNotIn("ris_match_lead", [record["kind"] for record in final["evidence"]])
        self.assertEqual(final["verdict"], "LEAD")  # a typed CONFIRMED claim: downgraded
        prelude = llm.prompts[0][1]["content"].split("PRELUDE RESULTS")[1]
        command = next(line for line in prelude.splitlines() if line.startswith("$ ris "))
        self.assertNotIn("--match", command)

    def test_summary_cut_keeps_the_table_ahead_of_long_row_details(self):
        rows = long_rows()
        fetch = fake_fetch({row["url"]: image_bytes() for row in rows})
        matched = match_rows("query.jpg", rows, self.folder, fetch=fetch,
                             matcher=fake_matcher(LONG_FRAC50),
                             verifier=fake_verifier({9, 11, 12}, []),
                             geocoder=fake_geocoder({f"{STREET}, {CITY}": [HIT]}))
        result = {"status": "ok", "page": "OUT/ris/page.html", "rows": 55,
                  "table": matched["table"], "leads": matched["leads"],
                  "counts": matched["counts"], "errors": matched["errors"],
                  "timings": matched["timings"],
                  "top": ris_rows.compact_rows(matched["rows"]),
                  "row_details": [{"title": row["title"], "domain": "cdn.example.org",
                                   "page": None, "image_url": row["url"]}
                                  for row in rows * 5]}
        text = summarize(result, 2500)
        self.assertTrue(text.startswith('{"status": "ok"}\nris rows matched'))
        for number in (9, 11, 12):
            self.assertTrue(any(line[:3].strip() == str(number) and "yes" in line
                                for line in text.splitlines()), number)
        self.assertLess(len(matched["table"]), 2000)


if __name__ == "__main__":
    unittest.main()
