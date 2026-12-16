"""Photon fallback geocoder: parsing, cache, geocode-name and corridor hooks (mocked HTTP)."""
import os
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from geochallenge import corridor as cor
from geochallenge import sites as sites_mod
from geochallenge import util
from geochallenge.providers import photon


def _feature(name, key, value, lat, lon, cc="CZ", osm_type="N", osm_id=1, **extra):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"name": name, "osm_key": key, "osm_value": value,
                           "countrycode": cc, "osm_type": osm_type, "osm_id": osm_id,
                           **extra}}


# shaped like a live answer to a misread village name (2026-12-10); names, places and ids
# are made up
CHRUPAMIK = {"type": "FeatureCollection", "features": [
    _feature("Chrupavník", "place", "township", 49.42905, 14.34834, osm_type="R", osm_id=700200,
             county="Mručín-Country District", state="South Imaginary Region", country="Czechia"),
    _feature("Chrupavník", "place", "village", 49.42460, 14.35207, osm_id=700400),
    _feature("Chrupavník", "place", "cadastral_community", 49.42326, 14.34803, osm_type="R",
             osm_id=700100),
    _feature("Chrupavník", "place", "cadastral_community", 49.42326, 14.34803, osm_type="R",
             osm_id=700100),
    _feature("Chrupavník", "water", "pond", 49.65032, 13.84937, osm_type="W", osm_id=700300),
    _feature("Chrumpix", "office", "company", -22.31022, -56.76679, cc="BR", osm_id=7),
    _feature("Chrupavník", "railway", "halt", 49.42832, 14.35166, osm_id=700600),
]}


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.cache = sites_mod.GeocodeCache(path=os.path.join(tempfile.mkdtemp(), "c.json"))

    def _search(self, reply, *args, **kwargs):
        kw = {"side_effect": reply} if isinstance(reply, Exception) else {"return_value": reply}
        with mock.patch.object(util, "polite_json", **kw) as http:
            hits = photon.search(*args, cache=self.cache, **kwargs)
        return hits, http

    def test_hits_in_the_geocoder_shape(self):
        hits, http = self._search(CHRUPAMIK, "Chrupamik")
        first = hits[0]
        self.assertEqual((first["lat"], first["lon"]), (49.42905, 14.34834))  # [lon, lat] read
        self.assertEqual(first["source"], "photon")
        self.assertEqual((first["class"], first["type"]), ("place", "township"))
        self.assertEqual((first["osm_type"], first["osm_id"]), ("relation", 700200))
        self.assertEqual(first["country"], "CZ")
        self.assertEqual(first["label"], "Chrupavník, Mručín-Country District, "
                                         "South Imaginary Region, Czechia")
        self.assertTrue(first["fuzzy"])                    # Chrupamik is not Chrupavník
        self.assertEqual(len(hits), 6)                     # the listed-twice relation once
        self.assertTrue(sites_mod.is_point_feature(first))  # class/type read like Nominatim's
        url = http.call_args[0][0]
        self.assertTrue(url.startswith(photon.API + "?"))
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        self.assertEqual((query["q"], query["limit"]), (["Chrupamik"], ["5"]))
        self.assertNotIn("lang", query)  # lang=en turned "Praha" into "Prague" (fuzzy)
        self.assertNotIn("lat", query)
        self.assertEqual(http.call_args[1].get("tries"), 2)  # a dead host costs seconds only

    def test_malformed_features_are_no_answer(self):
        with mock.patch.object(util, "polite_json", return_value={"features": [None]}):
            self.assertEqual(photon.search("Hafsov", cache=self.cache), [])

    def test_bias(self):
        _hits, http = self._search({"features": []}, "Hafsov", lat=49.88, lon=13.46)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(http.call_args[0][0]).query)
        self.assertEqual((query["lat"], query["lon"]), (["49.88"], ["13.46"]))

    def test_case_and_diacritics_are_not_fuzzy(self):
        reply = {"features": [_feature("Hafšov", "place", "town", 49.35, 14.42),
                              _feature("Hafšovská Nová Ves", "place", "municipality", 49.38,
                                       14.29, osm_id=2)]}
        hits, _http = self._search(reply, "HAFSOV")
        self.assertEqual([hit["fuzzy"] for hit in hits], [False, True])
        self.assertFalse(photon.is_fuzzy("Frydek-Mistek", "Frýdek Místek"))
        self.assertTrue(photon.is_fuzzy("Bekedice nadrazi", "Bekědice"))  # a word dropped
        self.assertTrue(photon.is_fuzzy("Zdumbal n K", "Žďumbál"))  # seen live: another town
        self.assertTrue(photon.is_fuzzy("Zdumbal n K", "Žďumbál nad Kvákavou"))

    def test_failures_return_nothing_and_are_not_cached(self):
        http_error = urllib.error.HTTPError(photon.API, 400, "Bad Request", {}, None)
        for reply in (RuntimeError("429"), http_error, ValueError("bad json"),
                      {"message": "error"}, ["not", "geojson"]):
            hits, _http = self._search(reply, "Chrupamik")
            self.assertEqual(hits, [])
        self.assertEqual(self.cache.data, {})
        hits, _http = self._search(CHRUPAMIK, "Chrupamik")  # recovers once Photon answers
        self.assertEqual(len(hits), 6)

    def test_answers_are_cached_per_query_and_bias(self):
        self._search({"features": []}, "Qxzv")
        hits, http = self._search({"features": [_feature("X", "place", "town", 1, 2)]}, "Qxzv")
        self.assertEqual(hits, [])                         # an empty answer is an answer
        http.assert_not_called()
        hits, http = self._search({"features": []}, "Qxzv", lat=49.9, lon=13.5)
        http.assert_called_once()                          # another bias: another key

    def test_blank_text_sends_nothing(self):
        hits, http = self._search({"features": []}, "  ")
        self.assertEqual(hits, [])
        http.assert_not_called()


class TestGeocodeNameFallback(unittest.TestCase):
    def setUp(self):
        self.cache = sites_mod.GeocodeCache(path=os.path.join(tempfile.mkdtemp(), "c.json"))

    @staticmethod
    def _reply(url, params=None, **_kw):
        if url.startswith(photon.API):
            return CHRUPAMIK
        if "wikidata" in url:
            return {"search": []}
        return []  # Nominatim: nothing

    def test_photon_answers_when_nominatim_and_wikidata_find_nothing(self):
        with mock.patch.object(util, "polite_json", side_effect=self._reply):
            result = sites_mod.geocode_name("Chrupamik", cache=self.cache, photon=True)
        self.assertEqual(result["count"], 6)
        self.assertEqual(result["hits"][0]["source"], "photon")
        self.assertTrue(result["hits"][0]["fuzzy"])
        self.assertIn("fuzzy", result["note"])

    def test_photon_is_opt_in(self):
        with mock.patch.object(util, "polite_json", side_effect=self._reply) as http:
            result = sites_mod.geocode_name("Chrupamik", cache=self.cache)
        self.assertEqual(result["count"], 0)
        self.assertNotIn("note", result)
        self.assertFalse(any(call[0][0].startswith(photon.API) for call in http.call_args_list))

    def test_nominatim_hit_skips_photon(self):
        answer = [{"lat": "49.42", "lon": "14.35", "display_name": "Chrupavník"}]
        with mock.patch.object(util, "polite_json", return_value=answer) as http:
            result = sites_mod.geocode_name("Chrupavnik", cache=self.cache, photon=True)
        self.assertEqual(result["hits"][0]["source"], "nominatim")
        http.assert_called_once()

    def test_cli_turns_photon_on(self):
        from geochallenge import cli
        with mock.patch.object(sites_mod, "geocode_name", return_value={}) as geocode:
            cli.cmd_geocode_name(mock.Mock(query="Chrupamik", limit=5))
        geocode.assert_called_once_with("Chrupamik", limit=5, photon=True)


class TestCorridorPhoton(unittest.TestCase):
    OFFLINE = [[49.56263, 13.93924, "CZ", "Žďumbál nad Kvákavou"], [50.08, 12.42, "CZ", "Praha"],
               [48.15, 15.11, "SK", "Bratislava"]]

    def _resolve(self, clue, reply, countries=("CZ",), **kwargs):
        with mock.patch.object(cor, "_cities", return_value=self.OFFLINE), \
                mock.patch.object(cor, "country_towns", return_value=[]), \
                mock.patch.object(photon, "search", return_value=reply) as search:
            hits = cor.resolve_name(clue, countries=list(countries) if countries else None,
                                    **kwargs)
        return hits, search

    def test_photon_is_the_last_resort_and_flags_fuzzy(self):
        hits, search = self._resolve("To Chrupamik", photon._hits("Chrupamik", CHRUPAMIK))
        self.assertEqual(search.call_args[0][0], "Chrupamik")       # sign word dropped
        kwargs = search.call_args[1]
        self.assertAlmostEqual(kwargs["lat"], (49.56263 + 50.08) / 2)  # CZ cities' centre
        self.assertEqual([hit["name"] for hit in hits], ["Chrupavník"])  # node+halt: once
        hit = hits[0]
        self.assertEqual((hit["source"], hit["fuzzy"], hit["country"]), ("photon", True, "CZ"))
        self.assertLess(hit["score"], 0.5)          # below a one-edit slip, below any exact
        self.assertIn(hit["kind"], {"place=township", "place=village", "railway=halt"})

    def test_country_kind_and_similarity_filters(self):
        reply = photon._hits("Chrupamik", {"features": [
            _feature("Chrupavník", "water", "pond", 49.65, 13.85),            # not a place
            _feature("Chrupavník", "place", "village", 48.9, 16.0, cc="SK"),  # other country
            _feature("Chlupuška", "place", "town", 50.29, 14.16),             # too different
        ]})
        hits, _search = self._resolve("Chrupamik", reply)
        self.assertEqual(hits, [])

    def test_spelled_photon_village_is_not_fuzzy(self):
        reply = photon._hits("Horni Zdumbal", {"features": [
            _feature("Horní Žďumbál", "place", "village", 49.11, 12.99)]})
        hits, _search = self._resolve("Horni Zdumbal", reply)
        self.assertEqual([(hit["name"], hit["score"]) for hit in hits], [("Horní Žďumbál", 1.0)])
        self.assertNotIn("fuzzy", hits[0])

    def test_fuzzy_hit_never_joins_a_spelled_one(self):
        # spelled abbreviation 10/22 = 0.455; the plain village is a 0.89-similar fuzzy hit
        # (0.40), close enough to tie as an anchor if both were returned
        reply = photon._hits("Fnukrice n H", {"features": [
            _feature("Fňukřice", "place", "village", 49.73, 16.72),
            _feature("Fňukřice nad Hučištejnem", "place", "town", 49.52, 14.26, osm_id=2)]})
        hits, _search = self._resolve("Fnukrice n H", reply)
        self.assertEqual([(hit["name"], hit["score"]) for hit in hits],
                         [("Fňukřice nad Hučištejnem", 0.455)])
        self.assertFalse(any(hit.get("fuzzy") for hit in hits))
        fuzzy_only, _search = self._resolve("Fnukrice n H", reply[:1])
        self.assertEqual([(hit["name"], hit["fuzzy"]) for hit in fuzzy_only],
                         [("Fňukřice", True)])  # alone, the fuzzy hit is still offered

    def test_same_name_far_apart_stays_two_places(self):
        reply = photon._hits("Chrupamik", {"features": [
            _feature("Chrupavník", "place", "village", 49.4246, 14.3521),
            _feature("Chrupavník", "railway", "halt", 49.4283, 14.3517, osm_id=2),
            _feature("Chrupavník", "place", "hamlet", 49.65, 13.85, osm_id=3)]})
        hits, _search = self._resolve("Chrupamik", reply)
        self.assertEqual([(hit["lat"], hit["kind"]) for hit in hits],
                         [(49.4246, "place=village"), (49.65, "place=hamlet")])

    def test_exact_and_one_edit_matches_never_reach_photon(self):
        for clue in ("Zdumbal n.K.", "Prahq"):           # prefix match, one-edit slip
            hits, search = self._resolve(clue, [])
            self.assertTrue(hits)
            search.assert_not_called()

    def test_no_countries_short_token_or_explicit_cities_skip_photon(self):
        _hits, search = self._resolve("Chrupamik", [], countries=None)
        search.assert_not_called()
        _hits, search = self._resolve("Qxz", [])
        search.assert_not_called()
        with mock.patch.object(photon, "search") as search:
            cor.resolve_name("Chrupamik", countries=["CZ"], cities=self.OFFLINE)
        search.assert_not_called()
        _hits, search = self._resolve("Chrupamik", [], photon=False)
        search.assert_not_called()

    def test_ocr_towns_stays_offline(self):
        reading = {"items": [{"text": "Chrupamik"}, {"text": "nastupiste"}]}
        with mock.patch("geochallenge.clues.ocr.ocr", return_value=reading), \
                mock.patch.object(cor, "_cities", return_value=self.OFFLINE), \
                mock.patch.object(cor, "country_towns", return_value=[]), \
                mock.patch.object(photon, "search") as search:
            found = cor.ocr_towns("q.jpg", ["CZ"], near=[{"lat": 49.56, "lon": 13.94}],
                                  known=set())
        self.assertEqual(found, [])
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
