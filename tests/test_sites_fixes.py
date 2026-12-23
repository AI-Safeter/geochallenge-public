"""Regression tests for the sites / providers / tilesolve / matcher fixes (offline, no GPU)."""
import io
import os
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

from geochallenge import sites as sites_mod
from geochallenge import tilesolve, util
from geochallenge.clues import deepmatch


def _jpeg(size=(40, 20), orientation=None):
    from PIL import Image
    image = Image.new("RGB", size, (200, 30, 30))
    buffer = io.BytesIO()
    if orientation is None:
        image.save(buffer, "JPEG")
    else:
        exif = image.getexif()
        exif[274] = orientation
        image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


class TestSiteScorePrecision(unittest.TestCase):
    """Finding 4: dense frac50 around 0.003 must not round to 0.0 and lose the ranking."""

    def _sites(self):
        noise = {"name": "Noise", "lat": 1.0, "lon": 1.0,
                 "photos": ["n0.jpg", "n1.jpg"]}
        true = {"name": "True", "lat": 2.0, "lon": 2.0,
                "photos": ["t0.jpg", "t1.jpg", "t2.jpg"]}
        return [noise, true]  # the true site is NOT in slot 0 before matching

    @staticmethod
    def _match(image, images, backend="auto"):
        frac = {"n0.jpg": 0.0004, "n1.jpg": 0.0003,
                "t0.jpg": 0.0031, "t1.jpg": 0.0042, "t2.jpg": 0.0035}
        # deliberately unsorted; score is the vmatch 4-dp rounding of frac50
        return [{"image": path, "frac50": frac[path], "score": round(frac[path], 4),
                 "inliers": 5, "verdict": "weak", "backend": "roma"} for path in images]

    def test_true_site_ranks_first_with_margin(self):
        ranked, _info = sites_mod.rank_sites("q.jpg", self._sites(), match=self._match)
        self.assertEqual(ranked[0]["name"], "True")
        self.assertAlmostEqual(ranked[0]["best"], 0.0042)
        self.assertAlmostEqual(ranked[0]["second"], 0.0035)
        self.assertEqual(ranked[0]["margin_next"], 10.5)
        self.assertEqual([entry["image"] for entry in ranked[0]["scores"]],
                         ["t1.jpg", "t2.jpg", "t0.jpg"])  # best reference first
        table = sites_mod.format_table(ranked)
        self.assertIn("0.0042", table)
        self.assertIn("0.0004", table)

    def test_true_site_gets_the_full_verify_budget(self):
        ranked, _info = sites_mod.rank_sites("q.jpg", self._sites(), match=self._match)
        frac = {"t1.jpg": 0.0042, "t2.jpg": 0.0035, "t0.jpg": 0.0031, "n0.jpg": 0.0004}
        calls = []

        def verify_pair(query, ref, session=None, **_kw):
            calls.append(ref)
            return {"same_place": frac[ref] >= 0.003, "frac50": frac[ref], "score": frac[ref]}

        with mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify_pair):
            sites_mod.verify_sites("q.jpg", ranked, session=object(), max_refs=3)
        self.assertEqual(calls, ["t1.jpg", "t2.jpg", "t0.jpg", "n0.jpg"])
        self.assertTrue(ranked[0]["verified"])
        self.assertEqual(ranked[0]["verified_refs"], 3)

    def test_rival_in_weak_band_blocks_even_when_rounded_to_the_limit(self):
        winner = {"name": "W", "scores": [{"image": "a.jpg"}, {"image": "b.jpg"}]}
        rival = {"name": "R", "scores": [{"image": "r.jpg"}]}
        outcomes = iter([{"same_place": True, "frac50": 0.02, "band": "same"},
                         {"same_place": True, "frac50": 0.01, "band": "same"},
                         {"same_place": False, "frac50": 0.001, "band": "weak"}])  # 0.00104
        with mock.patch("geochallenge.clues.verify.verify_pair",
                        side_effect=lambda q, r, session=None, **kw: next(outcomes)):
            sites_mod.verify_sites("q.jpg", [winner, rival], session=object())
        self.assertFalse(winner["verified"])

    def test_vf_column_keeps_four_decimals(self):
        table = sites_mod.format_table([{
            "name": "X", "best": 0.0029, "second": 0.0, "lat": 1.0, "lon": 2.0,
            "scores": [{"score": 0.0029}],
            "verify": [{"same_place": False, "frac50": 0.0029}]}])
        self.assertIn("0/1 0.0029", table)  # not "0.003", which reads as accepted


class TestGeocodeFailuresNotCached(unittest.TestCase):
    """Finding 10: a 429 burst must not be cached as "not found"."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache = sites_mod.GeocodeCache(path=os.path.join(self.tmp, "cache.json"))

    def test_nominatim_failure_is_retried_later(self):
        with mock.patch.object(util, "polite_json", side_effect=RuntimeError("429")):
            self.assertEqual(sites_mod.geocode("Testfield Tower", cache=self.cache), [])
        self.assertEqual(self.cache.data, {})
        answer = [{"lat": "53.2", "lon": "-7.9", "display_name": "Testfield Tower"}]
        with mock.patch.object(util, "polite_json", return_value=answer) as asked:
            for _ in range(2):
                hits = sites_mod.geocode("Testfield Tower", cache=self.cache)
        self.assertEqual((hits[0]["lat"], asked.call_count), (53.2, 1))

    def test_real_empty_answer_is_cached(self):
        with mock.patch.object(util, "polite_json", return_value=[]) as asked:
            for _ in range(2):
                self.assertEqual(sites_mod.geocode("Nowhere", cache=self.cache), [])
        self.assertEqual(asked.call_count, 1)

    def test_nominatim_error_object_is_not_cached(self):
        with mock.patch.object(util, "polite_json", return_value={"error": "blocked"}):
            self.assertEqual(sites_mod.geocode("Testfield", cache=self.cache), [])
        self.assertEqual(self.cache.data, {})

    def test_a_short_list_does_not_answer_a_longer_question(self):
        # `geocode-name X --limit 1` was told to run again without --limit, got the one saved
        # hit back, and its namesake 450 km away stayed hidden
        towns = [{"lat": str(lat), "lon": "9.7", "display_name": "Kelmora"} for lat in (47, 51)]
        with mock.patch.object(util, "polite_json", side_effect=lambda _url, params:
                               towns[:params["limit"]]):
            counts = [sites_mod.geocode_name("Kelmora", cache=self.cache, limit=limit)["count"]
                      for limit in (1, 5)]
        self.assertEqual(counts, [1, 2])

    def test_a_lookup_without_an_answer_is_noted_and_not_cached(self):
        # `sites` confirms nothing then, and a command names the service that was silent
        from geochallenge.providers import commons, photon
        refused, timeout = {"error": {"code": "ratelimited"}}, RuntimeError("timeout")
        for service, lookup, replies in (
                ("Nominatim", sites_mod.geocode, [refused]),
                ("Nominatim", sites_mod.geocode, [timeout]),
                ("Wikidata", sites_mod.wikidata_coords, [refused]),
                ("Wikidata", sites_mod.wikidata_coords, [{"search": [{"id": "Q1"}]}, refused]),
                ("Wikidata", sites_mod.wikidata_coords, [timeout]),
                ("Wikimedia Commons", sites_mod.commons_coords, [refused]),
                ("Wikimedia Commons", sites_mod.commons_coords, [timeout]),
                ("Photon", photon.search, [refused]),
                ("Photon", photon.search, [timeout])):
            with mock.patch.object(util, "polite_json", side_effect=replies), \
                    mock.patch.object(commons, "API_RETRY_DELAYS", ()), \
                    mock.patch.object(util, "unanswered", []) as noted:
                self.assertEqual(lookup("Testfield", cache=self.cache), [])
            self.assertEqual((noted, self.cache.data), ([service], {}))

    def test_geocode_name_recovers_after_a_failure(self):
        with mock.patch.object(util, "polite_json", side_effect=RuntimeError("429")):
            self.assertEqual(sites_mod.geocode_name("Testfield", cache=self.cache)["count"], 0)
        answer = [{"lat": "53.2", "lon": "-7.9", "display_name": "Testfield"}]
        with mock.patch.object(util, "polite_json", return_value=answer):
            self.assertEqual(sites_mod.geocode_name("Testfield", cache=self.cache)["count"], 1)


class TestUnplacedRivals(unittest.TestCase):
    PAGE = [{"title": name, "url": f"https://example.org/{n}"} for n, name in
            enumerate(["Alwin Viaduct in Kelmora", "Zubrin Viaduct in Fortville"] * 3)]

    def run_sites(self, refuse):
        """sites() on a page that names two look-alike bridges; every photo passes. Nominatim
        knows both but refuses to look up a name with ``refuse`` in it; Wikidata is empty."""
        def ask(_url, params, **_kwargs):
            if "q" not in params:
                return {"search": []}
            if refuse and refuse in params["q"]:
                raise RuntimeError("HTTP 629")
            lat, name = (51.0, "Zubrin Viaduct") if "Zubrin" in params["q"] else \
                (47.0, "Alwin Viaduct")
            return [{"lat": str(lat), "lon": "9.7", "display_name": name, "class": "man_made"}]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sites_mod, "CACHE_ROOT", tmp), \
                mock.patch.object(sites_mod, "ris_rows_from_html", return_value=self.PAGE), \
                mock.patch.object(util, "polite_json", side_effect=ask), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession"), \
                mock.patch("geochallenge.clues.verify.verify_pair", return_value={
                    "same_place": True, "score": 1.0, "frac50": 0.02, "band": "same"}):
            image = os.path.join(tmp, "q.jpg")
            open(image, "wb").close()
            return sites_mod.sites(
                image, out=os.path.join(tmp, "out"), page=image,
                photo_fetcher=lambda site, out, **_kw: [f"{site['name']}_{n}" for n in range(3)],
                match=lambda _image, images, backend: [
                    {"image": path, "score": 1.0, "frac50": 0.02} for path in images])

    def test_a_site_whose_rival_could_not_be_looked_up_is_not_confirmed(self):
        # the geocoder refused the true bridge's name: its look-alike stood alone in the
        # table and was CONFIRMED
        from geochallenge.agent.loop import evidence_from
        for refuse, kinds in (("Zubrin", []), ("Alwin", [])):
            result = self.run_sites(refuse)
            (site,) = result["sites"]
            self.assertEqual((site["verified_refs"], site["verified"]), (3, False), refuse)
            self.assertRegex(result["table"], "place lookups? got no answer")
            self.assertEqual([record["kind"] for record in evidence_from("sites q.jpg", result)
                              if record["kind"] == "verify_pair"], kinds)
        result = self.run_sites(None)  # both looked up: each is the other's rival
        self.assertEqual([site.get("verified") for site in result["sites"]][0], False)
        self.assertNotIn("no answer", result["table"])

    def test_a_site_alone_on_a_page_that_was_looked_up_is_confirmed(self):
        with mock.patch.object(TestUnplacedRivals, "PAGE", self.PAGE[::2]):
            (site,) = self.run_sites(None)["sites"]
        self.assertTrue(site["verified"])


class TestDefaultFolder(unittest.TestCase):
    def test_two_photos_with_one_file_name_do_not_share_a_saved_page(self):
        # without --out the folder was named after the file alone: a second query.jpg was
        # answered from the first one's search page
        folders = []

        def search(_image, out):
            folders.append(os.path.dirname(out))
            return {"status": "captcha"}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sites_mod, "CACHE_ROOT", tmp), \
                mock.patch("geochallenge.providers.ris_yandex.search", side_effect=search):
            for photo in (b"a tower", b"a road", b"a tower"):
                path = os.path.join(tmp, "query.jpg")
                with open(path, "wb") as handle:
                    handle.write(photo)
                sites_mod.sites(path)
        self.assertEqual(folders[0], folders[2])
        self.assertNotEqual(folders[0], folders[1])


class TestNominatimLanguage(unittest.TestCase):
    """Finding 6: the parameter is `accept-language` (hyphen)."""

    def test_reverse_sends_hyphenated_parameter(self):
        from geochallenge.providers import nominatim
        urls = []
        with mock.patch.object(util, "polite_json",  # the 1 request/s layer
                               side_effect=lambda url, **kw: urls.append(url) or {}):
            nominatim.reverse(48.85, 2.35)
        self.assertIn("accept-language=en", urls[0])
        self.assertNotIn("accept_language", urls[0])


class _FakeCache:
    downloads = 0


class TestTileSolvePartial(unittest.TestCase):
    """Finding 7: a matcher failure must not read as verdict NONE (region ruled out)."""

    PANOS = [{"panoid": f"p{i}", "lat": 45.0 + i * 1e-3, "lon": 6.0} for i in range(3)]

    def _groups(self, panos, cache, **_kw):
        return [{"pano": pano, "views": [{"yaw": 0.0, "path": pano["panoid"] + ".jpg",
                                          "panoid": pano["panoid"]}]} for pano in panos]

    def _run(self, session):
        with mock.patch.object(tilesolve, "coverage_panos", return_value=self.PANOS), \
                mock.patch.object(tilesolve, "fetch_headings", side_effect=self._groups), \
                mock.patch("sys.stderr", new=io.StringIO()):
            return tilesolve.run("q.jpg", "45,6,45.1,6.1", session, cache=_FakeCache())

    def test_vpr_failure_is_reported(self):
        class Session:
            def vpr(self, paths):
                return {"error": "worker timed out after 3600s (worker stopped)"}

            def roma(self, paths):
                return {"error": "worker timed out after 3600s (worker stopped)"}

        result = self._run(Session())
        self.assertEqual(result["verdict"], "NONE")
        self.assertTrue(result["partial"])
        self.assertIn("timed out", result["error"])
        self.assertEqual(list(result)[:2], ["error", "partial"])

    def test_roma_failure_midway_is_partial(self):
        class Session:
            def vpr(self, paths):
                return {"similarities": [0.9 - 0.1 * i for i in range(len(paths))]}

            def roma(self, paths):
                return {"error": "worker died: CUDA error"}

        result = self._run(Session())
        self.assertTrue(result["partial"])
        self.assertIn("roma: worker died", result["error"])

    def test_clean_run_has_no_error(self):
        class Session:
            def vpr(self, paths):
                return {"similarities": [0.5] * len(paths)}

            def roma(self, paths):
                return {"results": [{"image": path, "certainty_fraction": 0.0}
                                    for path in paths]}

        result = self._run(Session())
        self.assertNotIn("error", result)
        self.assertNotIn("partial", result)

    def test_roma_frac50_keeps_scored_views_and_reports(self):
        class Session:
            calls = 0

            def roma(self, paths):
                Session.calls += 1
                if Session.calls > 1:
                    return {"error": "boom"}
                return {"results": [{"image": path, "certainty_fraction": 0.01}
                                    for path in paths]}

        errors = []
        out = tilesolve.roma_frac50(Session(), [f"{i}.jpg" for i in range(12)], errors=errors)
        self.assertEqual(len(out), 8)
        self.assertEqual(len(errors), 1)
        self.assertIn("8/12", errors[0])


STUB_WORKER = textwrap.dedent("""
    import json, sys, time
    for line in sys.stdin:
        request = json.loads(line)
        op = request.get("op")
        if op == "close":
            print(json.dumps({"ok": True}), flush=True)
            break
        if op == "load":
            print(json.dumps({"ok": True, "device": "cpu"}), flush=True)
            continue
        image = request["images"][0]
        if image.startswith("slow"):
            time.sleep(3)
        print(json.dumps({"results": [{"image": image, "certainty_fraction": 0.05}]}),
              flush=True)
""")


class TestMatcherDesync(unittest.TestCase):
    """Finding 9: a timed-out request's late reply must never answer the next request."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        stub = os.path.join(self.tmp, "stub_worker.py")
        with open(stub, "w") as handle:
            handle.write(STUB_WORKER)
        self.patches = [mock.patch.object(deepmatch, "WORKER", stub),
                        mock.patch.object(deepmatch, "venv_python", return_value=sys.executable),
                        mock.patch.object(deepmatch, "ensure_env", return_value={"ok": True})]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()

    def test_worker_is_stopped_after_timeout(self):
        worker = deepmatch.Worker()
        try:
            first = worker.request({"op": "roma", "images": ["slow1.jpg"]}, timeout=0.5)
            self.assertIn("timed out", first["error"])
            self.assertFalse(worker.alive)
            second = worker.request({"op": "roma", "images": ["ref2.jpg"]}, timeout=10)
            self.assertIn("error", second)  # never slow1.jpg's late answer
            self.assertNotIn("results", second)
        finally:
            worker.close()

    def test_session_fails_cleanly_after_timeout(self):
        original = deepmatch.Worker.request

        def short(self, payload, timeout=900):
            return original(self, payload, timeout=min(timeout, 0.5))

        with mock.patch.object(deepmatch.Worker, "request", short):
            session = deepmatch.MatchSession("q.jpg")
            first = session.roma(["slow1.jpg"])
            self.assertIn("timed out", first["error"])
            self.assertIsNotNone(session.error)
            self.assertIsNone(session.worker)
            second = session.roma(["ref2.jpg"])
            self.assertEqual(second, {"error": session.error})
            session.close()

    def test_close_kills_a_busy_worker_quickly(self):
        worker = deepmatch.Worker()
        worker.proc.stdin.write('{"op": "roma", "images": ["slow1.jpg"]}\n')
        worker.proc.stdin.flush()
        worker.busy = True  # as if interrupted while waiting for the reply
        started = time.time()
        worker.close()
        self.assertLess(time.time() - started, 2.5)
        self.assertFalse(worker.alive)

    def test_request_after_an_abandoned_request_never_reads_its_reply(self):
        worker = deepmatch.Worker()
        try:
            worker.proc.stdin.write('{"op": "roma", "images": ["ref1.jpg"]}\n')
            worker.proc.stdin.flush()
            worker.busy = True  # an exception unwound the wait for ref1's reply
            reply = worker.request({"op": "roma", "images": ["ref2.jpg"]}, timeout=10)
            self.assertIn("error", reply)
            self.assertNotIn("results", reply)
        finally:
            worker.close()

    def test_idle_close_is_clean(self):
        worker = deepmatch.Worker()
        reply = worker.request({"op": "roma", "images": ["ref1.jpg"]}, timeout=10)
        self.assertEqual(reply["results"][0]["image"], "ref1.jpg")
        worker.close()
        self.assertEqual(worker.proc.returncode, 0)


class TestVerifyChecksReplyImage(unittest.TestCase):
    """Finding 9: verify_pair must not score a reply meant for another reference."""

    class Session:
        def __init__(self, image, frac=0.05):
            self.query = "q.jpg"
            self.image, self.frac = image, frac

        def roma(self, images):
            return {"results": [{"image": self.image, "certainty_fraction": self.frac}]}

    def test_mismatched_reply_is_an_error(self):
        from geochallenge.clues.verify import verify_pair
        outcome = verify_pair("q.jpg", "ref2.jpg", session=self.Session("ref1.jpg"),
                              diagnostics=False)
        self.assertFalse(outcome["same_place"])
        self.assertIn("ref1.jpg", outcome["reasons"][0])

    def test_matching_reply_is_scored(self):
        from geochallenge.clues.verify import verify_pair
        tmp = tempfile.mkdtemp()
        ref = os.path.join(tmp, "ref2.jpg")
        same_file = os.path.join(tmp, "sub", "..", "ref2.jpg")  # same file, other spelling
        outcome = verify_pair("q.jpg", ref, session=self.Session(same_file), diagnostics=False)
        self.assertTrue(outcome["same_place"])
        self.assertEqual(outcome["frac50"], 0.05)


class TestReferencesStoredUpright(unittest.TestCase):
    """Finding 12: downloaded references are transposed per EXIF before they are saved."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _assert_upright(self, path):
        from PIL import Image
        with Image.open(path) as image:
            self.assertEqual(image.size, (20, 40))  # Orientation 6: 40x20 stored sideways
            self.assertIn(image.getexif().get(274, 1), (None, 1))

    def test_write_upright_transposes(self):
        from geochallenge.util import write_upright
        path = os.path.join(self.tmp, "ref.jpg")
        self.assertEqual(write_upright(path, _jpeg(orientation=6)), path)
        self._assert_upright(path)

    def test_upright_and_non_images_are_written_unchanged(self):
        from geochallenge.util import write_upright
        for data in (_jpeg(), _jpeg(orientation=1), b"not an image"):
            path = os.path.join(self.tmp, "raw.bin")
            write_upright(path, data)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), data)

    def test_sites_download_keeps_path_and_uprights(self):
        path = os.path.join(self.tmp, "sites", "X", "00.jpg")
        with mock.patch.object(util, "polite_get", return_value=_jpeg(orientation=6)):
            self.assertEqual(sites_mod._download("https://example.org/a.jpg", path), path)
        self._assert_upright(path)

    def test_refphotos_download_uprights(self):
        from geochallenge.providers import refphotos
        row = {"source": "commons", "url": "https://example.org/a.jpg", "distance_m": 5}
        out = os.path.join(self.tmp, "refs")
        with mock.patch.object(refphotos, "commons_near", return_value=[row]), \
                mock.patch.object(refphotos, "http_bytes", return_value=_jpeg(orientation=6)), \
                mock.patch.object(refphotos.time, "sleep"):
            rows = refphotos.refphotos(1.0, 2.0, sources=("commons",), out=out)
        self.assertEqual(rows[0]["file"], os.path.join(out, "commons_000.jpg"))
        self._assert_upright(rows[0]["file"])


if __name__ == "__main__":
    unittest.main()
