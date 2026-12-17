"""User photospheres: the search, the check against the query photo and its evidence."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from geochallenge.agent import loop
from geochallenge.clues.vmatch import FRAC50_NEGATIVE_MAX
from geochallenge.providers import photospheres

# a SingleImageSearch reply for one user photosphere (type 10) at 1.0, 2.0
REPLY = [[0], [[1], [10, "CIHMfortville"],
               [None, None, [1024, 2048], [[[[512, 1024]], [[1024, 2048]]]]], None, None,
               [[[1], [[None, None, 1.0, 2.0]]]]]]
NOISE = FRAC50_NEGATIVE_MAX / 2


def sphere(name, lat, views=1):
    return {"id": name, "lat": lat, "lon": 2.0, "date": "2022-3",
            "views": [{"file": f"/v/{name}_{k}.jpg"} for k in range(views)]}


class TestFind(unittest.TestCase):
    def test_a_failed_search_is_counted_and_never_cached(self):
        folder = tempfile.mkdtemp()
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder):
            with mock.patch.object(photospheres, "_post", side_effect=OSError("blocked")):
                rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
            self.assertEqual(rows, [])
            self.assertGreater(failed, 0)
            with mock.patch.object(photospheres, "_post", return_value=REPLY):
                rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
        self.assertEqual(([row["id"] for row in rows], failed), (["CIHMfortville"], 0))

    def test_a_blocked_endpoint_is_left_alone_after_five_failures_in_a_row(self):
        folder = tempfile.mkdtemp()
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder), \
                mock.patch.object(photospheres, "_post", side_effect=OSError("HTTP 429")) as post:
            rows, failed = photospheres.find(1.0, 2.0, radius_m=500)
        # 5 lookups sent; the 32 never sent have no answer either
        self.assertEqual((rows, failed, post.call_count), ([], 37, 5))

    def test_a_partial_search_still_lists_its_spheres_for_verify(self):
        folder = tempfile.mkdtemp()
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder):
            with mock.patch.object(photospheres, "_post",
                                   side_effect=[REPLY] + [OSError("timeout")] * 4):
                rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
            self.assertEqual((len(rows), failed), (1, 4))
            self.assertEqual(photospheres.cached_pano("CIHMfortville")["lat"], 1.0)


class TestCheck(unittest.TestCase):
    def test_the_best_view_of_each_sphere_is_verified_and_a_pass_is_a_lead(self):
        panos = [sphere("A", 1.0, views=2), sphere("B", 1.001), sphere("C", 1.002)]
        ranked = [{"image": "/v/A_1.jpg", "frac50": 0.04, "verdict": "candidate"},
                  {"image": "/v/B_0.jpg", "frac50": 0.03, "verdict": "candidate"},
                  {"image": "/v/A_0.jpg", "frac50": 0.02, "verdict": "candidate"},
                  {"image": "/v/C_0.jpg", "frac50": NOISE, "verdict": "noise"}]
        verified = []

        def verifier(_query, path):
            verified.append(path)
            return {"same_place": path == "/v/A_1.jpg", "band": "same"}
        result = photospheres.check("q.jpg", panos, matcher=lambda _q, _paths: ranked,
                                    verifier=verifier)
        self.assertEqual(verified, ["/v/A_1.jpg", "/v/B_0.jpg"])  # C scored at noise level
        self.assertEqual([(lead["id"], lead["lat"], lead["lon"], lead["view"])
                          for lead in result["leads"]], [("A", 1.0, 2.0, "/v/A_1.jpg")])

    def test_only_the_best_three_spheres_are_verified(self):
        panos = [sphere(name, 1.0) for name in "ABCD"]
        ranked = [{"image": f"/v/{name}_0.jpg", "frac50": 0.05 - n / 100, "verdict": "weak"}
                  for n, name in enumerate("ABCD")]
        verified = []
        photospheres.check("q.jpg", panos, matcher=lambda _q, _paths: ranked,
                           verifier=lambda _q, path: verified.append(path) or {})
        self.assertEqual(verified, ["/v/A_0.jpg", "/v/B_0.jpg", "/v/C_0.jpg"])

    def test_a_failing_dense_matcher_is_an_error_not_a_fallback(self):
        from geochallenge.clues import deepmatch, vmatch

        class Session:
            def __init__(self, query):
                self.query = query

            def close(self):
                pass
        loftr = {"results": [{"image": "/v/A_0.jpg", "inliers": 400}]}
        with mock.patch.object(deepmatch, "MatchSession", Session), \
                mock.patch.object(vmatch, "_vpr_dense_match",
                                  return_value={"error": "dense worker died"}), \
                mock.patch.object(deepmatch, "score_many", return_value=loftr):
            result = photospheres.check("q.jpg", [sphere("A", 1.0)],
                                        verifier=lambda _q, _path: {"same_place": True})
        self.assertEqual(result["leads"], [])
        self.assertIn("dense worker died", result["errors"][0])

    def test_a_verify_that_could_not_score_is_an_error_not_a_no(self):
        ranked = [{"image": "/v/A_0.jpg", "frac50": 0.04, "verdict": "candidate"}]
        failed = {"same_place": False, "band": "noise", "frac50": 0.0,
                  "reasons": ["backend error: worker died"]}
        result = photospheres.check("q.jpg", [sphere("A", 1.0)],
                                    matcher=lambda _q, _paths: ranked,
                                    verifier=lambda _q, _path: failed)
        self.assertIsNone(result["rows"][0]["same_place"])
        self.assertIn("worker died", result["errors"][0])

    def test_a_matcher_error_gives_no_lead_and_says_so(self):
        result = photospheres.check("q.jpg", [sphere("A", 1.0)],
                                    matcher=lambda _q, _paths: {"error": "worker died"},
                                    verifier=lambda _q, _path: {"same_place": True})
        self.assertEqual(result["leads"], [])
        self.assertIn("worker died", result["errors"][0])


class TestCommand(unittest.TestCase):
    def run_command(self, image, broken=(), unreadable=()):
        from geochallenge import cli
        panos = [{"id": f"P{n}", "lat": 1.0 + n / 10000, "lon": 2.0, "date": None,
                  "heading": None, "size": [2048, 1024]} for n in range(40)]
        seen = {}

        def download(pano):
            if pano["id"] in broken:
                raise OSError("HTTP 404")
            path = f"{out}/{pano['id']}.jpg"
            open(path, "wb").close()
            return path

        def cut(path, pano, _folder):
            if pano["id"] in unreadable:
                raise OSError("cannot identify image file")
            return [{"file": path}]

        def check(_image, rows, **_kw):
            seen["ids"] = [row["id"] for row in rows]
            return {"rows": [{"id": "P0", "lat": 1.0, "lon": 2.0, "view": "/v.jpg",
                              "frac50": 0.04, "same_place": True}],
                    "leads": [{"id": "P0", "lat": 1.0, "lon": 2.0}], "errors": []}
        out = self.out = tempfile.mkdtemp()
        if image:
            image = f"{out}/{image}"
            open(image, "wb").close()
        args = SimpleNamespace(image=image, lat=1.0, lon=2.0, radius_m=5000.0, out=out)
        with mock.patch.object(photospheres, "find", return_value=(panos, 2)) as find, \
                mock.patch.object(photospheres, "download_equirect", side_effect=download), \
                mock.patch.object(photospheres, "cut_views", side_effect=cut), \
                mock.patch.object(photospheres, "check", side_effect=check):
            result, _text = cli.cmd_photospheres(args)
        return result, seen, find

    def test_with_the_photo_the_nearest_spheres_are_checked_and_the_answer_is_compact(self):
        result, seen, find = self.run_command("q.jpg", broken=("P1",), unreadable=("P2",))
        self.assertEqual(find.call_args.kwargs["radius_m"], photospheres.RADIUS_MAX_M)
        self.assertEqual(seen["ids"], ["P0"] + [f"P{n}" for n in range(3, 30)])
        self.assertEqual(result["leads"], [{"id": "P0", "lat": 1.0, "lon": 2.0}])
        self.assertNotIn("rows", result)  # the table lists them: the brain reads less
        self.assertNotIn('"views"', json.dumps(result))
        errors = " ".join(result["errors"])
        self.assertIn("2 sphere lookups got no answer", result["table"].splitlines()[0])
        self.assertIn("P1", errors)
        self.assertIn("P2", errors)
        self.assertFalse(os.path.exists(f"{self.out}/P2.jpg"))  # a broken file is not reused

    def test_a_missing_photo_is_an_error_before_any_search(self):
        from geochallenge import cli
        with mock.patch.object(photospheres, "find") as find:
            result, _text = cli.cmd_photospheres(SimpleNamespace(
                image="/nowhere/q.jpg", lat=1.0, lon=2.0, radius_m=500.0, out=None))
        self.assertIn("/nowhere/q.jpg", result["error"])
        find.assert_not_called()

    def test_without_the_photo_the_nearest_spheres_are_listed_within_the_cap(self):
        result, seen, find = self.run_command(None)
        self.assertEqual((result["count"], seen), (40, {}))
        self.assertEqual(find.call_args.kwargs["radius_m"], photospheres.RADIUS_MAX_M)
        self.assertEqual(len(result["panos"]), photospheres.SPHERES_MAX)


class TestEvidence(unittest.TestCase):
    LEADS = {"leads": [{"id": "A", "lat": 1.0, "lon": 2.0, "date": "2022-3",
                        "view": "o/ps/A/A_1.jpg", "frac50": 0.04}]}

    def test_a_photosphere_pass_is_a_lead_at_the_sphere(self):
        records = loop.evidence_from("photospheres q.jpg --lat 1.001 --lon 2.001 --out o/ps",
                                     self.LEADS)
        self.assertEqual([(record["kind"], record["lat"], record["lon"]) for record in records],
                         [("photosphere_lead", 1.0, 2.0)])
        self.assertIn("photosphere", loop._gap(records[0]))
        location, radius = loop._lead_location(None, [], records)
        self.assertEqual((location["lat"], location["lon"], radius), (1.0, 2.0, 2.0))

    def test_a_photosphere_pass_outranks_a_reverse_search_text_lead(self):
        ris = {"kind": "ris_match_lead", "place": "Kelmora", "lat": 5.0, "lon": 5.0}
        records = [ris] + loop.evidence_from("photospheres q.jpg --lat 1 --lon 2 --out o/ps",
                                             self.LEADS)
        location, _radius = loop._lead_location(None, [], records)
        self.assertEqual((location["lat"], location["lon"]), (1.0, 2.0))

    def test_a_check_of_another_image_says_nothing_about_the_query(self):
        files = SimpleNamespace(is_query=lambda image: image == "q.jpg")
        records = loop.evidence_from("photospheres other.jpg --lat 1 --lon 2 --out o/ps",
                                     self.LEADS, files=files)
        self.assertEqual([record["kind"] for record in records], ["not_query_image"])


if __name__ == "__main__":
    unittest.main()
