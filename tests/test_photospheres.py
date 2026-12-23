"""User photospheres: the search, the check against the query photo and its evidence."""
import json
import os
import sys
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


def reply_at(name, lat, lon):
    """A SingleImageSearch reply naming user photosphere ``name`` at lat, lon."""
    return [[0], [[1], [10, name], [None, None, [1024, 2048], [[[[512, 1024]], [[1024, 2048]]]]],
                  None, None, [[[1], [[None, None, lat, lon]]]]]]


def world(spheres):
    """A fake SingleImageSearch: the sphere nearest the asked point within 120 m."""
    import math

    def post(body):
        lat, lon = body[1][0][2], body[1][0][3]
        metres = {name: math.hypot((s_lat - lat) * 111320,
                                   (s_lon - lon) * 111320 * math.cos(math.radians(lat)))
                  for name, (s_lat, s_lon) in spheres.items()}
        name = min(metres, key=metres.get)
        if metres[name] > 120:
            return [[5, "generic", "Search returned no images."]]
        return reply_at(name, *spheres[name])
    return post


def sphere(name, lat, views=1):
    return {"id": name, "lat": lat, "lon": 2.0, "date": "2022-3",
            "views": [{"file": f"/v/{name}_{k}.jpg"} for k in range(views)]}


class TestFind(unittest.TestCase):
    def setUp(self):  # it rests 0.2 s after every fifth lookup
        rest = mock.patch.object(photospheres.time, "sleep")
        rest.start()
        self.addCleanup(rest.stop)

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
        # 5 lookups sent; the ones never sent have no answer either
        grid = photospheres.grid(500, 150)
        self.assertEqual((rows, failed, post.call_count), ([], len(grid), 5))

    def test_a_sphere_beside_the_lead_is_found_behind_a_nearer_one(self):
        # one nearest sphere a lookup: on a 150 m grid the street sphere at the lead hides
        # a rooftop one 40 m away (a city-centre photo, 2026-12-18: searched from its
        # building, the 150 m grid missed both matching spheres, the inner ring found both)
        folder = tempfile.mkdtemp()
        spheres = {"street": (1.0, 2.0), "roof": (1.0, 2.0 + 40 / 111300),
                   "east": (1.0, 2.0 + 150 / 111300)}
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder), \
                mock.patch.object(photospheres, "_post", side_effect=world(spheres)):
            rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
        self.assertEqual(([row["id"] for row in rows], failed), (["street", "roof", "east"], 0))

    def test_a_sphere_recorded_far_from_its_lookup_is_left_out(self):
        # 7 of 978 saved spheres were recorded 0.7 to 29 km from where a 120 m lookup found
        # them, and a pass is filed at the recorded position
        replies = [reply_at("beside", 1.001, 2.0), reply_at("elsewhere", 1.009, 2.0)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(photospheres, "cache_dir", return_value=tmp), \
                mock.patch.object(photospheres.time, "sleep"), \
                mock.patch.object(photospheres, "_post", side_effect=(replies * 100)):
            for _again in ("asked", "from the saved search"):
                spheres, failed = photospheres.find(1.0, 2.0, radius_m=200)
                self.assertEqual(([row["id"] for row in spheres], failed), (["beside"], 0))
            self.assertIsNotNone(photospheres.cached_pano("elsewhere"))  # still known by id

    def test_scattered_failures_are_counted_and_the_scan_goes_on(self):
        folder = tempfile.mkdtemp()
        calls = {"n": 0}

        def post(_body):
            calls["n"] += 1
            if calls["n"] % 2 == 0:
                raise OSError("timeout")
            return REPLY
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder), \
                mock.patch.object(photospheres, "_post", side_effect=post):
            rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
        lookups = len(photospheres.grid(150, 150))
        self.assertEqual((len(rows), failed, calls["n"]), (1, lookups // 2, lookups))

    def test_spheres_are_ranked_by_metres_not_degrees(self):
        # at 60 degrees north a degree of longitude is half as long as one of latitude
        folder = tempfile.mkdtemp()
        spheres = {"north": (60.0 + 100 / 111320, 10.0), "east": (60.0, 10.0 + 90 / 55660)}
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder), \
                mock.patch.object(photospheres, "_post", side_effect=world(spheres)):
            rows, _failed = photospheres.find(60.0, 10.0, radius_m=150, spacing_m=150)
        self.assertEqual([row["id"] for row in rows], ["east", "north"])

    def test_spheres_beside_the_lead_leave_half_the_checks_to_farther_ones(self):
        # the inner ring finds dozens within 100 m in a city centre: nearest first alone,
        # a 500 m search checked nothing beyond ~150 m
        per_m = 1 / 111320
        inner = [{"id": f"in{n}", "lat": 1.0 + 2 * n * per_m, "lon": 2.0} for n in range(35)]
        outer = [{"id": f"out{n}", "lat": 1.0 - (120 + 10 * n) * per_m, "lon": 2.0}
                 for n in range(35)]
        ids = [row["id"] for row in photospheres.nearest(outer + inner, 1.0, 2.0)]
        half = photospheres.SPHERES_MAX // 2
        self.assertEqual(ids, [f"in{n}" for n in range(half)]
                         + [f"out{n}" for n in range(photospheres.SPHERES_MAX - half)])

    def test_slots_farther_spheres_leave_go_to_the_inner_ones(self):
        per_m = 1 / 111320
        inner = [{"id": f"in{n}", "lat": 1.0 + 2 * n * per_m, "lon": 2.0} for n in range(35)]
        outer = [{"id": f"out{n}", "lat": 1.0 - (120 + 10 * n) * per_m, "lon": 2.0}
                 for n in range(5)]
        ids = [row["id"] for row in photospheres.nearest(outer + inner, 1.0, 2.0)]
        self.assertEqual(ids, [f"in{n}" for n in range(35)] + [f"out{n}" for n in range(5)])

    def test_one_side_alone_fills_every_slot(self):
        per_m = 1 / 111320
        for name, start in (("inner", 1), ("outer", 120)):
            rows = [{"id": n, "lat": 1.0 + (start + n * 2) * per_m, "lon": 2.0}
                    for n in range(45)]
            ids = [row["id"] for row in photospheres.nearest(rows, 1.0, 2.0)]
            self.assertEqual(ids, list(range(photospheres.SPHERES_MAX)), name)

    def test_a_search_with_another_inner_ring_is_not_answered_from_the_old_one(self):
        folder = tempfile.mkdtemp()
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder), \
                mock.patch.object(photospheres, "_post", return_value=REPLY) as post:
            photospheres.find(1.0, 2.0, radius_m=150)
            sent = post.call_count
            photospheres.find(1.0, 2.0, radius_m=150)
            self.assertEqual(post.call_count, sent)  # the same search: from the file
            with mock.patch.object(photospheres, "INNER_RADIUS_M", 50.0):
                photospheres.find(1.0, 2.0, radius_m=150)
            again = post.call_count
            self.assertGreater(again, sent)
            with mock.patch.object(photospheres, "INNER_SPACING_M", 50.0):
                photospheres.find(1.0, 2.0, radius_m=150)
            self.assertGreater(post.call_count, again)

    def test_a_partial_search_still_lists_its_spheres_for_verify(self):
        folder = tempfile.mkdtemp()
        answers = iter([REPLY])

        def post(_body):
            try:
                return next(answers)
            except StopIteration:
                raise OSError("timeout") from None
        with mock.patch.object(photospheres, "cache_dir", lambda *parts: folder):
            with mock.patch.object(photospheres, "_post", side_effect=post):
                rows, failed = photospheres.find(1.0, 2.0, radius_m=150, spacing_m=150)
            self.assertEqual((len(rows), failed), (1, len(photospheres.grid(150, 150)) - 1))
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

    def test_a_view_refused_for_its_bus_does_not_hide_the_next_one(self):
        refused = {"same_place": False, "band": "vehicle",
                   "reasons": ["97% of the points lie on a vehicle"]}
        passed = {"same_place": True, "band": "same"}
        weak = {"same_place": False, "band": "weak", "reasons": ["low confident fraction"]}
        best = ("/v/A_0.jpg", 0.05, 0, "vehicle")  # what the row shows unless another view passes
        for third, outcomes, shown, leads in (
                (0.02, [refused, passed], ("/v/A_1.jpg", 0.03, 1, "same"), ["/v/A_1.jpg"]),
                (0.02, [refused, weak, passed], best, []),  # only a refusal hands over
                (NOISE, [refused, refused, passed], best, [])):  # never asked
            ranked = [{"image": f"/v/A_{k}.jpg", "frac50": frac50, "verdict": k}
                      for k, frac50 in enumerate((0.05, 0.03, third))]

            def verifier(_query, path, outcomes=outcomes):
                return outcomes[int(path[-5])]
            result = photospheres.check("q.jpg", [sphere("A", 1.0, views=3)],
                                        matcher=lambda _q, _paths, ranked=ranked: ranked,
                                        verifier=verifier)
            self.assertEqual([lead["view"] for lead in result["leads"]], leads)
            row = result["rows"][0]
            self.assertEqual(tuple(row[key] for key in ("view", "frac50", "verdict", "band")),
                             shown)
            self.assertEqual((row["same_place"], result["errors"]), (bool(leads), []))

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
    def run_command(self, image, broken=(), unreadable=(), panos=None):
        from geochallenge import cli
        panos = panos or [{"id": f"P{n}", "lat": 1.0 + n / 10000, "lon": 2.0, "date": None,
                           "heading": None, "size": [2048, 1024]} for n in range(50)]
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
                              "frac50": 0.04, "same_place": True, "band": "same"},
                             {"id": "P3", "lat": 1.0, "lon": 2.0, "view": "/w.jpg",
                              "frac50": 0.03, "same_place": False, "band": "vehicle"}],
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
        self.assertEqual(seen["ids"],
                         ["P0"] + [f"P{n}" for n in range(3, photospheres.SPHERES_MAX)])
        self.assertEqual(result["leads"], [{"id": "P0", "lat": 1.0, "lon": 2.0}])
        self.assertNotIn("rows", result)  # the table lists them: the brain reads less
        self.assertIn("frac50 0.04 same yes view /v.jpg", result["table"])
        self.assertIn("frac50 0.03 same no (on a vehicle) view /w.jpg", result["table"])
        self.assertNotIn('"views"', json.dumps(result))
        errors = " ".join(result["errors"])
        self.assertIn("2 sphere lookups got no answer", result["table"].splitlines()[0])
        self.assertIn("found, 38 checked, out to 434 m", result["table"].splitlines()[0])
        self.assertIn("P1", errors)
        self.assertIn("P2", errors)
        self.assertFalse(os.path.exists(f"{self.out}/P2.jpg"))  # a broken file is not reused

    def test_spheres_beyond_the_inner_ring_keep_half_the_checks(self):
        # 30 spheres within 100 m and 30 beyond: nearest first alone stops at 210 m
        per_m = 1 / 111320
        panos = ([{"id": f"I{n}", "lat": 1.0 + 3 * n * per_m, "lon": 2.0} for n in range(30)]
                 + [{"id": f"O{n}", "lat": 1.0 - (120 + 10 * n) * per_m, "lon": 2.0}
                    for n in range(30)])
        result, seen, _find = self.run_command("q.jpg", panos=panos)
        self.assertEqual(len(seen["ids"]), photospheres.SPHERES_MAX)
        self.assertIn("found, 40 checked, out to 310 m", result["table"].splitlines()[0])

    def test_a_missing_photo_is_an_error_before_any_search(self):
        from geochallenge import cli
        with mock.patch.object(photospheres, "find") as find:
            result, _text = cli.cmd_photospheres(SimpleNamespace(
                image="/nowhere/q.jpg", lat=1.0, lon=2.0, radius_m=500.0, out=None))
        self.assertIn("/nowhere/q.jpg", result["error"])
        find.assert_not_called()

    def test_without_the_photo_the_nearest_spheres_are_listed_within_the_cap(self):
        result, seen, find = self.run_command(None)
        self.assertEqual((result["count"], seen), (50, {}))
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

    def test_a_photosphere_pass_outranks_the_brain_s_own_pick(self):
        # the brain claims a geocoded landmark 0.9 km off; the sphere that passed speaks
        claimed = {"kind": "claimed_tool_point", "lat": 1.008, "lon": 2.0, "radius_km": 1.0,
                   "place": "Fortville museum"}
        records = loop.evidence_from("photospheres q.jpg --lat 1 --lon 2 --out o/ps",
                                     self.LEADS)
        location, radius = loop._lead_location({"name": "Fortville museum"}, [], records,
                                               claimed=claimed)
        self.assertEqual((location["lat"], location["lon"], radius), (1.0, 2.0, 2.0))

    def test_a_check_of_another_image_says_nothing_about_the_query(self):
        files = SimpleNamespace(is_query=lambda image: image == "q.jpg")
        records = loop.evidence_from("photospheres other.jpg --lat 1 --lon 2 --out o/ps",
                                     self.LEADS, files=files)
        self.assertEqual([record["kind"] for record in records], ["not_query_image"])


class TestPanoramaPhoto(unittest.TestCase):
    """A 360 degree panorama is known by its shape and by its right edge going on at its left."""

    def told(self, columns, size=(2048, 1024), black_below=0, sky=40):
        import numpy as np
        from PIL import Image
        level = np.interp(np.arange(size[0]), np.linspace(0, size[0], len(columns)), columns)
        pixels = np.repeat(np.tile(level.astype(np.uint8), (size[1], 1))[..., None], 3, 2)
        pixels[:size[1] // 2] += np.uint8(sky)
        pixels = np.concatenate([pixels, np.zeros((black_below, size[0], 3), np.uint8)])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "photo.png")
            Image.fromarray(pixels).save(path)
            with mock.patch.dict(sys.modules, {"numpy": None}):  # every photo is asked, and a
                whole = photospheres.panorama_in(path)           # small install may lack it
            return whole and whole.size

    def test_the_edges_meet(self):
        self.assertEqual(self.told([10, 200, 60, 10]), (2048, 1024))

    def test_black_rows_that_a_download_left_below_are_cut_off(self):
        self.assertEqual(self.told([10, 200, 60, 10], black_below=80), (2048, 1024))
        self.assertIsNone(self.told([10, 200, 60, 10], size=(2048, 1104)))

    def test_an_ordinary_photo(self):
        self.assertIsNone(self.told([10, 200, 60, 40]))  # as wide, but its edges do not meet
        self.assertIsNone(self.told([10, 200, 60, 10], size=(2048, 1536)))  # another shape
        self.assertIsNone(self.told([90, 90]))  # nothing to tell from its columns
        self.assertIsNone(self.told([10, 200, 60, 10], sky=5))  # its edges are a frame
        self.assertIsNone(self.told([10, 200, 60, 10], size=(1024, 512)))  # views of 256 pixels


if __name__ == "__main__":
    unittest.main()
