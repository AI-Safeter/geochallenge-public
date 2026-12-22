import json
import math
import unittest

from geochallenge.clues.ranking import dedupe_rows, place_verdict
from unittest import mock

from geochallenge import tilesolve
from geochallenge.tilesolve import (adaptive_coarse, fine_pool, gated_rows, partial_error,
                                    verdict_reading)
from geochallenge.util import haversine_km


def _panos(step_m, count):
    """A line of panos every ``step_m`` metres at the equator."""
    return [{"panoid": f"p{i}", "lat": i * step_m / 111320.0, "lon": 0.0}
            for i in range(count)]


class TestAdaptiveCoarse(unittest.TestCase):
    def test_budget_is_respected(self):
        coarse, spacing = adaptive_coarse(_panos(5.0, 2000), n_max=50)
        self.assertLessEqual(len(coarse), 50)
        self.assertGreater(spacing, 40.0)

    def test_invariant_every_pano_is_near_an_embedded_one(self):
        panos = _panos(7.0, 1200)
        coarse, spacing = adaptive_coarse(panos, n_max=80)
        self.assertLessEqual(len(coarse), 80)
        for pano in panos:
            nearest = min(math.hypot((pano["lat"] - cand["lat"]) * 111320,
                                     (pano["lon"] - cand["lon"]) * 111320)
                          for cand in coarse)
            self.assertLessEqual(nearest, spacing + 1e-6)

    def test_small_set_keeps_40m(self):
        panos = _panos(50.0, 20)
        coarse, spacing = adaptive_coarse(panos, n_max=250)
        self.assertEqual(spacing, 40.0)
        self.assertEqual(len(coarse), len(panos))


class TestNear(unittest.TestCase):
    """`solve --near`: the tile around a point, sampled the denser the nearer to it."""
    POINT = (10.0, 20.0)

    def grid(self, step_m, side):
        step = step_m / 111320.0
        return [{"panoid": f"p{i}-{j}", "lat": 10.0 + i * step, "lon": 20.0 + j * step}
                for i in range(-side, side + 1) for j in range(-side, side + 1)]

    def rings(self, panos):
        """The panoramas of each ring."""
        km = [(haversine_km(*self.POINT, pano["lat"], pano["lon"]), pano) for pano in panos]
        edges = (0.0, *tilesolve.NEAR_RINGS_KM)
        return [[pano for far, pano in km if inner <= far < outer]
                for inner, outer in zip(edges, edges[1:])]

    def test_it_is_a_whole_tile_on_the_map(self):
        half = tilesolve.NEAR_HALF_DEG
        for point, box in ((self.POINT, (10 - half, 20 - half, 10 + half, 20 + half)),
                           ((-90.0, 180.0), (-90, 180 - half, half - 90, 180))):
            south, west, north, east = map(float, tilesolve.near_box(*point).split(","))
            for value, wanted in zip((south, west, north, east), box):
                self.assertAlmostEqual(value, wanted, places=4)

    def test_every_ring_has_its_share_and_no_gap_wider_than_its_spacing(self):
        panos = self.grid(100, 66)  # 17,689 of them, up to 9 km away
        coarse, spacings = tilesolve.near_coarse(panos, self.POINT)
        self.assertLessEqual(len(coarse), tilesolve.N_MAX_COARSE)
        self.assertGreater(len(coarse), 0.7 * tilesolve.N_MAX_COARSE)
        self.assertEqual(spacings, sorted(spacings))
        share = tilesolve.N_MAX_COARSE / len(spacings)
        for ring, some, spacing in zip(self.rings(panos), self.rings(coarse), spacings):
            self.assertGreater(len(some), min(len(ring), share / 2) - 1)
            for pano in ring[::7]:
                self.assertLessEqual(min(haversine_km(pano["lat"], pano["lon"], one["lat"],
                                                      one["lon"]) for one in some) * 1000,
                                     spacing + 1)

    def test_what_a_ring_leaves_over_goes_to_the_next(self):
        panos = self.grid(700, 9)  # 361 of them, 3 within a kilometre of the point
        self.assertEqual(len(tilesolve.near_coarse(panos, self.POINT)[0]), len(panos))
        self.assertEqual(tilesolve.near_coarse([], self.POINT)[0], [])

    def test_a_solve_samples_the_neighbourhood_first_and_then_finer(self):
        asked = []
        with mock.patch.object(tilesolve, "coverage_panos", return_value=self.grid(100, 66)), \
                mock.patch.object(tilesolve, "fetch_headings",
                                  lambda panos, cache: asked.append(panos) or []):
            for near in (None, self.POINT):
                result = tilesolve.run("q.png", tilesolve.near_box(*self.POINT), None,
                                       cache=mock.Mock(downloads=0), near=near)
                self.assertEqual(result["stages"]["fine_panos"], 0)  # a second round ran
        inside = [len(self.rings(panos)[0]) for panos in (asked[0], asked[2])]
        self.assertGreater(inside[1], 10 * inside[0])


class TestPlaceVerdict(unittest.TestCase):
    def _row(self, lat, lon, panoid, masked, yaw=0.0):
        return {"lat": lat, "lon": lon, "panoid": panoid, "yaw": yaw,
                "frac50_masked": masked}

    def test_correct_top_is_found(self):
        # correct tops have top / max-beyond-300 m >= 59
        rows = [self._row(0, 0, "A", 0.35),
                self._row(0.0005, 0, "B", 0.02),   # distinct pano within 80 m
                self._row(0.01, 0, "C", 0.005)]    # far row
        gate = place_verdict(rows)
        self.assertEqual(gate["verdict"], "FOUND")
        self.assertAlmostEqual(gate["margin"], 70.0)

    def test_a_pair_of_faint_matches_is_not_a_find(self):
        # a solve compares hundreds of views: over 160 tiles without the place the best wrong
        # pair scored 0.0035 and 0.0034; of 25 whose best view was at the place, 23 scored
        # 0.0193 or more (that one's second view 0.0094)
        for top, second, outcome in ((0.0035, 0.0034, "LEAD"), (0.0193, 0.0094, "FOUND")):
            gate = place_verdict([self._row(0, 0, "A", top), self._row(0.0005, 0, "B", second)])
            self.assertEqual(gate["verdict"], outcome)
            self.assertTrue(gate["checks"]["two_view"])
        text = verdict_reading(place_verdict([self._row(0, 0, "A", 0.0035)]))
        self.assertIn("0.0035 is under 0.01", text)
        self.assertNotIn("may claim", text)
        # only too faint: a point worth naming (0.0075, 94 m off; no wrong one in 160 tiles)
        faint = [self._row(0, 0, "A", 0.0075), self._row(0.0005, 0, "B", 0.007)]
        for more, offered in (([], True), ([self._row(0.01, 0, "C", 0.002)], False)):
            gate = place_verdict(faint + more)
            self.assertEqual((gate["verdict"], "may claim" in verdict_reading(gate)),
                             ("LEAD", offered))

    def test_wrong_top_ratio_is_not_found(self):
        # wrong tops have top / max-beyond-300 m <= 1.25
        rows = [self._row(0, 0, "A", 0.0069),
                self._row(0.0005, 0, "B", 0.004),
                self._row(0.01, 0, "C", 0.0055)]
        gate = place_verdict(rows)
        self.assertNotEqual(gate["verdict"], "FOUND")
        self.assertFalse(gate["checks"]["far"])

    def test_an_impostor_masked_is_low(self):
        # raw frac50 0.0041-0.0069 on road pixels masks down to <= 0.0002
        rows = [self._row(0, 0, "A", 0.0002), self._row(0.0009, 0, "B", 0.0001)]
        gate = place_verdict(rows)
        self.assertNotEqual(gate["verdict"], "FOUND")
        self.assertFalse(gate["checks"]["top"])

    def test_stage_b_only_never_found(self):
        rows = [self._row(0, 0, "A", 0.35), self._row(0.0005, 0, "B", 0.02)]
        self.assertEqual(place_verdict(rows, allow_found=False)["verdict"], "LEAD")

    def test_duplicate_rows_are_deduped(self):
        rows = [self._row(0, 0, "A", 0.1, yaw=1), self._row(0, 0, "A", 0.2, yaw=2),
                self._row(0.0005, 0, "B", 0.01)]
        deduped = dedupe_rows(rows)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["frac50_masked"], 0.2)


class TestVerdictReading(unittest.TestCase):
    """A benchmark run (2026-12-12): a partial solve's top was 0.26 km off, but the session read only
    "NONE does not rule this bbox out" and filed the country point, 56 km off."""

    def _row(self, lat, panoid, masked):
        return {"lat": lat, "lon": 0.0, "panoid": panoid, "yaw": 0.0, "frac50_masked": masked}

    def _lead(self):
        # a benchmark shape: the same road 356 m on scores 0.78x the top
        return place_verdict([self._row(0, "A", 0.0613), self._row(0.0005, "B", 0.0612),
                              self._row(0.0032, "C", 0.0477)])

    def test_the_gate_reports_how_far_the_far_row_is(self):
        gate = self._lead()
        self.assertEqual(gate["verdict"], "LEAD")
        self.assertEqual(gate["far_m"], 356)

    def test_a_lead_names_the_failed_check_and_that_its_top_may_be_claimed(self):
        text = verdict_reading(self._lead())
        for shown in ("failed far", "356 m", "0.0477", "may claim"):
            self.assertIn(shown, text)

    def test_a_none_says_it_rules_out_only_its_tile(self):
        # a pilot session (2026-12-13): a NONE on the ring's best tile sent the session back
        # to other countries; the place was the ring's third tile, where solve finds it
        gate = place_verdict([self._row(0, "A", 0.0005), self._row(0.01, "C", 0.0003)])
        self.assertEqual(gate["verdict"], "NONE")
        text = verdict_reading(gate)
        self.assertIn("this tile only", text)
        self.assertIn("next tile", text)
        # a partial NONE's header says it does not rule the bbox out: no contradiction
        self.assertNotIn("rules out", text)

    def test_a_noise_level_lead_does_not_offer_its_top(self):
        # a benchmark photo (2026-12-12): a LEAD whose top scored 0.0012, three checks failed
        gate = place_verdict([self._row(0, "A", 0.0012), self._row(0.01, "C", 0.0001)])
        self.assertEqual(gate["verdict"], "LEAD")
        self.assertNotIn("may claim", verdict_reading(gate))

    def test_a_diffuse_top_is_not_offered(self):
        # foliage look-alikes (vmatch): frac50 0.003-0.010 with no near-certain match
        rows = [{**self._row(0, "A", 0.006), "frac90": 0.0}, self._row(0.01, "C", 0.0001)]
        gate = place_verdict(rows)
        self.assertEqual(gate["verdict"], "LEAD")
        self.assertFalse(gate["checks"]["sharp"])
        self.assertNotIn("may claim", verdict_reading(gate))

    def test_stage_b_rows_nominate_when_stage_c_refined_nothing(self):
        # stage B scored a view at 0.05; stage C gave no row (out of time, every fetch failed)
        stage_b = [{"lat": 0.0, "lon": 0.0, "panoid": "A", "yaw": 0.0, "frac50": 0.05,
                    "frac90": 0.01},
                   {"lat": 0.0003, "lon": 0.0, "panoid": "B", "yaw": 0.0, "frac50": 0.01,
                    "frac90": 0.01}]
        rows, allow_found = gated_rows(stage_b, [], clusters=stage_b[:1])
        self.assertFalse(allow_found)
        gate = place_verdict(rows, allow_found=allow_found)
        self.assertEqual(gate["verdict"], "LEAD")
        self.assertEqual(gate["top"]["panoid"], "A")
        text = verdict_reading({**gate, "stage_b_only": True})
        self.assertNotIn("no view reached", text)
        self.assertIn("stage C refined nothing", text)

    def test_without_a_stage_c_seed_the_gate_reads_nothing(self):
        stage_b = [{"lat": 0.0, "lon": 0.0, "panoid": "A", "yaw": 0.0, "frac50": 0.0015}]
        self.assertEqual(gated_rows(stage_b, [], clusters=[]), ([], False))
        refined = [{**stage_b[0], "frac50_masked": 0.2}]
        self.assertEqual(gated_rows(stage_b, refined, clusters=stage_b), (refined, True))

    def test_a_found_says_every_check_passed(self):
        gate = place_verdict([self._row(0, "A", 0.35), self._row(0.0005, "B", 0.02),
                              self._row(0.01, "C", 0.005)])
        self.assertIn("every check passed", verdict_reading(gate))

    def test_a_partial_lead_counts_every_scored_view_and_keeps_its_top(self):
        text = partial_error(["out of time (16/140 views scored)"], "LEAD", 1090)
        self.assertIn("1090 views", text)
        self.assertNotIn("does not rule", text)

    def test_a_partial_none_does_not_rule_the_bbox_out(self):
        text = partial_error(["out of time (16/140 views scored)"], "NONE", 1090)
        self.assertIn("does not rule this bbox out", text)


class TestFinePool(unittest.TestCase):
    """A benchmark photo (2026-12-12): the match peak was ~20 m wide (0.075 at the place, 0.0165 at
    16 m, 0.0004 at 40 m); 40 m thinning of a point-searched pool kept a panorama 22 m off
    (stage B 0.0017, under the stage-C seed) and dropped closer ones."""

    def test_a_searched_pool_keeps_panoramas_16_m_apart(self):
        panos = _panos(16.0, 20)
        self.assertEqual(len(fine_pool(panos, panos[:1], searched=True)), 19)

    def test_a_crowded_searched_pool_keeps_the_panoramas_nearest_the_tops(self):
        # a dense town: a 10 m grid around three tops is several times the cap; the cut
        # must keep what lies next to each top, not every k-th panorama in list order
        step = 10.0 / 111320.0
        tops = [{"panoid": f"top{k}", "lat": 0.0, "lon": k * 0.02} for k in range(3)]
        panos = list(tops)
        for k, top in enumerate(tops):
            for i in range(-30, 31):
                for j in range(-30, 31):
                    if i or j:
                        panos.append({"panoid": f"g{k}_{i}_{j}", "lat": top["lat"] + i * step,
                                      "lon": top["lon"] + j * step})
        pool = fine_pool(panos, tops, searched=True)
        self.assertLessEqual(len(pool), tilesolve.N_MAX_COARSE * 2)
        kept = {pano["panoid"] for pano in pool}
        for k in range(3):  # every top and a neighbour within 20 m of it survive
            self.assertIn(f"top{k}", kept)
            self.assertTrue(any(f"g{k}_{i}_{j}" in kept for i in (-2, -1, 0, 1, 2)
                                for j in (-2, -1, 0, 1, 2)))
        # the cut falls on the far edge (an every-k-th cut kept rows out to 300 m)
        farthest = max(min(math.hypot(pano["lat"] - top["lat"], pano["lon"] - top["lon"])
                           for top in tops) * 111320.0 for pano in pool)
        self.assertLess(farthest, 250.0)

    def test_an_indexed_pool_is_still_thinned(self):
        panos = _panos(16.0, 20)
        self.assertLess(len(fine_pool(panos, panos[:1], searched=False)), 10)


class TestStageCCount(unittest.TestCase):
    def test_the_log_counts_the_views_scored_not_the_views_fetched(self):
        # out of time after 2 of 4 fetched views: the partial header must not claim 4
        cluster = {"lat": 0.0, "lon": 0.0, "yaw": 0.0, "frac50": 0.01}
        fetched = [{"pano": {"panoid": f"p{i}", "lat": 0.0, "lon": 0.0}, "yaw": 0.0,
                    "path": f"v{i}.jpg"} for i in range(4)]
        log = []
        with mock.patch.object(tilesolve, "fetch_views", lambda tasks, cache: fetched), \
                mock.patch.object(tilesolve, "older_near", lambda cluster: []), \
                mock.patch.object(tilesolve, "roma_frac50",
                                  lambda session, paths, **kw: {"v0.jpg": 0.01, "v1.jpg": 0.0}):
            tilesolve.stage_c([cluster], [{"panoid": "p0", "lat": 0.0, "lon": 0.0}], None,
                              None, log=log, errors=[])
        self.assertEqual((log[0]["views"], log[0]["scored"]), (4, 2))


class TestRefinement(unittest.TestCase):
    """Stage C is the slowest part: 540 pairs, 10 minutes, for one spot with 54 captures."""

    def refine(self, clusters, tile):
        asked, self.older = [], []

        def fetch(tasks, cache):
            return [{"pano": pano, "yaw": yaw, "path": f"{pano['panoid']}_{yaw:g}"}
                    for pano, yaw in tasks]

        def roma(session, paths, **_kwargs):
            asked.append(list(paths))
            return {path: 0.001 for path in paths}
        log = []
        with mock.patch.object(tilesolve, "fetch_views", fetch), \
                mock.patch.object(tilesolve, "older_near",
                                  lambda cluster: self.older.append(cluster["lat"]) or []), \
                mock.patch.object(tilesolve, "roma_frac50", roma):
            rows = tilesolve.stage_c(clusters, tile, None, None, log=log, errors=[])
        return rows, asked, log

    def test_only_headings_near_the_seeds_are_scored(self):
        # 40 stored refinements: every verdict stood without the views that look away from it
        _rows, asked, _log = self.refine([{"lat": 0.0, "lon": 0.0, "yaw": 270.0, "frac50": 0.01}],
                                         [{"panoid": "a", "lat": 0.0, "lon": 0.0}])
        self.assertEqual(sorted(asked[0]), ["a_225", "a_255", "a_270", "a_285", "a_315"])

    def test_a_seed_that_matched_nothing_is_refined_all_round(self):
        # a development photo (2026-12-22): the seed looked north (0.0005), the photo west
        # (0.0193 at the panorama beside it); with headings near the seed's own it was a NONE
        _rows, asked, _log = self.refine([{"lat": 0.0, "lon": 0.0, "yaw": 90.0, "frac50": 0.0005}],
                                         [{"panoid": "a", "lat": 0.0, "lon": 0.0}])
        self.assertEqual({int(path[2:]) for path in asked[0]}, {*range(0, 360, 45), 75, 105})

    def test_every_panorama_near_a_seed_that_matched_is_refined(self):
        seed = {"lat": 0.0, "lon": 0.0, "yaw": 0.0}
        for score, panos in ((0.002, 15), (0.0019, tilesolve.LOW_SEED_PANOS)):
            log = self.refine([{**seed, "frac50": score}], _panos(4.0, 15))[2]
            self.assertEqual(log[0]["panos"], panos, score)

    def test_a_spot_seen_in_two_directions_counts_once(self):
        # counted twice, it cost the third spot its older captures and the twelfth its turn
        def seed(lat, yaw=0.0):
            return {"panoid": f"{lat}", "lat": lat, "lon": 0.0, "yaw": yaw, "frac50": 0.01}
        spots, other_way = [seed(round(0.01 * k, 2)) for k in range(13)], seed(0.0004, 180.0)
        for place in (1, 5):  # its second direction is the next best seed, or a later one
            seeds = [*spots[:place], other_way, *spots[place:]]
            log = self.refine(seeds, seeds)[2]
            self.assertEqual([entry["cluster"][0] for entry in log],
                             [row["lat"] for row in seeds[:-1]])
            self.assertEqual(self.older, [0.0, 0.01, 0.02])  # asked for once a spot

    def test_a_view_two_spots_share_is_scored_once(self):
        tile = _panos(35.0, 5)  # the spots are 70 m apart: p1 is within 60 m of both
        seeds = [{**pano, "yaw": 90.0, "frac50": 0.01} for pano in (tile[0], tile[2])]
        rows, asked, log = self.refine(seeds, tile[:3])
        scored = [path for paths in asked for path in paths]
        self.assertEqual(len(scored), len(set(scored)))
        self.assertEqual(len(rows), 3 * 5)
        self.assertEqual([(entry["wanted"], entry["scored"]) for entry in log], [(10, 10)] * 2)


class TestUnscoredRivals(unittest.TestCase):
    """The far check passes on a rival it never saw. A benchmark tile's wrong pair (0.0035 and
    0.0034, 152 km off) was a LEAD only because a rival was scored before the time ran out."""

    PLACE = {"a": (0.0, 0.02), "b": (0.0001, 0.021), "c": (0.0002, 0.02)}  # "b" is the seed
    SECOND = {name: (spot[0], 0.0021, 0.04) for name, spot in PLACE.items()}  # after a rival

    def solve(self, top=0.04, rivals=(0.02,), cut="", broken="", missing="", gap=(), dead="",
              place=None, first=100, rival=(0.0025, 0.0025), yaws={}, early=0, sharp=None):
        """run() on made-up panoramas, {name: (latitude, stage-B score, stage-C score)}: three
        at the place, one look-alike per latitude in ``rivals``. ``cut``: the time runs out in
        stage B, or before this panorama's views are scored; ``broken``: its views fail in the
        matcher; ``missing``: they cannot be downloaded (one or more); ``gap``: one view cannot;
        ``dead``: the matcher is lost when it comes to this panorama; ``first``: how many views
        the first pass scores; ``rival``: the scores of a look-alike; ``yaws``: where a
        panorama looks (0); ``early``: the matcher stops by itself after so many views;
        ``sharp``: the strict score of every view, or of some, by panorama. ``self.passes``: the
        views of every pass of stage B; ``self.deadlines``: the time limit of every call."""
        spots = {**(place or {name: (*spot, top) for name, spot in self.PLACE.items()}),
                 **{f"r{k}": (lat, *rival) for k, lat in enumerate(rivals)}}
        panos = [{"panoid": name, "lat": spot[0], "lon": 0.0} for name, spot in spots.items()]

        self.passes, self.deadlines = [], []

        def roma(session, paths, positions=None, errors=None, early_exit=False, extra=None,
                 deadline=None):
            self.deadlines.append(deadline)
            extra.update({path: {"frac90": sharp.get(path) if isinstance(sharp, dict) else sharp}
                          for path in paths})
            if early and early_exit:
                paths = paths[:early]
            if positions:
                self.passes.append(list(paths))
            if cut in (["stage B", f"pass {len(self.passes)}"] if positions else paths):
                errors.append("out of time (104/230 views scored)")
            if dead in paths and not positions:
                errors.append("roma: CUDA error: device lost (0/10 views scored)")
            return {path: spots[path][1 if positions else 2] for path in paths
                    if positions or path not in (cut, broken, dead)}

        def views(tasks, cache):
            return [{"pano": pano, "yaw": yaw, "path": pano["panoid"]} for pano, yaw in tasks
                    if pano["panoid"] not in missing.split() and (pano["panoid"], yaw) != gap]
        with mock.patch.object(tilesolve, "coverage_panos", lambda box: panos), \
                mock.patch.object(tilesolve, "STAGE_B_FIRST", first), \
                mock.patch.object(tilesolve, "fetch_headings", lambda panos, cache: []), \
                mock.patch.object(tilesolve, "rank_by_vpr", lambda groups, session, **kw: [
                    {"pano": pano, "best": (0.5, yaws.get(pano["panoid"], 0.0), pano["panoid"])}
                    for pano in panos]), \
                mock.patch.object(tilesolve, "older_near", lambda cluster: []), \
                mock.patch.object(tilesolve, "fetch_views", views), \
                mock.patch.object(tilesolve, "roma_frac50", roma):
            return tilesolve.run("q.png", "0,0,1,1", None, cache=mock.Mock(downloads=0),
                                 deadline=9e9)

    def test_a_found_with_an_unscored_rival_is_a_lead(self):
        for case in (dict(cut="r0"), dict(cut="c"), dict(cut="stage B"),  # half-way, not begun
                     dict(cut="c", top=0.06), dict(cut="stage B", top=0.06),  # however strong
                     dict(cut="r0", rivals=[0.0012]),  # 130 m off: its panoramas reach further
                     dict(broken="r0"), dict(broken="r1", rivals=[0.02, 0.0201]),  # one spot
                     dict(missing="r0"), dict(gap=("r0", 45.0)),
                     dict(missing="r0", place=self.SECOND),  # the place comes after it
                     dict(broken="r0", place=self.SECOND),
                     dict(rivals=[0.02 * k for k in range(1, 13)])):  # a 13th spot
            result = self.solve(**case)
            self.assertEqual((result["verdict"], result.get("rivals_unscored")),
                             ("LEAD", True), case)
            self.assertTrue(all(result["gate_checks"].values()), case)
            self.assertIn(result["top"]["panoid"], self.PLACE, case)
            self.assertIn("not every look-alike spot", result["reading"])
            self.assertIn("may claim", result["reading"])
            self.assertNotIn("FOUND needs", result["reading"])  # its top is far above that
            if "cut" in case or "missing" in case:  # a session may solve the box again
                self.assertTrue(result["partial"], case)
                self.assertEqual(result["error"].startswith("download failed"), "missing" in case)
                self.assertIn("the LEAD rests on those", result["error"])

    def test_a_found_stands_when_no_rival_is_missing(self):
        for case in (dict(), dict(rivals=[0.02 * k for k in range(1, 12)]),
                     dict(gap=("a", 45.0)),  # a view of the place itself
                     dict(cut="c", rivals=[]),  # cut inside the tile's only spot
                     # a view of the place's other direction, 85 m from the top
                     dict(place={"b": (0.0, 0.021, 0.03), "a": (-0.00036, 0.02, 0.04),
                                 "c": (0.00041, 0.0025, 0.001)}, yaws={"c": 180.0}, rivals=(),
                          gap=("c", 225.0)),
                     dict(top=0.05)):  # so strong that the run stops by itself
            result = self.solve(**case)
            self.assertEqual(result["verdict"], "FOUND", case)
            self.assertNotIn("rivals_unscored", result)
            if "cut" in case:
                self.assertIn("the FOUND stands", result["error"])

    def weak(self, top):
        """A place whose first views hardly match; refined, it scores ``top``."""
        return {name: (spot[0], 0.0006, top) for name, spot in self.PLACE.items()}

    def test_the_other_views_are_scored_only_as_rivals_of_a_find(self):
        # 200 pairs, 4 minutes: in 27 stored solves on the right tile the place was among the
        # first 45 views
        for case, passes, spots, verdict in (
                (dict(), 2, 2, "FOUND"),  # r0 is refined, and no rival
                (dict(rival=(0.0025, 0.03)), 2, 2, "LEAD"),  # refined, it is one
                (dict(rival=(0.0019, 0.03)), 2, 1, "FOUND"),  # it does not even match a little
                (dict(rivals=[0.0004]), 2, 1, "FOUND"),  # 33 m from the seed: the same spot
                (dict(rivals=[0.0004], yaws={"r0": 180.0}), 2, 2, "FOUND"),  # it looks away
                (dict(place=self.weak(0.04)), 2, 2, "FOUND"),
                # a find from a seed of 0.0006: what matched better than that seed is a rival
                (dict(place=self.weak(0.04), rival=(0.0019, 0.03)), 2, 2, "LEAD"),
                (dict(place=self.weak(0.04), rival=(0.0005, 0.03)), 2, 1, "FOUND"),
                (dict(top=0.06), 1, 1, "FOUND"),  # so strong that the run stops by itself
                (dict(place={"a": (-0.0004, 0.02, 0.06), "b": (0.0001, 0.021, 0.05),
                             "c": (0.0005, 0.02, 0.03)}), 1, 1, "FOUND"),  # as strong as that
                (dict(top=0.009), 1, 1, "LEAD"),  # no find to protect
                (dict(place=self.weak(0.0028)), 1, 1, "NONE")):
            result = self.solve(first=3, **case)
            self.assertEqual((result["verdict"], len(self.passes),
                              len(result["stages"]["stage_c_log"])), (verdict, passes, spots), case)
            self.assertNotIn("rivals_unscored", result)
            self.assertNotIn("error", result)
            self.assertEqual(self.passes[0], ["a", "b", "c"])

    def test_a_rival_refined_in_the_first_pass_is_not_refined_again(self):
        result = self.solve(first=4, rivals=(0.02, 0.0203))  # the second view is 33 m further
        self.assertEqual((result["verdict"], len(self.passes),
                          len(result["stages"]["stage_c_log"])), ("FOUND", 2, 2))

    def test_a_rival_of_a_weak_find_is_refined_as_well_as_it_matched(self):
        # all round if it matched nothing; and of those only the best: each costs 100 pairs
        rivals = (0.02, 0.05)
        for score, spots in ((0.0025, [tilesolve.STAGE_C_TURNS] * 2),
                             (0.0019, [tilesolve.LOW_SEED_TURNS])):
            log = self.solve(place=self.weak(0.04), first=3, rivals=rivals,
                             rival=(score, 0.001))["stages"]["stage_c_log"]
            self.assertEqual([entry["wanted"] for entry in log],
                             [3 * len(tilesolve.LOW_SEED_TURNS), *map(len, spots)], score)

    def test_a_faint_top_is_told_as_it_is(self):
        # a top of 0.003 to 0.01 that failed every check read "no view reached 0.003"
        alone = {"a": (0.0, 0.02, 0.009)}
        for case in (dict(place=alone), dict(place={"a": (0.0, 0.009, 0.12)}, missing="a",
                                             rival=(0.001, 0.001))):  # never refined
            result = self.solve(**case)
            self.assertEqual((result["verdict"], result["top"]["panoid"]), ("LEAD", "a"))
            self.assertIn("the top's 0.009 is under 0.01", result["reading"])
            self.assertNotIn("may claim", result["reading"])
            self.assertNotIn("were compared", result["reading"])
        self.assertIn("1 of 2 ranked views were compared",
                      self.solve(place=alone, first=1)["reading"])

    def test_an_early_stop_leaves_no_rival_out(self):
        # stage B stops by itself at a strong match; refined, that may be less strong, or none
        held = self.solve(early=3, rival=(0.0025, 0.03))
        self.assertEqual((held["verdict"], self.passes), ("LEAD", [["a", "b", "c"], ["r0"]]))
        faded = self.solve(early=3, rivals=(0.02, 0.0201), rival=(0.02, 0.04), place={
            name: (spot[0], 0.06, 0.0028) for name, spot in self.PLACE.items()})
        self.assertEqual((faded["verdict"], faded["top"]["panoid"]), ("FOUND", "r0"))

    def test_a_strong_match_with_a_look_alike_is_marked(self):
        # three development photos: the exact spot scored 0.045-0.10, another on its road more
        # than a tenth of that. The mark makes it a lead of the run, never a confirmation
        for case, marked in ((dict(rival=(0.0025, 0.03)), True), (dict(), None),
                             (dict(rival=(0.0025, 0.002), top=0.009), None),  # too faint
                             (dict(rival=(0.0025, 0.03), place={"a": (0.0, 0.02, 0.04)}), None),
                             (dict(rival=(0.0025, 0.03), sharp={"a": 0.0}), None),  # diffuse
                             (dict(missing="a b c r0", rival=(0.02, 0.03)), None)):  # not refined
            result = self.solve(**case)
            self.assertEqual(result.get("look_alike"), marked, case)
            self.assertEqual(result["verdict"], "LEAD" if case else "FOUND")

    def test_only_a_sharp_match_at_full_size_is_a_find(self):
        blurred = self.solve(sharp=0.0)  # a forest matches everywhere, never sharply
        self.assertEqual((blurred["verdict"], blurred["gate_checks"]["sharp"]), ("LEAD", False))
        self.assertEqual(self.solve(missing="a b c", rivals=())["verdict"], "LEAD")

    def test_every_matcher_call_knows_the_time_limit(self):
        self.solve(first=3)
        self.assertEqual(self.deadlines, [9e9] * 4)  # two passes, each with a refinement

    def test_the_rivals_are_judged_beside_the_find(self):
        # a second strong match down the same road must not end the search for rivals: the
        # harmless spot after it, never refined, made this find a lead
        road = {**self.PLACE, "a": (0.0, 0.02, 0.045), "b": (0.0001, 0.021, 0.04),
                "c": (0.0002, 0.02, 0.04), "d": (0.0015, 0.0025, 0.055),
                "e": (0.00155, 0.0024, 0.055), "f": (0.02, 0.0023, 0.0005)}
        result = self.solve(place=road, rivals=(), first=3)
        self.assertEqual((result["verdict"], len(self.passes),
                          len(result["stages"]["stage_c_log"])), ("FOUND", 2, 3))

    def test_a_none_says_how_many_views_it_compared(self):
        weak = self.weak(0.0028)
        self.assertIn("3 of 4 ranked views", self.solve(place=weak, first=3)["reading"])
        reading = self.solve(place=weak, rivals=())["reading"]
        self.assertIn("NONE: no view reached a match score of 0.003. A NONE speaks", reading)

    def test_the_point_of_the_top_is_told_before_the_long_lists(self):
        # a brain reads the first 1200 characters of a command it did not run itself
        for case in (dict(rival=(0.0025, 0.03)), dict(cut="stage B")):
            result = self.solve(**case)
            self.assertIn('"panoid": "a"', json.dumps(result)[:1200], case)
            self.assertIn("may claim", json.dumps(result)[:1200], case)

    def test_only_a_seed_that_matched_nothing_is_refined_all_round(self):
        for place, turns in ((None, tilesolve.STAGE_C_TURNS),
                             (self.weak(0.04), tilesolve.LOW_SEED_TURNS)):
            log = self.solve(place=place, rivals=())["stages"]["stage_c_log"]
            self.assertEqual([entry["wanted"] for entry in log], [3 * len(turns)])

    def test_a_find_whose_rivals_ran_out_of_time_is_a_lead(self):
        for case, passes in ((dict(cut="pass 2"), 2),
                             (dict(cut="pass 2", place=self.weak(0.04)), 2),
                             (dict(broken="r0"), 2), (dict(gap=("r0", 45.0)), 2),
                             (dict(missing="r0"), 2),  # found, but never compared at full size
                             (dict(cut="c"), 1)):  # in the place's own spot: r0 is never scored
            result = self.solve(first=3, **case)
            self.assertEqual((result["verdict"], result.get("rivals_unscored")), ("LEAD", True))
            self.assertIn(result["top"]["panoid"], self.PLACE)
            self.assertEqual(len(self.passes), passes, case)

    def test_a_dead_matcher_is_not_asked_for_the_next_spot(self):
        log = self.solve(dead="r0", place=self.SECOND)["stages"]["stage_c_log"]
        self.assertEqual([entry["scored"] for entry in log], [0])

    def test_the_run_stops_by_itself_on_a_strong_match_only(self):
        # the last: a view 100 m from the top has a third of its score
        unsettled = {"a": (0.0, 0.03, 0.03), "b": (0.00045, 0.02, 0.06),
                     "c": (-0.00045, 0.01, 0.02)}
        for case, spots in ((dict(top=0.04), 2), (dict(top=0.05), 1), (dict(place=unsettled), 2)):
            self.assertEqual(len(self.solve(**case)["stages"]["stage_c_log"]), spots, case)


class TestLowSeeds(unittest.TestCase):
    """A benchmark photo (2026-12-12): on its true tile, 40 m thinning sampled a panorama 25 m
    from the place (stage B 0.0006, under the 0.002 seed) and never the one at it, which
    scores 0.099: with no seed, stage C refines around the best stage-B rows anyway."""

    def _row(self, lat, frac50):
        return {"lat": lat, "lon": 0.0, "panoid": f"p{lat}", "yaw": 0.0, "frac50": frac50}

    def test_with_no_seed_only_the_best_row_is_refined(self):
        # a pilot session (2026-12-13): two low seeds on a wrong tile cost 490 pairs (470 s)
        # on rows of 0.0005 and 0.0003; the hit above came from the best row alone
        rows = [self._row(0.0, 0.0006), self._row(0.0002, 0.0005), self._row(0.01, 0.0004),
                self._row(0.02, 0.0)]
        self.assertEqual([row["lat"] for row in tilesolve.seed_clusters(rows)], [0.0])
        self.assertEqual(tilesolve.seed_clusters(rows[3:]), [])

    def test_a_dense_spot_keeps_every_panorama_near_a_low_seed(self):
        # over 43 saved clusters the 10th-nearest panorama lay at a median 46 m, but at 22-29 m
        # in the 4 densest: the dev hit sat 26 m from its seed, so 30 m always stays
        cluster = {"lat": 0.0, "lon": 0.0, "yaw": 0.0, "frac50": 0.0006}
        tile = [{"panoid": f"p{i}", "lat": i * 0.00002, "lon": 0.0} for i in range(20)]  # 2.2 m
        asked = []

        def fetch(tasks, cache):
            asked.extend(tasks)
            return [{"pano": pano, "yaw": yaw, "path": f"{pano['panoid']}_{yaw}.jpg"}
                    for pano, yaw in tasks]
        from geochallenge.providers import streetview_web as sv
        with mock.patch.object(tilesolve, "fetch_views", fetch), \
                mock.patch.object(sv, "find_official", lambda lat, lon, radius=50: {}), \
                mock.patch.object(tilesolve, "roma_frac50",
                                  lambda session, paths, **kw: {path: 0.0 for path in paths}):
            tilesolve.stage_c([cluster], tile, None, None, log=[], errors=[])
        panoids = {pano["panoid"] for pano, _yaw in asked}
        self.assertEqual(panoids, {f"p{i}" for i in range(14)})  # 13 x 2.2 m = 29 m

    def test_a_low_seed_refines_only_its_nearest_panoramas(self):
        # the hit above was the 7th-nearest of 16 panoramas within 60 m of its seed (26 m)
        cluster = {"lat": 0.0, "lon": 0.0, "yaw": 0.0, "frac50": 0.0006}
        tile = [{"panoid": f"p{i}", "lat": i * 0.00003, "lon": 0.0} for i in range(20)]
        asked = []

        def fetch(tasks, cache):
            asked.extend(tasks)
            return [{"pano": pano, "yaw": yaw, "path": f"{pano['panoid']}_{yaw}.jpg"}
                    for pano, yaw in tasks]
        # older captures of the nearest spots must not push current panoramas out of the cap
        older = [{"panoid": f"old{i}", "lat": i * 0.00003, "lon": 0.0, "date": "2019-5"}
                 for i in (0, 1, 2, 15)]
        from geochallenge.providers import streetview_web as sv
        with mock.patch.object(tilesolve, "fetch_views", fetch), \
                mock.patch.object(sv, "find_official",
                                  lambda lat, lon, radius=50: {"older": older}), \
                mock.patch.object(tilesolve, "roma_frac50",
                                  lambda session, paths, **kw: {path: 0.0 for path in paths}):
            tilesolve.stage_c([cluster], tile, None, None, log=[], errors=[])
        panoids = {pano["panoid"] for pano, _yaw in asked}
        self.assertEqual(panoids, {f"p{i}" for i in range(tilesolve.LOW_SEED_PANOS)}
                         | {"old0", "old1", "old2"})  # old15 lies beyond the kept panoramas

    def test_two_views_of_one_spot_that_look_apart_are_two_seeds(self):
        # each is refined within 45 degrees of its own heading
        rows = [self._row(0.0, 0.0035), {**self._row(0.0004, 0.003), "yaw": 180.0},
                {**self._row(0.0002, 0.0025), "yaw": 315.0},
                {**self._row(0.0003, 0.0022), "yaw": 90.0}, self._row(0.01, 0.002)]
        self.assertEqual([row["lat"] for row in tilesolve.seed_clusters(rows)],
                         [0.0, 0.0004, 0.0003, 0.01])

    def test_a_real_seed_is_refined_alone(self):
        rows = [self._row(0.0, 0.004), self._row(0.01, 0.0006)]
        self.assertEqual([row["lat"] for row in tilesolve.seed_clusters(rows)], [0.0])

    def test_a_low_seed_refinement_counts_only_if_it_clears_the_bar(self):
        stage_b = [self._row(0.0, 0.0006)]
        weak = [{**stage_b[0], "frac50": 0.001, "frac50_masked": 0.001}]
        strong = [{**stage_b[0], "frac50": 0.099, "frac50_masked": 0.099}]
        self.assertEqual(gated_rows(stage_b, weak, stage_b, low=True), ([], False))
        self.assertEqual(gated_rows(stage_b, [], stage_b, low=True), ([], False))
        self.assertEqual(gated_rows(stage_b, strong, stage_b, low=True), (strong, True))


class TestOlderCaptures(unittest.TestCase):
    """Two benchmark photos (2026-12-12): at the place, an older capture scored 0.038 and
    0.058 where the current one scored 0.0027 and 0.011; stage C asks for a spot's older
    captures and refines them too."""

    def test_stage_c_refines_the_older_captures_of_a_cluster(self):
        from geochallenge.providers import streetview_web as sv
        cluster = {"lat": 0.0, "lon": 0.0, "yaw": 0.0, "frac50": 0.01}
        tile = [{"panoid": "now", "lat": 0.0, "lon": 0.0}]
        asked = []

        def fetch(tasks, cache):
            asked.extend(tasks)
            return [{"pano": pano, "yaw": yaw, "path": f"{pano['panoid']}_{yaw}.jpg"}
                    for pano, yaw in tasks]
        older = [{"panoid": "old", "lat": 0.00002, "lon": 0.0, "date": "2023-8"},
                 {"panoid": "far", "lat": 0.01, "lon": 0.0, "date": "2019-5"}]
        with mock.patch.object(tilesolve, "fetch_views", fetch), \
                mock.patch.object(sv, "find_official",
                                  lambda lat, lon, radius=50: {"panoid": "now", "older": older}), \
                mock.patch.object(tilesolve, "roma_frac50",
                                  lambda session, paths, **kw: {path: (0.038 if "old" in path
                                                                       else 0.0027)
                                                                for path in paths}):
            rows = tilesolve.stage_c([cluster], tile, None, None, log=[], errors=[])
        panoids = {pano["panoid"] for pano, _yaw in asked}
        self.assertEqual(panoids, {"now", "old"})  # the far capture is another spot
        self.assertEqual(rows[0]["panoid"], "old")
        self.assertEqual(rows[0]["capture"], "2023-8")


if __name__ == "__main__":
    unittest.main()
