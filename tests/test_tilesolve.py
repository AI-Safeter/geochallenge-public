import math
import unittest

from geochallenge.clues.ranking import dedupe_rows, place_verdict
from unittest import mock

from geochallenge import tilesolve
from geochallenge.tilesolve import (adaptive_coarse, fine_pool, gated_rows, partial_error,
                                    verdict_reading)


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


class TestUnscoredRivals(unittest.TestCase):
    """The far check passes on a rival it never saw. A benchmark tile's wrong pair (0.0035 and
    0.0034, 152 km off) was a LEAD only because a rival was scored before the time ran out."""

    PLACE = {"a": (0.0, 0.02), "b": (0.0001, 0.021), "c": (0.0002, 0.02)}  # "b" is the seed
    SECOND = {name: (spot[0], 0.0021, 0.04) for name, spot in PLACE.items()}  # after a rival

    def solve(self, top=0.04, rivals=(0.02,), cut="", broken="", missing="", gap=(), dead="",
              place=None):
        """run() on made-up panoramas, {name: (latitude, stage-B score, stage-C score)}: three
        at the place, one look-alike per latitude in ``rivals``. ``cut``: the time runs out in
        stage B, or before this panorama's views are scored; ``broken``: its views fail in the
        matcher; ``missing``: they cannot be downloaded; ``gap``: one view of it cannot;
        ``dead``: the matcher is lost when it comes to this panorama."""
        spots = {**(place or {name: (*spot, top) for name, spot in self.PLACE.items()}),
                 **{f"r{k}": (lat, 0.0025, 0.0025) for k, lat in enumerate(rivals)}}
        panos = [{"panoid": name, "lat": spot[0], "lon": 0.0} for name, spot in spots.items()]

        def roma(session, paths, positions=None, errors=None, **_kwargs):
            if cut in (["stage B"] if positions else paths):
                errors.append("out of time (104/230 views scored)")
            if dead in paths and not positions:
                errors.append("roma: CUDA error: device lost (0/10 views scored)")
            return {path: spots[path][1 if positions else 2] for path in paths
                    if positions or path not in (cut, broken, dead)}

        def views(tasks, cache):
            return [{"pano": pano, "yaw": yaw, "path": pano["panoid"]} for pano, yaw in tasks
                    if pano["panoid"] != missing and (pano["panoid"], yaw) != gap]
        with mock.patch.object(tilesolve, "coverage_panos", lambda box: panos), \
                mock.patch.object(tilesolve, "fetch_headings", lambda panos, cache: []), \
                mock.patch.object(tilesolve, "rank_by_vpr", lambda groups, session, **kw: [
                    {"pano": pano, "best": (0.5, 0.0, pano["panoid"])} for pano in panos]), \
                mock.patch.object(tilesolve, "older_near", lambda cluster: []), \
                mock.patch.object(tilesolve, "fetch_views", views), \
                mock.patch.object(tilesolve, "roma_frac50", roma):
            return tilesolve.run("q.png", "0,0,1,1", None, cache=mock.Mock(downloads=0))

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
                     dict(top=0.05)):  # so strong that the run stops by itself
            result = self.solve(**case)
            self.assertEqual(result["verdict"], "FOUND", case)
            self.assertNotIn("rivals_unscored", result)
            if "cut" in case:
                self.assertIn("the FOUND stands", result["error"])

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
        clusters, low = tilesolve.seed_clusters(rows)
        self.assertTrue(low)
        self.assertEqual([row["lat"] for row in clusters], [0.0])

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
            tilesolve.stage_c([cluster], tile, None, None, log=[], errors=[],
                              max_panos=tilesolve.LOW_SEED_PANOS)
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
            tilesolve.stage_c([cluster], tile, None, None, log=[], errors=[],
                              max_panos=tilesolve.LOW_SEED_PANOS)
        panoids = {pano["panoid"] for pano, _yaw in asked}
        self.assertEqual(panoids, {f"p{i}" for i in range(tilesolve.LOW_SEED_PANOS)}
                         | {"old0", "old1", "old2"})  # old15 lies beyond the kept panoramas

    def test_a_real_seed_is_refined_alone(self):
        rows = [self._row(0.0, 0.004), self._row(0.01, 0.0006)]
        clusters, low = tilesolve.seed_clusters(rows)
        self.assertFalse(low)
        self.assertEqual([row["lat"] for row in clusters], [0.0])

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
