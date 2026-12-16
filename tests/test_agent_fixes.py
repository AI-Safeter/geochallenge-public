"""Agent-loop fixes: verify provenance, region readers, malformed finals,
tool timeouts, the solve guard and prelude step numbering (no GPU, no network)."""
import json
import os
import time
import unittest
from unittest import mock

from geochallenge.agent.loop import (RunFiles, ToolTimeout, budget_final, evidence_from,
                                     run_agent, time_limit, validate_final)
from geochallenge.agent.region import canon_country, consensus, rows_from

from agent_helpers import QueryCase, ScriptedLLM, command, done, trace


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


class AgentCase(QueryCase):
    def run_script(self, replies, results, **kwargs):
        results = list(results)
        calls = []

        def execute(tokens):
            calls.append(tokens)
            result = results.pop(0) if results else {"ok": True}
            return result(tokens) if callable(result) else result
        kwargs.setdefault("prelude", ())
        final = run_agent(self.image, self.out, max_steps=kwargs.pop("max_steps", 8),
                          llm=ScriptedLLM(replies), execute=execute, **kwargs)
        return final, calls


SAME = {"same_place": True, "frac50": 0.2, "band": "strong"}


class TestVerifyProvenance(AgentCase):
    """Finding 1: a verify record confirms only against a recorded reference."""

    def verify_final(self, ref, setup=(), setup_results=(), claim=(50.0, 10.0)):
        replies = [command(text) for text in setup]
        replies += [command(f"verify IMAGE {ref} --ref-lat {claim[0]} --ref-lon {claim[1]}"),
                    done("CONFIRMED", {"name": "X", "lat": claim[0], "lon": claim[1]})]
        result = dict(SAME, reference={"lat": claim[0], "lon": claim[1]})
        return self.run_script(replies, list(setup_results) + [result])

    def kinds(self, final):
        return [record["kind"] for record in final["evidence"]]

    def test_query_against_itself_never_confirms(self):
        final, _ = self.verify_final("IMAGE")
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(self.kinds(final), ["verify_unconfirmed"])
        self.assertIn("query photo itself", final["evidence"][0]["detail"])
        self.assertIsNone(final["location"].get("lat"))  # typed coords never leak
        self.assertEqual(budget_final(final["evidence"], [])["verdict"], "NONE")

    def test_crop_of_the_query_never_confirms(self):
        crop = os.path.join(self.out, "crop_sign.jpg")
        made = lambda tokens: {"output": write(crop, b"crop bytes")}  # noqa: E731
        final, _ = self.verify_final(
            "OUT/crop_sign.jpg",
            setup=["crop IMAGE --box 0,0,9,9 --scale 2 --output OUT/crop_sign.jpg"],
            setup_results=[made])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(self.kinds(final), ["verify_unconfirmed"])
        self.assertIn("crop", final["evidence"][0]["detail"])

    def test_unrecorded_file_under_out_never_confirms(self):
        write(os.path.join(self.out, "other.jpg"), b"something else")
        final, _ = self.verify_final("OUT/other.jpg")
        self.assertEqual(self.kinds(final), ["verify_unconfirmed"])
        self.assertIn("under OUT", final["evidence"][0]["detail"])

    def test_byte_identical_copy_never_confirms(self):
        copy = write(os.path.join(self.tmp, "copy.jpg"), b"query photo bytes")
        final, _ = self.verify_final(copy)
        self.assertEqual(self.kinds(final), ["verify_unconfirmed"])
        self.assertIn("query photo itself", final["evidence"][0]["detail"])

    def test_unrecorded_reference_is_reported_but_never_confirms(self):
        ref = write(os.path.join(self.tmp, "elsewhere", "ref.jpg"), b"reference bytes")
        final, _ = self.verify_final(ref)
        self.assertEqual(final["verdict"], "LEAD")
        record = final["evidence"][0]
        self.assertEqual(record["kind"], "verify_unconfirmed")
        self.assertIsNone(record["lat"])
        self.assertIn("not on record", record["detail"])

    def sites_result(self):
        ref_a = write(os.path.join(self.out, "sites", "sites", "A", "00.jpg"), b"photo of A")
        ref_b = write(os.path.join(self.out, "sites", "sites", "B", "00.jpg"), b"photo of B")
        return {"sites": [
            {"name": "Site A", "lat": 53.2484, "lon": -7.9195, "photos": [ref_a],
             "photo_items": [{"title": "File:A.jpg"}], "best": 3.0,
             "scores": [{"image": ref_a, "score": 3.0}]},
            {"name": "Site B", "lat": 50.0, "lon": 10.0, "photos": [ref_b],
             "best": 2.0, "scores": [{"image": ref_b, "score": 2.0}]}]}

    def test_coordinates_come_from_the_reference_record(self):
        # REF is a photo of site A but the brain types site B's coordinates
        final, _ = self.verify_final("OUT/sites/sites/A/00.jpg", setup=["sites IMAGE --out OUT/sites"],
                                     setup_results=[self.sites_result()], claim=(50.0, 10.0))
        self.assertEqual(final["verdict"], "LEAD")  # B is not confirmed
        record = [item for item in final["evidence"] if item["kind"] == "verify_lead"][0]
        self.assertEqual((record["lat"], record["lon"], record["place"]),
                         (53.2484, -7.9195, "Site A"))
        self.assertEqual(final["location"]["lat"], 53.2484)  # the LEAD uses the record

    def test_recorded_reference_is_a_lead_at_its_site_never_a_confirmation(self):
        # owner decision (from a development photo): one verify pass checks one reference and no rival
        final, _ = self.verify_final("OUT/sites/sites/A/00.jpg", setup=["sites IMAGE --out OUT/sites"],
                                     setup_results=[self.sites_result()],
                                     claim=(53.2484, -7.9195))
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(self.kinds(final), ["verify_lead"])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]),
                         (53.2484, -7.9195))  # the recorded coordinates
        self.assertIn("one reference", final["missing"])
        self.assertIn("rivals unscored", final["missing"])
        budget = budget_final(final["evidence"], [])
        self.assertEqual(budget["verdict"], "LEAD")
        self.assertEqual(budget["location"]["lat"], 53.2484)

    def test_query_must_be_the_run_photo(self):
        files = RunFiles(self.image, self.out)
        files.observe(["sites"], self.sites_result())
        a = os.path.join(self.out, "sites", "sites", "A", "00.jpg")
        b = os.path.join(self.out, "sites", "sites", "B", "00.jpg")
        found = evidence_from(f"verify {a} {b}", SAME, files=files)
        self.assertEqual(found[0]["kind"], "verify_unconfirmed")
        self.assertIn("QUERY is not", found[0]["detail"])

    def test_photo_item_coordinates_win_over_the_site(self):
        files = RunFiles(self.image, self.out)
        ref = write(os.path.join(self.out, "sites", "sites", "C", "01.jpg"), b"photo of C")
        files.observe(["sites"], {"result": {"sites": [
            {"name": "C", "lat": 1.0, "lon": 2.0, "photos": [ref],
             "photo_items": [{"title": "a"}, {"title": "b", "lat": 1.01, "lon": 2.02}]}]}})
        record, problem = files.reference(self.image, ref)
        self.assertIsNone(problem)
        self.assertEqual((record["lat"], record["lon"]), (1.01, 2.02))

    def test_verify_without_a_file_record_is_not_confirming(self):
        found = evidence_from("verify q.jpg r.jpg --ref-lat 1 --ref-lon 2",
                              dict(SAME, reference={"lat": 1.0, "lon": 2.0}))
        self.assertEqual(found[0]["kind"], "verify_unconfirmed")
        self.assertIsNone(found[0]["lat"])


BZUCIVA = (49.4189436, 14.3671574)
PARTIAL_ERROR = ("9 sites were never fully checked (time budget or Commons errors): rivals "
                 "were not all scored, so Bzučivá zastávka is a LEAD, not FOUND")


class TestConfirmRule(AgentCase):
    """Owner decision (from a development photo): CONFIRMED needs >= 2 accepted references of one site AND no
    unscored rival. A lone verify pass and a partial corridor LEAD are leads."""

    def corridor_result(self, verdict="LEAD", partial=True, accepted=3):
        refs = [write(os.path.join(self.out, "corridor", "refs", f"007_{n}.jpg"),
                      f"bzuciva {n}".encode()) for n in range(4)]
        checks = [{"ref": ref, "title": f"File:P{n}.jpg", "lat": BZUCIVA[0], "lon": BZUCIVA[1],
                   "coord_source": "osm_site", "frac50": 0.007 if n < accepted else 0.0,
                   "same_place": n < accepted} for n, ref in enumerate(refs)]
        site = {"site": "Bzučivá zastávka", "lat": BZUCIVA[0], "lon": BZUCIVA[1],
                "osm": "node/700601", "accepted": accepted, "verified": 4,
                "references": [check for check in checks if check["same_place"]]}
        result = {"verdict": verdict, "site_source": "line", "on_line_sites": 34,
                  "found": site if verdict == "FOUND" else None,
                  "candidate": site if verdict == "LEAD" else None, "rivals": [],
                  "rows": [{"site": site["site"], "lat": BZUCIVA[0], "lon": BZUCIVA[1],
                            "accepted": accepted, "verified": 4, "checks": checks}],
                  "table": "site  km refs vpr frac50 vf lat,lon\nBzučivá zastávka 8.8 6 0.27 "
                           f"0.0171 {accepted}/4 49.41894,14.36716"}
        if partial:
            result.update(unlisted_sites=9, partial=True, error=PARTIAL_ERROR)
        return result, refs

    CORRIDOR = 'corridor IMAGE --clue Hafšov --clue "Žďumbál nad Kvákavou" --country CZ'

    def claim(self):
        return done("CONFIRMED", {"name": "Bzučivá zastávka", "lat": BZUCIVA[0],
                                  "lon": BZUCIVA[1]})

    def test_partial_corridor_plus_one_verify_is_a_lead(self):
        corridor, refs = self.corridor_result()
        verify = f"verify IMAGE {refs[0]} --ref-lat {BZUCIVA[0]} --ref-lon {BZUCIVA[1]}"
        final, calls = self.run_script(
            [command(f"{self.CORRIDOR} --out OUT/corridor"), command(verify), self.claim()],
            [corridor, dict(SAME, reference={"lat": BZUCIVA[0], "lon": BZUCIVA[1]})])
        self.assertEqual(len(calls), 2)
        self.assertEqual(final["verdict"], "LEAD")
        kinds = [record["kind"] for record in final["evidence"]]
        self.assertEqual(kinds, ["corridor_lead", "verify_lead"])
        self.assertTrue(final["evidence"][0]["partial"])
        self.assertEqual(final["evidence"][0]["unlisted"], 9)
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), BZUCIVA)
        self.assertIn("partial (9 sites unlisted): rerun it with a new --out", final["missing"])
        self.assertIn("verify pass at Bzučivá zastávka", final["missing"])
        self.assertEqual(budget_final(final["evidence"], [])["verdict"], "LEAD")

    def test_two_verify_passes_on_one_site_are_still_a_lead(self):
        corridor, refs = self.corridor_result()
        files = RunFiles(self.image, self.out)
        files.observe(["corridor"], corridor)
        evidence = []
        for ref in refs[:2]:
            evidence += evidence_from(f"verify {self.image} {ref}", SAME, files=files)
        self.assertEqual([record["kind"] for record in evidence], ["verify_lead"] * 2)
        claim = {"verdict": "CONFIRMED",
                 "location": {"name": "Bzučivá zastávka", "lat": BZUCIVA[0], "lon": BZUCIVA[1]}}
        self.assertEqual(validate_final(claim, evidence, [])["verdict"], "LEAD")
        self.assertEqual(budget_final(evidence, [])["verdict"], "LEAD")

    def test_corridor_found_confirms(self):
        corridor, _refs = self.corridor_result(verdict="FOUND", partial=False)
        final, _ = self.run_script([command(f"{self.CORRIDOR} --out OUT/corridor"),
                                    self.claim()], [corridor])
        self.assertEqual(final["verdict"], "CONFIRMED")
        self.assertEqual([record["kind"] for record in final["evidence"]], ["verify_pair"])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), BZUCIVA)
        self.assertEqual(budget_final(final["evidence"], [])["verdict"], "CONFIRMED")

    def test_corridor_found_with_unscored_rivals_never_confirms(self):
        corridor, _refs = self.corridor_result(verdict="FOUND", partial=False)
        for extra in ({"unlisted_sites": 2}, {"partial": True}):
            kinds = [record["kind"] for record in evidence_from(
                "corridor q.jpg --clue X --out o", dict(corridor, **extra))]
            self.assertNotIn("verify_pair", kinds, extra)

    def test_corridor_partial_lead_is_not_confirming(self):
        corridor, _refs = self.corridor_result()
        llm = ScriptedLLM([command(f"{self.CORRIDOR} --out OUT/corridor"), self.claim()])
        final = run_agent(self.image, self.out, max_steps=4, llm=llm, prelude=(),
                          execute=lambda tokens: corridor)
        self.assertEqual(final["verdict"], "LEAD")
        record = final["evidence"][0]
        self.assertEqual((record["kind"], record["partial"]), ("corridor_lead", True))
        self.assertIn("PARTIAL", record["detail"])
        self.assertIn("new --out", record["detail"])
        self.assertNotIn("no rival", record["detail"])
        # the next prompt tells the brain how to rerun, with the fresh --out filled in
        prompt = llm.prompts[1][1]["content"]
        self.assertIn("WARNING: corridor result is PARTIAL", prompt)
        self.assertIn("--out " + os.path.join(self.out, "corridor2"), prompt)
        # and the result summary shows the partial verdict before the table
        last = prompt.split("FULL RESULT OF THE LAST COMMAND (truncated):\n")[1]
        self.assertTrue(last.startswith('{"verdict": "LEAD", "partial": true'), last[:80])

    def test_partial_corridor_rerun_with_a_new_out_is_not_blocked(self):
        corridor, _refs = self.corridor_result()
        found, _refs = self.corridor_result(verdict="FOUND", partial=False)
        final, calls = self.run_script(
            [command(f"{self.CORRIDOR} --out OUT/corridor"),
             command(f"{self.CORRIDOR} --out OUT/corridor2"), self.claim()],
            [corridor, found])
        self.assertEqual([call[-1] for call in calls],
                         [os.path.join(self.out, "corridor"), os.path.join(self.out, "corridor2")])
        self.assertNotIn("repeat", [entry["phase"] for entry in trace(self.out)])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_the_identical_corridor_command_is_still_blocked(self):
        corridor, _refs = self.corridor_result()
        literal = (f'corridor {self.image} --clue Hafšov --clue "Žďumbál nad Kvákavou" '
                   f'--country CZ --out {self.out}/corridor')
        for first, again in ((literal, literal),
                             (f"{self.CORRIDOR} --out OUT/corridor", literal),
                             (f"{self.CORRIDOR} --out OUT/corridor",
                              f"{self.CORRIDOR} --out OUT/corridor")):
            llm = ScriptedLLM([command(first), command(again), done("LEAD")])
            calls = []
            run_agent(self.image, self.out, max_steps=4, llm=llm, prelude=(),
                      execute=lambda tokens: calls.append(tokens) or corridor)
            self.assertEqual(len(calls), 1, again)
            self.assertIn("repeat", [entry["phase"] for entry in trace(self.out)])
            prompt = llm.prompts[2][1]["content"]  # the way out
            self.assertIn("already ran", prompt)
            self.assertIn("To retry a partial corridor give it a new --out", prompt)
            self.assertIn("corridor2", prompt)

    def test_sites_verified_row_still_confirms(self):
        ref = write(os.path.join(self.out, "sites", "sites", "A", "00.jpg"), b"photo of A")
        sites = {"sites": [{"name": "Site A", "lat": 53.2484, "lon": -7.9195,
                            "photos": [ref], "best": 30.0, "verified": True,
                            "scores": [{"image": ref, "score": 30.0}, {"score": 20.0}],
                            "verify": [{"same_place": True}, {"same_place": True},
                                       {"same_place": False}]}]}
        final, _ = self.run_script(
            [command("sites IMAGE --out OUT/sites"),
             done("CONFIRMED", {"name": "Site A", "lat": 53.2484, "lon": -7.9195})], [sites])
        self.assertEqual(final["verdict"], "CONFIRMED")
        self.assertIn("verify_pair", [record["kind"] for record in final["evidence"]])

    def test_rerun_command_gets_a_fresh_out(self):
        from geochallenge.agent.loop import _rerun_command
        self.assertEqual(_rerun_command("corridor q.jpg --clue X --out o/corridor"),
                         "corridor q.jpg --clue X --out o/corridor2")
        self.assertEqual(_rerun_command("corridor q.jpg --out o/corridor2/"),
                         "corridor q.jpg --out o/corridor3")
        self.assertEqual(_rerun_command("corridor q.jpg --out=o/c"), "corridor q.jpg --out=o/c2")
        self.assertEqual(_rerun_command("corridor q.jpg --clue 'Zdumbal n K'"),
                         "corridor q.jpg --clue 'Zdumbal n K' --out OUT/corridor2")


class TestRegionShapes(AgentCase):
    """Finding 2: region fusion reads the real country/prior/sites outputs."""

    COUNTRY = {"count": 1, "top": {"/x/query.jpg": [
        {"country": "Czechia", "prob": 0.4, "lat": 50.08, "lon": 12.43},
        {"country": "Austria", "prob": 0.2, "lat": 48.21, "lon": 14.37}]}}
    PRIOR = {"top": [{"lat": 49.6, "lon": 13.9, "prob": 0.01},
                     {"lat": 48.9, "lon": 14.6, "prob": 0.008}],
             "cumulative_mass": [["CZ", 0.3], ["AT", 0.1]]}
    SITE = {"name": "Chrochtalná", "lat": 49.46, "lon": 14.77, "best": 40.0, "support": 2,
            "label": "Chrochtalná, okres Fiktivní, Kraj Smyšlený, Oblast Vymyšlená, Česko"}

    def test_country_reads_top_by_image(self):
        rows = rows_from("country q.jpg", self.COUNTRY)
        self.assertEqual([row["country"] for row in rows], ["Czechia", "Austria"])
        self.assertEqual(rows[0]["lat"], 50.08)

    def test_gallery_prior_gets_countries(self):
        rows = rows_from("prior q.jpg", self.PRIOR)
        self.assertEqual(rows[0]["country"], "Czechia")  # nearest-city country of the cell
        self.assertEqual(rows[0]["lat"], 49.6)
        self.assertIn({"source": "prior", "country": "Austria", "weight": 0.1}, rows)

    def test_canon_country_maps_codes_and_local_names(self):
        for name, english in (("CZ", "Czechia"), ("Česko", "Czechia"),
                              ("Deutschland", "Germany"), ("Türkiye", "Turkey"),
                              ("Korea, Republic of", "South Korea"),
                              ("Schweiz/Suisse/Svizzera/Svizra", "Switzerland")):
            self.assertEqual(canon_country(name), english, name)

    def test_local_site_label_fuses_and_gives_a_cell(self):
        rows = (rows_from("country q.jpg", self.COUNTRY) + rows_from("prior q.jpg", self.PRIOR)
                + rows_from("sites q.jpg --out o", {"sites": [self.SITE]}))
        region = consensus(rows)
        self.assertEqual(region["rejected"], [])
        self.assertEqual(region["country"], "Czechia")
        self.assertEqual(region["cell"], {"lat": 49.6, "lon": 13.9})

    def test_sites_kept_when_no_region_list_exists(self):
        region = consensus(rows_from("sites q.jpg --out o", {"sites": [self.SITE]}))
        self.assertEqual(region["rejected"], [])
        self.assertEqual(region["table"][0]["country"], "Czechia")

    def test_lead_prefers_evidence_over_the_region_cell(self):
        region = {"country": "Czechia", "cell": {"lat": 49.6, "lon": 13.9}, "radius_km": 300.0}
        evidence = [{"kind": "site_margin", "place": "Chrochtalná", "lat": 49.46, "lon": 14.77}]
        final = validate_final({"verdict": "LEAD", "location": {"name": "Chrochtalná"}},
                               evidence, [], region=region)
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), (49.46, 14.77))

    def test_site_margin_with_local_label_survives_in_the_loop(self):
        site = dict(self.SITE, margin_next=8.0, scores=[{"score": 40.0}, {"score": 30.0}])
        final, _ = self.run_script(
            [command("country IMAGE"), command("sites IMAGE --out OUT/sites"),
             done("LEAD", "Chrochtalná")],
            [self.COUNTRY, {"sites": [site]}])
        margins = [item for item in final["evidence"] if item["kind"] == "site_margin"]
        self.assertEqual(margins[0]["country"], "Czechia")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), (49.46, 14.77))


class TestMalformedFinal(AgentCase):
    """Finding 3: a malformed final answer never crashes the run."""

    def test_odd_locations_still_write_the_report(self):
        for location in ("Zdumbal", [49.5, 13.9], {"name": "Zdumbal", "lat": "49.56", "lon": "x"},
                         7):
            final, _ = self.run_script([done("CONFIRMED", location)], [])
            self.assertEqual(final["verdict"], "LEAD", location)
            self.assertTrue(os.path.exists(os.path.join(self.out, "final.json")))
            self.assertTrue(os.path.exists(os.path.join(self.out, "REPORT.md")))

    def test_string_coordinates_are_coerced(self):
        evidence = [{"kind": "solver_found", "place": "P", "lat": 53.2484, "lon": -7.9195}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "P", "lat": "53.2484", "lon": "-7.9195"}},
                               evidence, [])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_validator_crash_falls_back_to_budget_final(self):
        with mock.patch("geochallenge.agent.loop.validate_final",
                        side_effect=RuntimeError("boom")):
            final, _ = self.run_script([done("CONFIRMED", {"name": "X"})], [])
        self.assertEqual(final["verdict"], "NONE")
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertIn("malformed final answer", json.load(handle)["thought"])
        self.assertIn("final_error", [entry["phase"] for entry in trace(self.out)])

    def test_non_list_hypotheses_do_not_crash(self):
        reply = json.dumps({"thought": "t", "hypotheses": 3, "done": True, "verdict": "LEAD"})
        final, _ = self.run_script([reply], [])
        self.assertEqual(final["verdict"], "LEAD")


class TestToolTimeouts(AgentCase):
    """Finding 5: timeouts cannot be swallowed and respect the wall clock."""

    def test_tool_timeout_is_not_an_exception(self):
        self.assertTrue(issubclass(ToolTimeout, BaseException))
        self.assertFalse(issubclass(ToolTimeout, Exception))

    def test_except_exception_cannot_swallow_it(self):
        def swallowing(_tokens):
            try:
                time.sleep(2)
            except Exception:  # what util/providers/sites do
                return {"swallowed": True}
            return {"ok": True}
        self.run_script([command("exif IMAGE"), done("NONE")], [swallowing], tool_timeout=0.2)
        decision = [entry for entry in trace(self.out) if entry["phase"] == "decision"][0]
        self.assertIn("tool exceeded", decision["result"])

    def test_timer_refires_after_a_swallow(self):
        began = time.time()
        with self.assertRaises(ToolTimeout):
            with time_limit(0.2, repeat=0.1):
                try:
                    time.sleep(2)
                except BaseException:  # a bare `except:` swallows the first one
                    pass
                time.sleep(2)
        self.assertLess(time.time() - began, 1.5)

    def test_tool_limit_is_clamped_to_the_budget(self):
        llm_replies = [done("NONE")]
        began = time.time()
        final, calls = self.run_script(llm_replies, [lambda tokens: time.sleep(3) or {}],
                                       prelude=("exif", "country"), max_seconds=0.3,
                                       tool_timeout=100)
        self.assertLess(time.time() - began, 2.0)
        self.assertEqual(len(calls), 1)  # the budget is checked between prelude tools
        phases = [entry["phase"] for entry in trace(self.out)]
        self.assertIn("prelude_skipped", phases)
        self.assertIn("wall-clock", final["thought"])


class TestSolveGuard(AgentCase):
    """Finding 8: one small tile per solve; a second needs a nearby text clue."""

    def solve_calls(self, boxes, results=()):
        replies = [command(f"solve IMAGE --bbox {box} --out OUT/s{index}")
                   if box else command(f"solve IMAGE --out OUT/s{index}")
                   for index, box in enumerate(boxes)]
        _final, calls = self.run_script(replies + [done("NONE")],
                                        list(results) or [{"verdict": "NONE"}] * 3)
        return [call for call in calls if call[0] == "solve"]

    def test_oversized_inverted_and_missing_boxes_are_blocked(self):
        for box in ("0,0,1,1", "0.1,0,0,0.1", "0,0.1,0.1,0", None, "1,2,3"):
            self.assertEqual(self.solve_calls([box]), [], box)
        blocked = [entry for entry in trace(self.out) if entry["phase"] == "solve_blocked"]
        self.assertTrue(blocked)

    def test_error_names_the_tile_limit(self):
        self.solve_calls(["0,0,1,1"])
        blocked = [entry for entry in trace(self.out) if entry["phase"] == "solve_blocked"]
        self.assertIn("0.12", blocked[0]["result"])

    def test_exact_tile_size_is_allowed(self):
        self.assertEqual(len(self.solve_calls(["49.50,13.90,49.62,14.02"])), 1)

    def test_blocked_solve_does_not_spend_the_budget(self):
        self.assertEqual(len(self.solve_calls(["0,0,1,1", "0,0,0.1,0.1"])), 1)

    def test_second_solve_needs_a_clue_near_its_box(self):
        clue = {"candidate_places": [{"name": "X", "lat": 1.0, "lon": 2.0}]}
        replies = [command("ris IMAGE --out OUT/ris"),
                   command("solve IMAGE --bbox 0.95,1.95,1.05,2.05 --out OUT/a"),
                   command("solve IMAGE --bbox 10,10,10.1,10.1 --out OUT/b"),
                   command("solve IMAGE --bbox 1.1,2.0,1.2,2.1 --out OUT/c"),
                   done("NONE")]
        _final, calls = self.run_script(replies, [clue] + [{"verdict": "NONE"}] * 3)
        boxes = [call[call.index("--bbox") + 1] for call in calls if call[0] == "solve"]
        # (10,10) is ~1000 km from the clue; (1.1..1.2, 2.0..2.1) is ~11 km from it
        self.assertEqual(boxes, ["0.95,1.95,1.05,2.05", "1.1,2.0,1.2,2.1"])


class TestNits(AgentCase):
    """Finding 11: absolute image path for the prior child; prelude step numbers."""

    def test_prior_child_gets_an_absolute_image_path(self):
        from geochallenge.agent.loop import Executor
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)
        real_exists = os.path.exists
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"], seen["cwd"] = argv, kwargs.get("cwd")
            return mock.Mock(stdout='{"top": []}', stderr="")
        with mock.patch("os.path.exists", side_effect=lambda path: path.endswith(
                os.path.join("venv_geo", "bin", "python")) or real_exists(path)), \
                mock.patch("subprocess.run", side_effect=fake_run):
            Executor()._prior(["prior", "query.jpg", "--top", "5"])
        self.assertEqual(seen["argv"][3:], ["prior", self.image, "--top", "5"])

    def test_unregistered_prelude_tool_costs_no_step(self):
        final, calls = self.run_script([done("NONE")], [{"camera": "x"}],
                                       prelude=("palette", "exif"))
        self.assertEqual(len(calls), 1)
        prelude = [entry for entry in trace(self.out) if entry["phase"] == "prelude"]
        self.assertEqual(prelude[0]["step"], 0)
        self.assertEqual(final["steps"], 2)


if __name__ == "__main__":
    unittest.main()
