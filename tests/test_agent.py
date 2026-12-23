import json
import os
import tempfile
import unittest

from geochallenge.agent.loop import (budget_final, evidence_from, parse_action, run_agent,
                                     validate_final)
from geochallenge.agent.registry import catalog_text, check_command, parse_command

from agent_helpers import ScriptedLLM


class FailingLLM:
    def complete(self, messages, tools=None):
        raise RuntimeError("backend down")


def scripted_executor(results):
    calls = []

    def execute(tokens):
        calls.append(tokens)
        return results.pop(0) if results else {"ok": True}
    return execute, calls


class TestParsing(unittest.TestCase):
    def test_parse_action_plain(self):
        action = parse_action('{"thought": "t", "command": "exif a.jpg"}')
        self.assertEqual(action["command"], "exif a.jpg")

    def test_parse_action_with_prose_and_fence(self):
        text = ('I will look closer.\n```json\n{"thought": "t", "done": true, '
                '"verdict": "LEAD"}\n```\n')
        action = parse_action(text)
        self.assertTrue(action["done"])

    def test_parse_action_none(self):
        self.assertIsNone(parse_action("no json here"))
        self.assertIsNone(parse_action('{"other": 1}'))

    def test_parse_command_quotes(self):
        self.assertEqual(parse_command('corridor a.jpg --clue "TO OUTFIELD"'),
                         ["corridor", "a.jpg", "--clue", "TO OUTFIELD"])

    def test_check_command_registry_only(self):
        tokens, error = check_command("exif a.jpg")
        self.assertIsNone(error)
        self.assertEqual(tokens[0], "exif")
        tokens, error = check_command("python -m geochallenge osm --lat 49.4 --lon 14.1")
        self.assertIsNone(error)
        self.assertEqual(tokens[:1], ["osm"])
        tokens, error = check_command("geochal exif a.jpg")
        self.assertEqual((tokens, error), (["exif", "a.jpg"], None))
        _, error = check_command("rm -rf /")
        self.assertIn("unknown command", error)
        _, error = check_command("exif a.jpg && rm a.jpg")
        self.assertIn("shell operators", error)

    def test_catalog_renders_image_and_out(self):
        text = catalog_text("q.png", "out")
        self.assertIn("exif q.png", text)
        self.assertIn("sites q.png --out out/sites", text)
        self.assertIn("[high]", text)


class TestEvidence(unittest.TestCase):
    def test_sites_margin_is_evidence(self):
        result = {"sites": [{"name": "Testfield Tower", "lat": 53.2484, "lon": -7.9195,
                             "best": 1300.0, "second": 1140.0, "margin_next": 59.9,
                             "scores": [{"score": 1300.0}, {"score": 1140.0}]}]}
        found = evidence_from("sites q.png --out out", result)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["kind"], "site_margin")
        self.assertEqual(found[0]["place"], "Testfield Tower")

    def test_sites_envelope_is_unwrapped(self):
        inner = {"sites": [{"name": "Testfield Tower", "lat": 53.2484, "lon": -7.9195,
                            "best": 1140.1, "second": 401.0, "margin_next": 58.74,
                            "scores": [{"score": 1140.1}, {"score": 401.0}]}]}
        found = evidence_from("sites q.png --out out",
                              {"result": inner, "text": "a table"})
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["place"], "Testfield Tower")

    def test_sift_backed_site_is_never_confirming(self):
        result = {"sites": [{"name": "X", "lat": 1.0, "lon": 2.0, "verified": True,
                             "verify": [{"same_place": True}, {"same_place": True}],
                             "scores": [{"score": 10.0, "backend": "sift"},
                                        {"score": 5.0, "backend": "sift"}]}]}
        kinds = [item["kind"] for item in evidence_from("sites q.png --out o", result)]
        self.assertNotIn("verify_pair", kinds)

    def test_verified_site_is_evidence(self):
        result = {"sites": [{"name": "Testfield Tower", "lat": 53.2, "lon": -7.9,
                             "best": 1140.0, "margin_next": 58.7,
                             "scores": [{"score": 1140.0}, {"score": 401.0}],
                             "verified": True,
                             "verify": [{"same_place": True}, {"same_place": True},
                                        {"same_place": False}]}]}
        kinds = [item["kind"] for item in
                 evidence_from("sites q.png --out o", result)]
        self.assertIn("verify_pair", kinds)
        self.assertIn("site_margin", kinds)

    def test_sites_without_margin_is_not_evidence(self):
        result = {"sites": [{"name": "A", "lat": 1, "lon": 2, "best": 100,
                             "margin_next": 1.1}]}
        self.assertEqual(evidence_from("sites q.png --out out", result), [])

    def test_terrain_confirmed_is_evidence(self):
        result = {"verdict": "CONFIRMED-TERRAIN",
                  "best": {"lat": 1.0, "lon": 2.0, "norm_residual": 0.02, "fov": 50.0},
                  "margin_factor": 3.0}
        found = evidence_from("terrain-locate q.png --bbox 0,0,1,1", result)
        self.assertEqual(found[0]["kind"], "terrain_confirmed")
        self.assertEqual(found[0]["lat"], 1.0)

    def test_terrain_confirmed_without_known_fov_is_not_evidence(self):
        result = {"verdict": "CONFIRMED-TERRAIN",
                  "best": {"lat": 1.0, "lon": 2.0, "norm_residual": 0.02},
                  "margin_factor": 3.0}
        self.assertEqual(evidence_from("terrain-locate q.png --bbox 0,0,1,1", result), [])

    def test_solver_found_is_evidence(self):
        result = {"top": [{"verdict": "FOUND", "lat": 5.0, "lon": 6.0,
                           "z": 9.2, "consistency": 2}]}
        found = evidence_from("solve q.png --bbox 0,0,1,1 --out o", result)
        self.assertEqual(found[0]["kind"], "solver_found")


class TestTileSolveShape(unittest.TestCase):
    """The tile solve returns verdict at the top and top as ONE dict (or None)."""

    def setUp(self):
        fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "fixtures", "tile_solve_found.json")
        with open(fixture) as handle:
            self.tile = json.load(handle)

    def test_found_tile_yields_confirming_evidence(self):
        found = evidence_from("solve q.png --bbox 0,0,1,1 --out o", self.tile)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["kind"], "solver_found")
        self.assertAlmostEqual(found[0]["lat"], self.tile["top"]["lat"])

    def test_what_a_solve_did_not_measure_is_left_out(self):
        # `locate` prints this line as the basis of its answer
        for more, told in (({"neighbour_ok": True}, "solve: FOUND frac50=0.05 neighbour_ok=True"),
                           ({"top": [{"lat": 1.0, "lon": 2.0, "z": 9.1, "verdict": "FOUND"}]},
                            "solve: FOUND z=9.1")):
            result = {"verdict": "FOUND", "top": {"lat": 1.0, "lon": 2.0, "frac50": 0.05}, **more}
            self.assertEqual(evidence_from("solve q.png --out o", result)[0]["detail"], told)

    def test_lead_tile_is_not_confirming(self):
        lead = dict(self.tile, verdict="LEAD")
        self.assertEqual(evidence_from("solve q.png --out o", lead), [])

    def test_a_solve_with_an_open_rival_places_a_lead_only(self):
        for flag, why in (("rivals_unscored", "rivals unscored"),
                          ("look_alike", "a look-alike scored too high")):
            with self.subTest(flag):
                self.places_a_lead_only(dict(self.tile, verdict="LEAD", **{flag: True}), why)

    def test_the_radius_reaches_every_look_alike_as_good_as_a_find(self):
        top = self.tile["top"]
        for score, radius in ((0.029, 6.7), (0.0035, 2.0)):  # the second would be no find
            rows = [{"lat": top["lat"] + north, "lon": top["lon"], "frac50_masked": frac50}
                    for north, frac50 in ((0.0, 0.03), (0.009, 0.0295), (0.0603, score))]
            lead = dict(self.tile, verdict="LEAD", look_alike=True, rows=rows)
            final = budget_final(evidence_from("solve q.png --out o", lead), [])
            self.assertEqual(final["location"]["uncertainty_km"], radius)

    def places_a_lead_only(self, lead, why):
        # two panoramas matched: the judge keeps the spot whatever else is on record or
        # claimed, as it did for the FOUND, but confirms nothing
        found = evidence_from("solve q.png --out o", lead)
        self.assertTrue(found[0]["detail"].startswith("solve: LEAD"))
        self.assertIn(f"a lead, not a confirmation: {why}", found[0]["detail"])
        halt = {"kind": "corridor_lead", "place": "Fortville", "lat": 1.0, "lon": 2.0}
        spot = (self.tile["top"]["lat"], self.tile["top"]["lon"])
        for claim in ({"name": "Kelmora", "lat": spot[0], "lon": spot[1]},
                      {"name": "Fortville", "lat": 1.0, "lon": 2.0}, {}):
            for verdict in ("CONFIRMED", "LEAD"):
                final = validate_final({"verdict": verdict, "location": claim}, found + [halt],
                                       [], points=[spot, (1.0, 2.0)])
                self.assertEqual((final["verdict"], final["location"]["lat"],
                                  final["location"]["lon"]), ("LEAD", *spot))
        for final in (validate_final({"verdict": "CONFIRMED"}, found, []),
                      budget_final([halt] + found, [])):
            self.assertEqual((final["verdict"], final["location"]["lat"]), ("LEAD", spot[0]))
            self.assertIn("not every look-alike spot", final["missing"])
        self.assertEqual(validate_final({"verdict": "LEAD"}, found, [])["location"]
                         ["uncertainty_km"], 2.0)

    def test_none_top_is_not_confirming(self):
        empty = dict(self.tile, verdict="NONE", top=None)
        self.assertEqual(evidence_from("solve q.png --out o", empty), [])

    def test_bad_tool_output_never_crashes_the_run(self):
        tmp = tempfile.mkdtemp()
        image = os.path.join(tmp, "q.png")
        open(image, "wb").close()
        llm = ScriptedLLM(['{"thought": "solve", "command": "solve q.png --bbox 0,0,0.1,0.1 --out o"}',
                           '{"thought": "done", "done": true, "verdict": "LEAD"}'])
        # malformed tool output (top is a string) must not crash the run
        execute, _calls = scripted_executor([{"verdict": "FOUND", "top": "garbage"}])
        final = run_agent(image, os.path.join(tmp, "out"), max_steps=3, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "LEAD")


class TestBrainToolUse(unittest.TestCase):
    def test_tools_the_brain_ran_are_kept_in_the_trace(self):
        class ToolUsingLLM(ScriptedLLM):
            def complete(self, messages, tools=None):
                return {**super().complete(messages, tools), "tools_used": ["read"]}
        tmp = tempfile.mkdtemp()
        image = os.path.join(tmp, "q.png")
        open(image, "wb").close()
        llm = ToolUsingLLM(['{"thought": "osm", "command": "exif q.png"}',
                            '{"thought": "done", "done": true, "verdict": "NONE"}'])
        execute, _calls = scripted_executor([{"image": "q.png"}])
        out = os.path.join(tmp, "out")
        run_agent(image, out, max_steps=3, llm=llm, execute=execute, prelude=())
        with open(os.path.join(out, "trace.jsonl")) as handle:
            records = [json.loads(line) for line in handle]
        marked = [r["phase"] for r in records if r.get("tools_used") == ["read"]]
        self.assertIn("thought", marked)
        self.assertIn("final", marked)


class TestBudgetFinal(unittest.TestCase):
    def test_site_margin_is_only_a_lead(self):
        from geochallenge.agent.loop import budget_final
        final = budget_final([{"kind": "site_margin", "place": "X",
                               "lat": 1.0, "lon": 2.0}], [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(final["location"]["lat"], 1.0)

    def test_solver_found_confirms(self):
        from geochallenge.agent.loop import budget_final
        final = budget_final([{"kind": "solver_found", "lat": 1.0, "lon": 2.0}], [])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_verify_pair_confirms(self):
        # verify_pair: a corridor FOUND or a verified sites row
        from geochallenge.agent.loop import budget_final
        final = budget_final([{"kind": "verify_pair", "lat": 1.0, "lon": 2.0}], [])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_verify_and_corridor_leads_stay_leads(self):
        from geochallenge.agent.loop import budget_final
        for kind in ("verify_lead", "corridor_lead"):
            final = budget_final([{"kind": kind, "place": "P", "lat": 1.0, "lon": 2.0}], [])
            self.assertEqual(final["verdict"], "LEAD", kind)
            self.assertEqual(final["location"]["lat"], 1.0)

    def test_leads_with_accepted_references_beat_a_site_margin(self):
        from geochallenge.agent.loop import budget_final
        final = budget_final([{"kind": "site_margin", "place": "M", "lat": 9.0, "lon": 9.0},
                              {"kind": "verify_lead", "place": "V", "lat": 1.0, "lon": 2.0}],
                             [])
        self.assertEqual((final["location"]["lat"], final["location"]["name"]), (1.0, "V"))

    def test_nothing_known_is_unknown(self):
        from geochallenge.agent.loop import budget_final
        final = budget_final([], [])
        self.assertEqual(final["verdict"], "NONE")

    def test_lead_coords_from_evidence_not_hypothesis(self):
        from geochallenge.agent.loop import budget_final
        final = budget_final([{"kind": "site_margin", "lat": 1.0, "lon": 2.0}],
                             [{"place": "elsewhere", "lat": 9.0, "lon": 9.0}])
        self.assertEqual(final["location"]["lat"], 1.0)


class TestValidateFinal(unittest.TestCase):
    def test_confirmed_without_evidence_is_downgraded(self):
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "Somewhere", "lat": 1.0, "lon": 2.0}},
                               [], [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("machine-checkable", final["missing"])

    def test_confirmed_with_nearby_evidence_passes(self):
        evidence = [{"kind": "solver_found", "place": "Testfield Tower",
                     "lat": 53.2484, "lon": -7.9195, "detail": "solve"}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "Testfield", "lat": 53.25,
                                             "lon": -7.92}},
                               evidence, [])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_confirmed_far_from_evidence_is_downgraded(self):
        evidence = [{"kind": "solver_found", "place": "Testfield Tower",
                     "lat": 53.2484, "lon": -7.9195, "detail": "solve"}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "Elsewhere", "lat": -22.5,
                                             "lon": -60.9}},
                               evidence, [])
        self.assertEqual(final["verdict"], "LEAD")

    def test_place_name_is_never_a_confirmation(self):
        evidence = [{"kind": "dense_margin", "place": "Testfield Tower",
                     "lat": None, "lon": None, "detail": "match"}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "Testfield Tower"}}, evidence, [])
        self.assertEqual(final["verdict"], "LEAD")

    def test_lead_ignores_claimed_coordinates(self):
        final = validate_final({"verdict": "LEAD",
                                "location": {"name": "Claimed", "lat": 9.9, "lon": 9.9}},
                               [], [])
        self.assertEqual(final["location"].get("name"), "Claimed")
        self.assertIsNone(final["location"].get("lat"))

    def test_a_claim_near_a_tool_point_keeps_that_points_coordinates(self):
        # made-up places: a typed terrain fit 0.9 km from a country city
        city, rival = (54.15, 15.51667), (49.45981, 17.46473)
        region = {"country": "Rivalia", "cell": {"lat": rival[0], "lon": rival[1]},
                  "radius_km": 300.0}
        final = validate_final({"verdict": "LEAD", "radius_km": 25,
                                "location": {"name": "North isle", "lat": 54.1507,
                                             "lon": 15.5027}},
                               [], [], region=region, points=[rival, city])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), city)
        self.assertEqual(final["location"]["uncertainty_km"], 25.0)

    def test_a_claim_far_from_every_tool_point_falls_back_to_the_region(self):
        rival = (49.45981, 17.46473)
        region = {"country": "Rivalia", "cell": {"lat": rival[0], "lon": rival[1]},
                  "radius_km": 300.0}
        final = validate_final({"verdict": "LEAD",
                                "location": {"name": "Elsewhere", "lat": 52.0, "lon": 20.0}},
                               [], [], region=region, points=[rival])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), rival)

    def test_bad_verdict_normalised(self):
        self.assertEqual(validate_final({"verdict": "maybe"}, [], [])["verdict"], "LEAD")

    def test_false_confirmed_far_from_its_evidence_is_downgraded(self):
        # a claimed CONFIRMED "central Iceland" at 60.204,13.376 while the only
        # evidence was a site at 60.4106,13.3873, ~23 km away (made-up places).
        evidence = [{"kind": "dense_margin", "place": "Example Mill", "lat": 60.4106,
                     "lon": 13.3873, "detail": "sites"}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "central Iceland",
                                             "lat": 60.2040363,
                                             "lon": 13.3761239}},
                               evidence, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIsNotNone(final["location"].get("lat"))
        self.assertIsNotNone(final["location"].get("uncertainty_km"))

    def test_final_coords_are_copied_from_the_tool_result(self):
        evidence = [{"kind": "solver_found", "place": "Testfield Tower",
                     "lat": 53.2484322, "lon": -7.9193988, "detail": "solve"}]
        final = validate_final({"verdict": "CONFIRMED",
                                "location": {"name": "Testfield Tower",
                                             "lat": 53.26, "lon": -7.94}},
                               evidence, [])
        self.assertEqual(final["verdict"], "CONFIRMED")
        self.assertEqual(final["location"]["lat"], 53.2484322)
        self.assertEqual(final["location"]["lon"], -7.9193988)

    def test_country_conflict_downgrades(self):
        evidence = [{"kind": "solver_found", "place": "Example Mill", "lat": 60.41,
                     "lon": 13.39, "detail": "solve"}]
        final = validate_final(
            {"verdict": "CONFIRMED",
             "location": {"name": "central Iceland", "lat": 60.41, "lon": 13.39}},
            evidence, [],
            reverse_geocoder=lambda lat, lon: "Testby, Sweden")
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("conflict", final["missing"])

    def test_consistent_country_stays_confirmed(self):
        evidence = [{"kind": "solver_found", "place": "Testfield Tower",
                     "lat": 53.2484, "lon": -7.9195, "detail": "solve"}]
        final = validate_final(
            {"verdict": "CONFIRMED",
             "location": {"name": "Testfield Tower", "lat": 53.2484, "lon": -7.9195}},
            evidence, [],
            reverse_geocoder=lambda lat, lon: "Testfield, County Example, Croatia")
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_conflict_fixture_confirms_nothing_without_verify_pair(self):
        fixture_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "fixtures", "false_confirmed_case.json")
        with open(fixture_path) as handle:
            fixture = json.load(handle)
        # a site margin is a lead, even when its coordinates match the claim
        final = validate_final(fixture["claim"], fixture["evidence"], [],
                               reverse_geocoder=lambda lat, lon: fixture["reverse_geocode"])
        self.assertEqual(final["verdict"], "LEAD")
        # even as a solver record, the country conflict downgrades it
        promoted = [dict(fixture["evidence"][0], kind="solver_found")]
        final = validate_final(fixture["claim"], promoted, [],
                               reverse_geocoder=lambda lat, lon: fixture["reverse_geocode"])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("conflict", final["missing"])

    def test_lead_gets_region_consensus_coordinates(self):
        region = {"country": "Paraguay", "sources": ["country", "clues"], "site": None,
                  "cell": {"lat": -22.5, "lon": -61.0}, "radius_km": 300.0,
                  "agreement": "multi-source", "table": [], "rejected": []}
        final = validate_final({"verdict": "LEAD", "location": {"name": "Somewhere"}},
                               [], [], region=region)
        self.assertEqual(final["location"]["lat"], -22.5)
        self.assertEqual(final["location"]["uncertainty_km"], 300.0)

    def test_lead_from_site_is_twentyfive_km(self):
        region = {"country": "Paraguay", "sources": ["country", "sites"],
                  "site": "Villa Ejemplo",
                  "cell": {"lat": -22.52, "lon": -60.97}, "radius_km": 25.0,
                  "agreement": "multi-source", "table": [], "rejected": []}
        final = validate_final({"verdict": "LEAD"}, [], [], region=region)
        self.assertEqual(final["location"]["name"], "Villa Ejemplo")
        self.assertEqual(final["location"]["uncertainty_km"], 25.0)

    def test_lead_from_one_ris_match_is_street_sized(self):
        ris = {"step": 1, "kind": "ris_match_lead", "place": "Example Street",
               "lat": -22.51, "lon": -60.95, "rows": [3, 4]}
        final = validate_final({"verdict": "LEAD"}, [ris], [])
        self.assertEqual((final["location"]["lat"], final["location"]["uncertainty_km"]),
                         (-22.51, 5.0))
        far = {"step": 2, "kind": "site_margin", "lat": -23.51, "lon": -60.95}
        final = validate_final({"verdict": "LEAD"}, [ris, far], [])
        self.assertGreater(final["location"]["uncertainty_km"], 100.0)  # a far rival widens it

    def test_a_passed_check_claimed_as_a_lead_keeps_its_own_radius(self):
        # a session claimed a solve FOUND as a LEAD: the answer read "+/- 25 km"
        for kind, radius in (("solver_found", 2.0), ("verify_pair", 5.0),
                             ("terrain_confirmed", 5.0)):
            record = {"step": 3, "kind": kind, "place": None, "lat": -22.5, "lon": -61.0}
            final = validate_final({"verdict": "LEAD"}, [record], [])
            self.assertEqual(final["location"]["uncertainty_km"], radius)

    def test_lead_from_one_verify_pass_is_two_km(self):
        lead = {"step": 3, "kind": "verify_lead", "place": "Example Gate",
                "lat": -22.5, "lon": -61.0}
        final = validate_final({"verdict": "LEAD"}, [lead], [])
        self.assertEqual(final["location"]["uncertainty_km"], 2.0)


class TestLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "query.png")
        open(self.image, "wb").close()
        self.out = os.path.join(self.tmp, "agent")

    def test_loop_runs_commands_and_finishes(self):
        llm = ScriptedLLM([
            '{"thought": "read exif", "command": "exif q.png", '
            '"hypotheses": [{"place": "A", "confidence": 0.5, "evidence": "e"}]}',
            '{"thought": "done", "done": true, "verdict": "LEAD", '
            '"location": {"name": "A"}, "missing": "no independent check"}'])
        execute, calls = scripted_executor([{"camera": "x"}])
        final = run_agent(self.image, self.out, max_steps=5, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(len(calls), 1)
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(final["steps"], 2)
        self.assertTrue(os.path.exists(os.path.join(self.out, "trace.jsonl")))
        entries = [json.loads(line) for line in
                   open(os.path.join(self.out, "trace.jsonl"))]
        self.assertEqual(entries[0]["phase"], "thought")
        self.assertEqual(entries[1]["phase"], "decision")
        self.assertEqual(entries[-1]["phase"], "final")

    def test_confirmed_without_evidence_is_downgraded_in_loop(self):
        llm = ScriptedLLM(['{"thought": "guess", "done": true, "verdict": "CONFIRMED", '
                           '"location": {"name": "Paris", "lat": 48.85, "lon": 2.35}}'])
        execute, _ = scripted_executor([])
        final = run_agent(self.image, self.out, max_steps=3, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "LEAD")

    def test_sites_margin_only_gives_a_lead(self):
        llm = ScriptedLLM([
            '{"thought": "candidate sites", "command": "sites q.png --out o"}',
            '{"thought": "margin", "done": true, "verdict": "CONFIRMED", '
            '"location": {"name": "Testfield Tower", "lat": 53.2484, "lon": -7.9195}}'])
        execute, calls = scripted_executor([
            {"sites": [{"name": "Testfield Tower", "lat": 53.2484, "lon": -7.9195,
                        "best": 1300.0, "second": 1140.0, "margin_next": 59.9,
                        "scores": [{"score": 1300.0}, {"score": 1140.0}]}]}])
        final = run_agent(self.image, self.out, max_steps=5, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "LEAD")

    def test_confirmed_after_solver_evidence(self):
        llm = ScriptedLLM([
            '{"thought": "sweep the bbox", "command": '
            '"solve IMAGE --bbox -22.56,-61.02,-22.46,-60.92 --out o"}',
            '{"thought": "solver found it", "done": true, "verdict": "CONFIRMED", '
            '"location": {"name": "Villa Ejemplo", "lat": -22.515, "lon": -60.969}}'])
        execute, calls = scripted_executor([
            {"top": [{"verdict": "FOUND", "lat": -22.515, "lon": -60.969,
                      "z": 10.0, "consistency": 3}]}])
        final = run_agent(self.image, self.out, max_steps=5, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "CONFIRMED")
        self.assertAlmostEqual(final["location"]["lat"], -22.515)
        self.assertEqual(len(calls), 1)

    def test_budget_exhaustion_reports_lead(self):
        replies = [f'{{"thought": "t", "command": "{command} q.png", '
                   f'"hypotheses": [{{"place": "Puerto Ejemplo", "confidence": 0.4, '
                   f'"evidence": "river port"}}]}}'
                   for command in ("exif", "ocr", "plate")]
        llm = ScriptedLLM(replies)
        execute, calls = scripted_executor([])
        final = run_agent(self.image, self.out, max_steps=2, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual(final["location"]["name"], "Puerto Ejemplo")
        self.assertIn("budget exhausted", final["thought"])
        self.assertIn("independent check", final["missing"])
        self.assertEqual(len(calls), 2)

    def test_hypotheses_capped_at_three(self):
        many = [{"place": f"P{i}", "confidence": 0.1, "evidence": "e"} for i in range(6)]
        reply = json.dumps({"thought": "t", "command": "exif q.png", "hypotheses": many})
        llm = ScriptedLLM([reply, '{"thought": "done", "done": true, "verdict": "NONE"}'])
        execute, _ = scripted_executor([])
        final = run_agent(self.image, self.out, max_steps=4, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(len(final["hypotheses"]), 3)

    def test_second_solve_blocked_without_text_clue(self):
        replies = ['{"thought": "t", "command": "solve q.png --bbox 0,0,0.1,0.1 --out a"}',
                   '{"thought": "t2", "command": "solve q.png --bbox 0,0,0.1,0.1 --out b"}',
                   '{"thought": "done", "done": true, "verdict": "NONE"}']
        execute, calls = scripted_executor([{"verdict": "NONE", "top": None}] * 2)
        run_agent(self.image, self.out, max_steps=5, llm=ScriptedLLM(replies),
                  execute=execute, prelude=())
        self.assertEqual(len(calls), 1)

    def test_second_solve_allowed_with_text_clue(self):
        replies = ['{"thought": "names", "command": "ris q.png --out o"}',
                   '{"thought": "t", "command": "solve q.png --bbox 0.95,1.95,1.05,2.05 --out a"}',
                   '{"thought": "t2", "command": "solve q.png --bbox 0.95,1.95,1.05,2.05 --out b"}',
                   '{"thought": "done", "done": true, "verdict": "NONE"}']
        execute, calls = scripted_executor([
            {"candidate_places": [{"name": "X", "lat": 1.0, "lon": 2.0}]},
            {"verdict": "NONE", "top": None}, {"verdict": "NONE", "top": None}])
        run_agent(self.image, self.out, max_steps=6, llm=ScriptedLLM(replies),
                  execute=execute, prelude=())
        self.assertEqual(len(calls), 3)

    def test_second_solve_allowed_on_a_scans_best_tiles_only(self):
        replies = ['{"thought": "rank", "command": "scan q.png --cell 1,2 --cell 5,5 --cell 9,9"}',
                   '{"thought": "t", "command": "solve q.png --bbox 19.95,19.95,20.05,20.05 --out a"}',
                   '{"thought": "t2", "command": "solve q.png --bbox 0.95,1.95,1.05,2.05 --out b"}',
                   '{"thought": "t3", "command": "solve q.png --bbox 8.95,8.95,9.05,9.05 --out c"}',
                   '{"thought": "done", "done": true, "verdict": "NONE"}']
        tiles = [{"cell": [1.0, 2.0], "bbox": "0.94,1.94,1.06,2.06", "top": 0.2},
                 {"cell": [5.0, 5.0], "bbox": "4.94,4.94,5.06,5.06", "top": 0.1},
                 {"cell": [9.0, 9.0], "bbox": "8.94,8.94,9.06,9.06", "top": 0.05}]
        execute, calls = scripted_executor([{"tiles": tiles}] + [{"verdict": "NONE", "top": None}] * 3)
        run_agent(self.image, self.out, max_steps=7, llm=ScriptedLLM(replies),
                  execute=execute, prelude=())
        self.assertEqual(len(calls), 3)  # scan, the first solve, the scan's best tile; not the third

    def test_invalid_reply_does_not_crash(self):
        llm = ScriptedLLM(["not json", '{"thought": "done", "done": true, "verdict": "NONE"}'])
        execute, _ = scripted_executor([])
        final = run_agent(self.image, self.out, max_steps=4, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(final["verdict"], "NONE")

    def test_llm_failure_twice_stops(self):
        final = run_agent(self.image, self.out, max_steps=5, llm=FailingLLM(),
                          execute=lambda tokens: {}, prelude=())
        self.assertEqual(final["verdict"], "NONE")
        self.assertIn("LLM failed", final["thought"])

    def test_repeated_command_runs_once(self):
        llm = ScriptedLLM(['{"thought": "t", "command": "exif q.png"}'] * 3)
        execute, calls = scripted_executor([{"camera": "x"}])
        final = run_agent(self.image, self.out, max_steps=3, llm=llm,
                          execute=execute, prelude=())
        self.assertEqual(len(calls), 1)
        self.assertEqual(final["verdict"], "NONE")

    def test_tool_timeout_is_not_an_oserror(self):
        from geochallenge.agent.loop import ToolTimeout
        self.assertFalse(issubclass(ToolTimeout, OSError))

    def test_tool_timeout_abandons_one_command(self):
        import time as _time
        llm = ScriptedLLM(['{"thought": "slow", "command": "exif q.png"}',
                           '{"thought": "done", "done": true, "verdict": "NONE"}'])
        final = run_agent(self.image, self.out, max_steps=4, llm=llm,
                          execute=lambda tokens: _time.sleep(2) or {"ok": True},
                          prelude=(), tool_timeout=0.2)
        self.assertEqual(final["verdict"], "NONE")
        entries = [json.loads(line) for line in
                   open(os.path.join(self.out, "trace.jsonl"))]
        self.assertIn("tool exceeded", entries[1]["result"])


class TestExecutor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "query.png")
        open(self.image, "wb").close()
        self.out = os.path.join(self.tmp, "agent")

    def test_cli_command_dispatch(self):
        from geochallenge.agent.loop import Executor
        executor = Executor()
        result = executor.run(["plate", "AB-123-CD"])
        self.assertIn("candidates", result)

    def test_placeholder_substitution_in_loop(self):
        llm = ScriptedLLM(['{"thought": "t", "command": "exif IMAGE"}',
                           '{"thought": "done", "done": true, "verdict": "NONE"}'])
        execute, calls = scripted_executor([{"ok": True}])
        run_agent(self.image, self.out, max_steps=4, llm=llm,
                  execute=execute, prelude=())
        self.assertEqual(calls[0], ["exif", self.image])


class TestRegion(unittest.TestCase):
    def test_a_retired_prior_result_gives_no_region_rows(self):
        # GeoCLIP's `prior` was retired; an older log's prior step is no region evidence
        from geochallenge.agent.region import rows_from
        logged = {"top": [{"lat": -12.5, "lon": -61.5, "country": "Paraguay", "prob": 0.02}],
                  "cumulative_mass": [["PY", 0.4]]}
        self.assertEqual(rows_from("prior q.png", logged), [])
        self.assertEqual(rows_from("prior q.png --bbox 1,2,3,4",
                                   dict(logged, bbox=[1.0, 2.0, 3.0, 4.0])), [])

    def test_rows_from_sites_uses_label_country(self):
        from geochallenge.agent.region import rows_from
        rows = rows_from("sites q.png --out o", {"sites": [
            {"name": "Testfield Tower", "best": 1140,
             "label": "Testfield Tower, County Example, Croatia",
             "lat": 53.2, "lon": -7.9}]})
        self.assertEqual(rows[0]["country"], "Croatia")
        self.assertEqual(rows[0]["site"], "Testfield Tower")

    def test_a_site_whose_references_all_scored_zero_gives_no_region_row(self):
        from geochallenge.agent.region import rows_from
        rows = rows_from("sites q.png --out o", {"sites": [
            {"name": "Motion Picture Home", "best": 0.0, "label": "Motion Picture Home, France",
             "lat": 44.8, "lon": -0.6},
            {"name": "Testfield Tower", "best": 0.4,
             "label": "Testfield Tower, County Example, Croatia", "lat": 53.2, "lon": -7.9}]})
        self.assertEqual([row["site"] for row in rows], ["Testfield Tower"])

    def test_rows_from_country_uses_city_coords(self):
        from geochallenge.agent.region import rows_from
        rows = rows_from("country q.png", {
            "countries": [{"country": "Paraguay", "prob": 0.5, "lat": -25.3, "lon": -57.6}],
            "cities": {"Paraguay": [{"city": "Villa Ejemplo", "prob": 0.6,
                                     "lat": -22.52, "lon": -60.97}]}})
        self.assertEqual(rows[0]["country"], "Paraguay")
        self.assertEqual(rows[0]["lat"], -22.52)

    def test_consensus_needs_two_sources(self):
        from geochallenge.agent.region import consensus
        rows = [{"source": "clues", "country": "Estonia", "weight": 0.6},
                {"source": "sites", "country": "Estonia", "weight": 0.3,
                 "lat": -43.6, "lon": 171.9, "site": "Example Creek"}]
        result = consensus(rows)
        self.assertEqual(result["country"], "Estonia")
        self.assertEqual(result["agreement"], "multi-source")
        self.assertEqual(result["cell"], {"lat": -43.6, "lon": 171.9})

    def test_consensus_rejects_lonely_site_country(self):
        from geochallenge.agent.region import consensus
        rows = [{"source": "country", "country": "Panama", "weight": 0.4,
                 "lat": -38.5, "lon": -63.5},
                {"source": "sites", "country": "Iceland", "weight": 0.5,
                 "lat": 68.4, "lon": 15.2, "site": "Testvik"}]
        result = consensus(rows)
        self.assertEqual(len(result["rejected"]), 1)
        self.assertEqual(result["rejected"][0]["country"], "Iceland")
        self.assertEqual(result["country"], "Panama")
        self.assertEqual(result["cell"], {"lat": -38.5, "lon": -63.5})

    def test_consensus_without_a_placed_agreement_claims_no_cell(self):
        # no country model row and no multi-source country with a point: a region-level
        # radius and no cell (only a tool-given point may become a LEAD's coordinates)
        from geochallenge.agent.region import consensus
        rows = [{"source": "sites", "country": "Iceland", "weight": 0.5,
                 "lat": 68.4, "lon": 15.2, "site": "Testvik"},
                {"source": "clues", "country": "Panama", "weight": 0.6},
                {"source": "plate", "country": "Panama", "weight": 0.8}]
        result = consensus(rows)
        self.assertEqual(result["rejected"], [])
        self.assertIsNone(result["cell"])
        self.assertIsNone(result["country"])
        self.assertEqual(result["agreement"], "none")
        self.assertEqual(result["radius_km"], 750.0)
        self.assertEqual(result["input_country"], "Panama")  # a tool input only

    def test_consensus_site_cell_matches_best_site(self):
        from geochallenge.agent.region import consensus
        rows = [{"source": "clues", "country": "Croatia", "weight": 0.6},
                {"source": "sites", "country": "Croatia", "weight": 0.5,
                 "lat": 53.2484, "lon": -7.9195, "site": "Testfield Tower", "score": 1140},
                {"source": "sites", "country": "Croatia", "weight": 0.5,
                 "lat": 52.7376, "lon": -6.4124,
                 "site": "National Heritage Office", "score": 6}]
        result = consensus(rows)
        self.assertEqual(result["site"], "Testfield Tower")
        self.assertEqual(result["cell"], {"lat": 53.2484, "lon": -7.9195})

    def test_consensus_country_model_top_keeps_its_own_cell(self):
        # another single-source country may outweigh StreetCLIP's top one in the table;
        # the region still follows StreetCLIP, with StreetCLIP's own point
        from geochallenge.agent.region import consensus
        rows = [{"source": "clues", "country": "Hungary", "weight": 0.6},
                {"source": "country", "country": "Australia", "weight": 0.41,
                 "lat": -30.5, "lon": 140.5}]
        result = consensus(rows)
        self.assertEqual(result["table"][0]["country"], "Hungary")
        self.assertEqual(result["country"], "Australia")
        self.assertEqual(result["agreement"], "country model's top country")
        self.assertEqual(result["cell"], {"lat": -30.5, "lon": 140.5})



if __name__ == "__main__":
    unittest.main()
