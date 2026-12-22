"""The CONFIRMED rule end to end: >= 2 accepted references of one site AND no unscored
rival, from a run on the query photo, uncontested by another confirmation or a later
corridor AMBIGUOUS. Plus the rerun guidance, summary headline, repeat check and markers
around it. Places and coordinates are made up; no GPU, no network."""
import argparse
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from geochallenge import corridor as corridor_mod
from geochallenge import sites as sites_mod
from geochallenge.agent.loop import (RunFiles, _name_conflicts, _rerun_command, budget_final,
                                     evidence_from, run_agent, summarize, validate_final)

from geochallenge.util import haversine_km
from agent_helpers import QueryCase, ScriptedLLM, command, done

HALT = (47.6012, 9.8123)      # "Lindenau Halt", a made-up stop
FAR = (47.9100, 9.4000)       # ~45 km away
NEAR = (47.6030, 9.8150)      # ~280 m away
ACCENTED = "Žabkov zastávka"  # made-up Czech-looking name
ADDRESS = "Žabkov, okres Fiktivní, Kraj Smyšlený, Česko"


def warnings(prompt):
    return [line for line in prompt.splitlines() if line.startswith("WARNING")]


def corridor_result(verdict="FOUND", partial=False, unlisted=None, accepted=3, site="Lindenau Halt",
                    point=HALT, rivals=(), rows=None):
    record = {"site": site, "lat": point[0], "lon": point[1], "osm": "node/1",
              "accepted": accepted, "verified": 4,
              "references": [{"ref": f"r{n}.jpg", "same_place": True} for n in range(accepted)]}
    result = {"verdict": verdict, "found": record if verdict == "FOUND" else None,
              "candidate": record if verdict == "LEAD" else None, "rivals": list(rivals),
              "rows": rows or [], "table": "site km refs vpr frac50 vf lat,lon\n..."}
    if partial:
        result.update(unlisted_sites=9, partial=True,
                      error="9 sites were never fully checked (time budget or Commons errors)")
    elif unlisted:
        result.update(unlisted_sites=unlisted,
                      incomplete=f"{unlisted} sites were never fully checked")
    return result


AMBIGUOUS = corridor_result("AMBIGUOUS", rivals=[{"site": "Other Halt", "accepted": 2,
                                                  "best_frac50": 0.01, "lat": FAR[0],
                                                  "lon": FAR[1]}])


class AgentCase(QueryCase):
    def run_script(self, replies, results, max_steps=10):
        results, calls = list(results), []

        def execute(tokens):
            calls.append(tokens)
            return results.pop(0) if results else {"ok": True}
        llm = ScriptedLLM(replies, user_only=True)
        final = run_agent(self.image, self.out, max_steps=max_steps, llm=llm,
                          execute=execute, prelude=())
        return final, calls, llm

    def claim(self, point=HALT, name="Lindenau Halt"):
        return done("CONFIRMED", {"name": name, "lat": point[0], "lon": point[1]})


class TestQueryImageOnly(AgentCase):
    """Finding 1: confirming records only from a run on the query photo."""

    def other_file(self, data=b"a downloaded reference photo"):
        path = os.path.join(self.tmp, "refs", "ref.jpg")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)
        return path

    def test_corridor_found_on_another_image_never_confirms(self):
        ref = self.other_file()
        final, calls, _llm = self.run_script(
            [command(f"corridor {ref} --clue Lindenau --out OUT/c2"), self.claim()],
            [corridor_result()])
        self.assertEqual(calls[0][1], ref)
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual([record["kind"] for record in final["evidence"]], ["not_query_image"])
        self.assertIn("not the run's query photo", final["evidence"][0]["detail"])

    def test_corridor_found_on_the_query_confirms(self):
        final, _calls, _llm = self.run_script(
            [command("corridor IMAGE --clue Lindenau --out OUT/corridor"), self.claim()],
            [corridor_result()])
        self.assertEqual(final["verdict"], "CONFIRMED")

    def test_sites_solve_terrain_on_another_image_give_a_note(self):
        files = RunFiles(self.image, self.out)
        ref = self.other_file()
        sites = {"sites": [{"name": "W", "lat": 50.0, "lon": 10.0, "verified": True,
                            "scores": [{"image": "x", "score": 9}],
                            "verify": [{"same_place": True}] * 2}]}
        solve = {"verdict": "FOUND", "top": {"lat": 1.05, "lon": 2.05}}
        terrain = {"verdict": "CONFIRMED-TERRAIN", "best": {"lat": 1.0, "lon": 2.0, "fov": 60}}
        for template, result, kind in (("sites {} --out o/s2", sites, "verify_pair"),
                                       ("solve {} --bbox 1,2,1.1,2.1 --out o", solve,
                                        "solver_found"),
                                       ("terrain-locate {} --bbox 1,2,1.1,2.1", terrain,
                                        "terrain_confirmed")):
            other = evidence_from(template.format(ref), result, files=files)
            self.assertEqual([record["kind"] for record in other], ["not_query_image"], kind)
            self.assertIsNone(other[0]["lat"])
            query = evidence_from(template.format(self.image), result, files=files)
            self.assertEqual([record["kind"] for record in query], [kind])

    def test_byte_identical_copy_of_the_query_counts_as_the_query(self):
        copy = self.other_file(b"query photo bytes")
        found = evidence_from(f"corridor {copy} --clue Lindenau --out o", corridor_result(),
                              files=RunFiles(self.image, self.out))
        self.assertEqual([record["kind"] for record in found], ["verify_pair"])


def failing_verify(query, image, session=None, **_kw):
    if image.startswith("win"):
        return {"same_place": True, "score": 0.01, "frac50": 0.01, "band": "same",
                "reasons": []}
    # what verify_pair returns when the matcher backend fails (clues/verify.py)
    return {"same_place": False, "score": 0.0, "frac50": 0.0, "frac90": 0.0, "band": "noise",
            "reasons": ["backend error: worker stopped"]}


def noise_verify(query, image, session=None, **_kw):
    if image.startswith("win"):
        return failing_verify(query, image)
    return {"same_place": False, "score": 0.0, "frac50": 0.0002, "band": "noise",
            "reasons": ["low confident-certainty fraction"]}


class TestSitesRivalErrors(unittest.TestCase):
    """Finding 2: a rival whose check failed is unscored, never a rival at noise level."""

    def sites(self, rivals=3):
        sites = [{"name": "Win", "lat": 50.0, "lon": 10.0,
                  "scores": [{"image": f"win{n}", "score": 9} for n in range(3)]}]
        sites += [{"name": f"Rival{n}", "lat": 51.0 + n, "lon": 11.0,
                   "scores": [{"image": f"r{n}", "score": 5}]} for n in range(rivals)]
        return sites

    def test_matcher_error_on_a_rival_blocks_verified(self):
        sites = self.sites()
        with mock.patch("geochallenge.clues.verify.verify_pair", failing_verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertEqual(sites[0]["verified_refs"], 3)
        self.assertFalse(sites[0]["verified"])
        self.assertEqual(len(sites[0]["rival_errors"]), 3)
        self.assertIn("matcher failed", sites[0]["rival_errors"][0])
        self.assertNotIn("verify_pair", [record["kind"] for record in evidence_from(
            "sites q.jpg --out o", {"sites": sites})])
        table = sites_mod.format_table(sites)
        self.assertNotIn("*", table)
        self.assertIn("3 rival check(s) failed", table)

    def test_photo_fetch_failure_blocks_verified(self):
        sites = self.sites(rivals=1)
        sites.append({"name": "NoPhotos", "lat": 52.0, "lon": 12.0, "photos": [],
                      "photo_error": "commons: HTTP 503"})
        with mock.patch("geochallenge.clues.verify.verify_pair", noise_verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertFalse(sites[0]["verified"])
        self.assertEqual(sites[0]["rival_errors"],
                         ["NoPhotos: photo fetch failed (commons: HTTP 503)"])

    def test_scored_noise_rivals_still_verify(self):
        sites = self.sites()
        with mock.patch("geochallenge.clues.verify.verify_pair", noise_verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertTrue(sites[0]["verified"])
        self.assertNotIn("rival_errors", sites[0])
        self.assertIn("*", sites_mod.format_table(sites))

    def test_a_rival_refused_for_its_bus_still_blocks_the_marker(self):
        def verify(query, image, session=None, **_kw):
            if image.startswith("win"):
                return failing_verify(query, image)
            return {"same_place": False, "frac50": 0.02, "band": "vehicle",
                    "reasons": ["97% of the points lie on a vehicle"]}
        sites = self.sites()
        with mock.patch("geochallenge.clues.verify.verify_pair", verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertFalse(sites[0]["verified"])
        self.assertNotIn("rival_errors", sites[0])  # it was scored

    def test_verify_failed_tells_errors_from_non_matches(self):
        from geochallenge.clues.verify import verify_failed
        self.assertTrue(verify_failed(failing_verify("q", "r")))
        self.assertTrue(verify_failed({"same_place": False, "reasons": ["unreadable file"]}))
        for reason in ("low confident-certainty fraction", "diffuse match: foliage"):
            self.assertFalse(verify_failed({"same_place": False, "reasons": [reason]}))
        self.assertFalse(verify_failed({"same_place": False, "band": "vehicle",
                                        "reasons": ["97% of the points lie on a vehicle"]}))
        self.assertFalse(verify_failed({"same_place": True, "reasons": ["segment error"]}))
        self.assertFalse(verify_failed({"same_place": False}))


class TestConflictingConfirmations(AgentCase):
    """Finding 3: confirmations that disagree, or that a later corridor contradicts,
    confirm nothing."""

    def records(self, second):
        return [{"kind": "verify_pair", "place": "Lindenau Halt", "lat": HALT[0],
                 "lon": HALT[1], "detail": "corridor"},
                {"kind": "solver_found", "place": None, "lat": second[0], "lon": second[1],
                 "detail": "solve"}]

    def test_two_far_apart_confirmations_do_not_confirm(self):
        evidence = self.records(FAR)
        claim = {"verdict": "CONFIRMED",
                 "location": {"name": "Lindenau Halt", "lat": HALT[0], "lon": HALT[1]}}
        final = validate_final(claim, evidence, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("conflicting confirmations", final["missing"])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), HALT)
        budget = budget_final(evidence, [])
        self.assertEqual(budget["verdict"], "LEAD")
        self.assertIn("conflicting confirmations", budget["missing"])

    def test_confirmations_of_one_place_still_confirm(self):
        evidence = self.records(NEAR)
        claim = {"verdict": "CONFIRMED",
                 "location": {"name": "Lindenau Halt", "lat": HALT[0], "lon": HALT[1]}}
        self.assertEqual(validate_final(claim, evidence, [])["verdict"], "CONFIRMED")
        self.assertEqual(budget_final(evidence, [])["verdict"], "CONFIRMED")

    def test_later_ambiguous_of_the_same_search_retracts_the_found(self):
        final, _calls, _llm = self.run_script(
            [command("corridor IMAGE --clue Lindenau --out OUT/c1"),
             command("corridor IMAGE --clue Lindenau --out OUT/c2"), self.claim()],
            [corridor_result(), AMBIGUOUS])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual([record["kind"] for record in final["evidence"]],
                         ["verify_pair", "corridor_ambiguous"])
        self.assertIn("retracted", final["missing"])
        self.assertIn("corridor AMBIGUOUS", final["missing"])
        self.assertIn("same search", final["missing"])
        self.assertEqual(budget_final(final["evidence"], [])["verdict"], "LEAD")

    def test_later_ambiguous_covering_the_site_retracts_the_found(self):
        covering = dict(AMBIGUOUS, rows=[{"site": "Lindenau Halt", "lat": HALT[0],
                                          "lon": HALT[1], "accepted": 1, "verified": 4}])
        final, _calls, _llm = self.run_script(
            [command("corridor IMAGE --clue Lindenau --out OUT/c1"),
             command("corridor IMAGE --clue Elsewhere --out OUT/c2"), self.claim()],
            [corridor_result(), covering])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("checked that site", final["missing"])

    def test_unrelated_ambiguous_leaves_the_found_alone(self):
        final, _calls, _llm = self.run_script(
            [command("corridor IMAGE --clue Lindenau --out OUT/c1"),
             command("corridor IMAGE --clue Elsewhere --out OUT/c2"), self.claim()],
            [corridor_result(), AMBIGUOUS])
        self.assertEqual(final["verdict"], "CONFIRMED")


class TestNameAndLocationMatch(unittest.TestCase):
    """Finding 4: genuine confirmations are not downgraded by accents or a missing point,
    and a claim that misses the confirmation says what did not match."""

    EVIDENCE = [{"kind": "verify_pair", "place": ACCENTED, "lat": HALT[0], "lon": HALT[1],
                 "source": "corridor", "detail": "corridor FOUND"}]

    def test_ascii_transliteration_matches_the_accented_address(self):
        for name in (ACCENTED, "Zabkov zastavka", "ZABKOV halt"):
            claim = {"verdict": "CONFIRMED",
                     "location": {"name": name, "lat": HALT[0], "lon": HALT[1]}}
            final = validate_final(claim, self.EVIDENCE, [],
                                   reverse_geocoder=lambda lat, lon: ADDRESS)
            self.assertEqual(final["verdict"], "CONFIRMED", name)

    def test_name_conflicts_folds_both_sides(self):
        self.assertFalse(_name_conflicts("Zabkov", ADDRESS))
        self.assertFalse(_name_conflicts("Žabkov", "Zabkov, Cesko"))
        self.assertTrue(_name_conflicts("central Ruritania", ADDRESS))
        # a word in another script than the address cannot be compared: no conflict
        self.assertFalse(_name_conflicts("Жабков", ADDRESS))

    def test_claim_without_coordinates_gets_the_record(self):
        for location in (ACCENTED, {"name": "Zabkov zastavka"}, {}, {"name": "Hofen zastávka"}):
            final = validate_final({"verdict": "CONFIRMED", "location": location},
                                   self.EVIDENCE, [])
            self.assertEqual(final["verdict"], "CONFIRMED", location)
            self.assertEqual((final["location"]["lat"], final["location"]["lon"]), HALT)
            # the claim only picked the record: the answer carries the record's name
            self.assertEqual(final["location"]["name"], ACCENTED, location)

    def test_far_claim_says_what_did_not_match(self):
        claim = {"verdict": "CONFIRMED",
                 "location": {"name": "Somewhere", "lat": HALT[0] + 0.06, "lon": HALT[1]}}
        final = validate_final(claim, self.EVIDENCE, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertNotIn("without a machine-checkable check", final["missing"])
        self.assertIn("6.7 km from the confirming record", final["missing"])
        self.assertEqual(final["location"]["name"], ACCENTED)
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), HALT)

    def test_other_name_without_coordinates_says_so(self):
        final = validate_final({"verdict": "CONFIRMED", "location": {"name": "Ruritania"}},
                               self.EVIDENCE, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("does not match the confirming record", final["missing"])
        self.assertNotIn("without a machine-checkable check", final["missing"])


class TestRerunGuidance(AgentCase):
    """Finding 5: one rerun of a partial corridor, then LEAD; the latest result speaks."""

    CMD = "corridor IMAGE --clue Lindenau --out OUT/corridor"
    RERUN = "corridor IMAGE --clue Lindenau --out OUT/corridor2"

    def test_still_partial_after_a_rerun_never_offers_a_third_run(self):
        final, calls, llm = self.run_script(
            [command(self.CMD), command(self.RERUN), done("CONFIRMED", {"name": "Lindenau Halt"})],
            [corridor_result("LEAD", partial=True), corridor_result("LEAD", partial=True)])
        self.assertEqual(len(calls), 2)
        first, second = warnings(llm.prompts[1]), warnings(llm.prompts[2])
        self.assertIn(os.path.join(self.out, "corridor2"), first[0])
        self.assertIn("still PARTIAL after a rerun", second[0])
        self.assertIn("9 sites stayed unlisted", second[0])
        self.assertNotIn("corridor3", second[0])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("still partial after a rerun (9 sites stayed unlisted)", final["missing"])
        self.assertNotIn("rerun it with a new --out", final["missing"])
        budget = budget_final(final["evidence"], [])["missing"]
        self.assertIn("still partial after a rerun", budget)
        self.assertNotIn("rerun it with a new --out", budget)

    def test_repeating_the_partial_rerun_gets_no_third_run_hint(self):
        _final, calls, llm = self.run_script(
            [command(self.CMD), command(self.RERUN), command(self.RERUN), done("LEAD")],
            [corridor_result("LEAD", partial=True), corridor_result("LEAD", partial=True)])
        self.assertEqual(len(calls), 2)
        warning = warnings(llm.prompts[3])[0]
        self.assertIn("no third run", warning)
        self.assertNotIn("corridor3", warning)

    def test_repeating_the_first_command_after_the_rerun_gets_no_rerun_hint(self):
        for rerun, expected in ((corridor_result("LEAD", partial=True), "no third run"),
                                (corridor_result("LEAD", accepted=1), None)):
            _final, calls, llm = self.run_script(
                [command(self.CMD), command(self.RERUN), command(self.CMD), done("LEAD")],
                [corridor_result("LEAD", partial=True), rerun])
            self.assertEqual(len(calls), 2)
            warning = warnings(llm.prompts[3])[0]
            self.assertNotIn("new --out", warning)
            self.assertNotIn("corridor2", warning.split("already ran")[1])
            if expected:
                self.assertIn(expected, warning)

    def test_a_complete_rerun_replaces_the_partial_gap(self):
        for rerun, expected in ((AMBIGUOUS, "corridor AMBIGUOUS"),
                                (corridor_result("LEAD", accepted=1),
                                 "too few accepted references")):
            final, _calls, _llm = self.run_script(
                [command(self.CMD), command(self.RERUN),
                 done("CONFIRMED", {"name": "Lindenau Halt"})],
                [corridor_result("LEAD", partial=True), rerun])
            self.assertEqual(final["verdict"], "LEAD")
            self.assertIn(expected, final["missing"])
            self.assertNotIn("is partial", final["missing"])
            self.assertNotIn("rerun it", budget_final(final["evidence"], [])["missing"])

    def test_repeated_complete_corridor_gets_no_partial_hint(self):
        _final, calls, llm = self.run_script(
            [command(self.CMD), command(self.CMD), done("LEAD")],
            [corridor_result("NONE")])
        self.assertEqual(len(calls), 1)
        warning = warnings(llm.prompts[2])[0]
        self.assertIn("already ran", warning)
        self.assertNotIn("partial", warning)

    def test_lead_with_unlisted_sites_says_rivals_unscored(self):
        final, _calls, _llm = self.run_script(
            [command(self.CMD), self.claim()],
            [corridor_result("LEAD", accepted=1, unlisted=9)])
        detail = final["evidence"][0]["detail"]
        self.assertNotIn("no rival passed", detail)
        self.assertIn("rivals unscored (9 sites unlisted)", detail)
        self.assertIn("rivals unscored (9 sites unlisted)", final["missing"])


class TestSummaryHeadline(unittest.TestCase):
    """Finding 6: winner, rivals and area errors survive the 3000-character cut."""

    def test_decision_fields_come_before_long_lists(self):
        walk = {"towns": ["Lindenau", "Hofen"], "halts": 34,
                "lines": [f"line {n} - a long relation name with many stops" for n in range(12)],
                "seeds": [{"town": "Lindenau", "stations": ["Lindenau"]}] * 4}
        result = {"verdict": "AMBIGUOUS", "clue": ["Lindenau", "Hofen"],
                  "resolved": [{"clue": "Lindenau", "name": "Lindenau", "lat": 1.0}] * 6,
                  "site_source": "line", "line_walk": [walk] * 4, "on_line_sites": 34,
                  "area_errors": ["Lindenau - Hofen: overpass reply cut short: timeout"],
                  "found": None, "candidate": None,
                  "rivals": [{"site": "Other Halt", "accepted": 1, "best_frac50": 0.004,
                              "lat": FAR[0], "lon": FAR[1]}],
                  "unlisted_sites": 3,
                  "rows": [{"site": f"Halt {n}", "checks": [{"ref": "x" * 80}] * 4}
                           for n in range(8)],
                  "table": "site km refs vpr frac50 vf lat,lon\n" + "Halt row\n" * 12}
        text = summarize(result, 3000)
        table = text.index("site km refs")
        for key in ("verdict", "unlisted_sites", "area_errors", "found", "candidate", "rivals"):
            self.assertIn(f'"{key}"', text[:table], key)
        self.assertIn("Other Halt", text[:table])
        self.assertTrue(text.startswith('{"verdict": "AMBIGUOUS"'))

    def test_winner_is_compact(self):
        result = corridor_result()
        head = summarize(result, 3000).split("\n", 1)[0]
        found = json.loads(head)["found"]
        self.assertEqual(sorted(found), ["accepted", "lat", "lon", "site", "verified"])


class TestRepeatCheck(AgentCase):
    """Finding 7: executed and blocked commands are compared in one normalised form."""

    def test_fifth_placeholder_repeat_is_blocked(self):
        cmd = "corridor IMAGE --clue Lindenau --out OUT/corridor"
        _final, calls, _llm = self.run_script([command(cmd)] * 6 + [done("LEAD")],
                                              [corridor_result("NONE")])
        self.assertEqual(len(calls), 1)

    def test_out_spellings_are_one_command(self):
        for again in ("corridor IMAGE --clue Lindenau --out OUT/corridor/",
                      "corridor IMAGE --clue Lindenau --out=OUT/corridor",
                      f"corridor {self.image} --clue Lindenau --out {self.out}/./corridor"):
            _final, calls, _llm = self.run_script(
                [command("corridor IMAGE --clue Lindenau --out OUT/corridor"), command(again),
                 done("LEAD")], [corridor_result("NONE")] * 2)
            self.assertEqual(len(calls), 1, again)


class TestRerunCommand(AgentCase):
    """Finding 8: only the last --out component changes, on the filled command."""

    def test_rerun_paths(self):
        out = "/runs/photo3/agent"
        for value, expected in (("/x/runs/photo3", "/x/runs/photo3_2"),
                                ("/x/runs/photo3_2", "/x/runs/photo3_3"),
                                ("o/corridor", "o/corridor2"),
                                ("o/corridor2/", "o/corridor3"),
                                ("OUT", "OUT/corridor2"),
                                (out, out + "/corridor2"),
                                (out + "/", out + "/corridor2"),
                                ("OUT/c9", "OUT/c9_2"),
                                ("my dir/corridor/", "my dir/corridor2")):
            rerun = _rerun_command(f"corridor q.jpg --clue A --out '{value}'", out)
            self.assertTrue(rerun.endswith(f"--out '{expected}'")
                            or rerun.endswith(f"--out {expected}"), (value, rerun))
        self.assertEqual(_rerun_command("corridor q.jpg --out=o/c", out),
                         "corridor q.jpg --out=o/c2")
        self.assertEqual(_rerun_command("corridor q.jpg --clue A", out),
                         f"corridor q.jpg --clue A --out {out}/corridor2")

    def test_repeat_hint_uses_the_filled_command(self):
        _final, _calls, llm = self.run_script(
            [command("corridor IMAGE --clue Lindenau --out OUT"),
             command("corridor IMAGE --clue Lindenau --out OUT"), done("LEAD")],
            [corridor_result("LEAD", partial=True)])
        warning = warnings(llm.prompts[2])[0]
        self.assertIn(f"--out {os.path.join(self.out, 'corridor2')}", warning)
        self.assertNotIn("OUT2", warning)


class TestMarkers(unittest.TestCase):
    """Finding 9: `*` marks only a verified sites row; corridor's vf has no marker."""

    def test_corridor_table_has_no_star(self):
        rows = [{"site": "Lindenau Halt", "km_from_anchor": 8.8, "refs": 6, "best_vpr": 0.27,
                 "best_frac50": 0.0171, "accepted": 3, "verified": 4,
                 "lat": HALT[0], "lon": HALT[1]}]
        table = corridor_mod._table(rows)
        self.assertIn("3/4", table)
        self.assertNotIn("*", table)

    def test_texts_agree(self):
        from geochallenge.agent.loop import RULES
        from geochallenge.agent.registry import REGISTRY
        corridor_text = next(tool for tool in REGISTRY if tool.name == "corridor").purpose
        self.assertNotIn("*", corridor_text)
        self.assertIn("sites row marked *", RULES)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "AGENTS.md"), encoding="utf-8") as handle:
            agents = handle.read()
        self.assertNotIn("`*` only marks", agents)
        self.assertIn("accepted/verified (no marker)", agents)


class TestCliExample(unittest.TestCase):
    """Finding 10: the --clue help quotes a made-up sign."""

    def test_clue_help_is_made_up(self):
        from geochallenge.cli import build_parser
        parser = build_parser()
        sub = next(action for action in parser._actions
                   if isinstance(action, argparse._SubParsersAction))
        clue = next(action for action in sub.choices["corridor"]._actions
                    if action.dest == "clue")
        self.assertIn("Lindau", clue.help)
        # the documented example is the only sign it quotes: none from a development photo
        self.assertEqual(re.findall(r"'([^']*)'", clue.help), ["To Lindau Hbf"])


# ---------------------------------------------------------------- re-review (11 findings)

def north(point, km):
    """A point ``km`` north of ``point`` (1 degree of latitude ~ 111.2 km)."""
    return (round(point[0] + km / 111.2, 6), point[1])


VILLAGE = north(HALT, 1.5)       # a sites row's village point, 1.5 km from the halt node
CAMERA = north(HALT, 1.8)        # a solve camera point near the same halt
NEIGHBOUR = north(HALT, 8.0)     # another stop 8 km up the line
HOMONYM = north(HALT, 300.0)     # a namesake 300 km away
CMD_FOUND = "corridor IMAGE --clue Lindenau --country DE --out OUT/c1"


def sites_star(point, name="Lindenau"):
    """A sites row marked * (>= 2 accepted, every checked rival at noise), as a record."""
    return {"kind": "verify_pair", "place": name, "lat": point[0], "lon": point[1],
            "detail": "sites: verify_pair accepted 3/3 references"}


def solve_found(point):
    return {"kind": "solver_found", "place": None, "lat": point[0], "lon": point[1],
            "detail": "solve: FOUND"}


def terrain_found(point):
    return {"kind": "terrain_confirmed", "place": None, "lat": point[0], "lon": point[1],
            "detail": "terrain-locate: CONFIRMED-TERRAIN"}


def row(point, site="Row", accepted=0, verified=4, frac=0.0):
    return {"site": site, "lat": point[0], "lon": point[1], "accepted": accepted,
            "verified": verified, "best_frac50": frac}


def rival(point, site="Other Halt", accepted=2, frac=0.01):
    return {"site": site, "accepted": accepted, "best_frac50": frac,
            "lat": point[0], "lon": point[1]}


def ambiguous(rivals, rows=()):
    return corridor_result("AMBIGUOUS", rivals=list(rivals), rows=list(rows))


def records(cmd, result):
    return [dict(item, step=None) for item in evidence_from(cmd, result)]


def found_records(point=HALT, cmd=CMD_FOUND):
    return records(cmd, corridor_result(point=point))


def verdicts(evidence, claim_point=HALT, name="Lindenau Halt"):
    """(validate_final verdict, budget_final verdict, validate_final missing)."""
    claim = {"verdict": "CONFIRMED",
             "location": {"name": name, "lat": claim_point[0], "lon": claim_point[1]}}
    final = validate_final(claim, evidence, [])
    return final["verdict"], budget_final(evidence, [])["verdict"], final["missing"] or ""


class TestSamePlaceTolerance(unittest.TestCase):
    """Re-review 1: two confirmations of one place 1-2 km apart are not a conflict."""

    def test_sites_village_and_corridor_halt_agree(self):
        evidence = [sites_star(VILLAGE)] + found_records()
        self.assertEqual(verdicts(evidence)[:2], ("CONFIRMED", "CONFIRMED"))

    def test_sites_landmark_and_solve_camera_point_agree(self):
        for solve in (solve_found(CAMERA), {**solve_found(CAMERA), "rivals_unscored": True}):
            evidence = [sites_star(HALT, "Lindenau Halt"), solve]
            self.assertEqual(verdicts(evidence)[:2], ("CONFIRMED", "CONFIRMED"))
            self.assertEqual(verdicts(evidence[::-1])[:2], ("CONFIRMED", "CONFIRMED"))

    def test_genuine_conflicts_still_lead(self):
        for second in (sites_star(HOMONYM), sites_star(NEIGHBOUR, "Hofen Halt"),
                       solve_found(NEIGHBOUR),
                       {**solve_found(NEIGHBOUR), "rivals_unscored": True}):
            evidence = found_records() + [second]
            verdict, budget, missing = verdicts(evidence)
            self.assertEqual((verdict, budget), ("LEAD", "LEAD"), second)
            self.assertIn("conflicting confirmations", missing)
            self.assertEqual("solve LEAD" in missing, "rivals_unscored" in second)
            # the radius reaches the other place, though a lead beside the answer agrees
            beside = {"kind": "verify_lead", "place": "x", "lat": HALT[0], "lon": HALT[1]}
            apart = haversine_km(*HALT, second["lat"], second["lon"])
            for final in (validate_final({"verdict": "LEAD", "location": {
                    "name": "x", "lat": HALT[0], "lon": HALT[1]}}, evidence + [beside], []),
                    budget_final(evidence + [beside], [])):
                self.assertAlmostEqual(final["location"]["uncertainty_km"], apart, delta=0.06)

    def test_a_claim_beside_a_held_solve_is_answered_at_the_right_record(self):
        def answers(solve, claim, others=()):
            others = found_records() + list(others)
            for evidence in ([solve] + others, others + [solve]):
                location = validate_final({"verdict": "CONFIRMED", "location": claim},
                                          evidence, [])["location"]
                yield location["name"], (location["lat"], location["lon"])
        # it contradicts the corridor and the claim names it: its point
        held = {**solve_found(NEIGHBOUR), "rivals_unscored": True}
        claim = {"name": "Kelmora", "lat": NEIGHBOUR[0], "lon": NEIGHBOUR[1]}
        self.assertEqual(set(answers(held, claim)), {("Kelmora", NEIGHBOUR)})
        # the same, with a confirmed place 3 km from the claim
        self.assertEqual(set(answers(held, claim, [sites_star(north(HALT, 11.0), "Hofen Halt")])),
                         {("Kelmora", NEIGHBOUR)})
        # it agrees with the corridor and the claim, 6 km off, fits neither: the confirmed place
        held = {**solve_found(CAMERA), "rivals_unscored": True}
        off = north(HALT, 6.0)
        self.assertEqual(set(answers(held, {"name": "Kelmora", "lat": off[0], "lon": off[1]})),
                         {("Lindenau Halt", HALT)})

    def test_budget_final_picks_one_record_whatever_the_order(self):
        evidence = [sites_star(VILLAGE)] + found_records()
        first = budget_final(evidence, [])["location"]
        self.assertEqual(budget_final(evidence[::-1], [])["location"], first)


class TestSearchScopedRetraction(AgentCase):
    """Re-review 2: a shared --clue retracts only when the whole search matches."""

    def test_ambiguous_of_another_search_on_the_same_clue_leaves_the_found(self):
        far_rows = [row(FAR, "Other Halt", accepted=2)]
        for other in ("corridor IMAGE --clue Lindenau --country AT --out OUT/c2",
                      "corridor IMAGE --clue Lindenau --country DE --kind highway=bus_stop "
                      "--out OUT/c2",
                      "corridor IMAGE --clue Lindenau --clue Hofen --country DE --out OUT/c2"):
            final, _calls, _llm = self.run_script(
                [command(CMD_FOUND), command(other), self.claim()],
                [corridor_result(), ambiguous([rival(FAR)], far_rows)])
            self.assertEqual(final["verdict"], "CONFIRMED", other)
            self.assertEqual(budget_final(final["evidence"], [])["verdict"], "CONFIRMED")

    def test_ambiguous_of_the_same_search_retracts_in_either_order(self):
        same = CMD_FOUND.replace("OUT/c1", "OUT/c2")
        amb = records(same, ambiguous([rival(FAR)]))
        for evidence in (found_records() + amb, amb + found_records()):
            verdict, budget, missing = verdicts(evidence)
            self.assertEqual((verdict, budget), ("LEAD", "LEAD"))
            self.assertIn("same search", missing)


class TestOrderIndependentRetraction(unittest.TestCase):
    """Re-review 3: retraction does not depend on ledger order, and a pass at the
    confirmed site supports it; an independent solve/terrain match breaks the tie."""

    OTHER = "corridor IMAGE --clue Elsewhere --country DE --out OUT/c2"

    def both_orders(self, confirmation, amb_result):
        amb = records(self.OTHER, amb_result)
        return verdicts(confirmation + amb), verdicts(amb + confirmation)

    def test_ambiguous_before_the_sites_star_retracts_it_too(self):
        amb = ambiguous([rival(FAR)], [row(HALT, "Lindenau Halt", accepted=2), row(FAR)])
        later, earlier = self.both_orders([sites_star(HALT, "Lindenau Halt")], amb)
        self.assertEqual(later[:2], ("LEAD", "LEAD"))
        self.assertEqual(earlier[:2], ("LEAD", "LEAD"))

    def test_a_pass_at_a_solve_or_terrain_point_breaks_the_tie(self):
        # the passing site at the confirmed point is listed as a rival (the AMBIGUOUS winner
        # is far away) or is the winner itself (a row with accepted references)
        for amb in (ambiguous([rival(HALT, "Lindenau Halt", accepted=1), rival(FAR)],
                              [row(FAR, "Other Halt", accepted=2)]),
                    ambiguous([rival(FAR)], [row(HALT, "Lindenau Halt", accepted=2)])):
            for confirmation in (solve_found(HALT), terrain_found(NEAR)):
                for result in self.both_orders([confirmation], amb):
                    self.assertEqual(result[:2], ("CONFIRMED", "CONFIRMED"),
                                     (confirmation, result))

    def test_passes_only_near_the_record_do_not_retract(self):
        # look-alikes 3 km away are the same place within the CONFIRMED tolerance
        amb = ambiguous([rival(north(HALT, 3.0))], [row(HALT, "Lindenau Halt", accepted=2)])
        for confirmation in ([sites_star(HALT, "Lindenau Halt")], found_records(),
                             [solve_found(HALT)]):
            for result in self.both_orders(confirmation, amb):
                self.assertEqual(result[:2], ("CONFIRMED", "CONFIRMED"), confirmation)

    def test_a_verify_pair_confirmation_does_not_break_the_tie(self):
        # corridor FOUND and sites * rest on the same matcher the look-alikes fooled
        amb = ambiguous([rival(FAR)], [row(HALT, "Lindenau Halt", accepted=2)])
        for confirmation in ([sites_star(HALT, "Lindenau Halt")], found_records()):
            for result in self.both_orders(confirmation, amb):
                self.assertEqual(result[:2], ("LEAD", "LEAD"), confirmation)

    def test_solve_at_a_site_the_corridor_checked_at_noise_is_retracted(self):
        # the corridor scored that very site (no accepted reference) and look-alikes
        # passed 45 km away: the solve's point is contested, not confirmed
        amb = ambiguous([rival(FAR)], [row(HALT, "Lindenau Halt", accepted=0), row(FAR)])
        for result in self.both_orders([solve_found(HALT)], amb):
            self.assertEqual(result[:2], ("LEAD", "LEAD"))
            self.assertIn("checked that site", result[2])
        final = validate_final({"verdict": "LEAD"}, [solve_found(HALT)] + records(
            self.OTHER, amb), [])
        self.assertGreaterEqual(final["location"]["uncertainty_km"], 25.0)

    def test_every_order_gives_the_same_verdict(self):
        import itertools
        amb = records(self.OTHER, ambiguous([rival(HALT, "Lindenau Halt", accepted=1),
                                             rival(FAR)], [row(FAR, accepted=2)]))
        pool = [solve_found(HALT), sites_star(VILLAGE)] + amb
        seen = {verdicts(list(order))[:2] for order in itertools.permutations(pool)}
        self.assertEqual(len(seen), 1, seen)


class TestCoveredRows(unittest.TestCase):
    """Re-review 4: only rows the corridor verified count as checked; NONE and AMBIGUOUS
    follow one rule (a pass away from the record is needed to retract)."""

    OTHER = "corridor IMAGE --clue Elsewhere --country DE --out OUT/c2"

    def test_an_unverified_row_is_not_a_checked_site(self):
        amb = records(self.OTHER, ambiguous([rival(FAR)], [row(HALT, verified=0), row(FAR)]))
        for evidence in (found_records() + amb, amb + found_records()):
            self.assertEqual(verdicts(evidence)[:2], ("CONFIRMED", "CONFIRMED"))
        self.assertEqual(amb[0]["covered"], [[FAR[0], FAR[1]]])

    def test_none_that_verified_the_site_at_noise_leaves_it(self):
        none = records(self.OTHER, corridor_result("NONE", rows=[row(HALT), row(FAR)]))
        self.assertEqual([record["kind"] for record in none], ["corridor_none"])
        self.assertEqual(verdicts(found_records() + none)[:2], ("CONFIRMED", "CONFIRMED"))

    def test_ambiguous_that_verified_the_site_at_noise_retracts(self):
        amb = records(self.OTHER, ambiguous([rival(FAR)], [row(HALT), row(FAR)]))
        verdict, budget, missing = verdicts(found_records() + amb)
        self.assertEqual((verdict, budget), ("LEAD", "LEAD"))
        self.assertIn("checked that site", missing)


class TestCorridorInfrastructureFailure(AgentCase):
    """Re-review 5: a corridor run that failed is a note, never a NONE that supersedes."""

    CMD = "corridor IMAGE --clue Lindenau --out OUT/corridor"
    RERUN = "corridor IMAGE --clue Lindenau --out OUT/corridor2"
    FAILURES = ({"verdict": "NONE", "anchor": "Lindenau", "error": "overpass: HTTP 504"},
                {"verdict": "NONE", "clue": ["Lindenau"],
                 "error": "no town name matches the sign text ['Lindenau']"},
                {"error": "tool exceeded 1200s"})

    def test_failed_run_is_a_corridor_error_note(self):
        for failure in self.FAILURES:
            found = evidence_from(self.CMD, failure)
            self.assertEqual([record["kind"] for record in found], ["corridor_error"], failure)
            self.assertIsNone(found[0]["lat"])
            self.assertNotIn("no site had an accepted reference", found[0]["detail"])
            self.assertIn(failure["error"], found[0]["detail"])

    def test_failed_rerun_keeps_the_partial_lead_text(self):
        for failure in self.FAILURES:
            final, calls, llm = self.run_script(
                [command(self.CMD), command(self.RERUN), command(self.CMD),
                 done("CONFIRMED", {"name": "Lindenau Halt"})],
                [corridor_result("LEAD", partial=True), failure])
            self.assertEqual(len(calls), 2)
            self.assertEqual(final["verdict"], "LEAD")
            for missing in (final["missing"], budget_final(final["evidence"], [])["missing"]):
                self.assertIn("still partial after a rerun (9 sites stayed unlisted)", missing)
                self.assertNotIn("corridor NONE", missing)
                self.assertNotIn("rerun it with a new --out", missing)
            # the nudge after the failed rerun and the blocked repeat agree: no third run
            nudge, repeat = warnings(llm.prompts[2])[0], warnings(llm.prompts[3])[0]
            for text in (nudge, repeat):
                self.assertIn("no third run", text, failure)
                self.assertNotIn("corridor3", text)
            self.assertNotIn("new --out", repeat)

    def test_a_failed_first_run_is_no_rerun(self):
        final, _calls, _llm = self.run_script(
            [command(self.CMD), done("CONFIRMED", {"name": "Lindenau Halt"})],
            [self.FAILURES[0]])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual([record["kind"] for record in final["evidence"]], ["corridor_error"])
        self.assertIn("corridor run failed (overpass: HTTP 504)", final["missing"])
        self.assertNotIn("still partial", final["missing"])
        self.assertNotIn("corridor NONE", final["missing"])


class TestCommonsErrors(unittest.TestCase):
    """Re-review 6: a rival with no photos (API error reply, failed downloads, nothing
    found) is unscored, never a rival at noise level."""

    def test_thumbs_helpers_raise_on_api_errors(self):
        from geochallenge.providers import commons
        for code in ("ratelimited", "cirrussearch-too-busy-error"):
            reply = {"error": {"code": code, "info": "slow down"}}
            with mock.patch.object(commons, "query", return_value=reply):
                with self.assertRaisesRegex(RuntimeError, code):
                    commons.geosearch_thumbs(1.0, 2.0)
                with self.assertRaisesRegex(RuntimeError, code):
                    commons.search_thumbs("Lindenau")

    def test_api_error_reaches_photo_error(self):
        from geochallenge.providers import commons
        site = {"name": "Rival", "lat": 1.0, "lon": 2.0}
        reply = {"error": {"code": "ratelimited"}}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(commons, "query", return_value=reply), \
                mock.patch.object(sites_mod, "rank_sites", return_value=([site], {})), \
                mock.patch.object(sites_mod, "rank_candidates", return_value=[site]), \
                mock.patch.object(sites_mod, "_geocode_queries", return_value=([], 0)):
            page = os.path.join(tmp, "page.html")  # a saved page: no upload, no network
            with open(page, "w") as handle:
                handle.write("<html></html>")
            sites_mod.sites("q.jpg", out=tmp, page=page, verify=False)
        self.assertEqual(site["photos"], [])
        self.assertIn("ratelimited", site["photo_error"])

    def test_site_photos_flags_downloads_that_all_failed(self):
        items = [{"title": f"File:{n}.jpg", "url": f"https://x/{n}.jpg"} for n in range(3)]
        site = {"name": "Rival", "lat": 1.0, "lon": 2.0}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sites_mod.commons, "geosearch_thumbs", return_value=items), \
                mock.patch.object(sites_mod, "_download",
                                  side_effect=RuntimeError("HTTP 429")):
            self.assertEqual(sites_mod.site_photos(site, tmp), [])
        self.assertIn("3", site["photo_error"])
        self.assertIn("HTTP 429", site["photo_error"])

    def test_site_photos_without_items_or_with_one_download_has_no_error(self):
        site = {"name": "Quiet", "lat": 1.0, "lon": 2.0}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sites_mod.commons, "geosearch_thumbs", return_value=[]), \
                mock.patch.object(sites_mod.commons, "search_thumbs", return_value=[]):
            self.assertEqual(sites_mod.site_photos(site, tmp), [])
        self.assertNotIn("photo_error", site)

    def test_rival_without_references_is_unscored(self):
        sites = TestSitesRivalErrors().sites(rivals=1)
        sites.append({"name": "NoRefs", "lat": 52.0, "lon": 12.0, "photos": []})
        with mock.patch("geochallenge.clues.verify.verify_pair", noise_verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertFalse(sites[0]["verified"])
        self.assertEqual(len(sites[0]["rival_errors"]), 1)
        self.assertIn("NoRefs", sites[0]["rival_errors"][0])
        self.assertIn("no reference", sites[0]["rival_errors"][0])


class TestRepeatAgainstEveryRun(AgentCase):
    """Re-review 7 and 8: the repeat check sees every executed command, prelude included;
    the rerun hint follows the latest run of the search."""

    def test_prelude_sites_repeat_is_blocked(self):
        calls = []
        llm = ScriptedLLM([command("sites IMAGE --out OUT/sites"), done("LEAD")],
                          user_only=True)
        run_agent(self.image, self.out, max_steps=3, llm=llm, prelude=("sites",),
                  execute=lambda tokens: calls.append(tokens) or {"sites": []})
        self.assertEqual(len(calls), 1)
        self.assertIn("already ran", warnings(llm.prompts[1])[0])

    def test_corridor_repeated_five_steps_later_is_blocked(self):
        cmd = "corridor IMAGE --clue Lindenau --out OUT/corridor"
        others = [command(f'geocode-name "Place {n}"') for n in range(4)]
        _final, calls, llm = self.run_script(
            [command(cmd)] + others + [command(cmd), done("LEAD")],
            [corridor_result("NONE")] + [{"hits": []}] * 4)
        self.assertEqual(len(calls), 5)
        self.assertIn("already ran", warnings(llm.prompts[6])[0])

    def test_repeat_hint_offers_an_out_that_never_ran(self):
        first = "corridor IMAGE --clue Lindenau --out OUT/corridor"
        second = "corridor IMAGE --clue Lindenau --out OUT/corridor2"
        _final, calls, llm = self.run_script(
            [command(first), command(second), command(first), done("LEAD")],
            [corridor_result("NONE"), corridor_result("LEAD", partial=True)])
        self.assertEqual(len(calls), 2)
        warning = warnings(llm.prompts[3])[0]
        self.assertIn(os.path.join(self.out, "corridor3"), warning)
        self.assertNotIn(os.path.join(self.out, "corridor2") + "`", warning)


class TestReverseCacheNull(unittest.TestCase):
    """Re-review 9: a null cached by an older version is a miss."""

    def test_cached_null_is_asked_again_and_stored(self):
        from geochallenge.agent import loop
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("geochallenge.sites.CACHE_ROOT", tmp), \
                mock.patch("geochallenge.providers.nominatim.reverse",
                           return_value={"display_name": "Lindenau, Testland"}) as reverse:
            path = os.path.join(tmp, "reverse_cache.json")
            with open(path, "w") as handle:
                json.dump({"10.0,20.0": None}, handle)
            self.assertEqual(loop.reverse_geocoder_cached(10.0, 20.0), "Lindenau, Testland")
            self.assertEqual(loop.reverse_geocoder_cached(10.0, 20.0), "Lindenau, Testland")
            self.assertEqual(reverse.call_count, 1)
            with open(path) as handle:
                self.assertEqual(json.load(handle), {"10.0,20.0": "Lindenau, Testland"})

    def test_an_empty_answer_is_not_cached(self):
        from geochallenge.agent import loop
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("geochallenge.sites.CACHE_ROOT", tmp), \
                mock.patch("geochallenge.providers.nominatim.reverse",
                           return_value={}) as reverse:
            self.assertIsNone(loop.reverse_geocoder_cached(10.0, 20.0))
            self.assertIsNone(loop.reverse_geocoder_cached(10.0, 20.0))
            self.assertEqual(reverse.call_count, 2)


class TestTableReason(unittest.TestCase):
    """Re-review 10: the 'rival check(s) failed' line only explains a missing * on a site
    with >= 2 accepted references."""

    def test_no_rival_line_below_two_accepted(self):
        sites = TestSitesRivalErrors().sites()
        sites[0]["scores"] = sites[0]["scores"][:1]  # one reference: at most 1 accepted
        with mock.patch("geochallenge.clues.verify.verify_pair", failing_verify):
            sites_mod.verify_sites("q.jpg", sites, session=object())
        self.assertEqual(sites[0]["verified_refs"], 1)
        self.assertNotIn("rival check(s) failed", sites_mod.format_table(sites))


class TestPlacelessRecordClaim(unittest.TestCase):
    """Re-review 11: a named claim without coordinates and a place-less solve/terrain
    record."""

    def test_sole_placeless_record_takes_the_named_claim(self):
        for record in (solve_found(HALT), terrain_found(HALT)):
            final = validate_final({"verdict": "CONFIRMED",
                                    "location": {"name": "Lindenau Halt"}}, [record], [])
            self.assertEqual(final["verdict"], "CONFIRMED", record["kind"])
            self.assertEqual(final["location"],
                             {"name": "Lindenau Halt", "lat": HALT[0], "lon": HALT[1]})

    def test_placeless_record_among_others_asks_for_coordinates(self):
        evidence = [solve_found(HALT), sites_star(VILLAGE, "Hofen")]
        final = validate_final({"verdict": "CONFIRMED", "location": {"name": "Lindenau Halt"}},
                               evidence, [])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertIn("has no name; give coordinates", final["missing"])


if __name__ == "__main__":
    unittest.main()
