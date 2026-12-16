"""The seeing brain's visual inventory (T8), its derived tool calls (T9), the 'clues'
consensus source (T10) and named_place leads (T11). Offline: fake brains and tools; the
clue tables are the shipped ones."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from PIL import Image

from geochallenge import cli
from geochallenge.agent import inventory as inv
from geochallenge.agent.loop import (CONFIRMING_KINDS, EVIDENCE_STRENGTH, LEAD_RADIUS_KM,
                                     budget_final, evidence_from, prelude_final, run_agent,
                                     validate_final)
from geochallenge.agent.region import consensus, latest_calls, rows_from
from geochallenge.agent.registry import brain_registry
from geochallenge.clues.countries import clues_to_countries, parse_facts

LINDAU = (47.5459, 9.6829)          # Lindau (Bodensee): the place a sign in the tests names
DONE = json.dumps({"thought": "t", "done": True, "verdict": "NONE"})

INVENTORY = {
    "text": [{"s": "Lindau 12 km", "script": "latin", "lang": "de", "grade": "read"},
             {"s": "www.lindau-tourismus.de", "script": "latin", "lang": "", "grade": "read"},
             {"s": "Bregenz", "script": "latin", "lang": "de", "grade": "guess"}],
    "driving_side": {"v": "right", "why": "cars parked on the right"},
    "plate": {"colour": "white", "format": "", "text": ""},
    "furniture": {"bollards": "white, black band", "poles": "", "road_lines": "white dashed",
                  "signs": "yellow direction sign"},
    "scene": {"setting": "suburban", "terrain": "hills", "vegetation": "deciduous",
              "architecture": "plastered houses"},
    "sun": "", "towns": ["Lindau", "Bregenz"],
    "countries": [{"name": "Germany", "p": 0.6, "why": "lang de, .de domain"},
                  {"name": "Austria", "p": 0.2, "why": "lang de"},
                  {"name": "Switzerland", "p": 0.1, "why": "lang de"}],
    "other": 0.1}

COUNTRY = {"top": {"/x/q.jpg": [{"country": "Austria", "prob": 0.5, "lat": 47.8, "lon": 13.0},
                                {"country": "Germany", "prob": 0.3, "lat": 48.1, "lon": 11.6}]}}
PRIOR = {"top": [{"lat": 47.3, "lon": 13.5, "prob": 0.02, "country": "Austria"}],
         "cumulative_mass": [["AT", 0.4], ["DE", 0.3]]}
OCR = {"items": [{"text": "LINDAU 12 km", "conf": 0.91, "script": "latin"}],
       "lines": ["LINDAU 12 km"], "joined": "LINDAU 12 km"}
LINDAU_HITS = {"query": "Lindau, Germany", "count": 2, "hits": [
    {"query": "Lindau, Germany", "lat": LINDAU[0], "lon": LINDAU[1], "source": "nominatim",
     "label": "Lindau (Bodensee), Schwaben, Bayern, Deutschland", "importance": 0.62},
    {"query": "Lindau, Germany", "lat": 54.39, "lon": 9.89, "source": "nominatim",
     "label": "Lindau, Rendsburg-Eckernförde, Schleswig-Holstein, Deutschland",
     "importance": 0.21}]}


class Brain:
    """A fake seeing brain: scripted replies, records prompts and attachments."""

    def __init__(self, replies, events=None):
        self.replies = list(replies)
        self.calls = []
        self.events = events

    def complete(self, messages, tools=None, attachments=None):
        self.calls.append({"messages": messages, "attachments": list(attachments or [])})
        if self.events is not None:
            self.events.append("brain")
        reply = self.replies.pop(0) if self.replies else DONE
        if isinstance(reply, BaseException):
            raise reply
        return {"text": reply, "backend": "fake", "model": "fake-eyes", "cost_usd": 0.001}


class LLMQuotaError(Exception):
    """Stands in for the backend's quota error (matched by name)."""
    retry_after_s = 3600


def tools(events=None, geocode=None, prior=None):
    """A fake executor: canned country/prior/ocr/geocode results, real clue tables;
    ``prior(tokens)`` answers prior calls when given."""
    calls = []

    def execute(tokens):
        calls.append(tokens)
        if events is not None:
            events.append(tokens[0])
        name = tokens[0]
        if name == "country":
            return COUNTRY
        if name == "prior":
            return prior(tokens) if prior else PRIOR
        if name == "ocr":
            return OCR
        if name == "clues-to-countries":
            facts = [tokens[index + 1] for index, token in enumerate(tokens)
                     if token == "--fact"]
            return clues_to_countries(parse_facts(None, facts))
        if name == "geocode-name":
            return (geocode or {}).get(tokens[1], {"query": tokens[1], "count": 0, "hits": []})
        return {"ok": True}
    return execute, calls


def _command(text):
    return json.dumps({"thought": "t", "command": text})


class InventoryCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.image = os.path.join(self.tmp, "q.jpg")
        Image.new("RGB", (640, 480), (90, 120, 160)).save(self.image)
        self.out = os.path.join(self.tmp, "agent")
        patcher = mock.patch("geochallenge.agent.loop._ocr_available", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def agent(self, replies, prelude=("country", "prior", "ocr"), geocode=None, events=None,
              prior=None, **kwargs):
        brain = Brain(replies, events)
        execute, calls = tools(events, geocode, prior)
        kwargs.setdefault("vision", True)
        kwargs.setdefault("inventory", True)
        final = run_agent(self.image, self.out, max_steps=kwargs.pop("max_steps", 8),
                          llm=brain, registry=brain_registry(), prelude=prelude,
                          execute=execute, **kwargs)
        return final, brain, calls

    def trace(self):
        with open(os.path.join(self.out, "trace.jsonl")) as handle:
            return [json.loads(line) for line in handle]


# ---------------------------------------------------------------- T8: the inventory

class TestParseInventory(unittest.TestCase):
    def test_reply_with_prose_is_whitelisted_typed_and_capped(self):
        reply = dict(INVENTORY, lat=47.5, lon=9.6, text=INVENTORY["text"] + [
            {"s": f"sign {index}", "grade": "certain"} for index in range(30)],
            countries=INVENTORY["countries"] + [{"name": "Italy", "p": 3}])
        inventory, problem = inv.parse_inventory("Here you go:\n```json\n"
                                                 + json.dumps(reply) + "\n```")
        self.assertIsNone(problem)
        self.assertEqual(set(inventory), set(inv.INVENTORY_KEYS))  # no lat/lon slot
        self.assertEqual(len(inventory["text"]), inv.TEXT_MAX)
        self.assertEqual(inventory["text"][5]["grade"], "guess")  # unknown grade -> guess
        self.assertEqual(len(inventory["countries"]), 3)
        self.assertEqual(inventory["driving_side"], {"v": "right",
                                                     "why": "cars parked on the right"})

    def test_loose_shapes_are_normalised(self):
        inventory, _ = inv.parse_inventory(json.dumps({
            "text": ["MARKT", {"s": "  "}, 7], "driving_side": "LEFT", "plate": "yellow",
            "towns": ["Gdańsk", "12", "Gdańsk"], "countries": ["Poland"], "other": "0.3"}))
        self.assertEqual(inventory["text"], [{"s": "MARKT", "script": "", "lang": "",
                                              "grade": "guess"}])
        self.assertEqual(inventory["driving_side"]["v"], "left")
        self.assertEqual(inventory["plate"], {"colour": "", "format": "", "text": ""})
        self.assertEqual(inventory["towns"], ["Gdańsk"])
        self.assertEqual(inventory["countries"], [{"name": "Poland", "p": None, "why": ""}])
        self.assertEqual(inventory["other"], 0.3)

    def test_malformed_replies(self):
        self.assertEqual(inv.parse_inventory("I cannot see a photo.")[0], None)
        inventory, problem = inv.parse_inventory(_command("exif IMAGE"))
        self.assertIsNone(inventory)
        self.assertIn("no inventory keys", problem)

    def test_prompt_asks_for_slots_not_coordinates(self):
        prompt = inv.INVENTORY_SYSTEM + inv.INVENTORY_PROMPT
        for slot in inv.INVENTORY_KEYS:
            self.assertIn(f'"{slot}"', prompt)
        self.assertNotIn('"lat"', prompt)
        self.assertNotIn('"lon"', prompt)
        self.assertIn("give no coordinates", prompt)
        self.assertIn("No single slot decides", prompt)
        self.assertIn("han, hiragana", prompt)  # script names the clue tables know


class TestInventoryCall(InventoryCase):
    def test_first_call_sees_the_photo_before_any_tool(self):
        events = []
        final, brain, _calls = self.agent([json.dumps(INVENTORY)], events=events)
        self.assertEqual(events[0], "brain")
        self.assertEqual(events[1:4], ["country", "prior", "ocr"])
        first = brain.calls[0]
        self.assertEqual(first["attachments"], [os.path.join(self.out, "brain_view.jpg")])
        self.assertEqual(first["messages"][0]["content"], inv.INVENTORY_SYSTEM)
        self.assertNotIn("PRELUDE RESULTS", first["messages"][1]["content"])
        with open(os.path.join(self.out, "inventory.json")) as handle:
            saved = json.load(handle)
        self.assertEqual(saved["inventory"]["towns"], ["Lindau", "Bregenz"])
        self.assertEqual(saved["model"], "fake-eyes")
        entry = next(item for item in self.trace() if item["phase"] == "inventory")
        self.assertEqual(entry["inventory"]["countries"][0]["name"], "Germany")
        self.assertEqual(entry["cost_usd"], 0.001)
        self.assertEqual(final["inventory"]["driving_side"]["v"], "right")
        later = brain.calls[1]["messages"][1]["content"]
        self.assertIn("YOUR VISUAL INVENTORY", later)
        self.assertIn("RUN FROM YOUR INVENTORY", later)

    def test_malformed_reply_is_logged_and_skipped(self):
        final, brain, calls = self.agent(["I see a street.", DONE])
        error = next(item for item in self.trace() if item["phase"] == "inventory_error")
        self.assertIn("no JSON object", error["error"])
        self.assertEqual(error["reply"], "I see a street.")
        self.assertFalse(os.path.exists(os.path.join(self.out, "inventory.json")))
        self.assertIsNone(final["inventory"])
        self.assertEqual([call[0] for call in calls], ["country", "prior", "ocr"])
        self.assertEqual(len(brain.calls), 2)  # the run went on to its decision

    def test_a_failed_call_is_skipped(self):
        from geochallenge.agent.llm import LLMError
        final, brain, _calls = self.agent([LLMError("opencode returned no text"), DONE])
        self.assertTrue(any(item["phase"] == "inventory_error" for item in self.trace()))
        self.assertNotIn("invalid", final)
        self.assertEqual(len(brain.calls), 2)

    def test_quota_error_ends_the_run_as_invalid(self):
        final, brain, calls = self.agent([LLMQuotaError("free usage limit for 14 h")])
        self.assertEqual(calls, [])  # no prelude: the brain cannot go on
        self.assertEqual(final["invalid"], "quota")
        self.assertEqual(final["retry_after_s"], 3600)
        self.assertEqual(final["verdict"], "NONE")
        self.assertEqual(len(brain.calls), 1)
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertEqual(json.load(handle)["invalid"], "quota")

    def test_any_other_failure_is_skipped_not_taken_for_quota(self):
        os.makedirs(os.path.join(self.out, "inventory.json"))  # the reply cannot be saved
        final, brain, calls = self.agent([json.dumps(INVENTORY), DONE])
        self.assertNotIn("invalid", final)
        self.assertEqual([call[0] for call in calls], ["country", "prior", "ocr"])
        error = next(item for item in self.trace() if item["phase"] == "inventory_error")
        self.assertIn("IsADirectoryError", error["error"])
        self.assertFalse(any(item.get("quota") for item in self.trace()))
        self.assertIsNone(final["inventory"])
        self.assertEqual(len(brain.calls), 2)  # the run went on to its decision

    def test_no_inventory_without_eyes_steps_or_the_flag(self):
        for kwargs in ({"vision": False}, {"max_steps": 0}, {"inventory": False}):
            shutil.rmtree(self.out, True)
            final, brain, _calls = self.agent([DONE], **kwargs)
            self.assertFalse(os.path.exists(os.path.join(self.out, "inventory.json")), kwargs)
            self.assertIsNone(final["inventory"])
            if kwargs != {"max_steps": 0}:
                self.assertEqual(len(brain.calls), 1, kwargs)  # the decision only

    def test_cli_no_inventory_makes_one_call(self):
        from geochallenge.agent.llm import OPENCODE_VISION_MODEL
        event = {"type": "text", "part": {"type": "text", "text": DONE}}
        reply = mock.Mock(stdout=json.dumps(event), stderr="", returncode=0)
        argv = ["agent", self.image, "--out", self.out, "--prelude", "", "--max-steps", "2",
                "--no-inventory"]
        with mock.patch("subprocess.run", return_value=reply) as run, \
                mock.patch.dict(os.environ, {"OPENCODE_BIN": "opencode-fake"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(argv), 0)
        (call,) = run.call_args_list
        self.assertIn(OPENCODE_VISION_MODEL, call.args[0])
        self.assertNotIn(inv.INVENTORY_SYSTEM, call.args[0][-1])
        self.assertIn("SEEING RULES", call.args[0][-1])  # the decision prompt


# ---------------------------------------------------------------- T9: derived tool calls

class TestDerivedCommands(unittest.TestCase):
    def test_facts_the_tables_cover(self):
        facts = inv.inventory_facts(INVENTORY)
        self.assertEqual(facts, ["script=latin", "language=de", "driving_side=right",
                                 "domain=www.lindau-tourismus.de"])
        # white plates are the norm: plate_colour=white would only reward table coverage

    def test_read_text_gives_phone_domain_postcode_and_plate(self):
        inventory = inv.normalize_inventory({
            "text": [{"s": "Tel. +31 20 555 0101 info@winkel.nl", "grade": "read"},
                     {"s": "1012 AB Amsterdam", "grade": "read"},
                     {"s": "Tel. +44 20 7946 0000", "grade": "partial"},
                     {"s": "Zaandam 1500", "grade": "read"}],
            "driving_side": {"v": "right", "why": ""},
            "plate": {"colour": "black on yellow", "format": "AA-000-A", "text": "GB-123-X"}})
        facts = inv.inventory_facts(inventory)
        self.assertIn("phone=+31205550101", facts)
        self.assertIn("domain=www.winkel.nl", facts)
        self.assertIn("postcode=1012 AB", facts)
        self.assertIn("plate_colour=yellow", facts)
        self.assertNotIn("driving_side=right", facts)  # no visible cue
        self.assertFalse(any(fact.startswith("phone=+44") for fact in facts))  # partial read
        self.assertFalse(any(fact.startswith("postcode=1500") for fact in facts))  # a number
        commands = inv.fact_commands(inventory)
        self.assertTrue(commands[0].startswith("clues-to-countries --fact "))
        self.assertIn("'postcode=1012 AB'", commands[0])
        self.assertEqual(commands[-1], "plate GB-123-X")

    def test_no_facts_no_call_and_no_option_injection(self):
        inventory = inv.normalize_inventory({"text": [{"s": "-rf", "grade": "read"}],
                                             "plate": {"text": "--bbox"},
                                             "towns": ["--out=/tmp/x"]})
        self.assertEqual(inv.fact_commands(inventory), [])
        self.assertEqual(inv.town_commands(inventory, "Germany"), [])

    def test_towns_ocr_read_first_at_most_three_no_guesses(self):
        inventory = dict(INVENTORY, towns=["Bregenz", "Wangen", "Isny", "Kempten", "Lindau"])
        commands = inv.town_commands(inventory, "Germany", ["LINDAU 12 km"])
        self.assertEqual(commands, ["geocode-name 'Lindau, Germany'",
                                    "geocode-name 'Wangen, Germany'",
                                    "geocode-name 'Isny, Germany'"])  # Bregenz: a guess
        self.assertEqual(inv.town_commands(dict(INVENTORY, towns=["Lindau"])),
                         ["geocode-name Lindau"])


class TestDerivedRun(InventoryCase):
    GEOCODE = {"Lindau, Germany": LINDAU_HITS}

    def test_derived_calls_cost_no_step_and_prelude_final_ignores_them(self):
        final, _brain, calls = self.agent([json.dumps(INVENTORY), DONE], geocode=self.GEOCODE)
        names = [call[0] for call in calls]
        self.assertEqual(names, ["country", "prior", "ocr", "clues-to-countries",
                                 "geocode-name"])
        self.assertEqual(calls[-1], ["geocode-name", "Lindau, Germany"])
        derived = [item for item in self.trace() if item["phase"] == "derived"]
        self.assertEqual(len(derived), 2)
        self.assertEqual({item["step"] for item in derived}, {3})
        self.assertEqual(final["steps"], 4)  # 3 prelude steps + 1 decision
        # StreetCLIP's Austria before; the clue facts (.de domain, German) flip it after
        self.assertEqual(final["prelude_final"]["verdict"], "LEAD")
        self.assertEqual((final["prelude_final"]["location"]["lat"],
                          final["prelude_final"]["location"]["lon"]), (47.3, 13.5))
        self.assertEqual(final["region"]["country"], "Germany")
        self.assertIn("clues", final["region"]["sources"])
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertEqual(json.load(handle)["prelude_final"], final["prelude_final"])

    def test_brain_cannot_repeat_a_derived_command(self):
        final, _brain, calls = self.agent(
            [json.dumps(INVENTORY), _command('geocode-name "Lindau, Germany"'), DONE],
            geocode=self.GEOCODE)
        self.assertEqual(sum(1 for call in calls if call[0] == "geocode-name"), 1)
        self.assertTrue(any(item["phase"] == "repeat" for item in self.trace()))

    def test_derived_rows_never_take_the_point_away(self):
        # no StreetCLIP rows: the clues + prior-mass Germany has no tool-given point, so
        # the answer keeps GeoCLIP's cell instead of losing its coordinates
        lead = json.dumps({"thought": "t", "done": True, "verdict": "LEAD",
                           "location": {"name": "somewhere"}})
        for replies, max_steps in (([json.dumps(INVENTORY), lead], 8),
                                   ([json.dumps(INVENTORY)], 2)):  # budget: no decision
            shutil.rmtree(self.out, True)
            final, _brain, calls = self.agent(replies, prelude=("prior", "ocr"),
                                              max_steps=max_steps)
            self.assertIn("clues-to-countries", [call[0] for call in calls])
            self.assertEqual(final["region"]["table"][0]["country"], "Germany")
            # the town suffix still follows the multi-source Germany: a tool input
            self.assertIn(["geocode-name", "Lindau, Germany"], calls)
            point = (47.3, 13.5)
            self.assertEqual((final["prelude_final"]["location"]["lat"],
                              final["prelude_final"]["location"]["lon"]), point)
            self.assertEqual(final["verdict"], "LEAD", max_steps)
            self.assertEqual((final["location"]["lat"], final["location"]["lon"]), point)
        # and when the sign's town geocodes, its named_place lead gives the point
        shutil.rmtree(self.out, True)
        final, _brain, _calls = self.agent([json.dumps(INVENTORY)], prelude=("prior", "ocr"),
                                           max_steps=2, geocode=self.GEOCODE)
        self.assertEqual([record["kind"] for record in final["evidence"]],
                         ["named_place_ocr"])
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), LINDAU)
        self.assertEqual((final["prelude_final"]["location"]["lat"],
                          final["prelude_final"]["location"]["lon"]), (47.3, 13.5))

    def test_prelude_final_without_inventory(self):
        final, _brain, calls = self.agent([DONE], inventory=False)
        self.assertEqual([call[0] for call in calls], ["country", "prior", "ocr"])
        self.assertEqual(final["prelude_final"]["location"]["lat"], 47.3)
        timed = dict(final["prelude_final"])
        self.assertIsInstance(timed.pop("seconds"), float)  # how long the prelude took
        self.assertEqual(timed, prelude_final(final["evidence"], [
            {"source": "country", "country": "Austria", "weight": 0.5, "lat": 47.8,
             "lon": 13.0}, {"source": "prior", "country": "Austria", "weight": 0.02,
                            "lat": 47.3, "lon": 13.5}]))


# ---------------------------------------------------------------- T10: consensus

def _clues(*facts):
    return clues_to_countries(parse_facts(None, list(facts)))


class TestCluesSource(unittest.TestCase):
    def test_top_countries_share_the_weight(self):
        rows = rows_from("clues-to-countries", _clues("plate_format=AA-000-AA",
                                                      "language=fr"))
        self.assertEqual([row["country"] for row in rows], ["France"])
        self.assertEqual(rows[0]["source"], "clues")
        self.assertAlmostEqual(rows[0]["weight"], 0.6)
        result = {"ranking": [{"code": "DE", "score": 6.0}, {"code": "AT", "score": 3.0},
                              {"code": "CH", "score": 3.0}, {"code": "LI", "score": 1.0}]}
        rows = rows_from("clues-to-countries", result)
        self.assertEqual([(row["country"], row["weight"]) for row in rows],
                         [("Germany", 0.3), ("Austria", 0.15), ("Switzerland", 0.15)])

    def test_a_wide_tie_is_not_evidence(self):
        self.assertEqual(rows_from("clues-to-countries",
                                   _clues("script=latin", "driving_side=right")), [])
        # Cyrillic + Russian: the tables list ~15 countries alike, alphabetical inside
        self.assertEqual(rows_from("clues-to-countries",
                                   _clues("script=cyrillic", "language=ru")), [])
        result = {"ranking": [{"code": code, "score": 2.0}
                              for code in ("AT", "BE", "CH", "DE", "DK", "FR", "LU")]
                  + [{"code": "XX", "score": 1.0}]}
        result["ranking"][3]["score"] = 5.0  # one country above a 6-wide tie
        rows = rows_from("clues-to-countries", {"ranking": sorted(
            result["ranking"], key=lambda row: -row["score"])})
        self.assertEqual([(row["country"], row["weight"]) for row in rows],
                         [("Germany", 0.6)])

    def test_clues_can_outvote_streetclip_and_give_a_cell(self):
        rows = (rows_from("country q.jpg", COUNTRY) + rows_from("prior q.jpg", PRIOR))
        self.assertEqual(consensus(rows)["country"], "Austria")
        rows += rows_from("clues-to-countries", _clues("domain=www.example.de", "language=de"))
        region = consensus(rows)
        self.assertEqual(region["country"], "Germany")
        self.assertEqual(region["cell"], {"lat": 48.1, "lon": 11.6})

    def test_a_leader_no_tool_placed_does_not_outvote_a_placed_top_country(self):
        # the LEAD point must come from a tool: clues/plate/prior-mass rows carry none
        rows = [{"source": "country", "country": "Bolivia", "weight": 0.4,
                 "lat": -16.5, "lon": -68.1},
                {"source": "prior", "country": "Peru", "weight": 0.5},
                {"source": "plate", "country": "Peru", "weight": 0.8},
                {"source": "clues", "country": "Peru", "weight": 0.6}]
        region = consensus(rows)
        self.assertEqual(region["table"][0]["country"], "Peru")  # the brain still sees it
        self.assertEqual(region["country"], "Bolivia")
        self.assertEqual(region["cell"], {"lat": -16.5, "lon": -68.1})

    def test_the_latest_call_replaces_earlier_prior_cells_and_clues_rows(self):
        first = rows_from("prior q.jpg", PRIOR, call="1 prior q.jpg")
        boxed = rows_from("prior q.jpg --bbox 47,9,48,10", {"top": [
            {"lat": 47.55, "lon": 9.7, "prob": 0.3, "country": "Germany"}],
            "cumulative_mass": [["DE", 0.9]]}, call="5 prior q.jpg --bbox 47,9,48,10")
        clue_a = rows_from("clues-to-countries", _clues("plate_format=AA-000-AA"), call="6 a")
        clue_b = rows_from("clues-to-countries", _clues("domain=www.example.de"), call="7 b")
        kept = latest_calls(first + clue_a + boxed + clue_b)
        # the earlier prior call's cell goes; its per-country mass stays, as on main
        self.assertEqual([(row["source"], row["country"], row.get("lat")) for row in kept],
                         [("prior", "Austria", None), ("prior", "Germany", None),
                          ("prior", "Germany", 47.55), ("prior", "Germany", None),
                          ("clues", "Germany", None)])
        # a later call that yields no row (a wide tie) leaves the earlier one standing
        tie = rows_from("clues-to-countries", _clues("script=latin"), call="8 c")
        self.assertEqual(tie, [])
        self.assertEqual(latest_calls(clue_b + tie), clue_b)
        # a box elsewhere moves no country: Austria keeps its mass, the query's GeoCLIP
        # cell is replaced, so StreetCLIP's Austria point stands
        region = consensus(rows_from("country q.jpg", COUNTRY) + first + boxed)
        self.assertEqual(region["country"], "Austria")
        self.assertEqual(region["cell"], {"lat": 47.8, "lon": 13.0})
        # untagged rows (a prior on a crop or a reference photo) count and replace nothing
        crop = rows_from("prior crop.jpg", {"top": [
            {"lat": 50.1, "lon": 8.7, "prob": 0.4, "country": "Germany"}]})
        self.assertEqual(latest_calls(first + crop), first + crop)
        self.assertEqual(latest_calls(crop + boxed), crop + boxed)

    def test_a_query_bbox_prior_moves_the_point_inside_the_country(self):
        rows = rows_from("country q.jpg", COUNTRY) + rows_from("prior q.jpg", PRIOR,
                                                                call="1 prior q.jpg")
        self.assertEqual(consensus(rows)["cell"], {"lat": 47.3, "lon": 13.5})
        boxed = rows_from("prior q.jpg --bbox 46.5,14.5,47.5,16", {"top": [
            {"lat": 47.07, "lon": 15.44, "prob": 0.4, "country": "Austria"}],
            "cumulative_mass": [["AT", 1.0]]}, call="5 prior q.jpg --bbox ...")
        region = consensus(rows + boxed)
        self.assertEqual(region["country"], "Austria")
        self.assertEqual(region["cell"], {"lat": 47.07, "lon": 15.44})

    def test_a_bbox_prior_elsewhere_keeps_the_worldwide_mass_and_its_sites(self):
        # StreetCLIP lists Germany only; Austria is in the table through GeoCLIP's mass
        country = rows_from("country q.jpg", {"top": {"/x/q.jpg": [
            {"country": "Germany", "prob": 0.6, "lat": 48.1, "lon": 11.6}]}})
        first = rows_from("prior q.jpg", PRIOR, call="1 prior q.jpg")
        site = rows_from("sites q.jpg --out o", {"sites": [
            {"name": "Hallstatt", "label": "Hallstatt, Oberösterreich, Österreich",
             "lat": 47.56, "lon": 13.65, "support": 2, "best": 0.2}]})
        swiss = rows_from("prior q.jpg --bbox 46,7,47.5,9.5", {"top": [
            {"lat": 46.9, "lon": 8.2, "prob": 0.5, "country": "Switzerland"}],
            "cumulative_mass": [["CH", 1.0]]}, call="6 prior q.jpg --bbox ...")
        region = consensus(country + first + site + swiss)
        self.assertEqual(region["rejected"], [])
        austria = next(entry for entry in region["table"] if entry["country"] == "Austria")
        self.assertEqual(austria["sources"], ["prior", "sites"])
        self.assertNotIn((47.3, 13.5), austria["cells"])  # the replaced cell

    def test_clues_and_named_places_never_confirm(self):
        command = "clues-to-countries --fact domain=www.example.de --fact language=de"
        clues = _clues("domain=www.example.de", "language=de")
        self.assertEqual(evidence_from(command, clues), [])  # region rows, no record
        region = consensus(rows_from("country q.jpg", COUNTRY)
                           + rows_from(command, clues, call="4 " + command))
        self.assertEqual(region["country"], "Germany")
        place, _why = inv.named_place('geocode-name "Lindau, Germany"', LINDAU_HITS, READ,
                                      TABLE)
        evidence = [dict(place, step=5)]
        for claim in ({"name": "Lindau", "lat": LINDAU[0], "lon": LINDAU[1]},
                      {"name": "Germany", "lat": 48.1, "lon": 11.6}):
            final = validate_final({"verdict": "CONFIRMED", "location": claim}, evidence,
                                   [], region=region)
            self.assertEqual(final["verdict"], "LEAD", claim)
        self.assertEqual(budget_final(evidence, [], region)["verdict"], "LEAD")
        self.assertFalse(set(inv.NAMED_PLACE_KM) & set(CONFIRMING_KINDS))
        self.assertEqual(CONFIRMING_KINDS, ("solver_found", "terrain_confirmed", "verify_pair"))


class TestPriorCallsRun(InventoryCase):
    """Only a prior on the query photo moves the cells; one on a crop stacks, as on main."""
    CROP = {"top": [{"lat": 48.2, "lon": 16.37, "prob": 0.5, "country": "Austria"}],
            "cumulative_mass": [["DE", 0.9]]}
    BOXED = {"top": [{"lat": 47.07, "lon": 15.44, "prob": 0.4, "country": "Austria"}],
             "cumulative_mass": [["AT", 1.0]]}

    def prior(self, tokens):
        if "crop1.jpg" in tokens[1]:
            return self.CROP
        return self.BOXED if "--bbox" in tokens else PRIOR

    def test_a_crop_prior_stacks_and_moves_no_cell(self):
        final, _brain, calls = self.agent([_command("prior OUT/crop1.jpg"), DONE],
                                          inventory=False, prior=self.prior)
        self.assertEqual(calls[-1], ["prior", os.path.join(self.out, "crop1.jpg")])
        region = final["region"]
        self.assertEqual(region["country"], "Austria")
        self.assertEqual(region["cell"], {"lat": 47.3, "lon": 13.5})  # the query's cell
        austria = next(entry for entry in region["table"] if entry["country"] == "Austria")
        self.assertIn((48.2, 16.37), austria["cells"])  # the crop's rows are in the table

    def test_a_later_query_bbox_prior_moves_the_cell_past_a_crop_prior(self):
        final, _brain, _calls = self.agent(
            [_command("prior OUT/crop1.jpg"),
             _command("prior IMAGE --bbox 46.5,14.5,47.5,16"), DONE],
            inventory=False, prior=self.prior)
        self.assertEqual(final["region"]["country"], "Austria")
        self.assertEqual(final["region"]["cell"], {"lat": 47.07, "lon": 15.44})


# ---------------------------------------------------------------- T11: named_place

TABLE =["Germany", "Austria", "Switzerland"]
READ = {"ocr": ["LINDAU 12 km"], "vlm": ["Lindau 12 km", "Wangen"]}


class TestNamedPlace(unittest.TestCase):
    def test_ocr_read_name_is_a_25_km_lead(self):
        record, why = inv.named_place('geocode-name "Lindau, Germany"', LINDAU_HITS, READ,
                                      TABLE)
        self.assertIsNone(why)
        self.assertEqual(record["kind"], "named_place_ocr")
        self.assertEqual((record["lat"], record["lon"]), LINDAU)
        self.assertEqual(record["place"], "Lindau (Bodensee)")
        self.assertEqual(record["country"], "Germany")
        self.assertEqual(LEAD_RADIUS_KM["named_place_ocr"], 25.0)
        self.assertIn("not a confirmation", record["detail"])

    def test_inventory_only_name_is_a_100_km_lead(self):
        hits = {"hits": [{"lat": 47.69, "lon": 9.83, "source": "nominatim",
                          "label": "Wangen im Allgäu, Schwaben, Bayern, Deutschland"}]}
        record, _why = inv.named_place("geocode-name Wangen", hits, READ, TABLE)
        self.assertEqual(record["kind"], "named_place_vlm")
        self.assertEqual(LEAD_RADIUS_KM["named_place_vlm"], 100.0)
        self.assertTrue(EVIDENCE_STRENGTH["ris_match_lead"] < EVIDENCE_STRENGTH[
            "named_place_vlm"] == EVIDENCE_STRENGTH["named_place_ocr"] == 2.5
            < EVIDENCE_STRENGTH["site_margin"])

    def test_names_nobody_read_fuzzy_hits_other_names(self):
        hits = {"hits": [{"lat": 47.5, "lon": 9.75, "source": "nominatim",
                          "label": "Bregenz, Vorarlberg, Österreich"}]}
        self.assertEqual(inv.named_place("geocode-name Bregenz", hits, READ, TABLE),
                         (None, None))
        fuzzy = {"hits": [dict(LINDAU_HITS["hits"][0], fuzzy=True, name="Lindau")]}
        record, why = inv.named_place("geocode-name Lindau", fuzzy, READ, TABLE)
        self.assertIsNone(record)
        self.assertIn("no non-fuzzy hit", why)
        street = {"hits": [{"lat": 48.1, "lon": 11.5, "source": "nominatim",
                            "label": "Lindauer Straße, München, Bayern, Deutschland"}]}
        self.assertIsNone(inv.named_place("geocode-name Lindau", street, READ, TABLE)[0])

    def test_photon_fuzziness_is_judged_against_the_name_read(self):
        # Photon flags every hit of "Lindau, Germany" fuzzy (the query has a country part)
        photon = {"lat": LINDAU[0], "lon": LINDAU[1], "source": "photon", "name": "Lindau",
                  "label": "Lindau, Bayern, Deutschland", "country": "DE", "fuzzy": True}
        record, _why = inv.named_place('geocode-name "Lindau, Germany"', {"hits": [photon]},
                                       READ, TABLE)
        self.assertEqual(record["kind"], "named_place_ocr")
        street = dict(photon, name="Lindauer Straße", label="Lindauer Straße, Deutschland")
        self.assertIsNone(inv.named_place('geocode-name "Lindau, Germany"',
                                          {"hits": [street]}, READ, TABLE)[0])

    def test_hit_outside_the_region_table_is_rejected(self):
        record, why = inv.named_place('geocode-name "Lindau, Germany"', LINDAU_HITS, READ,
                                      ["Peru", "Bolivia"])
        self.assertIsNone(record)
        self.assertIn("outside the region table", why)
        self.assertIsNone(inv.named_place('geocode-name "Lindau, Germany"', LINDAU_HITS,
                                          READ, [])[0])

    def test_only_text_read_or_partly_read_counts_as_read_by_the_inventory(self):
        # the towns slot has no grade: a town counts only inside a read/partial text item
        self.assertEqual(inv.inventory_texts(INVENTORY),
                         ["Lindau 12 km", "www.lindau-tourismus.de"])
        inventory = dict(INVENTORY, towns=["Lindau", "Bregenz", "Wangen"])
        read = {"ocr": [], "vlm": inv.inventory_texts(inventory)}
        bregenz = {"hits": [{"lat": 47.5, "lon": 9.75, "source": "nominatim",
                             "label": "Bregenz, Vorarlberg, Österreich"}]}
        wangen = {"hits": [{"lat": 47.69, "lon": 9.83, "source": "nominatim",
                            "label": "Wangen im Allgäu, Schwaben, Bayern, Deutschland"}]}
        self.assertEqual(inv.named_place('geocode-name "Bregenz, Austria"', bregenz, read,
                                         TABLE), (None, None))  # graded a guess
        self.assertEqual(inv.named_place("geocode-name Wangen", wangen, read, TABLE),
                         (None, None))  # in no text item at all
        record, _why = inv.named_place('geocode-name "Lindau, Germany"', LINDAU_HITS, read,
                                       TABLE)
        self.assertEqual(record["kind"], "named_place_vlm")

    def test_a_lowered_limit_cannot_hide_a_namesake(self):
        lone = {"hits": [LINDAU_HITS["hits"][1]]}  # the Schleswig-Holstein Lindau alone
        for command in ("geocode-name Lindau --limit 1", "geocode-name --limit=2 Lindau",
                        'geocode-name "Lindau, Germany" --lim 1'):
            record, why = inv.named_place(command, lone, READ, TABLE)
            self.assertIsNone(record, command)
            self.assertIn("--limit", why)
        for command in ("geocode-name Lindau --limit 10", "geocode-name --limit=5 Lindau"):
            self.assertIsNotNone(inv.named_place(command, LINDAU_HITS, READ, TABLE)[0])

    def test_an_equally_prominent_namesake_far_away_is_ambiguous(self):
        hits = {"hits": [dict(LINDAU_HITS["hits"][0]),
                         dict(LINDAU_HITS["hits"][1], importance=0.5)]}
        record, why = inv.named_place("geocode-name Lindau", hits, READ, TABLE)
        self.assertIsNone(record)
        self.assertIn("ambiguous", why)
        # a minor namesake does not make it ambiguous (LINDAU_HITS: 0.21 vs 0.62)
        self.assertIsNotNone(inv.named_place("geocode-name Lindau", LINDAU_HITS, READ,
                                             TABLE)[0])


class TestNamedPlaceRun(InventoryCase):
    GEOCODE = {"Lindau, Germany": LINDAU_HITS}

    def test_a_named_place_is_a_lead_and_never_confirms(self):
        claim = json.dumps({"thought": "the sign", "done": True, "verdict": "CONFIRMED",
                            "location": {"name": "Lindau", "lat": LINDAU[0],
                                         "lon": LINDAU[1]}})
        final, _brain, _calls = self.agent([json.dumps(INVENTORY), claim],
                                           geocode=self.GEOCODE)
        kinds = [record["kind"] for record in final["evidence"]]
        self.assertEqual(kinds, ["named_place_ocr"])
        self.assertEqual(final["verdict"], "LEAD")
        self.assertEqual((final["location"]["lat"], final["location"]["lon"]), LINDAU)
        self.assertEqual(final["location"]["uncertainty_km"], 25.0)
        self.assertIn("named place Lindau (Bodensee)", final["missing"])

    def test_inventory_only_read_gives_the_wider_lead(self):
        lead = json.dumps({"thought": "t", "done": True, "verdict": "LEAD",
                           "location": {"name": "Lindau"}})
        final, _brain, _calls = self.agent([json.dumps(INVENTORY), lead],
                                           prelude=("country", "prior"),
                                           geocode=self.GEOCODE)
        self.assertEqual([record["kind"] for record in final["evidence"]],
                         ["named_place_vlm"])
        self.assertEqual(final["location"]["uncertainty_km"], 100.0)

    def test_brain_typed_name_nobody_read_gives_no_record(self):
        hits = {"hits": [{"lat": 47.5, "lon": 9.75, "source": "nominatim",
                          "label": "Bregenz, Vorarlberg, Österreich", "importance": 0.6}]}
        final, _brain, _calls = self.agent(
            [_command('geocode-name "Bregenz, Austria"'), DONE], inventory=False,
            geocode={"Bregenz, Austria": hits})
        self.assertEqual(final["evidence"], [])

    def test_a_town_the_inventory_guessed_gives_no_record_and_no_second_solve(self):
        bregenz = {"hits": [{"lat": 47.5, "lon": 9.75, "source": "nominatim",
                             "label": "Bregenz, Vorarlberg, Österreich", "importance": 0.6}]}
        replies = [json.dumps(INVENTORY), _command('geocode-name "Bregenz, Austria"'),
                   _command("solve IMAGE --bbox 47.0,13.0,47.1,13.1 --out OUT/solve"),
                   _command("solve IMAGE --bbox 47.45,9.70,47.55,9.80 --out OUT/solve2"),
                   DONE]
        final, _brain, calls = self.agent(replies, geocode={"Bregenz, Austria": bregenz})
        self.assertIn(["geocode-name", "Bregenz, Austria"], calls)
        self.assertFalse(any(record.get("name_read") == "Bregenz"
                             for record in final["evidence"]))
        self.assertEqual(sum(1 for call in calls if call[0] == "solve"), 1)
        self.assertTrue(any(item["phase"] == "solve_blocked" for item in self.trace()))

    def test_a_named_place_opens_a_second_solve_near_it(self):
        replies = [json.dumps(INVENTORY),
                   _command("solve IMAGE --bbox 47.0,13.0,47.1,13.1 --out OUT/solve"),
                   _command("solve IMAGE --bbox 47.50,9.64,47.60,9.74 --out OUT/solve2"),
                   DONE]
        final, _brain, calls = self.agent(replies, geocode=self.GEOCODE)
        self.assertEqual(sum(1 for call in calls if call[0] == "solve"), 2)
        self.assertFalse(any(item["phase"] == "solve_blocked" for item in self.trace()))


if __name__ == "__main__":
    unittest.main()
