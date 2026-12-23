"""The first look (agent/estimate.py): the place a vision model names before any tool runs, and
what may replace it. Offline: fake models and tools, made-up places."""
import contextlib
import io
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from agent_helpers import text_for_numbers

from geochallenge import answer, cli
from geochallenge.agent import estimate as first, loop
from geochallenge.agent.llm import LLMError, LLMQuotaError
from geochallenge.agent.loop import (budget_final, evidence_from, run_agent, time_limit,
                                     validate_final)
from geochallenge.agent.region import canon_country, consensus
from geochallenge.agent.registry import brain_registry
from geochallenge.bench.run import is_quota, llm_failure
from geochallenge.clues.exif import read as read_exif
from geochallenge.bench.score import trace_stats
from geochallenge.util import haversine_km

FORTVILLE = (48.10, 11.60)   # made-up towns; 0.1 degrees of latitude are 11.1 km
KELMORA = (52.50, 13.40)
GLENMOOR = (47.30, 11.40)
NONE = json.dumps({"thought": "t", "done": True, "verdict": "NONE"})


def look(*places, radius=100, clues=("yellow road signs",)):
    """A model's reply: places as (country, place, (lat, lon), p)."""
    return json.dumps({"clues": list(clues), "radius_km": radius, "candidates": [
        {"country": country, "place": place, "lat": point[0], "lon": point[1], "p": p}
        for country, place, point, p in places]})


FORTVILLE_LOOK = look(("Germany", "Fortville", FORTVILLE, 0.7),
                      ("Austria", "Glenmoor", GLENMOOR, 0.2))


def claim(point, verdict="LEAD", name="somewhere", **more):
    return {"verdict": verdict, **more,
            "location": {"name": name, "lat": point[0], "lon": point[1]}}


def north(point, km):
    return point[0] + km / 111.195, point[1]


class Model:
    """A fake vision model: scripted replies; an exception is raised."""

    def __init__(self, *replies, model="eyes", cost=0.01, events=None, tools_used=()):
        self.replies, self.model, self.cost_usd, self.cost = list(replies), model, 0.0, cost
        self.calls, self.events, self.tools_used = [], events, list(tools_used)

    def complete(self, messages, tools=None, attachments=None):
        self.calls.append({"messages": messages, "attachments": list(attachments or [])})
        if self.events is not None:
            self.events.append(self.model)
        reply = self.replies.pop(0) if self.replies else NONE
        if isinstance(reply, BaseException):
            raise reply
        self.cost_usd += self.cost
        return {"text": reply, "backend": "fake", "model": self.model, "cost_usd": self.cost,
                "tools_used": self.tools_used}


class TestPlaces(unittest.TestCase):
    def test_a_reply_is_read_through_prose_and_unusable_places_are_dropped(self):
        reply = "Here it is:\n" + json.dumps({"candidates": [
            {"country": "Germany", "place": "Fortville", "lat": "48.1", "lon": 11.6, "p": "0.5"},
            {"country": "Germany", "place": "no point", "p": 0.3},
            {"country": "Germany", "place": "off the globe", "lat": 123, "lon": 11, "p": 0.1},
            "Austria"]}) + "\nGood luck!"
        found, problem = first.parse_look(reply)
        self.assertIsNone(problem)
        self.assertEqual(found["places"], [{"country": "Germany", "place": "Fortville",
                                   "lat": 48.1, "lon": 11.6, "p": 0.5}])

    def test_a_long_name_is_not_cut_within_a_word(self):
        name = ("Highway 7 along the north shore of the lake, Fortville National Park, "
                "near Kelmora station")
        found, _ = first.parse_look(look(("Germany", name, FORTVILLE, 0.9)))
        self.assertEqual(found["name"], name + ", Germany")

    def test_probabilities_never_add_up_to_more_than_one(self):
        found, _ = first.parse_look(look(("Germany", "Fortville", FORTVILLE, 1.5),
                                         ("Germany", "Kelmora", KELMORA, 0.5)))
        self.assertEqual([place["p"] for place in found["places"]], [0.75, 0.25])

    def test_probabilities_are_read_as_models_write_them(self):
        for written, p in ((("85%", "10%", "5%"), (0.85, 0.1, 0.05)),
                           ((85, 10, 5), (0.85, 0.1, 0.05)), ((1e308, 1e308, 0), (0.5, 0.5, 0))):
            found, _ = first.parse_look(look(*(("Germany", str(value), FORTVILLE, value)
                                               for value in written)))
            self.assertEqual(tuple(round(place["p"], 3) for place in found["places"]), p)

    def test_places_without_probabilities_count_the_same(self):
        found, _ = first.parse_look(look(("Germany", "Fortville", FORTVILLE, None),
                                         ("Germany", "Kelmora", KELMORA, -1)))
        self.assertEqual([place["p"] for place in found["places"]], [0.5, 0.5])

    def test_a_reply_without_a_place_says_why(self):
        for reply in ("I cannot tell.", "", None, '{"candidates": []}', '{"candidates": [{}]}'):
            found, problem = first.parse_look(reply)
            self.assertIsNone(found)
            self.assertTrue(problem)


class TestAnswer(unittest.TestCase):
    def test_the_first_named_place_is_the_answer(self):
        # the model is asked for its best guess first, and its radius is about that one
        for p in ((0.5, 0.3), (0.3, 0.5), (0.4, 0.4)):
            answer, _ = first.parse_look(look(("Germany", "Fortville", FORTVILLE, p[0]),
                                              ("Austria", "Glenmoor", GLENMOOR, p[1])))
            self.assertEqual((answer["name"], answer["lat"], answer["lon"], answer["country"]),
                             ("Fortville, Germany", *FORTVILLE, "Germany"))
            self.assertEqual([place["p"] for place in answer["places"]], list(p))

    def test_the_radius_is_the_models_own_made_a_little_wider(self):
        for stated, radius in ((40, 50.0), ("0.2", 0.2), (0.01, 0.1), (1000, 1250.0),
                               ("~40 km", 50.0),
                               (None, first.RADIUS_UNSTATED_KM), (0, first.RADIUS_UNSTATED_KM),
                               (-5, first.RADIUS_UNSTATED_KM), ("wide", first.RADIUS_UNSTATED_KM)):
            answer, _ = first.parse_look(look(("Germany", "Fortville", FORTVILLE, 0.9),
                                              radius=stated))
            self.assertEqual(answer["uncertainty_km"], radius, stated)


class RunCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.image = os.path.join(self.tmp, "q.jpg")
        Image.new("RGB", (640, 480), (90, 120, 160)).save(self.image)
        self.out = os.path.join(self.tmp, "agent")
        gpu = mock.patch("geochallenge.gpu.maybe_present", return_value=False)
        self.gpu = gpu.start()  # without one a run searches nothing by itself
        self.addCleanup(gpu.stop)
        lacks = mock.patch("geochallenge.util.lacks", return_value=False)
        self.lacks = lacks.start()  # all is installed
        self.addCleanup(lacks.stop)
        towns = mock.patch("geochallenge.util.geonames_cities", return_value=[
            [*FORTVILLE, "DE", "Fortville"], [*KELMORA, "DE", "Kelmora"]])
        towns.start()
        self.addCleanup(towns.stop)

    def agent(self, looker, brain=(), canned=None, prelude=(), events=None, **kwargs):
        def execute(tokens):
            if events is not None:
                events.append(tokens[0])
            return (canned or {}).get(tokens[0], {"ok": True})
        self.brain = Model(*brain, model="brain", events=events)
        return run_agent(self.image, self.out, max_steps=kwargs.pop("max_steps", 4), llm=self.brain,
                         registry=brain_registry(), prelude=prelude, execute=execute, vision=True,
                         looker=looker, **kwargs)

    def trace(self):
        with open(os.path.join(self.out, "trace.jsonl")) as handle:
            return [json.loads(line) for line in handle]


class TestFirstLookRun(RunCase):
    def test_the_model_looks_before_any_tool_and_its_answer_is_kept(self):
        events = []
        final = self.agent(Model(FORTVILLE_LOOK, events=events), prelude=("country", "exif"),
                           events=events)
        self.assertEqual(events, ["exif", "eyes", "country", "brain"])  # exif is local and free
        self.assertEqual((final["verdict"], final["location"]["lat"], final["location"]["lon"]),
                         ("LEAD", *FORTVILLE))
        self.assertEqual(final["location"]["name"], "Fortville, Germany")
        self.assertEqual(final["location"]["uncertainty_km"], 125.0)
        self.assertEqual((final["estimate"]["model"], final["estimate"]["clues"]),
                         ("eyes", ["yellow road signs"]))
        self.assertAlmostEqual(final["brain_cost_usd"], 0.02)  # the look and the brain
        with open(os.path.join(self.out, first.ESTIMATE_FILE)) as handle:
            self.assertEqual(json.load(handle), final["estimate"])
        self.assertIn("estimate", [entry.get("phase") for entry in self.trace()])
        with open(os.path.join(self.out, "REPORT.md"), encoding="utf-8") as handle:
            self.assertIn("- first look: Fortville, Germany 48.1,11.6 +/- 125", handle.read())

    def test_it_sees_the_cleaned_photo_and_only_the_question(self):
        exif = Image.Exif()
        exif[0x010F] = "Fortville Cameras"
        for size, shown in (((640, 480), (640, 480)), ((3200, 1600), (2576, 1288))):
            Image.new("RGB", size, (90, 120, 160)).save(self.image, exif=exif)
            model = Model(FORTVILLE_LOOK)
            self.agent(model)
            (call,) = model.calls
            (photo,) = call["attachments"]
            with Image.open(photo) as picture:  # every pixel the model reads, no metadata
                self.assertEqual((picture.size, dict(picture.getexif())), (shown, {}))
            self.assertEqual([message["content"] for message in call["messages"]],
                             [first.ESTIMATE_SYSTEM, first.ESTIMATE_PROMPT])
            self.assertEqual(self.brain.calls[0]["attachments"],
                             [os.path.join(self.out, "brain_view.jpg")])

    def test_the_brain_is_shown_the_places_and_the_next_tool(self):
        for stated, tool in ((5, None), (40, "scan IMAGE --area "), (500, None)):
            pair = look(("Germany", "Fortville", FORTVILLE, 0.5),
                        ("Germany", "Oakford", north(FORTVILLE, 60), 0.4), radius=stated)
            self.agent(Model(pair))
            prompt = self.brain.calls[0]["messages"][-1]["content"]
            shown = prompt[prompt.index("FIRST LOOK"):]
            self.assertIn("Fortville, Germany 48.1,11.6 +/- ", shown)
            self.assertIn("a site lead (corridor, verify, photospheres, ris match, solve) within "
                          f"{max(200, 1.25 * stated):g} km of a likely place", shown)
            self.assertEqual([name for name in ("solve", "scan") if f"`{name} IMAGE" in shown],
                             [tool.split()[0]] if tool else [], stated)
            if tool:  # the box is centred on the answer, and the solve gate lets it pass
                command = shown[shown.index(tool):].split("`")[0]
                south, west, north_edge, east = map(float, command.split()[3].split(","))
                self.assertAlmostEqual((south + north_edge) / 2, FORTVILLE[0], delta=0.001)
                self.assertAlmostEqual((west + east) / 2, FORTVILLE[1], delta=0.001)

    def test_an_old_look_does_not_stay_in_a_reused_folder(self):
        self.agent(Model(FORTVILLE_LOOK))
        self.agent(Model("no idea"))
        self.assertFalse(os.path.exists(os.path.join(self.out, first.ESTIMATE_FILE)))

    def test_without_a_look_the_run_goes_on_with_the_tools(self):
        for reply in (LLMError("down"), OSError("no such program"), "no idea"):
            final = self.agent(Model(reply))
            self.assertIsNone(final["estimate"])
            self.assertEqual((final["verdict"], len(self.brain.calls)), ("NONE", 1))
            self.assertTrue(final["no_look"])  # a person is told
            self.assertIn("estimate_error", [entry.get("phase") for entry in self.trace()])
            self.assertNotIn("FIRST LOOK", self.brain.calls[0]["messages"][-1]["content"])
        self.assertNotIn("no_look", self.agent(Model(FORTVILLE_LOOK)))

    def test_a_benchmark_asks_again_when_the_look_was_lost(self):
        # the brain may be another model, with quota left: without its look it is another test
        for reply, failed, quota in ((LLMQuotaError("weekly limit"), True, True),
                                     (LLMError("down"), True, False), ("no idea", False, False)):
            final = self.agent(Model(reply), brain=(NONE,))
            self.assertEqual(final["verdict"], "NONE")
            self.assertEqual((bool(llm_failure(final)), is_quota(llm_failure(final))),
                             (failed, quota), reply)

    def test_a_benchmark_sees_the_cost_and_the_tools_of_a_look(self):
        # a model with tools of its own may have read the original file: the run is no test
        self.agent(Model(FORTVILLE_LOOK, tools_used=["read"]), max_steps=0)
        stats = trace_stats(self.trace())
        self.assertEqual((stats["tools_used"], stats["trace_cost_usd"]), (["read"], 0.01))
        self.assertEqual(stats["llm_errors"], 0)
        for reply, cost in (("no idea", 0.02), (LLMError("down"), 0.01)):  # and the brain's call
            self.agent(Model(reply))  # the tools alone answered: not the same run
            stats = trace_stats(self.trace())
            self.assertEqual((stats["llm_errors"], stats["trace_cost_usd"]), (1, cost))
            self.assertEqual(stats["brain_calls"], 2 if reply == "no idea" else 1)  # it is down

    def test_a_run_that_rests_on_the_look_says_why_it_failed(self):
        down = self.agent(Model(LLMError("could not run it")), max_steps=0)
        self.assertEqual(down["verdict"], "NONE")
        self.assertIn("could not run it", down["thought"])
        self.assertEqual(llm_failure(down), down["thought"])  # a benchmark asks again
        mute = self.agent(Model("no idea"), max_steps=0)
        self.assertIn("no JSON object", mute["thought"])
        self.assertIsNone(llm_failure(mute))  # the model answered: that is a miss, not a failure
        self.assertEqual(trace_stats(self.trace())["brain_calls"], 1)

    def test_a_used_up_quota_leaves_the_photos_position_and_another_brain(self):
        gps = {"exif": {"gps": {"lat": KELMORA[0], "lon": KELMORA[1]}}}
        final = self.agent(Model(LLMQuotaError("limit", retry_after_s=3600)), max_steps=0,
                           prelude=("exif",), canned=gps)
        self.assertEqual((final["invalid"], final["retry_after_s"]), ("quota", 3600))
        self.assertEqual(final["location"]["lat"], KELMORA[0])
        # a weekly limit may hold for the look's model alone: the brain is asked
        final = self.agent(Model(LLMQuotaError("limit")), prelude=("country",))
        self.assertNotIn("invalid", final)
        self.assertEqual(len(self.brain.calls), 1)

    def test_no_brain_steps_still_give_the_answer(self):
        final = self.agent(Model(FORTVILLE_LOOK), max_steps=0)
        self.assertEqual((final["verdict"], final["location"]["lat"]), ("LEAD", FORTVILLE[0]))
        self.assertEqual(self.brain.calls, [])

    def test_repeating_a_place_of_the_look_moves_nothing(self):
        second, suburb = north(FORTVILLE, 40), north(FORTVILLE, 8)
        reply = look(("Germany", "Fortville", FORTVILLE, 0.35),
                     ("Germany", "Kelmora", second, 0.33))
        canned = {"geocode-name": {"hits": [{"name": "Fortville Nord", "lat": suburb[0],
                                             "lon": suburb[1]}]}}
        ask = json.dumps({"thought": "t", "command": 'geocode-name "Fortville Nord"'})
        for point in (FORTVILLE, second):
            done = json.dumps({"thought": "t", "done": True, **claim(point)})
            final = self.agent(Model(reply), [ask, done], canned=canned)
            self.assertEqual((final["location"]["lat"], final["location"]["lon"]), FORTVILLE)

    def test_the_position_of_another_photo_is_not_this_photos(self):
        gps = {"exif": {"gps": {"lat": KELMORA[0], "lon": KELMORA[1]}}}
        ask = json.dumps({"thought": "t", "command": "exif OUT/reference.jpg"})
        final = self.agent(Model(FORTVILLE_LOOK), [ask, NONE], canned=gps)
        self.assertEqual(final["location"]["lat"], FORTVILLE[0])

    def test_a_look_ends_with_the_runs_time(self):
        model = Model(FORTVILLE_LOOK)
        model.deadline = None
        before = time.time()
        self.agent(model, max_seconds=500)
        self.assertAlmostEqual(model.deadline, before + 500, delta=5)

    def test_a_place_without_a_probability_is_no_country(self):
        reply = look(("Germany", "Fortville", FORTVILLE, 0.5), ("Austria", "Glenmoor", GLENMOOR, 0))
        final = self.agent(Model(reply))
        self.assertEqual([row["country"] for row in final["region"]["table"]], ["Germany"])

    def test_the_tools_own_answer_does_not_rest_on_the_look(self):
        margin = {"kind": "site_margin", "place": "x", "country": "Austria",
                  "lat": GLENMOOR[0], "lon": GLENMOOR[1]}
        cyprus = {"country": {"top": [{"country": "Cyprus", "prob": 0.5}]}}
        with mock.patch("geochallenge.agent.loop.evidence_from",
                        side_effect=lambda command, *_a, **_k:
                        [dict(margin)] if command.startswith("sites") else []):
            final = self.agent(Model(FORTVILLE_LOOK), canned=cyprus,
                               prelude=("country", "sites"))
        self.assertNotEqual((final["prelude_final"]["location"] or {}).get("lat"), GLENMOOR[0])

    def test_the_countries_named_lead_the_region_table(self):
        canned = {"country": {"top": {"q.jpg": [
            {"country": "Cyprus", "prob": 0.9, "lat": 35.0, "lon": 33.0}]}}}
        final = self.agent(Model(FORTVILLE_LOOK), canned=canned, prelude=("country",))
        self.assertEqual(final["region"]["country"], "Germany")
        self.assertEqual({entry["country"]: entry["sources"] for entry in final["region"]["table"]},
                         {"Germany": ["look"], "Austria": ["look"], "Cyprus": ["country"]})
        self.assertEqual(final["region"]["agreement"], "first look's top country")
        # what the prelude's tools say alone stays what they say
        self.assertEqual(final["prelude_final"]["location"]["lat"], 35.0)

    def test_the_look_does_not_crowd_out_the_country_model(self):
        named = [(country, "town", (10.0 + n, 10.0), 0.15) for n, country in enumerate(
            ("Germany", "Austria", "France", "Croatia", "Italy", "Greece"))]
        rows = first.region_rows(first.parse_look(look(*named))[0])
        rows.append({"source": "country", "country": "Cyprus", "weight": 0.5, "prob": 0.5})
        rows += [{"source": "sites", "country": country, "weight": 0.5, "site": "x"}
                 for country in ("Cyprus", "Greece", "Iceland")]
        region = consensus(rows)
        self.assertEqual([item["country"] for item in region["rejected"]], ["Iceland"])

    def test_country_names_match_with_and_without_accents(self):
        for name, known in (("Aland Islands", "\u00c5land Islands"),
                            ("Saint Barth\u00e9lemy", "Saint Barthelemy"),
                            ("The Netherlands", "Netherlands"), ("The Gambia", "Gambia"),
                            ("Bosnia & Herzegovina", "Bosnia and Herzegovina")):
            self.assertEqual(canon_country(name), canon_country(known), name)
            self.assertIsNotNone(canon_country(name))

    def test_a_claim_that_copies_the_look_keeps_its_radius(self):
        wide = look(("Germany", "Fortville", FORTVILLE, 0.5), radius=400)
        geocoded = {"hits": [{"name": "Oakford", "lat": FORTVILLE[0] + 0.2, "lon": FORTVILLE[1]}]}
        command = json.dumps({"thought": "t", "command": "geocode-name Oakford"})
        for radius in ({}, {"radius_km": 5}):  # the tool's point 22 km off is not what it meant
            done = json.dumps({"thought": "t", "done": True, **claim(FORTVILLE, **radius)})
            final = self.agent(Model(wide), brain=(command, done),
                               canned={"geocode-name": geocoded})
            self.assertEqual(final["location"]["lat"], FORTVILLE[0])
            self.assertEqual(final["location"]["uncertainty_km"],
                             final["estimate"]["uncertainty_km"])
            self.assertGreater(final["location"]["uncertainty_km"], 300)

    def test_a_confirmed_place_beats_the_look_at_any_distance(self):
        solve = {"verdict": "FOUND", "top": {"lat": KELMORA[0], "lon": KELMORA[1]}}
        command = json.dumps({"thought": "t",
                              "command": "solve IMAGE --bbox 52.45,13.35,52.55,13.45"})
        done = json.dumps({"thought": "t", "done": True, **claim(KELMORA, "CONFIRMED")})
        final = self.agent(Model(FORTVILLE_LOOK), brain=(command, done), canned={"solve": solve})
        self.assertEqual((final["verdict"], final["location"]["lat"]), ("CONFIRMED", KELMORA[0]))


class TestSearchAroundTheLook(RunCase):
    """Sure of the area, the run itself matches the Street View around the look's answer."""
    SURE = look(("Germany", "Fortville", FORTVILLE, 0.9), radius=20)
    NOTHING = {"solve": {"verdict": "NONE", "top": None}}

    def setUp(self):
        super().setUp()
        self.gpu.return_value = True

    def solves(self):
        return [entry for entry in self.trace()
                if str(entry.get("command", "")).startswith("solve")]

    def test_the_solve_runs_before_the_brain_and_costs_no_step(self):
        events = []
        own = json.dumps({"thought": "t", "command": "solve IMAGE --bbox 48.3,11.5,48.4,11.6"})
        final = self.agent(Model(self.SURE), brain=(own,), canned=self.NOTHING,
                           prelude=("country",), events=events)
        self.assertEqual(events, ["country", "solve", "brain", "solve", "brain"])
        automatic = self.solves()[0]
        self.assertEqual(automatic["phase"], "derived")
        self.assertIn("--near=48.10000,11.60000", automatic["command"])
        prompt = self.brain.calls[0]["messages"][-1]["content"]  # the brain sees its result
        self.assertIn("--near=48.10000,11.60000", prompt)
        self.assertEqual((final["verdict"], final["steps"]), ("LEAD", 3))

    def test_a_find_ends_the_run(self):
        spot = north(FORTVILLE, 1)
        found = {"solve": {"verdict": "FOUND", "top": {"lat": spot[0], "lon": spot[1]}}}
        for address in ("Mill Lane, Fortville", None):  # no reply: the nearest town names it
            final = self.agent(Model(self.SURE), canned=found,
                               reverse_geocoder=lambda lat, lon: address)
            self.assertEqual((final["verdict"], final["location"]["lat"]), ("CONFIRMED", spot[0]))
            self.assertEqual(final["location"]["name"], address or "near Fortville (DE)")
            self.assertEqual((len(self.solves()), self.brain.calls), (1, []))
            # a benchmark drops a run in which no model was asked
            self.assertEqual(trace_stats(self.trace())["brain_calls"], 1)

    def test_a_lead_does_not_end_it(self):
        spot = north(FORTVILLE, 1)
        top = {"lat": spot[0], "lon": spot[1]}
        half = {"solve": {"verdict": "LEAD", "rivals_unscored": True, "top": top}}
        final = self.agent(Model(self.SURE), canned=half)
        self.assertEqual((final["verdict"], final["location"]["lat"]), ("LEAD", spot[0]))
        self.assertEqual(len(self.brain.calls), 1)

    def test_it_is_left_out_where_it_cannot_help(self):
        unsure = look(("Germany", "Fortville", FORTVILLE, 0.9), radius=60)
        gps = {"exif": {"gps": {"lat": KELMORA[0], "lon": KELMORA[1]}}}
        for why, reply, more in (
                ("the look is unsure", unsure, {}),
                ("quick", self.SURE, {"max_steps": 0}),
                ("the photo says where", self.SURE, {"prelude": ("exif",), "canned": gps}),
                ("too little time", self.SURE, {"max_seconds": 500})):
            self.agent(Model(reply), **more)
            self.assertEqual(self.solves(), [], why)
        self.agent(Model(self.SURE), brain=(LLMQuotaError("weekly limit"),), inventory=True)
        self.assertEqual(self.solves(), [], "the run ended at the inventory")
        self.gpu.return_value = False  # hours on a processor
        for reply, told in ((self.SURE, True), (unsure, False)):
            final = self.agent(Model(reply))
            self.assertEqual(self.solves(), [])
            self.assertEqual("NVIDIA GPU" in final.get("no_search", ""), told)
        self.assertNotIn("no_search", self.agent(Model(self.SURE), max_steps=0))  # quick
        own = json.dumps({"thought": "t", "command": "solve IMAGE --bbox 48.0,11.5,48.1,11.6"})
        for bbox, told in (("48.0,11.5,48.11,11.61", False), ("48.2,11.5,48.3,11.6", True)):
            final = self.agent(Model(self.SURE), brain=(own,), canned={  # by the brain itself
                "solve": {"verdict": "NONE", "top": None, "bbox": bbox}})
            self.assertEqual("no_search" in final, told)

    def test_a_search_that_failed_is_told(self):
        """Else it looks like one that found nothing."""
        for result, told in (({"error": "request failed after 5 attempts"}, True),
                             ({"error": "stopped early", "verdict": "LEAD"}, False),
                             ({"verdict": "NONE"}, False)):
            final = self.agent(Model(self.SURE), canned={"solve": result})
            self.assertEqual(final.get("no_search"), "the Street View around the look could not "
                             "be searched: request failed after 5 attempts" if told else None)

    def test_what_is_not_installed_is_told(self):
        self.gpu.return_value = self.lacks.return_value = True  # a GPU, but no setup.sh
        unsure = look(("Germany", "Fortville", FORTVILLE, 0.9), radius=60)
        gps = {"exif": {"gps": {"lat": KELMORA[0], "lon": KELMORA[1]}}}
        for reply, more, told in ((self.SURE, {}, True), (unsure, {}, True),
                                  (self.SURE, {"max_steps": 0}, False),  # quick
                                  (self.SURE, {"prelude": ("exif",), "canned": gps}, False)):
            final = self.agent(Model(reply), **more)
            self.assertEqual(self.solves(), [])
            self.assertEqual("`bash setup.sh`" in final.get("no_search", ""), told, more)

    def test_a_solve_stops_before_the_runs_clock_does(self):
        # cut by the alarm it would return nothing: a place already on top would be lost
        seen = {}

        def tile_solve(image, bbox, session, cache=None, deadline=None, near=None):
            seen.update(bbox=bbox, near=near, seconds=deadline - time.time())
            return {"verdict": "NONE"}
        with mock.patch("geochallenge.tilesolve.run", tile_solve), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession"), \
                mock.patch.object(cli, "_check_engine"), \
                contextlib.redirect_stdout(io.StringIO()):
            command = ["solve", self.image, "--near=48.1,11.6", "--out", self.out]
            for limit, expected in ((None, cli.SOLVE_BUDGET_S), (5000, cli.SOLVE_BUDGET_S),
                                    (400, 400 - cli.REPORT_S)):
                with time_limit(limit):
                    self.assertEqual(cli.main(command), 0)
                self.assertAlmostEqual(seen["seconds"], expected, delta=5)
        self.assertEqual((seen["bbox"], seen["near"]),
                         ("48.04010,11.54010,48.15990,11.65990", (48.1, 11.6)))

    def test_a_box_is_searched_as_it_was_given(self):
        with mock.patch("geochallenge.tilesolve.run", return_value={"verdict": "NONE"}) as run, \
                mock.patch("geochallenge.clues.deepmatch.MatchSession"), \
                mock.patch.object(cli, "_check_engine"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["solve", self.image, "--bbox=48.04,11.54,48.16,11.66",
                                       "--out", self.out]), 0)
        self.assertEqual((run.call_args.args[1], run.call_args.kwargs["near"]),
                         ("48.04,11.54,48.16,11.66", None))

    def test_the_skyline_searches_need_a_box(self):
        for option in (["--crest"], ["--landmark", "48.1,11.6"]):
            args = cli.build_parser().parse_args(
                ["solve", self.image, "--near=48.1,11.6", *option, "--out", self.out])
            self.assertIn("--bbox", args.func(args)[0]["error"], option)
        nowhere = cli.build_parser().parse_args(["solve", self.image, "--out", self.out])
        self.assertIn("needs --bbox or --near", nowhere.func(nowhere)[0]["error"])

    def test_a_point_that_is_no_place_is_refused(self):
        # --near=95,10 asked for a tile beyond the pole until the time ran out, and
        # --near=12.5,200 came back as a NONE like any searched tile
        with mock.patch("geochallenge.tilesolve.run", side_effect=AssertionError("searched")):
            for point in ("12.5", "1,2,3", "12.5,abc", "95,10", "12.5,200", "nan,10"):
                args = cli.build_parser().parse_args(
                    ["solve", self.image, f"--near={point}", "--out", self.out])
                self.assertIn(f"--near {point!r} is not", args.func(args)[0]["error"])


class TestWhatReplacesTheLook(unittest.TestCase):
    def setUp(self):
        self.estimate = {**first.parse_look(FORTVILLE_LOOK)[0], "uncertainty_km": 60.0}

    def final(self, claimed, evidence=(), points=(), tools=None):
        return validate_final(claimed, list(evidence), [], region=consensus([]),
                              points=list(points), point_tools=tools or {},
                              estimate=self.estimate)

    def answer(self, final):
        self.assertEqual(final["verdict"], "LEAD")
        return final["location"]["lat"], final["location"]["lon"]

    def test_the_look_is_never_a_confirmation(self):
        final = self.final(claim(FORTVILLE, "CONFIRMED"), points=[FORTVILLE])
        self.assertEqual(self.answer(final), FORTVILLE)
        self.assertIn("without a machine-checkable check", final["missing"])

    def test_none_becomes_the_look(self):
        self.assertEqual(self.answer(self.final({"verdict": "NONE"})), FORTVILLE)

    def test_a_site_lead_replaces_it_only_where_the_look_allows(self):
        for kind in ("verify_lead", "corridor_lead", "photosphere_lead", "ris_match_lead"):
            for km, wins in ((150, True), (250, False)):
                point = north(FORTVILLE, km)
                record = {"kind": kind, "place": "x", "lat": point[0], "lon": point[1]}
                for final in (self.final({"verdict": "LEAD"}, [record]),
                              budget_final([record], [], consensus([]), self.estimate)):
                    self.assertEqual(self.answer(final), point if wins else FORTVILLE, (kind, km))

    def test_a_site_lead_beside_another_likely_place_counts(self):
        point = north(GLENMOOR, -190)  # 283 km from the answer, 190 km from the second place
        record = {"kind": "verify_lead", "place": "x", "lat": point[0], "lon": point[1]}
        self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])), point)
        self.estimate["places"] = [dict(place, p=0.05) if place["place"] == "Glenmoor" else place
                                   for place in self.estimate["places"]]
        self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])), FORTVILLE)

    def test_a_site_lead_at_the_answer_counts_when_no_place_was_likely(self):
        point = north(FORTVILLE, 2)
        record = {"kind": "corridor_lead", "place": "x", "lat": point[0], "lon": point[1]}
        self.estimate["places"] = [dict(place, p=0.09) for place in self.estimate["places"]]
        self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])), point)

    def test_a_wide_look_lets_a_lead_in_as_far_as_it_is_wide(self):
        self.estimate["uncertainty_km"] = 300.0
        for km, wins in ((290, True), (310, False)):
            point = north(FORTVILLE, km)
            record = {"kind": "verify_lead", "place": "x", "lat": point[0], "lon": point[1]}
            self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])),
                             point if wins else FORTVILLE, km)

    def test_two_confirmations_that_conflict_are_leads(self):
        near, far = north(FORTVILLE, 3), north(FORTVILLE, 4000)
        for order in ((near, far), (far, near)):
            records = [{"kind": "solver_found", "place": None, "lat": lat, "lon": lon}
                       for lat, lon in order]
            for claimed in ({"verdict": "LEAD"}, claim(far, "CONFIRMED"), claim(far)):
                final = self.final(claimed, records)
                self.assertEqual(self.answer(final), near, (order, claimed))
                self.assertLess(final["location"]["uncertainty_km"], 100)
            self.assertEqual(self.answer(budget_final(records, [], consensus([]),
                                                      self.estimate)), near)

    def test_a_solve_the_look_refuses_does_not_widen_the_answer(self):
        near, far = north(FORTVILLE, 5), north(FORTVILLE, 4000)
        final = self.final({"verdict": "LEAD"}, [
            {"kind": "photosphere_lead", "place": "x", "lat": near[0], "lon": near[1]},
            {"kind": "solver_found", "place": None, "lat": far[0], "lon": far[1],
             "rivals_unscored": True}])
        self.assertEqual(self.answer(final), near)
        self.assertLess(final["location"]["uncertainty_km"], 100)

    def test_weak_leads_never_replace_it(self):
        point = north(FORTVILLE, 20)
        for kind in ("site_margin", "named_place_ocr", "named_place_vlm", "corridor_ambiguous"):
            record = {"kind": kind, "place": "x", "lat": point[0], "lon": point[1]}
            final = self.final({"verdict": "LEAD"}, [record])
            self.assertEqual(self.answer(final), FORTVILLE, kind)

    def test_a_claim_refines_it_inside_its_radius_only(self):
        for km, wins in ((50, True), (70, False)):
            point = north(FORTVILLE, km)
            final = self.final(claim(point), points=[point], tools={point: {"geocode-name"}})
            self.assertEqual(self.answer(final), point if wins else FORTVILLE, km)

    def test_a_claim_moves_the_point_but_not_the_certainty(self):
        point = north(FORTVILLE, 20)
        for look, radius, stated in ((60.0, None, 60.0), (60.0, 5, 60.0), (60.0, 300, 300.0),
                                     (21.0, None, 21.0)):
            self.estimate["uncertainty_km"] = look
            final = self.final(claim(point, radius_km=radius), points=[point],
                               tools={point: {"geocode-name"}})
            self.assertEqual(self.answer(final), point)
            self.assertEqual(final["location"]["uncertainty_km"], stated, (look, radius))

    def test_a_region_hint_does_not_refine_it(self):
        point = north(FORTVILLE, 20)
        for tools in ({"country", "scan"}, {"first look"}):
            final = self.final(claim(point), points=[point], tools={point: tools})
            self.assertEqual(self.answer(final), FORTVILLE)

    def test_a_confirmed_record_the_brain_calls_a_lead_still_wins(self):
        record = {"kind": "solver_found", "place": None, "lat": KELMORA[0], "lon": KELMORA[1]}
        self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])), KELMORA)

    def test_an_unconfirmed_solve_is_a_lead_like_the_others(self):
        record = {"kind": "solver_found", "place": None, "lat": KELMORA[0], "lon": KELMORA[1],
                  "rivals_unscored": True}
        self.assertEqual(self.answer(self.final({"verdict": "LEAD"}, [record])), FORTVILLE)


class TestTheAnswersName(unittest.TestCase):
    def test_a_claim_names_only_the_place_it_lies_at(self):
        verified = {"kind": "verify_lead", "place": "Kelmora", "lat": KELMORA[0],
                    "lon": KELMORA[1]}
        for point, name in ((FORTVILLE, "Kelmora"), (north(KELMORA, 2), "Oakford"),
                            (None, "Oakford")):
            claimed = claim(point or KELMORA, name="Oakford")
            if not point:  # a name alone
                claimed["location"] = {"name": "Oakford"}
            location = validate_final(claimed, [verified], [])["location"]
            self.assertEqual((location["name"], location["lat"]), (name, KELMORA[0]))


class TestPhotoGps(RunCase):
    GPS = {"gps": {"lat": KELMORA[0], "lon": KELMORA[1]}}

    def test_the_photos_own_position_is_the_answer_and_a_lead(self):
        ask = mock.Mock(return_value="Mill Lane, Kelmora")
        for steps, name in ((0, "near Kelmora (DE)"),  # --quick asks no server
                            (4, "Mill Lane, Kelmora")):
            final = self.agent(Model(FORTVILLE_LOOK), canned={"exif": self.GPS},
                               prelude=("exif",), max_steps=steps, reverse_geocoder=ask)
            self.assertEqual((final["verdict"], final["location"]["lat"]), ("LEAD", KELMORA[0]))
            self.assertLess(final["location"]["uncertainty_km"], 1)
            self.assertEqual(final["location"]["name"], name)
            if not steps:  # printed after "still missing:"
                self.assertEqual(final["missing"], "an independent check")
        self.assertEqual(ask.call_count, 1)
        final = self.agent(Model(FORTVILLE_LOOK), reverse_geocoder=ask)  # it has a name
        self.assertEqual((final["location"]["name"], ask.call_count), ("Fortville, Germany", 1))

    def test_a_name_that_does_not_come_holds_nothing_up(self):
        began = time.time()
        with mock.patch.object(loop, "NAME_LOOKUP_S", 0.2):
            final = self.agent(Model(FORTVILLE_LOOK), canned={"exif": self.GPS},
                               prelude=("exif",), reverse_geocoder=lambda lat, lon: time.sleep(9))
        self.assertEqual(final["location"]["lat"], KELMORA[0])
        self.assertEqual(final["location"]["name"], "near Kelmora (DE)")
        self.assertLess(time.time() - began, 5)

    def test_it_is_found_whatever_the_photo_is_called(self):
        folder = os.path.join(self.tmp, "Jane's photos")
        os.mkdir(folder)
        self.image = shutil.copy(self.image, os.path.join(folder, 'IMG "1".jpg'))
        asked = []

        def execute(tokens):
            asked.append(tokens)
            return self.GPS
        final = run_agent(self.image, self.out, max_steps=0, llm=Model(),
                          registry=brain_registry(), prelude=("exif",), execute=execute,
                          vision=True, looker=Model(FORTVILLE_LOOK))
        self.assertEqual(asked, [["exif", self.image]])
        self.assertEqual(final["location"]["lat"], KELMORA[0])

    def test_a_claim_elsewhere_neither_names_nor_widens_it(self):
        records = evidence_from("exif q.jpg", self.GPS)
        for claimed, name in ((FORTVILLE, None), (KELMORA, "Kelmora station")):
            final = validate_final(claim(claimed, name="Kelmora station"), records, [],
                                   points=[claimed], point_tools={claimed: {"geocode-name"}})
            self.assertEqual((final["location"]["lat"], final["location"]["name"],
                              final["location"]["uncertainty_km"]), (KELMORA[0], name, 0.1))

    def test_the_brain_is_not_sent_to_the_looks_place(self):
        self.agent(Model(FORTVILLE_LOOK), canned={"exif": self.GPS}, prelude=("exif",))
        prompt = self.brain.calls[0]["messages"][-1]["content"]
        self.assertIn("[photo_gps]", prompt)
        self.assertNotIn("FIRST LOOK", prompt)

    def test_a_position_that_cannot_be_read_is_none(self):
        path = os.path.join(self.tmp, "gps.jpg")
        for refs, point in ((("S", "E"), {"lat": -33.85, "lon": 151.2}), ((None, None), {}),
                            (("S\0", "e"), {"lat": -33.85, "lon": 151.2})):
            tags = Image.Exif()
            tags.get_ifd(0x8825).update({key: value for key, value in (
                (1, refs[0]), (2, (33.0, 51.0, 0.0)), (3, refs[1]), (4, (151.0, 12.0, 0.0)))
                if value})
            Image.new("RGB", (8, 8)).save(path, exif=tags)
            gps = read_exif(path).get("gps") or {}
            self.assertEqual({key: gps[key] for key in ("lat", "lon") if key in gps}, point, refs)
        nothing = IFDRational(0, 0)  # what a camera writes that sees no satellite
        for lat, lon, stamp in (((52, 30), (13, 24), None), (52.5, 13.4, None),
                                ((52, 30, 0, 0), (13, 24, 0, 0), None),
                                ((nothing,) * 3, (nothing,) * 3, None),
                                ((52.0, 30.0, 0.0), (13.0, 24.0, 0.0), 14.5)):
            tags = Image.Exif()
            tags[0x0110] = "Camera"
            tags.get_ifd(0x8825).update({1: "N", 2: lat, 3: "E", 4: lon,
                                         **({7: stamp} if stamp else {})})
            Image.new("RGB", (8, 8)).save(path, exif=tags)
            found = read_exif(path)  # the rest is told all the same
            self.assertEqual((found["size"], found["camera_model"]), ([8, 8], "Camera"))
            self.assertEqual("lat" in (found.get("gps") or {}), stamp is not None, found)
            self.assertNotIn("NaN", json.dumps(found))

    def test_what_a_phone_writes_beside_the_position(self):
        path, tags = os.path.join(self.tmp, "gps.jpg"), Image.Exif()
        tags.get_ifd(0x8825).update({1: "N", 2: (52.0, 30.0, 0.0), 3: "E", 4: (13.0, 24.0, 0.0),
                                     6: 35.5, 7: (14.0, 5.0, 9.0), 16: "M", 17: 123.4,
                                     29: "2026:08:02"})
        Image.new("RGB", (8, 8)).save(path, exif=tags)
        gps = read_exif(path)["gps"]
        self.assertEqual((gps["altitude_m"], gps["img_direction"], gps["img_direction_ref"],
                          gps["gps_datetime"]), (35.5, 123.4, "M", "2026-08-02 14:05 UTC"))

    def test_a_tag_that_cannot_be_read_does_not_lose_the_position(self):
        path = os.path.join(self.tmp, "gps.jpg")
        nothing = IFDRational(0, 0)
        for photo, place in (({0xA405: 0}, {}),  # 0 mm: not known
                             ({0x920A: 0.0, 0xA20E: 3000.0, 0xA210: 2}, {}),
                             ({}, {7: (nothing,) * 3}), ({}, {6: nothing, 17: nothing})):
            tags = Image.Exif()
            tags.get_ifd(0x8769).update(photo)
            tags.get_ifd(0x8825).update({1: "N", 2: (52.0, 30.0, 0.0), 3: "E",
                                         4: (13.0, 24.0, 0.0), **place})
            Image.new("RGB", (8, 8)).save(path, exif=tags)
            found = read_exif(path)
            self.assertEqual((found["gps"]["lat"], found["gps"]["lon"]), KELMORA)
            self.assertNotIn("NaN", json.dumps(found))

    def test_an_empty_or_zero_position_is_none(self):
        for gps in ({}, {"lat": 48.0}, {"lat": 0.0, "lon": 0.0}, None, {"lat": 95.0, "lon": 11.0},
                    {"lat": 48.0, "lon": 190.0}):
            self.assertEqual(evidence_from("exif q.jpg", {"gps": gps}), [])

    def test_a_confirmed_place_beats_it(self):
        records = evidence_from("exif q.jpg", self.GPS)
        solve = {"kind": "solver_found", "place": None, "lat": 48.0, "lon": 11.0}
        self.assertEqual(budget_final([*records, solve], [])["location"]["lat"], 48.0)
        final = validate_final(claim(KELMORA), [*records, solve], [], points=[KELMORA],
                               point_tools={KELMORA: {"exif"}})  # whatever the brain says
        self.assertEqual(final["location"]["lat"], 48.0)
        lead = {**solve, "rivals_unscored": True}  # not so a solve that is only a lead
        self.assertEqual(budget_final([*records, lead], [])["location"]["lat"], KELMORA[0])
        look_ = {**first.parse_look(FORTVILLE_LOOK)[0], "uncertainty_km": 60.0}
        rival = {"kind": "verify_pair", "place": "Glenmoor", "lat": GLENMOOR[0], "lon": GLENMOOR[1]}
        for pair in ([solve, rival], [rival, solve]):  # of two that conflict none stands
            for estimate in (None, look_):
                final = budget_final([*records, *pair], [], estimate=estimate)
                self.assertEqual((final["verdict"], final["location"]["lat"]),
                                 ("LEAD", KELMORA[0]))
        named = validate_final(claim(GLENMOOR, "CONFIRMED"), [*records, solve, rival], [])
        self.assertEqual((named["verdict"], named["location"]["lat"]), ("LEAD", GLENMOOR[0]))


class TestHint(RunCase):
    def test_what_the_person_knows_reaches_the_look_and_the_brain(self):
        eyes = Model(FORTVILLE_LOOK)
        self.agent(eyes, hint="  a holiday in\nKelmora, 1995 ")
        self.assertEqual(eyes.calls[0]["messages"][-1]["content"], first.ESTIMATE_PROMPT
                         + "\nThe person asking knows this about it: a holiday in Kelmora, 1995")
        self.assertIn("THE PERSON ASKING KNOWS (a lead, never a confirmation): a holiday in "
                      "Kelmora, 1995\n", self.brain.calls[0]["messages"][-1]["content"])

    def test_without_one_nothing_is_said(self):
        for nothing in (None, " "):
            eyes = Model(FORTVILLE_LOOK)
            self.agent(eyes, hint=nothing)
            self.assertEqual(eyes.calls[0]["messages"][-1]["content"], first.ESTIMATE_PROMPT)
            self.assertNotIn("PERSON ASKING", self.brain.calls[0]["messages"][-1]["content"])


class TestSeveralPhotos(RunCase):
    """More photos of the same place: every one is looked at, the tools work on the first."""

    def setUp(self):
        super().setUp()
        self.others = [os.path.join(self.tmp, name) for name in ("b.jpg", "c.jpg")]
        for path, size in zip(self.others, ((300, 200), (200, 300))):
            Image.new("RGB", size, (200, 40, 40)).save(path)

    def sizes(self, call):
        shown = []
        for path in call["attachments"]:
            with Image.open(path) as picture:
                shown.append(picture.size)
        return shown

    def test_the_look_sees_all_of_them_in_one_question(self):
        eyes = Model(FORTVILLE_LOOK)
        self.agent(eyes, others=self.others)
        (call,) = eyes.calls
        self.assertEqual(self.sizes(call), [(640, 480), (300, 200), (200, 300)])
        question = call["messages"][-1]["content"]
        self.assertTrue(question.startswith("Where were these 3 pictures taken? They show one "
                                            "place in different directions. Give your best guess"))
        self.assertEqual(question[question.index("Answer with JSON"):],
                         first.ESTIMATE_PROMPT[first.ESTIMATE_PROMPT.index("Answer with JSON"):])

    def test_the_brain_sees_the_others_once_and_may_look_again(self):
        self.agent(Model(FORTVILLE_LOOK), others=self.others, inventory=True, brain=(
            "{}", json.dumps({"thought": "x", "command": "look OUT/photos/2.jpg"}), NONE))
        inventory, opening, second = self.brain.calls[:3]
        for call in (inventory, opening):
            self.assertEqual(self.sizes(call), [(640, 480), (300, 200), (200, 300)])
        self.assertIn("2. another photo of the same place: OUT/photos/2.jpg",
                      opening["messages"][-1]["content"])
        self.assertEqual(self.sizes(second), [(640, 480), (300, 200)])  # only the one it asked for


class TestLocateCommand(RunCase):
    def locate(self, *options, replies=(FORTVILLE_LOOK,), command="locate"):
        streams = [mock.Mock(returncode=0, stderr="", stdout=json.dumps(
            {"type": "result", "result": reply, "total_cost_usd": 0.01})) for reply in replies]
        printed = io.StringIO()
        with mock.patch("geochallenge.agent.llm.subprocess.run", side_effect=streams) as run, \
                mock.patch("geochallenge.agent.llm.ClaudeCodeLLM._workdir",
                           return_value=self.tmp), \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp,
                                             "CLAUDE_BIN": sys.executable}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main([command, self.image, *options])
        models = [call.args[0][call.args[0].index("--model") + 1] for call in run.call_args_list]
        return status, models, printed.getvalue()

    def test_its_help_says_what_it_is_not_for(self):
        with contextlib.redirect_stdout(io.StringIO()) as shown, self.assertRaises(SystemExit):
            cli.main(["locate", "--help"])
        self.assertIn("Not for a GeoGuessr round that is still open",
                      " ".join(shown.getvalue().split()))

    def test_quick_asks_sonnet_once_and_prints_the_place(self):
        status, models, text = self.locate("--quick")
        self.assertEqual((status, models), (0, ["sonnet"]))
        self.assertIn("LEAD: Fortville, Germany 48.100000,11.600000 +/- 125 km", text)

    def test_the_whole_command_runs_its_tools_and_both_models(self):
        self.gpu.return_value = True
        self.image = shutil.copy(self.image, os.path.join(self.tmp, "my photo.jpg"))
        folder = os.path.join(self.tmp, "my folder")

        def tool(_self, tokens):
            cli.build_parser().parse_args(tokens)  # a space in a path must not split it
            ran.append(tokens[0])
            return {"ok": True}
        for options, tools, asked in (
                ([], ["exif", "country", "ocr", "ris", "solve"], 2),  # inventory, first step
                (["--quick"], ["exif"], 0),  # nothing leaves for a search site
                (["--max-seconds", "900"], ["exif", "country", "ocr", "ris", "solve"], 2)):
            brain, eyes, ran = Model(), Model(TestSearchAroundTheLook.SURE), []
            with mock.patch("geochallenge.agent.make_llm", side_effect=[brain, eyes]), \
                    mock.patch.object(loop.Executor, "run", tool), \
                    mock.patch.object(loop, "_prelude_skip_reason", return_value=None), \
                    mock.patch.dict(os.environ, {"CLAUDE_BIN": sys.executable}), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, \
                    contextlib.redirect_stderr(io.StringIO()):
                status = cli.main(["locate", self.image, "--out", folder, *options])
            self.assertEqual((status, [name for name in ran if name != "lens"]), (0, tools))
            self.assertEqual((len(eyes.calls), len(brain.calls)), (1, asked), options)
            self.assertIn("LEAD: Fortville, Germany", printed.getvalue())
            os.remove(os.path.join(folder, "final.json"))  # each run wrote it there

    def test_a_photo_stored_sideways_keeps_its_own_position(self):
        tags = Image.Exif()
        tags[0x0112] = 6  # the upright copy that other commands get has no position
        tags.get_ifd(0x8825).update({1: "N", 2: (52.0, 30.0, 0.0), 3: "E", 4: (13.0, 24.0, 0.0)})
        Image.new("RGB", (64, 48)).save(self.image, exif=tags)
        self.assertIn("LEAD: near Kelmora (DE) 52.500000,13.400000 +/- 0.1 km",
                      self.locate("--quick")[2])

    def looked_at(self, *photos, options=("--quick",)):
        eyes = Model(FORTVILLE_LOOK)
        with mock.patch("geochallenge.agent.make_llm", return_value=eyes), \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp}), \
                contextlib.redirect_stdout(io.StringIO()) as printed, \
                contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(["locate", *photos, *options])
        sizes = []
        for path in eyes.calls[0]["attachments"] if eyes.calls else []:
            with Image.open(path) as picture:
                sizes.append(picture.size)
        return status, sizes, printed.getvalue()

    def panorama(self, exif=None):
        width = 4000
        level = [int(100 + 90 * math.sin(2 * math.pi * x / width)) for x in range(width)]
        strip = Image.new("L", (width, 1))
        strip.putdata(level)
        whole = strip.resize((width, width // 2))
        whole.paste(strip.resize((width, width // 4)).point(lambda value: value + 60))  # the sky
        path = os.path.join(self.tmp, "panorama.jpg")
        whole.convert("RGB").save(path, **({} if exif is None else {"exif": exif}))
        return path

    def test_several_photos_and_panoramas_make_one_question(self):
        other = os.path.join(self.tmp, "other.jpg")
        Image.new("RGB", (300, 200)).save(other)
        four = [(1120, 840)] * 4
        for photos, shown in (((self.image, other), [(640, 480), (300, 200)]),
                              ((self.panorama(),), four),
                              ((self.image, self.panorama()), [(640, 480), *four])):
            status, sizes, text = self.looked_at(*photos)
            self.assertEqual((status, sizes), (0, shown))
            self.assertIn("LEAD: Fortville, Germany", text)
            with open(re.search(r"page: (.+)", text)[1], encoding="utf-8") as page:
                self.assertEqual(page.read().count('<img alt="photo '), len(shown))
        status, sizes, text = self.looked_at(self.panorama(), self.panorama(), self.image)
        self.assertEqual((status, sizes), (1, []))
        self.assertIn("at most 8 pictures", text)

    def at(self, lat, lon, name):
        tags = Image.Exif()
        tags.get_ifd(0x8825).update({1: "N", 2: (lat, 0.0, 0.0), 3: "E", 4: (lon, 0.0, 0.0)})
        path = os.path.join(self.tmp, name)
        Image.new("RGB", (300, 200)).save(path, exif=tags)
        return path

    def test_the_position_in_any_of_the_photos_counts(self):
        there, near = self.at(52, 13, "there.jpg"), self.at(52, 13.005, "near.jpg")
        for photos, shown in (((self.image, there), [(300, 200), (640, 480)]),
                              ((self.image, near, there), [(300, 200)] * 2 + [(640, 480)])):
            status, sizes, text = self.looked_at(*photos)
            self.assertEqual((status, sizes), (0, shown))
            self.assertRegex(text, r"LEAD: 6\d km from Kelmora \(DE\) 52\.000000,13\.00")
        no_fix = self.at(0, 0, "no fix.jpg")  # what some cameras write without one
        self.assertIn("52.000000,13.000000 +/- 0.1 km", self.looked_at(no_fix, there)[2])
        elsewhere = self.at(48, 11, "elsewhere.jpg")
        status, sizes, text = self.looked_at(self.image, there, elsewhere)
        self.assertEqual((status, sizes), (1, []))
        self.assertRegex(text, r"4\d\d\.\d km apart.*photos of one place")
        south, north_ = self.at(51.993, 13, "south.jpg"), self.at(52.007, 13, "north.jpg")
        for photos in itertools.permutations((there, south, north_)):  # 0.8, 0.8 and 1.6 km
            self.assertIn("1.6 km apart: `locate` takes photos of one place, at most 1 km from "
                          "each other", self.looked_at(*photos)[2])
        self.assertEqual(self.looked_at(there, south)[0], 0)

    def test_a_position_nobody_can_read_costs_only_itself(self):
        tags = Image.Exif()
        tags.get_ifd(0x8825).update({1: "N", 2: (52, 30), 3: "E", 4: (13, 24)})
        odd = os.path.join(self.tmp, "odd.jpg")
        Image.new("RGB", (300, 200)).save(odd, exif=tags)
        for photos in ((odd,), (self.image, odd)):
            self.assertIn("LEAD: Fortville, Germany", self.looked_at(*photos)[2])

    def test_a_value_of_the_wrong_type_costs_only_itself(self):
        tags = Image.Exif()
        tags[0x0112] = 6
        tags.get_ifd(0x8825).update({1: "N", 2: (52.0, 30.0, 0.0), 3: "E", 4: (13.0, 24.0, 0.0),
                                     7: (14.0, 5.0, 9.0)})
        odd, photos = text_for_numbers(tags), [os.path.join(self.tmp, name) for name in
                                               ("sideways.jpg", "sideways.png", "sideways.webp")]
        for photo in photos:
            Image.new("RGB", (300, 200)).save(photo, exif=odd)
        for photo, seen in (*((photo, [(200, 300)]) for photo in photos),
                            (self.panorama(odd), [(1120, 840)] * 4)):
            status, sizes, text = self.looked_at(photo)
            self.assertEqual((status, sizes), (0, seen), text)
            self.assertIn("LEAD: near Kelmora (DE) 52.500000,13.400000 +/- 0.1 km", text)
        south_west = Image.Exif()
        south_west.get_ifd(0x8825).update({1: "S", 2: (33.0, 51.0, 24.5), 3: "W",
                                           4: (70.0, 12.0, 0.6)})
        self.assertIn("-33.856806,-70.200167", self.looked_at(self.panorama(south_west))[2])
        del south_west.get_ifd(0x8825)[4]  # half a position is none
        status, sizes, text = self.looked_at(self.panorama(south_west))
        self.assertEqual((status, len(sizes)), (0, 4), text)
        self.assertNotIn("-33.8", text)

    def test_a_damaged_exif_header_costs_only_itself(self):  # Pillow forgives it in a JPEG only
        photo, whole = Image.effect_noise((300, 200), 50), Image.open(self.panorama())
        for picture, name, block, views in ((photo, "odd.png", b"no EXIF block", 1),
                                            (photo, "odd.webp", b"MM\0*", 1),
                                            (whole, "odd.png", b"no EXIF block", 4)):
            odd = os.path.join(self.tmp, name)
            picture.save(odd, exif=block)
            self.assertEqual(read_exif(odd)["size"], list(picture.size))
            status, sizes, text = self.looked_at(odd)
            self.assertEqual((status, len(sizes)), (0, views), text)
            self.assertIn("LEAD: Fortville, Germany", text)

    def test_a_name_needs_no_table_of_towns(self):  # `pip install .` leaves out data/
        there = self.at(52, 13, "there.jpg")
        with mock.patch("geochallenge.util.geonames_cities", side_effect=FileNotFoundError):
            self.assertIn("LEAD: unnamed place 52.000000,13.000000", self.looked_at(there)[2])

    def test_a_folder_used_again_shows_the_photos_of_this_run(self):
        other = os.path.join(self.tmp, "other.jpg")
        Image.new("RGB", (300, 200)).save(other)
        for photos in ((self.image, other, other), (self.image,)):
            self.looked_at(*photos, options=("--quick", "--out", self.out))
            with open(os.path.join(self.out, "answer.html"), encoding="utf-8") as page:
                self.assertEqual(page.read().count('<img alt="photo '), len(photos))

    def test_a_photo_that_cannot_be_read_is_named(self):
        broken = os.path.join(self.tmp, "cut off.jpg")
        Image.effect_noise((300, 200), 50).save(broken)
        with open(broken, "r+b") as handle:
            handle.truncate(os.path.getsize(broken) // 2)
        for photos in ((broken,), (self.image, broken)):
            status, sizes, text = self.looked_at(*photos)
            self.assertEqual((status, sizes), (1, []))
            self.assertRegex(text, "cut off.jpg .*copy it once more")
        for name, block in (("odd.png", b""), ("tagged.png", Image.Exif().tobytes()),
                            ("both.png", b"no EXIF block")):
            damaged = os.path.join(self.tmp, name)  # its length is right: half of it came black
            Image.effect_noise((300, 200), 50).save(damaged, exif=block)
            with open(damaged, "r+b") as handle:
                handle.seek(os.path.getsize(damaged) // 2)
                handle.write(bytes(64))
            status, sizes, text = self.looked_at(damaged)
            self.assertEqual((status, sizes), (1, []), name)
            self.assertIn(name, text)
        large = os.path.join(self.tmp, "poster.png")
        Image.new("1", (15000, 12000)).save(large)
        gone = os.path.join(self.tmp, "gone.jpg")
        for photo, told in ((large, r"poster\.png: Image size .*save a smaller copy"),
                            (gone, r"error.: *.\[Errno 2\] No such file[^,]*gone\.jpg")):
            status, sizes, text = self.looked_at(self.image, photo)
            self.assertEqual((status, sizes), (1, []))
            self.assertRegex(text, told)

    def test_a_look_that_failed_is_a_failure_to_a_script(self):
        eyes = Model(LLMError("Not logged in"))
        with mock.patch("geochallenge.agent.make_llm", return_value=eyes), \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp}), \
                contextlib.redirect_stdout(io.StringIO()) as printed, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["locate", self.image, "--quick"]), 1)
        self.assertIn("Not logged in", printed.getvalue())
        for why in (LLMQuotaError, LLMError):  # a long reason is told once, whoever shortens it
            eyes = Model(why("The weekly limit is used up. " + "Come back later. " * 40))
            with mock.patch("geochallenge.agent.make_llm", return_value=eyes), \
                    mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp}), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["locate", self.image, "--quick"]), 1)
            self.assertEqual(printed.getvalue().count("weekly limit is used up"), 1, why)
        self.assertEqual(self.locate("--quick", replies=('{"candidates": []}',))[0], 0)  # looked

    def test_a_hint_goes_along(self):
        eyes = Model(FORTVILLE_LOOK)
        with mock.patch("geochallenge.agent.make_llm", return_value=eyes), \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            cli.main(["locate", self.image, "--quick", "--hint", "near Kelmora"])
        self.assertIn("near Kelmora", eyes.calls[0]["messages"][-1]["content"])

    def test_a_name_that_starts_with_a_dash_is_no_option_to_the_tools(self):
        self.at(52.5, 13.4, "-near.jpg")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        self.assertIn("LEAD: near Kelmora (DE)",
                      self.looked_at("--quick", "--", "-near.jpg", options=())[2])

    def test_a_panorama_keeps_its_own_position(self):
        tags = Image.Exif()
        tags.get_ifd(0x8825).update({1: "N", 2: (52.0, 30.0, 0.0), 3: "E", 4: (13.0, 24.0, 0.0)})
        self.assertIn("LEAD: near Kelmora (DE) 52.500000,13.400000 +/- 0.1 km",
                      self.looked_at(self.panorama(tags))[2])

    def test_every_run_has_its_own_folder_and_json(self):
        folders = set()
        for _ in range(2):
            _status, _models, text = self.locate("--quick", "--json")
            result = json.loads(text)
            self.assertEqual(result["location"]["name"], "Fortville, Germany")
            self.assertTrue(os.path.isfile(os.path.join(result["out"], "final.json")))
            folders.add(result["out"])
        self.assertEqual(len(folders), 2)

    def test_another_backend_looks_with_its_own_model(self):
        model = Model(FORTVILLE_LOOK)
        with mock.patch("geochallenge.agent.make_llm", return_value=model) as make, \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp}), \
                contextlib.redirect_stdout(io.StringIO()) as printed, \
                contextlib.redirect_stderr(io.StringIO()):
            cli.main(["locate", self.image, "--quick", "--llm", "chat", "--model", "m"])
        self.assertEqual([call.kwargs["model"] for call in make.call_args_list], ["m"])
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Fortville, Germany", printed.getvalue())

    def test_the_agent_takes_the_look_with_claude_only(self):
        for options, looked in ((["--llm", "claude"], ["sonnet"]),
                                (["--llm", "claude", "--model", "haiku"], ["sonnet"]),
                                (["--llm", "claude", "--look", "none"], []),
                                (["--llm", "claude", "--text-only"], []),
                                (["--llm", "opencode"], [])):
            _status, models, _text = self.locate(*options, "--out", self.out, "--prelude", "",
                                                 "--max-steps", "0", command="agent")
            self.assertEqual(models, looked, options)

    def test_a_missing_photo_or_program_is_named(self):
        gone, agent = os.path.join(self.tmp, "gone.jpg"), ["--llm", "claude", "--out", self.out]
        for command, program, told in (
                (["locate", gone], sys.executable, "gone.jpg"),
                (["locate", self.image], "/nonexistent/claude", "claude is not installed"),
                (["agent", self.image, *agent], "/nonexistent/claude", "claude is not installed")):
            with contextlib.redirect_stdout(io.StringIO()) as printed, \
                    contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp,
                                                 "CLAUDE_BIN": program}):
                self.assertEqual(cli.main(command), 1)
            self.assertIn(told, printed.getvalue())
        for root, _folders, files in os.walk(self.tmp):
            self.assertNotIn("trace.jsonl", files, root)  # no tool ran

    def test_the_help_offers_no_look_only_where_that_works(self):
        for command, offered in (("locate", False), ("agent", True)):
            with contextlib.redirect_stdout(io.StringIO()) as printed, \
                    self.assertRaises(SystemExit):
                cli.main([command, "--help"])
            about = re.findall(r"--look MODEL\s+(.*?)\n  --", printed.getvalue(), re.DOTALL)[-1]
            self.assertEqual("`none`" in about, offered, about)

    def test_the_model_can_be_named(self):
        _status, models, text = self.locate("--quick", "--look", "opus")
        self.assertEqual(models, ["opus"])
        self.assertIn("Fortville, Germany", text)

    def test_a_run_without_a_look_is_refused(self):
        for options, why in ((["--quick", "--look", "none"], "name a model"),
                             (["--llm", "session"], "the session itself looks")):
            status, models, text = self.locate(*options)
            self.assertEqual((status, models), (1, []), options)
            self.assertIn(why, text)


class TestPrintedAnswer(unittest.TestCase):
    """What a person reads after `locate`: the verdict, where, and what the answer rests on."""

    def text(self, verdict, location, evidence=(), estimate=None, **more):
        return answer.as_text(answer.summary({
            "verdict": verdict, "location": location, "out": "runs/x",
            "evidence": list(evidence), "estimate": estimate, **more}))

    def estimate(self, *places):
        return first.parse_look(look(*places, clues=("yellow road signs", "")))[0]

    def test_a_record_is_named_as_the_basis_and_the_look_left_out(self):
        look_ = self.estimate(("Germany", "Fortville", FORTVILLE, 0.7))
        spot = {"lat": -31.2345678, "lon": 18.8765432}
        solve = {"kind": "solver_found", **spot, "detail": "solve: FOUND frac50=0.12"}
        for verdict in ("CONFIRMED", "LEAD"):
            text = self.text(verdict, {"name": None, **spot, "uncertainty_km": 2.0}, [solve], look_)
            self.assertIn(f"{verdict}: unnamed place -31.234568,18.876543 +/- 2 km", text)
            self.assertIn("maps?q=-31.234568,18.876543", text)
            self.assertIn("basis: solve: FOUND frac50=0.12", text)
            self.assertNotIn("Fortville", text)

    def test_a_confirmed_place_rests_on_the_record_that_confirmed_it(self):
        # the ledger holds weaker records of the same point: the margin that `sites` found
        # before its verify_pair, a solve that was run again because its rivals were unscored
        spot = {"lat": 48.2, "lon": 11.6}
        margin = {"kind": "site_margin", **spot, "detail": "not a confirmation"}
        half = {"kind": "solver_found", **spot, "rivals_unscored": True, "detail": "a lead"}
        whole = {"kind": "solver_found", **spot, "detail": "solve: FOUND"}
        pair = {"kind": "verify_pair", **spot, "detail": "sites: 2/3 accepted"}
        for records, basis in (([margin, pair], "sites: 2/3"), ([half, whole], "solve: FOUND")):
            self.assertIn(f"basis: {basis}", self.text("CONFIRMED", spot, records))

    def test_what_is_missing_is_not_the_basis(self):
        for missing, shown in (("a Street View match", "a Street View match"),
                               (["a second reference", "a match"], "a second reference; a match"),
                               ({"sites": 3}, "{'sites': 3}"), (7, "7")):
            text = self.text("LEAD", {"name": "Oakford", "lat": 48.2, "lon": 11.6},
                             missing=missing)
            self.assertIn("still missing: " + shown, text)
            self.assertIn("basis: a point that a tool gave", text)

    def test_the_verdict_decides_the_heading(self):
        nothing = self.text("NONE", {"name": "?", "lat": 0.0, "lon": 0.0}, thought="no clue")
        self.assertTrue(nothing.startswith("NONE: no clue"))
        self.assertNotIn("maps?q=", nothing)
        self.assertTrue(self.text("LEAD", {"name": "Bavaria"}).startswith(
            "LEAD: Bavaria (no coordinates)"))

    def test_a_run_cut_short_and_a_failed_look_are_told(self):
        look_ = self.estimate(("Germany", "Fortville", FORTVILLE, 0.7))
        text = self.text("LEAD", {key: look_[key] for key in ("name", "lat", "lon")}, (), look_,
                         invalid="quota", thought="brain out of quota at the visual inventory")
        self.assertIn("stopped early: brain out of quota at the visual inventory", text)
        text = self.text("LEAD", {"name": "Oakford", "lat": 48.2, "lon": 11.6},
                         no_look="LLM failed at the first look: no such model")
        self.assertIn("no first look: LLM failed at the first look: no such model", text)
        self.assertNotIn("stopped early", text)

    def test_nothing_found_says_why(self):  # who has no answer needs that line most
        lost, search = "the reply names no place", "the tools are not installed"
        text = self.text("NONE", None, thought="budget exhausted", no_look=lost, no_search=search)
        self.assertEqual(text.splitlines()[:3], ["NONE: budget exhausted", search,
                                                 f"no first look: {lost}"])
        text = self.text("NONE", None, thought=f"LLM failed: {lost}", no_look=lost)
        self.assertEqual(text.count(lost), 1)
        spot = {"lat": 48.2, "lon": 11.6, "name": "Oakford"}
        self.assertNotIn(search, self.text("CONFIRMED", spot, no_search=search))

    def test_the_places_of_the_look(self):
        look_ = self.estimate(("Germany", None, FORTVILLE, 0.4),
                              ("Austria", "Glenmoor", GLENMOOR, 0.3))
        text = self.text("LEAD", {key: look_[key] for key in ("name", "lat", "lon")}, (), look_,
                         missing="any check")
        self.assertNotIn("still missing", text)  # the line above says that nothing confirmed it
        self.assertIn("places it could be: Germany 40%; Glenmoor, Austria 30%\n", text)
        self.assertIn("\n- yellow road signs\n", text)
        self.assertNotIn("\n- \n", text)


if __name__ == "__main__":
    unittest.main()
