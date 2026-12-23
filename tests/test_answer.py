"""The answer for a person (answer.py): the page with its map and the file for map programs.
Offline, made-up places."""
import contextlib
import copy
import io
import json
import os
import re
import tempfile
import unittest
from html.parser import HTMLParser
from unittest import mock
from xml.etree import ElementTree

from geochallenge import answer, cli

LEAD = {
    "verdict": "LEAD", "out": "/runs/one", "evidence": [], "missing": "an independent check",
    "location": {"name": "Fortville, Germany", "lat": 48.1, "lon": 11.6, "uncertainty_km": 125.0},
    "estimate": {
        "name": "Fortville, Germany", "lat": 48.1, "lon": 11.6, "country": "Germany",
        "uncertainty_km": 125.0, "model": "eyes",
        "places": [{"country": "Germany", "place": "Fortville", "lat": 48.1, "lon": 11.6, "p": 0.7},
                   {"country": "Austria", "place": "Glenmoor", "lat": 47.3, "lon": 11.4, "p": 0.2}],
        "clues": ["yellow road signs", "<script>alert(1)</script> on a wall & a \"quote\""]}}
KML = "{http://www.opengis.net/kml/2.2}"


def confirmed():
    final = copy.deepcopy(LEAD)
    final.update(verdict="CONFIRMED", missing="", location={
        "name": "Fortville station", "lat": 48.2, "lon": 11.7, "uncertainty_km": 0.05})
    final["evidence"] = [{"kind": "solver_found", "lat": 48.2, "lon": 11.7,
                          "detail": "solve FOUND at 48.2,11.7"}]
    return final


class Read(HTMLParser):
    """The tags, links and visible text of a page; fails on a tag left open."""

    def __init__(self, page):
        super().__init__()
        self.open, self.tags, self.links, self.frames, self.text = [], [], [], [], ""
        self.feed(page)
        assert not self.open, self.open

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append(tag)
        self.links += [attrs["href"]] if tag == "a" else []
        self.frames += [attrs["src"]] if tag == "iframe" else []
        if tag not in ("meta", "img", "br", "circle", "path", "link"):
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag not in ("circle", "path"):
            assert self.open.pop() == tag, tag

    def handle_data(self, data):
        if not self.open or self.open[-1] != "style":
            self.text += data.replace("\u00a0", " ")


class TestPage(unittest.TestCase):
    def test_a_lead_shows_the_place_its_doubt_and_the_other_places(self):
        page = Read(answer.page(LEAD))
        for told in ("Fortville, Germany", "48.100000, 11.600000", "125 km", "Glenmoor, Austria",
                     "20%", "yellow road signs", "What the model sees in the photo",
                     "8 times in 10"):
            self.assertIn(told, page.text)
        self.assertNotIn("an independent check", page.text)  # said once: nothing confirmed it
        self.assertRegex(page.text, "[Nn]othing has confirmed")
        (frame,) = page.frames
        west, south, east, north = map(float, re.search("bbox=([^&]+)", frame)[1].split("%2C"))
        self.assertTrue(south < 48.1 - 1.12 < 48.1 + 1.12 < north and west < 9.9 < 13.3 < east)
        self.assertIn("marker=48.100000%2C11.600000", frame)
        self.assertTrue(any("map_action=pano&viewpoint=48.100000,11.600000" in link
                            for link in page.links))

    def test_a_lead_of_a_tool_says_what_is_missing(self):
        final = {**confirmed(), "verdict": "LEAD", "missing": ["a rival", "a second view"]}
        self.assertIn("Still missing: a rival; a second view", Read(answer.page(final)).text)

    def test_what_the_model_wrote_is_text_never_markup(self):
        page = Read(answer.page(LEAD))
        self.assertNotIn("script", page.tags)
        self.assertIn("<script>alert(1)</script> on a wall & a \"quote\"", page.text)
        nasty, final = '"><b>x</b>', confirmed()
        final.update(verdict="LEAD", missing=nasty, no_look=f"no look: {nasty}")
        final["location"]["name"] = final["evidence"][0]["detail"] = nasty
        final["estimate"].update(clues=[nasty], places=[
            {**final["estimate"]["places"][0], "place": nasty}])
        page = Read(answer.page(final))
        self.assertNotIn("b", page.tags)
        # tab, heading, why, what is missing, what went wrong, place, clue
        self.assertEqual(page.text.count(nasty), 7)

    def test_a_confirmed_place_names_its_record(self):
        page = Read(answer.page(confirmed()))
        self.assertIn("Solve FOUND at 48.2,11.7", page.text)
        self.assertIn("50 m", page.text)
        self.assertNotRegex(page.text, "[Nn]othing has confirmed|times in 10")

    def test_without_a_place_there_is_no_map(self):
        for final in ({"verdict": "NONE", "out": "/runs/one", "thought": "no model named a place"},
                      {"verdict": "LEAD", "out": "/runs/one", "location": {"name": "Kelmora"}}):
            page = Read(answer.page(final))
            self.assertEqual(page.frames, [])
        self.assertIn("Kelmora", page.text)

    def test_the_map_of_a_far_corner_stays_on_the_globe(self):
        final = copy.deepcopy(LEAD)
        final["location"].update(lat=-84.0, lon=179.9, uncertainty_km=2000.0)
        west, south, east, north = map(float, re.search("bbox=([^&]+)", answer.page(final))[1]
                                       .split("%2C"))
        self.assertTrue(-180 <= west < east <= 180 and -86 < south < north < 86)

    def test_the_photos_are_shown_from_the_run_folder(self):
        with tempfile.TemporaryDirectory() as out:
            os.makedirs(os.path.join(out, "photos"))
            for name in ("brain_view.jpg", "photos/2.jpg", "photos/8.jpg", "photos/panorama1.png"):
                open(os.path.join(out, name), "w").close()
            for number, shown in ((8, ["brain_view.jpg", "photos/2.jpg", "photos/8.jpg"]),
                                  (2, ["brain_view.jpg", "photos/2.jpg"]),
                                  (1, ["brain_view.jpg"])):  # an earlier run used the folder too
                page = answer.page({**LEAD, "out": out}, number)
                self.assertEqual(re.findall('<img[^>]* src="([^"]+)"', page), shown)


class TestText(unittest.TestCase):
    def lines(self, final):
        return answer.as_text(answer.summary(final)).splitlines()

    def test_a_look(self):
        self.assertEqual(self.lines(LEAD), [
            "LEAD: Fortville, Germany 48.100000,11.600000 +/- 125 km",
            "map: https://www.google.com/maps?q=48.100000,11.600000",
            "basis: what the model sees in the photo; no tool confirmed it",
            "places it could be: Fortville, Germany 70%; Glenmoor, Austria 20%",
            "- yellow road signs", "- <script>alert(1)</script> on a wall & a \"quote\"",
            "run folder: /runs/one"])

    def test_a_place_of_a_tool_and_what_went_wrong(self):
        self.assertEqual(self.lines({**confirmed(), "verdict": "LEAD", "missing": "a rival",
                                     "no_look": "no model", "invalid": "out of quota"}), [
            "LEAD: Fortville station 48.200000,11.700000 +/- 0.05 km",
            "map: https://www.google.com/maps?q=48.200000,11.700000",
            "basis: solve FOUND at 48.2,11.7", "still missing: a rival",
            "stopped early: out of quota", "no first look: no model", "run folder: /runs/one"])

    def test_a_position_in_the_photo_that_the_look_contradicts(self):
        final = copy.deepcopy(LEAD)
        for lat, told in ((48.9, []), (52.5, ["the look at the photo says otherwise: Fortville, "
                                              "Germany +/- 125 km, 489 km from there"])):
            final["location"] = {"name": None, "lat": lat, "lon": 11.6, "uncertainty_km": 0.1}
            final["evidence"] = [{"kind": "photo_gps", "lat": lat, "lon": 11.6, "detail": "exif"}]
            self.assertEqual([line for line in self.lines(final) if "otherwise" in line], told)
            final["evidence"][0]["kind"] = "verify_lead"  # a tool's own find needs no such doubt
            self.assertNotIn("otherwise", "".join(self.lines(final)))

    def test_a_search_that_was_left_out_is_told_with_a_lead(self):
        left_out = "the Street View around it was not searched: no GPU"
        self.assertIn(left_out, self.lines({**LEAD, "no_search": left_out}))
        self.assertNotIn(left_out, self.lines({**confirmed(), "no_search": left_out}))

    def test_the_record_that_confirms_is_named(self):
        final = confirmed()
        final["evidence"].insert(0, {"kind": "ris_match_lead", "lat": 48.2, "lon": 11.7,
                                     "detail": "a weaker record of the same point"})
        self.assertIn("basis: solve FOUND at 48.2,11.7", self.lines(final))


class TestKml(unittest.TestCase):
    def test_every_place_and_the_radius(self):
        tree = ElementTree.fromstring(answer.kml(LEAD))
        marks = tree.findall(f".//{KML}Placemark")
        points = [mark.findtext(f"{KML}Point/{KML}coordinates") for mark in marks]
        self.assertEqual([point for point in points if point],
                         ["11.600000,48.100000", "11.400000,47.300000"])
        self.assertEqual(marks[0].findtext(f"{KML}name"), "LEAD: Fortville, Germany")
        ring = tree.findtext(f".//{KML}LinearRing/{KML}coordinates").split()
        self.assertEqual(ring[0], ring[-1])  # closed
        latitudes = [float(point.split(",")[1]) for point in ring]
        self.assertAlmostEqual(max(latitudes) - 48.1, 125 / 111.2, delta=0.02)

    def test_marks_that_xml_forbids(self):
        final = copy.deepcopy(LEAD)
        final["location"]["name"] = "Fort\x00ville\ufffe <&> \x1b\uffff town"
        self.assertIn("Fortville <&>", ElementTree.fromstring(answer.kml(final)).findtext(
            f".//{KML}name"))


class TestLocateWritesThem(unittest.TestCase):
    def test_the_command_names_the_page(self):
        with tempfile.TemporaryDirectory() as folder:
            photo, out = os.path.join(folder, "q.jpg"), os.path.join(folder, "run")
            from PIL import Image
            Image.new("RGB", (64, 48)).save(photo)
            os.makedirs(out)
            for options in ([], ["--json"]):
                printed = io.StringIO()
                run = ({**LEAD, "out": out}, None)
                with mock.patch.object(cli, "cmd_agent", return_value=run), \
                        contextlib.redirect_stdout(printed):
                    self.assertEqual(cli.main(["locate", photo, "--out", out, *options]), 0)
                if options:
                    self.assertEqual(json.loads(printed.getvalue())["verdict"], "LEAD")
                else:
                    self.assertIn("page: " + os.path.join(out, "answer.html"), printed.getvalue())
                for name in ("answer.html", "answer.kml"):
                    path = os.path.join(out, name)
                    self.assertGreater(os.path.getsize(path), 500)
                    os.remove(path)

    def test_a_page_that_cannot_be_written_costs_no_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            photo = os.path.join(folder, "q.jpg")
            from PIL import Image
            Image.new("RGB", (64, 48)).save(photo)
            for out, page in (("gone", answer.page), (".", mock.Mock(side_effect=TypeError("x")))):
                final = {**LEAD, "out": os.path.join(folder, out)}
                printed = io.StringIO()
                with mock.patch.object(cli, "cmd_agent", return_value=(final, None)), \
                        mock.patch.object(answer, "page", page), \
                        mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": folder}), \
                        contextlib.redirect_stdout(printed):
                    self.assertEqual(cli.main(["locate", photo, "--quick"]), 0)
                self.assertIn("LEAD: Fortville, Germany", printed.getvalue())
                self.assertIn("no answer page: ", printed.getvalue())
            self.assertFalse(os.path.exists(os.path.join(folder, "answer.html")))  # no empty page

    def test_a_name_in_whatever_shape_the_model_gave_it(self):
        final = {"verdict": "LEAD", "out": "/runs/one", "location": {"name": ["Linz", "Austria"]}}
        self.assertIn("['Linz', 'Austria']", Read(answer.page(final)).text)


if __name__ == "__main__":
    unittest.main()
