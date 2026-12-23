import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from geochallenge import cli, util
from geochallenge.providers import commons, refphotos
from geochallenge.providers.refphotos import _from_3857, _to_3857
from geochallenge.util import distance_m


class TestRefGeom(unittest.TestCase):
    def test_distance(self):
        self.assertAlmostEqual(distance_m(53.2484, -7.9195, 53.2484, -7.9195), 0.0)
        self.assertAlmostEqual(distance_m(0.0, 0.0, 0.0, 0.01), 1113.0, delta=5)

    def test_3857_roundtrip(self):
        lat, lon = 33.531, -21.516
        x, y = _to_3857(lat, lon)
        back = _from_3857(x, y)
        self.assertAlmostEqual(back[0], lat, delta=1e-6)
        self.assertAlmostEqual(back[1], lon, delta=1e-6)


class TestBusyCommons(unittest.TestCase):
    """"Search is currently too busy" is no answer; it was told as "no photos here"."""
    BUSY = {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is too busy"}}
    POSES = {"entities": {}}

    def files(self, name, **more):
        return {"query": {"pages": {"1": {
            "title": f"File:{name}.jpg", "coordinates": [{"lat": 48.1, "lon": 11.6}],
            "imageinfo": [{"thumburl": "https://example.org/a.jpg", "extmetadata": {}}]}}}, **more}

    def ask(self, command, *replies):
        """(exit status, what is printed, the pauses) with these replies of Commons."""
        with mock.patch.object(util, "polite_json", side_effect=replies) as self.asked, \
                mock.patch.object(refphotos, "get_json", return_value={"documents": []}), \
                mock.patch.object(commons.time, "sleep") as slept, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            status = cli.main([command, "--lat", "48.1", "--lon", "11.6", "--json"])
        pauses = [call.args[0] for call in slept.call_args_list if call.args[0] > 1]
        return status, json.loads(printed.getvalue()), pauses

    def test_it_is_asked_again(self):
        for command, more in (("commons", []), ("refphotos", [self.POSES])):
            status, told, pauses = self.ask(command, self.BUSY, self.files("Mill Lane"), *more)
            self.assertEqual((status, pauses), (0, [commons.API_RETRY_DELAYS[0]]), told)
            self.assertIn("File:Mill Lane.jpg", json.dumps(told))
            # Commons refuses "300.0", which refphotos read as "no photos here"
            self.assertIsInstance(self.asked.call_args_list[0].args[1]["ggsradius"], int)
        # where each camera stood is a second question
        status, told, pauses = self.ask("refphotos", self.files("Mill Lane"), self.BUSY,
                                        self.POSES)
        self.assertEqual((status, told["count"], pauses), (0, 1, [commons.API_RETRY_DELAYS[0]]))

    def test_that_it_stays_busy_is_told(self):
        busy = [self.BUSY] * (1 + len(commons.API_RETRY_DELAYS))
        status, told, _pauses = self.ask("commons", *busy)
        self.assertEqual(status, 1)
        self.assertIn("too-busy", told["error"])
        status, told, _pauses = self.ask("refphotos", *busy)  # the other source may have some
        self.assertEqual((status, told["count"]), (0, 0))
        self.assertIn("no answer from Wikimedia Commons", told["warning"])

    def test_a_real_error_is_told_at_once_in_the_words_of_commons(self):
        info = 'The value "20000" for parameter "ggsradius" must be between 10 and 10,000.'
        for command, field in (("commons", "error"), ("refphotos", "warning")):
            status, told, pauses = self.ask(command, {"error": {"code": "outofrange",
                                                                "info": info}})
            self.assertEqual((status, pauses), (int(field == "error"), []))
            self.assertIn(info, told[field])

    def test_a_search_over_many_places_asks_each_once(self):  # `sites` has 20 minutes in all
        from geochallenge.sites import commons_coords
        cache = mock.Mock(get=mock.Mock(return_value=None))
        for search in (lambda: self.assertRaisesRegex(RuntimeError, "too-busy", commons.
                                                      geosearch_thumbs, 48.1, 11.6),
                       lambda: commons_coords("File:Mill Lane.jpg", cache)):
            with mock.patch.object(util, "polite_json", return_value=self.BUSY) as asked, \
                    mock.patch.object(commons.time, "sleep") as slept:
                search()
            self.assertEqual((asked.call_count, slept.call_count), (1, 0))

    def test_a_download_that_is_stopped_leaves_its_list(self):
        rows = [{"source": "commons", "url": f"https://example.org/{number}.jpg", "lat": 48.1,
                 "lon": 11.6, "distance_m": number, "licence": "CC0"} for number in range(3)]
        listed = []

        def get(url, **_options):
            with open(os.path.join(folder, "refphotos.json"), encoding="utf-8") as handle:
                listed.append(json.load(handle))
            if url.endswith("1.jpg"):
                raise OSError("gone")
            return b"a picture"
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(refphotos, "commons_near", return_value=rows), \
                mock.patch.object(refphotos, "http_bytes", get), \
                mock.patch.object(refphotos.time, "sleep"), \
                contextlib.redirect_stderr(io.StringIO()) as noted:
            refphotos.refphotos(48.1, 11.6, sources=("commons",), out=folder)
            with open(os.path.join(folder, "refphotos.json"), encoding="utf-8") as handle:
                after = json.load(handle)
        self.assertEqual([[row["licence"] for row in rows] for rows in listed], [["CC0"] * 3] * 3)
        self.assertEqual([os.path.basename(row["file"]) for row in listed[0]],
                         ["commons_000.jpg", "commons_001.jpg", "commons_002.jpg"])
        self.assertEqual([("file" in row, "download_error" in row) for row in after],
                         [(True, False), (False, True), (True, False)])
        self.assertIn("3/3", noted.getvalue())

    def test_what_came_before_is_kept(self):
        busy = [self.BUSY] * (1 + len(commons.API_RETRY_DELAYS))
        first = self.files("Mill Lane", **{"continue": {"ggscontinue": "x"}})
        _status, told, _pauses = self.ask("refphotos", first, self.POSES, *busy)
        self.assertEqual(told["count"], 1)
        self.assertIn("no answer from Wikimedia Commons", told["warning"])


if __name__ == "__main__":
    unittest.main()
