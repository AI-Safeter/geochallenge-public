"""`street`: open street-level pictures near a point (Panoramax), and their thumbnails."""
import contextlib
import email.message
import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

from geochallenge import cli
from geochallenge.providers import panoramax

JPEG = b"\xff\xd8\xff\xe0" + b"made up" * 4
HANDLE = "made-up-contributor"  # stands wherever an answer names who took a picture


def picture(number, key=None, license_id="CC-BY-SA-4.0", instance="one", producer=1):
    """One made-up feature in the shape of an answer of /api/search."""
    key = key or f"00000000-0000-4000-8000-{number:012d}"
    files = f"https://files.example.org/{number}"
    return {
        "id": key, "type": "Feature", "collection": f"sequence-{instance}",
        "geometry": {"type": "Point", "coordinates": [20.5, 10.0]},
        "assets": {"hd": {"href": f"{files}/hd.jpg"}, "sd": {"href": f"{files}/sd.jpg"},
                   "thumb": {"href": f"{files}/thumb.jpg", "type": "image/jpeg"}},
        "providers": [{"id": f"account-{producer}", "name": HANDLE, "roles": ["producer"]}],
        "links": [{"rel": "license", "href": "https://licences.example.org/by-sa"},
                  {"rel": "self", "href": f"https://catalogue.example.org/items/{key}"},
                  {"rel": "via", "href": f"https://{instance}.example.org",
                   "instance_name": instance}],
        "properties": {"datetime": "2024-05-06T07:08:09+00:00", "license": license_id,
                       "geovisio:producer": HANDLE, "original_file:name": f"{HANDLE}.jpg",
                       "exif": {"Exif.Image.Artist": HANDLE},
                       "collection": {"semantics": [{"key": "producer", "value": HANDLE}]}}}


def too_many(wait="30"):
    headers = email.message.Message()
    headers["Retry-After"] = wait
    return urllib.error.HTTPError("https://files.example.org", 429, "Too Many Requests",
                                  headers, None)


class _Reply:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return self.body if size < 0 else self.body[:size]


class TestStreet(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = os.path.join(folder.name, "street")

    def street(self, features, *more, downloads=()):
        """(exit status, what is printed) of `street`; ``downloads``: per request the bytes
        that come, or the error. Leaves the requests in self.asked, the pauses in self.slept."""
        self.asked, self.slept = [], []

        def urlopen(request, timeout=None):
            outcome = downloads[len(self.asked)]
            self.asked.append(request)
            if isinstance(outcome, BaseException):
                raise outcome
            return _Reply(outcome)

        with mock.patch.object(panoramax, "get_json",
                               return_value={"features": features}) as self.searched, \
                mock.patch.object(panoramax, "_open", urlopen), \
                mock.patch.object(panoramax.time, "sleep", self.slept.append), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            status = cli.main(["street", "--lat", "10.0", "--lon", "20.5", "--json", *more])
        return status, json.loads(printed.getvalue())

    def test_a_row_names_its_pictures_its_sequence_its_instance_and_its_licence(self):
        features = [picture(1), picture(2, license_id="etalab-2.0", instance="two", producer=2),
                    picture(3, producer=2)]
        status, told = self.street(features)  # no download is answered: none may be asked
        first = features[0]["id"]
        self.assertEqual((status, told["source"], told["count"]), (0, "panoramax", 3))
        self.assertEqual(told["features"][0], {  # the six keys of before, as they were
            "id": first, "lat": 10.0, "lon": 20.5, "datetime": "2024-05-06T07:08:09+00:00",
            "license": "https://licences.example.org/by-sa",
            "viewer": f"https://api.panoramax.xyz/#focus=pic&pic={first}",
            "license_id": "CC-BY-SA-4.0", "sequence": "sequence-one", "instance": "one",
            "thumb": "https://files.example.org/1/thumb.jpg",
            "sd": "https://files.example.org/1/sd.jpg", "distance_m": 0})
        self.assertEqual([(row["license_id"], row["instance"]) for row in told["features"][1:]],
                         [("etalab-2.0", "two"), ("CC-BY-SA-4.0", "one")])
        self.assertEqual(set(told), {"source", "count", "contributors", "features"})
        self.assertEqual(told["contributors"], 2)  # how many, never who
        self.assertNotIn(HANDLE, json.dumps(told))
        self.assertIn("limit=10", self.searched.call_args.args[0])

    def test_an_answer_without_the_new_fields_is_listed_as_before(self):
        bare = {"id": "a1", "geometry": {"coordinates": [20.5, 10.0]}, "links": [],
                "properties": {"datetime": None}}
        status, told = self.street([bare, {}])
        self.assertEqual((status, told["count"], told["contributors"]), (0, 2, 0))
        self.assertEqual({key: value for key, value in told["features"][0].items() if value},
                         {"id": "a1", "lat": 10.0, "lon": 20.5,
                          "viewer": "https://api.panoramax.xyz/#focus=pic&pic=a1"})

    def test_the_nearest_picture_comes_first_whatever_the_order_of_the_answer(self):
        features = [picture(1), picture(2), picture(3), picture(4)]
        for feature, lon in zip(features, (20.503, 20.5001, None, 20.501)):
            feature["geometry"]["coordinates"] = [lon, 10.0]
        status, told = self.street(features, "--out", self.out, "--limit", "2",
                                   downloads=[JPEG, JPEG])
        rows = told["features"]
        self.assertEqual([row["id"] for row in rows],
                         [features[index]["id"] for index in (1, 3, 0, 2)])
        self.assertEqual([row["distance_m"] for row in rows], [11, 110, 329, None])
        self.assertEqual(["file" in row for row in rows], [True, True, False, False])

    def test_an_answer_of_odd_shapes_loses_no_list(self):
        odd = [dict(picture(1), providers=[None, "someone", {"id": {"a": 1}}]),
               dict(picture(2), assets={"thumb": "https://files.example.org/2/thumb.jpg"}),
               dict(picture(3), assets=["x"], links=None, geometry={"coordinates": "ab"}),
               dict(picture(4), properties=None, geometry=None, links=[None, {"rel": []}]),
               None, "feature"]
        status, told = self.street(odd)
        self.assertEqual((status, told["count"]), (0, 6))
        self.assertEqual([row["thumb"] for row in told["features"]],
                         ["https://files.example.org/1/thumb.jpg", None, None,
                          "https://files.example.org/4/thumb.jpg", None, None])
        self.assertEqual([row["distance_m"] for row in told["features"]], [0, 0] + [None] * 4)
        with mock.patch.object(panoramax, "get_json", return_value=None):
            self.assertEqual(panoramax.search(10.0, 20.5)["count"], 0)

    def test_two_rows_of_one_id_are_two_files(self):
        features = [picture(1, key="same"), picture(2, key="same"), dict(picture(3), id=None)]
        status, told = self.street(features, "--out", self.out,
                                   downloads=[JPEG, JPEG + b"2", JPEG + b"3"])
        files = [row["file"] for row in told["features"]]
        self.assertEqual((told["saved"], len(set(files)), len(os.listdir(self.out))), (3, 3, 3))
        self.assertEqual(self.slept, [panoramax.PAUSE_S] * 2)  # a pause between two downloads

    def test_a_download_is_never_sent_on_away_from_https(self):
        features = [picture(1), picture(2), picture(3)]
        features[0]["assets"]["thumb"]["href"] = "http://files.example.org/1/thumb.jpg"
        features[1]["assets"]["thumb"]["href"] = "ftp://files.example.org/2/thumb.jpg"
        status, told = self.street(features, "--out", self.out, downloads=[JPEG])
        self.assertEqual([request.full_url for request in self.asked],
                         ["https://files.example.org/3/thumb.jpg"])  # only the https link
        self.assertEqual(["https" in row.get("download_error", "") for row in told["features"]],
                         [True, True, False])
        self.assertEqual(told["saved"], 1)
        request = urllib.request.Request("https://files.example.org/1/thumb.jpg")
        follow = panoramax._HttpsOnly().redirect_request
        for target in ("http://files.example.org/x.jpg", "ftp://files.example.org/x.jpg",
                       "file:///etc/hostname"):
            with self.assertRaises(urllib.error.URLError, msg=target):
                follow(request, None, 302, "Found", {}, target)
        onward = follow(request, None, 302, "Found", {}, "https://cdn.example.org/x.jpg")
        self.assertEqual(onward.full_url, "https://cdn.example.org/x.jpg")

    def test_out_saves_the_thumbnails_and_each_row_names_its_file(self):
        features = [picture(1), picture(2)]
        status, told = self.street(features, "--out", self.out, downloads=[JPEG, JPEG + b"2"])
        self.assertEqual((status, told["saved"], told["out"]), (0, 2, self.out))
        self.assertEqual([request.full_url for request in self.asked],
                         ["https://files.example.org/1/thumb.jpg",
                          "https://files.example.org/2/thumb.jpg"])
        self.assertIn("geochallenge", self.asked[0].get_header("User-agent"))
        for feature, row, body in zip(features, told["features"], (JPEG, JPEG + b"2")):
            self.assertEqual(row["file"], os.path.join(self.out, feature["id"] + ".jpg"))
            with open(row["file"], "rb") as handle:
                self.assertEqual(handle.read(), body)
        self.assertEqual(sorted(os.listdir(self.out)), sorted(  # what `match DIR/*.jpg` reads
            os.path.basename(row["file"]) for row in told["features"]))
        self.assertNotIn("stopped", told)

    def test_at_most_twelve_and_at_most_the_limit(self):
        features = [picture(number) for number in range(1, 16)]
        status, told = self.street(features, "--limit", "20", "--out", self.out,
                                   downloads=[JPEG] * 15)
        self.assertEqual((status, len(self.asked), told["count"], told["saved"]), (0, 12, 15, 12))
        self.assertEqual(["file" in row for row in told["features"]], [True] * 12 + [False] * 3)
        self.assertIn("nearest 12", told["note"])
        self.assertIn("limit=20", self.searched.call_args.args[0])
        status, told = self.street(features[:5], "--limit", "3", "--out", self.out,
                                   downloads=[JPEG] * 5)  # an answer longer than was asked
        self.assertEqual((len(self.asked), told["saved"]), (3, 3))

    def test_a_failed_download_costs_only_its_own_row(self):
        features = [picture(1), picture(2), picture(3), picture(4), picture(5, key="../../up")]
        features[3]["assets"]["thumb"]["href"] = "file:///etc/hostname"  # never opened
        status, told = self.street(features, "--out", self.out, downloads=[
            urllib.error.URLError("no route"), b"<html>moved</html>", JPEG, JPEG])
        rows = told["features"]
        self.assertEqual((status, told["saved"], len(self.asked)), (0, 2, 4))
        self.assertEqual(["file" in row for row in rows], [False, False, True, False, True])
        self.assertIn("no route", rows[0]["download_error"])
        self.assertIn("not a JPEG", rows[1]["download_error"])
        self.assertIn("https", rows[3]["download_error"])
        self.assertEqual(os.path.dirname(rows[4]["file"]), self.out)  # an id is no path
        self.assertEqual(sorted(os.listdir(self.out)), sorted(
            os.path.basename(rows[index]["file"]) for index in (2, 4)))
        self.assertNotIn("stopped", told)

    def test_a_file_too_large_for_a_thumbnail_is_not_kept(self):
        with mock.patch.object(panoramax, "SAVE_MAX_BYTES", len(JPEG)):
            status, told = self.street([picture(1), picture(2)], "--out", self.out,
                                       downloads=[JPEG + b"more", JPEG])
        rows = told["features"]
        self.assertEqual((status, told["saved"]), (0, 1))
        self.assertIn("too large", rows[0]["download_error"])
        self.assertEqual(os.listdir(self.out), [os.path.basename(rows[1]["file"])])

    def test_too_many_requests_stops_the_downloads_and_waits_for_nothing(self):
        features = [picture(1), picture(2), picture(3), picture(4)]
        status, told = self.street(features, "--out", self.out,
                                   downloads=[JPEG, too_many("30"), JPEG, JPEG])
        self.assertEqual((status, len(self.asked), told["saved"]), (0, 2, 1))
        self.assertEqual(["file" in row for row in told["features"]],
                         [True, False, False, False])
        self.assertIn("HTTP 429", told["stopped"])
        self.assertIn("Retry-After: 30", told["stopped"])
        self.assertIn("3 of 4", told["stopped"])
        self.assertLess(sum(self.slept), 5)  # the pause between two downloads, not the 30 s
        self.assertEqual(told["count"], 4)  # the list itself is whole


if __name__ == "__main__":
    unittest.main()
