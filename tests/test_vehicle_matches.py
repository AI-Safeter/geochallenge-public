"""Two photos of one vehicle type match on the vehicle, wherever they were taken: such a
match says nothing about the place."""
import unittest
from unittest import mock

from geochallenge.clues import verify

NAMES = ["building", "car", "sky"]
BUILDING, CAR = 0, 1


def picture(path, left):
    """Segmentation of a 100 x 100 picture: its left half ``left``, the right half building."""
    return {"image": path, "width": 100, "height": 100, "grid": [2, 1],
            "classes": [left, BUILDING]}


def points(on_left, total=10, right=0.0, down=0.04):
    """Matched points (x, y, x, y in -1..1), the first ``on_left`` on both left halves; in the
    second picture they lie a little further ``right`` and ``down``."""
    return [[x, 0.0, x + right, down] for x in [-0.5] * on_left + [0.5] * (total - on_left)]


class TestVehicleMatches(unittest.TestCase):
    def verify(self, matched, query=BUILDING, ref=BUILDING, frac50=0.02, segments=None):
        self.session = mock.Mock(query="q.jpg")
        self.session.roma.return_value = {"results": [{
            "image": "ref.jpg", "certainty_fraction": frac50, "certainty_frac90": 0.01,
            "points": matched}]}
        self.session.segment.return_value = segments or {
            "class_names": NAMES, "results": [picture("q.jpg", query), picture("ref.jpg", ref)]}
        return verify.verify_pair("q.jpg", "ref.jpg", session=self.session, diagnostics=False)

    def test_a_match_on_a_vehicle_is_no_same_place(self):
        for sides in ({"query": CAR, "ref": CAR}, {"query": CAR}, {"ref": CAR}):
            result = self.verify(points(5), **sides)
            self.assertFalse(result["same_place"], sides)
            self.assertEqual(result["band"], "vehicle")
            self.assertIn("50% of the surest matched points lie on a vehicle",
                          result["reasons"][0])

    def test_a_photo_and_its_own_copy_are_one_place_whatever_they_show(self):
        result = self.verify(points(10, down=0.002), query=CAR, ref=CAR)
        self.assertEqual((result["same_place"], result["band"]), (True, "same"))
        two_photos = (points(10, right=0.04, down=0.0), points(10, down=0.04),
                      # half moved sideways, half down, one not at all
                      points(5, 5, right=0.04, down=0.0) + points(6, 6, down=0.04)[1:]
                      + points(1, 1, down=0.0))
        for matched in two_photos:
            self.assertFalse(self.verify(matched, query=CAR, ref=CAR)["same_place"])

    def test_a_vehicle_beside_the_matched_place_does_not_matter(self):
        result = self.verify(points(4), query=CAR, ref=CAR)
        self.assertTrue(result["same_place"])
        self.assertEqual((result["band"], result["reasons"]), ("same", []))

    def test_only_a_pair_about_to_pass_is_segmented(self):
        self.verify(points(5), query=CAR, frac50=0.001)
        self.session.segment.assert_not_called()
        self.verify([], query=CAR)
        self.session.segment.assert_not_called()

    def test_a_failed_segmentation_keeps_the_match_and_says_so(self):
        for segments in ({"error": "no segmenter"},
                         {"class_names": NAMES, "results": [picture("q.jpg", CAR),
                                                            {"image": "ref.jpg", "error": "bad"}]}):
            result = self.verify(points(5), segments=segments)
            self.assertTrue(result["same_place"])
            self.assertIn("vehicles not checked", result["reasons"][0])

    def test_a_refused_view_of_a_sphere_does_not_hide_one_that_matches(self):
        from geochallenge import cli
        views = [{"file": "bus.jpg", "yaw": 0, "heading_unknown": False},
                 {"file": "house.jpg", "yaw": 90, "heading_unknown": False}]
        outcomes = {"bus.jpg": {"frac50": 0.05, "band": "vehicle", "same_place": False},
                    "house.jpg": {"frac50": 0.01, "band": "same", "same_place": True}}
        spheres = "geochallenge.providers.photospheres."

        def look():
            with mock.patch(spheres + "cached_pano", return_value={"lat": 48.1, "lon": 11.6}), \
                    mock.patch(spheres + "download_equirect"), \
                    mock.patch(spheres + "cut_views", return_value=views), \
                    mock.patch("geochallenge.clues.deepmatch.MatchSession"), \
                    mock.patch("geochallenge.clues.verify.verify_pair",
                               side_effect=lambda _query, ref, **_: outcomes[ref]):
                return cli.cmd_verify(cli.build_parser().parse_args(
                    ["verify", "q.jpg", "--ref-pano", "abc"]))[0]
        self.assertEqual(look()["best"]["yaw"], 90)
        stopped = {"frac50": 0.0, "band": "noise", "same_place": False,
                   "reasons": ["backend error: worker died"]}
        outcomes["bus.jpg"] = stopped
        self.assertEqual(look()["best"]["yaw"], 90)
        outcomes["house.jpg"] = stopped  # no view was compared at all
        self.assertEqual(look(), {"error": "backend error: worker died"})


if __name__ == "__main__":
    unittest.main()
