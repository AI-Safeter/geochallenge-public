"""Sun tools: `shadow` as it was, the time of a shadow at a known place (`shadow-time`), and
two shadows of one place crossed (`shadow-cross`). Every observation is made up: the shadow that
`solar_position` gives a stick at a made-up place and time."""
import contextlib
import io
import json
import math
import unittest
from datetime import datetime

from geochallenge import cli, solar
from geochallenge.solar import shadow_search, solar_position

STAMP = "%Y-%m-%d %H:%M"
SHADOW = ["shadow", "--date", "2024-06-21", "--time", "14:00", "--utc-offset", "2",
          "--bearing", "0", "--ratio", "0.55"]
SHADOW_HEAD = (
    "UTC: 2024-06-21 12:00   sun elevation target: 61.2 deg   expected sun azimuth: 180.0 deg\n"
    "matches: 16   latitude bands: [[50, 54]]\n"
    "# = full match   . = elevation only\n\n")
SHADOW_MAP = ["", "",
              "                             ###",
              "                          ...##....",
              "                         ...     ...",
              "                         ..       ..",
              "                        ..         .",
              "                        ..         .",
              "                        ..         .",
              "                         .        ..",
              "                         ..      ...",
              "                          ...   ...",
              "                           .......",
              "                             ...",
              "", "", "", "", "", "", "", ""]
SHADOW_JSON = (
    '{"utc":"2024-06-21 12:00","target_sun_elevation":61.2,"expected_sun_azimuth":180.0,'
    '"n_matches":16,"latitude_bands":[[50,54]],"matches_sample":['
    '{"lat":50,"lon":-3,"sun_elevation":63.3,"sun_azimuth":172.9},'
    '{"lat":50,"lon":0,"sun_elevation":63.4,"sun_azimuth":179.0},'
    '{"lat":50,"lon":3,"sun_elevation":63.4,"sun_azimuth":185.2},'
    '{"lat":51,"lon":-3,"sun_elevation":62.3,"sun_azimuth":173.1},'
    '{"lat":51,"lon":0,"sun_elevation":62.4,"sun_azimuth":179.0},'
    '{"lat":51,"lon":3,"sun_elevation":62.4,"sun_azimuth":185.0},'
    '{"lat":52,"lon":-3,"sun_elevation":61.3,"sun_azimuth":173.3},'
    '{"lat":52,"lon":0,"sun_elevation":61.4,"sun_azimuth":179.1},'
    '{"lat":52,"lon":3,"sun_elevation":61.4,"sun_azimuth":184.8},'
    '{"lat":53,"lon":-3,"sun_elevation":60.3,"sun_azimuth":173.5},'
    '{"lat":53,"lon":0,"sun_elevation":60.4,"sun_azimuth":179.1},'
    '{"lat":53,"lon":3,"sun_elevation":60.4,"sun_azimuth":184.7},'
    '{"lat":54,"lon":-3,"sun_elevation":59.3,"sun_azimuth":173.7},'
    '{"lat":54,"lon":0,"sun_elevation":59.4,"sun_azimuth":179.1},'
    '{"lat":54,"lon":3,"sun_elevation":59.4,"sun_azimuth":184.5},'
    '{"lat":54,"lon":6,"sun_elevation":59.2,"sun_azimuth":189.9}]}\n')


def printed(*words):
    """(exit code, what the command line prints)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(words))
    return code, out.getvalue()


def seen(when, lat, lon):
    """The shadow of a stick there and then: (the bearing it points to, length / height)."""
    elevation, azimuth = solar_position(when, lat, lon)
    assert elevation > 5, "a made-up observation needs the sun up"
    return (azimuth + 180.0) % 360.0, 1.0 / math.tan(math.radians(elevation))


def holds(window, when, key="utc"):
    return window[key][0] <= when.strftime(STAMP) <= window[key][1]


def marked(result, lat, lon):
    """The sign of the map square (6 by 6 degrees) that holds a place."""
    return result["map"].split("\n")[(71 - lat) // 6][(lon + 180) // 6]


def within(bands, value):
    return any(low <= value <= high for low, high in bands)


class TestShadowAsItWas(unittest.TestCase):
    """The old command, word for word: the grid walk it shares with `shadow-cross` moved."""

    def test_the_text_of_one_fixed_shadow(self):
        code, text = printed(*SHADOW)
        self.assertEqual(code, 0)
        self.assertEqual(text, SHADOW_HEAD + "\n".join(row.ljust(60) for row in SHADOW_MAP) + "\n")

    def test_the_json_of_one_fixed_shadow(self):
        self.assertEqual(printed(*SHADOW, "--json"), (0, SHADOW_JSON))

    def test_its_required_words_stay_required(self):
        for missing in ("--time", "--bearing", "--ratio"):
            words = list(SHADOW)
            del words[words.index(missing):words.index(missing) + 2]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli.build_parser().parse_args(words)


class TestShadowTimes(unittest.TestCase):
    PLACE = (40.0, 10.0)
    WHEN = datetime(2024, 6, 21, 9, 30)  # UTC, mid-morning there

    def test_bearing_and_ratio_give_the_one_window_that_holds_the_time(self):
        bearing, ratio = seen(self.WHEN, *self.PLACE)
        result = solar.shadow_times(*self.PLACE, "2024-06-21", bearing, ratio, utc_offset_hours=2)
        self.assertEqual(result["n_windows"], 1)
        window, = result["windows"]
        self.assertTrue(holds(window, self.WHEN), window)
        self.assertTrue(holds(window, datetime(2024, 6, 21, 11, 30), "local"), window)
        self.assertLess(window["minutes"], 60)
        first, last = (datetime.strptime(stamp, STAMP) for stamp in window["utc"])
        self.assertEqual(window["minutes"], (last - first).seconds // 60 + 1)  # both ends
        self.assertEqual(result["target_sun_elevation"],
                         round(solar_position(self.WHEN, *self.PLACE)[0], 1))
        self.assertNotIn("note", result)

    def test_a_ratio_alone_fits_in_the_morning_and_in_the_afternoon(self):
        _bearing, ratio = seen(self.WHEN, *self.PLACE)
        result = solar.shadow_times(*self.PLACE, "2024-06-21", length_ratio=ratio)
        self.assertEqual(result["n_windows"], 2)
        morning, afternoon = result["windows"]
        self.assertTrue(holds(morning, self.WHEN), morning)
        self.assertGreater(afternoon["utc"][0], "2024-06-21 12:00")
        self.assertNotIn("local", morning)  # no offset given: UTC only
        self.assertIsNone(result["expected_sun_azimuth"])

    def test_a_bearing_alone_gives_the_window_that_holds_the_time(self):
        bearing, _ratio = seen(self.WHEN, *self.PLACE)
        result = solar.shadow_times(*self.PLACE, "2024-06-21", shadow_bearing=bearing)
        self.assertEqual(result["n_windows"], 1)
        self.assertTrue(holds(result["windows"][0], self.WHEN), result["windows"])
        self.assertIsNone(result["target_sun_elevation"])

    def test_the_southern_hemisphere_far_east_where_the_day_starts_the_evening_before_in_utc(self):
        place, when = (-30.0, 165.0), datetime(2024, 6, 20, 23, 30)  # the 21st there, open sea
        bearing, ratio = seen(when, *place)
        self.assertTrue(90 < bearing < 270)  # the sun is in the north: the shadow points south
        for offset, local in ((None, None), (10, datetime(2024, 6, 21, 9, 30))):
            result = solar.shadow_times(*place, "2024-06-21", bearing, ratio,
                                        utc_offset_hours=offset)
            self.assertEqual(result["n_windows"], 1, result)
            window, = result["windows"]
            self.assertTrue(holds(window, when), window)
            self.assertLess(window["utc"][0], "2024-06-21")  # not cut at midnight UTC
            self.assertLessEqual(result["day_utc"][0], window["utc"][0])
            if local:
                self.assertTrue(holds(window, local, "local"), window)
                self.assertEqual(result["day_utc"], ["2024-06-20 14:00", "2024-06-21 13:59"])

    def test_the_sun_below_the_horizon_all_day_is_an_answer(self):
        result = solar.shadow_times(80.0, 0.0, "2024-12-21", shadow_bearing=0.0, length_ratio=2.0)
        self.assertEqual((result["n_windows"], result["windows"]), (0, []))
        self.assertEqual(result["sun_up_minutes"], 0)
        self.assertIn("below the horizon all day", result["note"])
        self.assertNotIn("error", result)

    def test_the_sun_up_all_day_and_a_shadow_it_never_throws(self):
        result = solar.shadow_times(80.0, 0.0, "2024-06-21", shadow_bearing=0.0)
        self.assertEqual(result["sun_up_minutes"], 1440)
        self.assertEqual(result["n_windows"], 1)  # a shadow to the north: around noon
        short = solar.shadow_times(80.0, 0.0, "2024-06-21", length_ratio=0.5)  # sun 63 deg high
        self.assertEqual(short["n_windows"], 0)
        self.assertLess(short["sun_elevation_max"], 35)
        self.assertIn(str(short["sun_elevation_max"]), short["note"])
        for lat in (90.0, -90.0):  # the poles themselves
            solar.shadow_times(lat, 0.0, "2024-06-21", shadow_bearing=0.0, length_ratio=2.0)

    def test_what_cannot_be_asked(self):
        for wrong in ({}, {"length_ratio": 0.0}, {"length_ratio": -1.0, "shadow_bearing": 10.0}):
            with self.assertRaises(ValueError, msg=wrong):
                solar.shadow_times(40.0, 10.0, "2024-06-21", **wrong)
        for lat, lon in ((91.0, 0.0), (0.0, 181.0)):
            with self.assertRaises(ValueError):
                solar.shadow_times(lat, lon, "2024-06-21", shadow_bearing=0.0)
        with self.assertRaises(ValueError):
            solar.shadow_times(40.0, 10.0, "21 June", shadow_bearing=0.0)
        for offset in (1e6, float("inf"), float("nan"), -12.5, 14.5):  # no clock is set so
            with self.assertRaises(ValueError, msg=offset):
                solar.shadow_times(40.0, 10.0, "2024-06-21", shadow_bearing=0.0,
                                   utc_offset_hours=offset)
        for offset in (-12.0, 14.0, 5.75):
            solar.shadow_times(40.0, 10.0, "2024-06-21", shadow_bearing=0.0,
                               utc_offset_hours=offset)

    def test_a_window_cut_by_the_edge_of_the_day_says_so(self):
        """Under the midnight sun a shadow to the south is thrown around midnight: the day
        holds the end of one such window and the start of the next."""
        result = solar.shadow_times(80.0, 0.0, "2024-06-21", shadow_bearing=180.0)
        self.assertEqual(result["n_windows"], 2)
        self.assertEqual((result["windows"][0]["utc"][0], result["windows"][1]["utc"][1]),
                         tuple(result["day_utc"]))
        self.assertIn("edge of the day", result["note"])
        noon = solar.shadow_times(80.0, 0.0, "2024-06-21", shadow_bearing=0.0)
        self.assertEqual((noon["n_windows"], "note" in noon), (1, False))


class TestShadowCross(unittest.TestCase):
    PLACE = (40.0, 10.0)  # between the grid's longitudes 9 and 12
    EARLY, LATE = datetime(2024, 3, 20, 8, 0), datetime(2024, 3, 20, 15, 0)  # sun SE, then SW

    def crossed(self, place=PLACE, early=EARLY, late=LATE, parts=("br", "br"), **more):
        """Two shadows of one place; `parts` says what was measured of each (b, r or br)."""
        observations = []
        for when, part in zip((early, late), parts):
            bearing, ratio = seen(when, *place)
            observations.append((when.strftime(STAMP), bearing if "b" in part else None,
                                 ratio if "r" in part else None))
        return solar.shadow_cross(*observations, **more)

    def assert_holds(self, result, lat, lon):
        self.assertEqual(marked(result, lat, lon), "#", result["map"])
        self.assertTrue(within(result["latitude_bands"], lat), result["latitude_bands"])
        self.assertTrue(within(result["longitude_bands"], lon), result["longitude_bands"])

    def assert_clearly_smaller(self, result):
        self.assertGreater(result["n_matches"], 0)
        self.assertLess(result["n_matches"], 0.6 * min(result["n_matches_each"]), result)
        self.assertNotIn("note", result)

    def test_two_whole_shadows_cross_at_the_place(self):
        result = self.crossed()
        self.assert_holds(result, 40, 9)
        self.assert_clearly_smaller(result)
        self.assertEqual(result["utc"], ["2024-03-20 08:00", "2024-03-20 15:00"])
        self.assertEqual(result["minutes_apart"], 420)
        self.assertGreater(result["sun_moved_deg"], 90)
        self.assertTrue(any(low < high for low, high in result["longitude_bands"]),
                        result["longitude_bands"])  # neighbours on the grid are one band
        for sample in result["matches_sample"]:
            self.assertEqual(len(sample["sun_elevation"]), 2)

    def test_each_band_is_the_one_shadow_reports(self):
        result = self.crossed()
        for index, when in enumerate((self.EARLY, self.LATE)):
            bearing, ratio = seen(when, *self.PLACE)
            alone = shadow_search(when.strftime("%Y-%m-%d"), when.strftime("%H:%M"), 0,
                                  bearing, ratio)
            self.assertEqual(result["n_matches_each"][index], alone["n_matches"])
            self.assertEqual(result["target_sun_elevation"][index],
                             alone["target_sun_elevation"])
            self.assertEqual(result["expected_sun_azimuth"][index],
                             alone["expected_sun_azimuth"])

    def test_two_ratios_alone_are_two_rings_that_cross(self):
        result = self.crossed(parts=("r", "r"))
        self.assert_holds(result, 40, 9)
        self.assertLess(result["n_matches"], 0.1 * min(result["n_matches_each"]), result)
        self.assertEqual(result["expected_sun_azimuth"], [None, None])
        north, south = sorted(result["latitude_bands"], reverse=True)  # and its mirror image
        self.assertTrue(south[1] < 0 < north[0], result["latitude_bands"])
        self.assertNotIn("note", result)

    def test_two_bearings_alone(self):
        result = self.crossed(parts=("b", "b"))
        self.assert_holds(result, 40, 9)
        self.assert_clearly_smaller(result)
        self.assertEqual(result["target_sun_elevation"], [None, None])

    def test_a_bearing_of_one_and_a_ratio_of_the_other(self):
        result = self.crossed(parts=("b", "r"))
        self.assert_holds(result, 40, 9)
        self.assert_clearly_smaller(result)

    def test_the_southern_hemisphere(self):
        result = self.crossed(place=(-30.0, 165.0), early=datetime(2024, 6, 20, 22, 30),
                              late=datetime(2024, 6, 21, 4, 30))
        self.assert_holds(result, -30, 165)
        self.assert_clearly_smaller(result)
        self.assertFalse(within(result["latitude_bands"], 30))

    def test_nearly_the_same_time_is_said_plainly(self):
        for late in (datetime(2024, 3, 20, 8, 10), self.EARLY,
                     datetime(2024, 3, 21, 8, 0)):  # the same hour a day on: no other sun
            for parts in (("br", "br"), ("r", "r"), ("b", "b")):
                result = self.crossed(late=late, parts=parts)
                self.assert_holds(result, 40, 9)  # still an answer: the one band
                self.assertIn("nearly the same time of day", result["note"], late)
                self.assertIn(f"only {result['sun_moved_deg']} deg", result["note"])
                self.assertLess(result["sun_moved_deg"], 3)
                self.assertGreater(result["n_matches"], 0.5 * min(result["n_matches_each"]))

    def test_the_same_hour_a_season_on_is_another_sun(self):
        result = self.crossed(late=datetime(2024, 6, 19, 8, 0), parts=("r", "r"))
        self.assertGreater(result["sun_moved_deg"], 20)
        self.assert_holds(result, 40, 9)
        self.assert_clearly_smaller(result)

    def test_shadows_no_place_throws_both(self):
        north = (self.EARLY.strftime(STAMP), 0.0, 1.0)
        south = (self.EARLY.strftime(STAMP), 180.0, 1.0)
        result = solar.shadow_cross(north, south)
        self.assertEqual((result["n_matches"], result["latitude_bands"]), (0, []))
        self.assertGreater(min(result["n_matches_each"]), 0)
        self.assertIn("no place", result["note"])
        self.assertNotIn("nearly the same time", result["note"])  # they are, but not one band
        self.assertNotIn("#", result["map"])

    def test_a_band_that_reaches_the_edge_of_the_grid_says_so(self):
        """The grid ends at 70 N and 60 S: a band cut there may go on, and a place beyond
        it is no fault of the two times."""
        summer = datetime(2024, 6, 21, 8, 0), datetime(2024, 6, 21, 16, 0)
        cut = self.crossed((71.0, 0.0), *summer)
        self.assertEqual(cut["latitude_bands"][-1][1], 70)
        self.assertIn("edge of the grid", cut["note"])
        beyond = self.crossed((80.0, 0.0), *summer)
        self.assertEqual(beyond["n_matches"], 0)
        self.assertIn("beyond", beyond["note"])
        self.assertNotIn("edge of the grid", self.crossed().get("note", ""))

    def test_a_band_across_the_180th_meridian_is_one_band(self):
        place = (0.0, 179.0)  # open sea
        result = self.crossed(place, datetime(2024, 6, 21, 21, 0), datetime(2024, 6, 22, 2, 0))
        self.assertEqual(marked(result, 0, 179), "#", result["map"])
        (west, east), = result["longitude_bands"]  # from 177 E over the 180th to 180 W
        self.assertGreater(west, east)
        self.assertTrue(west <= 177 and east >= -180)
        self.assertEqual(solar._lon_bands([-180, -177, 0, 3, 174, 177]),
                         [[0, 3], [174, -177]])
        self.assertEqual(solar._lon_bands(range(-180, 180, 3)), [[-180, 177]])
        self.assertEqual(solar._lon_bands([-180, 9]), [[-180, -180], [9, 9]])

    def test_what_cannot_be_asked(self):
        good = ("2024-06-21 07:00", 250.0, 1.5)
        for bad in (("2024-06-21 07:00", None, None), ("2024-06-21 07:00", None, 0.0),
                    ("21 June, 7 o'clock", 250.0, 1.5)):
            with self.assertRaises(ValueError, msg=bad):
                solar.shadow_cross(good, bad)

    def test_a_time_may_name_its_own_offset(self):
        plain = solar.shadow_cross(("2024-06-21 07:00", 250.0, 1.5),
                                   ("2024-06-21 14:00", 60.0, 1.0))
        offset = solar.shadow_cross(("2024-06-21T09:00+02:00", 250.0, 1.5),
                                    ("2024-06-21T14:00Z", 60.0, 1.0))
        self.assertEqual(plain, offset)


class TestCommandLine(unittest.TestCase):
    def test_shadow_time_prints_its_windows(self):
        bearing, ratio = seen(datetime(2024, 6, 21, 9, 30), 40.0, 10.0)
        words = ["shadow-time", "--lat", "40.0", "--lon", "10.0", "--date", "2024-06-21",
                 "--utc-offset", "2", "--bearing", str(bearing), "--ratio", str(ratio)]
        code, text = printed(*words)
        self.assertEqual(code, 0)
        self.assertIn("windows: 1", text)
        self.assertRegex(text, r"UTC 2024-06-21 09:\d\d to 2024-06-21 \d\d:\d\d")
        self.assertRegex(text, r"local 2024-06-21 11:\d\d to")
        code, told = printed(*words, "--json")
        result = json.loads(told)
        self.assertEqual((code, result["n_windows"]), (0, 1))
        self.assertTrue(holds(result["windows"][0], datetime(2024, 6, 21, 9, 30)))

    def test_shadow_time_without_a_fit_ends_well(self):
        code, text = printed("shadow-time", "--lat", "80.0", "--lon", "0.0", "--date",
                             "2024-12-21", "--ratio", "2")
        self.assertEqual(code, 0)
        self.assertIn("windows: 0", text)
        self.assertIn("below the horizon all day", text)

    def test_shadow_time_needs_something_measured(self):
        code, text = printed("shadow-time", "--lat", "40.0", "--lon", "10.0", "--date",
                             "2024-06-21")
        self.assertEqual(code, 1)
        self.assertIn("bearing", json.loads(text)["error"])

    def test_shadow_cross_prints_its_map(self):
        early, late = datetime(2024, 3, 20, 8, 0), datetime(2024, 3, 20, 15, 0)
        words = ["shadow-cross"]
        for number, when in (("1", early), ("2", late)):
            bearing, ratio = seen(when, 40.0, 10.0)
            words += ["--utc" + number, when.strftime(STAMP), "--bearing" + number, str(bearing),
                      "--ratio" + number, str(ratio)]
        code, text = printed(*words)
        self.assertEqual(code, 0)
        self.assertIn("# = fits both   . = fits one", text)
        self.assertEqual(text.split("\n")[-18][31], "#")  # the map square of 40 N, 9 E
        code, told = printed(*words, "--json")
        result = json.loads(told)
        self.assertEqual(code, 0)
        self.assertNotIn("map", result)
        self.assertTrue(within(result["latitude_bands"], 40))

    def test_shadow_cross_with_a_ratio_only(self):
        code, told = printed("shadow-cross", "--utc1", "2024-06-21 07:00", "--ratio1", "1.5",
                             "--utc2", "2024-06-21 14:00", "--bearing2", "60", "--json")
        result = json.loads(told)
        self.assertEqual(code, 0)
        self.assertEqual(result["expected_sun_azimuth"], [None, 240.0])


if __name__ == "__main__":
    unittest.main()
