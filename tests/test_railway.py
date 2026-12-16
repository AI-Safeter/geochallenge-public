"""providers.railway (OpenRailwayMap facility, Overpass line walk) and its corridor hook.

No network: every HTTP call and Overpass query is mocked; caches go to a temp dir.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

from geochallenge import corridor as cor
from geochallenge.providers import overpass, railway

CACHE_TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
ZDUMBAL = {"name": "Žďumbál nad Kvákavou", "lat": 49.56263, "lon": 13.93924}
HAFSOV = {"name": "Hafšov", "lat": 49.348838, "lon": 14.4244906}
FACILITY_HAFSOV = [{"osm_id": 700500, "name": "Hafšov", "railway": "station", "ref": None,
                    "uic_ref": "5400001", "railway:ref": "300001", "operator": "Správa železnic",
                    "wikidata": "Q2", "latitude": 49.3469866, "longitude": 14.4181108,
                    "rank": 12}]


def _node(osm_id, name, lat, lon, railway_tag="halt", **tags):
    return {"type": "node", "id": osm_id, "lat": lat, "lon": lon,
            "tags": {"name": name, "railway": railway_tag, **tags}}


LINE_830 = {"type": "relation", "id": 7018,
            "tags": {"type": "route", "route": "tracks", "ref": "830",
                     "name": "830 - Bekov - Mručín - Hýkalov - Čimčarov"}}
LINE_831 = {"type": "relation", "id": 7019,
            "tags": {"type": "route", "route": "tracks", "ref": "831",
                     "name": "831 - Žďumbál nad Kvákavou - Dolní Mumlákov na Mlsné - Hafšov"}}
BZUCIVA = _node(700601, "Bzučivá zastávka", 49.4189436, 14.3671574, ele="300",
               wikidata="Q1")
WAY_STOP = {"type": "way", "id": 77, "center": {"lat": 49.45, "lon": 14.25},
            "tags": {"name": "Station area", "railway": "station"}}
FAR_STOP = _node(9, "Beyond Žďumbál", 49.80, 13.60)  # on a shared line, outside the ellipse


class TestFacility(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=CACHE_TMP)
        self._env = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self._tmp.name})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_parses_and_caches(self):
        body = json.dumps(FACILITY_HAFSOV).encode()
        with mock.patch.object(railway, "http_bytes", return_value=body) as http:
            first = railway.facility("Hafsov")
            second = railway.facility("Hafsov")
        self.assertEqual(http.call_count, 1)  # the second answer came from the cache
        self.assertEqual(first, second)
        hit = first[0]
        self.assertEqual((hit["name"], hit["railway"], hit["lat"], hit["lon"]),
                         ("Hafšov", "station", 49.3469866, 14.4181108))
        self.assertEqual(hit["uic_ref"], "5400001")
        url = http.call_args.args[0]
        self.assertTrue(url.startswith(railway.FACILITY_API + "?q=Hafsov"))
        self.assertLessEqual(http.call_args.kwargs["timeout"], 10)  # short, few tries
        self.assertEqual(http.call_args.kwargs["retries"], 1)

    def test_failure_is_empty_and_not_cached(self):
        with mock.patch.object(railway, "http_bytes", side_effect=RuntimeError("timed out")):
            self.assertEqual(railway.facility("Hafsov"), [])
        with mock.patch.object(railway, "http_bytes", return_value=b"<html>502</html>"):
            self.assertEqual(railway.facility("Hafsov"), [])
        with mock.patch.object(railway, "http_bytes", return_value=b'{"detail": "bad"}'):
            self.assertEqual(railway.facility("Hafsov"), [])
        with mock.patch.object(railway, "http_bytes", return_value=b"[]"):
            self.assertEqual(railway.facility("Hafsov"), [])  # no match: asked again later
        body = json.dumps(FACILITY_HAFSOV).encode()
        with mock.patch.object(railway, "http_bytes", return_value=body) as http:
            self.assertEqual(len(railway.facility("Hafsov")), 1)  # nothing bad was cached
        http.assert_called_once()

    def test_empty_query_makes_no_request(self):
        with mock.patch.object(railway, "http_bytes") as http:
            self.assertEqual(railway.facility("  "), [])
        http.assert_not_called()

    def test_hits_without_coordinates_are_dropped(self):
        body = json.dumps([{"name": "No coords", "railway": "halt"}] + FACILITY_HAFSOV).encode()
        with mock.patch.object(railway, "http_bytes", return_value=body):
            self.assertEqual([hit["name"] for hit in railway.facility("x")],
                             ["Hafšov"])


class TestTownStations(unittest.TestCase):
    def test_named_nearby_stops_only_nearest_first(self):
        hits = [{"name": name, "railway": kind, "lat": lat, "lon": lon}
                for name, kind, lat, lon in (
            ("Hafšov zastávka", "halt", 49.360, 14.400),
            ("Hafšov", "station", 49.3469866, 14.4181108),
            ("Hafšov depo", "yard", 49.347, 14.419),         # not a stop
            ("Pípalky", "halt", 49.340, 14.410),             # another name
            ("Hafšov", "station", 50.50, 12.00))]            # far away: another place
        with mock.patch.object(railway, "facility", return_value=hits):
            stations = railway.town_stations(HAFSOV)
        self.assertEqual([s["name"] for s in stations], ["Hafšov", "Hafšov zastávka"])
        self.assertLess(stations[0]["distance_km"], stations[1]["distance_km"])

    def test_nameless_point_skips_the_api(self):
        with mock.patch.object(railway, "facility") as api:
            self.assertEqual(railway.town_stations({"lat": 49.4, "lon": 14.3, "name": None}), [])
        api.assert_not_called()


class TestLineHalts(unittest.TestCase):
    def _walk(self, towns, reply=None, stations=(), error=None, **kw):
        seen = {}

        def query(ql, timeout=90, use_cache=True, budget_s=None):
            seen.update(ql=ql, budget_s=budget_s)
            if error:
                raise error
            return reply

        def town_stations(town):
            return [dict(point) for point in stations if point["town"] == town.get("name")]

        with mock.patch.object(overpass, "query", side_effect=query), \
                mock.patch.object(railway, "town_stations", side_effect=town_stations):
            result = railway.line_halts(towns, **kw)
        return result, seen

    def test_two_towns_walk_shared_lines_inside_the_ellipse(self):
        reply = {"elements": [LINE_830, LINE_831, BZUCIVA, WAY_STOP, FAR_STOP, dict(BZUCIVA)]}
        stations = [{"town": "Žďumbál nad Kvákavou", "name": "Žďumbál nad Kvákavou",
                     "lat": 49.5545, "lon": 13.9440}]
        result, seen = self._walk([ZDUMBAL, HAFSOV], reply, stations=stations)
        ql = seen["ql"]
        self.assertIn('way[railway~"^(rail|narrow_gauge|light_rail)$"](around:60,49.5545000,'
                      '13.9440000);', ql)                       # Žďumbál: seeded at its station
        self.assertIn('nwr[railway~"^(station|halt)$"](around:3000,49.3488380,14.4244906)', ql)
        self.assertIn("rel.r0.r1->.lines;", ql)                 # lines shared by both towns
        self.assertIn('nwr["railway"="halt"](', ql)
        self.assertIsNotNone(seen["budget_s"])                  # bounded retries
        self.assertNotIn("error", result)
        self.assertEqual([e["tags"]["name"] for e in result["elements"]],
                         ["Station area", "Bzučivá zastávka"])  # far stop dropped, no twin
        bzuciva = result["elements"][1]
        self.assertEqual(set(bzuciva), {"type", "id", "lat", "lon", "distance_km", "bearing",
                                        "tags"})
        self.assertEqual((bzuciva["lat"], bzuciva["lon"]), (49.4189436, 14.3671574))
        self.assertNotIn("ele", bzuciva["tags"])                # same tag filter as around
        self.assertEqual(bzuciva["tags"]["wikidata"], "Q1")
        self.assertEqual(result["elements"][0]["type"], "way")  # centre of a mapped area
        self.assertEqual([line["ref"] for line in result["lines"]], ["830", "831"])
        self.assertEqual([s["source"] for s in result["seeds"]], ["openrailwaymap", "osm_near"])

    def test_one_town_keeps_stops_within_the_radius(self):
        near = _node(1, "Near", 49.50, 14.00)
        far = _node(2, "Far", 49.95, 13.94)                     # ~43 km north
        result, seen = self._walk([ZDUMBAL], {"elements": [LINE_830, near, far]}, radius_km=30)
        self.assertIn("rel.r0->.lines;", seen["ql"])
        self.assertNotIn(".r1", seen["ql"])
        self.assertEqual([e["tags"]["name"] for e in result["elements"]], ["Near"])

    def test_bbox_covers_the_search_area(self):
        south, west, north, east = railway._bbox([ZDUMBAL, HAFSOV], 45, 1.5, 3.0)
        for town in (ZDUMBAL, HAFSOV):
            self.assertTrue(south < town["lat"] < north and west < town["lon"] < east)
        south, west, north, east = railway._bbox([ZDUMBAL], 45, 1.5, 3.0)
        self.assertAlmostEqual(north - south, 2 * 45 / 111.195, places=3)

    def test_failures_report_an_error_and_no_elements(self):
        result, _ = self._walk([ZDUMBAL, HAFSOV], error=RuntimeError("Overpass unavailable"))
        self.assertEqual(result["elements"], [])
        self.assertIn("Overpass unavailable", result["error"])
        cut = {"elements": [BZUCIVA], "remark": "runtime error: Query timed out in \"query\""}
        result, _ = self._walk([ZDUMBAL, HAFSOV], cut)
        self.assertEqual(result["elements"], [])                # partial answer not used
        self.assertIn("timed out", result["error"])
        result, _ = self._walk([ZDUMBAL, HAFSOV], {"elements": [BZUCIVA]})  # no shared line
        self.assertIn("no route relation shared by", result["error"])
        result, _ = self._walk([ZDUMBAL], {"elements": [LINE_830]})
        self.assertIn("no stop", result["error"])
        self.assertIn("one or two towns", railway.line_halts([])["error"])

    # the area search of the same stop kinds, carried by the walk's query
    AREA = (49.455, 14.18, 31000)
    COUNT_2 = {"type": "count", "id": 0, "tags": {"nodes": "2", "ways": "0", "relations": "0",
                                                  "areas": "0", "total": "2"}}

    def test_without_an_area_the_query_is_the_walk_alone(self):
        _, seen = self._walk([ZDUMBAL, HAFSOV], {"elements": [LINE_831, BZUCIVA]})
        self.assertNotIn("out count", seen["ql"])
        self.assertNotIn(".zone", seen["ql"])
        self.assertTrue(seen["ql"].endswith(".lines out tags;\n.stops out center tags;"))

    def test_area_rides_along_after_a_count_row(self):
        area_stop = _node(50, "Area halt", 49.45, 14.20)
        reply = {"elements": [LINE_831, BZUCIVA, self.COUNT_2, area_stop, dict(BZUCIVA)]}
        result, seen = self._walk([ZDUMBAL, HAFSOV], reply, area=self.AREA)
        ql = seen["ql"]
        self.assertIn('nwr["railway"="halt"](around:31000,49.455,14.18);', ql)
        self.assertIn('nwr["railway"="station"](around:31000,49.455,14.18);', ql)
        self.assertTrue(ql.endswith(".stops out center tags;\n(\n"
                                    '  nwr["railway"="halt"](around:31000,49.455,14.18);\n'
                                    '  nwr["railway"="station"](around:31000,49.455,14.18);\n'
                                    ")->.zone;\n.zone out count;\n.zone out center tags;"))
        self.assertEqual([e["tags"]["name"] for e in result["elements"]], ["Bzučivá zastávka"])
        # the same list `overpass.around` makes of these elements around the circle's centre
        with mock.patch.object(overpass, "query",
                               return_value={"elements": [area_stop, dict(BZUCIVA)]}):
            expected = overpass.around(49.455, 14.18, ["railway=halt", "railway=station"],
                                       radius=31000)
        self.assertEqual(result["area"]["elements"], expected["elements"])
        self.assertNotIn("ele", result["area"]["elements"][0]["tags"])  # KEEP_TAGS only

    def test_area_comes_back_when_the_walk_finds_no_line(self):
        reply = {"elements": [self.COUNT_2, dict(BZUCIVA), _node(50, "Area halt", 49.45, 14.2)]}
        result, _ = self._walk([ZDUMBAL, HAFSOV], reply, area=self.AREA)
        self.assertIn("no route relation", result["error"])
        self.assertEqual(result["area"]["count"], 2)

    def test_an_incomplete_reply_leaves_the_area_to_the_caller(self):
        area_stop = _node(50, "Area halt", 49.45, 14.20)
        # one element short of the count: the walk stands, the area list is unknown
        result, _ = self._walk([ZDUMBAL, HAFSOV], {"elements": [LINE_831, BZUCIVA, self.COUNT_2,
                                                             area_stop]}, area=self.AREA)
        self.assertNotIn("area", result)
        self.assertEqual([e["tags"]["name"] for e in result["elements"]], ["Bzučivá zastávka"])
        # no count row: the sets cannot be told apart, neither list is used
        result, _ = self._walk([ZDUMBAL, HAFSOV], {"elements": [LINE_831, BZUCIVA, area_stop]},
                               area=self.AREA)
        self.assertNotIn("area", result)
        self.assertEqual(result["elements"], [])
        self.assertIn("no area marker", result["error"])
        # cut short on the server, or no answer at all
        cut = {"elements": [LINE_831, BZUCIVA, self.COUNT_2, area_stop, dict(BZUCIVA)],
               "remark": "runtime error: Query timed out in \"query\""}
        result, _ = self._walk([ZDUMBAL, HAFSOV], cut, area=self.AREA)
        self.assertNotIn("area", result)
        result, _ = self._walk([ZDUMBAL, HAFSOV], error=RuntimeError("Overpass unavailable"),
                               area=self.AREA)
        self.assertNotIn("area", result)

    def test_around_query_text_is_unchanged(self):
        """`around`'s cache keys survive the refactor: the same QL as before."""
        seen = []
        with mock.patch.object(overpass, "query",
                               side_effect=lambda ql, **kw: seen.append(ql) or {"elements": []}):
            overpass.around(49.4, 14.3, ["railway=halt", "railway=station"], radius=45000,
                            timeout=180)
        self.assertEqual(seen, ['[out:json][timeout:180];\n(\n'
                                '  nwr["railway"="halt"](around:45000,49.4,14.3);\n'
                                '  nwr["railway"="station"](around:45000,49.4,14.3);\n'
                                ');\nout center tags;'])


class TestOverpassBudget(unittest.TestCase):
    def setUp(self):
        # overpass keeps per-server marks and daily counts under the cache: each test gets
        # a fresh one, and a GEOCHALLENGE_OVERPASS of the shell does not change the list
        self._tmp = tempfile.TemporaryDirectory(dir=CACHE_TMP)
        self._env = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self._tmp.name})
        self._env.start()
        os.environ.pop("GEOCHALLENGE_OVERPASS", None)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_budget_stops_the_retries(self):
        clock = [0.0]
        timeouts = []

        def fake(url, timeout=None, **kwargs):
            timeouts.append(timeout)
            clock[0] += 40.0
            raise RuntimeError("HTTP 502")

        with mock.patch.object(overpass, "http_request", side_effect=fake), \
                mock.patch.object(overpass.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(overpass.time, "sleep"):
            with self.assertRaises(RuntimeError) as caught:
                overpass.query("[out:json];budget", timeout=135, use_cache=False, budget_s=100)
        self.assertEqual(timeouts, [100, 60, 20])               # each try cut to the time left
        self.assertIn("within 100 s", str(caught.exception))

    def test_runtime_error_reply_is_not_cached(self):
        reply = '{"elements": [], "remark": "runtime error: Query timed out"}'
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as cache_root, \
                mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": cache_root}), \
                mock.patch.object(overpass, "http_request", return_value=reply) as http:
            overpass.query("remark-test-query")
            overpass.query("remark-test-query")
        self.assertEqual(http.call_count, 2)
        self.assertIsNone(overpass.runtime_error({"elements": [], "remark": "note: ok"}))


class FakeSession:
    def __init__(self, query):
        self.query = query

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def vpr(self, images):
        return {"similarities": [0.3 if "/000_" in path else 0.1 for path in images]}


CITIES = [[ZDUMBAL["lat"], ZDUMBAL["lon"], "CZ", ZDUMBAL["name"]],
          [HAFSOV["lat"], HAFSOV["lon"], "CZ", HAFSOV["name"]]]


class TestCorridorLineWalk(unittest.TestCase):
    """corridor uses the walk's stops for railway kinds and falls back to the area search."""

    def _run(self, walk=None, clue=("To ZdumbalnK", "Hafsov"), accepted=(), area=None,
             area_error=None, **kw):
        around_calls, walk_calls = [], []
        area = area if area is not None else [_node(50, "Area halt", 49.45, 14.20)]

        def around(lat, lon, tags, radius=250, timeout=90, named_only=False):
            around_calls.append((lat, lon, radius))
            if area_error == "cut":  # Overpass HTTP 200 with a runtime-error remark
                return {"elements": [dict(e, distance_km=1.0) for e in area],
                        "remark": "runtime error: Query timed out"}
            if area_error:
                raise RuntimeError(area_error)  # as overpass.around does when all servers fail
            return {"elements": [dict(e, distance_km=1.0) for e in area]}

        def line_halts(towns, **kwargs):
            walk_calls.append((towns, kwargs))
            if isinstance(walk, Exception):
                raise walk
            return walk

        def near(lat, lon, radius=300, limit=6):
            return [{"title": f"File:{lat}_{k}.jpg", "url": f"https://x/{lat}_{k}.jpg",
                     "lat": None, "lon": None} for k in range(3)]

        def verify(query, ref, session=None, diagnostics=True):
            ok = int(os.path.basename(ref)[:3]) in accepted
            return {"same_place": ok, "frac50": 0.008 if ok else 0.0,
                    "frac90": 0.004 if ok else 0.0,
                    "reasons": [] if ok else ["low confident-certainty fraction"]}

        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as tmp, \
                mock.patch.object(cor, "_cities", return_value=CITIES), \
                mock.patch.object(cor, "ocr_towns", return_value=[]), \
                mock.patch.object(cor, "attribution", return_value={}), \
                mock.patch("geochallenge.providers.overpass.around", side_effect=around), \
                mock.patch("geochallenge.providers.railway.line_halts", side_effect=line_halts), \
                mock.patch.object(cor, "commons_near", side_effect=near), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch.object(cor, "_download", side_effect=lambda url, path: path), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession), \
                mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify):
            if "lat" not in kw:
                kw["clue"] = list(clue)
            result = cor.corridor("q.jpg", out=tmp, countries=["CZ"], **kw)
        return result, around_calls, walk_calls

    @staticmethod
    def _walk(*elements):
        return {"elements": [dict(e, distance_km=5.0, bearing=90.0) for e in elements],
                "lines": [{"id": 7019, "route": "tracks", "ref": "831",
                           "name": "831 - Žďumbál nad Kvákavou - Dolní Mumlákov na Mlsné"
                                   " - Hafšov"}],
                "seeds": [{"town": ZDUMBAL["name"], "source": "openrailwaymap",
                           "stations": [ZDUMBAL["name"]]}],
                "seconds": 1.0, "cached": False}

    def test_two_towns_list_the_walked_line_first_then_the_area(self):
        area = [_node(50, "Area halt", 49.45, 14.20), BZUCIVA]   # the area also lists Bzučivá
        result, around_calls, walk_calls = self._run(self._walk(BZUCIVA, FAR_STOP), area=area)
        self.assertEqual(len(around_calls), 1)                  # the area is still searched
        towns, kwargs = walk_calls[0]
        self.assertEqual([t["name"] for t in towns], [ZDUMBAL["name"], HAFSOV["name"]])
        self.assertEqual(kwargs["kinds"], ["railway=halt", "railway=station"])
        self.assertEqual(kwargs["ellipse"], cor.LINE_ELLIPSE)
        self.assertLessEqual(kwargs["budget_s"], cor.BUDGET_S * cor.LINE_SHARE)
        self.assertEqual(result["site_source"], "line")
        # FAR_STOP is outside the corridor ellipse; Bzučivá once (line), then the area halt
        self.assertEqual(result["sites_found"], 2)
        self.assertEqual(result["on_line_sites"], 1)
        self.assertEqual(result["rows"][0]["site"], "Bzučivá zastávka")  # listed first: 000_
        self.assertIn("between", result["mode"])
        self.assertEqual(result["line_walk"][0]["halts"], 2)
        self.assertEqual(result["line_walk"][0]["lines"],
                         ["831 - Žďumbál nad Kvákavou - Dolní Mumlákov na Mlsné - Hafšov"
                          " (tracks)"])
        self.assertEqual(result["verdict"], "NONE")
        self.assertNotIn("line_walk_note", result)

    def test_a_failed_area_search_makes_a_line_found_partial(self):
        """Stops off the walked lines were never scored: they cannot be ruled out."""
        for failure in ("all Overpass servers failed", "cut"):
            result, _, _ = self._run(self._walk(BZUCIVA), accepted={0}, area_error=failure)
            self.assertEqual(result["verdict"], "LEAD", failure)
            self.assertTrue(result["partial"])
            self.assertIn("area search failed", result["error"])
            self.assertEqual(result["candidate"]["site"], "Bzučivá zastávka")
            self.assertIsNone(result["found"])

    def test_a_cut_short_area_list_makes_a_found_partial_without_a_walk_too(self):
        result, _, _ = self._run({"elements": [], "error": "walk failed"}, accepted={0},
                                 area=[BZUCIVA], area_error="cut")
        self.assertEqual(result["site_source"], "area")
        self.assertEqual(result["verdict"], "LEAD")
        self.assertTrue(result["partial"])
        self.assertIn("cut short", result["error"])

    def test_around_passes_the_cut_short_remark_on(self):
        from geochallenge.providers import overpass
        node = {"type": "node", "id": 1, "lat": 49.4, "lon": 14.3, "tags": {"name": "X"}}
        cut = {"elements": [node], "remark": "runtime error: Query timed out in \"query\""}
        with mock.patch.object(overpass, "query", return_value=cut):
            self.assertIn("timed out", overpass.around(49.4, 14.3, ["railway=halt"])["remark"])
        with mock.patch.object(overpass, "query", return_value={"elements": [node]}):
            self.assertNotIn("remark", overpass.around(49.4, 14.3, ["railway=halt"]))

    def test_a_failed_area_search_without_a_walk_is_none_not_a_crash(self):
        result, _, _ = self._run({"elements": [], "error": "walk failed"},
                                 area_error="all Overpass servers failed")
        self.assertEqual(result["verdict"], "NONE")
        self.assertIn("all Overpass servers failed", result["error"])

    def test_verdict_rule_is_unchanged_on_line_sites(self):
        rival = _node(8, "Rival halt", 49.45, 14.27)
        result, _, _ = self._run(self._walk(BZUCIVA, rival), accepted={0})
        self.assertEqual(result["verdict"], "FOUND")
        self.assertEqual(result["found"]["site"], "Bzučivá zastávka")
        self.assertEqual((result["found"]["lat"], result["found"]["lon"]),
                         (49.4189436, 14.3671574))
        self.assertNotIn("line_walk_note", result)
        both, _, _ = self._run(self._walk(BZUCIVA, rival), accepted={0, 1})
        self.assertEqual(both["verdict"], "AMBIGUOUS")          # look-alikes stay a lead

    def test_an_area_list_from_the_walk_replaces_the_around_query(self):
        area_halt = dict(_node(50, "Area halt", 49.45, 14.20), distance_km=1.0)
        walk = dict(self._walk(BZUCIVA), area={"elements": [area_halt]})
        result, around_calls, walk_calls = self._run(walk)
        self.assertEqual(around_calls, [])                      # one query for the pair
        lat, lon, radius_m = walk_calls[0][1]["area"]           # the corridor's own circle
        self.assertAlmostEqual(lat, (ZDUMBAL["lat"] + HAFSOV["lat"]) / 2)
        self.assertGreater(radius_m, 20000)
        self.assertTrue(result["line_walk"][0]["area_in_walk"])
        self.assertEqual((result["site_source"], result["sites_found"]), ("line", 2))
        # a walk that found no line still hands its area list over
        failed = {"elements": [], "error": "no route relation", "area": {"elements": [area_halt]}}
        result, around_calls, _ = self._run(failed)
        self.assertEqual((around_calls, result["site_source"]), ([], "area"))
        self.assertEqual(result["sites_found"], 1)
        with mock.patch.object(cor, "AREA_IN_WALK", False):     # switched off: two queries
            result, around_calls, walk_calls = self._run(walk)
        self.assertNotIn("area", walk_calls[0][1])
        self.assertEqual(len(around_calls), 1)
        self.assertNotIn("area_in_walk", result["line_walk"][0])

    def test_failed_walk_falls_back_to_the_area(self):
        for walk in ({"elements": [], "error": "overpass: HTTP 502"},
                     RuntimeError("boom"), None):
            result, around_calls, walk_calls = self._run(walk)
            self.assertEqual(len(walk_calls), 1)
            self.assertEqual(len(around_calls), 1)              # today's ellipse search
            self.assertEqual(result["site_source"], "area")
            self.assertTrue(result["line_walk"][0]["fallback"])
            self.assertEqual(result["sites_found"], 1)
            self.assertNotIn("line_walk_note", result)
        self.assertIn("boom", self._run(RuntimeError("boom"))[0]["line_walk"][0]["fallback"])

    def test_one_point_walks_its_lines_within_the_radius(self):
        result, around_calls, walk_calls = self._run(self._walk(BZUCIVA), lat=49.40, lon=14.35,
                                                     radius_km=30)
        towns, kwargs = walk_calls[0]
        self.assertEqual(towns, [{"lat": 49.40, "lon": 14.35, "name": None}])
        self.assertEqual(kwargs["radius_km"], 30)
        self.assertEqual(len(around_calls), 1)                  # nothing in the circle dropped
        self.assertEqual(result["site_source"], "line")
        self.assertEqual(result["sites_found"], 2)

    def test_other_kinds_or_opt_out_skip_the_walk(self):
        for kw in ({"kinds": ("amenity=bus_station",)},
                   {"kinds": ("railway=halt", "amenity=bus_station")},
                   {"line_walk": False}):
            result, around_calls, walk_calls = self._run(self._walk(BZUCIVA), **kw)
            self.assertEqual(walk_calls, [], kw)
            self.assertEqual(len(around_calls), 1)
            self.assertEqual(result["site_source"], "area")
            self.assertNotIn("line_walk", result)

    def test_cli_flag(self):
        from geochallenge import cli
        for argv, expected in ((["--no-line-walk"], False), ([], True)):
            args = cli.build_parser().parse_args(
                ["corridor", "q.jpg", "--clue", "Hafsov", "--out", "o"] + argv)
            with mock.patch("geochallenge.corridor.corridor",
                            return_value={"verdict": "NONE"}) as run:
                cli.cmd_corridor(args)
            self.assertIs(run.call_args.kwargs["line_walk"], expected)


if __name__ == "__main__":
    unittest.main()
