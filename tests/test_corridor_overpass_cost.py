"""corridor's Overpass bill: requests counted at urlopen, verdicts compared.

Offline: urllib's urlopen is a scripted fake Overpass server (any other URL fails the
test), the clock is fake and every cache goes to a temp dir. The fake tells the queries
apart by their text: a country's town list, a railway line walk, an `around` area search.

Measured with this harness on main (b66dc10) and after the change, same verdict summaries:
two sign towns 2 requests -> 1 (walk + area in one query); one sign town, three OCR words
naming nothing, countries CZ/SK/AT and every server answering 502: 99 requests (9 country
queries x 9 tries, walk 9, area 9) -> 45 (3 country queries, walk 9, area 9).
"""
import email.message
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from geochallenge import corridor as cor
from geochallenge.providers import overpass, railway

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()
ZDUMBAL = {"name": "Žďumbál nad Kvákavou", "lat": 49.56263, "lon": 13.93924}
HAFSOV = {"name": "Hafšov", "lat": 49.348838, "lon": 14.4244906}
CITIES = [[ZDUMBAL["lat"], ZDUMBAL["lon"], "CZ", ZDUMBAL["name"]],
          [HAFSOV["lat"], HAFSOV["lon"], "CZ", HAFSOV["name"]]]


def _node(osm_id, name, lat, lon, kind="halt"):
    return {"type": "node", "id": osm_id, "lat": lat, "lon": lon,
            "tags": {"name": name, "railway": kind, "ele": "300"}}


LINE_831 = {"type": "relation", "id": 7019,
            "tags": {"type": "route", "route": "tracks", "ref": "831",
                     "name": "831 - Žďumbál nad Kvákavou - Dolní Mumlákov na Mlsné - Hafšov"}}
BZUCIVA = _node(700601, "Bzučivá zastávka", 49.4189436, 14.3671574)
RIVAL = _node(8, "Rival halt", 49.455, 14.27)
AREA_HALT = _node(50, "Area halt", 49.45, 14.20)
WALK_STOPS = [BZUCIVA, RIVAL]
AREA_STOPS = [AREA_HALT, BZUCIVA]   # the area lists Bzučivá too: it is on the line and near


def kind_of(ql):
    if 'area["ISO3166-1"' in ql:
        return "country"
    if "rel(bw." in ql:
        return "walk"
    return "around"


def _count_row(elements):
    """The row an Overpass `out count;` prints (element counts as strings)."""
    types = [element["type"] for element in elements]
    return {"type": "count", "id": 0,
            "tags": {"nodes": str(types.count("node")), "ways": str(types.count("way")),
                     "relations": str(types.count("relation")), "areas": "0",
                     "total": str(len(types))}}


class Reply:
    def __init__(self, body):
        self.body = body.encode("utf-8")

    def read(self, size=-1):
        return self.body if size is None or size < 0 else self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOverpass:
    """urlopen stand-in for the Overpass interpreters in ENDPOINTS.

    ``fail``: every query is answered with HTTP 502 (a server-side failure that marks
    nothing); else the walk lists LINE_831 + WALK_STOPS and, when the walk asks for its
    area too (an `out count` row between the sets), the count row and AREA_STOPS after it;
    an `around` lists AREA_STOPS; a country query lists nothing."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []   # (endpoint, kind)

    def __call__(self, request, timeout=None):
        url = request.full_url
        if url not in overpass.ENDPOINTS:
            raise AssertionError(f"unexpected request to {url}")
        ql = urllib.parse.unquote(request.data.decode("utf-8"))[len("data="):]
        kind = kind_of(ql)
        self.calls.append((url, kind))
        if self.fail:
            raise urllib.error.HTTPError(url, 502, "Bad Gateway", email.message.Message(),
                                         io.BytesIO(b"<html>502 Bad Gateway</html>"))
        if kind == "walk":
            elements = [LINE_831] + [dict(stop) for stop in WALK_STOPS]
            if "out count;" in ql:
                elements += [_count_row(AREA_STOPS)] + [dict(stop) for stop in AREA_STOPS]
        elif kind == "around":
            elements = [dict(stop) for stop in AREA_STOPS]
        else:
            elements = []
        return Reply(json.dumps({"version": 0.6, "elements": elements}))

    def count(self, kind=None):
        return sum(1 for _url, seen in self.calls if kind in (None, seen))


class FakeSession:
    def __init__(self, query):
        self.query = query

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def vpr(self, images):
        return {"similarities": [0.3 if "/000_" in path else 0.1 for path in images]}


def run_corridor(fail=False, clue=("To ZdumbalnK", "Hafsov"), countries=("CZ",), ocr_items=None,
                 accepted=("Bzučivá zastávka",), stations=True, **kw):
    """One corridor() run against FakeOverpass; returns (result, net, logical queries)."""
    net = FakeOverpass(fail=fail)
    clock = [int(time.time()) // 86400 * 86400 + 12 * 3600.0]  # noon UTC today
    queries = []
    real_query = overpass.query
    lat_of = {}  # reference digest -> latitude of its site

    def counting_query(ql, *args, **kwargs):
        queries.append(kind_of(ql))
        return real_query(ql, *args, **kwargs)

    def sleep(seconds):
        clock[0] += max(0.0, seconds)

    def facility(name, *args, **kwargs):
        if not stations:
            return []
        town = ZDUMBAL if name.startswith("Ž") else HAFSOV
        return [{"name": town["name"], "railway": "station", "lat": town["lat"] - 0.005,
                 "lon": town["lon"] + 0.004}]

    def near(lat, lon, radius=300, limit=6):
        items = []
        for k in range(3):
            url = f"https://x/{lat}_{k}.jpg"
            lat_of[hashlib.sha1(url.encode()).hexdigest()[:12]] = lat
            items.append({"title": f"File:{lat}_{k}.jpg", "url": url, "lat": None, "lon": None})
        return items

    good = {stop["lat"] for stop in WALK_STOPS + AREA_STOPS
            if stop["tags"]["name"] in accepted}

    def verify(query, ref, session=None, diagnostics=True):
        ok = lat_of.get(os.path.basename(ref)[4:16]) in good
        return {"same_place": ok, "frac50": 0.008 if ok else 0.0,
                "frac90": 0.004 if ok else 0.0,
                "reasons": [] if ok else ["low confident-certainty fraction"]}

    reading = {"items": [{"text": text} for text in (ocr_items or [])]}
    env = {key: value for key, value in os.environ.items() if key != overpass.ENV_ENDPOINTS}
    with tempfile.TemporaryDirectory(dir=TMP) as cache, \
            tempfile.TemporaryDirectory(dir=TMP) as out:
        env["GEOCHALLENGE_CACHE"] = cache
        patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(overpass.time, "time", lambda: clock[0]),
            mock.patch.object(overpass.time, "sleep", sleep),
            mock.patch.object(overpass, "_sleep", sleep),
            mock.patch.object(overpass, "_monotonic", lambda: clock[0]),
            mock.patch.object(overpass.urllib.request, "urlopen", side_effect=net),
            mock.patch.object(overpass, "query", side_effect=counting_query),
            mock.patch("sys.stderr", io.StringIO()),
            mock.patch.object(railway, "facility", side_effect=facility),
            mock.patch.object(cor, "_cities", return_value=CITIES),
            mock.patch("geochallenge.clues.ocr.ocr", return_value=reading),
            mock.patch("geochallenge.providers.photon.search", return_value=[]),
            mock.patch.object(cor, "attribution", return_value={}),
            mock.patch.object(cor, "commons_near", side_effect=near),
            mock.patch.object(cor, "wikidata_categories", return_value={}),
            mock.patch.object(cor, "_download", side_effect=lambda url, path: path),
            mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession),
            mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify),
        ]
        for patch in patches:
            patch.start()
        try:
            overpass._forget()
            getattr(cor, "_forget_towns", lambda: None)()
            result = cor.corridor("q.jpg", clue=list(clue), countries=list(countries),
                                  out=out, use_ocr=ocr_items is not None, **kw)
        finally:
            for patch in reversed(patches):
                patch.stop()
            overpass._forget()
            getattr(cor, "_forget_towns", lambda: None)()
    return result, net, queries


def _no_dirs(value):
    """Reference paths without the run's temp folder (it differs between runs)."""
    if isinstance(value, dict):
        return {key: os.path.basename(item) if key == "ref" else _no_dirs(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_no_dirs(item) for item in value]
    return value


def summary(result):
    """What the verdict and the agent read from a corridor result."""
    return _no_dirs({key: result.get(key) for key in (
        "verdict", "found", "candidate", "rivals", "site_source", "on_line_sites",
        "sites_found", "sites_with_refs", "partial", "unlisted_sites", "area_errors", "error",
        "mode", "anchors", "table")} | {
        "rows": [(row["site"], row["osm"], row["lat"], row["lon"], row["km_from_anchor"],
                  row["accepted"], row["verified"]) for row in result.get("rows") or []]})


def counts(net, queries):
    return {"requests": net.count(), "country_requests": net.count("country"),
            "walk_requests": net.count("walk"), "around_requests": net.count("around"),
            "queries": len(queries), "country_queries": queries.count("country")}


OCR_WORDS = ["To ZdumbalnK", "Odjezdy vlaku", "Nastupiste 2", "XK7 302"]


class TestTwoTownCost(unittest.TestCase):
    """Two sign towns: the walk and the area search of the pair ride in one query."""

    def test_one_request_per_pair_and_the_same_verdict(self):
        result, net, queries = run_corridor()
        self.assertEqual(counts(net, queries)["requests"], 1)
        self.assertEqual((net.count("walk"), net.count("around")), (1, 0))
        self.assertEqual(result["verdict"], "FOUND")
        self.assertEqual(result["found"]["site"], "Bzučivá zastávka")
        self.assertEqual((result["found"]["lat"], result["found"]["lon"]),
                         (BZUCIVA["lat"], BZUCIVA["lon"]))
        self.assertEqual(result["site_source"], "line")
        self.assertEqual((result["sites_found"], result["on_line_sites"]), (3, 2))

    def test_merged_and_separate_area_searches_agree(self):
        """The same stops through the merged query and through walk + `around`."""
        merged, net, _ = run_corridor()
        self.assertEqual(net.count("around"), 0)
        with mock.patch.object(cor, "AREA_IN_WALK", False):
            separate, net, _ = run_corridor()
        self.assertEqual((net.count("walk"), net.count("around")), (1, 1))
        self.assertEqual(summary(merged), summary(separate))
        for accepted in ((), ("Area halt",), ("Bzučivá zastávka", "Area halt")):
            merged, _, _ = run_corridor(accepted=accepted)
            with mock.patch.object(cor, "AREA_IN_WALK", False):
                separate, _, _ = run_corridor(accepted=accepted)
            self.assertEqual(summary(merged), summary(separate), accepted)

    def test_no_shared_line_still_uses_the_area_of_the_same_reply(self):
        with mock.patch.object(FakeOverpass, "__call__", _no_line_call):
            result, net, _ = run_corridor()
        self.assertEqual(net.count(), 1)
        self.assertEqual(result["site_source"], "area")
        self.assertIn("no route relation", result["line_walk"][0]["fallback"])
        self.assertEqual(result["verdict"], "FOUND")
        self.assertEqual(result["sites_found"], 2)   # Area halt and Bzučivá, from the area


def _no_line_call(self, request, timeout=None):
    """FakeOverpass whose walk finds no line: only the count row and the area."""
    url = request.full_url
    ql = urllib.parse.unquote(request.data.decode("utf-8"))[len("data="):]
    self.calls.append((url, kind_of(ql)))
    elements = [dict(stop) for stop in AREA_STOPS]
    if kind_of(ql) == "walk":
        elements = [_count_row(AREA_STOPS)] + elements
    return Reply(json.dumps({"elements": elements}))


class TestFailingOverpassCost(unittest.TestCase):
    """One sign town, OCR words that name no town, every Overpass server failing."""

    def test_each_country_is_asked_once_per_process(self):
        result, net, queries = run_corridor(fail=True, clue=("To ZdumbalnK",),
                                            countries=("CZ", "SK", "AT"), ocr_items=OCR_WORDS)
        self.assertEqual(result["verdict"], "NONE")
        self.assertIn("overpass", result["error"])
        cost = counts(net, queries)
        self.assertEqual(cost["country_queries"], 3)      # CZ, SK, AT once, not once per word
        self.assertEqual(cost["country_requests"], 3 * 9)  # 3 rounds x 3 servers each
        self.assertEqual((cost["walk_requests"], cost["around_requests"]), (9, 9))


class TestCountryTowns(unittest.TestCase):
    """country_towns: a month on disk when complete, asked once per process otherwise."""

    TOWNS = {"elements": [{"type": "node", "id": 1, "lat": 49.35, "lon": 14.42,
                           "tags": {"name": "Hafšov", "place": "town"}},
                          {"type": "node", "id": 2, "lat": 49.5, "lon": 14.0, "tags": {}}]}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(self.tmp.cleanup)
        self.clock = [time.time()]  # real now: the cache files get real mtimes
        for patch in (mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.tmp.name}),
                      mock.patch.object(cor.time, "time", lambda: self.clock[0])):
            patch.start()
            self.addCleanup(patch.stop)
        cor._forget_towns()
        self.addCleanup(cor._forget_towns)

    def ask(self, code, reply):
        """country_towns(code) with overpass.query answering ``reply`` (or raising it)."""
        with mock.patch.object(overpass, "query", side_effect=[reply]) as query:
            try:
                return cor.country_towns(code), query.call_count
            except RuntimeError as exc:
                return exc, query.call_count

    def test_the_query_cache_is_bypassed_so_an_empty_list_cannot_stand_a_day(self):
        with mock.patch.object(overpass, "query", side_effect=[self.TOWNS]) as query:
            cor.country_towns("CZ")
        self.assertIs(query.call_args.kwargs.get("use_cache"), False)

    def test_a_complete_list_is_kept_on_disk_for_a_month(self):
        self.assertEqual(self.ask("cz", self.TOWNS), ([[49.35, 14.42, "CZ", "Hafšov"]], 1))
        self.assertEqual(self.ask("CZ", AssertionError)[1], 0)   # this process: memo
        cor._forget_towns()                                       # a new process: disk
        towns, sent = self.ask("CZ", AssertionError)
        self.assertEqual((towns, sent), ([[49.35, 14.42, "CZ", "Hafšov"]], 0))
        path = os.path.join(self.tmp.name, "corridor", "towns", "CZ.json")
        os.utime(path, (self.clock[0], self.clock[0] - cor.TOWNS_TTL - 1))  # a month old
        cor._forget_towns()
        self.assertEqual(self.ask("CZ", self.TOWNS)[1], 1)

    def test_a_failure_is_not_sent_again_for_a_while(self):
        down = RuntimeError("Overpass unavailable: HTTP 502")
        error, sent = self.ask("SK", down)
        self.assertEqual((error, sent), (down, 1))
        error, sent = self.ask("SK", AssertionError)               # no request
        self.assertEqual(sent, 0)
        self.assertIn("Overpass unavailable", str(error))
        self.assertEqual(self.ask("AT", self.TOWNS)[1], 1)          # per country
        self.clock[0] += cor.TOWNS_RETRY_S + 1
        self.assertEqual(self.ask("SK", self.TOWNS), ([[49.35, 14.42, "SK", "Hafšov"]], 1))

    def test_cut_short_or_empty_lists_are_not_kept_on_disk(self):
        cut = dict(self.TOWNS, remark="runtime error: Query timed out in \"query\"")
        for code, reply in (("CZ", cut), ("DE", {"elements": []})):
            towns, sent = self.ask(code, reply)
            self.assertEqual(sent, 1)
            self.assertEqual(self.ask(code, AssertionError)[1], 0)  # memo for a while
            self.assertFalse(os.path.exists(os.path.join(
                self.tmp.name, "corridor", "towns", code + ".json")), code)
            self.clock[0] += cor.TOWNS_RETRY_S + 1
            self.assertEqual(self.ask(code, {"elements": []})[1], 1)  # then asked again
        self.assertEqual(cor.country_towns("C1"), [])               # not a country code

    def test_resolve_name_survives_a_failing_country(self):
        def query(ql, **kwargs):
            if '"CZ"' in ql:
                raise RuntimeError("Overpass unavailable")
            return self.TOWNS
        with mock.patch.object(overpass, "query", side_effect=query) as sent, \
                mock.patch.object(cor, "_cities", return_value=CITIES):
            for word in ("odjezdy", "vlaku", "hafsov"):
                cor.resolve_name(word, countries=["CZ", "SK"], photon=False)
            hits = cor.resolve_name("Hafsov", countries=["SK"], photon=False)
        self.assertEqual(sent.call_count, 2)                        # CZ once, SK once
        self.assertEqual(hits[0]["country"], "SK")

    def test_a_town_not_found_while_overpass_is_down_is_no_unknown_town(self):
        # "no town name matches the sign text", with no word that the towns were not read
        from geochallenge import util
        with mock.patch.object(overpass, "query", side_effect=RuntimeError("down")), \
                mock.patch.object(util, "unanswered", []) as told, \
                mock.patch.object(cor, "_cities", return_value=CITIES):
            self.assertEqual(cor.resolve_name("Fortville", countries=["CZ"], photon=False), [])
            self.assertEqual(told, ["Overpass"])
            with mock.patch.object(cor, "_photon_match", return_value=[{"name": "Fortville"}]):
                self.assertTrue(cor.resolve_name("Fortville", countries=["CZ"]))
            self.assertEqual(told, ["Overpass"])  # this one was found without it


if __name__ == "__main__":
    unittest.main()
