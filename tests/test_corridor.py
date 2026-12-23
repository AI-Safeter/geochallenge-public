"""corridor: sign token resolution and the FOUND / AMBIGUOUS / NONE rule (no network, no GPU)."""
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from geochallenge import corridor as cor

_REAL_OCR_TOWNS = cor.ocr_towns  # the module fence below replaces it for corridor() runs

_FENCES = []


def setUpModule():
    """No OCR worker, no Commons attribution, no Photon calls and no railway line walk
    (Overpass) from corridor() here: the walk reports no stop, so tests run the area search."""
    for patcher in (mock.patch.object(cor, "ocr_towns", return_value=[]),
                    mock.patch.object(cor, "attribution", return_value={}),
                    mock.patch("geochallenge.providers.photon.search", return_value=[]),
                    mock.patch("geochallenge.providers.railway.line_halts",
                               return_value={"elements": [], "error": "test fence"})):
        patcher.start()
        _FENCES.append(patcher)


def tearDownModule():
    for patcher in _FENCES:
        patcher.stop()


CITIES = [[49.56263, 13.93924, "CZ", "Žďumbál nad Kvákavou"], [49.19522, 14.60796, "CZ", "Mručín"],
          [49.56, 14.07, "CZ", "Dolní Mumlákov na Mlsné"],
          [50.41, 14.16, "CZ", "Dolní Mumlákov nad Mrkví"],
          [50.11, 6.68, "DE", "Frankfurt am Main"]]


class TestResolveName(unittest.TestCase):
    def test_abbreviated_sign_tokens(self):
        for token in ("To ZdumbalnK", "ZdumbalnK.", "Zdumbal n.K.", "Žďumbál n. K."):
            hits = cor.resolve_name(token, cities=CITIES)
            self.assertEqual(hits[0]["name"], "Žďumbál nad Kvákavou", token)

    def test_country_filter_and_full_names(self):
        self.assertEqual(cor.resolve_name("Mručín", countries=["DE"], cities=CITIES), [])
        self.assertEqual(cor.resolve_name("FrankfurtaM", cities=CITIES)[0]["country"], "DE")
        two = cor.resolve_name("Dolni Mumlakov n.M.", cities=CITIES)
        self.assertEqual([h["name"] for h in two[:2]],
                         ["Dolní Mumlákov na Mlsné", "Dolní Mumlákov nad Mrkví"])

    def test_rejects_too_short_or_non_prefix(self):
        self.assertEqual(cor.resolve_name("To", cities=CITIES), [])
        self.assertFalse(cor._prefix_cover("zd", ["zdumbal"]))
        self.assertFalse(cor._prefix_cover("zdumbalnkx", ["zdumbal", "nad", "kvakavou"]))
        self.assertTrue(cor._prefix_cover("zdumbal", ["zdumbal", "nad", "kvakavou"]))


class FakeSession:
    """MegaLoc gives the ref of site 'good' the best similarity."""

    def __init__(self, query):
        self.query = query

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def vpr(self, images):
        return {"similarities": [0.3 if "/000_" in path else 0.1 for path in images]}


def _site(index, name, lat, lon):
    return {"type": "node", "id": index, "lat": lat, "lon": lon, "distance_km": 10.0 + index,
            "tags": {"name": name, "wikidata": f"Q{index + 1}"}}


class TestCorridorVerdict(unittest.TestCase):
    def _run(self, accepted_sites, weak_sites=(), extra=(), on_train=()):
        sites = [_site(0, "Halt A", 49.42, 14.37), _site(1, "Halt B", 49.45, 14.27)]
        sites += list(extra)

        def near(lat, lon, radius=300, limit=6):
            return [{"title": f"File:{lat}_{k}.jpg", "url": f"https://x/{lat}_{k}.jpg",
                     "lat": None, "lon": None} for k in range(3)]

        refused = set()

        def verify(query, ref, session=None, diagnostics=True):
            site = int(os.path.basename(ref)[:3])
            if site in on_train and site not in refused:  # its first photo
                refused.add(site)
                return {"same_place": False, "frac50": 0.008, "band": "vehicle",
                        "reasons": ["97% of the points lie on a vehicle"]}
            ok = site in accepted_sites
            frac = 0.008 if ok else (0.002 if site in weak_sites else 0.0)
            return {"same_place": ok, "frac50": frac, "reasons": []}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cor, "_cities", return_value=CITIES), \
                mock.patch("geochallenge.providers.overpass.around",
                           return_value={"elements": sites}), \
                mock.patch.object(cor, "commons_near", side_effect=near), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch.object(cor, "_download", side_effect=lambda url, path: path), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession), \
                mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify):
            return cor.corridor("q.jpg", clue="To ZdumbalnK", out=tmp, countries=["CZ"],
                                radius_km=45)

    def test_one_site_passing_is_found_with_osm_coordinates(self):
        result = self._run({0})
        self.assertEqual(result["verdict"], "FOUND")
        self.assertEqual(result["found"]["site"], "Halt A")
        self.assertEqual((result["found"]["lat"], result["found"]["lon"]), (49.42, 14.37))
        self.assertGreaterEqual(result["found"]["accepted"], 2)
        self.assertTrue(all(ref["coord_source"] == "osm_site"
                            for ref in result["found"]["references"]))

    def test_two_sites_passing_is_ambiguous_not_found(self):
        result = self._run({0, 1})
        self.assertEqual(result["verdict"], "AMBIGUOUS")
        self.assertIsNone(result["found"])

    def test_weak_rival_elsewhere_blocks_found(self):
        result = self._run({0}, weak_sites={1})
        self.assertEqual(result["verdict"], "AMBIGUOUS")
        self.assertEqual([r["site"] for r in result["rivals"]], ["Halt B"])

    def test_a_photo_refused_for_its_train_was_scored(self):
        result = self._run({0}, on_train={0})
        self.assertEqual((result["verdict"], result["found"]["accepted"]), ("FOUND", 2))
        self.assertEqual(self._run({0}, on_train={1})["verdict"], "AMBIGUOUS")

    def test_same_halt_mapped_twice_is_not_a_rival(self):
        twin = _site(2, "Halt A platform", 49.4205, 14.3705)  # ~60 m away
        result = self._run({0, 2}, extra=[twin])
        self.assertEqual(result["verdict"], "FOUND")

    def test_nothing_passing_is_none(self):
        self.assertEqual(self._run(set())["verdict"], "NONE")

    def test_unresolvable_token_is_none_with_error(self):
        with mock.patch.object(cor, "country_towns", return_value=[]) as towns:
            result = cor.corridor("q.jpg", clue="Qxz", countries=["CZ"], out=tempfile.mkdtemp())
        towns.assert_called_once_with("CZ")  # offline list first, then the OSM fallback
        self.assertEqual(result["verdict"], "NONE")
        self.assertIn("error", result)


def _digest(url):
    import hashlib
    return hashlib.sha1(url.encode()).hexdigest()[:12]


class TestLeadAndDeepen(unittest.TestCase):
    """One accepted reference is a LEAD; more photos of that leader can make it FOUND."""

    def _run(self, accepted_urls, deep_photos=0):
        sites = [_site(0, "Halt A", 49.42, 14.37), _site(1, "Halt B", 49.45, 14.27)]

        def near(lat, lon, radius=300, limit=6):
            count = 3 if limit <= 6 else 3 + deep_photos
            return [{"title": f"File:{lat}_{k}.jpg", "url": f"https://x/{lat}_{k}.jpg",
                     "lat": None, "lon": None} for k in range(count)]

        allowed = {_digest(url) for url in accepted_urls}

        def verify(query, ref, session=None, diagnostics=True):
            ok = os.path.basename(ref)[4:16] in allowed
            return {"same_place": ok, "frac50": 0.008 if ok else 0.0,
                    "frac90": 0.004 if ok else 0.0, "reasons": [] if ok else
                    ["low confident-certainty fraction"]}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cor, "_cities", return_value=CITIES), \
                mock.patch("geochallenge.providers.overpass.around",
                           return_value={"elements": sites}), \
                mock.patch.object(cor, "commons_near", side_effect=near), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch.object(cor, "_download", side_effect=lambda url, path: path), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession), \
                mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify):
            return cor.corridor("q.jpg", clue="To ZdumbalnK", out=tmp, countries=["CZ"],
                                radius_km=45)

    def test_single_accepted_reference_is_a_lead_with_coordinates(self):
        result = self._run({"https://x/49.42_0.jpg"})
        self.assertEqual(result["verdict"], "LEAD")
        self.assertIsNone(result["found"])
        self.assertEqual(result["candidate"]["site"], "Halt A")
        self.assertEqual((result["candidate"]["lat"], result["candidate"]["lon"]), (49.42, 14.37))

    def test_deepening_the_leader_finds_more_passes(self):
        urls = {"https://x/49.42_0.jpg", "https://x/49.42_7.jpg", "https://x/49.42_9.jpg"}
        result = self._run(urls, deep_photos=10)
        self.assertEqual(result["verdict"], "FOUND")
        self.assertEqual(result["found"]["accepted"], 3)
        row = [r for r in result["rows"] if r["site"] == "Halt A"][0]
        self.assertEqual(row["deepened"], 10)

    def test_deepened_site_with_two_passes_stays_a_lead(self):
        urls = {"https://x/49.42_0.jpg", "https://x/49.42_7.jpg"}
        result = self._run(urls, deep_photos=10)
        self.assertEqual(result["verdict"], "LEAD")
        self.assertEqual(result["candidate"]["accepted"], 2)

    def test_category_photos_come_first(self):
        site = _site(0, "Halt A", 49.42, 14.37)
        category = [{"title": f"File:cat_{k}.jpg", "url": f"https://c/{k}.jpg",
                     "lat": None, "lon": None} for k in range(2)]
        nearby = [{"title": f"File:near_{k}.jpg", "url": f"https://n/{k}.jpg",
                   "lat": 49.4201, "lon": 14.3701} for k in range(6)]
        with mock.patch.object(cor, "commons_category", return_value=category), \
                mock.patch.object(cor, "commons_near", return_value=nearby):
            items = cor._gather(site, 0, {"Q1": "Halt A"}, "/r", 6)
        self.assertEqual([i["title"] for i in items][:3],
                         ["File:cat_0.jpg", "File:cat_1.jpg", "File:near_0.jpg"])
        self.assertEqual(len(items), 6)


class TestAmbiguousTown(unittest.TestCase):
    def test_each_equally_good_reading_gets_its_own_ellipse(self):
        cities = [[49.5615, 14.0742, "CZ", "Dolní Mumlákov na Mlsné"],
                  [50.3446, 14.1515, "CZ", "Dolní Mumlákov nad Mrkví"],
                  [49.3487, 14.4244, "CZ", "Hafšov"]]
        calls = []

        def around(lat, lon, tags, radius=250, timeout=90, named_only=False):
            calls.append((round(lat, 2), round(lon, 2)))
            return {"elements": []}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cor, "_cities", return_value=cities), \
                mock.patch("geochallenge.providers.overpass.around", side_effect=around), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession):
            result = cor.corridor("q.jpg", clue=["Dolni Mumlakov", "Hafsov"], out=tmp,
                                  countries=["CZ"])
        self.assertEqual(len(calls), 2)
        self.assertIn("Dolní Mumlákov na Mlsné and Hafšov", result["mode"])
        self.assertIn("Dolní Mumlákov nad Mrkví and Hafšov", result["mode"])

    def test_too_many_pairs_is_a_lead_with_an_error(self):
        cities = [[49.0 + k / 10, 14.0, "CZ", f"Dolní Mumlákov {k}"] for k in range(3)]
        cities += [[50.0 + k / 10, 15.0, "CZ", f"Hafšov {k}"] for k in range(2)]
        with mock.patch.object(cor, "_cities", return_value=cities), \
                mock.patch("geochallenge.providers.overpass.around") as around:
            result = cor.corridor("q.jpg", clue=["Dolni Mumlakov", "Hafsov"],
                                  out=tempfile.mkdtemp(), countries=["CZ"])
        around.assert_not_called()
        self.assertEqual(result["verdict"], "LEAD")
        self.assertIn("6 town pairs", result["error"])


class TestCorridorInAgent(unittest.TestCase):
    """The agent can call corridor, and only a FOUND with >= 2 accepted refs confirms."""

    def test_registry_and_parser(self):
        from geochallenge import cli
        from geochallenge.agent.registry import brain_registry
        self.assertIn("corridor", [tool.name for tool in brain_registry(vision=False)])
        args = cli.build_parser().parse_args(
            ["corridor", "q.jpg", "--clue", "To ZdumbalnK", "--country", "CZ,AT", "--out", "o"])
        self.assertIs(args.func, cli.cmd_corridor)

    def test_cli_passes_every_clue(self):
        from geochallenge import cli
        args = cli.build_parser().parse_args(
            ["corridor", "q.jpg", "--clue", "To ZdumbalnK", "--clue", " Hafsov ", "--clue", " ",
             "--country", "CZ", "--out", "o"])
        with mock.patch("geochallenge.corridor.corridor", return_value={"verdict": "NONE"}) as run:
            result, _ = cli.cmd_corridor(args)
        self.assertEqual(result, {"verdict": "NONE"})
        self.assertEqual(run.call_args.kwargs["clue"], ["To ZdumbalnK", "Hafsov"])
        self.assertEqual(run.call_args.kwargs["countries"], ["CZ"])

    def test_evidence(self):
        from geochallenge.agent.loop import evidence_from
        refs = [{"ref": f"o/refs/000_{k}.jpg", "lat": 49.42, "lon": 14.37,
                 "same_place": True} for k in range(2)]
        found = {"verdict": "FOUND", "found": {"site": "Halt A", "lat": 49.42, "lon": 14.37,
                                               "osm": "node/1", "references": refs}}
        evidence = evidence_from('corridor q.jpg --clue "x" --out o', found)
        self.assertEqual([e["kind"] for e in evidence], ["verify_pair"])
        lead = {"verdict": "LEAD", "found": None,
                "candidate": {"site": "Halt A", "lat": 49.42, "lon": 14.37, "accepted": 1,
                              "verified": 4, "references": refs[:1]}}
        from geochallenge.agent.loop import CONFIRMING_KINDS
        kinds = [e["kind"] for e in evidence_from('corridor q.jpg --clue "x" --out o', lead)]
        self.assertEqual(kinds, ["corridor_lead"])
        self.assertNotIn("corridor_lead", CONFIRMING_KINDS)
        self.assertEqual((evidence[0]["lat"], evidence[0]["lon"]), (49.42, 14.37))
        one_ref = {**found, "found": {**found["found"], "references": refs[:1]}}
        self.assertEqual(evidence_from('corridor q.jpg --clue "x" --out o', one_ref), [])
        self.assertEqual(evidence_from('corridor q.jpg --clue "x" --out o',
                                       {"verdict": "AMBIGUOUS", "found": None}), [])


class TestFuzzyName(unittest.TestCase):
    CITIES = [[49.3487, 14.4244, "CZ", "Hafšov"], [49.56, 13.94, "CZ", "Žďumbál nad Kvákavou"],
              [50.0, 12.0, "CZ", "Tábor"]]

    def test_one_letter_ocr_slip_resolves_flagged(self):
        hits = cor.resolve_name("Hfsov", countries=["CZ"], cities=self.CITIES)
        self.assertEqual([h["name"] for h in hits], ["Hafšov"])
        self.assertTrue(hits[0]["fuzzy"])

    def test_exact_prefix_beats_fuzzy(self):
        hits = cor.resolve_name("Hafsov", countries=["CZ"], cities=self.CITIES)
        self.assertNotIn("fuzzy", hits[0])

    def test_two_edits_and_short_tokens_do_not_match(self):
        self.assertEqual(cor.resolve_name("Hesov", countries=["CZ"], cities=self.CITIES), [])
        self.assertEqual(cor.resolve_name("Tbor", countries=["CZ"], cities=self.CITIES), [])

    def test_one_edit(self):
        self.assertTrue(cor._one_edit("hfsov", "hafsov"))
        self.assertTrue(cor._one_edit("hafsow", "hafsov"))
        self.assertFalse(cor._one_edit("hesov", "hafsov"))


class TestTwoEndpoints(unittest.TestCase):
    def test_only_sites_between_the_two_towns(self):
        cities = [[49.5626, 13.9392, "CZ", "Žďumbál nad Kvákavou"],
                  [49.3487, 14.4244, "CZ", "Hafšov"]]
        sites = [_site(0, "Bzuciva", 49.4189, 14.3672),     # on the line, detour ~1.03
                 _site(1, "Far north", 49.80, 14.10)]       # off the line
        calls = []

        def around(lat, lon, tags, radius=250, timeout=90, named_only=False):
            calls.append((round(lat, 3), round(lon, 3), radius))
            return {"elements": [dict(site) for site in sites]}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cor, "_cities", return_value=cities), \
                mock.patch("geochallenge.providers.overpass.around", side_effect=around), \
                mock.patch.object(cor, "commons_near", return_value=[]), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession):
            result = cor.corridor("q.jpg", clue=["To ZdumbalnK", "Hafsov"], out=tmp,
                                  countries=["CZ"])
        self.assertEqual(len(calls), 1)                 # one search around the midpoint
        self.assertEqual(result["sites_found"], 1)      # the off-line site is dropped
        self.assertIn("between", result["mode"])
        self.assertEqual([a["name"] for a in result["anchors"]], ["Žďumbál nad Kvákavou", "Hafšov"])


class TestOcrTownsAndBudget(unittest.TestCase):
    TOWNS = [[49.56263, 13.93924, "CZ", "Žďumbál nad Kvákavou"], [49.3487, 14.4244, "CZ", "Hafšov"],
             [50.08, 12.42, "CZ", "Praha"]]

    def _towns(self, items):
        reading = {"items": [{"text": text} for text in items]}
        with mock.patch("geochallenge.clues.ocr.ocr", return_value=reading), \
                mock.patch.object(cor, "_cities", return_value=self.TOWNS), \
                mock.patch.object(cor, "country_towns", return_value=[]):
            return _REAL_OCR_TOWNS("q.jpg", ["CZ"], near=[{"lat": 49.56, "lon": 13.94}],
                                       known={"Žďumbál nad Kvákavou"})

    def test_second_town_on_the_sign_is_found(self):
        hits = self._towns(["Hafsov dumbaln. K.", "To ZdumbalnK", "XK7 302"])
        self.assertEqual([hit["name"] for hit in hits], ["Hafšov"])
        self.assertEqual(hits[0]["ocr_text"], "Hafsov dumbaln. K.")

    def test_far_or_known_towns_are_ignored(self):
        self.assertEqual(self._towns(["Praha hlavni", "Zdumbalnadkvakavou"]), [])

    def test_budget_leaves_sites_unlisted_and_blocks_found(self):
        sites = [_site(k, f"Halt {k}", 49.4 + k / 100, 14.3) for k in range(5)]
        import itertools
        clock = itertools.count(0.0, 10.0)  # every time.time() call moves 10 s on

        def near(lat, lon, radius=300, limit=6):
            return [{"title": f"File:{lat}_{k}.jpg", "url": f"https://x/{lat}_{k}.jpg",
                     "lat": None, "lon": None} for k in range(3)]

        def verify(query, ref, session=None, diagnostics=True):
            return {"same_place": True, "frac50": 0.008, "frac90": 0.004, "reasons": []}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cor.time, "time", side_effect=lambda: next(clock)), \
                mock.patch("geochallenge.providers.overpass.around",
                           return_value={"elements": sites}), \
                mock.patch.object(cor, "commons_near", side_effect=near), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch.object(cor, "_download", side_effect=lambda url, path: path), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession), \
                mock.patch("geochallenge.clues.verify.verify_pair", side_effect=verify):
            result = cor.corridor("q.jpg", lat=49.4, lon=14.3, out=tmp, budget_s=100)
        self.assertGreater(result["unlisted_sites"], 0)
        self.assertNotEqual(result["verdict"], "FOUND")

    def _run_with_listing(self, near, verify=None, budget_s=10_000,
                          download=lambda url, path: path):
        """corridor over 3 halts; halt 0 matches (2 passes), the others are noise."""
        sites = [_site(k, f"Halt {k}", 49.4 + k / 100, 14.3) for k in range(3)]

        def default_verify(query, ref, session=None, diagnostics=True):
            good = os.path.basename(ref).startswith("000_")  # site 0 = the anchor halt
            return {"same_place": good, "frac50": 0.008 if good else 0.0001,
                    "frac90": 0.004 if good else 0.0, "reasons": []}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("geochallenge.providers.overpass.around",
                           return_value={"elements": sites}), \
                mock.patch.object(cor, "commons_near", side_effect=near), \
                mock.patch.object(cor, "wikidata_categories", return_value={}), \
                mock.patch.object(cor, "_download", side_effect=download), \
                mock.patch("geochallenge.clues.deepmatch.MatchSession", FakeSession), \
                mock.patch("geochallenge.clues.verify.verify_pair",
                           side_effect=verify or default_verify):
            return cor.corridor("q.jpg", lat=49.4, lon=14.3, out=tmp, budget_s=budget_s)

    @staticmethod
    def _photos(lat, lon, radius=300, limit=6):
        return [{"title": f"File:{lat}_{k}.jpg", "url": f"https://x/{lat}_{k}.jpg",
                 "lat": None, "lon": None} for k in range(3)]

    def test_clean_listing_gives_found(self):
        result = self._run_with_listing(self._photos)
        self.assertEqual(result["verdict"], "FOUND")
        self.assertNotIn("unlisted_sites", result)

    def test_failed_listing_is_unchecked_not_empty(self):
        def near(lat, lon, radius=300, limit=6):
            if abs(lat - 49.42) < 1e-6:
                raise RuntimeError("HTTP 429 after 5 tries")
            return self._photos(lat, lon)
        result = self._run_with_listing(near)
        self.assertEqual(result["unlisted_sites"], 1)
        self.assertEqual(result["verdict"], "LEAD")  # a rival was never scored
        self.assertTrue(result["partial"])

    def test_a_halt_none_of_whose_photos_came_is_unchecked(self):
        # the photo host refused the rest after the first halts: FOUND, and CONFIRMED, with
        # look-alike halts nobody had compared
        def halt(url):
            return round((float(url.rsplit("/", 1)[1].split("_")[0]) - 49.4) * 100)

        def refused(url, path):
            if halt(url) == 2:
                raise RuntimeError("HTTP 429 after 5 tries")
            return path
        result = self._run_with_listing(self._photos, download=refused)
        self.assertEqual((result["verdict"], result.get("unlisted_sites"),
                          result.get("partial")), ("LEAD", 1, True))

        def one_dead_link(url, path):
            if halt(url) == 2 and url.endswith("_0.jpg"):
                raise RuntimeError("HTTP 404")
            return path
        result = self._run_with_listing(self._photos, download=one_dead_link)
        self.assertEqual(result["verdict"], "FOUND")  # two of its photos were compared

        # photos that no longer exist say as much as a halt without any: a rerun would
        # meet the same dead links. A refusal (403) says nothing
        for code, verdict in ((404, "FOUND"), (410, "FOUND"), (403, "LEAD")):
            def gone(url, path):
                if halt(url) == 2:
                    raise urllib.error.HTTPError(url, code, "", {}, None)
                return path
            result = self._run_with_listing(self._photos, download=gone)
            self.assertEqual(result["verdict"], verdict, code)

    def test_a_halt_is_counted_once(self):
        # half its listing failed and then its photos: "6 sites were never checked" of 3
        gather = cor._gather

        def half_listed(*args, errors=None, **kwargs):
            errors.append("category: HTTP 429")
            return gather(*args, errors=errors, **kwargs)
        with mock.patch.object(cor, "_gather", half_listed):
            result = self._run_with_listing(self._photos, download=mock.Mock(
                side_effect=RuntimeError("HTTP 429 after 5 tries")))
        self.assertEqual((result["sites_found"], result["unlisted_sites"]), (3, 3))

    def test_api_error_reply_raises(self):
        with mock.patch.object(cor, "_cached_json",
                               return_value={"error": {"code": "maxlag"}}):
            with self.assertRaises(RuntimeError):
                cor.commons_near(49.4, 14.3)

    def test_verify_cut_by_the_budget_blocks_found(self):
        with mock.patch.object(cor, "VERIFY_SHARE", 0.0):
            result = self._run_with_listing(self._photos)
        self.assertEqual(result["unlisted_sites"], 3)  # no ranked site was verified
        self.assertNotEqual(result["verdict"], "FOUND")

    def test_download_cut_by_the_budget_blocks_found(self):
        with mock.patch.object(cor, "FETCH_SHARE", 0.0):
            result = self._run_with_listing(self._photos)
        self.assertEqual(result["unlisted_sites"], 3)
        self.assertNotEqual(result["verdict"], "FOUND")

    def test_non_found_verdict_is_marked_incomplete(self):
        def near(lat, lon, radius=300, limit=6):
            if abs(lat - 49.4) < 1e-6:
                raise RuntimeError("HTTP 429 after 5 tries")  # the true site is unlisted
            return self._photos(lat, lon)
        result = self._run_with_listing(near)
        self.assertNotEqual(result["verdict"], "FOUND")
        self.assertIn("does not rule them out", result["incomplete"])



class TestTransientApiErrors(unittest.TestCase):
    """A busy Commons search is asked again; a real error is returned at once."""

    def _run(self, replies):
        import json as _json
        sleeps = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("geochallenge.util.cache_dir", return_value=tmp), \
                mock.patch("geochallenge.util.polite_get",
                           side_effect=[_json.dumps(r).encode() for r in replies]) as get, \
                mock.patch.object(cor.time, "sleep", side_effect=sleeps.append):
            data = cor._cached_json("https://commons.example/w/api.php", {"q": "x"})
        return data, sleeps, get.call_count

    def test_busy_then_answer(self):
        busy = {"error": {"code": "cirrussearch-too-busy-error", "info": "busy"}}
        data, sleeps, calls = self._run([busy, busy, {"query": {"pages": {}}}])
        self.assertEqual(data, {"query": {"pages": {}}})
        self.assertEqual((sleeps, calls), ([2.0, 5.0], 3))

    def test_busy_every_time_stays_an_error(self):
        busy = {"error": {"code": "cirrussearch-too-busy-error"}}
        data, sleeps, calls = self._run([busy] * 4)
        self.assertEqual(data["error"]["code"], "cirrussearch-too-busy-error")
        self.assertEqual(calls, 4)
        self.assertEqual(sleeps, list(cor.commons.API_RETRY_DELAYS))

    def test_a_real_error_is_not_retried(self):
        data, sleeps, calls = self._run([{"error": {"code": "badvalue"}}])
        self.assertEqual((data["error"]["code"], sleeps, calls), ("badvalue", [], 1))


if __name__ == "__main__":
    unittest.main()
