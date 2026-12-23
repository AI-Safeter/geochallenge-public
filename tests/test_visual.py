"""Offline tests of the image tools for a multimodal brain: refsheet and footprints."""
import json
import os
import tempfile
import unittest
import unittest.mock

from PIL import Image

from geochallenge.visual import (FP_ATTR, FP_ATTR_BG, FP_LEFT, FP_MAP_PX, FP_RIGHT,
                                 FP_TICKS, FP_TOP, LEVEL_BINS, SHEET_MAX_REFS, UNKNOWN_FILL,
                                 WATER, build_sheet, footprint_box, footprint_query,
                                 footprints, level_fill, letterbox_box, refsheet,
                                 sheet_layout)


def _picture(path, size, colour):
    Image.new("RGB", size, colour).save(path)
    return path


class TestSheetLayout(unittest.TestCase):
    def test_grid_columns_and_size(self):
        (width, height), boxes, image_h = sheet_layout(9)
        self.assertEqual(width, 1600)
        self.assertEqual(len(boxes), 9)
        self.assertEqual({box[0] for box in boxes}.__len__(), 3)  # 3 columns
        self.assertEqual({box[1] for box in boxes}.__len__(), 3)  # 3 rows
        self.assertTrue(all(box[2] <= width and box[3] <= height for box in boxes))
        tile_w = boxes[0][2] - boxes[0][0]
        self.assertGreater(tile_w, 500)  # readable at 1600 px
        (_w, _h), two, _ih = sheet_layout(3)
        self.assertEqual(len({box[0] for box in two}), 2)  # 2 columns up to 4 tiles

    def test_letterbox_keeps_aspect_without_crop(self):
        x0, y0, x1, y1 = letterbox_box((1000, 100), 500, 375)
        self.assertEqual((x0, x1), (0, 500))
        self.assertEqual(y1 - y0, 50)
        self.assertGreater(y0, 100)  # bars above and below
        x0, y0, x1, y1 = letterbox_box((100, 400), 500, 375)
        self.assertEqual((y0, y1), (0, 375))
        self.assertLess(x1 - x0, 100)


class TestBuildSheet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.query = _picture(os.path.join(self.dir, "q.jpg"), (800, 600), (0, 0, 255))

    def tearDown(self):
        self.tmp.cleanup()

    def test_sheet_size_labels_and_letterbox(self):
        wide = _picture(os.path.join(self.dir, "wide.png"), (1200, 120), (255, 0, 0))
        tall = _picture(os.path.join(self.dir, "tall.png"), (120, 900), (0, 255, 0))
        out = os.path.join(self.dir, "sheet", "sheet.jpg")
        sheet = build_sheet(self.query, [
            {"path": wide, "label": "Lindenau halt", "score": "frac50 0.0041", "lat": 51.3,
             "lon": 12.3},
            {"path": tall, "label": "Rival halt"}], out)
        with Image.open(out) as image:
            self.assertEqual(list(image.size), sheet["size"])
            self.assertEqual(image.size[0], 1600)
            pixels = image.convert("RGB")
            wide_tile = sheet["tiles"][1]
            x0, y0, x1, y1 = wide_tile["image_box"]
            bx0, by0, bx1, _by1 = wide_tile["box"]
            self.assertEqual((x0, x1), (bx0, bx1))  # full width, bars above and below
            self.assertGreater(y0, by0 + 50)
            red = pixels.getpixel(((x0 + x1) // 2, (y0 + y1) // 2))
            self.assertGreater(red[0], 200)
            self.assertLess(red[1], 60)
            bar = pixels.getpixel(((x0 + x1) // 2, (by0 + y0) // 2 + 40))
            self.assertLess(max(bar), 90)  # tile background, not the picture
            tall_tile = sheet["tiles"][2]
            tx0, _ty0, tx1, _ty1 = tall_tile["image_box"]
            self.assertLess(tx1 - tx0, (tall_tile["box"][2] - tall_tile["box"][0]) // 2)
        table = sheet["table"]
        self.assertTrue(table.splitlines()[0].startswith(f"sheet {out}"))
        self.assertIn("Lindenau halt", table)
        self.assertIn("frac50 0.0041", table)
        self.assertIn("51.30000,12.30000", table)
        self.assertEqual([tile["tile"] for tile in sheet["tiles"]], ["Q", "1", "2"])
        self.assertNotIn("*", table)
        self.assertNotIn("FOUND", table)

    def test_more_than_eight_refs_are_truncated(self):
        refs = [{"path": _picture(os.path.join(self.dir, f"r{i}.jpg"), (64, 48), (i * 20, 0, 0)),
                 "label": f"site {i}"} for i in range(11)]
        sheet = build_sheet(self.query, refs, os.path.join(self.dir, "s.jpg"))
        self.assertEqual(len(sheet["tiles"]), 1 + SHEET_MAX_REFS)
        self.assertEqual(sheet["truncated"], 3)
        self.assertIn("truncated: 3", sheet["table"])
        self.assertNotIn("site 9", sheet["table"])

    def test_missing_reference_gets_a_placeholder(self):
        good = _picture(os.path.join(self.dir, "g.jpg"), (64, 48), (0, 200, 0))
        sheet = build_sheet(self.query, [{"path": os.path.join(self.dir, "gone.jpg")},
                                         {"path": good}], os.path.join(self.dir, "s.png"))
        self.assertEqual(sheet["tiles"][1]["problem"], "missing file")
        self.assertIsNone(sheet["tiles"][1]["image_box"])
        self.assertIn("[missing file]", sheet["table"])
        self.assertIsNotNone(sheet["tiles"][2]["image_box"])

    def test_no_reference_is_an_error(self):
        with self.assertRaises(ValueError):
            build_sheet(self.query, [], os.path.join(self.dir, "s.jpg"))

    def test_explicit_refs_with_labels(self):
        a = _picture(os.path.join(self.dir, "a.jpg"), (64, 48), (10, 10, 10))
        b = _picture(os.path.join(self.dir, "b.jpg"), (64, 48), (90, 90, 90))
        result = refsheet(self.query, [a, b], out=os.path.join(self.dir, "x.jpg"),
                          labels="Tower|Church", scores="0.004|")
        self.assertEqual([tile.get("label") for tile in result["tiles"][1:]],
                         ["Tower", "Church"])
        self.assertEqual(result["tiles"][1]["score"], "0.004")
        self.assertEqual(result["source"], "given")
        self.assertTrue(os.path.isfile(result["output"]))
        self.assertEqual(list(result)[0], "table")  # the brain reads the table first


class TestSheetFrom(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.query = _picture(os.path.join(self.dir, "q.jpg"), (400, 300), (0, 0, 255))

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_sites(self):
        out = os.path.join(self.dir, "run", "sites")
        alpha = os.path.join(out, "sites", "Alpha_Halt")
        beta = os.path.join(out, "sites", "Beta")
        os.makedirs(alpha)
        os.makedirs(beta)
        for folder, count in ((alpha, 3), (beta, 2)):
            for index in range(count):
                _picture(os.path.join(folder, f"{index:02d}.jpg"), (80, 60), (index * 50, 90, 0))
        # paths saved relative to another cwd: found again under the folder
        data = {"table": "...", "sites": [
            {"name": "Alpha Halt", "lat": 50.1, "lon": 8.1,
             "photo_items": [{"title": "File:A0.jpg", "lat": 50.1003, "lon": 8.1004}, {}, {}],
             "scores": [{"image": "elsewhere/run/sites/sites/Alpha_Halt/00.jpg", "score": 0.0061},
                        {"image": "elsewhere/run/sites/sites/Alpha_Halt/01.jpg", "score": 0.0042},
                        {"image": "elsewhere/run/sites/sites/Alpha_Halt/02.jpg", "score": 0.0011}],
             "verify": [{"image": "elsewhere/run/sites/sites/Alpha_Halt/00.jpg",
                         "same_place": True, "frac50": 0.0072},
                        {"image": "elsewhere/run/sites/sites/Alpha_Halt/01.jpg",
                         "same_place": False, "frac50": 0.0012}],
             "verified": True},
            {"name": "Beta", "lat": 50.2, "lon": 8.2,
             "scores": [{"image": "elsewhere/run/sites/sites/Beta/00.jpg", "score": 0.0009},
                        {"image": "elsewhere/run/sites/sites/Beta/01.jpg", "score": 0.0004}]}]}
        with open(os.path.join(out, "sites.json"), "w") as handle:
            json.dump(data, handle)
        return out

    def test_from_sites_folder(self):
        out = self._fake_sites()
        result = refsheet(self.query, source=out)
        self.assertEqual(result["source"], "sites")
        self.assertEqual(result["output"], os.path.join(out, "refsheet.jpg"))
        tiles = result["tiles"][1:]
        # best reference of every site first, then the second ones
        self.assertEqual([tile["label"] for tile in tiles],
                         ["Alpha Halt", "Beta", "Alpha Halt", "Beta", "Alpha Halt"])
        self.assertTrue(all("problem" not in tile for tile in tiles))
        self.assertEqual(tiles[0]["score"], "verify frac50 0.0072 pass  vf 1/2")
        self.assertEqual(tiles[1]["score"], "match frac50 0.0009")
        self.assertEqual((tiles[0]["lat"], tiles[0]["lon"]), (50.1003, 8.1004))  # photo geotag
        self.assertEqual((tiles[2]["lat"], tiles[2]["lon"]), (50.1, 8.1))  # the site's
        self.assertNotIn("*", result["table"])

    def test_from_corridor_folder_lead_first(self):
        out = os.path.join(self.dir, "corridor")
        refs = os.path.join(out, "refs")
        os.makedirs(refs)
        paths = [_picture(os.path.join(refs, f"00{i}_x.jpg"), (80, 60), (0, i * 60, 0))
                 for i in range(4)]
        data = {"verdict": "LEAD", "candidate": {"site": "Zed Halt", "osm": "node/2",
                                                 "lat": 49.0, "lon": 16.0},
                "rows": [
                    {"site": "Alpha", "osm": "node/1", "lat": 49.5, "lon": 16.5, "refs": 6,
                     "accepted": 0, "verified": 1,
                     "checks": [{"ref": paths[0], "lat": 49.5, "lon": 16.5, "frac50": 0.0008,
                                 "same_place": False}]},
                    {"site": "Zed Halt", "osm": "node/2", "lat": 49.0, "lon": 16.0, "refs": 5,
                     "accepted": 1, "verified": 2,
                     "checks": [{"ref": paths[1], "lat": 49.0, "lon": 16.0, "frac50": 0.0010,
                                 "same_place": False},
                                {"ref": paths[2], "lat": 49.0001, "lon": 16.0, "frac50": 0.0051,
                                 "same_place": True}]},
                    {"site": "No checks", "osm": "node/3", "lat": 48.0, "lon": 15.0,
                     "refs": 4, "accepted": 0, "verified": 0, "checks": []}]}
        with open(os.path.join(out, "corridor.json"), "w") as handle:
            json.dump(data, handle)
        result = refsheet(self.query, source=out, out=os.path.join(self.dir, "c.jpg"))
        self.assertEqual(result["source"], "corridor")
        tiles = result["tiles"][1:]
        self.assertEqual([tile["label"] for tile in tiles], ["Zed Halt", "Alpha", "Zed Halt"])
        self.assertEqual(tiles[0]["path"], paths[2])  # the accepted reference first
        self.assertEqual(tiles[0]["score"], "frac50 0.0051 pass  vf 1/2")
        self.assertEqual(tiles[0]["lat"], 49.0001)

    def test_from_plain_image_folder(self):
        rows = os.path.join(self.dir, "ris", "rows")
        os.makedirs(rows)
        for name in ("b_row.jpg", "a_row.png", "notes.txt"):
            if name.endswith(".txt"):
                open(os.path.join(rows, name), "w").close()
            else:
                _picture(os.path.join(rows, name), (60, 40), (200, 200, 0))
        result = refsheet(self.query, source=os.path.join(self.dir, "ris"),
                          out=os.path.join(self.dir, "r.jpg"))
        self.assertEqual(result["source"], "images")
        self.assertEqual([tile["label"] for tile in result["tiles"][1:]], ["a_row", "b_row"])

    def test_from_missing_folder_is_an_error(self):
        with self.assertRaises(ValueError):
            refsheet(self.query, source=os.path.join(self.dir, "nothing"))


LAT, LON = 52.0, 5.0
M = 1.0 / 111320.0  # degrees of latitude per metre


def _square(lat, lon, half_m):
    dlat, dlon = half_m * M, half_m * M / 0.6157  # cos(52 deg)
    ring = [(lat - dlat, lon - dlon), (lat - dlat, lon + dlon), (lat + dlat, lon + dlon),
            (lat + dlat, lon - dlon), (lat - dlat, lon - dlon)]
    return [{"lat": a, "lon": b} for a, b in ring]


def _fake_overpass():
    north = LAT + 150 * M
    south = LAT - 150 * M
    return {"elements": [
        {"type": "way", "id": 1, "tags": {"building": "yes", "building:levels": "5",
                                          "addr:housenumber": "12", "addr:street": "Teststraat"},
         "geometry": _square(north, LON - 0.002, 25)},
        {"type": "way", "id": 2, "tags": {"building": "house"},
         "geometry": _square(south, LON - 0.002, 25)},
        {"type": "way", "id": 3, "tags": {"building": "office", "height": "30",
                                          "name": "Tall Office"},
         "geometry": _square(north, LON + 0.002, 25)},
        {"type": "node", "id": 9, "lat": south, "lon": LON - 0.002,
         "tags": {"addr:housenumber": "7", "addr:street": "Kade"}},
        {"type": "way", "id": 4, "tags": {"highway": "residential", "name": "Teststraat"},
         "geometry": [{"lat": LAT, "lon": LON - 0.004}, {"lat": LAT, "lon": LON + 0.004}]},
        {"type": "way", "id": 5, "tags": {"natural": "water"},
         "geometry": _square(south, LON + 0.002, 40)},
        {"type": "way", "id": 6, "tags": {"railway": "rail"},
         "geometry": [{"lat": LAT + 60 * M, "lon": LON - 0.004},
                      {"lat": LAT + 60 * M, "lon": LON + 0.004}]},
        {"type": "way", "id": 7, "tags": {"railway": "subway", "tunnel": "yes"},
         "geometry": [{"lat": LAT - 60 * M, "lon": LON - 0.004},
                      {"lat": LAT - 60 * M, "lon": LON + 0.004}]},
        {"type": "relation", "id": 8, "tags": {"type": "multipolygon", "leisure": "park"},
         "members": [  # one outer ring split over two member ways
             {"type": "way", "role": "outer",
              "geometry": [{"lat": LAT + 100 * M, "lon": LON}, {"lat": LAT + 100 * M,
                                                              "lon": LON + 0.001},
                           {"lat": LAT + 130 * M, "lon": LON + 0.001}]},
             {"type": "way", "role": "outer",
              "geometry": [{"lat": LAT + 100 * M, "lon": LON},
                           {"lat": LAT + 130 * M, "lon": LON},
                           {"lat": LAT + 130 * M, "lon": LON + 0.001}]}]},
    ]}


class TestFootprints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.queries = []

    def tearDown(self):
        self.tmp.cleanup()

    def fetch(self, ql):
        self.queries.append(ql)
        return _fake_overpass()

    def _run(self, **kw):
        out = os.path.join(self.dir, "fp.png")
        return footprints(at=f"{LAT},{LON}", radius=300, out=out, fetch=self.fetch, **kw), out

    def test_image_size_attribution_and_one_query(self):
        result, out = self._run()
        self.assertEqual(len(self.queries), 1)
        self.assertIn("out geom;", self.queries[0])
        self.assertIn('way["building"]', self.queries[0])
        self.assertIn('node["addr:housenumber"]', self.queries[0])
        expected = (FP_LEFT + FP_MAP_PX + FP_RIGHT, FP_TOP + FP_MAP_PX + FP_TICKS + FP_ATTR)
        self.assertEqual(tuple(result["size"]), expected)
        self.assertEqual(expected[0], 1600)
        with Image.open(out) as image:
            self.assertEqual(image.size, expected)
            pixels = image.convert("RGB")
            # the attribution strip runs along the bottom
            self.assertEqual(pixels.getpixel((expected[0] - 3, expected[1] - 3)), FP_ATTR_BG)
            self.assertEqual(pixels.getpixel((expected[0] - 3, expected[1] - FP_ATTR + 2)),
                             FP_ATTR_BG)
            # buildings shaded by levels: 5 levels vs unknown; water in blue
            for way_id, colour in ((1, level_fill(5)), (2, UNKNOWN_FILL), (5, WATER)):
                element = next(e for e in _fake_overpass()["elements"] if e.get("id") == way_id)
                corner = element["geometry"][0]
                x, y = self._pixel(result, corner["lat"], corner["lon"])
                self.assertEqual(pixels.getpixel((x + 6, y - 6)), colour, way_id)
        self.assertIn("OpenStreetMap contributors", result["attribution"])
        self.assertIn("ODbL", result["attribution"])
        self.assertEqual(level_fill(5), LEVEL_BINS[2][2])

    @staticmethod
    def _pixel(result, lat, lon):
        south, west, north, east = result["bbox"]
        x = FP_LEFT + (lon - west) / (east - west) * FP_MAP_PX
        y = FP_TOP + (north - lat) / (north - south) * FP_MAP_PX
        return int(round(x)), int(round(y))

    def test_table_of_notable_buildings(self):
        result, out = self._run()
        rows = result["buildings"]
        self.assertEqual([row["id"] for row in rows], ["B1", "B2", "B3"])
        self.assertEqual(rows[0]["name"], "Tall Office")  # 30 m ~ 10 levels
        self.assertEqual(rows[0]["levels"], 10)
        self.assertTrue(rows[0]["levels_estimated"])
        self.assertEqual((rows[1]["housenumber"], rows[1]["street"], rows[1]["levels"]),
                         ("12", "Teststraat", 5))
        self.assertFalse(rows[1]["levels_estimated"])
        # the house number of an address point inside an untagged building
        self.assertEqual((rows[2]["housenumber"], rows[2]["street"], rows[2]["levels"]),
                         ("7", "Kade", None))
        self.assertAlmostEqual(rows[1]["lat"], LAT + 150 * M, places=4)
        counts = result["counts"]
        self.assertEqual((counts["buildings"], counts["with_levels"], counts["with_numbers"]),
                         (3, 1, 2))
        self.assertEqual(counts["roads"], 1)
        self.assertEqual(counts["railways"], 1)
        self.assertEqual(counts["tunnels_not_drawn"], 1)
        self.assertEqual(counts["water_areas"], 1)
        self.assertEqual(counts["parks_landuse"], 1)  # the stitched relation ring
        table = result["table"]
        self.assertTrue(table.splitlines()[0].startswith(f"footprints {out}"))
        self.assertIn("B2   12        Teststraat", table)
        self.assertIn("~10", table)
        self.assertEqual(list(result)[0], "table")

    def test_box_limit_is_checked_before_any_query(self):
        with self.assertRaises(ValueError) as caught:
            footprints(at=f"{LAT},{LON}", radius=800, out=os.path.join(self.dir, "x.png"),
                       fetch=self.fetch)
        self.assertIn("1500 m", str(caught.exception))
        with self.assertRaises(ValueError):
            footprints(bbox="52.0,5.0,52.02,5.02", out=os.path.join(self.dir, "x.png"),
                       fetch=self.fetch)
        self.assertEqual(self.queries, [])
        box, width_m, height_m = footprint_box(at=f"{LAT},{LON}", radius=750)
        self.assertAlmostEqual(width_m, 1500, delta=2)
        self.assertAlmostEqual(height_m, 1500, delta=2)
        with self.assertRaises(ValueError):
            footprint_box(bbox="52.01,5.0,52.0,5.01")  # south above north

    def test_bbox_mode_and_stable_query(self):
        out = os.path.join(self.dir, "b.png")
        result = footprints(bbox="51.999,4.998,52.001,5.002", out=out, fetch=self.fetch)
        self.assertIsNone(result["center"])
        self.assertIn("(51.999000,4.998000,52.001000,5.002000)", self.queries[0])
        self.assertEqual(footprint_query((51.999, 4.998, 52.001, 5.002)), self.queries[0])
        with Image.open(out) as image:
            self.assertEqual(image.size, tuple(result["size"]))

    def test_non_json_body_is_a_clear_error(self):
        from geochallenge.visual import OverpassReplyError
        html = ('<?xml version="1.0" encoding="UTF-8"?><html><head><title>OSM3S Response'
                '</title></head><body><p><strong>Error</strong>: runtime error: open64: 2 No '
                'such file or directory /opt/osm/db//osm3s_osm_base</p></body></html>')

        def parse_fails(_ql):  # what json.loads raises on an HTML error page
            return json.loads(html)
        with self.assertRaises(OverpassReplyError) as caught:
            footprints(at=f"{LAT},{LON}", radius=200, out=os.path.join(self.dir, "h.png"),
                       fetch=parse_fails)
        message = str(caught.exception)
        self.assertIn("non-JSON body", message)
        self.assertIn("runtime error: open64", message)
        self.assertNotIn("<", message)
        with self.assertRaises(OverpassReplyError) as caught:  # a raw body handed back
            footprints(at=f"{LAT},{LON}", radius=200, out=os.path.join(self.dir, "h.png"),
                       fetch=lambda _ql: html.encode())
        self.assertIn("runtime error", str(caught.exception))

    def test_http_error_reports_status_and_body(self):
        import io
        import urllib.error
        from geochallenge.visual import OverpassReplyError

        def banned(_ql):
            try:
                raise urllib.error.HTTPError("https://example.invalid/api", 429,
                                             "Too Many Requests", {},
                                             io.BytesIO(b"<p>rate_limited: try later</p>"))
            except urllib.error.HTTPError as exc:
                raise RuntimeError("Overpass unavailable") from exc
        with self.assertRaises(OverpassReplyError) as caught:
            footprints(at=f"{LAT},{LON}", radius=200, out=os.path.join(self.dir, "h.png"),
                       fetch=banned)
        self.assertIn("HTTP 429", str(caught.exception))
        self.assertIn("rate_limited: try later", str(caught.exception))
        from geochallenge.cli import cmd_footprints
        from types import SimpleNamespace
        with unittest.mock.patch("geochallenge.providers.overpass.query",
                                 side_effect=RuntimeError("Overpass unavailable: down")):
            result, text = cmd_footprints(SimpleNamespace(
                at=f"{LAT},{LON}", radius=200, bbox=None,
                out=os.path.join(self.dir, "c.png"), top=12))
        self.assertIsNone(text)
        self.assertEqual(result, {"error": "Overpass query failed: Overpass unavailable: down"})

    def test_empty_reply_and_cut_short_remark(self):
        def fetch(_ql):
            return {"elements": [], "remark": "runtime error: Query timed out"}
        result = footprints(at=f"{LAT},{LON}", radius=200, out=os.path.join(self.dir, "e.png"),
                            fetch=fetch)
        self.assertEqual(result["buildings"], [])
        self.assertIn("timed out", result["remark"])
        self.assertIn("no buildings", result["table"])
        self.assertIn("cut short", result["table"])


class TestCliAndRegistry(unittest.TestCase):
    def test_registry_entries(self):
        from geochallenge.agent.registry import REGISTRY, by_name, check_command
        for name in ("refsheet", "footprints", "render_skyline", "peaks"):
            tool = by_name(name)
            self.assertIsNotNone(tool, name)
            self.assertIn("look ", tool.purpose)
            self.assertIn("LEAD", tool.purpose)
            _tokens, error = check_command(tool.render("q.jpg", "out"))
            self.assertIsNone(error, name)
        for name in ("refsheet", "footprints"):
            self.assertIn("confirmations still come only from corridor, sites, solve and "
                          "terrain-locate records", by_name(name).purpose)
        self.assertEqual(len({tool.name for tool in REGISTRY}), len(REGISTRY))

    def test_usage_templates_parse(self):
        from geochallenge.agent.registry import by_name
        from geochallenge.cli import build_parser
        parser = build_parser()
        filled = {"LAT,LON": "46.5,7.9", "LAT": "46.5", "LON": "7.9", " H ": " 120 ",
                  " F ": " 60 "}
        for name, command in (("refsheet", "refsheet"), ("footprints", "footprints"),
                              ("render_skyline", "render-skyline"), ("peaks", "peaks")):
            line = by_name(name).render("q.jpg", "out") + " "
            for key, value in filled.items():
                line = line.replace(key, value)
            args = parser.parse_args(line.split())
            self.assertEqual(args.command, command)
        args = parser.parse_args(["footprints", "--at", "-33.92,18.42", "--radius", "300"])
        self.assertEqual(args.at, "-33.92,18.42")
        args = parser.parse_args(["refsheet", "q.jpg", "--from", "out/sites"])
        self.assertEqual((args.source, args.refs), ("out/sites", []))

    def test_pictures_never_become_evidence(self):
        """A sheet, a map or an overlay is a lead for the brain's eyes, never a ledger record
        or a region row, even when its table carries coordinates."""
        from geochallenge.agent.loop import RunFiles, evidence_from, text_clues
        from geochallenge.agent.region import rows_from
        with tempfile.TemporaryDirectory() as tmp:
            query = _picture(os.path.join(tmp, "q.jpg"), (64, 48), (0, 0, 255))
            ref = _picture(os.path.join(tmp, "r.jpg"), (64, 48), (0, 255, 0))
            sheet = refsheet(query, [ref], out=os.path.join(tmp, "s.jpg"), labels="Alpha")
            sheet["tiles"][1].update(lat=50.1, lon=8.1)
            fake = footprints(at=f"{LAT},{LON}", radius=300, out=os.path.join(tmp, "f.png"),
                              fetch=lambda _ql: _fake_overpass())
            overlay = {"image": query, "at": [46.5, 7.9], "rmse_deg": 0.3,
                       "overlay": os.path.join(tmp, "o.png"),
                       "peaks": [{"name": "Eiger", "lat": 46.58, "lon": 8.0}]}
            files = RunFiles(query, tmp)
            cases = ((f"refsheet {query} {ref} --out {tmp}/s.jpg", sheet, sheet["table"]),
                     (f"footprints --at {LAT},{LON} --out {tmp}/f.png", fake, fake["table"]),
                     (f"render-skyline {query} --at 46.5,7.9 --heading 1 --fov 50",
                      overlay, None),
                     (f"peaks {query} --lat 46.5 --lon 7.9 --heading 1 --fov 50",
                      {**overlay, "overlay": overlay["overlay"]}, None))
            for command, result, text in cases:
                wrapped = {"result": result, "text": text} if text else result
                for shape in (result, wrapped):
                    self.assertEqual(evidence_from(command, shape, files=files, prior=[]), [],
                                     command)
                    self.assertEqual(rows_from(command, shape), [], command)
                    self.assertEqual(text_clues(command, shape), [], command)
                    files.observe(command.split(), shape)
            self.assertEqual(files.references, {})  # no tile becomes a recorded reference

    def test_crop_says_what_is_wrong_with_its_box_or_its_file_name(self):
        from geochallenge.cli import build_parser
        with tempfile.TemporaryDirectory() as tmp:
            photo = os.path.join(tmp, "print.jpg")  # as a scanner or a print shop saves it
            Image.new("CMYK", (60, 40), (0, 200, 200, 0)).save(photo)

            def crop(box, name="part.png"):
                args = build_parser().parse_args(
                    ["crop", photo, "--box", box, "--output", os.path.join(tmp, name)])
                return args.func(args)[0]
            for box in ("1,2,3", "a,b,c,d", "0.1,0.1,0.5,0.5", "60,0,90,40", "9,9,9,20",
                        "0,40,9,50", "-9,0,0,9"):
                self.assertRegex(crop(box)["error"], "--box.*left,top,right,bottom.*60 x 40", box)
            for box, kept in (("-100,-100,5000,5000", [0, 0, 60, 40]), ("45,5,99,15",
                                                                        [45, 5, 60, 15])):
                self.assertEqual(crop(box)["box"], kept)  # no black where the photo ends
            self.assertRegex(crop("0,0,9,9", "part.heic")["error"], "part.heic.*.jpg or .png")
            self.assertNotIn("error", crop("0,0,30,40"))
            with Image.open(os.path.join(tmp, "part.png")) as part:
                self.assertGreater(part.convert("RGB").getpixel((5, 5))[0], 200)  # still red

    def test_cli_reports_errors_as_results(self):
        from geochallenge.cli import build_parser
        args = build_parser().parse_args(["footprints", "--at", "52,5", "--radius", "900"])
        result, text = args.func(args)
        self.assertIn("1500 m", result["error"])
        self.assertIsNone(text)
        args = build_parser().parse_args(["refsheet", "q.jpg", "r.jpg"])
        result, _text = args.func(args)
        self.assertIn("--out", result["error"])


if __name__ == "__main__":
    unittest.main()
