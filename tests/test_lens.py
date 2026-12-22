"""Google reverse image search: Vision parsing, key hygiene, the keyless route, captcha
reporting, the agent prelude and the sites merge."""
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from unittest import mock

from geochallenge.providers import ris_lens

MARKERS = (b"MARKER-EXIF-OWNER", b"MARKER-COMMENT-OWNER", b"MARKER-XMP-OWNER")


def setUpModule():
    """Saved answers go to a throwaway folder, never the checkout's .cache."""
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    patch = mock.patch.object(ris_lens, "LENS_CACHE", folder.name)
    patch.start()
    unittest.addModuleCleanup(patch.stop)


def planted_jpeg(path, size=(40, 30)):
    """A photo carrying owner markers in EXIF, the JPEG comment and XMP."""
    from PIL import Image
    exif = Image.Exif()
    exif[0x010F] = MARKERS[0].decode()  # Make
    Image.new("RGB", size, "green").save(path, exif=exif, comment=MARKERS[1],
                                         xmp=b"<x:xmpmeta>" + MARKERS[2] + b"</x:xmpmeta>")
    raw = open(path, "rb").read()
    assert all(marker in raw for marker in MARKERS), "fixture lost a marker"
    return path


def assert_no_markers(case, data):
    for marker in MARKERS:
        case.assertNotIn(marker, data)

REPLY = {"responses": [{"webDetection": {
    "bestGuessLabels": [{"label": "bzučivá zastávka"}],
    "webEntities": [{"description": "Bzučivá", "score": 0.81},
                    {"description": "Railway platform", "score": 0.5}, {"score": 0.2}],
    "pagesWithMatchingImages": [
        {"url": "https://commons.wikimedia.org/wiki/File:Bzuciva.jpg",
         "pageTitle": "File:<b>Bzučivá</b>, Bzučivá zastávka 01.jpg",
         "fullMatchingImages": [{"url": "https://upload.wikimedia.org/x.jpg"}]}],
    "fullMatchingImages": [{"url": "https://upload.wikimedia.org/x.jpg"}],
    "visuallySimilarImages": [{"url": "https://e.com/a.jpg"}, {"url": "https://upload.wikimedia.org/x.jpg"}],
}}]}


class TestVision(unittest.TestCase):
    def test_parse_rows_and_images(self):
        rows, images = ris_lens.parse_vision(REPLY)
        self.assertEqual([r["kind"] for r in rows], ["best_guess", "entity", "entity", "page"])
        self.assertEqual(rows[3]["title"], "File:Bzučivá, Bzučivá zastávka 01.jpg")  # tags stripped
        self.assertTrue(rows[3]["full_match"])
        self.assertEqual(images, ["https://upload.wikimedia.org/x.jpg", "https://e.com/a.jpg"])

    def _image(self, tmp):
        from PIL import Image
        path = os.path.join(tmp, "q.jpg")
        Image.new("RGB", (40, 30), "green").save(path)
        return path

    def test_search_sends_one_request_and_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = mock.MagicMock()
            response.__enter__.return_value = io.StringIO(json.dumps(REPLY))
            with mock.patch.object(ris_lens.urllib.request, "urlopen",
                                   return_value=response) as urlopen:
                result = ris_lens.vision_search(self._image(tmp), "SECRETKEY")
        self.assertEqual(result["status"], "ok")
        body = json.loads(urlopen.call_args[0][0].data)
        self.assertEqual(body["requests"][0]["features"][0]["type"], "WEB_DETECTION")
        request = urlopen.call_args[0][0]
        self.assertNotIn("SECRETKEY", request.full_url)          # key travels in a header
        self.assertEqual(request.get_header("X-goog-api-key"), "SECRETKEY")

    def test_key_never_appears_in_an_error(self):
        error = urllib.error.HTTPError("u", 403, "Forbidden", {},
                                       io.BytesIO(b"API key SECRETKEY not valid"))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ris_lens.urllib.request, "urlopen", side_effect=error):
            result = ris_lens.vision_search(self._image(tmp), "SECRETKEY")
        self.assertEqual(result["status"], "error")
        self.assertNotIn("SECRETKEY", json.dumps(result))

    def test_search_prefers_the_api_and_saves_json(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ris_lens, "vision_search",
                                  return_value={"status": "ok", "rows": [], "images": []}) as api, \
                mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                mock.patch.object(ris_lens, "chrome_search") as chrome:
            result = ris_lens.search(__file__, tmp, key="K", wait=300)  # the key wins
            self.assertTrue(os.path.exists(result["json"]))
        api.assert_called_once()
        chrome.assert_not_called()

    def test_lens_command_with_a_key_uses_vision_only(self):
        from geochallenge import cli
        with tempfile.TemporaryDirectory() as tmp:
            image = self._image(tmp)
            out = os.path.join(tmp, "lens")
            def response(*_args, **_kw):
                reply = mock.MagicMock()
                reply.__enter__.return_value = io.StringIO(json.dumps(REPLY))
                return reply
            args = cli.build_parser().parse_args(["lens", image, "--out", out, "--no-geocode"])
            with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": "SECRETKEY"}), \
                    mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                    mock.patch.object(ris_lens.subprocess, "run") as run, \
                    mock.patch.object(ris_lens.urllib.request, "urlopen",
                                      side_effect=response) as urlopen:
                result, _ = cli.cmd_lens(args)
            with open(os.path.join(out, "lens.json"), encoding="utf-8") as handle:
                saved = handle.read()
        self.assertEqual((result["status"], result["engine"]), ("ok", "vision"))
        self.assertEqual(result["best_guess"], ["bzučivá zastávka"])
        self.assertEqual(urlopen.call_count, 2)  # the photo, then its lower half
        run.assert_not_called()  # no Chrome bridge
        self.assertIn('"engine": "vision"', saved)
        self.assertNotIn("SECRETKEY", saved + json.dumps(result, ensure_ascii=False))


class TestKeylessRoute(unittest.TestCase):
    """Without a key nothing reaches Google unless a person asks for Chrome (--wait N)."""

    def _search(self, wait, bridge):
        ok = {"status": "ok", "rows": [], "images": []}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                mock.patch.object(ris_lens, "bridge_python", return_value=bridge), \
                mock.patch.object(ris_lens, "uc_python", return_value=None), \
                mock.patch.object(ris_lens, "vision_search", return_value=ok) as api, \
                mock.patch.object(ris_lens, "chrome_search", return_value=ok) as chrome, \
                mock.patch.object(ris_lens.subprocess, "run") as run, \
                mock.patch.object(ris_lens.subprocess, "Popen") as popen:
            out = os.path.join(tmp, "lens")
            result = ris_lens.search(__file__, out, wait=wait)
            written = os.path.exists(os.path.join(out, "lens.json"))
        api.assert_not_called()
        run.assert_not_called()
        popen.assert_not_called()
        return result, chrome, written

    def test_without_wait_nothing_runs_even_with_the_bridge(self):
        began = time.time()
        result, chrome, written = self._search(wait=0, bridge="py.exe")
        self.assertLess(time.time() - began, 1.0)
        self.assertEqual(result["status"], "unavailable")
        chrome.assert_not_called()
        self.assertFalse(written)  # an earlier lens.json is never overwritten
        self.assertIn("GOOGLE_VISION_API_KEY", result["note"])
        self.assertIn("--wait 300", result["note"])
        self.assertNotIn("setup.sh --lens-chrome", result["note"])  # already there
        self.assertIn("setup.sh --lens-uc", result["note"])  # the route without a person

    def test_wait_uses_the_chrome_bridge(self):
        result, chrome, written = self._search(wait=300, bridge="py.exe")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(chrome.call_args.kwargs["wait"], 300)
        self.assertTrue(written)

    def test_wait_without_the_bridge_is_unavailable(self):
        result, chrome, written = self._search(wait=300, bridge=None)
        self.assertEqual(result["status"], "unavailable")
        chrome.assert_not_called()
        self.assertFalse(written)
        self.assertIn("setup.sh --lens-chrome", result["note"])

    def test_lens_command_reports_the_quick_status(self):
        from geochallenge import cli
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "lens")
            os.makedirs(out)
            with open(os.path.join(out, "lens.json"), "w") as handle:
                handle.write('{"status": "ok", "rows": []}')  # an earlier interactive run
            args = cli.build_parser().parse_args(["lens", __file__, "--out", out])
            with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                    mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                    mock.patch.object(ris_lens, "uc_python", return_value=None), \
                    mock.patch.object(ris_lens, "chrome_search") as chrome, \
                    mock.patch.object(ris_lens.subprocess, "run") as run:
                result, _ = cli.cmd_lens(args)
            with open(os.path.join(out, "lens.json")) as handle:
                self.assertIn('"ok"', handle.read())
        self.assertEqual(set(result), {"status", "note"})
        self.assertEqual(result["status"], "unavailable")
        chrome.assert_not_called()
        run.assert_not_called()


class TestLowerHalf(unittest.TestCase):
    # a rooftop photo (2026-12-18): the whole photo found the famous hill in the background,
    # seen from many places; its lower half (the foreground roofs) named the block, 165 m
    # from the spot, where the brain had answered a rooftop 870 m off
    def run_lens(self, lower_reply, engine="lens-uc"):
        from PIL import Image
        from geochallenge import cli
        calls = []

        def search(path, _folder, wait=0):
            with Image.open(path) as image:
                calls.append((image.size, image.convert("RGB").getpixel((20, 25))))
            if len(calls) == 1:
                return {"status": "ok", "engine": engine, "json": "lens.json",
                        "rows": [{"kind": "page", "title": "Fortville skyline at dusk",
                                  "url": "https://example.org/a"}]}
            if isinstance(lower_reply, Exception):
                raise lower_reply
            return lower_reply
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "q.jpg")
            photo = Image.new("RGB", (40, 100), "red")  # sky red, foreground blue
            photo.paste((0, 0, 255), (0, 50, 40, 100))
            photo.save(image)
            args = cli.build_parser().parse_args(["lens", image, "--out",
                                                  os.path.join(tmp, "lens"), "--no-geocode"])
            with mock.patch.object(ris_lens, "search", side_effect=search):
                result, _ = cli.cmd_lens(args)
        return result, calls

    def test_lens_also_searches_the_lower_half_of_the_photo(self):
        result, calls = self.run_lens(
            {"status": "ok", "engine": "vision", "json": "lower.json",
             "rows": [{"kind": "entity", "title": "Roof"},
                      {"kind": "page", "title": "Kelmora Square shops",
                       "url": "https://example.org/b"}]})
        (whole, _sky), (half, (red, _green, blue)) = calls
        self.assertEqual((whole, half), ((40, 100), (40, 50)))
        self.assertGreater(blue, 200)  # the foreground, not the sky
        self.assertLess(red, 60)
        self.assertEqual(result["lower_half"]["titles"], ["Kelmora Square shops"])
        keys = list(result)  # short fields print in this order: the photo's places first
        self.assertLess(keys.index("candidate_places"), keys.index("lower_half"))

    def test_both_brains_read_the_places_and_the_lower_half_first(self):
        # the agent loop prints a prelude result's first 2500 chars as they come, a
        # session its short fields first: 30 page rows (~12 KB) went before either
        from geochallenge import cli
        from geochallenge.agent.loop import summarize
        from geochallenge.agent.session import _shown
        pages = [{"kind": "page", "title": f"Fortville rooftops and harbour view number {n} "
                  "seen from the old town walls at dusk", "url": f"https://example.org/{n}"}
                 for n in range(30)]
        lower = [{"kind": "page", "title": f"Kelmora Square shops and arcade, photo {n}",
                  "url": f"https://example.org/k{n}"} for n in range(6)]
        places = [{"name": f"Place{n}", "count": 9 - n, "score": 9 - n, "lat": 1.0, "lon": 2.0,
                   "label": "Place, Some Street, Old Town, Fortville, Region, Country " * 2,
                   "source": "nominatim", "point_feature": False} for n in range(5)]
        names = [{"name": f"Name number {n}", "count": 3, "score": 3} for n in range(15)]
        replies = iter([{"status": "ok", "engine": "lens-uc", "rows": pages},
                        {"status": "ok", "engine": "lens-uc", "rows": lower}])
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "q.jpg")
            from PIL import Image
            Image.new("RGB", (40, 100), "white").save(image)
            args = cli.build_parser().parse_args(["lens", image, "--out", tmp])
            with mock.patch.object(ris_lens, "search", side_effect=lambda *a, **k: next(replies)), \
                    mock.patch.object(cli, "_names_and_places",
                                      side_effect=[(names, places), (names[:5], [])]):
                result, _ = cli.cmd_lens(args)
        for text in (summarize(result, 2500), summarize(_shown(result), 2500)):
            self.assertIn('"candidate_places"', text)
            self.assertIn("Kelmora Square shops and arcade, photo 5", text)

    def test_a_captcha_on_the_lower_half_keeps_the_photo_s_results(self):
        result, _calls = self.run_lens({"status": "captcha", "note": "solve it in Chrome"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["lower_half"], {"status": "captcha",
                                                "error": "solve it in Chrome"})

    def test_a_crash_on_the_lower_half_keeps_the_photo_s_results(self):
        result, _calls = self.run_lens(OSError("browser closed"))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["lower_half"]["status"], "error")
        self.assertIn("browser closed", result["lower_half"]["error"])

    def test_a_lower_half_folder_that_cannot_be_made_keeps_the_photo_s_results(self):
        make = os.makedirs

        def refuse(path, *args, **kwargs):
            if path.endswith("lower_half"):
                raise PermissionError("read-only folder")
            return make(path, *args, **kwargs)
        with mock.patch("os.makedirs", refuse):
            result, _calls = self.run_lens({"status": "ok", "rows": []})
        self.assertEqual(result["status"], "ok")
        self.assertIn("read-only folder", result["lower_half"]["error"])

    def test_vision_s_best_guess_is_a_title_of_the_lower_half(self):
        result, _calls = self.run_lens({"status": "ok", "engine": "vision", "rows": [
            {"kind": "best_guess", "title": "kelmora square"},
            {"kind": "entity", "title": "Roof"}]}, engine="vision")
        self.assertEqual(result["lower_half"]["titles"], ["kelmora square"])

    def test_the_person_route_is_not_asked_for_a_second_page(self):
        result, calls = self.run_lens({"status": "ok", "rows": []}, engine="lens-chrome")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["lower_half"]["status"], "skipped")


class TestChromeBridge(unittest.TestCase):

    def _run(self, reply):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            image = planted_jpeg(os.path.join(tmp, "q.jpg"))  # nothing of it may reach Google
            done = mock.Mock(stdout=json.dumps(reply), returncode=0, stderr="")
            with mock.patch.object(ris_lens, "windows_path", side_effect=lambda p: "W:" + p), \
                    mock.patch.object(ris_lens.subprocess, "run", return_value=done) as run:
                result = ris_lens.chrome_search(image, tmp, wait=30, python="py.exe")
                self.assertIn("-X", run.call_args[0][0])  # UTF-8 stdio on the Windows side
                with Image.open(os.path.join(tmp, "lens_query.jpg")) as sent:
                    self.assertEqual(len(sent.getexif()), 0)
                with open(os.path.join(tmp, "lens_query.jpg"), "rb") as sent:
                    assert_no_markers(self, sent.read())
        return result, run.call_args[0][0]

    def test_results_become_rows_and_the_sent_copy_has_no_exif(self):
        result, command = self._run({"status": "ok", "url": "https://www.google.com/search?x",
                                     "links": [["https://commons.wikimedia.org/wiki/File:P.jpg",
                                                "Bzučivá zastávka"]], "text": "Visual matches"})
        self.assertEqual(result["engine"], "lens-chrome")
        self.assertEqual(result["rows"][0]["title"], "Bzučivá zastávka")
        self.assertIn("--wait", command)
        self.assertEqual(command[command.index("--wait") + 1], "30")

    def test_a_crash_on_the_windows_side_is_an_error_with_its_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            image = os.path.join(tmp, "q.jpg")
            Image.new("RGB", (8, 8)).save(image)
            crashed = mock.Mock(stdout="", returncode=1,
                                stderr="ModuleNotFoundError: No module named 'playwright'")
            with mock.patch.object(ris_lens, "windows_path", side_effect=lambda p: p), \
                    mock.patch.object(ris_lens.subprocess, "run", return_value=crashed):
                result = ris_lens.chrome_search(image, tmp, python="py.exe")
        self.assertEqual(result["status"], "error")
        self.assertIn("playwright", result["error"])

    def test_captcha_is_reported(self):
        result, _ = self._run({"status": "captcha", "note": "captcha not solved within 30 s"})
        self.assertEqual(result["status"], "captcha")
        self.assertNotIn("rows", result)


class _FakePage:
    url = "https://example.invalid/"

    def __init__(self, uploads):
        self.uploads, self.mouse = uploads, mock.Mock()

    def set_input_files(self, selector, files, **kwargs):
        self.uploads.append(files)

    def expect_file_chooser(self, **kwargs):
        raise RuntimeError("no file chooser")  # Yandex: fall back to the input element

    def expect_navigation(self, **kwargs):
        import contextlib
        return contextlib.nullcontext()

    def content(self):
        return "<html></html>"

    def inner_text(self, selector):
        return ""

    def __getattr__(self, name):  # goto, wait_for_timeout, set_content, click, evaluate
        return lambda *args, **kwargs: None


class TestHeadlessUploadsStripExif(unittest.TestCase):
    """The headless Yandex fallback uploads the re-encoded copy, never the original file."""

    def _fake_playwright(self, uploads):
        import contextlib
        import types
        page = _FakePage(uploads)
        browser = mock.Mock(new_page=mock.Mock(return_value=page))
        driver = types.SimpleNamespace(chromium=mock.Mock(launch=mock.Mock(return_value=browser)))
        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = lambda: contextlib.nullcontext(driver)
        return {"playwright": types.ModuleType("playwright"), "playwright.sync_api": api}

    def _check(self, run):
        import sys
        from PIL import Image
        uploads = []
        with tempfile.TemporaryDirectory() as tmp:
            image = planted_jpeg(os.path.join(tmp, "q.jpg"), (32, 32))
            with mock.patch.dict(sys.modules, self._fake_playwright(uploads)), \
                    mock.patch.dict(os.environ, {"PLAYWRIGHT_BROWSERS_PATH": tmp}), \
                    mock.patch.object(ris_lens, "bridge_python", return_value=None):
                try:
                    run(image, tmp)
                except Exception:
                    pass  # only the upload matters here; the fake page has no results
        self.assertEqual(len(uploads), 1)
        sent = uploads[0]
        self.assertIsInstance(sent, dict)  # bytes in memory, not a path to the original
        self.assertEqual(sent["mimeType"], "image/jpeg")
        with Image.open(io.BytesIO(sent["buffer"])) as copy:
            self.assertEqual(len(copy.getexif()), 0)
        assert_no_markers(self, sent["buffer"])

    def test_headless_yandex(self):
        from geochallenge.providers import ris_yandex
        self._check(lambda image, out: ris_yandex.search(image, out))


class TestYandexRoute(unittest.TestCase):
    def test_viewer_region_is_not_a_place_row(self):
        from geochallenge.sites import ris_rows_from_html
        page = ('{"geolocation":{"region":"Seoul","tune":"x"}} {"title":"Seoul"} '
                '{"title":"Bzučivá zastávka"}')
        titles = [row["title"] for row in ris_rows_from_html(page)]
        self.assertEqual(titles, ["Bzučivá zastávka"])

    def test_ris_uses_the_chrome_bridge_when_present(self):
        from geochallenge.providers import ris_yandex
        with tempfile.TemporaryDirectory() as tmp:
            saved = os.path.join(tmp, "yandex_page.html")
            open(saved, "w").write("<html></html>")
            with mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                    mock.patch.object(ris_lens, "chrome_search",
                                      return_value={"status": "ok", "page": saved,
                                                    "url": "u"}) as chrome:
                result = ris_yandex.search("q.jpg", tmp)
            self.assertEqual(result["page"], os.path.join(tmp, "page.html"))
            self.assertTrue(os.path.exists(result["page"]))
        self.assertEqual(chrome.call_args.kwargs["engine"], "yandex")
        self.assertEqual(chrome.call_args.kwargs["wait"], 0)  # never a window in ris

    def test_ris_reports_a_bridge_captcha(self):
        from geochallenge.providers import ris_yandex
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                mock.patch.object(ris_lens, "chrome_search",
                                  return_value={"status": "captcha", "note": "n"}):
            self.assertEqual(ris_yandex.search("q.jpg", tmp)["status"], "captcha")


class TestLensLinks(unittest.TestCase):
    def test_only_external_links_become_rows(self):  # the Chrome bridge's results page
        rows = ris_lens.parse_lens_links([
            ("https://www.google.com/search?q=x", "Google"),
            ("https://commons.wikimedia.org/wiki/File:Bzuciva.jpg", "Bzučivá zastávka\\n Commons"),
            ("https://commons.wikimedia.org/wiki/File:Bzuciva.jpg", "dup"),
            ("https://encrypted-tbn0.gstatic.com/x", "thumb")])
        self.assertEqual(len(rows), 1)
        self.assertIn("Bzučivá", rows[0]["title"])


class TestIntegration(unittest.TestCase):
    def test_sites_reads_saved_lens_rows(self):
        from geochallenge import sites
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "lens"))
            with open(os.path.join(tmp, "lens", "lens.json"), "w") as handle:
                json.dump({"status": "ok", "rows": [
                    {"title": "Bzučivá zastávka", "url": None, "kind": "best_guess"},
                    {"title": None, "url": "https://x"}]}, handle)
            rows = sites._lens_rows(os.path.join(tmp, "sites"))
        self.assertEqual(rows, [{"title": "Bzučivá zastávka", "description": None, "url": None}])

    def test_captcha_lens_rows_are_ignored(self):
        from geochallenge import sites
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "lens"))
            with open(os.path.join(tmp, "lens", "lens.json"), "w") as handle:
                json.dump({"status": "captcha"}, handle)
            self.assertEqual(sites._lens_rows(os.path.join(tmp, "sites")), [])

    def test_lens_is_offered_to_the_brain_only_with_a_key(self):
        from geochallenge import cli
        from geochallenge.agent.registry import brain_registry, check_command
        with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": "K"}):
            self.assertIn("lens", [tool.name for tool in brain_registry(vision=False)])
        with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                mock.patch.object(ris_lens, "uc_python", return_value=None):
            registry = brain_registry(vision=False)
        self.assertNotIn("lens", [tool.name for tool in registry])
        _, error = check_command("lens q.jpg --out o/lens --wait 300", registry)
        self.assertIn("unknown command 'lens'", error)  # no keyless Chrome for the brain
        args = cli.build_parser().parse_args(["lens", "q.jpg", "--out", "o"])
        self.assertIs(args.func, cli.cmd_lens)
        self.assertEqual(args.wait, 0)

    def test_prelude_runs_lens_only_with_a_key(self):
        from geochallenge import cli
        from geochallenge.agent import loop
        self.assertIn("lens", loop.PRELUDE_TOOLS)
        self.assertIn("lens", cli.build_parser().parse_args(["agent", "q.jpg", "--out", "o"]).prelude)
        with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": "", "GOOGLE_API_KEY": "x"}), \
                mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                mock.patch.object(ris_lens, "uc_python", return_value=None):
            self.assertIsNone(ris_lens.api_key())  # a generic Google key never uploads photos
            self.assertFalse(loop._lens_available())  # the Chrome bridge is for a person
        with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": "K"}):
            self.assertTrue(loop._lens_available())

    def test_agent_template_never_opens_a_window(self):
        from geochallenge.agent.registry import REGISTRY
        tool = next(t for t in REGISTRY if t.name == "lens")
        self.assertNotIn("--wait", tool.render("q.jpg", "out"))

    def _prelude(self, env):
        import shutil
        from geochallenge.agent.loop import run_agent
        from geochallenge.agent.registry import brain_registry

        class Done:
            def complete(self, messages, tools=None):
                return {"text": json.dumps({"thought": "t", "done": True, "verdict": "NONE"})}
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        image, out, calls = os.path.join(tmp, "q.jpg"), os.path.join(tmp, "agent"), []
        open(image, "wb").close()
        with mock.patch.dict(os.environ, env):
            run_agent(image, out, max_steps=2, llm=Done(),
                      registry=brain_registry(vision=False),
                      execute=lambda tokens: calls.append(tokens) or {"ok": True},
                      prelude=("exif", "lens", "country"))
        with open(os.path.join(out, "trace.jsonl")) as handle:
            entries = [json.loads(line) for line in handle]
        return [tokens[0] for tokens in calls], entries

    def test_prelude_skips_lens_without_a_key(self):
        with mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                mock.patch.object(ris_lens, "uc_python", return_value=None):
            commands, entries = self._prelude({"GOOGLE_VISION_API_KEY": ""})
        self.assertEqual(commands, ["exif", "country"])
        skipped = [entry for entry in entries if entry["phase"] == "prelude_skipped"]
        self.assertEqual(skipped, [{"step": 1, "phase": "prelude_skipped", "tool": "lens",
                                    "reason": "no GOOGLE_VISION_API_KEY and no Lens Chrome "
                                              "(bash setup.sh --lens-uc)"}])
        steps = [entry["step"] for entry in entries if entry["phase"] == "prelude"]
        self.assertEqual(steps, [0, 1])  # the skip costs no step

    def test_prelude_runs_lens_with_a_key(self):
        commands, entries = self._prelude({"GOOGLE_VISION_API_KEY": "K"})
        self.assertEqual(commands, ["exif", "lens", "country"])
        self.assertNotIn("prelude_skipped", [entry["phase"] for entry in entries])
        lens = next(entry for entry in entries if entry.get("command", "").startswith("lens"))
        self.assertTrue(lens["command"].endswith("/agent/lens"))


GOTO = "https://www.google.com/goto?url="
LENS_PAGE = {"status": "ok", "url": "https://www.google.com/search?vsrid=x&udm=26",
             "text": "AI Overview The structure looks like a sentry box on the walls of "
                     "Fortville. Visual matches Fortville ramparts at dusk",
             "links": [["https://support.google.com/websearch/answer/1", "Accessibility help"],
                       ["https://www.google.com/webhp?hl=en", "Google home"],
                       ["https://www.google.com/search?vsrid=x&udm=48", "Exact matches"],
                       [GOTO + "AAA", "Photosite"],
                       [GOTO + "AAA", "Photosite Fortville ramparts at dusk, a sentry box"],
                       [GOTO + "BBB", "Travelsite PANORAMA CAFE, Fortville - Reviews"],
                       ["https://policies.google.com/terms", "Terms"]]}


class TestLensChrome(unittest.TestCase):
    """Keyless Lens in the owner's Chrome through undetected-chromedriver (lens_uc_win.py):
    no person needed, so the prelude and the brain may run it."""

    def test_wrapped_result_links_become_rows_one_per_target(self):
        rows = ris_lens.parse_lens_links(LENS_PAGE["links"])
        self.assertEqual([row["title"] for row in rows],
                         ["Photosite Fortville ramparts at dusk, a sentry box",
                          "Travelsite PANORAMA CAFE, Fortville - Reviews"])
        self.assertTrue(all(row["kind"] == "page" for row in rows))

    def test_keyless_search_runs_the_lens_chrome_and_saves_its_rows(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            image = planted_jpeg(os.path.join(tmp, "q.jpg"))
            out = os.path.join(tmp, "lens")
            done = mock.Mock(stdout=json.dumps(LENS_PAGE), returncode=0, stderr="")
            with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                    mock.patch.object(ris_lens, "uc_python", return_value="lensuc.exe"), \
                    mock.patch.object(ris_lens, "windows_path", side_effect=lambda p: "W:" + p), \
                    mock.patch.object(ris_lens.subprocess, "run", return_value=done) as run:
                result = ris_lens.search(image, out)
                with Image.open(os.path.join(out, "lens_query.jpg")) as sent:
                    self.assertEqual(len(sent.getexif()), 0)
                with open(os.path.join(out, "lens_query.jpg"), "rb") as sent:
                    assert_no_markers(self, sent.read())
                with open(os.path.join(out, "lens.json"), encoding="utf-8") as handle:
                    saved = json.load(handle)
        command = run.call_args[0][0]
        self.assertEqual(command[0], "lensuc.exe")
        self.assertTrue(command[3].endswith("lens_uc_win.py"))
        self.assertEqual((result["status"], result["engine"]), ("ok", "lens-uc"))
        self.assertEqual(len(result["rows"]), 2)
        self.assertIn("Fortville", result["text"])
        self.assertEqual(saved["engine"], "lens-uc")

    def test_a_captcha_is_reported_and_nothing_else_is_tried(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = mock.Mock(stdout=json.dumps({"status": "captcha", "note": "google captcha"}),
                             returncode=0, stderr="")
            with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                    mock.patch.object(ris_lens, "uc_python", return_value="lensuc.exe"), \
                    mock.patch.object(ris_lens, "windows_path", side_effect=lambda p: "W:" + p), \
                    mock.patch.object(ris_lens, "chrome_search") as chrome, \
                    mock.patch.object(ris_lens.subprocess, "run", return_value=done) as run:
                result = ris_lens.search(planted_jpeg(os.path.join(tmp, "q.jpg")),
                                         os.path.join(tmp, "lens"))
        self.assertEqual(result["status"], "captcha")
        self.assertEqual(run.call_count, 1)
        chrome.assert_not_called()

    def test_wait_still_asks_a_person_in_the_playwright_chrome(self):
        ok = {"status": "ok", "rows": [], "images": []}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                mock.patch.object(ris_lens, "uc_python", return_value="lensuc.exe"), \
                mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"), \
                mock.patch.object(ris_lens, "uc_search") as uc, \
                mock.patch.object(ris_lens, "chrome_search", return_value=ok) as chrome:
            ris_lens.search(__file__, os.path.join(tmp, "lens"), wait=300)
        chrome.assert_called_once()
        uc.assert_not_called()

    def test_the_lens_chrome_offers_lens_to_the_prelude_and_the_brain(self):
        from geochallenge.agent import loop
        from geochallenge.agent.registry import brain_registry
        with mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}), \
                mock.patch.object(ris_lens, "uc_python", return_value="lensuc.exe"):
            self.assertTrue(loop._lens_available())
            self.assertIn("lens", [tool.name for tool in brain_registry(vision=False)])

    def test_a_brain_never_opens_the_person_route(self):
        from geochallenge.agent.registry import REGISTRY, check_command
        for line in ("lens q.jpg --out o/lens --wait 300", "lens q.jpg --wait=300",
                     "lens q.jpg --out o/lens --wai 300", "lens q.jpg --w=300"):
            _, error = check_command(line, REGISTRY)
            self.assertIn("--wait", error, line)
        self.assertIsNone(check_command("lens q.jpg --out o/lens", REGISTRY)[1])

    def test_lens_takes_no_abbreviated_options(self):
        from geochallenge import cli
        with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
            cli.build_parser().parse_args(["lens", "q.jpg", "--wai", "300"])

    def test_lens_command_shows_the_results_page_text(self):
        from geochallenge import cli
        page = {"status": "ok", "engine": "lens-uc", "rows": ris_lens.parse_lens_links(
            LENS_PAGE["links"]), "text": LENS_PAGE["text"], "json": "o/lens.json"}
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(ris_lens, "search", return_value=page):
            result, _ = cli.cmd_lens(cli.build_parser().parse_args(
                ["lens", "q.jpg", "--out", out, "--no-geocode"]))
        self.assertIn("Fortville", result["page_text"])
        self.assertEqual(len(result["pages"]), 2)



class TestSavedAnswers(unittest.TestCase):
    """Google answers one photo once: a rerun reads the saved answer and uploads nothing
    (5 of the first 23 uploads were repeats, and one of them met the captcha)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = planted_jpeg(os.path.join(self.tmp.name, "q.jpg"))
        for patch in (mock.patch.object(ris_lens, "LENS_CACHE",
                                        os.path.join(self.tmp.name, "saved")),
                      mock.patch.dict(os.environ, {"GOOGLE_VISION_API_KEY": ""}),
                      mock.patch.object(ris_lens, "bridge_python", return_value="py.exe"),
                      mock.patch.object(ris_lens, "uc_python", return_value="lensuc.exe")):
            patch.start()
            self.addCleanup(patch.stop)

    def out(self, name):
        return os.path.join(self.tmp.name, name, "lens")

    def answer(self, engine="lens-uc", **changes):
        return {"status": "ok", "engine": engine, "images": [], "text": "AI Overview",
                "rows": self.rows(30), **changes}

    def rows(self, count):
        return [{"kind": "page", "title": f"Kelmora quay {index}",
                 "url": f"https://example.org/{index}"} for index in range(count)]

    def test_the_same_photo_is_uploaded_once(self):
        import datetime
        page = os.path.join(self.out("first_run"), "page.html")
        with mock.patch.object(ris_lens, "uc_search",
                               return_value=self.answer(page=page)) as upload:
            first = ris_lens.search(self.image, self.out("first_run"))
            again = ris_lens.search(self.image, self.out("second_run"))
        self.assertEqual(upload.call_count, 1)
        self.assertNotIn("cached", first)
        self.assertEqual(again["cached"], datetime.date.today().isoformat())
        self.assertEqual((again["status"], again["rows"]), ("ok", first["rows"]))
        self.assertEqual(again["json"], os.path.join(self.out("second_run"), "lens.json"))
        with open(again["json"], encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertEqual(saved["image_sha1"], first["image_sha1"])  # `sites` checks it
        self.assertNotIn("first_run", json.dumps([again, saved]))  # no earlier run's folder

    def test_another_photo_is_uploaded(self):
        other = planted_jpeg(os.path.join(self.tmp.name, "other.jpg"), size=(50, 30))
        with mock.patch.object(ris_lens, "uc_search", return_value=self.answer()) as upload:
            ris_lens.search(self.image, self.out("a"))
            ris_lens.search(other, self.out("b"))
        self.assertEqual(upload.call_count, 2)

    def test_only_an_answer_with_results_is_kept(self):
        for reply in ({"status": "captcha", "engine": "lens-uc", "note": "left alone"},
                      {"status": "error", "engine": "lens-uc", "error": "browser closed"},
                      self.answer(rows=[]),  # a page that never rendered its tiles
                      self.answer(rows=self.rows(29))):  # one cut off while loading
            with self.subTest(reply["status"], rows=len(reply.get("rows") or ())), \
                    mock.patch.object(ris_lens, "uc_search", return_value=reply) as upload:
                ris_lens.search(self.image, self.out("a"))
                self.assertNotIn("cached", ris_lens.search(self.image, self.out("b")))
                self.assertEqual(upload.call_count, 2)

    def test_an_unreadable_saved_answer_is_asked_again(self):
        with mock.patch.object(ris_lens, "uc_search", return_value=self.answer()) as upload:
            ris_lens.search(self.image, self.out("a"))
            (name,) = os.listdir(ris_lens.LENS_CACHE)
            with open(os.path.join(ris_lens.LENS_CACHE, name), "w") as handle:
                handle.write('{"status": "o')
            self.assertEqual(ris_lens.search(self.image, self.out("b"))["status"], "ok")
        self.assertEqual(upload.call_count, 2)

    def test_an_answer_that_cannot_be_kept_still_counts(self):
        blocked = os.path.join(self.tmp.name, "a_file")
        open(blocked, "w").close()  # a file where the folder should be
        with mock.patch.object(ris_lens, "LENS_CACHE", blocked), \
                mock.patch.object(ris_lens, "uc_search", return_value=self.answer()):
            result = ris_lens.search(self.image, self.out("a"))
        self.assertEqual((result["status"], len(result["rows"])), ("ok", 30))

    def test_a_vision_key_is_not_answered_with_a_lens_page(self):
        with mock.patch.object(ris_lens, "uc_search", return_value=self.answer()), \
                mock.patch.object(ris_lens, "vision_search",
                                  return_value=self.answer("vision")) as vision:
            ris_lens.search(self.image, self.out("a"))
            self.assertEqual(ris_lens.search(self.image, self.out("b"), key="K")["engine"],
                             "vision")
        vision.assert_called_once()

    def test_a_short_vision_answer_is_a_whole_one(self):
        with mock.patch.object(ris_lens, "vision_search",
                               return_value=self.answer("vision", rows=self.rows(1))) as vision:
            for folder in ("a", "b"):
                ris_lens.search(self.image, self.out(folder), key="K")
        vision.assert_called_once()

    def test_wait_asks_again_whatever_the_route(self):
        for route, key, bridge in (("vision_search", "K", "py.exe"), ("uc_search", "", None),
                                   ("chrome_search", "", "py.exe")):
            with self.subTest(route), \
                    mock.patch.object(ris_lens, "bridge_python", return_value=bridge), \
                    mock.patch.object(ris_lens, route,
                                      return_value=self.answer(route)) as upload:
                for folder in ("a", "b"):
                    result = ris_lens.search(self.image, self.out(folder), key=key, wait=120)
                self.assertEqual((upload.call_count, "cached" in result), (2, False))

    def test_a_saved_answer_needs_no_chrome_and_no_key(self):
        with mock.patch.object(ris_lens, "chrome_search",
                               return_value=self.answer("lens-chrome")):
            ris_lens.search(self.image, self.out("a"), wait=120)
        with mock.patch.object(ris_lens, "uc_python", return_value=None):
            self.assertEqual(ris_lens.search(self.image, self.out("b"))["status"], "ok")

    def test_a_person_always_gets_a_new_search_and_it_serves_the_next_run(self):
        with mock.patch.object(ris_lens, "uc_search", return_value=self.answer()) as upload, \
                mock.patch.object(ris_lens, "chrome_search",
                                  return_value=self.answer("lens-chrome")) as person:
            ris_lens.search(self.image, self.out("a"))
            ris_lens.search(self.image, self.out("b"), wait=120)
            self.assertEqual(ris_lens.search(self.image, self.out("c"))["engine"],
                             "lens-chrome")  # the captcha they solved is not wasted
        person.assert_called_once()
        self.assertEqual(upload.call_count, 1)

    def test_the_command_dates_a_saved_answer_and_still_searches_the_lower_half(self):
        from geochallenge import cli
        half = self.answer(rows=[{"kind": "page", "title": "Kelmora Square shops",
                                  "url": "https://example.org/b"}])
        with mock.patch.object(ris_lens, "chrome_search",
                               return_value=self.answer("lens-chrome")):
            ris_lens.search(self.image, self.out("a"), wait=120)
        args = cli.build_parser().parse_args(["lens", self.image, "--out", self.out("b"),
                                              "--no-geocode"])
        with mock.patch.object(ris_lens, "uc_search", return_value=half) as upload:
            result, _ = cli.cmd_lens(args)
        self.assertRegex(result["cached"], r"^\d{4}-\d\d-\d\d$")
        self.assertEqual(result["lower_half"]["titles"], ["Kelmora Square shops"])
        self.assertEqual(upload.call_count, 1)  # the lower half only

    def test_wait_asks_again_for_the_lower_half_too(self):
        # the photo's rows were new and its lower half's titles the first run's, unmarked
        from geochallenge import cli
        with mock.patch.object(ris_lens, "bridge_python", return_value=None), \
                mock.patch.object(ris_lens, "uc_search", return_value=self.answer()) as upload:
            for options, uploads in (([], 2), ([], 2), (["--wait", "5"], 4)):
                cli.cmd_lens(cli.build_parser().parse_args(
                    ["lens", self.image, "--out", self.out("a"), "--no-geocode", *options]))
                self.assertEqual(upload.call_count, uploads, options)


class TestLensChromeScript(unittest.TestCase):
    """providers/lens_uc_win.py runs on Windows; its driver logic is tested with a fake uc."""

    def fake_uc(self, chrome):
        fake = mock.MagicMock()
        fake.Chrome.side_effect = chrome
        fake.patcher.Patcher = type("Patcher", (), {"data_path": "home"})
        return fake

    def test_a_driver_for_a_newer_chrome_is_retried_once_pinned(self):
        from geochallenge.providers import lens_uc_win
        made = []

        def chrome(options=None, version_main=None):
            made.append(version_main)
            if version_main is None:
                raise RuntimeError("session not created: This version of ChromeDriver only "
                                   "supports Chrome version 146\nCurrent browser version is "
                                   "145.0.7632.6 with binary path C:\\chrome.exe")
            return "driver"
        with mock.patch.dict("sys.modules", {"undetected_chromedriver": self.fake_uc(chrome)}):
            driver = lens_uc_win.build_driver("profile", "drivers")
        self.assertEqual((driver, made), ("driver", [None, 145]))

    def test_a_captcha_while_the_results_load_is_reported(self):
        # as an "ok" with no rows it let `lens` upload the lower half straight after it
        from geochallenge.providers import lens_uc_win
        driver = mock.Mock(current_url="https://www.google.com/search?q=1")

        def load(page):
            page.current_url = "https://www.google.com/sorry/index?continue=x"
        with mock.patch.object(lens_uc_win, "build_driver", return_value=driver), \
                mock.patch.object(lens_uc_win, "upload", return_value=driver.current_url), \
                mock.patch.object(lens_uc_win, "body_text", return_value=""), \
                mock.patch.object(lens_uc_win, "results_links", return_value=[]), \
                mock.patch.object(lens_uc_win, "wait_for_results", side_effect=load):
            reply = lens_uc_win.search("q.jpg", "profile", "drivers")
        self.addCleanup(lens_uc_win.DRIVER.clear)
        self.assertEqual(reply["status"], "captcha")
        driver.quit.assert_called_once()

    def test_results_that_mention_unusual_traffic_are_no_captcha(self):
        from geochallenge.providers import lens_uc_win
        driver = mock.Mock(current_url="https://www.google.com/search?q=1")
        links = [[f"https://example.org/{k}", "Unusual traffic signs"] for k in range(8)]
        texts = iter(["Google", *["Unusual traffic signs"] * 9])  # the home page, then results
        with mock.patch.object(lens_uc_win, "build_driver", return_value=driver), \
                mock.patch.object(lens_uc_win, "upload", return_value=driver.current_url), \
                mock.patch.object(lens_uc_win, "body_text", side_effect=lambda _: next(texts)), \
                mock.patch.object(lens_uc_win, "results_links", return_value=links), \
                mock.patch.object(lens_uc_win.time, "sleep"):
            reply = lens_uc_win.search("q.jpg", "profile", "drivers")
        self.addCleanup(lens_uc_win.DRIVER.clear)
        self.assertEqual((reply["status"], reply["links"]), ("ok", links))

    def test_the_deadline_quits_chrome_and_still_prints_one_answer(self):
        from geochallenge.providers import lens_uc_win
        driver, printed, exits = mock.Mock(), [], []
        lens_uc_win.DRIVER.append(driver)
        self.addCleanup(lens_uc_win.DRIVER.clear)
        lens_uc_win.abort(write=printed.append, leave=exits.append)
        driver.quit.assert_called_once()
        self.assertEqual(json.loads(printed[0])["status"], "error")
        self.assertIn("deadline", json.loads(printed[0])["error"])
        self.assertEqual(exits, [0])


if __name__ == "__main__":
    unittest.main()

