"""The Windows-side browser bridge, driven with a fake Playwright (no browser starts)."""
import io
import json
import sys
import types
import unittest
from contextlib import contextmanager, redirect_stdout
from unittest import mock

from geochallenge.providers import revsearch_win as bridge


class FakePage:
    def __init__(self, script):
        self.script = script  # url/body after each navigation step
        self.url, self.body, self.clicks = "about:blank", "", []

    def _go(self, key):
        self.url, self.body = self.script[key]

    def set_content(self, html):
        pass

    def set_input_files(self, selector, image, timeout=None):
        self._go("after_upload")

    @contextmanager
    def expect_navigation(self, timeout=None):
        yield

    def evaluate(self, code):
        pass

    def goto(self, url, **kwargs):
        self._go("home")

    def click(self, selector, timeout=None):
        self.clicks.append(selector)

    def wait_for_timeout(self, ms):
        pass

    def inner_text(self, selector):
        return self.body

    def eval_on_selector_all(self, selector, code):
        return 30 if "length" in code else [["https://commons.wikimedia.org/wiki/File:P.jpg",
                                              "Bzučivá zastávka"]]

    def title(self):
        return "results"

    def content(self):
        return "<html>Bzučivá</html>"


class FakeContext:
    def __init__(self, page):
        self.pages, self.closed = [page], False

    def close(self):
        self.closed = True


def fake_playwright(page, launches):
    class Chromium:
        def launch_persistent_context(self, profile, **kwargs):
            launches.append(kwargs)
            return FakeContext(page)

    @contextmanager
    def sync_playwright():
        yield types.SimpleNamespace(chromium=Chromium())
    module = types.ModuleType("playwright.sync_api")
    module.sync_playwright = sync_playwright
    return {"playwright": types.ModuleType("playwright"), "playwright.sync_api": module}


GOOGLE_RESULTS = ("https://www.google.com/search?vsrid=x&udm=26", "Visual matches Bzučivá")
SORRY = ("https://www.google.com/sorry/index?continue=x", "unusual traffic from your network")


class TestBridge(unittest.TestCase):
    def run_search(self, engine, script, wait=0):
        page, launches = FakePage(script), []
        with mock.patch.dict(sys.modules, fake_playwright(page, launches)):
            result = bridge.search(engine, "q.jpg", "profile", wait=wait)
        return result, page, launches

    def test_results_page_is_harvested(self):
        result, _, launches = self.run_search("google", {"after_upload": GOOGLE_RESULTS})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["links"][0][1], "Bzučivá zastávka")
        self.assertTrue(launches[0]["headless"])

    def test_wait_zero_reports_a_captcha_and_never_opens_a_window(self):
        result, _, launches = self.run_search("google", {"after_upload": SORRY}, wait=0)
        self.assertEqual(result["status"], "captcha")
        self.assertEqual([launch["headless"] for launch in launches], [True])  # no retry

    def test_wait_opens_chrome_visibly_from_the_start(self):
        with mock.patch.object(bridge, "wait_for_person", return_value=False):
            result, _, launches = self.run_search("google", {"after_upload": SORRY}, wait=5)
        self.assertEqual(result["status"], "captcha")
        self.assertEqual([launch["headless"] for launch in launches], [False])

    def test_captcha_on_the_home_page_stops_before_any_click(self):
        script = {"home": ("https://yandex.com/showcaptcha?retpath=x", "SmartCaptcha"),
                  "after_upload": ("https://yandex.com/images/search?cbir_id=1", "")}
        result, page, _ = self.run_search("yandex", script)
        self.assertEqual(result["status"], "captcha")
        self.assertEqual(page.clicks, [])

    def test_upload_that_misses_the_results_page_is_an_error(self):
        script = {"home": ("https://yandex.com/images/", "Yandex Images"),
                  "after_upload": ("https://yandex.com/images/",
                                   "Unable to process this search")}
        result, _, _ = self.run_search("yandex", script)
        self.assertEqual(result["status"], "error")
        self.assertIn("Unable to process", result["error"])

    def test_main_prints_ascii_json(self):  # the Windows console is cp949, not UTF-8
        reply = {"status": "ok", "url": "u", "text": "Bzučivá zastávka 서울", "links": []}
        out = io.StringIO()
        with mock.patch.object(bridge, "search", return_value=reply), redirect_stdout(out):
            bridge.main(["--image", "q.jpg", "--out", "/tmp", "--profile", "p"])
        printed = out.getvalue()
        self.assertTrue(printed.isascii())
        self.assertEqual(json.loads(printed)["text"], "Bzučivá zastávka 서울")


if __name__ == "__main__":
    unittest.main()
