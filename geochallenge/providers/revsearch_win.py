"""Reverse image search in the owner's installed Chrome (Windows side of WSL).

Run by the Windows Python in .cache/venv_win (Playwright only), never imported by the
Linux package. Chrome runs with its own profile (--profile, e.g. .cache/lens_profile), so
cookies from a captcha the owner solved by hand carry over to later searches.

Engines: google (Lens) and yandex, each through the engine's own upload page. (Bing
refused uploads from automated Chrome in Dec 2026: "Unable to process this search".)
--wait 0 runs headless and only reports a captcha. --wait N shows Chrome from the start and
gives a person N seconds to solve one; it never retries in another mode after a challenge.
Each engine is checked for a captcha before anything on its page is clicked. Nothing here
interacts with a captcha.

Prints one JSON object: {status: ok|captcha|error, engine, url, title, text, links, page}.
"""
import argparse
import json
import os
import sys
import time

LENS_UPLOAD = "https://lens.google.com/v3/upload?hl=en&re=df&ep=gsbubb"
CAPTCHA = {
    "google": ("/sorry/", "unusual traffic", "detected unusual", "recaptcha"),
    "yandex": ("showcaptcha", "smartcaptcha", "are you not a robot", "i'm not a robot",
               "подтвердите, что запросы"),
}


RESULTS = {  # URL fragments of a real results page, per engine
    "google": (("/search",), ("vsrid=", "lns_", "udm=26")),
    "yandex": (("/images/search",), ("cbir_id=", "rpt=imageview")),
}


class Challenge(Exception):
    """The engine served a captcha: stop before touching the page."""


def is_captcha(engine, url, text):
    blob = f"{url or ''} {text or ''}".lower()
    return any(marker in blob for marker in CAPTCHA[engine])


def on_results(engine, url):
    url = (url or "").lower()
    paths, params = RESULTS[engine]
    return any(path in url for path in paths) and any(param in url for param in params)


def _check(engine, page):
    if is_captcha(engine, page.url, page.inner_text("body")):
        raise Challenge()


def upload_google(page, image, timeout_ms):
    page.set_content(f'<form id="f" method="post" enctype="multipart/form-data" '
                     f'action="{LENS_UPLOAD}"><input type="file" name="encoded_image" '
                     f'id="i"></form>')
    page.set_input_files("#i", image)
    with page.expect_navigation(timeout=timeout_ms):
        page.evaluate("document.getElementById('f').submit()")


def upload_yandex(page, image, timeout_ms):
    page.goto("https://yandex.com/images/", wait_until="domcontentloaded", timeout=timeout_ms)
    page.wait_for_timeout(2500)
    _check("yandex", page)  # never click on a captcha page
    for selector in ("button[aria-label*='image' i]", "button[aria-label*='Search by' i]",
                     ".input__cbir-button", "button.cbir-icon"):
        try:
            page.click(selector, timeout=2500)
            break
        except Exception:
            continue
    page.wait_for_timeout(1000)
    page.set_input_files("input[type=file]", image, timeout=10000)
    _wait_results(page, "yandex", 45)


def _wait_results(page, engine, seconds):
    for _ in range(seconds):
        page.wait_for_timeout(1000)
        if on_results(engine, page.url) or is_captcha(engine, page.url, ""):
            return


UPLOAD = {"google": upload_google, "yandex": upload_yandex}


def attempt(engine, page, image, timeout_ms):
    """One upload: 'ok' (results page), 'captcha', or 'no_results'."""
    try:
        UPLOAD[engine](page, image, timeout_ms)
    except Challenge:
        return "captcha"
    except Exception:
        if is_captcha(engine, page.url, page.inner_text("body")):
            return "captcha"
        raise
    page.wait_for_timeout(2000)
    if is_captcha(engine, page.url, page.inner_text("body")):
        return "captcha"
    return "ok" if on_results(engine, page.url) else "no_results"


def settle(page, seconds=20):
    """Wait until the results stop growing (matches render after the first load)."""
    last, steady = -1, 0
    for _ in range(seconds * 2):
        page.wait_for_timeout(500)
        count = page.eval_on_selector_all("a[href]", "els => els.length")
        steady = steady + 1 if count == last else 0
        last = count
        if steady >= 4 and count > 20:
            break


def harvest(page):
    return {"url": page.url, "title": page.title(),
            "text": " ".join(page.inner_text("body").split())[:8000],
            "links": page.eval_on_selector_all(
                "a[href]", "els => els.map(e => [e.href, (e.innerText || "
                           "e.getAttribute('aria-label') || e.title || '').trim()])"),
            "html": page.content()}


def wait_for_person(page, engine, seconds):
    """True once the captcha page is gone (a person solved it in the window)."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        page.wait_for_timeout(1000)
        try:
            if not is_captcha(engine, page.url, page.inner_text("body")):
                return True
        except Exception:  # the page is navigating after the solve
            continue
    return False


def search(engine, image, profile, wait=0, timeout_ms=60000):
    """wait == 0: headless, a captcha is only reported. wait > 0: Chrome is visible from
    the start (no headless probe first), and a person has `wait` seconds to solve one."""
    from playwright.sync_api import sync_playwright
    visible = wait > 0
    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            profile, channel="chrome", headless=not visible, locale="en-US",
            viewport={"width": 1400, "height": 1800})
        try:
            page = context.pages[0] if context.pages else context.new_page()
            status = attempt(engine, page, image, timeout_ms)
            if status == "captcha" and visible:
                if not wait_for_person(page, engine, wait):
                    return {"status": "captcha", "note": f"captcha not solved within "
                            f"{wait} s (nothing tried to get past it)"}
                status = "ok" if on_results(engine, page.url) else \
                    attempt(engine, page, image, timeout_ms)  # the solve left the results
            if status == "captcha":
                return {"status": "captcha", "note": f"{engine} showed a captcha; run the "
                        f"command once with --wait 300 and solve it in the Chrome window"}
            if status != "ok":
                return {"status": "error", "url": page.url,
                        "error": f"{engine}: the upload did not reach a results page: "
                                 + " ".join(page.inner_text("body").split())[:200]}
            settle(page)
            return {"status": "ok", **harvest(page)}
        finally:
            context.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=sorted(UPLOAD), default="google")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--wait", type=int, default=0,
                        help="0: headless, report a captcha; N: visible Chrome, N seconds "
                             "for a person to solve a captcha")
    args = parser.parse_args(argv)
    try:
        os.makedirs(args.out, exist_ok=True)
        result = search(args.engine, args.image, args.profile, args.wait)
        if result.get("html"):
            page_path = os.path.join(args.out, f"{args.engine}_page.html")
            with open(page_path, "w", encoding="utf-8") as handle:
                handle.write(result.pop("html"))
            result["page"] = page_path
    except Exception as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
    result["engine"] = args.engine
    # ASCII escapes: the Windows console code page is not UTF-8 (cp949 on the owner's PC)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
