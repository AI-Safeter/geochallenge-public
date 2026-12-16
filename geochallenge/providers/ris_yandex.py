"""Yandex reverse image search: headless upload (Playwright) + result parsing.

Parsing works on saved HTML too, which is what the tests exercise.
"""
import html as _html
import json
import os
import re
import urllib.parse

from ..util import CACHE_ROOT

IMG_URL_RE = re.compile(r"img_url=([^&\"'\\]+)")
COMMONS_RE = re.compile(r"commons\.wikimedia\.org/wiki/(File:[^\"&'<> ?]+)")
CAPTCHA_MARKERS = ("showcaptcha", "SmartCaptcha", "captcha")


def _embedded(text, key):
    """The JSON value after the first ``"key":`` in an unescaped page, or None."""
    found = re.search(rf'"{re.escape(key)}"\s*:\s*', text)
    if not found:
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(text, found.end())
    except ValueError:
        return None
    return value


def _page_url(url):
    """A result page URL without Yandex's utm_* tracking parameters."""
    parts = urllib.parse.urlsplit(url or "")
    query = [(key, value) for key, value in urllib.parse.parse_qsl(parts.query)
             if not key.startswith("utm_")]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def similar_rows(html):
    """The similar-image rows of a results page, in page order.

    Each row: ``url`` (the image), ``title`` (of the page the image came from, as Yandex
    shows it under the thumbnail) and, when the "sites" block lists a page using that
    exact image, its ``page``, ``page_domain`` and ``description``. Without the
    similar-image block, the img_url links of :func:`parse_results` (url only).
    """
    text = _html.unescape(html or "")
    similar = _embedded(text, "cbirSimilar")
    thumbs = similar.get("thumbs") if isinstance(similar, dict) else None
    if not isinstance(thumbs, list):
        return [{"url": row["url"], "title": None, "page": None, "page_domain": None,
                 "description": None} for row in parse_results(html) if row["url"]]
    pages = {}  # image url -> first page that shows it (optional enrichment)
    sites = _embedded(text, "cbirSites")
    for site in (sites.get("sites") if isinstance(sites, dict) else None) or []:
        image = (site.get("originalImage") or {}).get("url") if isinstance(site, dict) else None
        if image and site.get("url") and image not in pages:
            pages[image] = site
    rows, seen = [], set()
    for thumb in thumbs:
        if not isinstance(thumb, dict):
            continue
        found = IMG_URL_RE.search(str(thumb.get("linkUrl") or ""))
        url = urllib.parse.unquote(found.group(1)) if found else None
        if not url or url in seen:
            continue
        seen.add(url)
        site = pages.get(url) or {}
        rows.append({"url": url, "title": thumb.get("title") or site.get("title"),
                     "page": _page_url(site["url"]) if site.get("url") else None,
                     "page_domain": site.get("domain"),
                     "description": site.get("description")})
    return rows


def parse_results(html):
    """Similar-image URLs and Commons file pages from raw Yandex HTML."""
    rows = []
    seen = set()
    for match in IMG_URL_RE.finditer(html):
        url = urllib.parse.unquote(match.group(1))
        if url in seen:
            continue
        seen.add(url)
        rows.append({"url": url, "page": None, "title": None})
    for match in COMMONS_RE.finditer(html):
        raw = match.group(1)
        title = urllib.parse.unquote(raw).replace("_", " ")
        page = "https://commons.wikimedia.org/wiki/" + raw
        if page in seen:
            continue
        seen.add(page)
        rows.append({"url": None, "page": page, "title": title})
    return rows


def is_captcha(html):
    return any(marker in html for marker in CAPTCHA_MARKERS)


def search(image, out_dir, timeout_ms=60000):
    """Upload ``image`` to Yandex and save the results page as OUT/page.html.

    Returns {status: ok|captcha|error, page, url}. On WSL with the Chrome bridge
    (.cache/venv_win) the owner's Chrome does the upload (headless; no captcha there in
    Dec 2026), else headless Chromium. A captcha page is reported and left alone:
    nothing tries to bypass it.
    """
    from .ris_lens import bridge_python, chrome_search, upload_payload
    if bridge_python():
        os.makedirs(out_dir, exist_ok=True)
        result = chrome_search(image, out_dir, wait=0, engine="yandex")
        if result.get("status") != "ok":
            return {key: result.get(key) for key in ("status", "error", "note", "engine")
                    if result.get(key)}
        page_path = os.path.join(out_dir, "page.html")
        os.replace(result["page"], page_path)
        return {"status": "ok", "page": page_path, "url": result.get("url"),
                "engine": "yandex-chrome"}
    # setup.sh installs Chromium inside the project; find it without `source .cache/env.sh`.
    local_browsers = os.path.join(CACHE_ROOT, "ms-playwright")
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and os.path.isdir(local_browsers):
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = local_browsers
    from playwright.sync_api import sync_playwright  # lazy: optional dependency
    os.makedirs(out_dir, exist_ok=True)
    page_path = os.path.join(out_dir, "page.html")
    upload = upload_payload(image)  # re-encoded: no EXIF/GPS reaches Yandex
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1800}, locale="en-US")
        page.goto("https://yandex.com/images/", wait_until="domcontentloaded", timeout=timeout_ms)
        page.wait_for_timeout(3000)
        page.mouse.click(730, 40)
        page.wait_for_timeout(1500)
        try:
            with page.expect_file_chooser(timeout=4000) as chooser:
                page.get_by_text(re.compile("select a file|upload|choose", re.I)).first.click(timeout=3000)
            chooser.value.set_files(upload)
        except Exception:
            for selector in ["button[aria-label*='mage']", ".input__cbir-button", "button.cbir-icon"]:
                try:
                    page.click(selector, timeout=3000)
                    break
                except Exception:
                    pass
            page.set_input_files("input[type=file]", upload, timeout=8000)
        page.wait_for_timeout(15000)
        html = page.content()
        url = page.url
        browser.close()
    with open(page_path, "w") as handle:
        handle.write(html)
    status = "captcha" if is_captcha(html) else "ok"
    return {"status": status, "page": page_path, "url": url}
