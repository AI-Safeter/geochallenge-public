"""Google Lens in the owner's installed Chrome through undetected-chromedriver.

Run by the Windows Python in .cache/venv_lens_win (``bash setup.sh --lens-uc``), never
imported by the Linux package (providers/ris_lens.py starts it). Plain Playwright Chrome met
Google's captcha on this network (Dec 2026), headed or headless; this driver got Lens
results. The approach (upload from inside the page, then render the results URL) follows
chrome-lens-search (MIT, github.com/darcodev/chrome-lens-search). Chrome shows a window for
the ~20 s a search takes. A captcha is reported and left alone; nothing is retried. Past
DEADLINE_S the script quits Chrome and answers an error itself, before ris_lens's 240 s
timeout kills it with Chrome (and its profile lock) left behind.

Prints one JSON object: {status: ok|captcha|error, url, text, links: [[href, text], ...]}.
"""
import argparse
import base64
import gc
import json
import os
import re
import sys
import threading
import time

HOME = "https://www.google.com/?hl=en"
UPLOAD = "https://www.google.com/searchbyimage/upload"
CAPTCHA = ("/sorry/", "unusual traffic", "detected unusual", "recaptcha")
RESULT_WAIT_S = 25
DEADLINE_S = 200  # under ris_lens.LENS_UC_TIMEOUT_S (240)
DRIVER = []  # the live driver, for abort()


def abort(write=sys.stdout.write, leave=os._exit):
    """The deadline passed: quit Chrome, print the one JSON answer, end the process."""
    for driver in DRIVER:
        try:
            driver.quit()
        except Exception:
            pass
    write(json.dumps({"status": "error",
                      "error": f"Lens Chrome passed its {DEADLINE_S} s deadline"}) + "\n")
    leave(0)


def is_captcha(url, text):
    blob = f"{url or ''} {text or ''}".lower()
    return any(marker in blob for marker in CAPTCHA)


def build_driver(profile, driver_dir):
    import undetected_chromedriver as uc
    uc.patcher.Patcher.data_path = driver_dir  # its chromedriver stays in the project

    def options():  # uc mutates options: one fresh object per attempt
        chosen = uc.ChromeOptions()
        for arg in ("--lang=en-US", "--window-size=1280,2000", f"--user-data-dir={profile}"):
            chosen.add_argument(arg)
        return chosen
    try:
        return uc.Chrome(options=options())
    except Exception as exc:  # a chromedriver one major ahead of the installed Chrome
        match = re.search(r"Current browser version is (\d+)", str(exc))
        if not match:
            raise
        version = int(match.group(1))
    # outside the except block: the failed instance (its Chrome holds the profile) is
    # collected and quit before a second Chrome starts on the same profile
    gc.collect()
    return uc.Chrome(options=options(), version_main=version)


def body_text(driver):
    try:
        return driver.execute_script("return document.body ? document.body.innerText : ''")
    except Exception:
        return ""


def upload(driver, image):
    """POST the photo from inside the page (its cookies); the results URL, else None."""
    with open(image, "rb") as handle:
        b64 = base64.b64encode(handle.read()).decode()
    driver.set_script_timeout(90)
    reply = driver.execute_async_script(
        r"""
        const b64 = arguments[0], endpoint = arguments[1], done = arguments[arguments.length - 1];
        try {
            const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
            const form = new FormData();
            form.append('encoded_image', new Blob([bytes], {type: 'image/jpeg'}), 'query.jpg');
            fetch(endpoint, {method: 'POST', body: form, redirect: 'follow'})
                .then(r => done({url: r.url})).catch(e => done({error: String(e)}));
        } catch (e) { done({error: String(e)}); }
        """, b64, UPLOAD)
    return (reply or {}).get("url")


def results_links(driver):
    return driver.execute_script(
        r"""
        const norm = s => (s || '').replace(/\s+/g, ' ').trim();
        return Array.from(document.querySelectorAll('a[href]')).map(a => [a.href,
            norm(a.getAttribute('aria-label') || a.innerText || (a.querySelector('img') || {}).alt)]);
        """) or []


def result_tiles(driver):
    """The page's links to the pages Lens found (wrapped or external)."""
    return [href for href, _ in results_links(driver)
            if "/goto?url=" in href or ("://" in href and "google." not in href
                                        and "gstatic." not in href)]


def met_captcha(driver):
    """A captcha instead of results; a page with results may say "unusual traffic" itself."""
    return not result_tiles(driver) and is_captcha(driver.current_url, body_text(driver))


def wait_for_results(driver, seconds=RESULT_WAIT_S):
    """Until the page shows result tiles, or ``seconds``."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if len(result_tiles(driver)) > 5:
            time.sleep(2.0)  # late tiles
            return
        time.sleep(1.0)


def search(image, profile, driver_dir):
    driver = build_driver(profile, driver_dir)
    DRIVER.append(driver)
    try:
        driver.set_page_load_timeout(60)
        driver.get(HOME)
        if is_captcha(driver.current_url, body_text(driver)):
            return {"status": "captcha", "note": "google showed a captcha (left alone)"}
        url = upload(driver, image)
        if not url:
            return {"status": "error", "error": "the Lens upload returned no results URL"}
        driver.get(url)
        if met_captcha(driver):
            return {"status": "captcha", "note": "google showed a captcha (left alone)"}
        wait_for_results(driver)
        if met_captcha(driver):  # it can come while loading
            return {"status": "captcha", "note": "google showed a captcha (left alone)"}
        return {"status": "ok", "url": driver.current_url, "text": body_text(driver),
                "links": results_links(driver)}
    finally:
        driver.quit()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--profile", required=True, help="Chrome user-data-dir")
    parser.add_argument("--driver-dir", required=True, help="where chromedriver is kept")
    args = parser.parse_args(argv)
    timer = threading.Timer(DEADLINE_S, abort)
    timer.daemon = True
    timer.start()
    try:
        reply = search(args.image, args.profile, args.driver_dir)
    except Exception as exc:  # one JSON line whatever happens
        reply = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    timer.cancel()
    sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
