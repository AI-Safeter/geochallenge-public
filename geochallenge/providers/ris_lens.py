"""Google reverse image search: Cloud Vision Web Detection (API key) or Lens in your Chrome.

Three routes, first match wins:
1. ``GOOGLE_VISION_API_KEY``: the Vision API (below).
2. ``--wait N`` (N > 0): a person solves Google's captcha in Chrome (below).
3. The Lens Chrome (``bash setup.sh --lens-uc``, WSL): the owner's installed Chrome
   through undetected-chromedriver (providers/lens_uc_win.py), no person needed. Plain
   Playwright Chrome met a captcha on this network (Dec 2026), headed or headless; this one
   got Lens results. A captcha is still only reported, never touched.

With ``GOOGLE_VISION_API_KEY`` in the environment, the official
Vision API ``WEB_DETECTION`` feature answers: Google's best-guess label, named web
entities, the pages that use the image (with titles) and matching/similar image URLs.
The kind of information Lens shows (not the same results: never compared here), through a
documented API (the first 1000 images a month are free; it needs a billing account). The
key is read from the environment only and never written anywhere.

Without a key, Google answers automated uploads from this network with an "unusual
traffic" captcha, so nothing is sent unless a person asks for it: ``--wait N`` (N > 0) on
WSL with ``.cache/venv_win`` (Windows Python + Playwright, made by
``bash setup.sh --lens-chrome``) opens the owner's installed Chrome with its own profile
(``.cache/lens_profile``, see providers/revsearch_win.py) and gives that person N seconds
to solve the captcha. Otherwise `search` returns status ``unavailable`` at once. Nothing
here interacts with a captcha or retries one. (`ris` uses `chrome_search` for Yandex.)

Rows use the Yandex row shape (``title``, ``description``, ``url``) so `sites` and the
name extraction treat both engines alike.
"""
import base64
import datetime
import html as _html
import io
import json
import os
import re
import shlex
import subprocess
import urllib.error
import urllib.parse
import urllib.request

from ..util import CACHE_ROOT, PROJECT_ROOT

VISION_URL = "https://vision.googleapis.com/v1/images:annotate"
MAX_SIDE = 1600  # Vision request size stays far under the 10 MB JSON limit
# Google's answers, by photo: a rerun uploads nothing (5 of the first 23 uploads were
# repeats, one of them the 8th in two hours, which met a captcha). Not cache_dir: a
# benchmark run's own cache starts empty. No expiry: `--wait` or deleting the file asks
# Google again
LENS_CACHE = os.path.join(CACHE_ROOT, "lens_answers")
LENS_ROWS_MIN = 30  # a whole Lens page had 60 to 95 rows (16 pages, 2026-12-18)
_TAGS = re.compile(r"<[^>]+>")


def api_key():
    # only the dedicated variable: a generic GOOGLE_API_KEY is often a Gemini/Maps key, and
    # using it would upload every query photo to Google without the owner meaning to
    return os.environ.get("GOOGLE_VISION_API_KEY") or None


def _strip(text):
    return _html.unescape(_TAGS.sub("", text or "")).strip() or None


def parse_vision(reply):
    """(rows, image_urls) from a Vision images:annotate reply with webDetection."""
    web = ((reply.get("responses") or [{}])[0]).get("webDetection") or {}
    rows = []
    for label in web.get("bestGuessLabels") or []:
        if label.get("label"):
            rows.append({"title": label["label"], "description": None, "url": None,
                         "kind": "best_guess"})
    for entity in web.get("webEntities") or []:
        if entity.get("description"):
            rows.append({"title": entity["description"], "description": None, "url": None,
                         "kind": "entity", "score": entity.get("score")})
    for page in web.get("pagesWithMatchingImages") or []:
        rows.append({"title": _strip(page.get("pageTitle")), "description": None,
                     "url": page.get("url"), "kind": "page",
                     "full_match": bool(page.get("fullMatchingImages"))})
    images = []
    for key in ("fullMatchingImages", "partialMatchingImages", "visuallySimilarImages"):
        images += [item["url"] for item in web.get(key) or [] if item.get("url")]
    return rows, list(dict.fromkeys(images))


def _jpeg_bytes(image):
    """The photo as a fresh JPEG built from its pixels alone: no EXIF/GPS, comment, XMP
    or ICC block leaves the machine (convert() keeps .info, and Pillow writes the
    comment from it)."""
    from PIL import Image
    with Image.open(image) as picture:
        picture = picture.convert("RGB")
        picture.thumbnail((MAX_SIDE, MAX_SIDE))
        clean = Image.frombytes("RGB", picture.size, picture.tobytes())
    buffer = io.BytesIO()
    clean.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _jpeg_b64(image):
    return base64.b64encode(_jpeg_bytes(image)).decode()


def upload_payload(image):
    """Playwright file payload of the EXIF-free copy: the original file never leaves."""
    return {"name": "query.jpg", "mimeType": "image/jpeg", "buffer": _jpeg_bytes(image)}


def bridge_python():
    """The Windows Python of .cache/venv_win when running under WSL, else None."""
    import glob
    exe = os.path.join(CACHE_ROOT, "venv_win", "Scripts", "python.exe")
    on_wsl = bool(glob.glob("/proc/sys/fs/binfmt_misc/WSLInterop*"))  # -late with systemd
    return exe if on_wsl and os.path.exists(exe) else None


def uc_python():
    """The Windows Python of .cache/venv_lens_win (the Lens Chrome) under WSL, else None."""
    import glob
    exe = os.path.join(CACHE_ROOT, "venv_lens_win", "Scripts", "python.exe")
    on_wsl = bool(glob.glob("/proc/sys/fs/binfmt_misc/WSLInterop*"))
    return exe if on_wsl and os.path.exists(exe) else None


def windows_path(path):
    return subprocess.run(["wslpath", "-w", os.path.abspath(path)], capture_output=True,
                          text=True, check=True).stdout.strip()


def _bridge(command, label, timeout):
    """Run a Windows-side search script; its JSON reply with a Linux page path, or an error."""
    try:
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, cwd=PROJECT_ROOT)
        reply = json.loads(proc.stdout) if proc.stdout.strip() else {}
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        return {"status": "error", "engine": label, "error": str(exc)[:300]}
    if proc.returncode != 0 or "status" not in reply:  # crashed before its JSON line
        return {"status": "error", "engine": label,
                "error": f"exit {proc.returncode}: {(proc.stderr or '').strip()[-300:]}"}
    if reply.get("status") != "ok":
        return {"engine": label, **{key: reply.get(key) for key in
                                    ("status", "note", "error") if reply.get(key)}}
    page = reply.get("page")
    if page and not os.path.isabs(page):  # a Windows path (D:\\...): map it back
        page = subprocess.run(["wslpath", "-u", page], capture_output=True, text=True,
                              check=True).stdout.strip()
    return {"status": "ok", "engine": label, "page": page,
            "rows": parse_lens_links(reply.get("links") or []), "images": [],
            "url": reply.get("url"), "text": (reply.get("text") or "")[:3000]}


def _query_copy(image, out_dir):
    query = os.path.join(out_dir, "lens_query.jpg")
    with open(query, "wb") as handle:
        handle.write(_jpeg_bytes(image))  # the copy Google sees: no EXIF/GPS
    return query


LENS_UC_TIMEOUT_S = 240  # Chrome start, upload, results render; Chrome closes after


def uc_search(image, out_dir, python=None):
    """Lens in the owner's Chrome through undetected-chromedriver (lens_uc_win.py): no
    person, a visible window for ~20 s; a captcha is reported, never touched."""
    python = python or uc_python()
    command = [python, "-X", "utf8",
               windows_path(os.path.join(PROJECT_ROOT, "geochallenge", "providers",
                                         "lens_uc_win.py")),
               "--image", windows_path(_query_copy(image, out_dir)),
               "--profile", windows_path(os.path.join(CACHE_ROOT, "lens_uc_profile")),
               "--driver-dir", windows_path(os.path.join(CACHE_ROOT, "lens_uc_driver"))]
    return _bridge(command, "lens-uc", LENS_UC_TIMEOUT_S)


def chrome_search(image, out_dir, wait=0, python=None, engine="google"):
    """Reverse search in the owner's Chrome via providers/revsearch_win.py (Windows side).

    wait == 0: headless, a captcha is reported. wait > 0: visible Chrome, a person has
    `wait` seconds to solve a captcha."""
    python = python or bridge_python()
    label = "lens-chrome" if engine == "google" else f"{engine}-chrome"
    command = [python, "-X", "utf8",  # UTF-8 stdio whatever the console code page
               windows_path(os.path.join(PROJECT_ROOT, "geochallenge", "providers",
                                         "revsearch_win.py")),
               "--engine", engine, "--image", windows_path(_query_copy(image, out_dir)),
               "--out", windows_path(out_dir),
               "--profile", windows_path(os.path.join(CACHE_ROOT, "lens_profile")),
               "--wait", str(int(wait))]
    return _bridge(command, label, wait + 240)


def vision_search(image, key, timeout=60):
    """Vision Web Detection for one image: {status, engine, rows, images} or an error."""
    body = json.dumps({"requests": [{
        "image": {"content": _jpeg_b64(image)},
        "features": [{"type": "WEB_DETECTION", "maxResults": 50}]}]}).encode()
    request = urllib.request.Request(VISION_URL, data=body,  # key in a header, not the URL
                                     headers={"Content-Type": "application/json",
                                              "X-Goog-Api-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300].replace(key, "<key>")
        return {"status": "error", "engine": "vision", "error": f"HTTP {exc.code}: {detail}"}
    except (OSError, ValueError) as exc:  # URLError, timeouts, resets while reading
        return {"status": "error", "engine": "vision",
                "error": str(exc).replace(key, "<key>")}
    error = ((reply.get("responses") or [{}])[0]).get("error")
    if error:
        return {"status": "error", "engine": "vision",
                "error": str(error.get("message") or error)[:300]}
    rows, images = parse_vision(reply)
    return {"status": "ok", "engine": "vision", "rows": rows, "images": images}


GOOGLE_GOTO = "/goto?url="  # Lens wraps every result link (Dec 2026): google.com/goto?url=


def parse_lens_links(links):
    """Rows from (href, text) pairs of a Lens results page: external links and Google's
    wrapped result links (google.com/goto?url=...), one row per target with its longest
    text (a tile carries its site name alone and with the page title)."""
    rows, by_href = [], {}
    for href, text in links:
        parsed = urllib.parse.urlparse(href or "")
        host = parsed.netloc.lower()
        wrapped = "google." in host and GOOGLE_GOTO in (parsed.path + "?" + parsed.query)
        if not host or (("google." in host or "gstatic." in host) and not wrapped):
            continue
        title = " ".join((text or "").split())[:200] or None
        if href in by_href:
            row = by_href[href]
            if title and len(title) > len(row["title"] or ""):
                row["title"] = title
            continue
        if wrapped and not title:
            continue  # a bare wrapped link says nothing about the place
        by_href[href] = {"title": title, "description": None, "url": href, "kind": "page"}
        rows.append(by_href[href])
    return rows


def unavailable(image, out_dir, bridge):
    """No key and no interactive Chrome run asked for (or no bridge): nothing is sent."""
    again = f"geochal lens {shlex.quote(image)} --out {shlex.quote(out_dir)} --wait 300"
    return {"status": "unavailable",
            "note": "no GOOGLE_VISION_API_KEY, nothing sent to Google: set it (Cloud Vision "
                    "Web Detection), or on WSL run `bash setup.sh --lens-uc` (Lens in your "
                    "Chrome; it can meet a captcha), or " + ("" if bridge else "run `bash "
                                                        "setup.sh --lens-chrome`, then ")
                    + f"run `{again}` and solve Google's captcha in the Chrome window"}


def _saved_answer(path):
    """An earlier answer for the same photo, or None."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def search(image, out_dir, key=None, wait=0):
    """Google reverse image search of ``image``; writes OUT/lens.json and returns it.

    Cloud Vision with a key. Without one, the Playwright Chrome when a person asked for it
    (``wait`` > 0, WSL + .cache/venv_win), else the Lens Chrome (.cache/venv_lens_win);
    with neither, status unavailable at once, with no browser, no upload and no file
    written (an earlier lens.json stays).

    A whole answer is kept in LENS_CACHE under the photo's digest: the next search of the
    same photo returns it with its date (``cached``) and uploads nothing, on either Chrome
    route or with none left. ``wait`` > 0 always asks Google again."""
    from ..util import file_digest, write_json_atomic
    key = key if key is not None else api_key()
    digest = file_digest(image)  # sites skips other photos' files
    saved = os.path.join(LENS_CACHE, f"{'vision' if key else 'lens'}_{digest}.json")
    result = None if wait > 0 else _saved_answer(saved)
    bridge = None if key else bridge_python()
    person = wait > 0 and bool(bridge)
    lens_chrome = None if key or person else uc_python()
    if result is None and not (key or person or lens_chrome):
        return unavailable(image, out_dir, bridge)
    os.makedirs(out_dir, exist_ok=True)
    if result is None:
        if key:
            result = vision_search(image, key)
        elif person:
            result = chrome_search(image, out_dir, wait=wait, python=bridge)
        else:
            result = uc_search(image, out_dir, python=lens_chrome)
        result = {**result, "image_sha1": digest}
        # never a captcha, an error or a Lens page cut off while loading
        whole = 1 if key else LENS_ROWS_MIN
        if result["status"] == "ok" and len(result.get("rows") or ()) >= whole:
            try:
                os.makedirs(LENS_CACHE, exist_ok=True)
                write_json_atomic(saved, {**result, "page": None,  # a path in this OUT
                                          "cached": datetime.date.today().isoformat()},
                                  ensure_ascii=False)
            except OSError:
                pass  # the answer stands without its copy
    path = os.path.join(out_dir, "lens.json")
    write_json_atomic(path, result, ensure_ascii=False)
    return {**result, "json": path}
