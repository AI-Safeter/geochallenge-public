"""Google reverse image search: Cloud Vision Web Detection (API key) or Lens in your Chrome.

With ``GOOGLE_VISION_API_KEY`` in the environment, the official
Vision API ``WEB_DETECTION`` feature answers: Google's best-guess label, named web
entities, the pages that use the image (with titles) and matching/similar image URLs.
That is the information Lens shows, through a documented API (free tier: 1000
images/month). The key is read from the environment only and never written anywhere.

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


def windows_path(path):
    return subprocess.run(["wslpath", "-w", os.path.abspath(path)], capture_output=True,
                          text=True, check=True).stdout.strip()


def chrome_search(image, out_dir, wait=0, python=None, engine="google"):
    """Reverse search in the owner's Chrome via providers/revsearch_win.py (Windows side).

    wait == 0: headless, a captcha is reported. wait > 0: visible Chrome, a person has
    `wait` seconds to solve a captcha."""
    python = python or bridge_python()
    label = "lens-chrome" if engine == "google" else f"{engine}-chrome"
    query = os.path.join(out_dir, "lens_query.jpg")
    with open(query, "wb") as handle:
        handle.write(_jpeg_bytes(image))  # the copy Google sees: no EXIF/GPS
    command = [python, "-X", "utf8",  # UTF-8 stdio whatever the console code page
               windows_path(os.path.join(PROJECT_ROOT, "geochallenge", "providers",
                                         "revsearch_win.py")),
               "--engine", engine, "--image", windows_path(query), "--out", windows_path(out_dir),
               "--profile", windows_path(os.path.join(CACHE_ROOT, "lens_profile")),
               "--wait", str(int(wait))]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=wait + 240, cwd=PROJECT_ROOT)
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
    if page and not os.path.isabs(page):  # a Windows path (D:\...): map it back
        page = subprocess.run(["wslpath", "-u", page], capture_output=True, text=True,
                              check=True).stdout.strip()
    return {"status": "ok", "engine": label, "page": page,
            "rows": parse_lens_links(reply.get("links") or []), "images": [],
            "url": reply.get("url"), "text": (reply.get("text") or "")[:3000]}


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


def parse_lens_links(links):
    """Rows from (href, text) pairs of a Lens results page: external links only."""
    rows, seen = [], set()
    for href, text in links:
        host = urllib.parse.urlparse(href or "").netloc.lower()
        if not host or "google." in host or "gstatic." in host or href in seen:
            continue
        seen.add(href)
        title = " ".join((text or "").split())[:200] or None
        rows.append({"title": title, "description": None, "url": href, "kind": "page"})
    return rows


def unavailable(image, out_dir, bridge):
    """No key and no interactive Chrome run asked for (or no bridge): nothing is sent."""
    again = f"geochal lens {shlex.quote(image)} --out {shlex.quote(out_dir)} --wait 300"
    return {"status": "unavailable",
            "note": "no GOOGLE_VISION_API_KEY, nothing sent to Google: set it (Cloud Vision "
                    "Web Detection), or " + ("" if bridge else "on WSL run `bash setup.sh "
                                             "--lens-chrome`, then ")
                    + f"run `{again}` and solve Google's captcha in the Chrome window"}


def search(image, out_dir, key=None, wait=0):
    """Google reverse image search of ``image``; writes OUT/lens.json and returns it.

    Cloud Vision with a key. Without one, the owner's Chrome only when a person asked for
    it (``wait`` > 0, WSL + .cache/venv_win); otherwise status unavailable at once, with no
    browser, no upload and no file written (an earlier lens.json stays)."""
    key = key if key is not None else api_key()
    bridge = None if key else bridge_python()
    if not key and not (wait > 0 and bridge):
        return unavailable(image, out_dir, bridge)
    os.makedirs(out_dir, exist_ok=True)
    if key:
        result = vision_search(image, key)
    else:
        result = chrome_search(image, out_dir, wait=wait, python=bridge)
    from ..util import file_digest, write_json_atomic
    try:
        result = {**result, "image_sha1": file_digest(image)}  # sites skips other photos'
    except OSError:
        pass
    path = os.path.join(out_dir, "lens.json")
    write_json_atomic(path, result, ensure_ascii=False)
    return {**result, "json": path}
