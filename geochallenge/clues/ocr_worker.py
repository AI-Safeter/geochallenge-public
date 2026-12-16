"""OCR worker: PP-OCRv6 + script heads + plate detector, JSON lines.

Runs inside ``.cache/venv_ocr`` (CPU only). ``ocr.py`` starts it with the venv
interpreter and speaks JSON lines with it. Models live under
``geochallenge/.cache``: nothing is written to ~/.cache, ~/.rapidocr or /tmp.
"""
import json
import os
import pathlib
import re
import sys
import time
import unicodedata

# This worker runs as a plain script in .cache/venv_ocr, so the repo root goes
# on the path for the single GEOCHAL_THREADS helper in util.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
from geochallenge.util import CACHE_ROOT, thread_count  # noqa: E402
from geochallenge.clues.jsonl import respond, setup_protocol  # noqa: E402

MODEL_DIR = os.path.join(CACHE_ROOT, "rapidocr_models")
PLATE_DIR = pathlib.Path(CACHE_ROOT) / "ocr_models" / "open-image-models"

SCRIPT_HEADS = {
    "cyrillic": {"cyrillic"}, "eslav": {"cyrillic"},
    "arabic": {"arabic"}, "devanagari": {"devanagari"}, "th": {"thai"},
    "korean": {"hangul"}, "el": {"greek"},
}
MIN_CHARS = 3
MIN_CONF = 0.6
WATERMARK = ("©", "copyright", "google")

# Zoom pass: small text lines are read again from a 3x upscaled crop around them, so the
# second line of a sign (the other direction, a distance, a town) is not lost. On a
# development photo the full frame read one town of a station board but not the other.
# One zoom setting is unstable (on that board one setting read the missing town, its
# neighbour only a code), so every region is read on a fixed grid: margin x output side x
# resampling.
ZOOM_MAX_HEIGHT = 0.04   # lines shorter than this share of the image height
ZOOM_PADS = (1.0, 2.0)   # grow each box by this many line heights (x2 sideways)
ZOOM_SIDES = (600, 800)  # upscaled crop long side, px (the detector shrinks larger input)
ZOOM_REGIONS = 2
ZOOM_WORD = re.compile(r"[^\W\d_]{4,}")  # a zoom reading must hold a 4+ letter word

_ENGINES = {}


def _cap_onnxruntime():
    """Give every onnxruntime session of this worker the GEOCHAL_THREADS cap.

    rapidocr reads the cap from its config; third-party sessions (the plate
    detector) are created without options, so they get one injected here.
    """
    try:
        import onnxruntime as ort
    except Exception:
        return
    if getattr(ort, "_geochal_thread_cap", None) == thread_count():
        return
    options = ort.SessionOptions()
    options.intra_op_num_threads = thread_count()
    options.inter_op_num_threads = thread_count()
    original = ort.InferenceSession

    def session(*args, **kwargs):
        if len(args) > 1 and args[1] is None:
            args = (args[0], options) + args[2:]
        elif len(args) <= 1 and kwargs.get("sess_options") is None:
            kwargs["sess_options"] = options
        return original(*args, **kwargs)

    ort.InferenceSession = session
    ort._geochal_thread_cap = thread_count()


def _params(**extra):
    params = {"Global.model_root_dir": MODEL_DIR,
              "Global.log_level": "error",
              "EngineConfig.onnxruntime.use_cuda": False,
              "EngineConfig.onnxruntime.intra_op_num_threads": thread_count(),
              "EngineConfig.onnxruntime.inter_op_num_threads": thread_count()}
    params.update({key: value for key, value in extra.items() if value is not None})
    return params


def _engine(lang=None, version=None, model_type=None, det=False):
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import ModelType, OCRVersion
    key = (lang, version, model_type, det)
    if key in _ENGINES:
        return _ENGINES[key]
    extra = {"Det.ocr_version": OCRVersion.PPOCRV6,
             "Det.model_type": ModelType.MEDIUM}
    if not det:
        extra["Det.use_det"] = False
    if lang:
        extra["Rec.lang_type"] = lang
    if version:
        extra["Rec.ocr_version"] = version
    if model_type:
        extra["Rec.model_type"] = model_type
    engine = RapidOCR(params=_params(**extra))
    _ENGINES[key] = engine
    return engine


_PLATE = {}


def _plate_detector():
    if "detector" not in _PLATE:  # load the ONNX session once per worker
        import open_image_models.detection.core.hub as hub
        hub.MODEL_CACHE_DIR = PLATE_DIR
        from open_image_models import LicensePlateDetector
        _PLATE["detector"] = LicensePlateDetector(
            detection_model="yolo-v9-t-640-license-plate-end2end")
    return _PLATE["detector"]


def char_script(char):
    name = unicodedata.name(char, "")
    if not name:
        return "unknown"
    first = name.split(" ")[0]
    if first == "CJK" or "IDEOGRAPH" in name:
        return "han"
    return first.lower()


def text_script(text):
    counts = {}
    for char in text or "":
        if char.isalpha():
            script = char_script(char)
            counts[script] = counts.get(script, 0) + 1
    return max(counts, key=counts.get) if counts else "unknown"


def _fits(head, text):
    script = text_script(text)
    return script in SCRIPT_HEADS.get(head, set())


_LINGUA = {}


def _lang_of(text, conf):
    """lingua language only for a confident multi-word reading."""
    if conf <= 0.8 or len((text or "").split()) < 2:
        return None
    try:
        if "detector" not in _LINGUA:  # building it loads every language model
            from lingua import LanguageDetectorBuilder
            _LINGUA["detector"] = LanguageDetectorBuilder.from_all_languages().build()
        language = _LINGUA["detector"].detect_language_of(text)
        return language.iso_code_639_1.name.lower() if language else None
    except Exception:
        return None


def _colour(crop):
    try:
        import numpy as np
        median = np.median(crop.reshape(-1, crop.shape[-1]), axis=0)
        b, g, r = float(median[0]), float(median[1]), float(median[2])
        if max(b, g, r) < 60:
            return "black"
        if min(b, g, r) > 175:
            return "white"
        if r > 140 and g > 120 and b < 110:
            return "yellow"
        if b > r + 40:
            return "blue"
        if r > g + 40 and r > b + 40:
            return "red"
        return "other"
    except Exception:
        return None


def _plate(image_path):
    try:
        import cv2
        detector = _plate_detector()
        detections = detector.predict(image_path) or []
        image = cv2.imread(image_path)
        boxes = []
        for box in detections:
            coords = getattr(box, "box", None) or getattr(box, "bbox", None)
            if coords is None:
                coords = box if isinstance(box, (list, tuple)) else None
            if not coords or len(coords) < 4:
                continue
            xs = [float(point[0]) for point in coords]
            ys = [float(point[1]) for point in coords]
            x0, y0 = max(int(min(xs)), 0), max(int(min(ys)), 0)
            x1, y1 = int(max(xs)), int(max(ys))
            width, height = max(x1 - x0, 1), max(y1 - y0, 1)
            crop = image[y0:y1, x0:x1] if image is not None else None
            boxes.append({"box": [x0, y0, x1, y1],
                          "aspect_ratio": round(width / height, 2),
                          "dominant_colour": _colour(crop) if crop is not None else None})
        return {"count": len(boxes), "boxes": boxes}
    except Exception as exc:  # plate detection is optional
        return {"count": 0, "boxes": [], "error": f"{type(exc).__name__}: {exc}"}


def zoom_regions(boxes, width, height, max_height=ZOOM_MAX_HEIGHT, pad=ZOOM_PADS[0],
                 limit=ZOOM_REGIONS):
    """Crop regions around small text boxes, overlapping ones merged: [(x0, y0, x1, y1)].

    Regions holding the most small lines come first; at most `limit` are returned.
    """
    regions = []
    for x0, y0, x1, y1 in boxes:
        line = y1 - y0
        if line <= 0 or line > max_height * height:
            continue
        grow = pad * line
        regions.append([max(0, int(x0 - 2 * grow)), max(0, int(y0 - grow)),
                        min(width, int(x1 + 2 * grow)), min(height, int(y1 + grow)), 1])
    merged = True
    while merged:
        merged, out = False, []
        for region in regions:
            for other in out:
                if (region[0] <= other[2] and other[0] <= region[2]
                        and region[1] <= other[3] and other[1] <= region[3]):
                    other[:] = [min(other[0], region[0]), min(other[1], region[1]),
                                max(other[2], region[2]), max(other[3], region[3]),
                                other[4] + region[4]]
                    merged = True
                    break
            else:
                out.append(region)
        regions = out
    regions.sort(key=lambda region: -region[4])
    return [tuple(region[:4]) for region in regions[:limit]]


def _folded(text):
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.lower())
                   if ch.isalnum())


def merge_zoom(items, extra):
    """Add zoom readings that hold a 4+ letter word and are not already known.

    Full-frame readings are never replaced: zoom variants disagree with each other, so
    they are extra lines marked "zoom": True for the reader to weigh.
    """
    known = {_folded(item["text"]) for item in items}
    for new in extra:
        key = _folded(new["text"])
        if key in known or not ZOOM_WORD.search(new["text"]):
            continue
        known.add(key)
        items.append(new)
    return items


def _collect(output, image, offset=(0, 0), scale=1.0, zoom=False):
    """OCR boxes of one engine pass -> items with boxes in original-image pixels."""
    items = []
    if output.boxes is None or image is None:
        return items
    for box, text, score in zip(output.boxes, output.txts or [], output.scores or []):
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        x0, y0 = max(int(min(xs)), 0), max(int(min(ys)), 0)
        x1, y1 = int(max(xs)), int(max(ys))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        reading = {"text": text, "conf": float(score), "head": "v6"}
        script = text_script(text)
        for head, scripts in SCRIPT_HEADS.items():
            if script not in scripts:
                continue
            from rapidocr.utils.typings import LangRec, ModelType, OCRVersion
            try:
                engine = _engine(lang=getattr(LangRec, head.upper(), None),
                                 version=OCRVersion.PPOCRV5,
                                 model_type=ModelType.MOBILE, det=False)
            except Exception:
                continue
            result = engine.text_rec(crop)
            if not result.txts:
                continue
            alt_text, alt_conf = result.txts[0], float(result.scores[0])
            if alt_conf > reading["conf"] and _fits(head, alt_text):
                reading = {"text": alt_text, "conf": alt_conf, "head": head}
        text = (reading["text"] or "").strip()
        lowered = text.lower()
        if len(text) < MIN_CHARS or reading["conf"] < MIN_CONF:
            continue
        if any(marker in lowered for marker in WATERMARK):
            continue
        left, top = offset
        item = {"text": text, "conf": round(reading["conf"], 3),
                "script": text_script(text),
                "language": _lang_of(text, reading["conf"]),
                "head": reading["head"],
                "box": [int(left + x0 / scale), int(top + y0 / scale),
                        int(left + x1 / scale), int(top + y1 / scale)]}
        if zoom:
            item["zoom"] = True
        items.append(item)
    return items


def _read(image_path):
    import cv2
    from rapidocr.utils.typings import ModelType, OCRVersion
    started = time.time()
    v6 = _engine(version=OCRVersion.PPOCRV6, model_type=ModelType.MEDIUM, det=True)
    output = v6(image_path)
    image = cv2.imread(image_path)
    items = _collect(output, image)
    regions = []
    if output.boxes is not None and image is not None:
        height, width = image.shape[:2]
        boxes = [(min(p[0] for p in box), min(p[1] for p in box),
                  max(p[0] for p in box), max(p[1] for p in box)) for box in output.boxes]
        for pad in ZOOM_PADS:
            for x0, y0, x1, y1 in zoom_regions(boxes, width, height, pad=pad):
                regions.append([x0, y0, x1, y1])
                for side in ZOOM_SIDES:
                    scale = side / max(1, x1 - x0, y1 - y0)
                    for interpolation in (cv2.INTER_CUBIC, cv2.INTER_LANCZOS4):
                        crop = cv2.resize(image[y0:y1, x0:x1], None, fx=scale, fy=scale,
                                          interpolation=interpolation)
                        merge_zoom(items, _collect(v6(crop), crop, offset=(x0, y0),
                                                   scale=scale, zoom=True))
    items.sort(key=lambda item: -item["conf"])
    plate = _plate(image_path)
    return {"image": image_path, "engine": "PP-OCRv6/PP-OCRv5 script heads",
            "items": items, "lines": [item["text"] for item in items],
            "joined": " ".join(item["text"] for item in items),
            "zoom_regions": [list(region) for region in regions],
            "plate": plate, "seconds": round(time.time() - started, 2)}


def main():
    setup_protocol()
    _cap_onnxruntime()
    respond({"ready": True})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            results = [_read(path) for path in request.get("images") or []]
            reply = {"results": results}
        except Exception as exc:  # worker boundary: report, keep serving
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        respond(reply)


if __name__ == "__main__":
    main()
