"""What a seeing brain is shown: the photo on every call, crops and `look` files once.

Every attached image is rebuilt here from its pixels: turned upright (EXIF
Orientation), downscaled to at most VIEW_MAX_SIDE on a side and saved as a fresh
JPEG, so no EXIF/GPS, comment, XMP or ICC block reaches the model provider. Only
these copies (under OUT) are attached, never the original files. What the brain
sees proposes hypotheses and tool inputs; it never confirms anything.
"""
import os

from ..util import exif_of
from ..visual import IMAGE_EXTENSIONS

VIEW_MAX_SIDE = 1600
VIEW_NAME = "brain_view.jpg"
LOOK_DIR = "brain_look"
PHOTOS_DIR = "photos"
LOOK_MAX = 3
FOLDER_LIST_MAX = 12

VISION_OPENING = ("You are the reasoning brain of a geolocation agent. You SEE the attached "
                  "photo (the query, upright, metadata removed); the tools measure, search "
                  "and check.")

SEEING_RULES = """SEEING RULES (the photo is attached to every step)
- What you see proposes hypotheses and tool inputs: read a sign and pass each town to corridor (its own --clue) or a name to geocode-name; script, language or a licence plate to clues-to-countries; a mountain skyline to terrain-locate; a house number, shop or street name to geocode-name or osm; architecture, vegetation, road markings and sun/shadows suggest regions.
- Visual impressions never confirm, and comparing photos by eye is a lead, never evidence: CONFIRMED still needs one of the records of rule 5. Coordinates only from tool results, never from what you recognise.
- To look closer: crop IMAGE --box x0,y0,x1,y1 --output OUT/crop1.jpg (box in photo pixels) attaches the crop to your next step; look PATH [PATH PATH] attaches up to 3 images under OUT (reference photos a tool downloaded, overlays) to your next step and costs one step; look OUT/sites (a folder) lists the images in it.
- Your visual inventory (when shown) is your first look, made before any tool ran; its facts already went to clues-to-countries, plate and geocode-name. No single slot decides: written text and its language first, then driving side and plates, then street furniture, then scenery. Check ris/lens/wise names and the country hints against it before adopting them: a title that contradicts the script, language or driving side you see names a look-alike."""

LOOK_CATALOG = ("- [free] look PATH [PATH PATH]  # attach up to 3 images (files under OUT, e.g. "
                "reference photos sites/corridor downloaded) to your next step, to compare by "
                "eye; costs one step; a lead, never evidence. A folder (look OUT/sites) lists "
                "its images")


def vision_rules(rules):
    """The house rules for a seeing brain: ``rules`` with its opening line swapped and the
    seeing rules appended, so a change to the house rules reaches both modes."""
    _opening, rest = rules.split("\n", 1)
    return VISION_OPENING + "\n" + rest + "\n\n" + SEEING_RULES


def clean_copy(source, target, max_side=VIEW_MAX_SIDE):
    """Write the pixels of ``source`` to ``target`` as a fresh JPEG: upright, at most
    ``max_side`` on a side, no metadata. Returns {"path", "size", "source_size"}, the
    last the upright size of the source (the frame of crop boxes and OCR boxes)."""
    from PIL import Image, ImageOps
    with Image.open(source) as picture:
        exif_of(picture)  # a damaged block is out of the way of the next line
        upright = ImageOps.exif_transpose(picture)
        source_size = list(upright.size)
        pixels = upright.convert("RGB")
        pixels.thumbnail((max_side, max_side))
        # rebuilt from raw pixels: convert() keeps .info, and Pillow writes its comment/ICC
        clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    partial = f"{target}.{os.getpid()}.part"
    try:
        clean.save(partial, "JPEG", quality=90)
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return {"path": os.path.abspath(target), "size": list(clean.size),
            "source_size": source_size}


def _inside(real, root):
    try:
        return os.path.commonpath([real, root]) == root
    except ValueError:
        return False


def folder_images(folder, out, limit=FOLDER_LIST_MAX):
    """Up to ``limit`` image files under ``folder`` as OUT/... paths (the brain's own
    crops and looked-at copies left out), for a `look` that named a folder."""
    root, found = os.path.realpath(out), []
    for current, folders, files in os.walk(folder):
        folders[:] = sorted(name for name in folders if name != LOOK_DIR)
        for name in sorted(files):
            if name.lower().endswith(IMAGE_EXTENSIONS) and name != VIEW_NAME:
                found.append("OUT/" + os.path.relpath(os.path.join(current, name), root))
                if len(found) >= limit:
                    return found
    return found


def showable(path, image, out):
    """(real path, None) when ``path`` may be shown to the brain, else (None, why not).

    Only the query photo itself and regular image files under OUT (symlinks resolved)
    qualify: nothing else on the machine is sent to the model provider.
    """
    if not isinstance(path, str) or not path.strip():
        return None, "empty path"
    real, root = os.path.realpath(path), os.path.realpath(out)
    inside = _inside(real, root)
    if real != os.path.realpath(image) and not inside:
        return None, "only the query photo and files under OUT can be shown"
    if inside and os.path.isdir(real):
        images = folder_images(real, out)
        return None, ("a folder; name image files, e.g. " + ", ".join(images) if images
                      else "a folder without images")
    if not os.path.isfile(real):
        return None, "no such file"
    try:
        from PIL import Image
        with Image.open(real) as picture:
            if not picture.format:
                return None, "not an image"
    except Exception:
        return None, "not an image"
    return real, None


class BrainViews:
    """The images of one seeing run.

    The photo (OUT/brain_view.jpg) goes with every brain call; a crop or a `look`
    file goes with the next call only (``sent`` clears them once a reply parsed).
    A crop of a file that may not be shown is never shown, by `look` either, nor is
    a crop of such a crop (``refused``). ``others``: more photos of the same place; they go
    along until the first reply, then lie in OUT/photos for a `look`.
    """

    def __init__(self, image, out, others=()):
        self.image, self.out, self.others = image, out, list(others)
        self.pending = []
        for number, path in enumerate([image, *self.others], 1):
            name = f"{PHOTOS_DIR}/{number}.jpg" if number > 1 else VIEW_NAME
            try:
                copy = clean_copy(path, os.path.join(out, name))
            except Exception as exc:  # before any tool or brain call: no half-seeing run
                hint = ("pip install Pillow" if isinstance(exc, ImportError) else
                        "it is cut off, copy it once more" if "truncated" in str(exc) else
                        "only `agent --text-only` runs without")
                raise RuntimeError(f"cannot show {path} to the model ({type(exc).__name__}: "
                                   f"{exc}); {hint}") from exc
            if number == 1:
                self.view = copy
            else:
                self.pending.append({**copy, "source": f"OUT/{name}",
                                     "why": "another photo of the same place:"})
        self.count = 0
        self.refused = set()  # real paths of crops made from files that may not be shown

    def attachments(self):
        return [self.view["path"]] + [item["path"] for item in self.pending]

    def names(self):
        return [os.path.relpath(path, self.out) for path in self.attachments()]

    def sent(self):
        """A reply came back and parsed: the crops and looked-at files were shown once."""
        names = self.names()
        self.pending = []
        return names

    def add(self, source, why):
        """Queue a clean copy of ``source`` for the next call: (item, None) or (None, why not)."""
        real, problem = showable(source, self.image, self.out)
        if problem:
            return None, problem
        if real in self.refused:
            return None, "a crop of a file that may not be shown"
        self.count += 1
        target = os.path.join(self.out, LOOK_DIR, f"{self.count:02d}_{why}.jpg")
        try:
            item = clean_copy(real, target)
        except Exception as exc:  # decompression bomb, truncated file...
            return None, f"cannot read it as an image ({type(exc).__name__})"
        item.update(source=source, why=why)
        self.pending.append(item)
        return item, None

    def look(self, tokens):
        """The `look PATH [PATH PATH]` pseudo-command: its result for the brain."""
        paths = tokens[1:]
        if not paths or len(paths) > LOOK_MAX:
            return {"error": f"look takes 1 to {LOOK_MAX} image paths (files under OUT or "
                             f"the query photo); got {len(paths)}"}
        attached, rejected = [], []
        for path in paths:
            item, problem = self.add(path, "look")
            if item:
                attached.append(path)
            else:
                rejected.append({"path": path, "why": problem})
        out = {"attached_next_step": attached, "rejected": rejected,
               "note": "what you see is a lead, never evidence"}
        if not attached:
            out["error"] = "nothing to show: " + "; ".join(
                f"{item['path']}: {item['why']}" for item in rejected)
        return out

    def crop(self, source, result):
        """Queue the output of a `crop` run for the next call; None, or why it is not shown."""
        output = result.get("output") if isinstance(result, dict) else None
        if not isinstance(output, str) or result.get("error"):
            return "the crop failed"
        real, problem = showable(source, self.image, self.out)
        if real in self.refused:
            problem = "a crop of a file that may not be shown"
        if problem:
            self.refused.add(os.path.realpath(output))  # nor later, through `look`
            return f"crop source {source}: {problem}"
        self.refused.discard(os.path.realpath(output))  # overwritten by an allowed crop
        _item, problem = self.add(output, "crop")
        return f"crop output {output}: {problem}" if problem else None

    def prompt_lines(self):
        width, height = self.view["size"]
        photo_w, photo_h = self.view["source_size"]
        lines = ["ATTACHED IMAGES (in this order):",
                 f"1. the query photo, upright, shown at {width}x{height}; the photo is "
                 f"{photo_w}x{photo_h} pixels, the frame of crop --box and ocr boxes "
                 f"(x{photo_w / width:.2f} the shown size)"]
        for index, item in enumerate(self.pending, 2):
            lines.append(f"{index}. {item['why']} {item['source']} (shown at "
                         f"{item['size'][0]}x{item['size'][1]}; once, this step only)")
        return lines

    def trace_entry(self):
        return {"phase": "vision", "vision": True, "attached": VIEW_NAME,
                "size": self.view["size"], "photo_size": self.view["source_size"],
                "note": "attached to every brain call; pixels only, no EXIF/GPS, comment, "
                        "XMP or ICC"}
