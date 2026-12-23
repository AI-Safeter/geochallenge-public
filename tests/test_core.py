import base64
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import unittest
import warnings
from datetime import datetime
from unittest import mock

from PIL import Image, PngImagePlugin, features

from agent_helpers import text_for_numbers
from geochallenge import cli, util
from geochallenge.solar import shadow_search, solar_position
from geochallenge.util import (CACHE_ROOT, DATA_ROOT, PROJECT_ROOT, cache_dir, haversine_km,
                               thread_count, thread_env)

THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ROOT_ATTRS = ("PROJECT_ROOT", "CACHE_ROOT", "DATA_ROOT", "ROOT")
# a module that defines a root, or imports one at module level
ROOT_RE = re.compile(r"^(PROJECT_ROOT|CACHE_ROOT|DATA_ROOT|ROOT)\s*="
                     r"|^from \S+ import .*\b(PROJECT_ROOT|CACHE_ROOT|DATA_ROOT)\b", re.M)
# a dirname chain is a root computation
DIRNAME_CHAIN = re.compile(r"dirname\(\s*(?:os\.path\.)?dirname\(")
# the model workers run as scripts in their own venvs: they must find the repo to put it
# on sys.path before they can import util
ROOT_BOOTSTRAPS = ["geochallenge.clues.country_worker", "geochallenge.clues.deepmatch_worker",
                   "geochallenge.clues.ocr_worker", "geochallenge.util"]


class TestCore(unittest.TestCase):
    def test_haversine_amsterdam_utrecht(self):
        # Amsterdam -> Utrecht is about 35 km
        distance = haversine_km(52.3676, 4.9041, 52.0907, 5.1214)
        self.assertAlmostEqual(distance, 35, delta=3)

    def test_solar_noon_amsterdam(self):
        # 2024-06-21, close to solar noon (~11:40 UTC), sun in the south
        elevation, azimuth = solar_position(datetime(2024, 6, 21, 11, 40), 52.37, 4.9)
        self.assertAlmostEqual(elevation, 61.0, delta=2.5)
        self.assertAlmostEqual(azimuth, 180, delta=8)

    def test_morning_east_afternoon_west(self):
        _, morning_az = solar_position(datetime(2024, 6, 21, 6, 0), 52.37, 4.9)
        _, evening_az = solar_position(datetime(2024, 6, 21, 18, 0), 52.37, 4.9)
        self.assertLess(morning_az, 180)
        self.assertGreater(evening_az, 180)

    def test_shadow_search_matches_near_netherlands(self):
        # At 14:00 CEST (12:00 UTC) in June the sun is ~61 deg high in NL,
        # so a shadow ratio of ~0.55 and a shadow pointing north should fit.
        result = shadow_search("2024-06-21", "14:00", 2, shadow_bearing=0, length_ratio=0.554)
        self.assertGreater(result["n_matches"], 0)
        self.assertTrue(result["latitude_bands"])
        self.assertIn("map", result)


class TestCacheRoots(unittest.TestCase):
    """Part A: no module may compute a root outside the project folder."""

    def _sources(self):
        base = os.path.join(PROJECT_ROOT, "geochallenge")
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in sorted(filenames):
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, PROJECT_ROOT)[:-3].replace(os.sep, ".")
                with open(path, encoding="utf-8") as handle:
                    yield rel, handle.read()

    def test_every_root_stays_in_the_project(self):
        modules = [name for name, source in self._sources() if ROOT_RE.search(source)]
        self.assertIn("geochallenge.util", modules)
        self.assertGreaterEqual(len(modules), 8)
        for name in modules:
            module = importlib.import_module(name)
            for attr in ROOT_ATTRS:
                if not hasattr(module, attr):
                    continue
                value = getattr(module, attr)
                self.assertIn(value, (PROJECT_ROOT, CACHE_ROOT, DATA_ROOT),
                              f"{name}.{attr} resolves to {value}")

    def test_only_util_computes_the_root(self):
        computing = sorted(name for name, source in self._sources()
                           if DIRNAME_CHAIN.search(source))
        self.assertEqual(computing, ROOT_BOOTSTRAPS)
        self.assertEqual(DATA_ROOT, os.path.join(PROJECT_ROOT, "data"))

    def test_cache_dir_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "x")
            with mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": root}):
                path = cache_dir("t")
            self.assertEqual(path, os.path.join(root, "t"))
            self.assertTrue(os.path.isdir(path))
        self.assertEqual(CACHE_ROOT, os.path.join(PROJECT_ROOT, ".cache"))

    def test_crestline_cache_is_repo_local(self):
        # crestline used to join "geochallenge" onto util.PROJECT_ROOT, which
        # only worked while that root pointed one level too high.
        from geochallenge.providers import crestline
        cache = os.path.join(PROJECT_ROOT, ".cache") + os.sep
        for path in (crestline.MAPS, crestline.XDG, crestline.HF):
            self.assertTrue(path.startswith(cache), path)


class TestSmallInstallation(unittest.TestCase):
    """After the quick start alone there is no matcher, no country model and no terrain engine."""

    def told(self, *words, **environment):
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.object(util, "CACHE_ROOT", empty), \
                mock.patch.dict(os.environ, environment), \
                contextlib.redirect_stdout(printed):
            status = cli.main(list(words))
        return status, json.loads(printed.getvalue()).get("error", "")

    def test_a_command_says_what_it_lacks_before_it_does_anything(self):
        for words, setup in (
                (["scan", "a.jpg", "--cell", "48,11"], "`bash setup.sh`"),
                (["solve", "a.jpg", "--near", "48,11", "--out", "o"], "`bash setup.sh`"),
                (["photospheres", "a.jpg", "--lat", "48", "--lon", "11", "--out", "o"],
                 "`bash setup.sh`"),
                (["country", "a.jpg"], "`bash setup.sh --all`"),
                (["ocr", "a.jpg"], "`bash setup.sh --all`"),
                (["terrain-locate", "a.jpg", "--bbox", "46,8,46.1,8.1"], "`bash setup.sh --all`")):
            with self.subTest(words[0]):
                status, error = self.told(*words)
                self.assertEqual(status, 1)
                self.assertIn(f"{words[0]} needs", error)
                self.assertIn(setup, error)

    def test_it_is_told_which_python_has_it(self):
        """After setup.sh the environment of the quick start is still the active one."""
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(util, "PROJECT_ROOT", folder):
            os.mkdir(os.path.join(folder, ".git"))
            for name in ("env.sh", "venv/bin/python"):
                path = os.path.join(folder, ".cache", *name.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "w").close()
            with mock.patch.dict(sys.modules, {"playwright": None}):
                status, error = self.told("ris", "a.jpg")
        self.assertEqual(status, 1)
        self.assertIn(f"source {folder}/.cache/env.sh", error)
        self.assertNotIn("setup.sh", error)

    def test_an_installed_plugin_is_no_place_for_it(self):  # its next update replaces the folder
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(util, "PROJECT_ROOT", folder):
            plugin = self.told("vpr", "a.jpg", "b.jpg")[1]
            os.mkdir(os.path.join(folder, ".git"))
            clone = self.told("vpr", "a.jpg", "b.jpg")[1]
        self.assertIn("in a clone of https://github.com/", plugin)
        self.assertNotIn(folder, plugin)
        self.assertIn(f"in {folder} ", clone)

    def test_a_library_that_is_missing_is_named_with_the_way_to_get_it(self):
        def search(args):
            import playwright.sync_api  # noqa: F401
        with mock.patch.dict(sys.modules, {"playwright": None, "playwright.sync_api": None}), \
                mock.patch.object(cli, "cmd_ris", search):
            status, error = self.told("ris", "a.jpg")
        self.assertEqual(status, 1)
        self.assertIn("playwright", error)
        self.assertIn("`bash setup.sh`", error)

    def test_a_small_library_is_no_reason_for_the_large_installation(self):
        with mock.patch.dict(sys.modules, {"PIL": None}):
            status, error = self.told("crop", "a.jpg", "--box", "0,0,9,9", "--output", "b.png")
        self.assertEqual(status, 1)
        self.assertIn("pip install Pillow numpy pi-heif", error)
        self.assertNotIn("setup.sh", error)

    def test_what_works_without_the_matcher_is_let_through(self):
        for words in (["match", "a.jpg", "no.jpg"],
                      ["solve", "a.jpg", "--cities", "no.json", "--out", "o"]):
            with mock.patch("importlib.util.find_spec", return_value=object()):  # OpenCV is there
                error = self.told(*words)[1]
                self.assertIn(words[-1] if words[0] == "match" else "no.json", error)
                self.assertNotIn("needs", error)
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIn("match needs", self.told("match", "a.jpg", "no.jpg")[1])

    def test_a_library_got_another_way_is_enough(self):  # pip install playwright, no setup.sh
        with mock.patch.object(cli, "cmd_ris", return_value=({"rows": []}, None)):
            self.assertEqual(self.told("ris", "a.jpg"), (0, ""))

    def test_the_others_work(self):
        self.assertEqual(self.told("plate", "AB123CD"), (0, ""))
        with mock.patch("geochallenge.providers.photospheres.find", return_value=([], 0)):
            self.assertNotIn("needs", self.told("photospheres", "--lat", "48", "--lon", "11")[1])

    def test_a_matcher_that_builds_itself_on_first_use_is_let_through(self):
        self.assertNotIn("needs", self.told("vpr", "a.jpg", "b.jpg", GEOCHAL_AUTO_INSTALL="1")[1])


class TestExitCode(unittest.TestCase):
    """A script, or a program behind `geochal mcp`, sees nothing else of a failure."""

    def status(self, answer):
        with mock.patch.object(cli, "cmd_pano", return_value=(answer, None)), \
                contextlib.redirect_stdout(io.StringIO()):
            return cli.main(["pano", "--lat", "48", "--lon", "11"])

    def test_an_answer_that_is_an_error_is_a_failure(self):
        for answer in ({"error": "no network"}, {"status": "error", "note": "service down"},
                       {"verdict": "NONE", "error": "no town matches"},
                       {"verdict": "NONE", "thought": "LLM failed at the first look: x"}):
            self.assertEqual(self.status(answer), 1, answer)

    def test_an_answer_is_none(self):
        for answer in ({"found": False}, {"error": None, "rows": []}, [{"error": "one row"}],
                       {"verdict": "NONE"}, {"verdict": "LEAD", "partial": True,
                                             "error": "the matcher failed on 2 references"}):
            self.assertEqual(self.status(answer), 0, answer)


class TestPictureTooLarge(unittest.TestCase):
    def told(self, side):
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as said, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            path = os.path.join(folder, "large.png")
            Image.new("1", (side, 9000)).save(path)
            return cli.main(["exif", path]), printed.getvalue(), [str(line.message) for line in said]

    def test_it_is_told_in_plain_words(self):
        status, text, _said = self.told(20000)
        self.assertEqual(status, 1)
        self.assertRegex(text, "Image size .180000000 pixels.*: save a smaller copy")
        self.assertNotIn("attack", text)

    def test_a_large_one_that_is_read_raises_no_alarm(self):  # a 108-megapixel phone
        status, _text, said = self.told(12000)
        self.assertEqual((status, said), (0, []))


# 64 x 32, red on the left and blue on the right, taken at 48.1 N 11.6 E
PHONE_PICTURE = base64.b64decode(
    "AAAAHGZ0eXBoZWljAAAAAG1pZjFoZWljbWlhZgAAAb5tZXRhAAAAAAAAACFoZGxyAAAAAAAAAABwaWN0AAAAAAAA"
    "AAAAAAAAAAAAADRpbG9jAAAAAERAAAIAAQAAAAAB4gABAAAAAAAAACQAAgAAAAACBgABAAAAAAAAAJYAAAA4aWlu"
    "ZgAAAAAAAgAAABVpbmZlAgAAAAABAABodmMxAAAAABVpbmZlAgAAAQACAABFeGlmAAAAAA5waXRtAAAAAAABAAAA"
    "/WlwcnAAAADdaXBjbwAAAHZodmNDAQNwAAAAkAAAAAAAHvAA/P34+AAADwNgAAEAGEABDAH//wNwAAADAJAAAAMA"
    "AAMAHroCQGEAAQAqQgEBA3AAAAMAkAAAAwAAAwAeoCCBBZbq5Ka5uAhoMCAAAAMDIAAAAwAhYgABAAZEAcFzwIkA"
    "AAATY29scm5jbHgAAQANAAaAAAAAFGlzcGUAAAAAAAAAQAAAAEAAAAAoY2xhcAAAAEAAAAABAAAAIAAAAAEAAAAA"
    "AAAAAv///+AAAAACAAAAEHBpeGkAAAAAAwgICAAAABhpcG1hAAAAAAAAAAEAAQWBAgMFhAAAABppcmVmAAAAAAAA"
    "AA5jZHNjAAIAAQABAAAAwm1kYXQAAAAgKAGvC2D15YOv//Qcd/HGIPFxZV/9zJA+jH//RfCJ9OAAAAAGRXhpZgAA"
    "TU0AKgAAAAgAAgESAAMAAAABAAYAAIglAAQAAAABAAAAJgAAAAAABAABAAIAAAACTgAAAAACAAUAAAADAAAAXAAD"
    "AAIAAAACRQAAAAAEAAUAAAADAAAAdAAAAAAAAAAwAAAAAQAAAAYAAAABAAAAAAAAAAEAAAALAAAAAQAAACQAAAAB"
    "AAAAAAAAAAE=")


class TestHeic(unittest.TestCase):
    """An iPhone's pictures, which Pillow cannot read."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.photo = folder.name, os.path.join(folder.name, "my phone.heic")
        with open(self.photo, "wb") as handle:
            handle.write(PHONE_PICTURE)
        cache = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": os.path.join(self.folder, "c")})
        cache.start()
        self.addCleanup(cache.stop)

    def run_it(self, *words):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            status = cli.main(list(words))
        return status, json.loads(printed.getvalue())

    @unittest.skipUnless(importlib.util.find_spec("pi_heif"), "needs pi-heif")
    def test_it_becomes_a_jpeg_with_its_position(self):
        copy = util.readable(self.photo)
        self.assertEqual(os.path.basename(copy), "my phone.jpg")
        with Image.open(copy) as picture:
            self.assertEqual((picture.format, picture.size), ("JPEG", (64, 32)))
            left, right = (picture.getpixel((x, 16)) for x in (8, 56))
        self.assertTrue(left[0] > 200 > 60 > left[2] and right[2] > 200 > 60 > right[0])
        self.assertEqual(os.listdir(os.path.dirname(copy)), ["my phone.jpg"])  # nothing half made
        with mock.patch.object(Image, "open", side_effect=AssertionError("read again")):
            self.assertEqual(util.readable(self.photo), copy)

    @unittest.skipUnless(importlib.util.find_spec("pi_heif"), "needs pi-heif")
    def test_every_command_takes_it(self):
        status, told = self.run_it("exif", self.photo)
        self.assertEqual(status, 0, told)
        self.assertEqual([round(told["gps"][key], 3) for key in ("lat", "lon")], [48.1, 11.6])
        with mock.patch.object(cli, "cmd_agent", side_effect=ValueError("asked")) as asked:
            self.run_it("locate", self.photo, self.photo, "--quick")
        args = asked.call_args.args[0]
        self.assertEqual([os.path.basename(path) for path in (args.image, *args.others)],
                         ["my phone.jpg"] * 2)
        self.assertTrue(os.path.basename(args.out).startswith("my phone-"))
        plain = os.path.join(self.folder, "a.jpg")
        Image.new("RGB", (8, 8)).save(plain)
        for words, field in ((["verify", plain, self.photo], "reference"),
                             (["match", plain, self.photo], "images"),
                             (["refsheet", plain, self.photo, "--out", "o.jpg"], "refs"),
                             (["session", "start", self.photo, "--out", "o"], "target"),
                             (["session", "run", "o", "--", "exif", self.photo], "rest")):
            with mock.patch.object(cli, f"cmd_{words[0]}", side_effect=ValueError) as asked, \
                    mock.patch.object(cli, "_check_engine"):  # also without the matcher
                self.run_it(*words)
            self.assertIn("my phone.jpg", str(getattr(asked.call_args.args[0], field)), words)

    def test_without_the_library_it_is_told_what_to_do(self):
        with mock.patch.dict(sys.modules, {"pi_heif": None}):
            status, told = self.run_it("exif", self.photo)
        self.assertEqual(status, 1)
        self.assertRegex(told["error"], "my phone.heic.* HEIC .*pip install pi-heif.*JPEG")

    def test_half_a_picture_is_refused(self):  # its decoder would paint the rest green
        with open(self.photo, "wb") as handle:
            handle.write(PHONE_PICTURE[:-20])
        status, told = self.run_it("exif", self.photo)
        self.assertEqual(status, 1)
        self.assertRegex(told["error"], "my phone.heic is cut off")

    def test_the_preview_in_a_photo_replaces_no_file(self):
        for name in (b"a", b"b"):
            photo = os.path.join(self.folder, f"{name.decode()}.jpg")
            Image.new("RGB", (8, 8)).save(photo)
            with open(photo, "ab") as handle:
                handle.write(b"\xff\xd8\xff preview of " + name + b"\xff\xd9")
            status, told = self.run_it("exif", photo, "--out", self.folder)
            self.assertEqual((status, told["size"]), (0, [8, 8]))  # the facts are told each time
            self.assertEqual("preview" in told, name == b"a", told)
            self.assertEqual("preview.jpg" in told.get("preview_error", ""), name == b"b", told)
            with open(os.path.join(self.folder, "preview.jpg"), "rb") as handle:
                self.assertIn(b"preview of a", handle.read())

    @unittest.skipUnless(importlib.util.find_spec("pi_heif"), "needs pi-heif")
    def test_a_damaged_exif_block_costs_only_itself(self):
        with open(self.photo, "wb") as handle:
            handle.write(PHONE_PICTURE.replace(b"MM\0*", b"XX\0*"))
        with contextlib.redirect_stderr(io.StringIO()) as noted:
            status, told = self.run_it("exif", self.photo)
        self.assertEqual((status, told.get("size"), told.get("gps")), (0, [64, 32], None), told)
        self.assertIn("my phone.heic: its EXIF block cannot be kept", noted.getvalue())

    @unittest.skipUnless(importlib.util.find_spec("pi_heif"), "needs pi-heif")
    def test_a_file_to_write_is_not_read(self):
        out = os.path.join(self.folder, "out.heic")  # an earlier file of that name
        shutil.copy(self.photo, out)
        status, told = self.run_it("crop", self.photo, "--box", "0,0,9,9", "--output", out)
        self.assertEqual((status, list(told)), (1, ["error"]))

    @unittest.skipUnless(features.check("avif"), "this Pillow reads no AVIF")
    def test_an_avif_picture_with_the_general_brand_is_pillows(self):
        path = os.path.join(self.folder, "a.avif")
        Image.new("RGB", (64, 48)).save(path)
        with open(path, "r+b") as handle:
            handle.seek(8)
            handle.write(b"mif1")
        self.assertEqual(util.readable(path), path)

    def test_everything_else_stays_as_it_is(self):
        text = os.path.join(self.folder, "a.txt")
        with open(text, "w") as handle:
            handle.write("ftyp")
        pipe = os.path.join(self.folder, "pipe")
        os.mkfifo(pipe)  # opening it would wait for a writer
        for path in (text, pipe, self.folder, os.path.join(self.folder, "no.heic"), "", "a\0b"):
            self.assertEqual(util.readable(path), path)


class TestOldestPython(unittest.TestCase):
    """The package promises Python 3.10. There an f-string ends at the next quote of its own kind,
    also inside its braces, and the braces hold no backslash; from 3.12 on nobody notices."""

    @staticmethod
    def newer(text):
        """The lines where a string inside an f-string needs Python 3.12."""
        inside, lines = [], []
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            kind = tokenize.tok_name[token.type]
            if kind in ("STRING", "FSTRING_START"):
                quote = re.search("'''|\"\"\"|'|\"", token.string)[0]
                if quote in inside or inside and "\\" in token.string:
                    lines.append(token.start[0])
            if kind == "FSTRING_START":
                inside.append(quote)
            elif kind == "FSTRING_END":
                inside.pop()
        return lines

    @unittest.skipIf(sys.version_info < (3, 12), "this Python itself refuses such a file")
    def test_no_f_string_needs_a_newer_one(self):
        self.assertEqual(self.newer("""x = f"{a["b"]}"\ny = f'{"\\n".join(c)}'\n"""), [1, 2])
        self.assertEqual(self.newer("""x = f"{a['b']}"\ny = f'''{a['b']}'''\n"""), [])
        for root, _folders, names in os.walk(os.path.join(PROJECT_ROOT, "geochallenge")):
            for name in names:
                if name.endswith(".py"):
                    with open(os.path.join(root, name), encoding="utf-8") as handle:
                        self.assertEqual(self.newer(handle.read()), [], os.path.join(root, name))


class TestThreadCap(unittest.TestCase):
    """Part B: GEOCHAL_THREADS (default 4) is read in one helper."""

    def test_thread_count_default_and_override(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("GEOCHAL_THREADS", None)
            self.assertEqual(thread_count(), 4)
            os.environ["GEOCHAL_THREADS"] = "2"
            self.assertEqual(thread_count(), 2)
            os.environ["GEOCHAL_THREADS"] = "nonsense"
            self.assertEqual(thread_count(), 4)
        self.assertEqual(thread_env()["OMP_NUM_THREADS"], "4")

    def test_thread_env_honours_override(self):
        with mock.patch.dict(os.environ, {"GEOCHAL_THREADS": "2"}):
            env = thread_env()
        for key in THREAD_KEYS:
            self.assertEqual(env[key], "2")

    def test_rapidocr_params_carry_the_cap(self):
        from geochallenge.clues import ocr_worker
        with mock.patch.dict(os.environ, {"GEOCHAL_THREADS": "3"}):
            params = ocr_worker._params()
        self.assertEqual(params["EngineConfig.onnxruntime.intra_op_num_threads"], 3)
        self.assertEqual(params["EngineConfig.onnxruntime.inter_op_num_threads"], 3)

    def test_other_onnxruntime_sessions_get_the_cap(self):
        import types
        from geochallenge.clues import ocr_worker
        seen = []

        class SessionOptions:
            pass

        def inference_session(path, sess_options=None, providers=None):
            seen.append(sess_options)
            return "session"

        stub = types.ModuleType("onnxruntime")
        stub.SessionOptions = SessionOptions
        stub.InferenceSession = inference_session
        with mock.patch.dict(sys.modules, {"onnxruntime": stub}):
            ocr_worker._cap_onnxruntime()
            self.assertEqual(stub._geochal_thread_cap, thread_count())
            stub.InferenceSession("m.onnx")              # no options at all
            stub.InferenceSession("m.onnx", None)         # options left empty
            stub.InferenceSession("m.onnx", sess_options=None)
            own = SessionOptions()                       # rapidocr's own options
            stub.InferenceSession("m.onnx", sess_options=own)
        for options in seen[:3]:
            self.assertIsNotNone(options)
            self.assertEqual(options.intra_op_num_threads, thread_count())
            self.assertEqual(options.inter_op_num_threads, thread_count())
        self.assertIs(seen[3], own)

    def test_worker_envs_carry_thread_cap(self):
        from geochallenge.clues import country, deepmatch, ocr
        from geochallenge.providers import crestline
        launchers = (deepmatch.worker_env, country.worker_env, ocr.worker_env,
                     crestline._env)
        with mock.patch.dict(os.environ):
            os.environ.pop("GEOCHAL_THREADS", None)
            for build in launchers:
                env = build()
                for key in THREAD_KEYS:
                    self.assertEqual(env[key], "4",
                                     f"{build.__qualname__} lacks {key}")
            os.environ["GEOCHAL_THREADS"] = "2"
            for build in launchers:
                self.assertEqual(build()["OMP_NUM_THREADS"], "2",
                                 f"{build.__qualname__} ignores the override")


class TestWorkerStdout(unittest.TestCase):
    """Part C: the JSON-lines stream carries replies, never library prints."""

    DRIVERS = {
        "reply": (
            "import importlib.util, json, sys\n"
            "spec = importlib.util.spec_from_file_location('worker_under_test',"
            " sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "mod.setup_protocol()\n"
            "def handle(request):\n"
            "    print('Downloading: \"http://cmp.felk.cvut.cz/loftr_outdoor.ckpt\"')\n"
            "    return {'ok': True, 'echo': request}\n"
            "request = json.loads(sys.stdin.readline())\n"
            "mod.respond(handle(request))\n"),
        "main": (
            "import importlib.util, json, sys\n"
            "spec = importlib.util.spec_from_file_location('worker_under_test',"
            " sys.argv[1])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "STRAY = 'Downloading: \"http://cmp.felk.cvut.cz/loftr_outdoor.ckpt\"'\n"
            "if sys.argv[2] == 'country':\n"
            "    mod._load = lambda: (None, None)\n"
            "    def handle(request, model, processor):\n"
            "        print(STRAY)\n"
            "        return {'echo': request.get('images')}\n"
            "    mod.handle = handle\n"
            "else:\n"
            "    def read(path):\n"
            "        print(STRAY)\n"
            "        return {'image': path, 'items': []}\n"
            "    mod._read = read\n"
            "mod.main()\n"),
    }

    def _run(self, worker, driver, request, arg="reply"):
        path = os.path.join(PROJECT_ROOT, "geochallenge", "clues", worker)
        proc = subprocess.run([sys.executable, "-c", self.DRIVERS[driver], path, arg],
                              input=request, capture_output=True, text=True,
                              timeout=180, cwd=PROJECT_ROOT)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc

    def _assert_json_only(self, proc, expected):
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, f"no reply on stdout; stderr={proc.stderr[:400]}")
        replies = [json.loads(line) for line in lines]
        for line in lines:
            self.assertNotIn("Downloading", line)
        self.assertIn("Downloading", proc.stderr)
        self.assertEqual(replies[-1], expected)

    def test_reply_survives_stray_print(self):
        for worker in ("deepmatch_worker.py", "country_worker.py",
                       "ocr_worker.py"):
            with self.subTest(worker=worker):
                proc = self._run(worker, "reply", '{"op": "load"}\n')
                self._assert_json_only(
                    proc, {"ok": True, "echo": {"op": "load"}})

    def test_main_loop_stray_print_stays_off_stdout(self):
        cases = (("country_worker.py", "country", {"echo": ["a.png"]}),
                 ("ocr_worker.py", "ocr", {"results": [{"image": "a.png",
                                                        "items": []}]}))
        for worker, arg, expected in cases:
            with self.subTest(worker=worker):
                proc = self._run(worker, "main", '{"images": ["a.png"]}\n', arg)
                self._assert_json_only(proc, expected)
                ready = json.loads(proc.stdout.splitlines()[0])
                self.assertIs(ready.get("ready"), True)
                if arg == "country":
                    self.assertIn("model", ready)


class TestUprightPath(unittest.TestCase):
    """Photos stored sideways with an EXIF Orientation tag must reach the models upright."""

    def _cache(self, tmp):
        old = os.environ.get("GEOCHALLENGE_CACHE")
        os.environ["GEOCHALLENGE_CACHE"] = tmp
        self.addCleanup(lambda: os.environ.pop("GEOCHALLENGE_CACHE") if old is None
                        else os.environ.__setitem__("GEOCHALLENGE_CACHE", old))

    def test_a_recorded_rotation_turns_the_pixels_for_every_later_tool(self):
        import tempfile
        from PIL import Image
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            path = os.path.join(tmp, "q.jpg")
            image = Image.new("RGB", (40, 20), (0, 0, 255))  # sky blue below: upside down
            image.paste((90, 90, 90), (0, 0, 40, 10))
            exif = Image.Exif()
            exif.get_ifd(0x8825)[2] = (1.0, 2.0, 3.0)  # a GPS latitude
            image.save(path, exif=exif)
            self.assertEqual(util.orientation_of(path), 0)
            self.assertEqual(util.upright_path(path), path)  # nothing recorded yet
            util.record_orientation(path, {"rotate": 180, "margin": 0.07})
            self.assertEqual(util.orientation_of(path), 180)
            out = util.upright_path(path)
            self.assertNotEqual(out, path)
            self.assertEqual(util.upright_path(path), out)  # cached copy reused
            with Image.open(out) as turned:
                self.assertEqual(turned.size, (40, 20))
                top, bottom = turned.getpixel((20, 2)), turned.getpixel((20, 17))
                self.assertGreater(top[2], 200)      # the blue now on top
                self.assertLess(bottom[2], 150)
                self.assertNotIn(0x8825, turned.getexif())  # GPS never leaves via a copy
            # the turned copy itself reads upright: no second turn
            self.assertEqual(util.orientation_of(out), 0)
            util.record_orientation(path, {"rotate": 45})  # not a right angle: ignored
            self.assertEqual(util.upright_path(path), path)

    def test_country_records_a_turn_and_reports_it(self):
        import tempfile
        from PIL import Image
        from geochallenge import cli, util
        from geochallenge.clues import country

        class Session:
            def rank(self, image, top=5, hierarchy=True):
                return {"countries": [{"country": "Saudi Arabia", "prob": 0.3}],
                        "orientation": {"rotate": 180, "margin": 0.07}}

            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            path = os.path.join(tmp, "q.jpg")
            Image.new("RGB", (30, 20)).save(path)
            args = cli.build_parser().parse_args(["country", path])
            with mock.patch.object(country, "CountrySession", Session):
                result, _text = cli.cmd_country(args)
            self.assertEqual(result["orientation"][path]["rotate"], 180)
            self.assertIn("upright", result["orientation"][path]["note"])
            self.assertEqual(util.orientation_of(path), 180)
            self.assertNotEqual(util.upright_path(path), path)

    def test_rotated_photo_gets_upright_copy_and_plain_photo_is_untouched(self):
        import tempfile
        from PIL import Image
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["GEOCHALLENGE_CACHE"], old = tmp, os.environ.get("GEOCHALLENGE_CACHE")
            try:
                plain, turned = os.path.join(tmp, "a.jpg"), os.path.join(tmp, "b.jpg")
                Image.new("RGB", (40, 20)).save(plain)
                exif = Image.Exif()
                exif[274] = 6
                Image.new("RGB", (40, 20)).save(turned, exif=exif)
                self.assertEqual(util.upright_path(plain), plain)
                out = util.upright_path(turned)
                self.assertNotEqual(out, turned)
                with Image.open(out) as image:
                    self.assertEqual(image.size, (20, 40))
                    self.assertEqual(image.getexif().get(274, 1), 1)
                self.assertEqual(util.upright_path(os.path.join(tmp, "missing.jpg")),
                                 os.path.join(tmp, "missing.jpg"))
            finally:
                if old is None:
                    os.environ.pop("GEOCHALLENGE_CACHE")
                else:
                    os.environ["GEOCHALLENGE_CACHE"] = old


class TestUprightArgs(unittest.TestCase):
    """The CLI swaps sideways photos per tool, but `exif` and `agent` keep the original."""

    def test_exif_and_agent_keep_original_other_tools_get_copy(self):
        import tempfile
        from PIL import Image
        from geochallenge import cli
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["GEOCHALLENGE_CACHE"], old = tmp, os.environ.get("GEOCHALLENGE_CACHE")
            try:
                turned = os.path.join(tmp, "b.jpg")
                exif = Image.Exif()
                exif[274] = 6
                Image.new("RGB", (40, 20)).save(turned, exif=exif)
                parser = cli.build_parser()
                for argv in (["exif", turned], ["agent", turned, "--out", tmp]):
                    self.assertEqual(cli.upright_args(parser.parse_args(argv)).image, turned)
                swapped = cli.upright_args(parser.parse_args(["ocr", turned])).image
                self.assertNotEqual(swapped, turned)
            finally:
                if old is None:
                    os.environ.pop("GEOCHALLENGE_CACHE")
                else:
                    os.environ["GEOCHALLENGE_CACHE"] = old


class TestRotationAndAuxFixes(unittest.TestCase):
    """Review of the rotation fix: EXIF kept on the copy, FOV axis, aux GPU."""

    def _sideways(self, folder, focal_35mm=26):
        from PIL import Image
        path = os.path.join(folder, "phone.jpg")
        exif = Image.Exif()
        exif[0x0112] = 6
        exif.get_ifd(0x8769)[0xA405] = focal_35mm
        Image.new("RGB", (40, 30)).save(path, exif=exif)  # stored 40x30, upright 30x40
        return path

    def _cache(self, folder):
        patcher = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": folder})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_upright_copy_keeps_focal_length_and_fov_matches_original(self):
        import tempfile
        from geochallenge import util
        from geochallenge.clues import exif
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            original = self._sideways(tmp)
            copy = util.upright_path(original)
            self.assertNotEqual(copy, original)
            before, after = exif.read(original), exif.read(copy)
            self.assertEqual(after["size"], [30, 40])
            self.assertEqual(after.get("focal_35mm"), "26")
            self.assertNotIn("orientation", after)
            # FOV of the upright (portrait) view, whichever file is read
            self.assertAlmostEqual(before["fov_h_deg"], after["fov_h_deg"], places=3)
            self.assertEqual(before["orientation"], 6)
            self.assertFalse([n for n in os.listdir(os.path.join(tmp, "upright"))
                              if n.endswith(".part")])

    def test_upright_copy_drops_gps(self):
        import tempfile
        from PIL import Image
        from geochallenge import util
        from geochallenge.clues import exif as exif_tool
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            path = os.path.join(tmp, "gps.jpg")
            tags = Image.Exif()
            tags[0x0112] = 6
            tags.get_ifd(0x8769)[0xA405] = 26
            tags.get_ifd(0x8825).update({1: "N", 2: (49.0, 25.0, 0.0), 3: "E", 4: (14.0, 22.0, 0.0)})
            Image.new("RGB", (40, 30)).save(path, exif=tags)
            self.assertTrue(exif_tool.read(path).get("gps"))
            copy = exif_tool.read(util.upright_path(path))
            self.assertFalse(copy.get("gps"))
            self.assertEqual(copy.get("focal_35mm"), "26")

    def test_upright_copy_survives_unserialisable_exif(self):
        import tempfile
        from PIL import Image
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            original = os.path.join(tmp, "big.png")  # PNG eXIf has no 64 KB cap; JPEG APP1 does
            exif = Image.Exif()
            exif[0x0112] = 6
            exif.get_ifd(0x8769)[0x927C] = b"x" * 70000  # MakerNote
            Image.new("RGB", (40, 30)).save(original, exif=exif)
            copy = util.upright_path(original)
            self.assertNotEqual(copy, original)
            with Image.open(copy) as image:
                self.assertEqual(image.size, (30, 40))
            self.assertFalse([n for n in os.listdir(os.path.join(tmp, "upright"))
                              if n.endswith(".part")])

    def test_upright_copy_survives_a_value_of_the_wrong_type(self):
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            tags = Image.Exif()
            tags[0x0112] = 6
            tags.get_ifd(0x8769)[0xA405] = 26
            tags.get_ifd(0x8825).update({7: (14.0, 5.0, 9.0)})
            block, magick = text_for_numbers(tags), PngImagePlugin.PngInfo()  # ImageMagick's way
            magick.add_text("Raw profile type exif", f"\nexif\n{len(block)}\n{block.hex()}")
            for name, given in (("odd.jpg", {"exif": block}), ("odd.png", {"exif": block}),
                                ("magick.png", {"pnginfo": magick})):
                original = os.path.join(tmp, name)
                Image.new("RGB", (40, 30)).save(original, **given)
                with Image.open(util.upright_path(original)) as image:
                    self.assertEqual(image.size, (30, 40))

    def test_invalid_orientation_is_left_alone(self):
        import tempfile
        from PIL import Image
        from geochallenge import util
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            path = os.path.join(tmp, "zero.jpg")
            exif = Image.Exif()
            exif[0x0112] = 0
            Image.new("RGB", (40, 30)).save(path, exif=exif)
            self.assertEqual(util.upright_path(path), path)

    def test_agent_tools_get_the_original_photo(self):
        import tempfile
        from geochallenge import cli
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            original = self._sideways(tmp)
            args = cli.build_parser().parse_args(["agent", original, "--out", tmp])
            with mock.patch("geochallenge.agent.make_llm"), \
                    mock.patch("geochallenge.agent.run_agent", return_value={}) as run:
                cli.cmd_agent(args)
            self.assertEqual(run.call_args[0][0], original)  # exif must read the original

    def test_aux_gpu_is_opt_in_for_crestline(self):
        from geochallenge.providers import crestline
        with mock.patch.dict(os.environ):
            os.environ.pop("GEOCHAL_AUX_GPU", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", crestline._env())
            os.environ["GEOCHAL_AUX_GPU"] = "2"
            self.assertEqual(crestline._env()["CUDA_VISIBLE_DEVICES"], "2")

    def test_country_ranks_upright_pixels_under_original_keys(self):
        import tempfile
        from geochallenge import cli
        seen = []

        class FakeSession:
            def rank(self, image, top=5, hierarchy=True):
                seen.append(image)
                return {"countries": [{"country": "Czechia", "prob": 0.4}]}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            original = self._sideways(tmp)
            out = os.path.join(tmp, "country.json")
            args = cli.build_parser().parse_args(["country", original, "--out", out])
            with mock.patch("geochallenge.clues.country.CountrySession", FakeSession):
                result, _ = cli.cmd_country(args)
            self.assertEqual(list(result["top"]), [original])
            self.assertNotEqual(seen[0], original)
            with open(out) as handle:
                self.assertEqual(list(json.load(handle)), ["phone"])

    def test_country_tells_why_it_ranked_nothing(self):
        died = "region worker died: No module named 'torch'"
        with tempfile.TemporaryDirectory() as tmp:
            self._cache(tmp)
            names = [os.path.join(tmp, name) for name in ("a.jpg", "b.jpg")]
            for name in names:
                Image.new("RGB", (30, 20)).save(name)

            def ask(*replies):
                session = mock.Mock(rank=mock.Mock(side_effect=replies))
                with mock.patch("geochallenge.clues.country.CountrySession",
                                return_value=session):
                    return cli.cmd_country(cli.build_parser().parse_args(["country", *names]))[0]
            self.assertEqual(ask({"error": died}, {"error": died})["error"], died)
            one = ask({"countries": [{"country": "Austria", "prob": 0.4}]}, {"error": died})
            self.assertNotIn("error", one)
            self.assertEqual(one["errors"], {names[1]: died})


if __name__ == "__main__":
    unittest.main()


class TestUserAgent(unittest.TestCase):
    def test_the_user_agent_names_a_contact(self):
        # Wikimedia (2026) allows 10 requests a minute to clients without contact details
        # in the User-Agent, 200 to identified ones; Nominatim's policy asks for it too
        from geochallenge import util
        self.assertIn("https://github.com/AI-Safeter/geochallenge-public", util.USER_AGENT)
