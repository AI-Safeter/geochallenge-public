"""The seeing brain (default) and --text-only: attachments, privacy, prompts. Offline:
the OpenCode subprocess and every tool are fakes."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from PIL import Image

from geochallenge import cli
from geochallenge.agent.llm import (OPENCODE_VISION_MODEL, ChatLLM, LLMError, OpenCodeLLM,
                                    make_llm)
from geochallenge.agent.loop import RULES, _prompt, run_agent
from geochallenge.agent.registry import brain_registry
from geochallenge.agent.vision import (LOOK_MAX, SEEING_RULES, VISION_OPENING, BrainViews,
                                       clean_copy, showable, vision_rules)

DONE = json.dumps({"thought": "t", "done": True, "verdict": "NONE"})


def _metadata_jpeg(path, size=(2400, 1200), orientation=6):
    """A JPEG stored sideways (red block at the stored top-left) carrying GPS EXIF, a
    camera make, a comment, XMP and an ICC block."""
    image = Image.new("RGB", size, "white")
    image.paste((255, 0, 0), (0, 0, size[0] // 8, size[1] // 8))
    exif = Image.Exif()
    exif[274] = orientation
    exif[0x010F] = "SecretCam"
    gps = exif.get_ifd(0x8825)
    gps.update({1: "N", 2: (50.0, 5.0, 0.0), 3: "E", 4: (14.0, 25.0, 0.0)})
    image.save(path, "JPEG", exif=exif, comment=b"secret comment",
               icc_profile=b"SECRETICCPROFILE",
               xmp=b'<x:xmpmeta xmlns:x="adobe:ns:meta/">secretxmp</x:xmpmeta>')
    return path


def _plain_png(path, size=(64, 48), colour=(0, 128, 255)):
    Image.new("RGB", size, colour).save(path)
    return path


class Brain:
    """A fake seeing brain: scripted replies, records prompts and attachments."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, tools=None, attachments=None):
        self.calls.append({"messages": messages, "attachments": list(attachments or [])})
        return {"text": self.replies.pop(0) if self.replies else DONE,
                "backend": "fake", "model": "fake"}


class TextBrain:
    """The old fake brain signature: a text-only run must never pass attachments."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, messages, tools=None):
        self.prompts.append(messages)
        return {"text": self.replies.pop(0) if self.replies else DONE}


def _command(text):
    return json.dumps({"thought": "t", "command": text})


def _opencode_reply(text=DONE):
    event = {"type": "text", "part": {"type": "text", "text": text}}
    return mock.Mock(stdout=json.dumps(event), stderr="", returncode=0)


def _assert_no_metadata(case, path):
    with open(path, "rb") as handle:
        data = handle.read()
    for secret in (b"secret comment", b"secretxmp", b"SECRETICC", b"SecretCam",
                   b"Exif\x00\x00", b"adobe:ns:meta"):
        case.assertNotIn(secret, data, secret)
    with Image.open(path) as image:
        case.assertEqual(len(image.getexif()), 0)
        case.assertEqual(dict(image.getexif().get_ifd(0x8825)), {})
        for key in ("exif", "comment", "icc_profile", "xmp"):
            case.assertNotIn(key, image.info)


class VisionCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.image = _metadata_jpeg(os.path.join(self.tmp, "q.jpg"))
        self.out = os.path.join(self.tmp, "agent")
        self.view = os.path.join(self.out, "brain_view.jpg")

    def run_agent(self, replies, execute=None, **kwargs):
        brain = Brain(replies)
        calls = []

        def default_execute(tokens):
            calls.append(tokens)
            return {"ok": True}
        final = run_agent(self.image, self.out, max_steps=kwargs.pop("max_steps", 6),
                          llm=brain, registry=brain_registry(), prelude=(),
                          execute=execute or default_execute, vision=True, **kwargs)
        return final, brain, calls

    def trace(self):
        with open(os.path.join(self.out, "trace.jsonl")) as handle:
            return [json.loads(line) for line in handle]


class TestBrainView(VisionCase):
    def test_view_is_upright_downscaled_and_carries_no_metadata(self):
        info = clean_copy(self.image, self.view)
        self.assertEqual(info["source_size"], [1200, 2400])  # orientation 6: turned upright
        self.assertEqual(info["size"], [800, 1600])           # max side 1600
        with Image.open(self.view) as image:
            self.assertEqual(image.size, (800, 1600))
            # the stored top-left block ends at the top-right once turned upright
            red = image.convert("RGB").getpixel((790, 10))
            white = image.convert("RGB").getpixel((10, 10))
        self.assertGreater(red[0], 200)
        self.assertLess(red[1], 60)
        self.assertGreater(min(white), 200)
        _assert_no_metadata(self, self.view)

    def test_a_missing_pillow_says_how_to_get_it(self):
        with mock.patch.dict("sys.modules", {"PIL": None}), \
                self.assertRaisesRegex(RuntimeError, "pip install Pillow"):
            BrainViews(self.image, self.out)

    def test_unreadable_photo_fails_before_any_tool(self):
        empty = os.path.join(self.tmp, "empty.jpg")
        open(empty, "wb").close()
        calls = []
        with self.assertRaises(RuntimeError) as caught:
            run_agent(empty, self.out, max_steps=2, llm=Brain([]), prelude=("exif",),
                      execute=lambda tokens: calls.append(tokens), vision=True)
        self.assertIn("--text-only", str(caught.exception))
        self.assertEqual(calls, [])


class TestOpenCodeCommand(VisionCase):
    def test_every_brain_call_attaches_the_view(self):
        llm = OpenCodeLLM(model="opencode/eyes-free")
        replies = [_opencode_reply(_command("country IMAGE")), _opencode_reply()]
        with mock.patch("subprocess.run", side_effect=replies) as run:
            final = run_agent(self.image, self.out, max_steps=4, llm=llm,
                              registry=brain_registry(), prelude=(),
                              execute=lambda tokens: {"ok": True}, vision=True)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            argv = call.args[0]
            self.assertEqual(argv[:6], [llm.binary, "run", "--format", "json", "--model",
                                        "opencode/eyes-free"])
            self.assertEqual(argv[6:8], ["--file", os.path.abspath(self.view)])
            self.assertIn("You SEE the attached photo", argv[-1])  # the prompt: positional
            self.assertIn("The attached images are part of this message", argv[-1])
        _assert_no_metadata(self, self.view)
        self.assertTrue(final["vision"])
        self.assertEqual(final["brain_view"], "brain_view.jpg")
        entry = self.trace()[0]
        self.assertEqual((entry["phase"], entry["vision"], entry["attached"]),
                         ("vision", True, "brain_view.jpg"))
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertTrue(json.load(handle)["vision"])

    def test_a_rate_limited_model_rotates_with_the_same_attachment(self):
        llm = OpenCodeLLM(model="opencode/a-free,opencode/b-free")
        limited = mock.Mock(stdout="", stderr='{"status":429} FreeUsageLimit', returncode=1)
        with mock.patch("subprocess.run", side_effect=[limited, _opencode_reply()]) as run, \
                mock.patch("time.sleep") as sleep:
            reply = llm.complete([{"role": "user", "content": "hi"}],
                                 attachments=[self.image])
        self.assertEqual(reply["model"], "opencode/b-free")
        sleep.assert_not_called()
        first, second = (call.args[0] for call in run.call_args_list)
        self.assertIn("opencode/a-free", first)
        self.assertIn("opencode/b-free", second)
        for argv in (first, second):
            self.assertEqual(argv[-3:-1], ["--file", os.path.abspath(self.image)])

    def _cli(self, *extra):
        argv = ["agent", self.image, "--out", self.out, "--prelude", "", "--max-steps", "2",
                *extra]
        with mock.patch("subprocess.run", return_value=_opencode_reply()) as run, \
                mock.patch.dict(os.environ, {"OPENCODE_BIN": "opencode-fake"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(argv), 0)
        return [call.args[0] for call in run.call_args_list]

    def test_cli_default_sees_the_photo_with_the_vision_model(self):
        # the first call is the visual inventory (t=0), with the photo too
        first, argv = self._cli()
        self.assertEqual(first[6:8], ["--file", os.path.abspath(self.view)])
        self.assertIn("visual inventory", first[8])
        self.assertEqual(argv[:8], ["opencode-fake", "run", "--format", "json", "--model",
                                    OPENCODE_VISION_MODEL, "--file",
                                    os.path.abspath(self.view)])
        self.assertEqual(len(argv), 9)
        self.assertIn(VISION_OPENING, argv[8])
        self.assertIn("SEEING RULES", argv[8])
        self.assertNotIn("CANNOT see images", argv[8])
        self.assertIn("look PATH", argv[8])
        _assert_no_metadata(self, self.view)

    def test_cli_text_only_is_the_old_command(self):
        (argv,) = self._cli("--text-only")
        self.assertEqual(argv[:4], ["opencode-fake", "run", "--format", "json"])
        self.assertEqual(len(argv), 5)  # no --model, no --file: the prompt only
        self.assertIn("You CANNOT see images", argv[4])
        self.assertIn(RULES, argv[4])
        self.assertNotIn("SEEING RULES", argv[4])
        self.assertNotIn("look PATH", argv[4])
        self.assertFalse(os.path.exists(self.view))
        with open(os.path.join(self.out, "final.json")) as handle:
            self.assertFalse(json.load(handle)["vision"])

    def test_cli_text_only_keeps_a_given_model(self):
        (argv,) = self._cli("--text-only", "--model", "opencode/plain-free")
        self.assertEqual(argv[4:6], ["--model", "opencode/plain-free"])
        self.assertNotIn("--file", argv)


class TestTextOnlyRun(VisionCase):
    def test_text_only_run_passes_no_attachments(self):
        brain = TextBrain([_command("look OUT/brain_view.jpg"), DONE])
        final = run_agent(self.image, self.out, max_steps=3, llm=brain,
                          registry=brain_registry(vision=False), prelude=(),
                          execute=lambda tokens: {"ok": True})
        self.assertFalse(final["vision"])
        self.assertEqual(len(brain.prompts), 2)  # no TypeError: attachments never passed
        self.assertIn("unknown command 'look'", brain.prompts[1][1]["content"])
        self.assertFalse(os.path.exists(self.view))
        self.assertIn("You CANNOT see images", brain.prompts[0][0]["content"])


class TestCropAndLook(VisionCase):
    def _crop_executor(self, executed):
        def execute(tokens):
            executed.append(tokens)
            if tokens[0] == "crop":
                output = tokens[tokens.index("--output") + 1]
                image = Image.new("RGB", (400, 400), (0, 200, 0))
                image.save(output, "JPEG", comment=b"secret comment")
                return {"output": output, "source": tokens[1], "box": [0, 0, 100, 100]}
            return {"ok": True}
        return execute

    def test_a_crop_goes_with_the_next_call_only(self):
        executed = []
        final, brain, _ = self.run_agent(
            [_command("crop IMAGE --box 0,0,100,100 --output OUT/crop1.jpg"),
             _command("country IMAGE"), DONE], execute=self._crop_executor(executed))
        view = os.path.abspath(self.view)
        shown = os.path.join(os.path.abspath(self.out), "brain_look", "01_crop.jpg")
        self.assertEqual([call["attachments"] for call in brain.calls],
                         [[view], [view, shown], [view]])
        _assert_no_metadata(self, shown)
        self.assertIn("2. crop", brain.calls[1]["messages"][1]["content"])
        entries = [entry for entry in self.trace() if entry["phase"] == "attachments"]
        self.assertEqual(entries[0]["files"], ["brain_view.jpg", "brain_look/01_crop.jpg"])
        self.assertEqual(final["verdict"], "NONE")

    def test_a_crop_of_a_file_outside_out_is_not_shown(self):
        outside = _plain_png(os.path.join(self.tmp, "private.png"))
        executed = []
        _final, brain, _ = self.run_agent(
            [_command(f"crop {outside} --box 0,0,10,10 --output OUT/crop1.jpg"), DONE],
            execute=self._crop_executor(executed))
        self.assertEqual(brain.calls[1]["attachments"], [os.path.abspath(self.view)])
        self.assertIn("crop not attached", brain.calls[1]["messages"][1]["content"])

    def test_look_attaches_images_under_out_for_one_step(self):
        os.makedirs(os.path.join(self.out, "sites", "x"))
        ref = _metadata_jpeg(os.path.join(self.out, "sites", "x", "01.jpg"), size=(500, 300),
                             orientation=1)
        final, brain, calls = self.run_agent(
            [_command("look OUT/sites/x/01.jpg IMAGE"), _command("country IMAGE"), DONE])
        view = os.path.abspath(self.view)
        look_dir = os.path.join(os.path.abspath(self.out), "brain_look")
        self.assertEqual(brain.calls[1]["attachments"],
                         [view, os.path.join(look_dir, "01_look.jpg"),
                          os.path.join(look_dir, "02_look.jpg")])
        self.assertEqual(brain.calls[2]["attachments"], [view])
        for name in ("01_look.jpg", "02_look.jpg"):
            _assert_no_metadata(self, os.path.join(look_dir, name))
        self.assertTrue(os.path.exists(ref))
        self.assertEqual([tokens[0] for tokens in calls], ["country"])  # look is no tool run
        self.assertEqual(final["steps"], 3)  # look cost one step
        look = next(entry for entry in self.trace() if entry["phase"] == "look")
        self.assertEqual(look["result"]["rejected"], [])
        self.assertIn("look OUT/sites/x/01.jpg", brain.calls[1]["messages"][1]["content"])

    def test_look_refuses_files_outside_out_non_images_and_more_than_three(self):
        outside = _plain_png(os.path.join(self.tmp, "private.png"))
        os.makedirs(self.out)
        notes = os.path.join(self.out, "notes.txt")
        with open(notes, "w") as handle:
            handle.write("not an image")
        link = os.path.join(self.out, "link.png")
        os.symlink(outside, link)
        images = [_plain_png(os.path.join(self.out, f"{index}.png")) for index in range(4)]
        _final, brain, _ = self.run_agent(
            [_command(f"look {outside} OUT/notes.txt OUT/link.png"),
             _command("look " + " ".join(images)), DONE])
        view = os.path.abspath(self.view)
        self.assertEqual([call["attachments"] for call in brain.calls], [[view]] * 3)
        looks = [entry["result"] for entry in self.trace() if entry["phase"] == "look"]
        whys = {os.path.basename(item["path"]): item["why"] for item in looks[0]["rejected"]}
        self.assertIn("only the query photo and files under OUT", whys["private.png"])
        self.assertEqual(whys["notes.txt"], "not an image")
        self.assertIn("only the query photo and files under OUT", whys["link.png"])
        self.assertIn("nothing to show", looks[0]["error"])
        self.assertIn(f"1 to {LOOK_MAX} image paths", looks[1]["error"])
        self.assertFalse(os.path.exists(os.path.join(self.out, "brain_look")))

    def test_a_refused_crop_stays_refused_through_look_and_recrops(self):
        outside = _plain_png(os.path.join(self.tmp, "private.png"))
        executed = []
        _final, brain, _ = self.run_agent(
            [_command(f"crop {outside} --box 0,0,10,10 --output OUT/c.jpg"),
             _command("look OUT/c.jpg"),
             _command("crop OUT/c.jpg --box 0,0,5,5 --output OUT/d.jpg"),
             _command("look OUT/d.jpg"),
             _command("crop IMAGE --box 0,0,10,10 --output OUT/c.jpg"), DONE],
            execute=self._crop_executor(executed), max_steps=8)
        view = os.path.abspath(self.view)
        self.assertEqual([call["attachments"] for call in brain.calls[:5]], [[view]] * 5)
        shown = os.path.join(os.path.abspath(self.out), "brain_look", "01_crop.jpg")
        self.assertEqual(brain.calls[5]["attachments"], [view, shown])  # an allowed crop
        looks = [entry["result"] for entry in self.trace() if entry["phase"] == "look"]
        for look in looks:
            self.assertEqual(look["rejected"][0]["why"], "a crop of a file that may not be shown")
        refused = [entry["why"] for entry in self.trace() if entry["phase"] == "crop_not_shown"]
        self.assertEqual(len(refused), 2)
        self.assertIn("a crop of a file that may not be shown", refused[1])

    def test_a_real_crop_of_the_query_goes_with_the_next_call(self):
        image = _metadata_jpeg(os.path.join(self.tmp, "upright.jpg"), size=(400, 300),
                               orientation=1)
        brain = Brain([_command("crop IMAGE --box 0,0,50,30 --scale 2 --output OUT/crop1.jpg"),
                       DONE])
        run_agent(image, self.out, max_steps=3, llm=brain, registry=brain_registry(),
                  prelude=(), vision=True)  # the real executor: cli crop
        shown = os.path.join(os.path.abspath(self.out), "brain_look", "01_crop.jpg")
        self.assertEqual(brain.calls[1]["attachments"], [os.path.abspath(self.view), shown])
        with Image.open(shown) as crop:
            self.assertEqual(crop.size, (100, 60))
            red = crop.convert("RGB").getpixel((50, 30))
        self.assertGreater(red[0], 200)
        self.assertLess(red[1], 60)
        _assert_no_metadata(self, shown)

    def test_a_real_crop_of_an_rgba_png_query(self):
        image = os.path.join(self.tmp, "q.png")
        Image.new("RGBA", (200, 100), (255, 0, 0, 128)).save(image)
        brain = Brain([_command("crop IMAGE --box 0,0,20,10 --output OUT/crop1.jpg"), DONE])
        run_agent(image, self.out, max_steps=3, llm=brain, registry=brain_registry(),
                  prelude=(), vision=True)
        self.assertEqual(len(brain.calls[1]["attachments"]), 2)

    def test_look_at_a_folder_lists_its_images(self):
        folder = os.path.join(self.out, "sites", "sites", "x")
        os.makedirs(folder)
        _plain_png(os.path.join(folder, "00.png"))
        _plain_png(os.path.join(folder, "01.png"))
        _final, brain, _ = self.run_agent([_command("look OUT/sites"), DONE])
        self.assertEqual(len(brain.calls[1]["attachments"]), 1)
        look = next(entry for entry in self.trace() if entry["phase"] == "look")["result"]
        why = look["rejected"][0]["why"]
        self.assertIn("OUT/sites/sites/x/00.png, OUT/sites/sites/x/01.png", why)
        self.assertIn("OUT/sites/sites/x/00.png", brain.calls[1]["messages"][1]["content"])

    def test_showable_rules(self):
        os.makedirs(self.out)
        inside = _plain_png(os.path.join(self.out, "a.png"))
        self.assertEqual(showable(inside, self.image, self.out)[0], os.path.realpath(inside))
        self.assertEqual(showable(self.image, self.image, self.out)[0],
                         os.path.realpath(self.image))
        self.assertEqual(showable(os.path.join(self.out, "missing.png"), self.image,
                                  self.out)[1], "no such file")
        self.assertIsNotNone(showable("/etc/hostname", self.image, self.out)[1])

    def test_pending_views_survive_an_unparsed_reply(self):
        os.makedirs(self.out)
        _plain_png(os.path.join(self.out, "a.png"))
        _final, brain, _ = self.run_agent([_command("look OUT/a.png"), "no json", DONE])
        shown = os.path.join(os.path.abspath(self.out), "brain_look", "01_look.jpg")
        self.assertEqual([len(call["attachments"]) for call in brain.calls], [1, 2, 2])
        self.assertEqual(brain.calls[2]["attachments"][1], shown)


class TestPrompts(unittest.TestCase):
    def test_vision_rules_swap_the_opening_and_keep_the_house_rules(self):
        seeing = vision_rules(RULES)
        self.assertTrue(seeing.startswith(VISION_OPENING))
        self.assertNotIn("CANNOT see", seeing)
        self.assertIn("CANNOT see images", RULES)
        house = RULES.split("\n", 1)[1]
        self.assertIn(house, seeing)  # every house rule (evidence rules included) unchanged
        for rule in ("CONFIRMED needs >= 2 accepted references", "Copy coordinates from a "
                     "tool result", "Page titles, Google best guesses"):
            self.assertIn(rule, seeing)
        self.assertTrue(seeing.endswith(SEEING_RULES))
        self.assertIn("never confirm", SEEING_RULES)
        self.assertIn("Coordinates only from tool results", SEEING_RULES)
        self.assertIn("terrain-locate", SEEING_RULES)

    def test_prompt_in_both_modes(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        image = _plain_png(os.path.join(tmp, "q.png"), size=(3200, 1600))
        state = {"image": image, "out": tmp, "step": 1, "hypotheses": [], "evidence": [],
                 "history": []}
        text = _prompt(state, brain_registry(vision=False), 5)
        self.assertEqual(text[0]["content"], RULES)
        self.assertNotIn("ATTACHED IMAGES", text[1]["content"])
        views = BrainViews(image, tmp)
        seeing = _prompt(state, brain_registry(), 5, views)
        self.assertEqual(seeing[0]["content"], vision_rules(RULES))
        body = seeing[1]["content"]
        self.assertIn("shown at 1600x800; the photo is 3200x1600 pixels", body)
        self.assertIn("(x2.00 the shown size)", body)
        self.assertIn("- [free] look PATH", body)
        self.assertIn("attached to your next step", body)  # the seeing crop description

    def test_registries(self):
        crop = {mode: next(tool for tool in registry if tool.name == "crop")
                for mode, registry in (("seeing", brain_registry()),
                                       ("text", brain_registry(vision=False)))}
        self.assertEqual(crop["text"].purpose, "Crop and upscale a region to inspect details.")
        self.assertIn("attached to your next step", crop["seeing"].purpose)
        self.assertNotIn("look", [tool.name for tool in brain_registry()])


class TestBackends(unittest.TestCase):
    def test_make_llm_vision(self):
        self.assertEqual(make_llm("opencode", vision=True).model, OPENCODE_VISION_MODEL)
        self.assertIsNone(make_llm("opencode").model)
        self.assertEqual(make_llm("opencode", model="a,b", vision=True).models, ["a", "b"])
        self.assertEqual(make_llm("chat", model="m", vision=True).model, "m")
        for kind in ("anthropic", "command:my-llm --json"):
            with self.assertRaises(LLMError) as caught:
                make_llm(kind, model="m", vision=True)
            self.assertIn("--text-only", str(caught.exception))
            make_llm(kind, model="m")  # text-only still builds

    def test_chat_attaches_data_url_image_parts(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        picture = os.path.join(tmp, "view.jpg")
        Image.new("RGB", (8, 8)).save(picture)
        llm = ChatLLM("m")
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "go"}]
        self.assertEqual(llm._payload(messages)["messages"],
                         [{"role": "system", "content": "rules"},
                          {"role": "user", "content": "go"}])
        sent = llm._payload(messages, [picture])["messages"]
        self.assertEqual(sent[0], {"role": "system", "content": "rules"})
        parts = sent[1]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "go"})
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/"))

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False
        answer = Response(json.dumps({"choices": [{"message": {"content": DONE}}]}).encode())
        with mock.patch("urllib.request.urlopen", return_value=answer) as urlopen, \
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}):
            reply = llm.complete(messages, attachments=[picture])
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(body["messages"][1]["content"][1]["type"], "image_url")
        self.assertEqual(reply["text"], DONE)

    def test_backends_without_images_refuse_attachments(self):
        from geochallenge.agent.llm import AnthropicLLM, CommandLLM
        for llm in (AnthropicLLM("m"), CommandLLM("cat")):
            with self.assertRaises(LLMError):
                llm.complete([{"role": "user", "content": "x"}], attachments=["a.jpg"])


if __name__ == "__main__":
    unittest.main()
