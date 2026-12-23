"""The `--llm claude` brain: headless Claude Code, isolated from the project."""
import base64
import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from agent_helpers import own_repository
from geochallenge.agent import llm

TMP = os.environ.get("TMPDIR") or tempfile.gettempdir()


def stream(*events):
    return "\n".join(json.dumps(event) for event in events) + "\n"


def ok(text, cost=0.0012, model="claude-haiku-5-5", extra=()):
    return stream({"type": "system", "subtype": "init", "model": model, "tools": []},
                  *extra,
                  {"type": "result", "subtype": "success", "is_error": False,
                   "result": text, "total_cost_usd": cost})


class Fake:
    """Records each `claude` call and answers from a list of stdout strings."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0, stdout=self.outputs.pop(0), stderr="")


class TestClaudeBrain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.brain = os.path.join(self.tmp.name, "brain")
        own_repository(self.brain)
        self.image = os.path.join(self.tmp.name, "view.jpg")
        with open(self.image, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xe0fakejpeg")

    def tearDown(self):
        self.tmp.cleanup()

    def brain_llm(self, **kwargs):
        return llm.ClaudeCodeLLM(brain_dir=self.brain, backoff=0, **kwargs)

    def test_runs_isolated_with_no_tools_memory_settings_or_mcp(self):
        fake = Fake(ok('{"action": "run"}'))
        with mock.patch.object(llm.subprocess, "run", fake):
            reply = self.brain_llm().complete(
                [{"role": "system", "content": "RULES"}, {"role": "user", "content": "STATE"}])
        call = fake.calls[0]
        command = call["command"]
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertEqual(command[command.index("--setting-sources") + 1], "")
        self.assertEqual(command[command.index("--model") + 1], "sonnet")
        for flag in ("-p", "--strict-mcp-config", "--no-session-persistence"):
            self.assertIn(flag, command)
        self.assertEqual(call["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertEqual(call["cwd"], self.brain)
        # as it is: with a line of our own in front, the first look was not the one we measured
        self.assertEqual(command[command.index("--system-prompt") + 1], "RULES")
        self.assertEqual(reply["text"], '{"action": "run"}')
        self.assertEqual((reply["backend"], reply["model"], reply["cost_usd"]),
                         ("claude", "claude-haiku-5-5", 0.0012))

    def test_images_go_first_as_base64_blocks_of_one_user_message(self):
        fake = Fake(ok("{}"))
        with mock.patch.object(llm.subprocess, "run", fake):
            self.brain_llm().complete([{"role": "user", "content": "STATE"}],
                                      attachments=[self.image])
        message = json.loads(fake.calls[0]["input"])
        blocks = message["message"]["content"]
        self.assertEqual([block["type"] for block in blocks], ["image", "text"])
        self.assertEqual(base64.b64decode(blocks[0]["source"]["data"]), b"\xff\xd8\xff\xe0fakejpeg")
        self.assertEqual(blocks[0]["source"]["media_type"], "image/jpeg")
        self.assertEqual(blocks[1]["text"], "STATE")
        self.assertIn("look at them", fake.calls[0]["command"][-1])

    def test_overload_is_retried_then_a_hard_error_raises(self):
        busy = stream({"type": "result", "is_error": True, "result": "API Error: 529 overloaded"})
        fake = Fake(busy, ok("{}"))
        with mock.patch.object(llm.subprocess, "run", fake), \
                mock.patch.object(llm.time, "sleep"):
            self.assertEqual(self.brain_llm().complete([{"role": "user", "content": "x"}])["text"],
                             "{}")
        self.assertEqual(len(fake.calls), 2)
        broken = stream({"type": "result", "is_error": True, "result": "Invalid API key"})
        with mock.patch.object(llm.subprocess, "run", Fake(broken)), \
                self.assertRaises(llm.LLMError) as caught:
            self.brain_llm().complete([{"role": "user", "content": "x"}])
        self.assertIn("Invalid API key", str(caught.exception))

    def test_tool_use_is_reported(self):
        tool = {"type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Read", "input": {}}]}}
        fake = Fake(ok("{}", extra=[tool]))
        with mock.patch.object(llm.subprocess, "run", fake), \
                mock.patch("sys.stderr") as stderr:
            reply = self.brain_llm().complete([{"role": "user", "content": "x"}])
        self.assertEqual(reply["tools_used"], ["Read"])
        self.assertIn("WARNING", "".join(str(call) for call in stderr.write.call_args_list))

    def test_brain_folder_becomes_its_own_repository(self):
        fresh = os.path.join(self.tmp.name, "fresh")
        brain = llm.ClaudeCodeLLM(brain_dir=fresh)
        self.assertEqual(brain._workdir(), fresh)
        self.assertEqual(os.listdir(fresh), [".git"])

    def test_first_calls_at_once_share_the_folder(self):
        """An assistant that is given two photos asks about both together."""
        for number in range(3):
            fresh = os.path.join(self.tmp.name, f"fresh{number}")
            with ThreadPoolExecutor(8) as pool:
                made = list(pool.map(
                    lambda _: llm.ClaudeCodeLLM(brain_dir=fresh)._workdir(), range(8)))
            self.assertEqual((made, os.listdir(fresh)), ([fresh] * 8, [".git"]))
            subprocess.run(["git", "-C", fresh, "rev-parse", "--git-dir"], check=True,
                           capture_output=True)

    def test_a_half_made_repository_is_none(self):
        """Without a whole one Claude Code would take the project's own memory and rules."""
        half = os.path.join(self.tmp.name, "half")
        os.makedirs(os.path.join(half, ".git", "hooks"))
        with self.assertRaisesRegex(llm.LLMError, f"{half}/.git .*remove it"):
            llm.ClaudeCodeLLM(brain_dir=half)._workdir()

    def test_refuses_to_run_without_isolation(self):
        def no_git(command, **kwargs):
            raise OSError("git not found")
        with mock.patch.object(llm.subprocess, "run", no_git), \
                self.assertRaises(llm.LLMError) as caught:
            llm.ClaudeCodeLLM(brain_dir=os.path.join(self.tmp.name, "nogit")).complete(
                [{"role": "user", "content": "x"}])
        self.assertIn("refusing", str(caught.exception))

    def test_make_llm_allows_a_seeing_claude_brain(self):
        brain = llm.make_llm("claude", vision=True)
        self.assertIsInstance(brain, llm.ClaudeCodeLLM)
        self.assertEqual(brain.model, "sonnet")
        self.assertEqual(llm.make_llm("claude", model="sonnet").model, "sonnet")


if __name__ == "__main__":
    unittest.main()


class TestSessionBrain(unittest.TestCase):
    """`--llm session`: prompt files out, reply files in; the loop stays in charge."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def answer_when_asked(self, brain, replies):
        """Play the session: answer each prompt file as it appears (in a thread)."""
        import threading

        def play():
            for turn, reply in enumerate(replies, 1):
                prompt = os.path.join(self.out, "session", f"turn_{turn:03d}.prompt.txt")
                for _ in range(500):
                    if os.path.exists(prompt):
                        break
                    import time
                    time.sleep(0.01)
                path = os.path.join(self.out, "session", f"turn_{turn:03d}.reply.txt")
                with open(path + ".tmp", "w", encoding="utf-8") as handle:
                    handle.write(reply)
                os.replace(path + ".tmp", path)
        thread = threading.Thread(target=play)
        thread.start()
        return thread

    def messages(self, step):
        user = ("RULES TEXT\nCATALOG\n\nSTEP %d of 5\nPRELUDE RESULTS (first look at the photo):\n"
                "$ ris q.jpg\n{big}\nEVIDENCE LEDGER (tool records):\n- [ris_match_lead] x" % step)
        return [{"role": "system", "content": "RULES TEXT"}, {"role": "user", "content": user}]

    def test_turns_go_out_as_files_and_replies_come_back(self):
        brain = llm.SessionLLM(out=self.out, poll=0.01, timeout=10)
        image = os.path.join(self.out, "brain_view.jpg")
        crop = os.path.join(self.out, "crop.jpg")
        thread = self.answer_when_asked(brain, ['{"command": "ocr IMAGE"}',
                                                '{"verdict": "LEAD"}'])
        first = brain.complete(self.messages(1), attachments=[image])
        second = brain.complete(self.messages(2), attachments=[image, crop])
        thread.join()
        self.assertEqual((first["text"], second["text"]),
                         ('{"command": "ocr IMAGE"}', '{"verdict": "LEAD"}'))
        with open(os.path.join(self.out, "session", "turn_001.prompt.txt"), encoding="utf-8") as h:
            one = h.read()
        with open(os.path.join(self.out, "session", "turn_002.prompt.txt"), encoding="utf-8") as h:
            two = h.read()
        self.assertIn("RULES TEXT", one)
        self.assertIn(image, one)
        self.assertIn("turn_001.reply.txt", one)
        self.assertNotIn("RULES TEXT", two)           # the session remembers turn 1
        self.assertNotIn("$ ris q.jpg", two)          # the unchanged prelude block too
        self.assertIn("EVIDENCE LEDGER", two)         # the state that changed is there
        self.assertIn(crop, two)
        self.assertNotIn(image, two)                  # the photo was listed on turn 1

    def test_a_half_written_reply_is_not_read_and_silence_times_out(self):
        self.assertFalse(llm._looks_whole('{"command": "ocr'))
        self.assertTrue(llm._looks_whole('ok {"command": "ocr IMAGE"}'))
        brain = llm.SessionLLM(out=self.out, poll=0.01, timeout=0.05)
        with self.assertRaises(llm.LLMError):
            brain.complete(self.messages(1))

    def test_make_llm_builds_a_seeing_session_brain_in_out(self):
        brain = llm.make_llm("session", vision=True, out=self.out)
        self.assertIsInstance(brain, llm.SessionLLM)
        self.assertEqual(brain.dir, os.path.join(self.out, "session"))


class TestSessionThroughTheLoop(unittest.TestCase):
    def test_the_loop_runs_session_commands_and_judges_its_claim(self):
        from geochallenge.agent.loop import run_agent
        with tempfile.TemporaryDirectory(dir=TMP) as out:
            brain = llm.SessionLLM(out=out, poll=0.01, timeout=10)
            ran = []
            replies = ['{"thought": "read text", "command": "ocr IMAGE"}',
                       '{"thought": "sure", "done": true, "verdict": "CONFIRMED", '
                       '"location": {"name": "Example Gate", "lat": -22.5, "lon": -61.0}}']
            done = TestSessionBrain.answer_when_asked(
                type("Player", (), {"out": out})(), brain, replies)
            final = run_agent(os.path.join(out, "q.jpg"), out, max_steps=4, llm=brain,
                              execute=lambda tokens: ran.append(tokens) or {"items": []},
                              prelude=(), reverse_geocoder=lambda lat, lon: None)
            done.join()
            self.assertEqual(ran[0][0], "ocr")
            self.assertEqual(final["verdict"], "LEAD")  # no confirming record: downgraded
            self.assertIsNone(final["location"].get("lat"))  # typed coordinates are dropped
            self.assertTrue(os.path.exists(os.path.join(out, "session", "turn_002.prompt.txt")))


class TestSessionTranscriptReplies(unittest.TestCase):
    """A read-only session answers in its messages: TURN NNN REPLY: {...}."""

    def test_replies_are_read_from_assistant_text_and_tool_inputs_only(self):
        with tempfile.TemporaryDirectory(dir=TMP) as out:
            os.makedirs(os.path.join(out, "session"))
            transcript = os.path.join(out, "agent.jsonl")
            with open(os.path.join(out, "session", "transcripts.txt"), "w") as handle:
                handle.write(transcript + "\n")
            lines = [
                {"type": "user", "message": {"content": 'TURN 001 REPLY: {"command": "bad"}'}},
                {"type": "assistant", "message": {"content": [
                    {"type": "thinking", "thinking": 'TURN 001 REPLY: {"command": "draft"}'}]}},
                {"type": "assistant", "message": {"content": [
                    {"type": "text", "text": 'Done. TURN 001 REPLY: {"command": "ocr IMAGE"}'}]}},
                {"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "Bash",
                     "input": {"command": ': TURN 2 REPLY: {"done": true, "verdict": "NONE"}'}}]}},
            ]
            with open(transcript, "w", encoding="utf-8") as handle:
                handle.write("\n".join(json.dumps(line) for line in lines) + "\n")
            brain = llm.SessionLLM(out=out, poll=0.01, timeout=2)
            first = brain.complete([{"role": "user", "content": "STEP 1 of 3"}])
            second = brain.complete([{"role": "user", "content": "STEP 2 of 3"}])
            self.assertEqual(first["text"], '{"command": "ocr IMAGE"}')
            self.assertEqual(first["via"], "transcript")
            self.assertEqual(second["text"], '{"done": true, "verdict": "NONE"}')
            with open(os.path.join(out, "session", "turn_001.reply.txt")) as handle:
                self.assertEqual(handle.read().strip(), '{"command": "ocr IMAGE"}')
            with open(os.path.join(out, "session", "turn_001.prompt.txt")) as handle:
                self.assertIn("TURN 001 REPLY:", handle.read())

    def test_a_line_still_being_written_waits_for_its_end(self):
        with tempfile.TemporaryDirectory(dir=TMP) as out:
            os.makedirs(os.path.join(out, "session"))
            transcript = os.path.join(out, "agent.jsonl")
            with open(os.path.join(out, "session", "transcripts.txt"), "w") as handle:
                handle.write(transcript + "\n")
            line = json.dumps({"type": "assistant", "message": {"content": [
                {"type": "text", "text": 'TURN 001 REPLY: {"command": "ocr IMAGE"}'}]}})
            with open(transcript, "w", encoding="utf-8") as handle:
                handle.write(line[:30])  # half a line
            brain = llm.SessionLLM(out=out, poll=0.01, timeout=0.1)
            brain.turn = 1
            brain._scan()
            self.assertNotIn(1, brain._said)
            with open(transcript, "a", encoding="utf-8") as handle:
                handle.write(line[30:] + "\n")
            brain._scan()
            self.assertEqual(brain._said[1], '{"command": "ocr IMAGE"}')
