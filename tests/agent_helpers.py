"""Fakes shared by the agent-loop tests (no GPU, no network). Not a test module: pytest
and unittest put tests/ on sys.path, so the test files import it by name."""
import json
import os
import shutil
import struct
import tempfile
import unittest
import unittest.mock


def text_for_numbers(exif, tag=7):
    """An EXIF block in which one GPS value of three numbers (7: the time) is marked as text. Some
    programs write such; Pillow reads it, but cannot write it."""
    block = exif.tobytes()
    numbers, text = struct.pack(">HHL", tag, 5, 3), struct.pack(">HHL", tag, 2, 24)
    assert block.count(numbers) == 1
    return block.replace(numbers, text)


def own_repository(folder):
    """``folder`` as `--llm claude` finds it from its second call on, without starting git."""
    os.makedirs(os.path.join(folder, ".git"), exist_ok=True)
    with open(os.path.join(folder, ".git", "HEAD"), "w") as handle:
        handle.write("ref: refs/heads/main\n")


class ScriptedLLM:
    """Fake brain: returns scripted replies and records the prompts.

    ``user_only`` records only the user message's text; ``wait_s`` reports that wait (s)
    with every reply."""

    def __init__(self, replies, wait_s=None, user_only=False):
        self.replies = list(replies)
        self.prompts = []
        self.wait_s = wait_s
        self.user_only = user_only

    def complete(self, messages, tools=None):
        self.prompts.append(messages[1]["content"] if self.user_only else messages)
        if not self.replies:
            raise AssertionError("script exhausted")
        reply = {"text": self.replies.pop(0), "backend": "scripted", "model": "fake"}
        if self.wait_s:
            reply["wait_s"] = self.wait_s
        return reply


def command(text):
    return json.dumps({"thought": "t", "command": text})


def done(verdict="LEAD", location=None):
    reply = {"thought": "done", "done": True, "verdict": verdict}
    if location is not None:
        reply["location"] = location
    return json.dumps(reply)


def trace(out):
    with open(os.path.join(out, "trace.jsonl")) as handle:
        return [json.loads(line) for line in handle]


class QueryCase(unittest.TestCase):
    """A temporary folder (under ``tmp_dir``, default the system's) with a query photo
    (self.image) and the agent's OUT (self.out, not created)."""

    tmp_dir = None

    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=self.tmp_dir)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.image = os.path.join(self.tmp, "query.jpg")
        with open(self.image, "wb") as handle:
            handle.write(b"query photo bytes")
        self.out = os.path.join(self.tmp, "agent")
        cache = unittest.mock.patch.dict(  # nothing is written to the checkout's own
            os.environ, {"GEOCHALLENGE_CACHE": os.path.join(self.tmp, "cache")})
        cache.start()
        self.addCleanup(cache.stop)
