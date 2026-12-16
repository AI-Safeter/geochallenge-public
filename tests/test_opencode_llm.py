"""The OpenCode brain wrapper: text parts become the reply, any tool use is reported."""
import json
import unittest
from unittest import mock

from geochallenge.agent.llm import OpenCodeLLM


def _events(*events):
    return mock.Mock(stdout="\n".join(json.dumps(event) for event in events),
                     stderr="", returncode=0)


class TestOpenCodeLLM(unittest.TestCase):
    def test_text_parts_are_the_reply(self):
        llm = OpenCodeLLM(model="opencode/x-free")
        done = _events({"type": "step_start", "part": {"type": "step-start"}},
                       {"type": "text", "part": {"type": "text", "text": '{"done": true}'}})
        with mock.patch("subprocess.run", return_value=done) as run:
            reply = llm.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(reply["text"], '{"done": true}')
        self.assertEqual(reply["tools_used"], [])
        self.assertIn("--model", run.call_args[0][0])

    def test_a_tool_the_brain_ran_is_reported(self):
        llm = OpenCodeLLM(model="opencode/x-free")
        done = _events({"type": "tool_use", "part": {"type": "tool", "tool": "read",
                                                     "state": {"status": "completed"}}},
                       {"type": "text", "part": {"type": "text", "text": "answer"}})
        with mock.patch("subprocess.run", return_value=done), \
                mock.patch("sys.stderr") as stderr:
            reply = llm.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(reply["tools_used"], ["read"])
        written = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("ran tools ['read']", written)


if __name__ == "__main__":
    unittest.main()
