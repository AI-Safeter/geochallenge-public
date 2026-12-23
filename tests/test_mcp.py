"""`geochal mcp`: the tools for programs that speak the Model Context Protocol. Offline: the
commands that really run here only read tables, the others are stand-ins."""
import contextlib
import io
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from geochallenge import cli, mcp
from geochallenge.util import PROJECT_ROOT

META = "io.modelcontextprotocol/"
MODERN = {META + "protocolVersion": "2026-07-28", META + "clientCapabilities": {}}


def program(code):
    """Stands in for `geochal`: runs ``code``, the tool's words in sys.argv."""
    return mock.patch.object(mcp, "PROGRAM", [sys.executable, "-c", code])


class Client:
    """The server on a thread, spoken to one message at a time."""

    def __init__(self, options=()):
        self.asked, self.told, self.number = queue.Queue(), queue.Queue(), 0
        self.thread = threading.Thread(target=mcp.serve, daemon=True, args=(
            iter(self.asked.get, None), self, options))
        self.thread.start()

    def write(self, text):
        assert text.endswith("\n") and text.count("\n") == 1, text  # one message, one line
        self.told.put(json.loads(text))

    def flush(self):
        pass

    def send(self, line):
        self.asked.put(line if isinstance(line, str) else json.dumps({"jsonrpc": "2.0", **line}))

    def ask(self, method, params=None):
        self.number += 1
        self.send({"id": self.number, "method": method, "params": params or {}})
        return self.number

    def hear(self, seconds=20):
        return self.told.get(timeout=seconds)

    def reply(self, method, params=None):
        number, message = self.ask(method, params), self.hear()
        assert message["id"] == number, message
        return message

    def call(self, name, **given):
        return self.reply("tools/call", {"name": name, "arguments": given})["result"]

    def close(self):
        self.asked.put(None)
        self.thread.join(20)
        return not self.thread.is_alive()


class ServerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        cache = mock.patch.dict(os.environ, {"GEOCHALLENGE_CACHE": self.folder})
        cache.start()
        self.addCleanup(cache.stop)
        self.client = Client()
        self.addCleanup(self.client.close)

    def file(self, name="photo.jpg"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as handle:
            handle.write(b"x")
        return path


class TestProtocol(ServerTest):
    def test_a_client_of_today_names_its_version_in_every_request(self):
        result = self.client.reply("server/discover", {"_meta": MODERN})["result"]
        self.assertIn("2026-07-28", result["supportedVersions"])
        self.assertEqual(result["capabilities"], {"tools": {}})
        self.assertEqual((result["resultType"], result["cacheScope"]), ("complete", "public"))
        self.assertGreaterEqual(result["ttlMs"], 0)
        self.assertEqual(result["_meta"][META + "serverInfo"]["name"], "geochallenge")
        self.assertIn("still open", result["instructions"])  # no help in a running game round
        self.assertLess(len(result["instructions"]), 2000)  # some clients cut there
        old = {**MODERN, META + "protocolVersion": "1900-01-01"}
        for params, code in (({"_meta": old}, -32022),
                             ({"_meta": {META + "protocolVersion": "2026-07-28"}}, -32602)):
            self.assertEqual(self.client.reply("tools/list", params)["error"]["code"], code)
        self.assertEqual(self.client.reply("tools/list", {"_meta": {
            **MODERN, META + "protocolVersion": "1900-01-01"}})["error"]["data"], {
                "supported": ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26",
                              "2024-11-05"], "requested": "1900-01-01"})

    def test_an_older_client_shakes_hands_first(self):
        for asked, given in (("2025-06-18", "2025-06-18"), ("2024-11-05", "2024-11-05"),
                             ("2030-01-01", "2025-11-25"), (None, "2025-11-25")):
            result = self.client.reply("initialize", {
                "protocolVersion": asked, "capabilities": {}, "clientInfo": {}})["result"]
            self.assertEqual(result["protocolVersion"], given)
            self.assertEqual(result["capabilities"], {"tools": {}})
            self.assertEqual(result["serverInfo"]["name"], "geochallenge")
            self.assertNotIn("resultType", result)  # a field of the new versions
        self.client.send({"method": "notifications/initialized"})  # gets no answer
        self.assertEqual(self.client.reply("ping")["result"], {})

    def test_what_is_no_request_is_refused_and_the_server_goes_on(self):
        for line, code in (("{not json", -32700), ('["a", "batch"]', -32600), ('"text"', -32600),
                           ('{"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": [1]}',
                            -32602),
                           ('{"jsonrpc": "2.0", "id": 5, "method": "resources/list"}', -32601),
                           ('{"jsonrpc": "2.0", "id": null, "method": "ping"}', -32600),
                           ('{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": '
                            '{"name": "rm", "arguments": {"path": "x"}}}', -32602)):
            self.client.send(line)
            self.assertEqual(self.client.hear()["error"]["code"], code, line)
        with mock.patch.object(mcp, "_tools", side_effect=OSError("disk full")):
            self.assertEqual(self.client.reply("tools/list")["error"], {
                "code": -32603, "message": "OSError: disk full"})
        self.client.send("\n")
        self.client.send({"method": "notifications/unheard_of"})
        self.assertEqual(self.client.reply("ping")["result"], {})

    def test_the_tools_describe_themselves(self):
        tools = self.client.reply("tools/list", {"_meta": MODERN})["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools], ["locate", "run"])
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertLessEqual(set(tool["inputSchema"]["required"]),
                                 set(tool["inputSchema"]["properties"]))
            self.assertLess(len(tool["description"]), 2000)
        self.assertIn("geocode-name", tools[1]["description"])
        self.assertIn("full installation", tools[0]["description"])  # quick=false

    def test_it_offers_what_the_readme_lists(self):
        with open(os.path.join(PROJECT_ROOT, "README.md"), encoding="utf-8") as handle:
            table = handle.read().split("\n| to find out | tools |\n")[1].split("\n\n")[0]
        left_out = {"look", "wise", "coverage"}  # `streetview` shows more; of no use; a self-test
        for key, missing in (("", left_out | {"lens"}), ("a key", left_out)):
            with mock.patch("geochallenge.providers.ris_lens.api_key", return_value=key), \
                    mock.patch("geochallenge.providers.ris_lens.uc_python", return_value=None):
                told = self.client.reply("tools/list")["result"]["tools"][1]["description"]
                listed = self.client.call("run", command="help")["content"][0]["text"]
            offered = set(re.search(r"commands [^:]*: (.*?)\.", told)[1].split(", "))
            self.assertEqual(set(re.findall(r"`([a-z-]+)`", table)) - offered, missing)
            self.assertEqual("`lens`" in told, bool(key))
            self.assertEqual(set(re.findall(r"^- \[\w+\] ([a-z-]+)", listed, re.M)), offered)
        for tool in mcp.MORE:  # each example is a command
            line = re.sub(r"\bL(AT|ON)\b", "1", tool.render("PHOTO", "a folder"))
            self.assertEqual(cli.build_parser().parse_args(shlex.split(line)).command, tool.name)


class TestRun(ServerTest):
    def test_a_command_really_runs(self):
        result = self.client.call("run", command="clues-to-countries --fact phone=+49")
        self.assertFalse(result["isError"])
        self.assertIn("Germany", result["content"][0]["text"])

    def test_no_file_of_the_folder_it_was_started_in_runs(self):
        for name in ("json.py", "geochallenge.py", "sitecustomize.py"):
            with open(self.file(name), "w", encoding="utf-8") as handle:
                handle.write("raise SystemExit('ran a file of the user')")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)
        with mock.patch.dict(os.environ):
            os.environ.pop("PYTHONPATH", None)  # "." of whoever runs the tests is this folder now
            self.assertFalse(self.client.call("run", command="word-hint colectivo")["isError"])

    def test_only_registered_commands_run(self):
        with mock.patch.object(mcp.subprocess, "Popen", side_effect=AssertionError("started")):
            for line in ("agent q.jpg --out o --text-only --llm 'command:touch x'",
                         "session start q.jpg --out o", "locate q.jpg", "mcp", "bash -c ls",
                         "osm --lat 1 --lon 2 ; ls", "geocode-name 'open quote", "", None, 7,
                         "lens q.jpg --out o --wait 300"):
                result = self.client.call("run", command=line)
                self.assertTrue(result["isError"], line)
                self.assertTrue(result["content"][0]["text"], line)

    def test_help_lists_the_commands_and_the_options_of_one(self):
        listed = self.client.call("run", command="help")
        self.assertFalse(listed["isError"])
        for told in ("geocode-name", "solve PHOTO --bbox", self.folder, "an --out of its own"):
            self.assertIn(told, listed["content"][0]["text"])
        self.assertIn("open `", listed["content"][0]["text"])
        self.assertNotIn("`look ", listed["content"][0]["text"])  # `run` has no such command
        for asked in ("osm --help", "help osm", " help  osm "):
            one = self.client.call("run", command=asked)
            self.assertFalse(one["isError"], one)
            self.assertIn("--radius", one["content"][0]["text"])

    def test_a_tool_that_only_an_assistant_is_offered(self):
        result = self.client.call("run", command="shadow --date 2024-06-21 --time 14:00 "
                                                 "--utc-offset 2 --bearing 0 --ratio 0.55")
        self.assertFalse(result["isError"], result)

    def test_what_is_wrong_with_the_words_is_a_result(self):
        """The model reads a result and mends it; a protocol error it may never see."""
        for command, more, why in (
                ("word-hint Cote d'Azur", {}, "double quotes"),
                ("word-hint pan", {"cwd": "/tmp"}, "unknown: cwd. run takes command"),
                ("word-hint " + "x" * 3_000_000, {}, "too long"),  # else a minute of splitting
                ("word-hint a\0b", {}, "null byte"), ("word-hint \ud800", {}, "surrogates")):
            result = self.client.call("run", command=command, **more)
            self.assertTrue(result["isError"], why)
            self.assertIn(why, result["content"][0]["text"])

    def test_a_failure_is_told_as_one(self):
        result = self.client.call("run", command="exif /nowhere/photo.jpg")
        self.assertTrue(result["isError"])
        self.assertIn("/nowhere/photo.jpg", result["content"][0]["text"])
        wrong = self.client.call("run", command="osm --lat north")  # argparse writes to stderr
        self.assertTrue(wrong["isError"])
        self.assertIn("invalid float value", wrong["content"][0]["text"])

    def test_a_long_result_is_cut_after_its_verdict(self):
        code = ("import json; print(json.dumps({'rows': ['r' * 50] * 900, "
                "'verdict': 'FOUND here'}))")
        with program(code):
            text = self.client.call("run", command="solve q.jpg --bbox 1,2,3,4")["content"][0][
                "text"]
        self.assertIn("FOUND here", text)
        self.assertLess(len(text), 7000)


class TestLocate(ServerTest):
    ECHO = "import json, sys; print(json.dumps(sys.argv[1:]))"

    def words(self, **given):
        with program(self.ECHO):
            result = self.client.call("locate", **given)
        self.assertFalse(result["isError"], result)
        return json.loads(result["content"][0]["text"])

    def test_the_words_of_the_command(self):
        first, second = self.file("a.jpg"), self.file("b c.jpg")
        self.assertEqual(self.words(photos=[first]), ["locate", first, "--quick"])
        self.assertEqual(self.words(photos=[first, second], hint="--out /etc", quick=False),
                         ["locate", first, second, "--hint=--out /etc"])

    def test_the_servers_own_options_go_with_every_call(self):
        client = Client(["--llm", "chat", "--model", "eyes"])
        self.addCleanup(client.close)
        photo = self.file()
        with program(self.ECHO):
            result = client.call("locate", photos=[photo])
        self.assertEqual(json.loads(result["content"][0]["text"]),
                         ["locate", photo, "--quick", "--llm", "chat", "--model", "eyes"])

    def test_photos_are_files_named_by_their_whole_path(self):
        photo = self.file()
        with mock.patch.object(mcp.subprocess, "Popen", side_effect=AssertionError("started")):
            for photos in (None, [], photo, [7], [os.path.relpath(photo)], [self.folder],
                           [photo, "/nowhere/x.jpg"], ["--llm=command:ls"]):
                result = self.client.call("locate", photos=photos)
                self.assertTrue(result["isError"], photos)
            self.assertIn("/nowhere/x.jpg", self.client.call(
                "locate", photos=["/nowhere/x.jpg"])["content"][0]["text"])
            for wrong in ({"hint": 7}, {"quick": "no"}, {"surprise": 1}):
                self.assertTrue(self.client.call("locate", photos=[photo], **wrong)["isError"])


class TestLongCalls(ServerTest):
    SLOW = ("import os, sys, time; print('step 3: solve', file=sys.stderr, flush=True); "
            "open(os.environ['GEOCHALLENGE_CACHE'] + '/pid', 'w').write(str(os.getpid())); "
            "time.sleep(60)")

    def started(self):
        path = os.path.join(self.folder, "pid")
        for _ in range(200):
            with contextlib.suppress(OSError, ValueError):
                with open(path, encoding="utf-8") as handle:
                    return int(handle.read())
            time.sleep(0.05)
        self.fail("the command never started")

    def ended(self, pid):
        for _ in range(200):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.05)
        os.kill(pid, signal.SIGKILL)
        return False

    def test_a_cancelled_call_ends_and_says_nothing_more(self):
        with program(self.SLOW):
            number = self.client.ask("tools/call", {"name": "run", "arguments": {
                "command": "solve q.jpg --bbox 1,2,3,4"}})
            pid = self.started()
            self.assertEqual(self.client.reply("ping")["result"], {})  # served meanwhile
            self.client.send({"method": "notifications/cancelled", "params": {"requestId": 99}})
            self.client.send({"method": "notifications/cancelled",
                              "params": {"requestId": number}})
            self.assertTrue(self.ended(pid))
        self.assertEqual(self.client.reply("ping")["result"], {})
        with self.assertRaises(queue.Empty):
            self.client.hear(0.5)

    def test_signs_of_life_for_a_client_that_wants_them(self):
        with program(self.SLOW), mock.patch.object(mcp, "BEAT_S", 0.3):
            self.client.ask("tools/call", {"name": "run", "_meta": {"progressToken": "t1"},
                                           "arguments": {"command": "solve q.jpg --bbox 1,2,3,4"}})
            beats = [self.client.hear() for _ in range(3)]
        self.assertEqual({beat["method"] for beat in beats}, {"notifications/progress"})
        self.assertEqual({beat["params"]["progressToken"] for beat in beats}, {"t1"})
        steps = [beat["params"]["progress"] for beat in beats]
        self.assertEqual(steps, sorted(set(steps)))  # it must grow
        self.assertIn("step 3: solve", beats[-1]["params"]["message"])

    def test_a_call_that_never_ends_is_ended(self):
        with program(self.SLOW), mock.patch.multiple(mcp, BEAT_S=0.3, LIMIT_S=0.5):
            result = self.client.call("run", command="solve q.jpg --bbox 1,2,3,4")
        self.assertTrue(result["isError"])
        self.assertIn("stopped", result["content"][0]["text"])
        self.assertTrue(self.ended(self.started()))

    def test_the_end_of_the_input_ends_everything(self):
        with program(self.SLOW):
            self.client.ask("tools/call", {"name": "run", "arguments": {
                "command": "solve q.jpg --bbox 1,2,3,4"}})
            pid = self.started()
            self.assertTrue(self.client.close())
            self.assertTrue(self.ended(pid))


class TestCommand(unittest.TestCase):
    def test_the_whole_program_writes_nothing_but_messages(self):
        lines = [{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": MODERN}}]
        done = subprocess.run([sys.executable, "-m", "geochallenge", "mcp"], text=True, timeout=60,
                              input="".join(json.dumps(line) + "\n" for line in lines),
                              capture_output=True, cwd=PROJECT_ROOT)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([json.loads(line)["id"] for line in done.stdout.splitlines()], [1, 2])

    def test_ctrl_c_ends_it_without_a_word(self):
        server = subprocess.Popen(
            [sys.executable, "-m", "geochallenge", "mcp"], cwd=PROJECT_ROOT, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            # what a shell starts in the background would not hear it
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        server.stdin.write('{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n')
        server.stdin.flush()
        self.assertIn("result", server.stdout.readline())
        server.send_signal(signal.SIGINT)
        self.assertEqual(server.communicate(timeout=20), ("", ""))
        self.assertEqual(server.returncode, 0)

    def test_options_after_two_dashes_are_those_of_locate(self):
        with mock.patch.object(mcp, "serve") as serve, self.assertRaises(SystemExit) as end:
            cli.main(["mcp", "--", "--llm", "chat", "--model", "eyes"])
        self.assertFalse(end.exception.code)
        self.assertEqual(serve.call_args.args[2], ["--llm", "chat", "--model", "eyes"])
        told = io.StringIO()
        with contextlib.redirect_stderr(told), self.assertRaises(SystemExit) as end:
            cli.main(["mcp", "--", "--lm", "chat"])  # said at the start, not at the first photo
        self.assertTrue(end.exception.code)


if __name__ == "__main__":
    unittest.main()
