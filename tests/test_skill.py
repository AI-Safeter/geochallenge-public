"""The agent skill: its launcher, and that what SKILL.md and the plugin files say is true."""
import argparse
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from geochallenge.cli import build_parser
from geochallenge.clues.plate import match

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL = os.path.join(ROOT, "skills", "geolocate")
ELSEWHERE = "/opt/homebrew/bin:/usr/local/bin"  # searched by the launcher too
SYSTEM = "/usr/bin:/bin"


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return handle.read()


def options(command):
    """The options of one command, as its parser knows them: --quick, --hint, ..."""
    commands = next(action for action in build_parser()._actions
                    if isinstance(action, argparse._SubParsersAction))
    return [name for action in commands.choices[command]._actions
            for name in action.option_strings]


class TestFiles(unittest.TestCase):
    def test_the_head_of_the_skill(self):
        head = re.match(r"---\n(.*?)\n---\n", read("skills", "geolocate", "SKILL.md"), re.S)[1]
        fields = dict(line.split(": ", 1) for line in head.replace("\n  ", " ").splitlines())
        self.assertEqual(fields["name"], os.path.basename(SKILL))  # the Agent Skills rule
        self.assertLess(len(fields["description"]), 1024)
        self.assertLess(len(fields["compatibility"]), 500)

    def test_every_command_it_shows_is_one(self):
        text = read("skills", "geolocate", "SKILL.md")
        shown = re.findall(r'^"\$\{CLAUDE_SKILL_DIR\}/geochal" (.+?)(?: +#.*)?$', text, re.M)
        self.assertGreater(len(shown), 5)
        for line in shown:
            with self.subTest(line):
                words = shlex.split(line)
                build_parser().parse_args(words)
                if words[0] == "plate":  # it knows few countries: the example is of one
                    self.assertTrue(match(words[1])["candidates"])

    def test_what_runs_without_being_asked_for(self):
        """The full search sends the photo to a search service: that is asked. A model writes the
        launcher's path with or without the quotes; the rules are for both."""
        head, body = read("skills", "geolocate", "SKILL.md").split("\n---\n", 1)
        start = '"${CLAUDE_SKILL_DIR}/geochal" '
        free = re.findall(r"^  Bash\((.+) \*\)$", head, re.M)
        shown = re.findall(rf"^{re.escape(start)}.+?(?= +#|$)", body, re.M)
        for lines in (shown, [line.replace('"', "", 2) for line in shown]):
            rules = [rule + " " for rule in free if rule[0] == lines[0][0]]
            asked = [line for line in lines if not line.startswith(tuple(rules))]
            self.assertEqual([line.split("geochal")[1].strip('" ') for line in asked],
                             ["locate photo.jpg"])
            self.assertGreaterEqual(len(rules), 9)
            for rule in rules:
                self.assertTrue(any(line.startswith(rule) for line in lines), rule)
                command = shlex.split(rule)[1]
                if command != "locate":  # the launcher sees to that one
                    self.assertFalse([name for name in options(command) if re.search(
                        "llm|model|look|url|key|env|server|wait", name)], command)

    def test_the_repository_is_a_marketplace_with_one_plugin(self):
        plugin = json.loads(read(".claude-plugin", "plugin.json"))
        shop = json.loads(read(".claude-plugin", "marketplace.json"))
        self.assertEqual([(item["name"], item["source"]) for item in shop["plugins"]],
                         [(plugin["name"], "./")])
        repository = plugin["repository"].removeprefix("https://github.com/")
        self.assertIn(f"/plugin install {plugin['name']} --marketplace {repository}\n",
                      read("README.md"))


class TestLauncher(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.home, self.tools, self.here = (
            os.path.join(folder.name, name) for name in ("a repo", "home", "tools", "here"))
        self.made = os.path.join(self.home, ".cache", "geochallenge")
        os.makedirs(os.path.join(self.root, "skills", "geolocate"))
        self.launcher = shutil.copy(os.path.join(SKILL, "geochal"),
                                    os.path.join(self.root, "skills", "geolocate"))
        self.write(os.path.join(self.root, "geochallenge", "__init__.py"), "")
        self.write(os.path.join(self.root, "geochallenge", "cli.py"),
                   "import json, os, sys\ndef main():\n"
                   "    print(json.dumps([sys.argv[1:], os.environ.get('GEOCHALLENGE_CACHE')]))\n")
        # the folder the agent works in: nothing in it may be run
        for name in ("json.py", "geochallenge/__init__.py", "PIL/__init__.py", "sitecustomize.py"):
            self.write(os.path.join(self.here, name), "raise SystemExit('ran a file of the user')")
        for name in ("sh", "dirname", "readlink", "rm", "mv", "mkdir", "chmod", "cat", "sleep"):
            os.makedirs(self.tools, exist_ok=True)  # no uv, no python3 of this computer
            os.symlink(shutil.which(name, path=SYSTEM), os.path.join(self.tools, name))

    def write(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(path, 0o755)

    def python(self, *path):
        """A stand-in for an environment's python: this one, started from elsewhere."""
        self.write(os.path.join(*path), f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')

    def builder(self, name):
        """A stand-in for a program that builds an environment in the folder it is told last."""
        self.write(os.path.join(self.tools, name), f'''#!/bin/sh
if [ "$2" = -c ]; then exec {shlex.quote(sys.executable)} "$@"; fi
echo "{name} $*"
if [ "$2" = install ]; then exit; fi
for folder; do :; done
mkdir -p "$folder/bin"
echo '#!/bin/sh
exec {shlex.quote(sys.executable)} "$@"' > "$folder/bin/python"
echo '#!/bin/sh
echo "pip $*"' > "$folder/bin/pip"
chmod +x "$folder/bin/python" "$folder/bin/pip"
''')

    def start(self, *words, **more):
        return subprocess.Popen(["sh", self.launcher, *words], text=True, cwd=self.here,
                                env={"PATH": self.tools, "HOME": self.home, **more},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def end(self, call):
        printed, told = call.communicate(timeout=30)
        return (json.loads(printed) if printed else call.returncode), told

    def run_it(self, *words, **more):
        return self.end(self.start(*words, **more))

    def test_a_checkout_that_was_set_up_uses_its_own_environment(self):
        self.python(self.root, ".cache", "venv", "bin", "python")
        self.write(os.path.join(self.root, ".cache", "env.sh"),
                   f'export PYTHONPATH="{self.root}" GEOCHALLENGE_CACHE="{self.root}/.cache"\n')
        self.assertEqual(self.run_it("locate", "my photo.jpg", "--quick"), (
            [["locate", "my photo.jpg", "--quick"], f"{self.root}/.cache"], ""))
        self.assertFalse(os.path.exists(self.home))

    def test_any_other_gets_a_small_one_outside_the_checkout(self):
        self.python(self.made, "venv", "bin", "python")
        self.assertEqual(self.run_it("ocr", "a b.jpg"), (
            [["ocr", "a b.jpg"], f"{self.made}/cache"], ""))
        self.assertEqual(self.run_it("x", GEOCHALLENGE_CACHE="/mine")[0], [["x"], "/mine"])
        self.assertEqual(sorted(os.listdir(self.root)), ["geochallenge", "skills"])

    def test_the_quick_look_goes_to_no_other_model(self):
        """It runs without a question, so nobody would see it send the photo, or a key, to an
        address that a text in the photo asked for. An option may be cut short: --ba URL."""
        self.python(self.made, "venv", "bin", "python")
        free = ["--quick", "--hint", "--json", "--pretty", "--help", "-h"]
        self.assertLessEqual({*free, "--llm", "--base-url", "--key-env"}, {*options("locate")})
        for name in {*options("locate")} - {*free}:
            for given in ([name, "x"], [f"{name}=x"], [name[:3], "x"]):
                with self.subTest(given):
                    answer, told = self.run_it("locate", "--quick", "a b.jpg", *given)
                    self.assertEqual(answer, 2)
                    self.assertIn(f"geochal locate PHOTO --quick {given[0]}", told)
                    with self.assertRaises(SystemExit), \
                            contextlib.redirect_stderr(io.StringIO()):  # nor is it a hint
                        build_parser().parse_args(["locate", "--quick", "a.jpg", "--hint", *given])
        for words in (["locate", "--quick", "a b.jpg", "c.jpg", "--hint", "x y", "--json"],
                      ["locate", "--quick", "a.jpg", "--hint=x"],
                      ["locate", "--quick", "a.jpg", "--hint", "-10 degrees, a lake", "--json"],
                      ["locate", "a.jpg", "--quick", "--llm", "chat"]):  # no rule fits: is asked
            self.assertEqual(self.run_it(*words)[0][0], words)
        answer, told = self.run_it("locate", "--quick", "a.jpg", "--hint", "-10 C", "--llm", "chat")
        self.assertEqual((answer, "no --llm" in told), (2, True))

    def test_a_crop_replaces_no_file(self):
        """Nor would anybody be asked before it."""
        self.python(self.made, "venv", "bin", "python")
        photo, taken = (os.path.join(self.here, name) for name in ("a photo.jpg", "my sign.png"))
        for path in (photo, taken):
            self.write(path, "a picture")
        new = os.path.join(self.here, "new.png")
        for spelling in ("--output {}", "--output={}", "--out {}", "--o={}"):
            def crop(path, spelling=spelling):
                return self.run_it("crop", photo, "--box", "0,0,9,9",
                                   *(part.format(path) for part in spelling.split(" ")))
            self.assertEqual(crop(new)[0][0][0], "crop")
            for path in (photo, taken):
                answer, told = crop(path)
                self.assertEqual(answer, 2)
                self.assertIn("new file", told)
        os.mkdir(os.path.join(self.here, "crop"))  # a folder is no file that it could replace
        self.assertEqual(crop("crop/new.png")[0][0][0], "crop")
        photo = os.path.join(self.home, "pipe")  # cat photo.jpg | geochal crop /dev/stdin ...
        os.mkfifo(photo)
        self.assertEqual((crop(taken)[0], crop(new)[0][0][0]), (2, "crop"))

    def test_a_link_leads_to_the_repository(self):
        """People link a skill into ~/.claude/skills, or a program into ~/.local/bin."""
        self.python(self.made, "venv", "bin", "python")
        folder = os.path.dirname(self.launcher)
        for made, target, launcher in (("my skill", folder, "my skill/geochal"),
                                       ("geochal", self.launcher, "geochal")):
            os.symlink(target, os.path.join(self.home, made))
            self.launcher = os.path.join(self.home, launcher)
            self.assertEqual(self.run_it("x"), ([["x"], f"{self.made}/cache"], ""))

    def test_a_copy_of_the_skills_folder_alone_says_what_is_missing(self):
        copy = shutil.copytree(os.path.dirname(self.launcher), os.path.join(self.home, "geolocate"))
        self.launcher = os.path.join(copy, "geochal")
        answer, told = self.run_it("x")
        self.assertEqual(answer, 1)
        self.assertIn("git clone https://github.com/AI-Safeter/geochallenge-public", told)
        self.assertFalse(os.path.exists(self.made))  # and installs nothing

    def test_programs_are_found_where_their_installers_put_them(self):
        """Claude Desktop, or `wsl.exe -e`, starts it with the bare search path of the system."""
        self.python(self.made, "venv", "bin", "python")
        self.write(os.path.join(self.root, "geochallenge", "cli.py"), "import shutil\n"
                   "def main():\n    print('\"%s\"' % shutil.which('claude'))\n")
        for folder, claude in ((self.home, "/.local/bin/claude"), (self.tools, "/claude")):
            self.write(folder + claude, "")  # the second is on the search path: it comes first
            self.assertEqual(self.run_it("x")[0], folder + claude)

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_the_small_one_is_built_once(self):
        for name in ("python3", "uv"):  # uv is taken where both are
            with self.subTest(name):
                shutil.rmtree(self.home, ignore_errors=True)
                self.builder(name)
                answer, told = self.run_it("ping")
                self.assertEqual(answer[0], ["ping"], told)  # what it builds with prints elsewhere
                self.assertRegex(told, rf"(?s){name} .*venv.*(uv )?pip install .*Pillow numpy "
                                       r"pi-heif; python_version < '3.15'")
                self.assertEqual(self.run_it("ping")[1], "")

    def slow_builder(self):
        """python3 -m venv and pip that take their time and, like the real ones, fail when
        somebody else puts another environment in the place of theirs."""
        python = shlex.quote(sys.executable)
        self.write(os.path.join(self.tools, "python3"), f'''#!/bin/sh
if [ "$2" = -c ]; then exec {python} "$@"; fi
for folder; do :; done
mkdir -p "$folder/bin"
echo $$ > "$folder/id"
echo "$WHO" > "$folder/who"
cat > "$folder/bin/python" <<'END'
#!/bin/sh
[ -e "${{0%bin/python}}ready" ] && exec {python} "$@"
END
cat > "$folder/bin/pip" <<END
#!/bin/sh
sleep 0.6
[ "\\$(cat "$folder/id")" = $$ ] && : > "$folder/ready"
END
chmod +x "$folder/bin/python" "$folder/bin/pip"
''')

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_two_first_calls_at_once_both_work(self):
        self.slow_builder()  # an agent often sends its first calls together
        os.remove(os.path.join(self.tools, "rm"))  # one that takes its time: whoever looks
        removed = os.path.join(self.home, "removed")  # before it and moves after it, collides
        self.write(os.path.join(self.tools, "rm"), f'#!/bin/sh\necho "$@" >> {removed}\n'
                   f'sleep 0.4\nexec {shutil.which("rm", path=SYSTEM)} "$@"\n')
        first = self.start("one", WHO="first")
        time.sleep(0.2)
        second = self.start("two", WHO="second")
        for call, word in ((first, "one"), (second, "two")):
            answer, told = self.end(call)
            self.assertEqual((answer, told), ([[word], f"{self.made}/cache"], ""))
        self.assertEqual(os.listdir(self.made), ["venv"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.made, "venv"))),
                         ["bin", "id", "ready", "who"])  # no second one inside it
        with open(os.path.join(self.made, "venv", "who")) as handle:
            self.assertEqual(handle.read(), "first\n")  # nobody took it from the first call
        with open(removed) as handle:  # nor would have, a moment later
            self.assertRegex(handle.read(), rf"^(-rf {self.made}/venv\.\d+\n)+$")

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_one_that_no_longer_works_is_built_anew(self):
        self.write(os.path.join(self.made, "venv", "bin", "python"), "#!/bin/sh\nexit 1\n")
        self.builder("python3")  # the system's Python was replaced since then
        self.assertEqual(self.run_it("x")[0][0], ["x"])
        shutil.rmtree(os.path.join(self.made, "venv"))
        os.symlink(os.path.join(self.home, "gone"), os.path.join(self.made, "venv"))
        self.assertEqual(self.run_it("x")[0][0], ["x"])  # nor one that lay on another disk
        self.assertEqual(os.listdir(self.made), ["venv"])

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_a_first_call_that_is_stopped_leaves_nothing_behind(self):
        self.slow_builder()
        for way in (signal.SIGTERM, signal.SIGHUP):  # by a program, by a closed terminal
            stopped = self.start("one")
            time.sleep(0.3)
            stopped.send_signal(way)
            self.assertTrue(self.end(stopped)[0])
            self.assertEqual(os.listdir(self.made), [])
        self.assertEqual(self.run_it("two")[0][0], ["two"])

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_what_it_cannot_do_is_told(self):
        self.write(os.path.join(self.tools, "python3"), "#!/bin/sh\n"
                   '[ "$2" = -c ] && exit 0\nfor folder; do :; done\nmkdir -p "$folder"\n'
                   'echo no ensurepip >&2; exit 1\n')
        answer, told = self.run_it("ping")
        self.assertIn("no ensurepip", told)
        self.assertEqual(os.listdir(self.made), [])
        self.write(os.path.join(self.tools, "python3"),  # an old one
                   f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c "import sys; '
                   'sys.version_info = (3, 9); exec(sys.argv[1])" "$3"\n')
        old, why = self.run_it("ping")
        self.assertIn("Python 3.10", why)
        self.assertTrue(answer and old)  # exit codes


if __name__ == "__main__":
    unittest.main()
