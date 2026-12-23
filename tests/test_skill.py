"""The agent skill: its launcher, and that what SKILL.md and the plugin files say is true."""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from geochallenge.cli import build_parser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL = os.path.join(ROOT, "skills", "geolocate")
ELSEWHERE = "/opt/homebrew/bin:/usr/local/bin"  # searched by the launcher too


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return handle.read()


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
                build_parser().parse_args(shlex.split(line))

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
        for name in ("sh", "dirname", "rm", "mkdir", "chmod"):  # no uv, no python3 of this computer
            os.makedirs(self.tools, exist_ok=True)
            os.symlink(shutil.which(name), os.path.join(self.tools, name))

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

    def run_it(self, *words, **more):
        done = subprocess.run(["sh", self.launcher, *words], text=True, timeout=30, cwd=self.here,
                              env={"PATH": self.tools, "HOME": self.home, **more},
                              capture_output=True)
        return (json.loads(done.stdout) if done.stdout else done.returncode), done.stderr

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

    @unittest.skipIf(shutil.which("uv", path=ELSEWHERE), "its uv would be found")
    def test_what_it_cannot_do_is_told(self):
        self.write(os.path.join(self.tools, "python3"), "#!/bin/sh\n"
                   '[ "$2" = -c ] && exit 0\necho no ensurepip >&2; exit 1\n')
        answer, told = self.run_it("ping")
        self.assertIn("no ensurepip", told)
        self.write(os.path.join(self.tools, "python3"),  # an old one
                   f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c "import sys; '
                   'sys.version_info = (3, 9); exec(sys.argv[1])" "$3"\n')
        old, why = self.run_it("ping")
        self.assertIn("Python 3.10", why)
        self.assertTrue(answer and old)  # exit codes


if __name__ == "__main__":
    unittest.main()
