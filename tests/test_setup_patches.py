"""setup.sh applies setup/patches/romatch-0.1.2-autocast-repr.patch.

romatch 0.1.2's matcher.py passes `str(f1_s) == "cuda"` (the whole feature tensor
formatted to text on every scale of every forward pass) where `str(f1_s.device)`
was meant; get_autocast_params ignores the argument, so the fix is score-neutral.
These tests read the installed source as text - no torch import.
"""
import glob
import os
import subprocess
import tempfile
import unittest

from geochallenge.util import PROJECT_ROOT

BAD = 'str(f1_s) == "cuda"'
GOOD = 'str(f1_s.device) == "cuda"'
PATCH = os.path.join(PROJECT_ROOT, "setup", "patches",
                     "romatch-0.1.2-autocast-repr.patch")
SETUP = os.path.join(PROJECT_ROOT, "setup.sh")


def installed_matchers():
    return sorted(glob.glob(os.path.join(
        PROJECT_ROOT, ".cache", "venv", "lib", "python*", "site-packages",
        "romatch", "models", "matcher.py")))


class TestSetupPatches(unittest.TestCase):
    def test_installed_matcher_has_no_tensor_repr_autocast(self):
        paths = installed_matchers()
        if not paths:
            self.skipTest("romatch not installed in .cache/venv")
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            self.assertNotIn(BAD, src,
                             f"{path} still formats the feature tensor with str()")
            self.assertIn(GOOD, src,
                          f"{path} lacks the patched str(...device) check")

    def test_patch_file_rewrites_bad_line_to_device_check(self):
        with open(PATCH, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        removed = [ln for ln in lines if ln.startswith("-") and not ln.startswith("---")]
        added = [ln for ln in lines if ln.startswith("+") and not ln.startswith("+++")]
        self.assertTrue(any(BAD in ln for ln in removed),
                        "patch does not remove the str(f1_s) == cuda line")
        self.assertTrue(any(GOOD in ln for ln in added),
                        "patch does not add the str(f1_s.device) == cuda line")

    def test_setup_sh_applies_the_patch(self):
        with open(SETUP, encoding="utf-8") as fh:
            setup = fh.read()
        self.assertIn("setup/patches/romatch-0.1.2-autocast-repr.patch", setup)
        self.assertIn("[patch] romatch autocast repr:", setup)
        self.assertIn("already applied", setup)

    def test_geochal_is_known_on_the_line_that_sources_the_environment(self):
        # an alias, as it was, holds from the next line on, and never in a script
        with open(SETUP, encoding="utf-8") as fh:
            setup = fh.read()
        start = setup.index("cat > .cache/env.sh <<ENV")
        block = setup[start:setup.index("\nENV\n", start) + 5]
        with tempfile.TemporaryDirectory(prefix="a folder ") as folder:
            python = os.path.join(folder, ".cache", "venv", "bin", "python")
            os.makedirs(os.path.dirname(python))
            with open(python, "w", encoding="utf-8") as fh:
                fh.write('#!/bin/sh\nprintf "<%s>" "$@"\n')
            os.chmod(python, 0o755)
            done = subprocess.run(
                ["bash", "-c", f'ROOT="$PWD"\n{block}\nsource .cache/env.sh && geochal ocr "a b"'],
                cwd=folder, capture_output=True, text=True, timeout=20)
            self.assertEqual((done.stdout, done.stderr), ("<-m><geochallenge><ocr><a b>", ""))
            # a terminal that has loaded the file of an older version, where it was an alias
            done = subprocess.run(
                ["bash", "--norc", "-i"], cwd=folder, capture_output=True, text=True, timeout=20,
                input="alias geochal='old -m geochallenge'\n"
                      "source .cache/env.sh\ngeochal ocr 'a b'\nexit\n",
                start_new_session=True)
        self.assertIn("<-m><geochallenge><ocr><a b>", done.stdout, done.stderr)


if __name__ == "__main__":
    unittest.main()
