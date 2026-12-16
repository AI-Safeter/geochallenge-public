"""Linked venvs start by their real path (2026-12-13: the venvs moved to WSL's Linux disk,
behind links in .cache; a Python started through the link keeps the D: path in sys.path
and imported torch + transformers in 14-18 s, by the real path in 2.9 s)."""
import os
import tempfile
import unittest
from unittest import mock

from geochallenge import util


class TestVenvPaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = os.path.join(self.tmp.name, "cache")
        os.makedirs(self.cache)
        self.real = {}
        for name in ("venv", "venv_vlm", "venv_ocr", "venv_geo"):
            real = os.path.join(self.tmp.name, "linux_disk", name)
            os.makedirs(os.path.join(real, "bin"))
            open(os.path.join(real, "bin", "python"), "w").close()
            os.symlink(real, os.path.join(self.cache, name))
            self.real[name] = os.path.join(real, "bin", "python")

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_linked_venv_resolves_to_its_real_interpreter(self):
        with mock.patch.object(util, "CACHE_ROOT", self.cache):
            self.assertEqual(util.venv_bin("venv_vlm"), self.real["venv_vlm"])

    def test_the_worker_launchers_use_the_real_interpreter(self):
        from geochallenge.clues import country, deepmatch, ocr
        with mock.patch.object(util, "CACHE_ROOT", self.cache):
            self.assertEqual(country.venv_python(), self.real["venv_vlm"])
            self.assertEqual(ocr.venv_python(), self.real["venv_ocr"])
            self.assertEqual(deepmatch.venv_python(), self.real["venv"])

    def test_prior_starts_the_terrain_venv_by_its_real_path(self):
        from geochallenge.agent.loop import Executor
        seen = []

        def fake_run(argv, **_kwargs):
            seen.append(argv[0])
            return mock.Mock(stdout='{"rows": []}', stderr="")
        with mock.patch.object(util, "CACHE_ROOT", self.cache), \
                mock.patch("subprocess.run", fake_run):
            Executor()._prior(["prior", "query.jpg"])
        self.assertEqual(seen, [self.real["venv_geo"]])


if __name__ == "__main__":
    unittest.main()
