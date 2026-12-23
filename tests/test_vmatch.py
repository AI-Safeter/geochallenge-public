import importlib.util
import os
import random
import tempfile
import unittest
from unittest import mock

from geochallenge.clues.vmatch import match, relative_stats, verdict

CACHE_TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         ".cache", "tmp")
opencv = unittest.skipUnless(importlib.util.find_spec("cv2"), "needs OpenCV")


class TestVerdict(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(verdict(0), "noise")
        self.assertEqual(verdict(17), "noise")
        self.assertEqual(verdict(18), "weak")
        self.assertEqual(verdict(29), "weak")
        self.assertEqual(verdict(30), "candidate")
        self.assertEqual(verdict(100), "candidate")

    def test_relative_stats(self):
        median, mad, zs = relative_stats([10, 10, 10, 10, 100])
        self.assertEqual(median, 10.0)
        self.assertEqual(mad, 0.0)
        self.assertEqual(zs[:4], [0.0, 0.0, 0.0, 0.0])
        self.assertGreater(zs[4], 2)  # a lone high score still stands out


@opencv
class TestMatch(unittest.TestCase):
    def _images(self, tmp):
        from PIL import Image
        rng = random.Random(7)
        textured = Image.new("RGB", (240, 180))
        textured.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256))
                          for _ in range(240 * 180)])
        query = os.path.join(tmp, "query.png")
        blank = os.path.join(tmp, "blank.png")
        textured.save(query)
        Image.new("RGB", (240, 180), (255, 255, 255)).save(blank)
        return query, blank

    def test_self_is_candidate_and_blank_is_noise(self):
        os.makedirs(CACHE_TMP, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as tmp:
            query, blank = self._images(tmp)
            rows = match(query, [query, blank], backend="sift")
        self.assertEqual(rows[0]["image"], query)
        self.assertEqual(rows[0]["verdict"], "candidate")
        self.assertEqual(rows[0]["backend"], "sift")
        self.assertGreaterEqual(rows[0]["inliers"], 30)
        self.assertEqual(rows[-1]["image"], blank)
        self.assertEqual(rows[-1]["verdict"], "noise")

    def test_falls_back_to_sift_when_learned_backends_fail(self):
        from geochallenge.clues import vmatch
        os.makedirs(CACHE_TMP, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as tmp:
            query, _blank = self._images(tmp)
            with mock.patch.object(vmatch, "_vpr_dense_match",
                                   return_value={"error": "no vpr"}), \
                    mock.patch("geochallenge.clues.deepmatch.score_many",
                               return_value={"error": "no venv"}):
                rows = vmatch.match(query, [query], backend="auto")
        self.assertEqual(rows[0]["backend"], "sift")
        self.assertEqual(rows[0]["verdict"], "candidate")


@opencv
class TestQueryIsolation(unittest.TestCase):
    def _image(self, path, seed):
        from PIL import Image
        rng = random.Random(seed)
        image = Image.new("RGB", (160, 120))
        image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256))
                       for _ in range(160 * 120)])
        image.save(path)

    def test_two_queries_back_to_back_through_match(self):
        os.makedirs(CACHE_TMP, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE_TMP) as tmp:
            ref, q1, q2 = (os.path.join(tmp, name)
                           for name in ("ref.png", "q1.png", "q2.png"))
            self._image(ref, 3)
            self._image(q1, 3)  # same content as ref: strong match
            self._image(q2, 2)  # different content: no match
            first = match(q1, [ref], backend="sift")
            other = match(q2, [ref], backend="sift")
            again = match(q1, [ref], backend="sift")
        self.assertEqual(again, first)  # no cross-query contamination
        self.assertGreater(first[0]["inliers"], other[0]["inliers"])

    def test_two_stage_switches_a_borrowed_session(self):
        from geochallenge.clues import vmatch
        switched = []

        class FakeSession:
            def __init__(self, query):
                self.query = query

            def set_query(self, query):
                switched.append(query)
                self.query = query

            def vpr(self, images):
                return {"similarities": [0.5 for _ in images], "device": "cpu"}

            def roma(self, images):
                return {"results": [{"image": path, "points": [[0, 0, 0, 0]] * 10,
                                     "confidence": [1.0] * 10, "size": [100, 100]}
                                    for path in images], "device": "cpu"}

        session = FakeSession("q1.jpg")
        with mock.patch.object(vmatch, "_query_frame", return_value=(100, 100, None)):
            vmatch._vpr_two_stage("q2.jpg", ["img.jpg"], backend="roma",
                                  session=session)
        self.assertEqual(switched, ["q2.jpg"])


class TestDeepmatchEnv(unittest.TestCase):
    def test_ensure_env_is_repo_local(self):
        from geochallenge.clues import deepmatch
        from geochallenge.util import PROJECT_ROOT
        self.assertEqual(deepmatch.VENV, os.path.join(PROJECT_ROOT, ".cache", "venv"))
        with mock.patch.object(deepmatch, "ready", return_value=False), \
                mock.patch.object(deepmatch.subprocess, "run") as run, \
                mock.patch("builtins.open", mock.mock_open()):
            self.assertEqual(deepmatch.ensure_env(install=True), {"ok": True})
        pip_command = run.call_args_list[1][0][0]
        self.assertIn("--cache-dir", pip_command)
        self.assertIn(deepmatch.PIP_CACHE, pip_command)

    def test_missing_env_never_installs_silently(self):
        from geochallenge.clues import deepmatch
        with mock.patch.object(deepmatch, "ready", return_value=False), \
                mock.patch.object(deepmatch.subprocess, "run") as run, \
                mock.patch.dict(os.environ, {"GEOCHAL_AUTO_INSTALL": ""}):
            reply = deepmatch.ensure_env()
        run.assert_not_called()
        self.assertIn("setup.sh", reply["error"])

    def test_worker_env_keeps_weights_in_repo(self):
        from geochallenge.clues import deepmatch
        env = deepmatch.worker_env()
        for key in ("TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME"):
            self.assertEqual(env[key], deepmatch.CACHE_ROOT)

    def test_score_many_parses_worker_json(self):
        from geochallenge.clues import deepmatch
        worker = mock.Mock()
        worker.request.side_effect = [
            {"ok": True, "device": "cpu"},
            {"results": [{"image": "a.jpg", "inliers": 5, "matches": 9}]},
            {"ok": True},
        ]
        with mock.patch.object(deepmatch, "ensure_env", return_value={"ok": True}), \
                mock.patch.object(deepmatch, "Worker", return_value=worker):
            result = deepmatch.score_many("q.jpg", ["a.jpg"])
        self.assertEqual(result["results"][0]["inliers"], 5)
        self.assertEqual(result["device"], "cpu")


class TestTwoStage(unittest.TestCase):
    def test_budget_keeps_top_combined(self):
        from geochallenge.clues import vmatch
        inliers = {"a.jpg": 10, "b.jpg": 30, "c.jpg": 20}

        def fake_feats(path, max_side=1200):
            return (path, path)

        def fake_score(query_feats, candidate_feats):
            return {"inliers": inliers[candidate_feats[0]], "matches": 1}

        selected = []

        class FakeSession:
            def score(self, images, progress=None):
                selected.append(list(images))
                return {"results": [{"image": path, "inliers": inliers[path]}
                                    for path in images], "device": "cpu"}

        with mock.patch.object(vmatch, "feats", fake_feats), \
                mock.patch.object(vmatch, "score", fake_score):
            result = vmatch.two_stage("q.jpg", ["a.jpg", "b.jpg", "c.jpg"],
                                      sky={"a.jpg": 0.0, "b.jpg": 0.0, "c.jpg": 1.0},
                                      deep_limit=2, backend="loftr",
                                      session=FakeSession())
        # SIFT z: -0.67 / 0.67 / 0.0; combined with sky sorts b, c above a.
        self.assertEqual(selected[0], ["b.jpg", "c.jpg"])
        self.assertEqual(result["rows"]["b.jpg"]["backend"], "loftr")
        self.assertIsNone(result["rows"]["a.jpg"]["z"])
        self.assertEqual(result["rows"]["a.jpg"]["sift_z"], -0.67)


class TestCli(unittest.TestCase):
    def test_parser_accepts_match_and_sweep(self):
        from geochallenge.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["match", "q.jpg", "a.jpg", "b.jpg"])
        self.assertEqual(args.command, "match")
        self.assertEqual(args.query, "q.jpg")
        self.assertEqual(args.images, ["a.jpg", "b.jpg"])
        self.assertEqual(args.backend, "auto")




@opencv
class TestDegenerateFits(unittest.TestCase):
    """OpenCV 5 USAC raises on degenerate point sets; the fits must return (None, None)."""

    def test_identical_points_do_not_raise(self):
        import numpy as np
        from geochallenge.clues.vmatch import fundamental_fit, homography_fit
        points = np.zeros((20, 2))
        self.assertEqual(fundamental_fit(points, points), (None, None))
        self.assertEqual(homography_fit(points, points), (None, None))


if __name__ == "__main__":
    unittest.main()
