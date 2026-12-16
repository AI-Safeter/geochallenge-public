"""The matcher worker's embedding cache: background writes and no decode for cached views."""
import os
import tempfile
import threading
import time
import unittest

import numpy as np

from geochallenge.clues.embedcache import VectorWriter, cache_file, save_vector, split_cached


class TestVectorWriter(unittest.TestCase):
    def test_a_put_does_not_wait_for_a_slow_disk(self):
        saved, gate = [], threading.Event()

        def slow_save(target, array):
            gate.wait(5)
            saved.append(target)
        writer = VectorWriter(slow_save)
        began = time.time()
        for index in range(5):
            writer.put(f"t{index}", np.zeros(3))
        self.assertLess(time.time() - began, 0.5)  # nothing written yet, nothing waited
        self.assertEqual(saved, [])
        gate.set()
        writer.flush()
        self.assertEqual(saved, [f"t{index}" for index in range(5)])

    def test_a_failed_save_does_not_stop_the_rest(self):
        saved = []

        def save(target, array):
            if target == "bad":
                raise OSError("disk full")
            saved.append(target)
        writer = VectorWriter(save)
        for target in ("a", "bad", "b"):
            writer.put(target, np.zeros(3))
        writer.flush()
        self.assertEqual(saved, ["a", "b"])

    def test_flush_with_nothing_queued_returns(self):
        self.assertTrue(VectorWriter(lambda target, array: None).flush())

    def test_flush_gives_up_after_its_timeout(self):
        # the worker's exit must stay under the parent's close timeout on a stalled disk
        gate = threading.Event()
        writer = VectorWriter(lambda target, array: gate.wait(5))
        writer.put("t", np.zeros(3))
        began = time.time()
        self.assertFalse(writer.flush(timeout=0.2))
        self.assertLess(time.time() - began, 1.0)
        gate.set()
        self.assertTrue(writer.flush(timeout=5))


class TestSplitCached(unittest.TestCase):
    def test_cached_views_are_not_decoded(self):
        memory = {"query.jpg": "Q"}
        disk = {"a.jpg": "A"}
        vectors, todo = split_cached(["query.jpg", "a.jpg", "b.jpg"], memory, disk.get)
        self.assertEqual(vectors, {0: "Q", 1: "A"})
        self.assertEqual(todo, [2])  # only b.jpg still needs a decode and a forward pass
        self.assertEqual(memory["a.jpg"], "A")  # a disk hit is kept in memory too

    def test_memory_is_read_before_the_disk(self):
        reads = []
        vectors, todo = split_cached(["a.jpg"], {"a.jpg": "M"},
                                     lambda path: reads.append(path) or "D")
        self.assertEqual((vectors, todo, reads), ({0: "M"}, [], []))


class TestCacheFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def test_a_changed_image_gets_a_new_cache_file(self):
        image = os.path.join(self.tmp, "view.jpg")
        open(image, "wb").write(b"x")
        first = cache_file(self.tmp, image)
        os.utime(image, (1_000_000, 1_000_000))
        self.assertNotEqual(cache_file(self.tmp, image), first)
        self.assertTrue(first.startswith(self.tmp) and first.endswith(".npy"))

    def test_a_saved_vector_loads_back_and_leaves_no_temporary_file(self):
        target = os.path.join(self.tmp, "v.npy")
        save_vector(target, np.arange(4, dtype=np.float32))
        np.testing.assert_array_equal(np.load(target), np.arange(4, dtype=np.float32))
        self.assertEqual(os.listdir(self.tmp), ["v.npy"])


if __name__ == "__main__":
    unittest.main()
