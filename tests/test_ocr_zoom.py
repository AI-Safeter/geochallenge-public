"""OCR zoom pass: regions around small text lines and merging of zoom readings."""
import unittest

from geochallenge.clues.ocr_worker import merge_zoom, zoom_regions


def _item(text, conf, box, zoom=False):
    item = {"text": text, "conf": conf, "script": "latin", "language": None,
            "head": "v6", "box": box}
    if zoom:
        item["zoom"] = True
    return item


class TestZoomRegions(unittest.TestCase):
    def test_small_lines_get_a_region_large_ones_do_not(self):
        regions = zoom_regions([(100, 100, 160, 110), (0, 0, 900, 300)], 1000, 1000)
        self.assertEqual(len(regions), 1)
        x0, y0, x1, y1 = regions[0]
        self.assertTrue(x0 < 100 and y0 < 100 and x1 > 160 and y1 > 110)

    def test_neighbouring_lines_merge_and_count_first(self):
        boxes = [(100, 100, 160, 110), (100, 118, 150, 128),   # two lines of one sign
                 (800, 800, 840, 810)]                         # a lone line far away
        regions = zoom_regions(boxes, 1000, 1000)
        self.assertEqual(len(regions), 2)
        self.assertLessEqual(regions[0][1], 100)               # merged sign region first
        self.assertGreaterEqual(regions[0][3], 128)

    def test_region_stays_inside_the_image(self):
        (region,) = zoom_regions([(0, 0, 30, 8)], 200, 200)
        self.assertEqual(region[:2], (0, 0))

    def test_limit(self):
        boxes = [(i * 100, 500, i * 100 + 20, 505) for i in range(9)]
        self.assertEqual(len(zoom_regions(boxes, 1000, 1000, limit=2)), 2)


class TestMergeZoom(unittest.TestCase):
    def test_new_line_is_added(self):
        items = [_item("To ZdumbalnK", 0.75, [1212, 815, 1270, 847])]
        merge_zoom(items, [_item("Hafsov dumbaln. K.", 0.76, [1150, 800, 1300, 860], zoom=True)])
        self.assertEqual([i["text"] for i in items], ["To ZdumbalnK", "Hafsov dumbaln. K."])

    def test_full_frame_reading_is_never_replaced(self):
        items = [_item("To ZdumbalnK", 0.75, [1212, 815, 1270, 847])]
        merge_zoom(items, [_item("ZdumbalnK.", 0.9, [1212, 815, 1270, 847], zoom=True)])
        self.assertEqual(items[0]["text"], "To ZdumbalnK")

    def test_codes_and_repeats_are_dropped(self):
        items = [_item("To ZdumbalnK", 0.75, [1212, 815, 1270, 847])]
        merge_zoom(items, [_item("XK7 302", 0.73, [1, 1, 9, 9], zoom=True),
                           _item("to zdumbalnk", 0.8, [1, 1, 9, 9], zoom=True),
                           _item("Hesov Zdumbaln.K.", 0.76, [1, 1, 9, 9], zoom=True),
                           _item("Hesov  Zdumbaln K", 0.7, [1, 1, 9, 9], zoom=True)])
        self.assertEqual([i["text"] for i in items], ["To ZdumbalnK", "Hesov Zdumbaln.K."])


class TestOcrCache(unittest.TestCase):
    def test_second_read_of_the_same_bytes_uses_the_cache(self):
        import os
        import tempfile
        from unittest import mock
        from geochallenge.clues import ocr as ocr_module
        reply = {"results": [{"image": "x", "items": [{"text": "Hafsov"}], "lines": ["Hafsov"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "a.jpg")
            with open(image, "wb") as handle:
                handle.write(b"same bytes")
            session = mock.MagicMock()
            session.__enter__.return_value.read.return_value = reply
            with mock.patch.object(ocr_module, "OcrSession", return_value=session) as make, \
                    mock.patch("geochallenge.util.cache_dir", return_value=tmp):
                first = ocr_module.ocr(image)
                second = ocr_module.ocr(image)
            self.assertEqual(make.call_count, 1)
            self.assertEqual(first["lines"], second["lines"])


if __name__ == "__main__":
    unittest.main()
