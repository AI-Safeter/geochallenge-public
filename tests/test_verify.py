import unittest

from geochallenge.clues.verify import (class_at, degenerate, structure_cells,
                                       structure_ids)


class TestVerifyMaths(unittest.TestCase):
    def test_structure_ids(self):
        names = ["wall", "sky", "building", "road", "pole", "grass"]
        self.assertEqual(structure_ids(names), {0, 2, 4})

    def test_class_at(self):
        flat = {"width": 100, "height": 50, "grid": [2, 1], "classes": [3, 7]}
        self.assertEqual(class_at(flat, 10, 10), 3)
        self.assertEqual(class_at(flat, 90, 10), 7)

    def test_structure_cells(self):
        self.assertEqual(structure_cells([(5, 5), (30, 30), (90, 90)], 100, 100), 3)
        self.assertEqual(structure_cells([(0, 0), (1, 1)], 100, 100), 1)
        self.assertEqual(structure_cells([], 100, 100), 0)

    def test_degenerate(self):
        self.assertTrue(degenerate([(x, 50) for x in range(20)]))        # horizon
        self.assertTrue(degenerate([(x, 2 * x + 3) for x in range(20)]))  # any line
        self.assertFalse(degenerate([(x, (x * 37) % 100) for x in range(30)]))
        self.assertTrue(degenerate([(1, 1)]))                            # too few

    def test_verify_cli_parser(self):
        from geochallenge.cli import build_parser
        args = build_parser().parse_args(["verify", "a.jpg", "b.jpg"])
        self.assertEqual((args.query, args.reference), ("a.jpg", "b.jpg"))


if __name__ == "__main__":
    unittest.main()
