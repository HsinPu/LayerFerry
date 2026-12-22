import runpy
import unittest
from pathlib import Path

import numpy as np


def resolve(scores, ids):
    path = Path(__file__).with_name("native_ties.py")
    if not path.exists():
        raise AssertionError("missing native tie resolver")
    return runpy.run_path(str(path))["resolve"](np.array(scores, np.float32), np.array(ids, np.int64))


class Ties(unittest.TestCase):
    def test_matches_independent_order_without_touching_strict_slots(self):
        rng = np.random.default_rng(42)
        solve = runpy.run_path(str(Path(__file__).with_name("native_ties.py")))["resolve"]
        for width in (513, 640, 1024):
            for _ in range(32):
                scores = rng.integers(0, 11, size=width).astype(np.float32)
                scores[rng.integers(513, width + 1) :] = -np.inf
                order = np.argsort(-scores, kind="stable")[:512]
                native = np.lexsort((rng.random(width), -scores))[:512]
                fixed = solve(scores, native)
                np.testing.assert_array_equal(np.sort(fixed), np.sort(order))
                strict = scores[native] > scores[order[-1]]
                np.testing.assert_array_equal(fixed[strict], native[strict])

    def test_signed_zero(self):
        self.assertEqual(resolve([-0.0, 1.0, 0.0], [1, 2]).tolist(), [1, 0])

    def test_mask_width(self):
        for n in (513, 640):
            scores = [0.0] * 513 + [-np.inf] * (n - 513)
            ids = list(range(513))
            ids.remove(113 if n == 513 else 346)
            self.assertEqual(sorted(resolve(scores, ids)), list(range(512)))

    def test_strict_and_padding(self):
        self.assertEqual(resolve([0.0, 1.0, 1.0000001192092896], [2]).tolist(), [2])
        self.assertEqual(resolve([2.0, 3.0, -np.inf], [1, 0, -1]).tolist(), [1, 0, -1])
        self.assertEqual(resolve([1.0, 1.0, 1.0, 2.0], [3, 2, 0]).tolist(), [3, 1, 0])

    def test_not_a_repair_for_faulty_scores_or_invalid_topk(self):
        for scores, ids in (
            ([0, 1], [0]),
            ([0, np.inf], [1]),
            ([np.nan, 1], [1]),
            ([0, 0], [0, 0]),
            ([0, 1], [-1]),
            ([0, -np.inf], [1]),
            ([0, 1], [2]),
        ):
            with self.assertRaises(ValueError):
                resolve(scores, ids)


if __name__ == "__main__":
    unittest.main()
