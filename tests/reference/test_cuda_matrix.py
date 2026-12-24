import runpy
import unittest
from pathlib import Path

import numpy as np


class Matrix(unittest.TestCase):
    def setUp(self):
        self.h = runpy.run_path(str(Path(__file__).with_name("check_cuda_matrix.py")))

    def test_prefix_sizes(self):
        for n, w in [(1, 1), (2051, 2051), (2052, 2048), (2053, 2049), (4223, 2051), (4224, 2048)]:
            self.assertEqual(self.h["width"](n), w)
        for n in [0, 4225]:
            with self.assertRaises(ValueError):
                self.h["width"](n)

    def test_exact_groups(self):
        ids = np.r_[np.arange(2048), 2052]
        self.h["causal"](ids, 2053)
        for i, v in [(2048, 2053), (2048, 2048), (2047, 2048), (1, 0)]:
            bad = ids.copy()
            bad[i] = v
            with self.assertRaises(ValueError):
                self.h["causal"](bad, 2053)

    def test_reject_nonfinite_score(self):
        for x in [float("inf"), float("nan"), -1.0]:
            with self.assertRaises(ValueError):
                self.h["check_scores"]([x], [0.1])


if __name__ == "__main__":
    unittest.main()
