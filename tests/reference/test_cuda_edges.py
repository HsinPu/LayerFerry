import runpy
import unittest
from pathlib import Path

import numpy as np

CHECK = runpy.run_path(str(Path(__file__).with_name("check_cuda_edges.py")))["compare"]


class Faults(unittest.TestCase):
    def test_argmax_must_match_inside_tolerance(self):
        ref = np.zeros((1, 248320), "f4")
        got = ref.copy()
        got[0, 1] = 1.0e-7
        with self.assertRaisesRegex(ValueError, "argmax"):
            CHECK("logits", got, ref)

    def test_missing_vocab_even_if_both_truncated(self):
        tiny = np.zeros((9, 2), "f4")
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            CHECK("logits", tiny, tiny)

    def test_exact_ple(self):
        for name in ("rows", "bits", "window", "embed"):
            with self.assertRaises(ValueError):
                CHECK(name, np.array([1.0e-8]), np.zeros(1))

    def test_bad_hc_and_history(self):
        for name in ("mixed", "gate", "residual", "history"):
            for bad in (np.inf, np.nan, 1.1):
                with self.assertRaises(ValueError):
                    CHECK(name, np.array([bad]), np.ones(1))


if __name__ == "__main__":
    unittest.main()
