import runpy
import unittest
from pathlib import Path

import numpy as np

H = runpy.run_path(str(Path(__file__).with_name("check_cuda_qsa.py")))


class Faults(unittest.TestCase):
    def test_wrong_selection_even_one_ulp(self):
        want = np.array([0, 2048], dtype="i8")
        bad = want.astype("f4")
        bad[1] = np.nextafter(bad[1], np.float32(0))
        with self.assertRaisesRegex(ValueError, "2053 rows index 1"):
            H["check"]("2053 rows", bad, want)

    def test_corrupt_cache(self):
        ref = np.zeros((5, 128), "f4")
        for key in ["keys", "values", "raw", "groups"]:
            bad = ref.copy()
            bad[4, 3] = 0.01
            with self.assertRaisesRegex(ValueError, key + " index 515"):
                H["check"](key, bad.ravel(), ref)

    def test_padding_and_truncation(self):
        for bad in ([0], [0, 0, 1], [0, 0, np.nan]):
            with self.assertRaises(ValueError):
                H["check"]("prob", np.array(bad), np.zeros(2))

    def test_invalid_causal_rows(self):
        valid = np.arange(2049)
        valid[-1] = 2052
        H["causal"](2053, valid)
        for i, x in ((2048, 2053), (2048, 2048), (1, 0), (3, 7)):
            bad = valid.copy()
            bad[i] = x
            with self.assertRaises(ValueError):
                H["causal"](2053, bad)


if __name__ == "__main__":
    unittest.main()
