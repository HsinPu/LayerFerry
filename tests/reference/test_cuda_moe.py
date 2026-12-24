import runpy
import unittest
from pathlib import Path

import numpy as np

H = runpy.run_path(str(Path(__file__).with_name("check_cuda_moe.py")))


class Faults(unittest.TestCase):
    def setUp(self):
        a = np.zeros(73, dtype=H["FRAME"])
        a["top"] = (np.arange(73)[:, None] * 8 + np.arange(9)) % 32
        a["prob"] = 1 / 32
        a["mass"] = 1 / 32
        a["den"] = 0.25
        a["weights"] = 1 / 8
        a["down"][:, 8] = 2e-7
        a["scale"] = 0.5
        a["shared"] = 1e-7
        a["output"] = 1e-7
        self.ref = a
        self.got = a.copy()
        H["validate"](a, a)

    def test_shared_twice_below_tolerance(self):
        self.got["output"][1] += self.got["shared"][1]
        with self.assertRaisesRegex(ValueError, "merge"):
            H["validate"](self.got, self.ref)

    def test_top_boundary(self):
        self.got["top"][4, [7, 8]] = self.got["top"][4, [8, 7]]
        with self.assertRaisesRegex(ValueError, "top"):
            H["validate"](self.got, self.ref)

    def test_no_normalization(self):
        self.got["weights"] = self.got["mass"]
        with self.assertRaisesRegex(ValueError, "weights"):
            H["validate"](self.got, self.ref)

    def test_corrupt_down(self):
        self.got["down"][0, 3, 1] = 1e-6
        with self.assertRaisesRegex(ValueError, "routed"):
            H["validate"](self.got, self.ref)

    def test_wrong_gate(self):
        self.got["gate"][2, 7, 5] = np.nan
        with self.assertRaisesRegex(ValueError, "gate"):
            H["validate"](self.got, self.ref)

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError, "size"):
            H["validate"](self.got[:-1], self.ref)


if __name__ == "__main__":
    unittest.main()
