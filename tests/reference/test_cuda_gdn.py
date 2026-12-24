import runpy
import unittest
from pathlib import Path

H = runpy.run_path(str(Path(__file__).with_name("check_cuda_gdn.py")))


class Faults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = H["reference"](H["H"]["weights"]()[0], 39)[0]

    def test_lost_state_at_cut(self):
        for key in ("tail", "memory"):
            with self.subTest(key=key):
                bad = self.ref.copy()
                bad[key][17] = 0
                with self.assertRaisesRegex(ValueError, f"{key} row 17 "):
                    H["compare"](bad, self.ref)

    def test_wrong_head(self):
        bad = self.ref.copy()
        bad["pair"][3, 1] = 1
        with self.assertRaisesRegex(ValueError, "pair row 3 "):
            H["compare"](bad, self.ref)

    def test_truncated(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            H["compare"](self.ref[:-1], self.ref)

    def test_hidden_nonfinite(self):
        bad = self.ref.copy()
        bad["delta"][21, 0, 13] = float("nan")
        with self.assertRaisesRegex(ValueError, "delta row 21 "):
            H["compare"](bad, self.ref)


if __name__ == "__main__":
    unittest.main()
