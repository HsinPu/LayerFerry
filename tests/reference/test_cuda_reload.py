import runpy
import unittest
from pathlib import Path


class Reload(unittest.TestCase):
    def test_reject_cross_cycle_debt(self):
        f = Path(__file__).with_name("check_cuda_reload.py")
        self.assertTrue(f.exists(), "missing reload validation")
        check = runpy.run_path(str(f))["ledger"]
        check([0, 0, 0, 0], [4, 80, 4, 80], 80)
        for before, after in [
            ([4, 80, 3, 60], [8, 160, 7, 140]),
            ([0] * 4, [4, 80, 3, 80]),
            ([0] * 4, [4, 80, 4, 79]),
            ([0] * 4, [5, 80, 5, 80]),
            ([0] * 4, [4, 79, 4, 79]),
        ]:
            with self.assertRaises(ValueError):
                check(before, after, 80)

    def test_long_followed_by_short(self):
        f = Path(__file__).with_name("check_cuda_reload.py")
        self.assertTrue(f.exists(), "missing request plan")
        plan = runpy.run_path(str(f))["plan"]
        for index in (0, 1, 2):
            names = plan(index)
            self.assertEqual(len(names), 33)
            self.assertEqual(names.count("graph-chunk512"), 1)
            self.assertEqual(names[17], "graph-prompt")
        with self.assertRaises(ValueError):
            plan(3)


if __name__ == "__main__":
    unittest.main()
