import copy
import runpy
import unittest
from pathlib import Path


class Admission(unittest.TestCase):
    def setUp(self):
        p = Path(__file__).with_name("cpu_admission.py")
        self.assertTrue(p.is_file(), "missing experimental admission policy")
        self.h = runpy.run_path(str(p))

    def test_no_release_or_automatic_promotion(self):
        r = self.h["decision"](True, True, True)
        self.assertTrue(r["experiment"])
        self.assertFalse(r["release"])
        self.assertFalse(r["t03"])
        self.assertEqual(r["compatibility"], "FAIL")
        for args in [(False, True, True), (True, False, True), (True, True, False), (True, 1, True)]:
            self.assertFalse(self.h["decision"](*args)["experiment"])

    def test_new_value_same_count(self):
        row = {"exe": "a", "failures": [["a", 2, 1.0]], "cases": 1}
        candidate = copy.deepcopy(row)
        candidate["exe"] = "b"
        same = self.h["identical"]
        self.assertTrue(same(row, candidate, "b"))
        self.assertFalse(same(row, candidate, "a"))
        candidate["failures"][0][2] += 1e-12
        self.assertFalse(same(row, candidate, "b"))
        candidate["failures"] = []
        self.assertFalse(same(row, candidate, "b"))

    def test_no_tolerance_for_ties(self):
        match = self.h["tie"]
        row = {"added": [245], "removed": [350], "score": 0.0}
        edge = {"cutoff": 0.0, "first_excluded": 0.0, "ties": [245, 350]}
        match(row, edge, list(range(1400, 1404)), list(range(980, 984)))
        for delta in [{"cutoff": 1e-30}, {"ties": [245]}, {"first_excluded": -1e-30}]:
            with self.assertRaises(ValueError):
                match(row, {**edge, **delta}, list(range(1400, 1404)), list(range(980, 984)))


if __name__ == "__main__":
    unittest.main()
