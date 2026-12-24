import runpy
import unittest
from pathlib import Path


class Resident(unittest.TestCase):
    def test_separate_budget_from_driver(self):
        h = runpy.run_path(str(Path(__file__).with_name("check_cuda_resident.py")))
        self.assertIn("telemetry", h)
        good = {"before": 1000, "admission": {"driver_free": 1000, "nvml_free": 100, "ceiling": 100}}
        h["telemetry"](good)
        with self.assertRaises(ValueError):
            h["telemetry"]({**good, "before": 100})

    def test_isolation(self):
        f = Path(__file__).with_name("check_cuda_resident.py")
        self.assertTrue(f.exists(), "missing resident checks")
        h = runpy.run_path(str(f))
        clean = h["clean"]()
        row = {
            "cursor": 0,
            "live": clean[0],
            "private": clean[0],
            "scratch": clean[1],
            "feedback": clean[2],
        }
        h["reset"](row)
        for k in row:
            with self.assertRaises(ValueError):
                h["reset"]({**row, k: 1 if k == "cursor" else "f" * 64})

    def test_fresh_comparison(self):
        f = Path(__file__).with_name("check_cuda_resident.py")
        self.assertTrue(f.exists(), "missing fresh comparison")
        h = runpy.run_path(str(f))
        a = {"trace": "a", "states": ["x"], "memory": [[1, 100]], "consumed": [42], "feedback_count": 0}
        h["same"](a, {**a, "memory": [[1, 99]]})
        for k in ["trace", "states", "consumed", "feedback_count"]:
            with self.assertRaises(ValueError):
                h["same"](a, {**a, k: None})


if __name__ == "__main__":
    unittest.main()
