import runpy
import unittest
from pathlib import Path


class Budget(unittest.TestCase):
    def test_reject_overstatement(self):
        f = Path(__file__).with_name("check_cuda_budget.py")
        self.assertTrue(f.is_file(), "missing budget checker")
        m = runpy.run_path(str(f))
        g = "GPU-0"
        pci = "00000000:02:00.0"
        cap = 1 << 30
        row = {
            "id": g,
            "pci": "0000:02:00.0",
            "driver_total": cap * 2,
            "nvml_total": cap * 2,
            "driver_free": cap,
            "nvml_free": cap // 2,
            "ceiling": cap // 2,
            "usable": cap // 4,
            "window_us": 10,
        }
        m["validate"](row, g, pci, cap * 2)
        for k, x in [
            ("id", "GPU-1"),
            ("pci", "0000:03:00.0"),
            ("driver_free", cap * 3),
            ("nvml_free", -1),
            ("usable", cap),
            ("ceiling", cap),
            ("window_us", -1),
        ]:
            with self.assertRaises(ValueError):
                m["validate"]({**row, k: x}, g, pci, cap * 2)


if __name__ == "__main__":
    unittest.main()
