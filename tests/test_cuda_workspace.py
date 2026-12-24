import copy
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class Faults(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("check_cuda_workspace.py")
        self.assertTrue(path.is_file(), "missing readiness checker")
        self.h = runpy.run_path(str(path))

    def test_missing_and_changed(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "reference.json"
            with self.assertRaises(OSError):
                self.h["pinned"](path, "bad")
            path.write_bytes(b"{}")
            pin = self.h["sha"](path.read_bytes())
            path.write_bytes(b"[]")
            with self.assertRaises(ValueError):
                self.h["pinned"](path, pin)

    def test_partial_or_shifted(self):
        good = self.h["expected"]()
        for k in ("guard_rejected", "released", "partial_rejected", "stale_rejected"):
            with self.assertRaises(ValueError):
                self.h["verify"]({**good, k: False}, good)
        bad = copy.deepcopy(good)
        bad["plan"]["state"]["slots"][2]["start"] += 1
        with self.assertRaises(ValueError):
            self.h["verify"](bad, good)

    def test_changed_same_size(self):
        for a, b in [(1, True), (0.0, 1.0e-12), ("abc", "abd")]:
            with self.assertRaises(ValueError):
                self.h["verify"]({"x": a}, {"x": b})

    def test_no_handoff_promotion(self):
        expected = {"graph": False, "position": 1, "partial": list(range(8))}
        inventory = {"driver": 13030, "devices": [{"id": "A"}, {"id": "B"}]}
        verify = self.h["verify_handoff"]
        data = {
            "fixture": "f",
            "exe": "e",
            "invalid": 3,
            "reports": [
                {
                    "action": "handoff",
                    "device": d,
                    "context_released": True,
                    "driver": 13030,
                    "version": self.h["VERSION"],
                    "result": expected,
                }
                for d in ("A", "B")
            ],
        }
        verify(data, inventory, "e", "f", expected)
        for key, v in [("graph", True), ("position", True), ("partial", list(range(7)))]:
            bad = copy.deepcopy(data)
            bad["reports"][0]["result"][key] = v
            with self.assertRaises(ValueError):
                verify(bad, inventory, "e", "f", expected)
        bad = copy.deepcopy(data)
        bad["reports"][1]["device"] = "A"
        with self.assertRaises(ValueError):
            verify(bad, inventory, "e", "f", expected)

    def test_never_authorizes_graph(self):
        for k in ("graph", "t03", "release"):
            self.assertIs(self.h["policy"]()[k], False)


if __name__ == "__main__":
    unittest.main()
