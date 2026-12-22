import runpy
import unittest
from pathlib import Path


class Driver(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("k06_cpu.py")
        self.assertTrue(path.is_file(), "missing K06 driver")
        self.h = runpy.run_path(str(path))

    def test_first_difference(self):
        result = {
            "exe": "abc",
            "reference": self.h["SHORT"],
            "selector": "native",
            "cases": 31,
            "passed": 30,
            "rows": [{"file": str(i)} for i in range(31)],
            "failed_cases": ["0"],
            "failures": [["0", "a", "logits", 7, 0.1, 0.2, 1]],
        }
        self.assertEqual(self.h["outcome"](result, "abc", 1), ("FAIL", result["failures"][0]))
        for patch in [
            {"passed": 31},
            {"rows": []},
            {"exe": "other"},
            {"failed_cases": []},
            {"selector": "stable"},
            {"failures": []},
        ]:
            with self.assertRaises(ValueError):
                self.h["outcome"]({**result, **patch}, "abc", 1)
        with self.assertRaises(ValueError):
            self.h["outcome"](result, "abc", 0)

    def test_no_reuse(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in [root, Path("relative"), self.h["ROOT"] / "new"]:
                with self.assertRaises(ValueError):
                    self.h["destination"](path, [])
            with self.assertRaises(ValueError):
                self.h["destination"](root / "new", [root])

    def test_sealed_artifacts(self):
        import tempfile

        self.assertIn("verify_artifacts", self.h.keys(), "missing file inventory recheck")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = root / "a"
            a.write_bytes(b"a")
            pins = {"a": self.h["sha"](a)}
            check = self.h["verify_artifacts"]
            check(root, pins)
            a.write_bytes(b"b")
            with self.assertRaises(ValueError):
                check(root, pins)
            a.write_bytes(b"a")
            (root / "extra").touch()
            with self.assertRaises(ValueError):
                check(root, pins)
            a.unlink()
            with self.assertRaises(ValueError):
                check(root, pins)

    def test_limits(self):
        for size, elapsed in [(536870913, 1), (1, 900000)]:
            with self.assertRaises(ValueError):
                self.h["budget"](size, elapsed)
        self.h["budget"](536870912, 899999)


if __name__ == "__main__":
    unittest.main()
