import runpy
import unittest
from pathlib import Path


class CloseReport(unittest.TestCase):
    def setUp(self):
        p = Path(__file__).with_name("cpu_close_report.py")
        self.assertTrue(p.is_file(), "missing diagnostic report")
        self.h = runpy.run_path(str(p))

    def test_status_not_hardcoded(self):
        verdict = self.h["verdict"]
        self.assertEqual(verdict(0, "PASS", True), "PASS")
        self.assertEqual(verdict(0, "PASS", False), "BLOCKED")
        self.assertEqual(verdict(1, "PASS", True), "FAIL")
        self.assertEqual(verdict(0, "FAIL", True), "FAIL")
        with self.assertRaises(ValueError):
            verdict(4, "PASS", False)

    def test_y03_link(self):
        check = self.h["stable_link"]
        proof = {"status": "PASS", "reference": "r", "selector": "stable-index-v1"}
        data = {
            "status": "PASS",
            "aborted": False,
            "injected": False,
            "reference": "r",
            "qualification": "q",
            "test_exe": "x",
            "events": 278,
            "confirmed": 278,
            "first": None,
        }
        check(proof, data, "q", "x")
        for bad in [
            {"aborted": True},
            {"injected": True},
            {"confirmed": 277},
            {"test_exe": "wrong"},
            {"qualification": "wrong"},
            {"reference": "wrong"},
        ]:
            with self.assertRaises(ValueError):
                check(proof, {**data, **bad}, "q", "x")

    def test_operator_failures_not_hidden(self):
        self.assertIn("operators", self.h.keys())
        s = {"test_exe": "x", "status": "PASS"}
        modes = {
            "native": {
                "cases": 261,
                "passed": 256,
                "failed": ["prefix-2052", "prefix-2053", "force-4132", "force-4191", "force-4220"],
            },
            "stable-index-v1": {"cases": 261, "passed": 261, "failed": []},
        }
        receipts = {k: {**s, **self.h["IDENTITY"][k]} for k in self.h["STATIONS"]}
        summary = self.h["operators"](receipts, dict(modes, test_exe="x"), "x")
        self.assertEqual(summary["native"]["passed"], 256)
        for k in self.h["STATIONS"]:
            with self.assertRaises(ValueError):
                self.h["operators"](
                    {**receipts, k: dict(s, test_exe="old")}, dict(modes, test_exe="x"), "x"
                )
        wrong = dict(receipts)
        wrong["gdn"] = receipts["hc"]
        with self.assertRaises(ValueError):
            self.h["operators"](wrong, dict(modes, test_exe="x"), "x")
        modes["native"]["failed"].pop()
        with self.assertRaises(ValueError):
            self.h["operators"](receipts, dict(modes, test_exe="x"), "x")

    def test_referenced_batch_must_be_the_parent(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            refs = base / "close-test" / "refs"
            refs.mkdir(parents=True)
            batch = {"parent": {"path": str(refs), "pin": "x"}}
            verify = self.h["reference_root"]
            self.assertEqual(
                verify(base, {"reference_root": str(refs), "references": "x"}, batch), refs
            )
            for path in [
                base,
                base / "refs",
                base / "close-x" / "refs",
                base.parent / "close-test" / "refs",
            ]:
                with self.assertRaises(ValueError):
                    verify(base, {"reference_root": str(path), "references": "x"}, batch)
            with self.assertRaises(ValueError):
                verify(base, {"reference_root": str(refs), "references": "y"}, batch)

    def test_group_swap(self):
        row = {"added": [1], "removed": [3], "score": 0.0}
        edge = {"cutoff": 0.0, "first_excluded": 0.0, "ties": [1, 3]}
        self.h["swap"](row, edge, range(12, 16), range(4, 8))
        for bad in [{"ties": [1]}, {"first_excluded": -1e-12}, {"cutoff": 1e-12}]:
            with self.assertRaises(ValueError):
                self.h["swap"](row, {**edge, **bad}, range(12, 16), range(4, 8))
        for bad in [[4, 5, 6], [4, 4, 6, 7], [5, 6, 7, 8]]:
            with self.assertRaises(ValueError):
                self.h["swap"](row, edge, range(12, 16), bad)

    def test_hidden_difference(self):
        failures = [["length-2052-0.npz", "a", "logits"], ["length-2052-0.npz", "a", "3_selected_rows"]]
        self.assertEqual(self.h["first_field"](failures), "3_selected_rows")
        for field in ["0_residual", "3_attention_input", "ple_rows"]:
            self.assertEqual(self.h["first_field"](failures + [["x", "a", field]]), field)
        with self.assertRaises(ValueError):
            self.h["first_field"]([["x", "b", "other"]])

    def test_stress_incomplete(self):
        s = {
            "requests": 3328,
            "loads": 52,
            "invalid": 52,
            "private_bytes": [123] * 13,
            "handles": [9] * 13,
            "within_limits": True,
        }
        self.h["stress"](s)
        for bad in [
            {"requests": 3327},
            {"handles": [9] * 12 + [14]},
            {"private_bytes": [123] * 12 + [34000000]},
            {"within_limits": False},
        ]:
            with self.assertRaises(ValueError):
                self.h["stress"]({**s, **bad})


if __name__ == "__main__":
    unittest.main()
