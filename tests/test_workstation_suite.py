import copy
import json
import runpy
import subprocess
import sys
import unittest
from pathlib import Path


class Identity(unittest.TestCase):
    def test_ineligible_never_accepts_evidence(self):
        import tempfile

        m = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))
        self.assertIn("state_result", m)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = {"eligible_for_y03": False}
            self.assertEqual(m["state_result"](root, {}, ref, "native"), "BLOCKED")
            (root / "rust-y03-native").mkdir()
            with self.assertRaises(ValueError):
                m["state_result"](root, {}, ref, "native")

    def test_invalid_qualification(self):
        m = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))
        self.assertIn("eligibility", m)
        for status, events, first in [
            ("PASS", 13, None),
            ("PASS", 284, {"errors": 1}),
            ("FAIL", 13, None),
            ("PASS", True, None),
            ("unknown", 284, None),
        ]:
            with self.assertRaises(ValueError):
                m["eligibility"]({"status": status, "events": events, "first": first})
        self.assertFalse(m["eligibility"]({"status": "FAIL", "events": 13, "first": {"errors": 1}}))
        self.assertTrue(m["eligibility"]({"status": "PASS", "events": 284, "first": None}))

    def test_contract(self):
        f = Path(__file__).with_name("workstation_suite.py")
        self.assertTrue(f.exists(), "missing independent plan checker")
        m = runpy.run_path(str(f))
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("opt in with the workstation EXE path")
        exe = Path(sys.argv[1])
        plan = json.loads(subprocess.check_output([exe, "lab", "cuda", "plan"]))
        self.assertEqual(plan["spec"]["protocol"], "tiny-prerequisites-v26")
        cases = {c["id"]: c for c in plan["spec"]["cases"]}
        for mode in ["native", "stable"]:
            self.assertIn("y12-" + mode, cases[mode]["depends"])
            self.assertIn("y12-" + mode, cases["y03-" + mode]["depends"])
            self.assertEqual(cases["rust-y03-" + mode]["depends"], ["y03-" + mode])
            self.assertEqual(cases["rust-y03-short-" + mode]["depends"], ["y03-short-" + mode])
        self.assertEqual(plan["spec"]["short_chunks"], [1, 4, 8, 32])
        self.assertEqual(cases["y11-short"]["depends"], ["verify", "p1", "y06"])
        self.assertIn("reference/workstation_q8.py", plan["spec"]["tools"])
        self.assertEqual(cases["y11-long"]["depends"], ["y11-short"])
        self.assertEqual(set(plan["spec"]["q8_long"]), {"native", "stable"})
        self.assertEqual(cases["y06"]["depends"], ["verify"])
        self.assertIn("y06", cases["y11-short"]["depends"])
        self.assertEqual(cases["y07-norm"]["depends"], ["y06"])
        self.assertEqual(cases["y07-hc"]["depends"], ["y07-norm"])
        self.assertEqual(cases["y07-rope"]["depends"], ["y06"])
        self.assertEqual(cases["y07-gdn"]["depends"], ["y06"])
        self.assertEqual(cases["y07-qsa"]["depends"], ["y07-rope"])
        self.assertEqual(cases["y07-moe"]["depends"], ["y06"])
        self.assertEqual(cases["y07-ple"]["depends"], ["y06"])
        self.assertEqual(cases["y07-head"]["depends"], ["y07-hc"])
        self.assertEqual(cases["mapped-execution"]["depends"], ["view-faults"])
        self.assertEqual(cases["retention-io"]["depends"], ["z06", "z05"])
        self.assertEqual(cases["native-tail"]["depends"], ["z07"])
        self.assertEqual(cases["z05"]["depends"], ["y07-moe"])
        self.assertEqual(cases["z06"]["depends"], ["y07-replay"])
        self.assertEqual(cases["z07"]["depends"], ["y07-qsa"])
        self.assertEqual(cases["bad-source"]["depends"], ["verify"])
        self.assertEqual(cases["view-faults"]["depends"], ["y06"])
        self.assertEqual(cases["all-rows"]["depends"], ["y07-replay"])
        self.assertEqual(cases["y07-stops"]["depends"], ["y07-head"])
        self.assertEqual(
            cases["y07-replay"]["depends"],
            [
                "y07-norm",
                "y07-hc",
                "y07-rope",
                "y07-gdn",
                "y07-qsa",
                "y07-moe",
                "y07-ple",
                "y07-head",
                "y07-stops",
            ],
        )
        m["validate"](plan, exe)
        for path, value in [
            ("exe_sha256", "0" * 64),
            ("expected_model_id", "1" * 64),
            ("environment.devices.0.id", "GPU-00000000-0000-0000-0000-000000000003"),
            ("environment.driver", 1),
            ("spec.cases.6.repeat", 2),
            ("spec.cases.2.repeat", 1),
            ("spec.prefixes.3", 2053),
            ("spec.cases.0.timeout_ms", 1),
            ("spec.cases.1.depends", []),
            ("scope", "verify"),
            ("t03", True),
            ("suite_id", "0" * 64),
        ]:
            bad = copy.deepcopy(plan)
            parts = path.split(".")
            row = bad
            for key in parts[:-1]:
                row = row[int(key) if key.isdigit() else key]
            row[int(parts[-1]) if parts[-1].isdigit() else parts[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                m["validate"](bad, exe)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
