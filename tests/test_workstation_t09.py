import copy
import hashlib
import json
import runpy
import sys
import unittest
from pathlib import Path


class Decision(unittest.TestCase):
    def setUp(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("provide a workstation job")
        root = Path(sys.argv[1])
        here = Path(__file__).parent
        plan = json.loads((root / "plan.json").read_bytes())
        self.cases = plan["spec"]["cases"]
        self.result = json.loads((root / "summary.json").read_bytes())
        self.assertEqual(plan["suite_id"], self.result["suite_id"])
        self.matrix = runpy.run_path(str(here / "workstation_matrix.py"))["matrix"]
        source = here / "workstation_t09.py"
        self.assertTrue(source.exists(), "missing T09 decision")
        self.decision = runpy.run_path(str(source))["decision"]

    def fixture_attempt(self, result, *parents):
        # In-memory copies with the same shape as pre-audited attempts, not fresh evidence.
        result = copy.deepcopy(result)
        number = len(parents) + 1
        location = str(Path(result["location"]).with_name(f"t09-fixture-{number}"))
        result.update(
            attempt=number,
            location=location,
            directory=dict(result["directory"], path=location, inode=number),
            history=[
                {k: parent[k] for k in ("suite_id", "attempt", "directory", "status")} | {"seal": seal}
                for seal, parent in parents
            ],
            matrix=self.matrix(self.cases, result),
        )
        raw = json.dumps(result, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest(), result

    def test_evidence(self):
        result = self.result
        result["matrix"] = self.matrix(self.cases, result)
        fn = self.decision
        result.update(attempt=1, history=[])
        first = ("a" * 64, result)
        report = fn([first])
        self.assertEqual(report["exit"], 1)
        self.assertEqual(report["counts"], {"PASS": 31, "BLOCKED": 1, "FAIL": 4})
        self.assertEqual(report["blocked"], {"rust-y03-native": ["y03-native"]})
        self.assertFalse(report["t03"])
        self.assertFalse(report["release"])
        clean = copy.deepcopy(result)
        for cell in clean["matrix"].values():
            cell.update(status="PASS", observed="PASS", blocked_by=[])
        clean.update(status="SUBSET_PASS", attempt=2, history=[{"seal": first[0]}])
        second = ("b" * 64, clean)
        mixed = fn([first, second])
        self.assertEqual(mixed["exit"], 1)
        self.assertIn("native", mixed["flaky"])
        self.assertFalse(mixed["t03"])
        self.assertEqual(mixed["first_failure"]["attempt"], 1)
        clean.update(attempt=1, history=[])
        self.assertFalse(fn([second])["t03"])
        for name, value in [("t03", True), ("attempt", 3), ("suite_id", "wrong")]:
            with self.assertRaises(ValueError):
                fn([("c" * 64, {**clean, name: value})])
        del clean["matrix"]["z06"]
        with self.assertRaises(ValueError):
            fn([second])

    def test_masked_native_tail_is_flaky(self):
        result = copy.deepcopy(self.result)
        # Block Z07 through its prerequisites in both attempts, without editing the plan.
        result["y07_rope"]["status"] = "FAIL"
        result["y07_subset"]["stations"]["rope"] = "FAIL"
        first = self.fixture_attempt(result)
        result["native_tail"]["status"] = "PASS"
        result["native_tail"]["selectors"]["native"].update(status="PASS", errors=[])
        second = self.fixture_attempt(result, first)
        self.assertEqual(first[1]["matrix"]["z07"], second[1]["matrix"]["z07"])
        for (_, attempt), observed in zip((first, second), ("FAIL", "PASS"), strict=True):
            row = attempt["matrix"]["native-tail"]
            self.assertEqual((row["observed"], row["blocked_by"]), (observed, ["z07"]))

        report = self.decision([first, second])
        self.assertEqual([r["states"]["native-tail"] for r in report["attempts"]], ["BLOCKED"] * 2)
        self.assertEqual(report["blocked"]["native-tail"], ["z07"])
        failure = report["first_failure"]
        self.assertEqual(
            (failure["case"], failure["attempt"], failure["seal"]), ("y03-native", 1, first[0])
        )
        tail_failures = [f for f in report["failures"] if f["case"] == "native-tail"]
        self.assertEqual(
            tail_failures,
            [
                {
                    "case": "native-tail",
                    "attempt": 1,
                    "target": "T02",
                    "seal": first[0],
                    "evidence": ["native-tail.log"],
                }
            ],
        )
        self.assertEqual(report["exit"], 1)
        self.assertIs(report["t03"], False)
        self.assertIs(report["release"], False)
        self.assertEqual(report["flaky"], ["native-tail"])
        for entry, (_, attempt) in zip(report["attempts"], (first, second), strict=True):
            observed = {k: row["observed"] for k, row in attempt["matrix"].items()}
            self.assertEqual(entry["observed"], observed)

    def test_unrun_blocked_does_not_vote(self):
        key = "rust-y03-native"
        blocked = self.fixture_attempt(self.result)
        row = blocked[1]["matrix"][key]
        self.assertEqual((row["observed"], row["evidence"]), ("BLOCKED", []))

        result = copy.deepcopy(self.result)
        result["files"][key + ".log"] = hashlib.sha256(b"synthetic candidate log").hexdigest()
        candidate = result["references"]["native"]
        candidate.update(eligible_for_y03=True, first=None, candidate="PASS")
        passed = self.fixture_attempt(result, blocked)
        candidate["candidate"] = "FAIL"
        failed = self.fixture_attempt(result, blocked)
        for attempt in (passed, failed):
            with self.subTest(observed=attempt[1]["matrix"][key]["observed"]):
                self.assertNotIn(key, self.decision([blocked, attempt])["flaky"])

        failed_after_passed = self.fixture_attempt(result, blocked, passed)
        self.assertIn(key, self.decision([blocked, passed, failed_after_passed])["flaky"])


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
