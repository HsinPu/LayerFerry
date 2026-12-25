import copy
import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch


def seal_fixture(m, out, exe_sha):
    (out / "tail").mkdir(parents=True)
    result = {
        "schema": "lf-native-joint-v1",
        "policy": m["POLICY"],
        "exe": exe_sha,
        "fp32": {"summary": {"native": {"passed": 50, "failed": []}}},
        "q8": {"reports": {"native": {"rows": [None] * 261, "failed": []}}},
        "y03": {"scope": "diagnostic-not-qualified"},
        "tail": {"status": "PASS"},
    }
    for part in m["PARTS"]:
        (out / f"{part}.json").write_bytes(m["ENCODE"](result[part]))
    for part in m["TAIL_PARTS"]:
        (out / "tail" / f"{part}.json").write_bytes(m["ENCODE"]({"fixture": part}))
    return result, m["record_experiment"](out, result)


class Gate(unittest.TestCase):
    def test_original_native_failure_cannot_be_promoted_by_an_experiment(self):
        if __name__ != "__main__" or len(sys.argv) < 3:
            self.skipTest("supply a LayerFerry export and an audited summary")
        source = Path(sys.argv[1])
        installed = source / "tests/reference/qsa_native_joint.py"
        self.assertTrue(installed.is_file(), "missing joint decision")
        decide = runpy.run_path(str(installed))["decision"]
        baseline = json.loads(Path(sys.argv[2]).read_bytes())
        self.assertEqual(baseline["selectors"]["native"]["passed"], 48)
        verdict = decide(baseline)
        self.assertFalse(verdict["t03"])
        self.assertFalse(verdict["release"])
        self.assertEqual(verdict["exit"], 1)
        self.assertEqual(
            verdict["blockers"], ["formal-t02", "native-y03", "native", "y11-long", "native-tail"]
        )
        self.assertEqual(set(verdict["failures"]), {"y03-native", "native", "y11-long", "native-tail"})
        self.assertEqual(verdict["blocked"], {
            "rust-y03-native": {"observed": "BLOCKED", "blocked_by": ["y03-native"]},
        })
        for path in (("t03",), ("release",), ("y07_subset", "formal_t02")):
            bad = copy.deepcopy(baseline)
            parent = bad if len(path) == 1 else bad[path[0]]
            parent[path[-1]] = 1
            with self.assertRaises(ValueError):
                decide(bad)
        bad = copy.deepcopy(baseline)
        bad["references"]["native"]["candidate"] = "PASS"
        with self.assertRaises(ValueError):
            decide(bad)
        bad = copy.deepcopy(baseline)
        bad["matrix"]["native"]["status"] = "PASS"
        with self.assertRaises(ValueError):
            decide(bad)


class Receipt(unittest.TestCase):
    def test_record_and_audit_share_the_same_attachment_names(self):
        m = runpy.run_path(str(Path(__file__).with_name("qsa_native_joint.py")))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "window"
            result, pin = seal_fixture(m, out, "e" * 64)
            self.assertEqual(m["read_experiment"](out, pin, result["exe"]), result)
            self.assertIn("fp32.json", result["files"])
            self.assertNotIn("fp32", result["files"])
            with self.assertRaises(FileExistsError):
                m["record_experiment"](out, result)
            with self.assertRaises(ValueError):
                m["read_experiment"](out, "0" * 64, result["exe"])
            (out / "tail/native.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                m["read_experiment"](out, pin, result["exe"])


class Workstation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __name__ != "__main__" or len(sys.argv) < 3:
            raise unittest.SkipTest("supply a LayerFerry export and audited workstation fixture")
        source, summary = map(Path, sys.argv[1:3])
        cls.m = runpy.run_path(str(source / "tests/reference/qsa_native_joint.py"))
        matrix = runpy.run_path(str(source / "tests/workstation_matrix.py"))
        cls.matrix = staticmethod(matrix["matrix"])
        cls.baseline = json.loads(summary.read_bytes())
        plan = summary.with_name("plan.json").read_bytes()
        if cls.m["SHA"](plan) != cls.baseline["files"]["plan.json"]:
            raise ValueError("fixture plan differs from the audited summary")
        cls.cases = json.loads(plan)["spec"]["cases"]

    def clean(self):
        result = copy.deepcopy(self.baseline)
        for mode in self.m["MODES"]:
            result["references"][mode].update(
                eligible_for_y03=True, candidate="PASS", first=None, events=284
            )
            result["files"].setdefault(f"rust-y03-{mode}.log", "a" * 64)
            result["selectors"][mode].update(passed=50, failed=[], differences=0, exit=0)
            result["y11_long"]["selectors"][mode].update(passed=261, failed=[])
            result["native_tail"]["selectors"][mode].update(status="PASS", errors=[])
        result["y11_long"]["exit"] = 0
        result["native_tail"]["status"] = "PASS"
        return result

    def finish_matrix(self, result):
        result["matrix"] = self.matrix(self.cases, result)
        result["status"] = (
            "FAIL" if any(row["status"] != "PASS" for row in result["matrix"].values()) else "SUBSET_PASS"
        )
        return result

    def roundtrip(self, result, expected_exit):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exe, out = root / "candidate.exe", root / "window"
            exe.write_bytes(b"joint reporting fixture, not an executable")
            result["exe"] = self.m["SHA"](exe.read_bytes())
            _, window_pin = seal_fixture(self.m, out, result["exe"])
            audit_result = json.loads(self.m["ENCODE"](result))
            text = io.StringIO()
            with (
                patch.object(runpy, "run_path", return_value={"audit": lambda *args: audit_result}),
                redirect_stdout(text),
            ):
                code = self.m["joint"](exe, root, out, root / "audit", "f" * 64, window_pin)
            report = json.loads(text.getvalue())
            self.assertEqual((code, report["exit"]), (expected_exit, expected_exit))
            for gate in ("formal_t02", "t03", "release"):
                self.assertIs(report[gate], False)
            return report

    def test_stable_only_q8_failure_round_trips(self):
        result = self.clean()
        q8 = result["y11_long"]
        q8["selectors"]["stable"].update(passed=260, failed=["force-4191"])
        q8["exit"] = 1
        report = self.roundtrip(self.finish_matrix(result), 1)
        self.assertEqual(report["blockers"], ["formal-t02", "y11-long"])
        self.assertEqual(report["failures"], ["y11-long"])
        self.assertEqual(report["baseline"]["y11_long"]["selectors"], q8["selectors"])
        self.assertEqual(report["q8"]["native"]["failed"], [])

    def test_stable_only_tail_failure_round_trips(self):
        result = self.clean()
        tail = result["native_tail"]
        tail["selectors"]["stable"].update(status="FAIL", errors=[[2052, 7, "group", 0, 0.0006]])
        tail["status"] = "FAIL"
        report = self.roundtrip(self.finish_matrix(result), 1)
        self.assertEqual(report["blockers"], ["formal-t02", "native-tail"])
        self.assertEqual(report["failures"], ["native-tail"])
        self.assertEqual(report["baseline"]["native_tail"]["selectors"], tail["selectors"])
        self.assertEqual(report["tail"]["status"], "PASS")

    def test_blocked_tail_retains_observed_pass_or_failure(self):
        for observed, errors in [("PASS", []), ("FAIL", [[2052, 7, "group", 0, 0.0006]])]:
            with self.subTest(observed=observed):
                result = self.clean()
                result["z07"]["status"] = "FAIL"
                result["native_tail"]["status"] = observed
                result["native_tail"]["selectors"]["native"].update(status=observed, errors=errors)
                report = self.roundtrip(self.finish_matrix(result), 1)
                self.assertEqual(report["blockers"], ["formal-t02", "native-tail", "z07"])
                self.assertEqual(report["blocked"], {
                    "native-tail": {"observed": observed, "blocked_by": ["z07"]},
                })
                self.assertEqual(set(report["failures"]), {"native-tail", "z07"} if errors else {"z07"})

    def test_qualified_y03_observations_survive_upstream_blocks(self):
        result = self.clean()
        result["p1"] = "FAIL"
        result["references"]["stable"]["candidate"] = "FAIL"
        verdict = self.m["decision"](self.finish_matrix(result))
        self.assertEqual(verdict["exit"], 1)
        self.assertEqual(set(verdict["failures"]), {"p1", "rust-y03-stable"})
        for mode, observed in [("native", "PASS"), ("stable", "FAIL")]:
            self.assertIn(f"{mode}-y03", verdict["blockers"])
            self.assertEqual(verdict["blocked"][f"y03-{mode}"], {
                "observed": "PASS", "blocked_by": [f"y12-{mode}"],
            })
            self.assertEqual(verdict["blocked"][f"rust-y03-{mode}"], {
                "observed": observed, "blocked_by": [f"y03-{mode}"],
            })

    def test_unqualified_stable_y03_blocks_its_unrun_candidate(self):
        result = self.clean()
        failed_reference = self.baseline["references"]["native"]
        result["references"]["stable"].update(
            eligible_for_y03=False, candidate="BLOCKED",
            first=copy.deepcopy(failed_reference["first"]), events=failed_reference["events"],
        )
        del result["files"]["rust-y03-stable.log"]
        verdict = self.m["decision"](self.finish_matrix(result))
        self.assertEqual(verdict["exit"], 1)
        self.assertEqual(verdict["blockers"], ["formal-t02", "stable-y03"])
        self.assertEqual(verdict["failures"], ["y03-stable"])
        self.assertEqual(verdict["blocked"]["rust-y03-stable"], {
            "observed": "BLOCKED", "blocked_by": ["y03-stable"],
        })

    def test_fully_passing_subset_is_still_formally_blocked(self):
        report = self.roundtrip(self.finish_matrix(self.clean()), 3)
        self.assertEqual(report["blockers"], ["formal-t02"])
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["blocked"], {})

    def test_missing_or_inconsistent_workstation_evidence_is_rejected(self):
        good = self.finish_matrix(self.clean())
        missing = object()
        for path, value in (
            (("selectors", "stable"), missing),
            (("selectors", "stable", "passed"), 49),
            (("selectors", "stable", "exit"), 1),
            (("y11_long", "selectors", "stable"), missing),
            (("y11_long", "selectors", "stable", "passed"), 260),
            (("y11_long", "exit"), 1),
            (("native_tail", "selectors", "stable"), missing),
            (("native_tail", "selectors", "stable", "checks"), 11),
            (("native_tail", "selectors", "stable", "status"), "FAIL"),
            (("native_tail", "status"), "FAIL"),
            (("references", "stable", "candidate"), "BLOCKED"),
            (("matrix", "y11-long", "observed"), "FAIL"),
            (("matrix", "native-tail", "evidence"), []),
            (("files", "native-tail.log"), missing),
        ):
            with self.subTest(path=path):
                bad = copy.deepcopy(good)
                parent = bad
                for key in path[:-1]:
                    parent = parent[key]
                if value is missing:
                    del parent[path[-1]]
                else:
                    parent[path[-1]] = value
                with self.assertRaises(ValueError):
                    self.m["decision"](bad)

    def test_tail_block_must_name_a_nonpassing_upstream(self):
        for upstream in ("z07", "not-in-matrix"):
            with self.subTest(upstream=upstream):
                bad = self.finish_matrix(self.clean())
                bad["matrix"]["native-tail"].update(status="BLOCKED", blocked_by=[upstream])
                bad["status"] = "FAIL"
                with self.assertRaises(ValueError):
                    self.m["decision"](bad)


class Destination(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "requires a Windows directory junction")
    def test_resolved_batch_and_input_leaves_are_rejected_before_mkdir_or_launch(self):
        capture = runpy.run_path(str(Path(__file__).with_name("qsa_native_joint.py")))["capture"]
        for folder in (
            "d14-044222",
            "close-v0133-01/refs/stable/a/stable",
            "v015-y11-long-01/q8-stable",
            "d14-044222/v45/native-tail",
        ):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                base, target = root / "base", root / "sealed"
                alias = base / folder
                alias.parent.mkdir(parents=True)
                target.mkdir()
                subprocess.run(
                    ["cmd.exe", "/d", "/c", "mklink", "/J", str(alias.relative_to(root)), target.name],
                    cwd=root,
                    check=True,
                    capture_output=True,
                )
                self.assertTrue(alias.is_junction())
                self.assertEqual(alias.resolve(strict=True), target.resolve(strict=True))
                batch = base / Path(folder).parts[0]
                if alias != batch:
                    self.assertFalse(target.resolve().is_relative_to(batch.resolve()))
                exe = root / "candidate.exe"
                exe.write_bytes(b"path fixture, never executed")
                for parent in (alias, target):
                    with self.subTest(via=parent.name):
                        with (
                            patch.object(Path, "mkdir", side_effect=AssertionError("output mkdir reached")) as mkdir,
                            patch.object(runpy, "run_path", side_effect=AssertionError("checker reached")) as checker,
                            patch.object(subprocess, "Popen", side_effect=AssertionError("candidate launched")) as child,
                            self.assertRaisesRegex(ValueError, "output in reference"),
                        ):
                            capture(exe, base, parent / "fresh")
                        mkdir.assert_not_called()
                        checker.assert_not_called()
                        child.assert_not_called()
                self.assertEqual(list(target.iterdir()), [])


class Executable(unittest.TestCase):
    class ChildStopped(Exception):
        pass

    def test_relative_capture_binds_its_own_executable_before_launch(self):
        m = runpy.run_path(str(Path(__file__).with_name("qsa_native_joint.py")))
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path.cwd()
            exe = Path("candidate.exe")
            exe.write_bytes(b"path fixture, never executed")
            with patch.object(subprocess, "run", side_effect=self.ChildStopped) as child:
                with self.assertRaises(self.ChildStopped):
                    m["capture"](exe, root, root / "window")
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0][0], exe.resolve(strict=True))
            self.assertNotEqual(child.call_args.kwargs["cwd"], root)

    def test_relative_joint_binds_the_same_executable_for_audit(self):
        m = runpy.run_path(str(Path(__file__).with_name("qsa_native_joint.py")))
        batch = runpy.run_path(str(Path(__file__).resolve().parents[1] / "workstation_batches.py"))
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path.cwd()
            exe, out, job = Path("candidate.exe"), root / "window", root / "audit"
            exe.write_bytes(b"path fixture, never executed")
            digest = m["SHA"](exe.read_bytes())
            _, pin = seal_fixture(m, out, digest)
            # Supply only the authenticated intake required before the intercepted plan launch.
            job.mkdir()
            identity = batch["identity"](job)
            raw = m["ENCODE"]({"exe": digest, "location": identity["path"], "directory": identity, "history": []})
            (job / "summary.json").write_bytes(raw)
            (job / "plan.json").write_bytes(m["ENCODE"]({"exe_sha256": digest}))
            with patch.object(subprocess, "check_output", side_effect=self.ChildStopped) as child:
                with self.assertRaisesRegex(ValueError, "batch: summary pin"):
                    m["joint"](exe, root, out, job, "0" * 64, pin)
                child.assert_not_called()
                with self.assertRaises(self.ChildStopped):
                    m["joint"](exe, root, out, job, m["SHA"](raw), pin)
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0][0], exe.resolve(strict=True))
            self.assertEqual(child.call_args.kwargs["executable"], exe.resolve(strict=True))
            self.assertNotEqual(child.call_args.kwargs["cwd"], root)

    def test_capture_rejects_missing_and_nonregular_executable_before_creating_output(self):
        m = runpy.run_path(str(Path(__file__).with_name("qsa_native_joint.py")))
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path.cwd()
            Path("directory").mkdir()
            for name in ("missing", "directory"):
                with self.subTest(name=name):
                    out = root / ("out-" + name)
                    with patch.object(subprocess, "run") as child:
                        with self.assertRaises((OSError, ValueError)):
                            m["capture"](Path(name), root, out)
                    child.assert_not_called()
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1] + sys.argv[3:])
