import copy
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


class Identity(unittest.TestCase):
    def test_ineligible_never_accepts_evidence(self):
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
        plan = m["discover"](exe)
        self.assertEqual(plan["spec"]["protocol"], "tiny-prerequisites-v36")
        self.assertIn("reference/qsa_native_joint.py", plan["spec"]["tools"])
        self.assertIn("reference/qsa_selector_replay.py", plan["spec"]["tools"])
        self.assertIn("reference/qsa_native_trace.py", plan["spec"]["tools"])
        self.assertEqual(len(plan["spec"]["cases"]), 36)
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


class ExecutableIdentity(unittest.TestCase):
    def setUp(self):
        self.runner = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "fixture cli.exe"
        self.exe.write_bytes(b"file for observing launch arguments only")
        self.relative = Path(os.path.relpath(self.exe, Path.cwd()))
        self.digest = hashlib.sha256(self.exe.read_bytes()).hexdigest()
        self.plan = {"exe_sha256": self.digest, "suite_id": "a" * 64}

    def cli_revoke(self, exe, job, seal):
        main = self.runner["main"]
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as status:
            main([str(exe), str(self.root), str(job), "--revoke", seal, "damaged"])
        return status.exception.code, stdout.getvalue(), stderr.getvalue()

    def test_discover_passes_absolute_executable_to_observer(self):
        discover = self.runner["discover"]
        with (
            patch.dict(discover.__globals__, validate=lambda *_: None),
            patch.object(subprocess, "check_output", return_value=json.dumps(self.plan).encode()) as observe,
        ):
            self.assertEqual(discover(self.relative), self.plan)
        observe.assert_called_once()
        self.assertEqual(observe.call_args.args[0], [self.exe.resolve(), "lab", "cuda", "plan"])
        self.assertEqual(observe.call_args.kwargs["executable"], self.exe.resolve())

    def test_missing_and_directory_executables_never_launch(self):
        directory = self.root / "not a file.exe"
        directory.mkdir()
        for exe in (self.root / "missing.exe", directory):
            with self.subTest(exe=exe.name), patch.object(subprocess, "check_output") as observe:
                with self.assertRaisesRegex(ValueError, "regular.*executable"):
                    self.runner["discover"](exe)
                code, stdout, stderr = self.cli_revoke(exe, self.root / "unused", "a" * 64)
                self.assertEqual((code, stdout), (4, ""))
                self.assertIn("executable", stderr)
                observe.assert_not_called()

    def test_cli_revoke_uses_the_absolute_bound_executable(self):
        job = self.root / "job"
        job.mkdir()
        batches = self.runner["batches"]()
        raw = json.dumps({
            "directory": batches["identity"](job),
            "exe": self.digest,
            "suite_id": self.plan["suite_id"],
        }).encode()
        (job / "summary.json").write_bytes(raw)
        seal = hashlib.sha256(raw).hexdigest()
        with (
            patch.dict(self.runner["discover"].__globals__, validate=lambda *_: None),
            patch.object(subprocess, "check_output", return_value=json.dumps(self.plan).encode()) as observe,
        ):
            self.assertEqual(self.cli_revoke(self.relative, job, seal), (0, f"REVOKED {seal}\n", ""))
        self.assertEqual(observe.call_args.args[0][0], self.exe.resolve())
        self.assertEqual(json.loads((job / "batch.revoked.json").read_bytes())["seal"], seal)

    def test_discover_refuses_post_launch_fingerprint_mismatch(self):
        discover = self.runner["discover"]
        events = []

        def fingerprint(path):
            self.assertEqual(path, self.exe.resolve())
            events.append("hash")
            return self.digest if len(events) == 1 else "0" * 64

        def observe(*_args, **_kwargs):
            events.append("plan")
            return json.dumps(self.plan).encode()

        with (
            patch.dict(discover.__globals__, pin=fingerprint, validate=lambda *_: None),
            patch.object(subprocess, "check_output", side_effect=observe),
            self.assertRaisesRegex(ValueError, "executable fingerprint"),
        ):
            discover(self.exe)
        self.assertEqual(events, ["hash", "plan", "hash"])

    def test_summary_rejects_wrong_fingerprint_before_plan(self):
        (self.root / "plan.json").write_text(json.dumps(dict(self.plan, exe_sha256="0" * 64)))
        with (
            patch.object(subprocess, "check_output") as observe,
            self.assertRaisesRegex(ValueError, "executable fingerprint"),
        ):
            self.runner["summarize"](self.relative, self.root, self.root, [])
        observe.assert_not_called()

    def test_delegated_check_rechecks_the_same_fingerprint_after_exit(self):
        folder = self.root / "y07-norm"
        folder.mkdir()
        frame = folder / "frame.bin"
        frame.write_bytes(b"fixture for the launcher, not a norm observation")
        report = {
            "exe": self.digest,
            "reference": "b" * 64,
            "checker": "c" * 64,
            "frame": hashlib.sha256(frame.read_bytes()).hexdigest(),
            "status": "PASS",
            "stations": {},
            "controls": [],
            "first": None,
        }
        (folder / "report.json").write_text(json.dumps(report))
        plan = dict(self.plan, spec={
            "norm_reference": report["reference"],
            "tools": {"reference/workstation_norm.py": report["checker"]},
        })
        norm = self.runner["norm_result"]
        original_pin = norm.__globals__["pin"]
        events = []

        def fingerprint(path):
            if path == frame:
                return original_pin(path)
            self.assertEqual(path, self.exe.resolve())
            events.append("hash")
            return "0" * 64 if "delegate" in events else self.digest

        def observe(argv, **_):
            self.assertEqual(argv[5], self.exe.resolve())
            events.append("delegate")
            return subprocess.CompletedProcess(argv, 0, stdout=b"PASS 34 35 450\n")

        with (
            patch.dict(norm.__globals__, pin=fingerprint),
            patch.object(subprocess, "run", side_effect=observe),
            self.assertRaisesRegex(ValueError, "executable fingerprint"),
        ):
            norm(self.relative, self.root, self.root, plan)
        self.assertEqual(events, ["hash", "delegate", "hash"])


class Z07(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get("LAYERFERRY_Z07_TEST_BASE")
        if not base:
            raise unittest.SkipTest("set LAYERFERRY_Z07_TEST_BASE to the pinned dev.48.2 evidence base")
        cls.base = Path(base).resolve(strict=True)
        batch = cls.base / "d14-044222/v48.2"
        cls.seal = "2f2658897d7f05429e100963e46a496c343abdc6d75f1f8e24d1ec55f47193ba"

        def pinned(path, digest):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"fixture pin: {path}")
            return raw

        cls.summary = json.loads(pinned(batch / "summary.json", cls.seal))
        cls.plan = json.loads(pinned(batch / "plan.json", cls.summary["files"]["plan.json"]))
        cls.exe = cls.base / "series-review482/48.2/target/gpu/x86_64-pc-windows-msvc/release/layerferry.exe"
        pinned(cls.exe, cls.plan["exe_sha256"])
        cls.logs = {
            name: pinned(batch / name, cls.summary["files"][name])
            for kind in ("upstream", "formula")
            for layer in (3, 7)
            for name in (f"z07-{kind}-{layer}.log",)
        }
        here = Path(__file__).resolve().parent
        cls.runner = runpy.run_path(str(here / "workstation_suite.py"))
        cls.matrix = staticmethod(runpy.run_path(str(here / "workstation_matrix.py"))["matrix"])
        cls.decision = staticmethod(runpy.run_path(str(here / "workstation_t09.py"))["decision"])

    @staticmethod
    def change(raw, frame, field, update):
        lines = raw.splitlines(keepends=True)
        row = json.loads(lines[frame - 1])
        row[field] = update(row[field])
        lines[frame - 1] = json.dumps(row).encode() + b"\n"
        return b"".join(lines)

    def capture(self, out, logs, *, child_exit=0, launch_error=False):
        seen = []

        def observe(args, **kwargs):
            self.assertEqual(args, [self.exe, "lab", "z07", "tails"])
            self.assertEqual(kwargs["executable"], self.exe)
            stream = kwargs["stdout"]
            name = Path(stream.name).name
            first = json.loads(logs[name].splitlines()[0])
            layer, packet = kwargs["input"][0], kwargs["input"][1:]
            self.assertEqual(layer, int(name[-5]))
            self.assertEqual(hashlib.sha256(packet).hexdigest(), first["input"])
            seen.append(name)
            if launch_error and name == list(self.logs)[-1]:
                raise OSError("fixture launch failed")
            stream.write(logs[name])
            return subprocess.CompletedProcess(args, child_exit if name == list(self.logs)[-1] else 0)

        with patch.object(subprocess, "run", side_effect=observe):
            result = self.runner["z07_result"](self.base, out, self.plan, self.exe)
        self.assertEqual(seen, list(self.logs))
        self.assertEqual({name: (out / name).read_bytes() for name in seen}, logs)
        files = {name: hashlib.sha256(raw).hexdigest() for name, raw in logs.items()}
        self.assertEqual(self.runner["z07_result"](self.base, out, self.plan, files=files), result)
        return result

    def numeric_drift(self):
        logs = dict(self.logs)
        name = "z07-upstream-3.log"
        logs[name] = self.change(logs[name], 1, "group", lambda v: [v[0] + 0.25, *v[1:]])
        return logs

    def partial_group(self, ids):
        self.assertEqual(ids[-4:], [2044, 2045, 2046, 2047])
        # One row crosses the group boundary, but all 2048 IDs remain causal and distinct.
        broken = [*ids[:-1], 2048]
        self.assertEqual(len(ids), len(broken))
        self.assertEqual(len(set(broken)), 2048)
        self.assertTrue(all(type(x) is int and 0 <= x < 2052 for x in broken))
        return broken

    def broken_selections(self, raw):
        return (
            (7, self.change(raw, 7, "selected", self.partial_group)),
            (4, self.change(raw, 4, "selected", lambda v: [x for x in v if x != 8])),
        )

    def test_clean_capture_and_replay_preserve_pass_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.capture(Path(tmp), self.logs), self.summary["z07"])

    def test_numeric_drift_replays_and_blocks_tail_without_hiding_failure(self):
        logs = self.numeric_drift()
        with tempfile.TemporaryDirectory() as tmp:
            proof = self.capture(Path(tmp), logs)
        self.assertEqual((proof["status"], proof["checks"], proof["controls"]), ("FAIL", 28, 16))
        first = proof["first"]
        self.assertEqual(
            {k: first[k] for k in ("evidence", "frame", "layer", "start", "end", "field", "index")},
            {
                "evidence": "z07-upstream-3.log", "frame": 1, "layer": 3, "start": 4,
                "end": 8, "field": "group", "index": 0,
            },
        )
        self.assertAlmostEqual(first["observed"] - first["expected"], 0.25, places=5)
        self.assert_z07_blocks_tail(logs, proof)

    def assert_z07_blocks_tail(self, logs, proof):
        files = self.summary["files"] | {
            name: hashlib.sha256(raw).hexdigest() for name, raw in logs.items()
        }
        result = dict(self.summary, z07=proof, files=files)
        cells = result["matrix"] = self.matrix(self.plan["spec"]["cases"], result)
        self.assertEqual((cells["z07"]["observed"], cells["z07"]["status"]), ("FAIL", "FAIL"))
        self.assertEqual(cells["z07"]["evidence"], list(logs))
        tail = cells["native-tail"]
        self.assertEqual((tail["observed"], tail["status"], tail["blocked_by"]), ("FAIL", "BLOCKED", ["z07"]))
        decision = self.decision([(self.seal, result)])
        self.assertEqual(decision["exit"], 1)
        self.assertEqual(next(x for x in decision["failures"] if x["case"] == "z07")["evidence"], list(logs))

    def test_different_causal_selected_ids_are_an_observed_failure(self):
        name = "z07-formula-7.log"
        for mode, frame, change, start, end, index, expected, observed in (
            ("whole group swap", 7, lambda v: [*v[:-4], 2048, 2049, 2050, 2051], 2051, 2052, 2044, 2044, 2048),
            ("order only", 4, lambda v: [v[-1], *v[:-1]], 6, 9, 0, 0, 8),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                logs = self.logs | {name: self.change(self.logs[name], frame, "selected", change)}
                proof = self.capture(Path(tmp), logs)
                self.assertEqual((proof["status"], proof["checks"], proof["controls"]), ("FAIL", 28, 16))
                first = proof["first"]
                self.assertEqual(first, {
                    "evidence": name, "frame": frame, "layer": 7, "start": start, "end": end,
                    "field": "selected", "index": index, "expected": expected, "observed": observed,
                })
                self.assertIs(type(first["expected"]), int)
                self.assertIs(type(first["observed"]), int)
                self.assert_z07_blocks_tail(logs, proof)

    def test_later_corruption_takes_precedence_over_numeric_drift(self):
        name = "z07-formula-7.log"
        raw = self.logs[name]
        for why, bad in (
            ("frame count", b"".join(raw.splitlines(keepends=True)[:-1])),
            ("frame count", raw + raw.splitlines(keepends=True)[0]),
            ("schedule", self.change(raw, 1, "start", float)),
            ("schedule", self.change(raw, 1, "input", lambda _: "0" * 64)),
            ("selected", self.change(raw, 1, "selected", lambda v: [False, *v[1:]])),
            ("selected", self.change(raw, 1, "selected", lambda v: [8, *v[1:]])),
            *((f":{frame} selected IDs", bad) for frame, bad in self.broken_selections(raw)),
            ("packed", self.change(raw, 2, "packed", lambda v: [[4.0, v[0][1]]])),
            ("group", self.change(raw, 1, "group", lambda v: [str(v[0]), *v[1:]])),
            ("group", self.change(raw, 1, "group", lambda v: [float("nan"), *v[1:]])),
            ("tail", self.change(raw, 4, "tail", lambda v: [[v[0][0], v[0][1][:-1]]])),
            ("controls", self.change(raw, 5, "rejected", lambda _: [])),
        ):
            with self.subTest(why=why), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                logs = self.numeric_drift() | {name: bad}
                for key, value in logs.items():
                    (out / key).write_bytes(value)
                files = {key: hashlib.sha256(value).hexdigest() for key, value in logs.items()}
                with self.assertRaisesRegex(ValueError, rf"{name}.*{why}"):
                    self.runner["z07_result"](self.base, out, self.plan, files=files)

    def test_partial_group_in_disposable_oracle_is_rejected(self):
        import numpy as np

        relative = Path("v019-y07-01/reference-v2")
        source = self.base / relative
        manifest = (source / "reference.json").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), self.plan["spec"]["qsa_reference"])
        manifest = json.loads(manifest)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / relative
            root.mkdir(parents=True)
            for name, info in manifest["artifacts"].items():
                raw = (source / name).read_bytes()
                self.assertEqual(info, {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
                (root / name).write_bytes(raw)
            name = "formula-7.npz"
            with np.load(root / name, allow_pickle=False) as original:
                arrays = dict(original)
            ids = arrays["2052_rows"]
            arrays["2052_rows"] = np.asarray(self.partial_group(ids.tolist()), dtype=ids.dtype)
            np.savez(root / name, **arrays)
            raw = (root / name).read_bytes()
            manifest["artifacts"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            raw = json.dumps(manifest).encode()
            (root / "reference.json").write_bytes(raw)
            plan = dict(self.plan, spec=dict(self.plan["spec"], qsa_reference=hashlib.sha256(raw).hexdigest()))
            out = base / "captures"
            out.mkdir()
            for log, data in self.logs.items():
                (out / log).write_bytes(data)
            with self.assertRaisesRegex(ValueError, r"Z07 reference selected IDs formula-7\.npz"):
                self.runner["z07_result"](base, out, plan, files=self.summary["files"])

    def test_replay_rejects_bytes_not_in_the_capture_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, raw in self.numeric_drift().items():
                (out / name).write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "z07-upstream-3.log.*capture digest"):
                self.runner["z07_result"](self.base, out, self.plan, files=self.summary["files"])

    def test_corruption_and_child_errors_are_incomplete_at_cli_boundary(self):
        main = self.runner["main"]
        name = "z07-formula-7.log"
        raw = self.logs[name]
        for mode, data, options, why in (
            ("truncated", b"".join(raw.splitlines(keepends=True)[:-1]), {}, name + " frame count"),
            *((f"selected-{frame}", bad, {}, f"{name}:{frame} selected IDs")
              for frame, bad in self.broken_selections(raw)),
            ("exit", raw, {"child_exit": 7}, name + " child exit"),
            ("launch", raw, {"launch_error": True}, "fixture launch failed"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                logs = self.numeric_drift() | {name: data}
                stdout, stderr = StringIO(), StringIO()

                # Enter the actual capture/replay step instead of running the unrelated suite jobs.
                def capture_z07(*_, out=out, logs=logs, options=options):
                    proof = self.capture(out, logs, **options)
                    self.fail(f"invalid evidence returned a verdict: {proof}")

                with (
                    patch.dict(main.__globals__, run_or_repeat=capture_z07),
                    redirect_stderr(stderr),
                    redirect_stdout(stdout),
                    self.assertRaises(SystemExit) as exit_code,
                ):
                    main(list(map(str, (self.exe, self.base, out))))
                self.assertEqual(exit_code.exception.code, 4)
                self.assertTrue(stderr.getvalue().startswith("INCOMPLETE "), stderr.getvalue())
                self.assertIn(why, stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
                self.assertFalse((out / "summary.json").exists())
                if not options:
                    self.assertEqual({key: (out / key).read_bytes() for key in logs}, logs)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])