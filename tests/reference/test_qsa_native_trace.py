"""Red/green tests for the archived native cutoff evidence."""

import argparse
import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np


class Cutoff(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).with_name("qsa_native_trace.py")
        self.assertTrue(module.is_file(), "missing native trace auditor")
        self.describe = runpy.run_path(str(module))["describe"]

    def test_padding_changes_only_split_ties(self):
        scores = np.r_[np.ones(511), -0.0, 0.0, -np.inf].astype("<f4")
        prefix = np.arange(512, dtype="<i2")
        window = prefix.copy()
        window[-1] = 512
        r = self.describe(scores, 2052, 2056, window, prefix)
        self.assertEqual(r["cutoff_bits"], 0x80000000)
        self.assertEqual(r["window_only"], [512])
        self.assertEqual(r["prefix_only"], [511])
        self.assertEqual(r["ties"], [511, 512])
        self.assertEqual(r["stable_only"], [511])
        scores[512] = np.nextafter(np.float32(0), np.float32(1))
        with self.assertRaisesRegex(ValueError, "strictly better"):
            self.describe(scores, 2052, 2056, window, prefix)

    def test_window_and_duplicate_guards(self):
        scores = np.r_[np.ones(513), -np.inf].astype("<f4")
        ids = np.arange(512, dtype="<i2")
        for bad in (ids.copy(), np.repeat(ids[0], 512), ids.astype("<f4")):
            if np.array_equal(bad, ids) and bad.dtype == ids.dtype:
                bad[-1] = 513
            with self.assertRaises(ValueError):
                self.describe(scores, 2052, 2056, ids, bad)
        for bad in (0.0, np.nan, np.inf):
            scores[-1] = bad
            with self.assertRaises(ValueError):
                self.describe(scores, 2052, 2056, ids, ids)


class Receipt(unittest.TestCase):
    @staticmethod
    def record(trace, files):
        return {
            "schema": "lf-qsa-native-trace-v1",
            "sources": trace["hashes"](),
            "refs": {key: item[1] for key, item in trace["PINS"].items()},
            "environment": {
                "torch": "2.14.0+cu126",
                "numpy": "2.5.3",
                "transformers": "5.28.0.dev0",
                "threads": 1,
                "device": "cpu",
            },
            "files": files,
        }

    def check_cli_receipt(self, *, audit):
        module = Path(__file__).with_name("qsa_native_trace.py")
        trace = runpy.run_path(str(module))
        parse_args = argparse.ArgumentParser.parse_args
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "capture"
            path = out / "qsa-trace.json"
            counts = {mode: {"rows": i} for i, mode in enumerate(trace["PRECISIONS"], 1)}
            attachments = {out / f"{mode}.npz": mode.encode() for mode in counts}
            replay = {mode: {"counts": value} for mode, value in counts.items()}
            receipt = self.record(
                trace,
                {
                    mode: {
                        "sha256": trace["sha"](attachments[out / f"{mode}.npz"]),
                        "replay": value,
                    }
                    for mode, value in replay.items()
                },
            )
            raw = json.dumps(receipt, indent=2).encode()
            reads = []

            def read_observed(candidate, maximum):
                if candidate == path:
                    reads.append(candidate)
                if candidate in attachments:
                    return attachments[candidate]
                return trace["read"](candidate, maximum)

            def publish_fixture(root, dest):
                self.assertEqual((root, dest), (base, out))
                dest.mkdir()
                path.write_bytes(raw)
                return dest

            def parse_with_fixture(parser):
                args = parse_args(parser)
                # Keep the actual CLI and receipt validation; replace only model/array inputs.
                sys.modules["__main__"].__dict__.update(
                    trace=publish_fixture,
                    anchors=lambda *_: {},
                    arrays=lambda mode, *_: replay[mode],
                    read=read_observed,
                )
                return args

            argv = [str(module), str(base), str(out)]
            if audit:
                publish_fixture(base, out)
                argv.append("--audit")
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", argv),
                patch.object(argparse.ArgumentParser, "parse_args", parse_with_fixture),
                redirect_stdout(stdout),
            ):
                runpy.run_path(str(module), run_name="__main__")
            self.assertEqual(stdout.getvalue().splitlines(), [f"REPLAY {counts} {trace['sha'](raw)}"])
            self.assertEqual(reads, [path])

    def test_audit_cli_prints_digest_from_its_only_receipt_read(self):
        self.check_cli_receipt(audit=True)

    def test_capture_cli_prints_digest_from_its_only_receipt_read(self):
        self.check_cli_receipt(audit=False)

    def test_replay_reads_the_sealed_receipt_once(self):
        replay = runpy.run_path(str(Path(__file__).with_name("qsa_selector_replay.py")))
        trace = replay["TRACE"]
        checked = trace["check"].__globals__
        original_read = trace["read"]
        reads = []

        def read_once(path, maximum):
            if path.name == "qsa-trace.json":
                reads.append(path)
            return original_read(path, maximum)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace_dir = root / "capture"
            trace_dir.mkdir()
            receipt = self.record(trace, {key: {} for key in trace["PRECISIONS"]})
            path = trace_dir / "qsa-trace.json"
            raw = json.dumps(receipt).encode()
            path.write_bytes(raw)
            with patch.dict(trace, read=read_once), patch.dict(checked, read=read_once):
                with self.assertRaisesRegex(ValueError, r"expected regular file: .*fp32\.npz"):
                    replay["replay"](
                        root / "engine.exe", root, trace_dir, trace["sha"](raw), root / "replay.json"
                    )
                self.assertEqual(reads, [path])
                reads.clear()
                with self.assertRaisesRegex(ValueError, "trace seal"):
                    replay["replay"](
                        root / "engine.exe", root, trace_dir, "0" * 64, root / "replay.json"
                    )
                self.assertEqual(reads, [path])
            self.assertFalse((root / "replay.json").exists())


class Destination(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).with_name("qsa_native_trace.py")
        self.trace = runpy.run_path(str(module))["trace"]

    def rejected_before_mkdir(self, base, out):
        with patch.object(Path, "mkdir", side_effect=AssertionError("output mkdir reached")) as mkdir:
            with self.assertRaisesRegex(ValueError, "output in reference"):
                self.trace(base, out)
            mkdir.assert_not_called()
        self.assertFalse(out.exists())

    def test_nested_sealed_batch_destinations_are_rejected_before_mkdir(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            for folder in (
                "close-v0133-01/refs/stable",
                "v015-y11-long-01/q8-stable",
                "d14-044222/v48-final",
            ):
                with self.subTest(folder=folder):
                    parent = base / folder
                    parent.mkdir(parents=True)
                    self.rejected_before_mkdir(base, parent / "fresh")

    def test_resolved_pinned_leaf_is_still_protected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            folder, _ = self.trace.__globals__["PINS"]["fp32"]
            leaf, target = base / folder, base / "resolved-pin"
            target.mkdir()
            resolve = Path.resolve

            def resolve_alias(path, *, strict=False):
                return resolve(target if path == leaf else path, strict=strict)

            with patch.object(Path, "resolve", resolve_alias):
                self.rejected_before_mkdir(base, target / "fresh")

    def test_unrelated_fresh_destination_is_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "d14-044222-fresh"
            with (
                patch.object(runpy, "run_path", side_effect=RuntimeError("stop before model")),
                self.assertRaisesRegex(RuntimeError, "stop before model"),
            ):
                self.trace(base, out)
            self.assertTrue(out.is_dir())
            self.assertEqual(list(out.iterdir()), [])

    def test_preflight_returns_the_canonical_fresh_path_without_creating_it(self):
        check_output = self.trace.__globals__["check_output"]
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve(strict=True)
            (base / "neighbor").mkdir()
            out = base / "neighbor" / ".." / "fresh"
            self.assertEqual(check_output(base, out), base / "fresh")
            self.assertFalse((base / "fresh").exists())


class ReplayDestination(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).with_name("qsa_selector_replay.py")
        self.replay = runpy.run_path(str(module))["replay"]
        self.trace = self.replay.__globals__["TRACE"]

    def rejected_before_audit(self, base, trace, out, message, error=ValueError):
        check = Mock(side_effect=AssertionError("trace audit reached"))
        write = Mock(side_effect=AssertionError("replay write reached"))
        with (
            patch.dict(self.trace, check=check, write=write),
            patch.object(subprocess, "Popen", side_effect=AssertionError("candidate launched")) as child,
            self.assertRaisesRegex(error, message),
        ):
            self.replay(base / "never-run.exe", base, trace, "0" * 64, out)
        check.assert_not_called()
        write.assert_not_called()
        child.assert_not_called()

    def test_sibling_inside_each_sealed_batch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            for name in ("close-v0133-01", "v015-y11-long-01", "d14-044222"):
                with self.subTest(batch=name):
                    parent = base / name
                    parent.mkdir()
                    out = parent / "replay.json"
                    self.rejected_before_audit(base, parent / "capture", out, "output in reference")
                    self.assertFalse(out.exists())

    @unittest.skipUnless(sys.platform == "win32", "requires a Windows directory junction")
    def test_resolved_input_leaves_are_read_only_for_trace_and_replay(self):
        for folder in (
            "close-v0133-01/refs/native/a/native",
            "close-v0133-01/refs/stable/a/stable",
            "v015-y11-long-01/q8-native",
            "v015-y11-long-01/q8-stable",
            "d14-044222/v45/y03-native",
            "d14-044222/v45/native-tail",
        ):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                base, target = root / "base", root / "sealed"
                leaf = base / folder
                leaf.parent.mkdir(parents=True)
                target.mkdir()
                subprocess.run(
                    ["cmd.exe", "/d", "/c", "mklink", "/J", str(leaf.relative_to(root)), target.name],
                    cwd=root,
                    check=True,
                    capture_output=True,
                )
                self.assertTrue(leaf.is_junction())
                self.assertEqual(leaf.resolve(strict=True), target.resolve(strict=True))
                batch = base / Path(folder).parts[0]
                self.assertFalse(target.resolve().is_relative_to(batch.resolve()))
                for parent in (leaf, target):
                    with self.subTest(writer="trace", via=parent.name):
                        with (
                            patch.object(Path, "mkdir", side_effect=AssertionError("output mkdir reached")) as mkdir,
                            patch.object(runpy, "run_path", side_effect=AssertionError("model reached")) as model,
                            patch.object(subprocess, "Popen", side_effect=AssertionError("candidate launched")) as child,
                            self.assertRaisesRegex(ValueError, "output in reference"),
                        ):
                            self.trace["trace"](base, parent / "capture")
                        mkdir.assert_not_called()
                        model.assert_not_called()
                        child.assert_not_called()
                    with self.subTest(writer="replay", via=parent.name):
                        self.rejected_before_audit(
                            base, target / "capture", parent / "replay.json", "output in reference"
                        )
                self.assertEqual(list(target.iterdir()), [])

    def test_destination_outside_trace_parent_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            trace = base / "batch" / "capture"
            trace.mkdir(parents=True)
            out = base / "replay.json"
            self.rejected_before_audit(base, trace, out, "invalid evidence destination")
            self.assertFalse(out.exists())

    def test_existing_destination_is_rejected_without_audit_or_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "replay.json"
            out.write_bytes(b"prior synthetic report")
            self.rejected_before_audit(
                base, base / "capture", out, "output already exists", FileExistsError
            )
            self.assertEqual(out.read_bytes(), b"prior synthetic report")


class BinaryPaths(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).with_name("qsa_selector_replay.py")
        self.replay = runpy.run_path(str(module))["replay"]
        self.dispatch = self.replay.__globals__
        self.trace = self.dispatch["TRACE"]

    def test_replay_uses_both_resolved_binary_paths_for_launch_and_recheck(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(strict=True)
            base, trace_dir = root / "refs", root / "capture"
            base.mkdir()
            trace_dir.mkdir()
            exe_arg, stl_arg = Path("engine.exe"), Path("probe.exe")
            exe, stl = root / exe_arg, root / stl_arg
            exe.write_bytes(b"candidate fixture")
            stl.write_bytes(b"MSVC fixture")

            raw = b"synthetic attachment"
            sha = self.trace["sha"]
            report = {"files": {"fp32": {"sha256": sha(raw)}}}
            scores = np.zeros((1, 2, 1), dtype="<f4")
            picks = np.zeros((1, 2, 1), dtype="<i2")
            arrays = {"scores": scores, "window": picks, "prefix": picks}
            good = (self.dispatch["frame"](1, [0.0]), b"\x00\x00")
            calls = []
            resolve, read_bytes = Path.resolve, Path.read_bytes

            def observe_resolve(path, *, strict=False):
                if path.name in (exe.name, stl.name):
                    calls.append(("resolve", path, strict))
                return resolve(path, strict=strict)

            def observe_read(path):
                calls.append(("read", path))
                return read_bytes(path)

            out = root / "replay.json"
            check = Mock(return_value=report)
            child = Mock(return_value=sha(good[1]))
            with (
                chdir(root),
                patch.dict(self.dispatch, child=child, synthetic=lambda: iter((good,))),
                patch.dict(
                    self.trace,
                    check=check,
                    read=lambda *_: raw,
                    PRECISIONS=("fp32",),
                    expected=lambda: iter((("cold", 4, 4),)),
                    load_capture=lambda _: arrays,
                ),
                patch.object(
                    self.dispatch["subprocess"], "run", return_value=Mock(returncode=2, stdout=b"")
                ) as controls,
                patch.object(Path, "resolve", observe_resolve),
                patch.object(Path, "read_bytes", observe_read),
                redirect_stdout(io.StringIO()),
            ):
                self.replay(exe_arg, base, trace_dir, "0" * 64, out, stl_arg)

            check.assert_called_once_with(base, trace_dir, seal="0" * 64)
            self.assertEqual([call.args[0] for call in child.call_args_list], [exe, stl] * 3)
            self.assertEqual([call.args[0][0] for call in controls.call_args_list], [exe] * 7)
            self.assertEqual(
                calls,
                [
                    ("resolve", exe_arg, True), ("resolve", stl_arg, True),
                    ("read", exe), ("read", stl), ("read", exe), ("read", stl),
                ],
            )
            data = json.loads(out.read_bytes())
            self.assertEqual(
                (data["exe"], data["msvc_probe"]), (sha(exe.read_bytes()), sha(stl.read_bytes()))
            )

    def test_non_file_binaries_are_rejected_before_hashing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            regular, directory = root / "file.exe", root / "directory.exe"
            regular.write_bytes(b"binary fixture")
            directory.mkdir()
            out = root / "replay.json"
            for exe, stl in ((directory, regular), (regular, directory)):
                with (
                    self.subTest(exe=exe.name, stl=stl.name),
                    patch.dict(self.trace, check=lambda *_, **__: {}),
                    patch.object(Path, "read_bytes", side_effect=AssertionError("binary hash reached")),
                    self.assertRaisesRegex(ValueError, "expected regular executable"),
                ):
                    self.replay(exe, root, root / "trace", "0" * 64, out, stl)
            self.assertFalse(out.exists())


class Archive(unittest.TestCase):
    def setUp(self):
        self.trace = runpy.run_path(str(Path(__file__).with_name("qsa_native_trace.py")))
        self.scores = np.arange(16, dtype="<f4").reshape(1, 2, 8)
        self.picks = np.arange(8, dtype="<i2").reshape(1, 2, 4)

    def capture(self, *, prefix=None):
        out = io.BytesIO()
        np.savez(
            out, scores=self.scores, window=self.picks, prefix=self.picks if prefix is None else prefix
        )
        return out.getvalue()

    def settings(self, read):
        return patch.dict(
            read.__globals__, WIDTH=8, BUDGET=4, expected=lambda: iter((("cold", 2052, 2052),))
        )

    def test_wrong_shape_rejected_before_array_decoding(self):
        inspect = self.trace["arrays"]
        data = self.capture(prefix=self.picks[..., :3])
        with (
            self.settings(inspect),
            patch.object(np, "load", side_effect=AssertionError("decoded too early")),
            patch.object(np, "frombuffer", side_effect=AssertionError("decoded too early")),
            self.assertRaisesRegex(ValueError, r"NPY layout: prefix\.npy"),
        ):
            inspect("fp32", data, {})

    def test_exact_layout_and_data_length(self):
        self.assertIn("load_capture", self.trace, "a single preflighted reader is required")
        load = self.trace["load_capture"]
        data = self.capture()
        with self.settings(load):
            got = load(data)
            np.testing.assert_array_equal(got["scores"], self.scores)
            np.testing.assert_array_equal(got["window"], self.picks)
            np.testing.assert_array_equal(got["prefix"], self.picks)
            bad = io.BytesIO()
            with ZipFile(io.BytesIO(data)) as src, ZipFile(bad, "w") as dest:
                for name in src.namelist():
                    dest.writestr(name, src.read(name) + (b"\n" if name == "window.npy" else b""))
            with self.assertRaisesRegex(ValueError, r"NPY member length: window\.npy"):
                load(bad.getvalue())


if __name__ == "__main__":
    unittest.main()
