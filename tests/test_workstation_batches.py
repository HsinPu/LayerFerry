import hashlib
import json
import os
import runpy
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class Batches(unittest.TestCase):
    def setUp(self):
        module = Path(__file__).with_name("workstation_batches.py")
        self.assertTrue(module.is_file(), "missing history guard")
        self.m = runpy.run_path(str(module))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root / "first"
        self.original.mkdir()
        self.ident = self.m["identity"](self.original)
        self.report = {
            "directory": self.ident,
            "suite_id": "a" * 64,
            "exe": "c" * 64,
            "status": "FAIL",
            "history": [],
            "attempt": 1,
        }
        self.plan = {"suite_id": self.report["suite_id"], "exe_sha256": self.report["exe"]}
        self.path = self.original / "summary.json"
        raw = json.dumps(self.report).encode()
        self.path.write_bytes(raw)
        self.pin = hashlib.sha256(raw).hexdigest()

    def test_summary_digest_reads_at_most_limit_plus_one(self):
        limit = 16 << 20
        for extra in (0, 1):
            with self.subTest(extra=extra):
                raw = b" " * (limit + extra)
                self.path.write_bytes(raw)
                with (
                    self.path.open("rb") as f,
                    patch.object(f, "read", wraps=f.read) as read,
                    patch("io.open", return_value=f),
                    patch("builtins.open", return_value=f),
                ):
                    if extra:
                        with self.assertRaisesRegex(ValueError, "seal"):
                            self.m["digest"](self.path)
                    else:
                        self.assertEqual(self.m["digest"](self.path), hashlib.sha256(raw).hexdigest())
                    read.assert_called_once_with(limit + 1)

    def test_summary_digest_validates_opened_file_before_reading(self):
        with (
            self.path.open("rb") as f,
            patch.object(f, "read", wraps=f.read) as read,
            patch("io.open", return_value=f),
            patch("builtins.open", return_value=f),
            patch("os.fstat", return_value=SimpleNamespace(st_mode=stat.S_IFDIR)) as fstat,
        ):
            fd = f.fileno()
            with self.assertRaisesRegex(ValueError, "seal"):
                self.m["digest"](self.path)
            fstat.assert_called_once_with(fd)
            read.assert_not_called()

    def test_summary_digest_rejects_indirect_ancestors(self):
        for detector in ("is_symlink", "is_junction"):
            opened = Mock()
            with (
                self.subTest(detector=detector),
                patch.object(Path, detector, lambda path: path == self.original),
                patch("io.open", opened),
                patch("builtins.open", opened),
            ):
                with self.assertRaisesRegex(ValueError, "seal"):
                    self.m["digest"](self.path)
                opened.assert_not_called()

    def test_relocation(self):
        self.m["guard"](self.original, self.report)
        copy = self.root / "copy"
        shutil.copytree(self.original, copy)
        with self.assertRaises(ValueError):
            self.m["guard"](copy, self.report)
        self.original.rename(self.root / "moved")
        copy.rename(self.original)
        with self.assertRaises(ValueError):
            self.m["guard"](self.original, self.report)

    def test_pending_and_revocation(self):
        pending = self.original / "batch.revoked.json.tmp"
        final = self.original / "batch.revoked.json"
        pending.touch()
        with self.assertRaisesRegex(ValueError, "revoked or pending"):
            self.m["guard"](self.original, self.report)
        with self.assertRaisesRegex(ValueError, "revoked or pending"):
            self.m["revoke"](self.original, self.pin, self.plan, "invalid")
        self.assertEqual(pending.read_bytes(), b"")
        self.assertFalse(final.exists())
        pending.unlink()
        with (
            patch.object(json, "loads") as parse,
            self.assertRaisesRegex(ValueError, "summary pin"),
        ):
            self.m["revoke"](self.original, "0" * 64, self.plan, "invalid")
        parse.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unknown reason"):
            self.m["revoke"](self.original, self.pin, self.plan, "unknown")
        self.assertEqual(list(self.original.glob("batch.revoked.json*")), [])
        self.m["guard"](self.original, self.report)
        self.m["revoke"](self.original, self.pin, self.plan, "damaged")
        self.assertFalse(pending.exists())
        self.assertEqual(
            json.loads(final.read_bytes()),
            {"seal": self.pin, "suite_id": self.report["suite_id"], "reason": "damaged"},
        )
        marker = final.read_bytes()
        with self.assertRaisesRegex(ValueError, "revoked or pending"):
            self.m["revoke"](self.original, self.pin, self.plan, "withdrawn")
        self.assertEqual(final.read_bytes(), marker)
        self.assertFalse(pending.exists())
        self.assertEqual(self.m["digest"](self.path), self.pin)
        with self.assertRaises(ValueError):
            self.m["guard"](self.original, self.report)

    def test_revocation_checks_fields_in_the_pinned_summary(self):
        for key, value, message in (
            ("suite_id", "b" * 64, "foreign revocation"),
            ("exe", "d" * 64, "foreign revocation"),
            ("directory", self.ident, "relocated or replaced directory"),
        ):
            with self.subTest(key=key):
                root = self.root / key
                root.mkdir()
                record = dict(self.report, directory=self.m["identity"](root))
                # Unsealed caller fields must not override those in the pinned snapshot.
                plan = record | self.plan
                raw = json.dumps(record | {key: value}).encode()
                (root / "summary.json").write_bytes(raw)
                with self.assertRaisesRegex(ValueError, message):
                    self.m["revoke"](root, hashlib.sha256(raw).hexdigest(), plan, "invalid")
                self.assertEqual(list(root.glob("batch.revoked.json*")), [])

    def test_revocation_rejects_duplicate_summary_fields(self):
        raw = b'{"suite_id":null,' + self.path.read_bytes()[1:]
        self.path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.m["revoke"](
                self.original, hashlib.sha256(raw).hexdigest(), self.report | self.plan, "invalid"
            )
        self.assertEqual(list(self.original.glob("batch.revoked.json*")), [])

    def test_revocation_refuses_moved_batch_before_marker(self):
        moved = self.original.rename(self.root / "moved")
        self.assertEqual(self.m["digest"](moved / "summary.json"), self.pin)
        with self.assertRaisesRegex(ValueError, "relocated or replaced directory"):
            self.m["revoke"](moved, self.pin, self.plan, "invalid")
        self.assertEqual(list(moved.glob("batch.revoked.json*")), [])

    def test_revocation_rechecks_pin_before_pending(self):
        revoke = self.m["revoke"]
        with (
            patch.dict(revoke.__globals__, {"digest": Mock(return_value="0" * 64)}),
            self.assertRaisesRegex(ValueError, "changed summary"),
        ):
            revoke(self.original, self.pin, self.plan, "invalid")
        self.assertEqual(list(self.original.glob("batch.revoked.json*")), [])

    def test_revocation_keeps_pending_if_summary_changes_before_publish(self):
        sync = os.fsync

        def change_after_sync(fd):
            sync(fd)
            with self.path.open("ab") as stream:
                stream.write(b"\n")

        with (
            patch("os.fsync", side_effect=change_after_sync),
            self.assertRaisesRegex(ValueError, "changed during revoke"),
        ):
            self.m["revoke"](self.original, self.pin, self.plan, "invalid")
        self.assertTrue((self.original / "batch.revoked.json.tmp").is_file())
        self.assertFalse((self.original / "batch.revoked.json").exists())
        with self.assertRaisesRegex(ValueError, "revoked or pending"):
            self.m["guard"](self.original, self.report)

    def test_history(self):
        entry = self.m["entry"](self.original, self.pin, self.report)

        def check(path, seal):
            self.assertEqual((path, seal), (self.original, self.pin))
            self.m["guard"](path, self.report)
            return self.report

        self.assertEqual(self.m["history"]([entry], "a" * 64, check), [entry])
        for bad in ([entry, entry], [dict(entry, status="SUBSET_PASS")], [dict(entry, attempt=2)]):
            with self.assertRaises(ValueError):
                self.m["history"](bad, "a" * 64, check)
        with self.assertRaises(ValueError):
            self.m["history"]([entry], "b" * 64, check)
        self.m["revoke"](self.original, self.pin, self.plan, "damaged")
        with self.assertRaises(ValueError):
            self.m["history"]([entry], "a" * 64, check)

    def cli(self, *args, **hooks):
        main = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))["main"]
        out, err = StringIO(), StringIO()
        argv = [str(self.root / "fixture.exe"), str(self.root), str(self.original), *args]
        hooks["discover"] = Mock(return_value=self.plan)
        with (
            patch.dict(main.__globals__, hooks),
            redirect_stdout(out),
            redirect_stderr(err),
            self.assertRaises(SystemExit) as status,
        ):
            main(argv)
        return status.exception.code, out.getvalue(), err.getvalue()

    def test_cli_revokes_without_audit_or_separate_summary_read(self):
        unused = Mock(side_effect=AssertionError("no evidence replay or separate read"))
        hooks = {"read": unused, "summarize": unused}
        code, out, err = self.cli("--revoke", "0" * 64, "damaged", **hooks)
        self.assertEqual((code, out), (4, ""))
        self.assertIn("summary pin", err)
        self.assertEqual(list(self.original.glob("batch.revoked.json*")), [])
        self.assertEqual(
            self.cli("--revoke", self.pin, "damaged", **hooks), (0, f"REVOKED {self.pin}\n", "")
        )
        unused.assert_not_called()
        self.assertTrue((self.original / "batch.revoked.json").is_file())
        self.assertEqual(self.m["digest"](self.path), self.pin)

    def test_cli_audit_and_t09_read_the_sealed_summary(self):
        targets = runpy.run_path(str(Path(__file__).with_name("workstation_matrix.py")))["TARGETS"]
        report = dict(
            self.report,
            location=str(self.original.resolve()),
            status="SUBSET_PASS",
            matrix={
                k: {"target": target, "status": "PASS", "observed": "PASS", "blocked_by": []}
                for k, target in targets.items()
            },
            t03=False,
            release=False,
            selectors={},
            y11_long={"selectors": {}},
            references={},
            native_tail={"selectors": {}},
        )
        raw = json.dumps(report, indent=2).encode()
        self.path.write_bytes(raw)
        seal = hashlib.sha256(raw).hexdigest()
        unused = Mock(side_effect=AssertionError("use the bounded batch summary reader"))
        hooks = {"read": unused, "summarize": Mock(return_value=report)}
        code, out, err = self.cli("--audit", seal, **hooks)
        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"AUDIT OK {seal}", out)
        code, out, err = self.cli("--t09", seal, **hooks)
        self.assertEqual((code, err), (0, ""))
        decision = json.loads(out)
        self.assertEqual(decision["counts"], {"PASS": len(targets)})
        self.assertEqual(decision["attempts"][0]["seal"], seal)
        self.assertIs(decision["t03"], False)
        self.assertIs(decision["release"], False)
        unused.assert_not_called()
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.original.glob("batch.revoked.json*")), [])


if __name__ == "__main__":
    unittest.main()
