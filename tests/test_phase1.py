import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path


class Phase(unittest.TestCase):
    def setUp(self):
        p = Path(__file__).with_name("phase1.py")
        self.assertTrue(p.is_file(), "missing CPU phase driver")
        self.h = runpy.run_path(str(p))

    def test_exact_not_count(self):
        diff = self.h["difference"]
        row = ["length-2052-0.npz", "a", "logits", 2, 0.11, 0.12, 1]
        self.assertEqual(diff([row], [row])["kind"], "KNOWN_FAILURE")
        changed = diff([row], [row[:-1] + [2]])
        self.assertEqual((changed["kind"], changed["new"], changed["removed"]), ("REGRESSION", 1, 1))
        self.assertEqual(diff([row], [])["kind"], "CLEARED")
        self.assertEqual(diff([], [])["kind"], "PASS")

    def test_resume_requires_complete_unmodified_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "a").write_bytes(b"x")
            seal = self.h["seal"]
            check = self.h["check"]
            pin = seal(folder, "PASS", {"key": "one"})
            check(folder, pin, "one")
            for digest, key in [(pin, "two"), ("0" * 64, "one")]:
                with self.assertRaises(ValueError):
                    check(folder, digest, key)
            with self.assertRaises(FileExistsError):
                seal(folder, "PASS", {"key": "one"})
            (folder / "a").write_bytes(b"y")
            with self.assertRaises(ValueError):
                check(folder, pin, "one")

    def test_moved_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            pin = self.h["seal"](old, "PASS", {"key": "k"})
            moved = old.rename(Path(tmp) / "moved")
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["check"](moved, pin, "k")

    def test_copy_before_revocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            watch = old / "short/lf-test/watch"
            watch.mkdir(parents=True)
            pin = self.h["seal"](old, "PASS", {"key": "k", "scope": "references"})
            clone = shutil.copytree(old, Path(tmp) / "clone")
            (watch / "t00-001.revoked.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "revoked"):
                self.h["check"](old, pin, "k")
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["check"](clone, pin, "k")
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["audit"](clone, pin, "k")

    def test_same_path_different_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            pin = self.h["seal"](old, "PASS", {"key": "k"})
            moved = old.rename(Path(tmp) / "moved")
            shutil.copytree(moved, old)
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["check"](old, pin, "k")

    def test_legacy_unbound_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            file = p / "batch.json"
            file.write_text(json.dumps({"details": {"key": "k"}, "files": {}, "status": "PASS"}))
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["check"](p, self.h["sha"](file), "k")

    def test_audit_rejects_substituted_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            child = Path(tmp) / "child"
            child.mkdir()
            pin = self.h["seal"](old, "PASS", {"key": "k", "scope": "references"})
            h = self.h["seal"](
                child, "FAIL", {"key": "k", "scope": "cpu", "parent": {"path": str(old), "pin": pin}}
            )
            shutil.copytree(old.rename(Path(tmp) / "moved"), old)
            with self.assertRaisesRegex(ValueError, "location"):
                self.h["audit"](child, h, "k")

    def test_failed_not_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = self.h["seal"](p, "FAIL", {"key": "same"})
            with self.assertRaises(ValueError):
                self.h["check"](p, pin, "same")

    def test_gate(self):
        for count in [48, 50]:
            self.assertFalse(
                self.h["gate"]({"native": {"passed": count}, "stable": {"passed": 50}})["cuda_ready"]
            )

    def test_no_partial_measurement(self):
        with self.assertRaises(ValueError):
            self.h["timing"]([], [])

    def test_audit_rejects_damaged_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old"
            new = root / "new"
            old.mkdir()
            new.mkdir()
            parent = self.h["seal"](old, "PASS", {"scope": "references", "key": "key"})
            child = self.h["seal"](
                new, "FAIL", {"scope": "cpu", "key": "key", "parent": {"path": str(old), "pin": parent}}
            )
            (old / "late").touch()
            with self.assertRaisesRegex(ValueError, "damaged"):
                self.h["audit"](new, child, "key")

    def test_cut_between_flush_and_rename(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            new = Path(tmp) / "new"
            new.mkdir()
            with (
                patch.object(Path, "rename", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.h["seal"](old, "PASS", {"key": "a"})
            self.assertTrue((old / "batch.tmp").is_file())
            self.assertFalse((old / "batch.json").exists())
            with self.assertRaises(ValueError):
                self.h["check"](old, self.h["sha"](old / "batch.tmp"), "a")
            pin = self.h["seal"](new, "PASS", {"key": "a"})
            self.h["check"](new, pin, "a")
            self.assertTrue((old / "batch.tmp").is_file())

    def test_known_plus_regression(self):
        row = ["length-2053-0.npz", "b", "logits", 5, -0.4, 0.3, 2]
        extra = ["long-decode-127.npz", "a", "logits", 0, 1.0, 0.0, 1]
        x = self.h["difference"]([row], [row, extra])
        self.assertEqual((x["known"], x["new"], x["first_new"]), (1, 1, extra))
        self.assertEqual(self.h["difference"]([row], [row, row])["new"], 1)

    def test_discarded_warm_state(self):
        ids = [1] * 32
        runs = [
            {
                "version": "0.1.30",
                "pid": p,
                "model": "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805",
                "load_ns": 1,
                "samples": [
                    {"label": k, "elapsed_ns": 1000000000, "processed": 32, "ids": ids.copy()}
                    for k in ("cold", "warm")
                ],
            }
            for p in range(1, 4)
        ]
        self.assertEqual(self.h["timing"](runs, ids)["warm_tokens_per_s"], 32)
        runs[2]["samples"][1]["ids"][-1] = 2
        with self.assertRaises(ValueError):
            self.h["timing"](runs, ids)

    def test_frozen_order(self):
        plan = self.h["plan"]()
        self.assertEqual(len(plan["cases"]), 9)
        self.assertEqual(
            [v["id"] for v in plan["cases"][4:]],
            ["native-replay", "native-compare", "stable-replay", "stable-compare", "timing"],
        )


if __name__ == "__main__":
    unittest.main()
