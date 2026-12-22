import runpy
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Offline(unittest.TestCase):
    def setUp(self):
        script = HERE / "offline_env.py"
        self.assertTrue(script.exists(), "no Y12 offline checker")
        self.c = runpy.run_path(str(script))

    def test_lock(self):
        parse = self.c["parse_lock"]
        line = "torch==2.14.0+cu126 --hash=sha256:" + "1" * 64
        self.assertEqual(parse(line), {"torch": ("2.14.0+cu126", "1" * 64)})
        for invalid in [
            "",
            line[:-1],
            line + "\n" + line,
            line + " --extra-index-url https://example.org",
            line.replace("==", ">="),
            line.replace("torch", "../torch"),
            "--find-links other",
        ]:
            with self.assertRaises(ValueError):
                parse(invalid)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            file = d / "abc.whl"
            file.write_bytes(b"a")
            entry = {"abc.whl": self.c["sha"](file)}
            self.c["check_files"](d, entry)
            file.write_bytes(b"b")
            with self.assertRaises(ValueError):
                self.c["check_files"](d, entry)
            file.write_bytes(b"a")
            (d / "unexpected.whl").touch()
            with self.assertRaises(ValueError):
                self.c["check_files"](d, entry)
            with self.assertRaises(ValueError):
                self.c["check_files"](d, {"../abc.whl": "1" * 64})

    def test_two_distinct_environments(self):
        script = HERE / "offline_replay.py"
        self.assertTrue(script.is_file(), "missing offline replay")
        c = runpy.run_path(str(script))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                c["locations"](root, root, root / "out")
            with self.assertRaises(ValueError):
                c["locations"](root, root / "b", HERE / "work")

    def test_reject_modified_reference(self):
        c = runpy.run_path(str(HERE / "offline_replay.py"))
        a = {"file": "one-0.npz", "sha256": "0" * 64}
        with self.assertRaises(ValueError):
            c["match"]([a], [a])
        with self.assertRaises(ValueError):
            c["match"]([], [])

    def test_long_rejects_truncation_and_wrong_mode(self):
        c = runpy.run_path(str(HERE / "offline_replay.py"))
        self.assertIn("long_case", c, "missing 4096+128 validation")
        row = {
            "name": "long-decode",
            "file": "long-decode-127.npz",
            "chunk": 512,
            "prompt": [(17 * i + 42) % 8192 for i in range(4096)],
            "scores": [0.5] * 128,
            "generated": [5] * 128,
            "next_id": 5,
        }
        c["long_case"](row)
        for field, v in [
            ("file", "long-decode-126.npz"),
            ("prompt", row["prompt"][:-1]),
            ("chunk", 256),
            ("generated", [5] * 127),
            ("scores", [0.5] * 127 + [float("nan")]),
            ("generated", [248044] + [5] * 127),
            ("next_id", 6),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                c["long_case"]({**row, field: v})
        with self.assertRaises(ValueError):
            c["match"]([], [], "unknown")

    def test_duplicate_or_misordered_long_rows(self):
        c = runpy.run_path(str(HERE / "offline_replay.py"))
        rows = [{"file": str(i)} for i in range(50)]
        for seq in [rows[:-1], rows[::-1], rows[:-1] + rows[:1]]:
            with self.assertRaises(ValueError):
                c["match"](seq, rows, "stable")

    def test_network_attempt_is_fatal_if_caught(self):
        c = runpy.run_path(str(HERE / "offline_replay.py"))
        self.assertIn("NetworkGuard", c)
        guard = c["NetworkGuard"]()
        with self.assertRaises(PermissionError):
            guard("socket.connect", ())
        with self.assertRaises(ValueError):
            guard.finish()

    def test_long_field_comparison(self):
        import numpy as np

        path = HERE / "check_offline_long.py"
        self.assertTrue(path.exists(), "no cross-path checker")
        compare = runpy.run_path(str(path))["field"]
        for name, a, b in [("3_selected_rows", [3, 2, -1], [2, 3]), ("logits", [1.0], [1.00001])]:
            self.assertIsNone(compare(name, np.array(a), np.array(b))["first"])
        for name, a, b in [
            ("3_selected_rows", [2, 3], [1, 2]),
            ("0_experts", [1, 2], [2, 1]),
            ("logits", [0.0], [0.000011]),
        ]:
            self.assertIsNotNone(compare(name, np.array(a), np.array(b))["first"])
        for a in [np.array([np.inf]), np.array([np.nan])]:
            with self.assertRaises(ValueError):
                compare("logits", a, a)

    def test_bad_identity_before_opening_arrays(self):
        path = HERE / "check_offline_long.py"
        self.assertTrue(path.exists(), "no replay verifier")
        verify = runpy.run_path(str(path))["inspect_run"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reference.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify(root, "native")

    def test_discrete_fields_never_use_float_tolerance(self):
        import numpy as np

        compare = runpy.run_path(str(HERE / "check_offline_long.py"))["field"]
        for name, values in [
            ("0_experts", [1.0]),
            ("ple_rows", [2.0]),
            ("logits", [1]),
            ("3_selected_rows", [1, 1]),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare(name, np.array(values), np.array(values))

    def test_no_network(self):
        for event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            with self.assertRaises(PermissionError):
                self.c["deny_network"](event, ())


if __name__ == "__main__":
    unittest.main()
