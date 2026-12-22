"""S08-10: regression tests for the packaging boundary; no real weights required."""

import runpy
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools/portable.py"


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = runpy.run_path(str(SCRIPT)) if SCRIPT.exists() else {}

    def test_paths(self):
        self.assertIn("scan", self.p, "no portable privacy gate")
        for v in [r"C:\Users\Test\source", "D:/build/cargo", "LF_HEAD_STREAM", "LFROW:"]:
            for enc in ("utf8", "utf-16le"):
                with self.assertRaises(ValueError):
                    self.p["scan"](v.encode(enc))
        self.p["scan"](b"layerferry.portable")
        self.p["scan"]((SCRIPT.parents[1] / "docs/portable.txt").read_bytes())

    def test_exact_members(self):
        expected = ["layerferry.exe", "layerferry.portable", "README.txt"]
        for invalid in [
            [],
            expected[:-1],
            expected + ["layerferry.exe"],
            expected + [".env"],
            ["../layerferry.exe", *expected[1:]],
            expected + ["models/Tiny-Qwen4/config.json"],
        ]:
            with self.assertRaises(ValueError):
                self.p["members"](invalid)
        self.p["members"](expected)

    def test_no_model_or_machine_files(self):
        paths = ["Cargo.toml", "Cargo.lock", "src/main.rs", "src/lib.rs", "rust-toolchain.toml"]
        for bad in [
            "models/Tiny-Qwen4/config.json",
            "models/other",
            "test.env",
            ".env.local",
            "out/tool.exe",
            "docs/experiment.safetensors",
            "secret.pdb",
            "evidence/report.json",
            "x/abc.gguf",
            ".local/tool",
            "target/extra",
            "test/results.jsonl",
            "tests/reference/private.json",
        ]:
            with self.assertRaises(ValueError):
                self.p["index_paths"]([*paths, bad])
        for bad in ([], paths[1:]):
            with self.assertRaises(ValueError):
                self.p["index_paths"](bad)
        self.p["index_paths"](paths)
        self.p["index_paths"](
            [*paths, "tests/reference/requirements.lock", "tests/reference/offline_sources.json"]
        )

    def test_reject_different_frozen_exe(self):
        path = SCRIPT.parents[1] / "tests/check_portable.py"
        self.assertTrue(path.exists(), "missing independent zip check")
        verify = runpy.run_path(str(path))["verify_bytes"]
        data = {
            "layerferry.exe": b"fixture",
            "layerferry.portable": b"layerferry-portable-v1\n",
            "README.txt": b"help",
        }
        raw = self.p["pack"](data)
        with self.assertRaises(ValueError):
            verify(raw, b"wrong", b"help")
        with self.assertRaises(ValueError):
            verify(raw, b"fixture", b"other")
        verify(raw, b"fixture", b"help")

    def test_archive_bytes(self):
        data = {
            "layerferry.exe": b"fixture",
            "layerferry.portable": b"layerferry-portable-v1\n",
            "README.txt": b"help",
        }
        pack, validate = self.p["pack"], self.p["validate"]
        raw = pack(data)
        validate(raw, data)
        with self.assertRaises(ValueError):
            validate(raw + b"junk", data)
        with self.assertRaises(ValueError):
            validate(raw, {**data, "README.txt": b"swap"})
        with self.assertRaises(ValueError):
            pack({**data, "layerferry.portable": b"layerferry-portable-v1\r\n"})
        with self.assertRaises(ValueError):
            pack({**data, "README.txt": b"C:/Users/example"})

    def test_dependencies(self):
        for bad in (
            "python312.dll",
            "cudart64_12.dll",
            "ggml.dll",
            "VCRUNTIME140.dll",
            "unreviewed.dll",
            "torch_cpu.dll",
        ):
            with self.assertRaises(ValueError):
                self.p["imports"]("    KERNEL32.dll\n    " + bad + "\n")
        with self.assertRaises(ValueError):
            self.p["imports"]("")
        self.assertEqual(self.p["imports"]("    KERNEL32.dll\n"), ["kernel32.dll"])


if __name__ == "__main__":
    unittest.main()
