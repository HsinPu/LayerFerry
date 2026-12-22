"""Z06 integration tests: use real presealed references, not Rust outputs as answers."""

import errno
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

C = runpy.run_path(str(Path(__file__).with_name("check_retention.py")))


REF: Path
LONG: Path


@unittest.skipUnless(__name__ == "__main__", "supply both Z06 reference directories")
class Stream(unittest.TestCase):
    def test_rollback_and_neighbors(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "refusal"

            def alter(kind, n, scores):
                if kind == "short" and n == 4:
                    scores[7] += 0.01

            result = C["run"](REF, out, inject=alter, expected=C["R"]["sha"](REF / "reference.json"))
            self.assertEqual(result.get("status"), "FAIL")
            self.assertEqual(result["accepted"], 3)
            self.assertEqual(result["position"], 3)
            self.assertEqual(result["first"]["field"], "logits")
            self.assertEqual(result["first"]["index"], 7)
            self.assertEqual(result["events"], 4)
            self.assertFalse((out / "short-5-rust.npz").exists())

    def test_all_state_fields(self):
        # Use actual B tensors, and change one old row/slot at a time.
        with np.load(REF / "short-7.npz", allow_pickle=False) as arrays:
            baseline = {k: arrays[k] for k in arrays.files}
        n = 7
        got = baseline.copy()
        for k in ("3_selected_rows", "7_selected_rows"):
            got[k] = np.sort(got[k][got[k] >= 0])
        self.assertEqual(C["compare"](got, baseline, {})["errors"], 0)
        for k in C["R"]["shapes"](n):
            with self.subTest(key=k):
                altered = got.copy()
                altered[k] = got[k].copy()
                altered[k].flat[0] += 1
                detail = C["compare"](altered, baseline, {})
                self.assertEqual(detail["first"]["field"], k)
                self.assertEqual(detail["first"]["index"], 0)
                self.assertEqual(detail["errors"], 1)
        altered = got.copy()
        altered["qsa_keys"] = got["qsa_keys"].copy()
        altered["qsa_keys"].flat[0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            C["compare"](altered, baseline, {})

    def test_corrupt_reference_is_not_used(self):
        meta = C["reference"](REF, C["R"]["sha"](REF / "reference.json"))
        with tempfile.TemporaryDirectory() as d:
            # Only touch this copy. Same length, one wrong byte.
            item = meta["rows"][0]
            filename = "short-1.npz"
            buf = bytearray((REF / filename).read_bytes())
            buf[-1] ^= 1
            (Path(d) / filename).write_bytes(buf)
            with self.assertRaisesRegex(ValueError, "reference changed"):
                C["segment"](Path(d), item)
            with self.assertRaisesRegex(ValueError, "changed manifest"):
                C["reference"](REF, "0" * 64)

    def test_output_failure_aborts_session(self):
        for label in ("full", "interrupt"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as d:
                out = Path(d) / "broken"

                def fail(f, buf, label=label):
                    if label == "full":
                        raise OSError(errno.ENOSPC, "injected full disk")
                    f.write(buf[: len(buf) // 2])
                    raise InterruptedError("injected stop")

                with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                    C["run"](REF, out, expected=C["R"]["sha"](REF / "reference.json"), write=fail)
                self.assertFalse((out / "report.json").exists())
                self.assertFalse(list(out.iterdir()))

    def test_long_first_difference(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "fault"

            def alter(kind, n, scores):
                if kind == "main" and n == 4100:
                    scores[17] += 0.01

            result = C["run"](LONG, out, expected=C["R"]["sha"](LONG / "reference.json"), inject=alter)
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["position"], 4099)
            self.assertEqual(
                result["first"], dict(result["first"], kind="main", n=4100, field="logits", index=17)
            )
            self.assertEqual(result["samples"], [256, 257, 2051, 2052, 4096, 4098, 4099, 4100])
            self.assertTrue(result["aborted"])
            self.assertFalse((out / "main-4101-rust.npz").exists())


if __name__ == "__main__":
    LONG = Path(sys.argv.pop())
    REF = Path(sys.argv.pop())
    unittest.main()
