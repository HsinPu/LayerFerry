import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Head(unittest.TestCase):
    def test_projection(self):
        p = HERE / "head_ref.py"
        self.assertTrue(p.exists(), "no independent head")
        h = runpy.run_path(str(p))
        w = np.zeros((248320, 8), np.float32)
        x = np.ones((1, 8), np.float32)
        w[248319] = 2
        w[248044] = 3
        w[248046] = 3
        scores = h["project"](w, x)
        self.assertEqual(scores.shape, (1, 248320))
        self.assertEqual(scores.argmax(), 248044)
        self.assertEqual(scores[0, -1], 16.0)
        with self.assertRaises(ValueError):
            h["project"](w[:-1], x)
        w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            h["project"](w, x)

    def test_ties_are_discrete(self):
        c = runpy.run_path(str(HERE / "check_head.py"))
        x = np.zeros(248320, np.float32)
        y = x.copy()
        y[-1] = 1e-8
        self.assertEqual(c["compare"](y, x)["first"]["field"], "argmax")
        y[10] = 0.1
        self.assertEqual(c["compare"](y, x)["first"]["id"], 10)
        for bad in (y[:-1], np.full_like(y, np.inf)):
            with self.assertRaises(ValueError):
                c["compare"](bad, x)

    def test_trace_not_partial(self):
        c = runpy.run_path(str(HERE / "check_head.py"))
        for raw in (b"", b"LFHEADEND:{}\n", b"LFHEAD1:{}\n" * 9, b"LFHEADEND:{}\n" * 2):
            with self.assertRaises(ValueError):
                c["decode"](raw, {"mode": "chain"})

    def test_cli_contract(self):
        c = runpy.run_path(str(HERE / "check_head_cli.py"))
        for bad in ({}, {"processed": 4, "forwards": 1, "generated_ids": [], "stop_reason": "observe"}):
            with self.assertRaises(ValueError):
                c["validate"](bad, 4, 3)

    def test_separate_inputs(self):
        c = runpy.run_path(str(HERE / "check_head.py"))
        ref = {"x": np.ones((9, 32)), "hidden": np.ones((9, 8)), "logits": np.zeros((9, 4))}
        for mode in c["MODES"]:
            p = c["packet"](mode, ref)
            self.assertNotIn("logits", p)
            self.assertEqual((len(p["x"]), len(p["hidden"])), (0, 9) if mode == "isolated" else (9, 0))

    def test_wrong_manifest(self):
        import tempfile

        c = runpy.run_path(str(HERE / "check_head.py"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                c["prepare"](p, "1" * 64)


if __name__ == "__main__":
    unittest.main()
