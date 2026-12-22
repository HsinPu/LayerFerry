"""Checks on the independent, pinned cache before the Rust process starts."""

import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "retention_ref.py"))


class Logical(unittest.TestCase):
    def test_reference_history(self):
        g = runpy.run_path(str(HERE / "generate.py"))
        torch = g["torch"]
        model = g["load"](R["MODEL"])
        cache, start, before = None, 0, None
        with torch.inference_mode():
            for n in (1, 3, 4, 7, 8, 9):
                ids = R["fixed"](n)
                cache = model(
                    input_ids=torch.tensor([ids[start:]]),
                    attention_mask=torch.ones((1, n), dtype=torch.int64),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).cache
                snap = R["state"](cache, n)
                self.assertIsInstance(
                    snap, dict, "last-row samples cannot detect overwritten cache rows"
                )
                self.assertEqual(snap["qsa_keys"].shape, (2, n, 128))
                self.assertEqual(snap["qsa_values"].shape, (2, n, 128))
                self.assertEqual(snap["qsa_groups"].shape, (2, n // 4, 128))
                self.assertEqual(snap["qsa_tail"].shape, (2, n % 4, 128))
                self.assertEqual(snap["qsa_positions"].tolist(), [list(range(n - n % 4, n))] * 2)
                self.assertEqual(snap["ple_recent"].tolist(), [ids[-1], ids[-2] if n > 1 else 248044])
                self.assertEqual(snap["ple_conv"].shape, (9, 32))
                self.assertEqual(snap["gdn_conv"].shape, (6, 3, 512))
                self.assertEqual(snap["gdn_memory"].shape, (6, 8, 32, 32))
                if before is not None:
                    for k in ("qsa_keys", "qsa_values", "qsa_groups"):
                        self.assertEqual(
                            before[k].tobytes(), snap[k][:, : before[k].shape[1]].tobytes()
                        )
                start, before = n, snap

    def test_delta_is_not_an_answer(self):
        # Cut a small first interval into a prefix and a continuation.
        def observation(n):
            return {
                k: np.zeros(shape, dtype="<i8" if k in R["INTEGERS"] else "<f4")
                for k, shape in R["shapes"](n).items()
            }

        prev = observation(7)
        full = observation(9)
        full["qsa_groups"][1, 1, 42] = 1
        delta = R["delta"](full, 7)
        self.assertEqual(delta["qsa_keys"].shape, (2, 2, 128))
        self.assertEqual(delta["qsa_groups"].shape, (2, 1, 128))
        sha = R["state_digest"](full, 9)
        ready = R["restore"](delta, prev, 9, 7, sha)
        self.assertEqual(ready["qsa_groups"][1, 1, 42], 1)
        for k in ("qsa_keys", "qsa_values", "qsa_groups"):
            prev[k][1, 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "state digest"):
                R["restore"](delta, prev, 9, 7, sha)
            prev[k][1, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "missing prefix"):
            R["restore"](delta, None, 9, 7, sha)
        packet = R["delta"](full, 0)
        for k in full:
            changed = {**packet, k: packet[k].copy()}
            changed[k].flat[0] += 1
            with self.assertRaisesRegex(ValueError, "state digest"):
                R["restore"](changed, None, 9, 0, sha)


if __name__ == "__main__":
    unittest.main()
