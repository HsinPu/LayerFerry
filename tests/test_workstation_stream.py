"""Actual first-ticket rejection, never a candidate PASS."""

import json
import os
import runpy
import subprocess
import sys
import threading
import unittest
from pathlib import Path


class Stream(unittest.TestCase):
    def test_short_handshake_and_rollback(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("requires workstation binary")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        for case, wrong in [("short", "LONG"), ("long", "SHORT")]:
            p = subprocess.run(
                [sys.argv[1], "lab", "y03", case],
                input=f"LF-Y03-{wrong}-V1\n".encode(),
                env=env,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual((p.returncode, p.stdout), (1, b""))
        z = runpy.run_path(str(Path(__file__).with_name("reference") / "check_retention.py"))
        with subprocess.Popen(
            [sys.argv[1], "lab", "y03", "short"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as child:
            timer = threading.Timer(90, child.kill)
            timer.start()
            try:
                child.stdin.write(b"LF-Y03-SHORT-V1\n")
                child.stdin.flush()
                for i in range(39):
                    z["receive"](child.stdout, i, "c1", i + 1)
                    child.stdin.write(f"OK {i}\n".encode())
                    child.stdin.flush()
                    self.assertEqual(z["marker"](child.stdout, b"LFSPAN:")["position"], i + 1)
                for i in range(2):
                    z["receive"](child.stdout, 39 + i, "c4", i + 1)
                    child.stdin.write(b"OK 39\n")
                    child.stdin.flush()
                self.assertEqual(
                    z["marker"](child.stdout, b"LFSPAN:"),
                    {"kind": "c4", "start": 0, "end": 4, "position": 0, "commit": False},
                )
                end = z["marker"](child.stdout, b"LFEND:")
                self.assertTrue(end["aborted"])
                self.assertEqual((end["position"], end["commits"], end["confirmed"]), (0, 39, 40))
                self.assertEqual(child.wait(timeout=10), 1)
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()

    def test_denied_interior(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("requires workstation binary")
        z = runpy.run_path(str(Path(__file__).with_name("reference") / "check_retention.py"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        args = [sys.argv[1], "lab", "y03", "long"]
        for data in [b"", b"X" * 1024 + b"\n"]:
            bad = subprocess.run(args, env=env, input=data, capture_output=True, timeout=20)
            self.assertEqual((bad.returncode, bad.stdout), (1, b""))
            self.assertEqual(json.loads(bad.stderr)["code"], "INCOMPLETE")
        with subprocess.Popen(
            args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as child:
            timer = threading.Timer(90, child.kill)
            timer.start()
            try:
                child.stdin.write(b"LF-Y03-LONG-V1\n")
                child.stdin.flush()
                z["receive"](child.stdout, 0, "main", 256)
                child.stdin.write(b"OK 0\n")
                child.stdin.flush()
                z["receive"](child.stdout, 1, "main", 257)
                child.stdin.write(b"OK 0\n")
                child.stdin.flush()
                self.assertEqual(
                    z["marker"](child.stdout, b"LFSPAN:"),
                    {"kind": "main", "start": 0, "end": 512, "position": 0, "commit": False},
                )
                end = z["marker"](child.stdout, b"LFEND:")
                self.assertTrue(end["aborted"])
                self.assertEqual((end["position"], end["commits"], end["confirmed"]), (0, 0, 1))
                self.assertEqual(child.wait(timeout=10), 1)
                self.assertEqual(json.loads(child.stderr.read())["outer_exit"], 1)
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
