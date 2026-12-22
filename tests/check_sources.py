"""S08-01: keep the test graph's I/O counters separate from real CLI lock controls."""

import _winapi as win
import argparse
import json
import os
import runpy
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = runpy.run_path(str(HERE / "audit_verify.py"))
read, require, digest = A["read"], A["require"], A["digest"]
NAMES = ["config.json", "generation_config.json", "model.safetensors"]
SIZES = [3254, 201, 10944512]


def distinct(rows):
    require(
        len(rows) == 2 and all(len(row) == 3 for row in rows) and len(set(rows[0] + rows[1])) == 6,
        "need six distinct physical files",
    )


def trace(rows):
    require(len(rows) == 4 and len({r["run"] for r in rows}) == 4, "missing or reused run")
    roots = [r["selected"] for r in rows[:2]]
    ids = [r["ids"] for r in rows[:2]]
    distinct(ids)
    require(roots[0] != roots[1], "identical roots")
    for i, r in enumerate(rows):
        require(
            r["step"] == i
            and r["selected"] == roots[i % 2]
            and r["other"] == roots[1 - i % 2]
            and r["ids"] == ids[i % 2],
            "wrong physical location",
        )
        require(
            r["leases"] == 3 and r["model"] == A["MODEL"] and r["bytes"] == sum(SIZES),
            "wrong verification",
        )
        require(r["other_reads"] == r["other_opens"] == 0, "touched unselected source")


@contextmanager
def locked(dirs):
    with ExitStack() as stack:
        for folder in dirs:
            for name in NAMES:
                h = win.CreateFile(str(folder / name), 0x80000000, 0, 0, 3, 0, 0)
                stack.callback(win.CloseHandle, h)
        yield


def test_graph(test_exe, out):
    target = "cli::source_tests::s08_two_physical_sources_reopen_and_read_only_the_selected_root"
    raw = subprocess.check_output(
        [str(test_exe), "--ignored", "--exact", target, "--nocapture"], cwd=ROOT, timeout=60
    )
    with (out / "graph.log").open("xb") as f:
        f.write(raw)
    require(target.encode() in raw and b"1 passed; 0 failed" in raw, "missing probe")
    rows = [json.loads(line.split(b"S08:", 1)[1]) for line in raw.splitlines() if b"S08:" in line]
    trace(rows)
    return rows


def pair(exe, location, out, tag, cwd):
    suite = out / (tag + ".json")
    with suite.open("x", encoding="utf8") as f:
        json.dump(
            {
                "schema": 1,
                "scope": "verify",
                "profile": "tiny-qwen4-v1",
                "model_dir": str(location),
                "inventory": str(ROOT / "docs/tiny-qwen4-tensors.csv"),
            },
            f,
        )
    prior = set(out.glob("lf-*"))
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(HERE / "verify.ps1"),
        "-Suite",
        str(suite),
        "-Exe",
        str(exe),
    ]
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env={**os.environ, "TMP": str(out), "TEMP": str(out)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=290,
    )
    with (out / (tag + ".log")).open("xb") as f:
        f.write(p.stdout)
    require(p.returncode == 0 and p.stdout.count(b"PASS t00-") == 2, "watcher failed: " + tag)
    (root,) = set(out.glob("lf-*")) - prior
    result = A["audit"](root, suite, exe)
    require(all(r["mode"] == "directory" for r in result["runs"]), "not explicit directory")
    return {"root": root.name, **result}


def run(frozen, test_exe, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(ROOT) and not out.exists(),
        "external fresh output required",
    )
    out.mkdir()
    binary = read(frozen)
    lib = digest(read(test_exe))
    rows = test_graph(test_exe, out)
    origin = ROOT / "models/Tiny-Qwen4"
    with tempfile.TemporaryDirectory(prefix="lf-s08-") as tmp:
        base = Path(tmp).resolve()
        require(not base.is_relative_to(ROOT), "external temp only")
        cwd = base / "其他 工作目錄"
        cwd.mkdir()
        app = base / "可攜 程式"
        app.mkdir()
        exe = app / "layerferry.exe"
        exe.write_bytes(binary)
        (app / "layerferry.portable").write_bytes(b"layerferry-portable-v1\n")
        a = app / "models/Tiny-Qwen4"
        b = base / "外部 模型庫/Tiny-Qwen4"

        def physical(d):
            ids = []
            for name, want in zip(NAMES, A["SOURCES"], strict=True):
                p = d / name
                require(not p.samefile(origin / name) and digest(read(p)) == want, "unexpected copy")
                s = p.stat()
                require(s.st_ino > 0, "unavailable identity")
                ids.append(f"{s.st_dev:x}:{s.st_ino:x}")
            return ids

        for d in [a, b]:
            d.mkdir(parents=True)
            for name in NAMES:
                with (d / name).open("xb") as f:
                    f.write(read(origin / name))
        ids = [physical(a), physical(b)]
        distinct(ids)
        cases = {}
        pairs = []

        def invoke(label, flags, code=0, error=None, program=exe):
            p = subprocess.run(
                [
                    str(program),
                    "tiny",
                    "infer",
                    "--ids",
                    "42",
                    "--max-new-tokens",
                    "8",
                    *map(str, flags),
                ],
                cwd=cwd,
                capture_output=True,
                timeout=30,
            )
            require(p.returncode == code, f"{label}: {p.returncode} {p.stderr[:210]!r}")
            cases[label] = code
            if code:
                e = json.loads(p.stderr)
                require(not p.stdout and e["code"] == error, label)
                if error == "READ_FAILED":
                    require(e["native_code"] == 32, "not a sharing violation")
                return
            result = json.loads(p.stdout)
            require(
                not p.stderr
                and result["model_id"] == A["MODEL"]
                and result["generated_ids"]
                == [14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620],
                label,
            )

        with locked([b]):
            invoke("automatic-a", [])
            invoke("locked-b", ["--models-root", b.parent], 3, "READ_FAILED")
            pairs.append(pair(exe, a, out, "a", cwd))
        with locked([a]):
            invoke("explicit-b", ["--models-root", b.parent])
            invoke("absolute-b", ["--model-dir", b])
            invoke("locked-a", [], 3, "READ_FAILED")
            pairs.append(pair(exe, b, out, "b", cwd))
        with locked([a, b]):
            invoke("conflict", ["--model-dir", a, "--models-root", b.parent], 2, "OPTION_CONFLICT")
        require(
            len({r["run"] for item in pairs for r in item["runs"]}) == 4
            and pairs[0]["suite_id"] == pairs[1]["suite_id"],
            "wrong repetition identity",
        )
        alias = app / "renamed.exe"
        alias.write_bytes(binary)
        invoke("renamed-no-default", [], 2, "INVALID_MODEL_PATH", alias)
        invoke("renamed-explicit", ["--model-dir", b], program=alias)
        # Damage one temporary copy at a data offset. A previous success must not mask this.
        with (b / NAMES[-1]).open("r+b") as f:
            f.seek(52880)
            byte = f.read(1)
            f.seek(52880)
            f.write(bytes([byte[0] ^ 1]))
        invoke("changed-b", ["--model-dir", b], 1, "DIGEST_MISMATCH")
        invoke("a-still-valid", [])
        with (b / NAMES[-1]).open("r+b") as f:
            f.seek(52880)
            f.write(byte)
        invoke("restored-b", ["--model-dir", b])
        require(ids == [physical(a), physical(b)], "physical file changed")
        with locked([a, b]):
            pass
        require(not list(cwd.iterdir()), "unexpected cwd write")
    require(
        not base.exists() and read(frozen) == binary and digest(read(test_exe)) == lib,
        "cleanup or identity",
    )
    report = {
        "status": "PASS",
        "exe": digest(binary),
        "test_exe": lib,
        "trace": rows,
        "physical": ids,
        "pairs": pairs,
        "cases": cases,
    }
    with (out / "report.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print("PASS", len(rows), len(cases), len(pairs), digest(read(out / "report.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["exe", "test_exe", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.exe, args.test_exe, args.out)
