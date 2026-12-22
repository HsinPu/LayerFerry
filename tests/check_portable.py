"""S08-10: verify the exact locally built ZIP, then run isolated copies on Windows."""

import argparse
import io
import json
import os
import runpy
import subprocess
import tempfile
import zipfile
from pathlib import Path

import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = runpy.run_path(str(HERE / "audit_verify.py"))
read, require, digest = A["read"], A["require"], A["digest"]
EXE = "layerferry.exe"
MARKER = "layerferry.portable"
TAG = b"layerferry-portable-v1\n"
IDS = [14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620]


def verify_bytes(raw, binary, help_text):
    payload = {EXE: binary, MARKER: TAG, "README.txt": help_text}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        require(z.namelist() == list(payload) and not z.comment, "unexpected members")
        for info in z.infolist():
            expected = payload[info.filename]
            require(
                not info.extra
                and not info.comment
                and info.file_size == len(expected)
                and z.read(info) == expected,
                "invalid member",
            )
    return payload


def exercise(archive, frozen):
    raw = read(archive)
    binary = read(frozen)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text("utf8"))["package"]["version"]
    help_text = (
        (ROOT / "docs/portable.txt")
        .read_text("utf8")
        .replace("@VERSION@", version)
        .replace("\n", "\r\n")
        .encode("utf-8-sig")
    )
    payload = verify_bytes(raw, binary, help_text)
    report = {"archive": digest(raw), "cli": digest(binary), "version": version, "cases": {}}
    source = ROOT / "models/Tiny-Qwen4"
    names = ["config.json", "generation_config.json", "model.safetensors"]
    with tempfile.TemporaryDirectory(prefix="lf-portable-") as tmp:
        work = Path(tmp).resolve()
        require(not work.is_relative_to(ROOT), "external scratch required")
        app = work / "免安裝 測試"
        app.mkdir()
        cwd = work / "其他 工作目錄"
        cwd.mkdir()
        for name, content in payload.items():
            with (app / name).open("xb") as f:
                f.write(content)
        win = os.environ["SystemRoot"]
        env = {
            "SystemRoot": win,
            "WINDIR": win,
            "PATH": str(Path(win) / "System32"),
            "TEMP": tmp,
            "TMP": tmp,
        }
        args = ["tiny", "infer", "--ids", "42", "--max-new-tokens", "8"]

        def run(case, argv, code=0, reason=None):
            p = subprocess.run(
                [str(app / EXE), *map(str, argv)], cwd=cwd, env=env, capture_output=True, timeout=30
            )
            require(p.returncode == code, f"{case}: exit {p.returncode}: {p.stderr[:250]!r}")
            report["cases"][case] = code
            if code:
                require(not p.stdout and json.loads(p.stderr)["code"] == reason, case)
                return None
            require(not p.stderr, case)
            return p.stdout

        require(run("version", ["--version"]).decode().strip() == "layerferry " + version, "version")
        require(b"tiny infer" in run("help", ["--help"]), "help")
        run("empty", args, 3, "ROOT_NOT_FOUND")
        require(not (app / "models").exists(), "unexpected model creation")
        expected = json.loads(run("explicit", args + ["--model-dir", source]))
        require(
            expected["backend"] == "rust-cpu-fp32"
            and expected["model_id"] == A["MODEL"]
            and expected["generated_ids"] == IDS
            and expected["logits_count"] == 248320,
            "smoke",
        )
        # Never write the checkout model tree. Temporary media exist only for this test.
        local = app / "models/Tiny-Qwen4"
        local.mkdir(parents=True)
        for name, want in zip(names, A["SOURCES"], strict=True):
            data = read(source / name)
            require(digest(data) == want, "wrong fixture")
            with (local / name).open("xb") as f:
                f.write(data)
            require(not (source / name).samefile(local / name), "aliased fixture")
        require(json.loads(run("automatic", args)) == expected, "wrong automatic source")
        marker = app / MARKER
        marker.unlink()
        run("no-marker", args, 2, "INVALID_MODEL_PATH")
        marker.write_bytes(TAG[:-1] + b"\r\n")
        run("bad-marker", args, 2, "INVALID_MODEL_PATH")
        marker.write_bytes(TAG)
        run("no-gpu", args + ["--gpu"], 2, "OPTION_CONFLICT")
        run("no-fallback", args + ["--models-root", work / "absent"], 3, "ROOT_NOT_FOUND")
        run(
            "conflict",
            args + ["--model-dir", source, "--models-root", source.parent],
            2,
            "OPTION_CONFLICT",
        )
        moved = work / "搬移後 Windows x64"
        app.rename(moved)
        app = moved
        require(json.loads(run("moved", args)) == expected, "wrong moved output")
        split = []
        for chunk in [4, 3]:
            row = json.loads(
                run(
                    f"chunk-{chunk}",
                    [
                        "tiny",
                        "infer",
                        "--ids",
                        "42,59,76,93",
                        "--max-new-tokens",
                        "0",
                        "--chunk-size",
                        chunk,
                        "--trace",
                        "--logits",
                    ],
                )
            )
            require(len(row["trace"]["layers"]) == 8 and len(row["logits"]) == 248320, "partial trace")
            split.append(row)
        require([v.pop("forwards") for v in split] == [1, 2] and split[0] == split[1], "split output")
        require(not list(cwd.iterdir()), "wrote to cwd")
        for name, content in payload.items():
            require(read(app / name) == content, "package changed")
        for name, want in zip(names, A["SOURCES"], strict=True):
            require(
                digest(read(source / name)) == digest(read(app / "models/Tiny-Qwen4" / name)) == want,
                "source changed",
            )
        report.update(
            generated_ids=expected["generated_ids"],
            layers=8,
            logits=248320,
            forwards=[1, 2],
            cwd="unrelated",
            path="System32 only",
        )
    require(
        read(archive) == raw and read(frozen) == binary and not work.exists(),
        "artifact changed or cleanup failed",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("archive", "frozen"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    print(json.dumps(exercise(args.archive, args.frozen)))
