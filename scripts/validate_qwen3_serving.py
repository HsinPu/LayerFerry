"""Validate Qwen chunked prefill, the real OpenAI API and browser UI.

Owns a temporary loopback server and unloads its engine at the end. No existing
service is stopped. This is a correctness check, not a throughput benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn
from benchmarks.hybrid_decode import write_report
from layerferry.config import load_config
from layerferry.runtime.runner import Engine
from layerferry.serving.api import create_app
from scripts.validate_live_api import run as validate_api
from scripts.validate_qwen3_model import ENGLISH, generate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/qwen3-moe-hybrid.yaml")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/qwen3-support")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("Port and timeout must be positive and valid")
    config = load_config(args.config)
    if config.model.adapter != "qwen3moe":
        parser.error("This validation targets the Qwen3 MoE adapter")
    config.serving.host, config.serving.port = "127.0.0.1", args.port
    config.validate()
    with socket.socket() as probe:
        probe.bind((config.serving.host, args.port))
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None or not (ROOT / "web/dist/index.html").is_file():
        parser.error("A built web UI and npm are required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads((args.output_dir / "english-16.json").read_text(encoding="utf-8"))
    report_path = args.output_dir / "serving-validation.json"
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "completed": False,
              "passed": False, "port": args.port,
              "scope": "Real short Qwen chunked generation, SDK/SSE/cancellation and Chat/Monitor/About"}
    engine = Engine(config)
    server = None
    thread = None
    server_errors = []
    started = time.monotonic()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        engine.load()
        report["environment"] = engine.about()
        if engine.about()["model"]["sha256"] != reference["model"]["model"]["sha256"]:
            raise RuntimeError("Chunked and unchunked reports use different GGUF files")
        saved_chunk_size = engine.config.runtime.prefill_chunk_tokens
        engine.config.runtime.prefill_chunk_tokens = 16
        try:
            chunked = generate(engine, "prefill-chunk-16", ENGLISH, 4)
        finally:
            engine.config.runtime.prefill_chunk_tokens = saved_chunk_size
        if chunked["result"]["prompt_tokens"] <= 16 or chunked["output"] != reference["output"]:
            raise RuntimeError("Actual chunked generation differs from the full-prefill GPU reference")
        report["chunked_generation"] = {**chunked, "matches_full_prefill_text": True}
        write_report(report_path, report)
        print("PASS actual chunked generation", flush=True)
        app = create_app(engine, engine.config)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
            log_level="info", access_log=False, timeout_graceful_shutdown=10))

        def serve():
            try:
                server.run()
            except BaseException as error:
                server_errors.append(f"{type(error).__name__}: {error}")

        thread = Thread(target=serve, name="qwen-validation-server", daemon=True)
        thread.start()
        deadline = time.monotonic() + 60
        while not server.started:
            if not thread.is_alive() or server_errors:
                raise RuntimeError(f"Temporary server did not start: {server_errors}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Temporary server readiness deadline exceeded")
            time.sleep(.1)
        base_url = f"http://127.0.0.1:{args.port}"
        api_path = args.output_dir / "live-api.json"
        api_code = validate_api(base_url, api_path, args.timeout)
        report["api"] = json.loads(api_path.read_text(encoding="utf-8"))
        write_report(report_path, report)
        ui_path = args.output_dir / "live-ui.json"
        environment = dict(os.environ, LAYERFERRY_URL=base_url, LAYERFERRY_UI_REPORT=str(ui_path.resolve()))
        ui = subprocess.run([npm, "run", "test:ui:real"], cwd=ROOT / "web", env=environment,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=args.timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        report["ui_process"] = {"returncode": ui.returncode, "stdout": ui.stdout, "stderr": ui.stderr}
        if ui_path.is_file():
            report["ui"] = json.loads(ui_path.read_text(encoding="utf-8"))
        print(ui.stdout, end="", flush=True)
        if ui.returncode:
            print(ui.stderr, end="", flush=True)
        report["completed"] = True
        report["passed"] = api_code == 0 and ui.returncode == 0 and report.get("ui", {}).get("passed") is True
        return 0 if report["passed"] else 1
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=60)
            report["server_thread_stopped"] = not thread.is_alive()
        else:
            report["server_thread_stopped"] = True
        # Shutdown joins the inference worker before releasing model resources.
        if report["server_thread_stopped"]:
            engine.unload()
        else:
            report["passed"] = False
            report["shutdown_error"] = "Temporary server did not stop within 60 seconds"
        report["server_errors"] = server_errors
        report["final_engine_state"] = engine.status()
        report["elapsed_seconds"] = time.monotonic() - started
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        if server_errors:
            report["passed"] = False
        write_report(report_path, report)
        if not report["server_thread_stopped"] or server_errors:
            raise RuntimeError("Temporary server failed its lifecycle check")
        print(json.dumps({"passed": report["passed"], "report": str(report_path.resolve())}), flush=True)


if __name__ == "__main__":
    raise SystemExit("Historical helper only. Use scripts/validate_flash_model.py for the supported Flash-Next model.")
