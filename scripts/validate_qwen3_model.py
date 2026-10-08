"""Actual Qwen GGUF validation. Owns one engine; never starts a background service."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from threading import Event, Thread
import time
import psutil
import torch
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from layerferry.config import load_config
from layerferry.runtime.runner import Engine
from benchmarks.hybrid_decode import Profile, activate_profile, environment, write_report
ENGLISH = [{"role": "system", "content": "You are a helpful assistant."},
           {"role": "user", "content": "What is the capital of France? Answer briefly."}]
CHINESE = [{"role": "system", "content": "請使用繁體中文，簡短回答。"},
           {"role": "user", "content": "法國的首都是哪裡？"}]

class MemorySampler:
    def __init__(self):
        self.stop_event = Event()
        self.peak_rss = 0
        self.thread = Thread(target=self._sample, daemon=True)
    def _sample(self):
        process = psutil.Process()
        while not self.stop_event.is_set():
            self.peak_rss = max(self.peak_rss, process.memory_info().rss)
            self.stop_event.wait(.1)
    def start(self):
        self.thread.start()
    def close(self):
        self.stop_event.set()
        self.thread.join()
        self.peak_rss = max(self.peak_rss, psutil.Process().memory_info().rss)

def generate(engine, name, messages, max_tokens):
    engine.cache.clear()
    output, result = "", None
    options = {"max_tokens": max_tokens, "temperature": 0, "top_k": 0, "seed": 42}
    for event in engine.generate(messages, options, Event(), "qwen-validation-" + name, source="validation"):
        if event["type"] == "token":
            output += event["content"]
        elif event["type"] == "end":
            result = event
    if not output.strip() or result is None or not 0 < result["completion_tokens"] <= max_tokens:
        raise RuntimeError(f"{name}: generation produced no bounded actual text")
    if not engine.ready or engine.metrics()["context"]["kv_allocated_bytes"] != 0:
        raise RuntimeError(f"{name}: request state did not return to ready/empty KV")
    print(json.dumps({"case": name, "output": output, "tokens": result["completion_tokens"],
                      "seconds": result["timings"]["total_seconds"]}, ensure_ascii=True), flush=True)
    return {"case": name, "config": engine.config.to_dict(), "model": engine.about(),
            "prompt": messages, "request_options": options, "output": output, "result": result,
            "cache_total": engine.cache.snapshot()}

def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/qwen3-moe-gpu.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/qwen3-support")
    parser.add_argument("--skip-cache-matrix", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if config.model.adapter != "qwen3moe":
        parser.error("This validation targets the Qwen3 MoE adapter")
    config.expert_execution.mode = "gpu_only"
    engine, sampler = Engine(config), MemorySampler()
    report = {"completed": False, "passed": False, "cases": [],
              "started_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Short same-GGUF generation and placement parity; not model quality or throughput ranking",
              "limitations": ["4096 is configured and checked with a short prompt; a full 4096-token prefill is not exercised."]}
    report_path = args.output_dir / "gpu-model-validation.json"
    sampler.start()
    try:
        engine.load()
        report["environment"] = environment(engine)
        manifest = engine.store.manifest
        if (manifest.architecture != "qwen3moe" or manifest.head_dim != 128
                or manifest.n_ff != 768 or manifest.n_layers != 48):
            raise ValueError("Actual Qwen3-30B-A3B metadata differs from the fixed target")
        summary = engine.store.inspect()
        summary.pop("tensors", None)
        report["store"] = summary
        report["tokenizer_validation"] = engine.tokenizer_validation
        for name, messages in (("english-16", ENGLISH), ("chinese-16", CHINESE)):
            result = generate(engine, name, messages, 16)
            write_report(args.output_dir / (name + ".json"), result)
            report["cases"].append(result)
            write_report(report_path, report)
        if not args.skip_cache_matrix:
            baseline = None
            for capacity in (0, .5, 2):
                profile = Profile(f"gpu-cache-{capacity}", mode="gpu_only",
                    implementation="reference_fp32", overlap=False, cache_gib=capacity)
                effective = activate_profile(engine, profile)
                result = generate(engine, profile.name, ENGLISH, 4)
                if baseline is None:
                    baseline = result["output"]
                if result["output"] != baseline:
                    raise RuntimeError("GPU packed-cache capacity changed deterministic output")
                result["effective_profile"], result["matches_baseline"] = effective, True
                report["cases"].append(result)
                write_report(report_path, report)
        engine.config.runtime.max_context = 4096
        engine.config.validate()
        result = generate(engine, "context-4096-short-prompt", ENGLISH, 4)
        result["actual_full_4096_context_tested"] = False
        report["cases"].append(result)
        report["completed"], report["passed"] = True, True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            engine.unload()
        finally:
            sampler.close()
            report["sampled_peak_process_rss_bytes"] = sampler.peak_rss
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            report["final_engine_state"] = engine.status()
            write_report(report_path, report)
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]),
                      "report": str(report_path)}, ensure_ascii=True))
    return 0 if report["passed"] else 1

if __name__ == "__main__":
    raise SystemExit("Historical helper only. Use scripts/validate_flash_model.py for the supported Flash-Next model.")
