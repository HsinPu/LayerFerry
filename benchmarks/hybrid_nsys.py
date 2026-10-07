"""Nsight-only CPU/GPU overlap sample; GGUF load and 35-token prefill are excluded.

Launch with nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi
--capture-range-end=stop --sample=none --cpuctxsw=none. This helper produces host
NVTX CPU-expert envelopes. Only the exported CUPTI kernel rows prove GPU overlap.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from layerferry.config import load_config
from layerferry.models.olmoe import KVState
from layerferry.runtime.runner import Engine

CPU_PREFIX = "LayerFerry CPU expert"
CAPTURE_LABEL = "LayerFerry capture decode"
MESSAGES = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France? Answer briefly."}]


class HostNVTX:
    """C API host markers: no CUDA, cache or model calls on the CPU worker."""
    def __init__(self, path: Path):
        self.dll = ct.CDLL(str(path))
        self.dll.nvtxRangePushA.argtypes, self.dll.nvtxRangePushA.restype = [ct.c_char_p], ct.c_int
        self.dll.nvtxRangePop.argtypes, self.dll.nvtxRangePop.restype = [], ct.c_int

    @contextmanager
    def range(self, label: str):
        # NVTX is a one-way annotation API. A profiler can collect the range
        # despite a negative push result; only exported events prove collection.
        self.dll.nvtxRangePushA(label.encode("ascii"))
        try:
            yield
        finally:
            self.dll.nvtxRangePop()


@contextmanager
def mark_cpu_backend(backend, nvtx):
    original = backend.execute
    calls = {"completed": 0}
    def marked(expert, hidden, cancel=None):
        label = f"{CPU_PREFIX} layer={expert.layer} expert={expert.expert_id}"
        with nvtx.range(label):
            result = original(expert, hidden, cancel=cancel)
        calls["completed"] += 1
        return result
    backend.execute = marked
    try:
        yield calls
    finally:
        backend.execute = original


@contextmanager
def capture_scope(start, stop, nvtx, drain, synchronize):
    start()  # Owner thread: torch.cuda.profiler.start calls cudaProfilerStart.
    try:
        with nvtx.range(CAPTURE_LABEL):
            try:
                yield
            finally:
                try:
                    drain()
                finally:
                    synchronize()
    finally:
        stop()  # Even when a decode, NVTX setup, drain or synchronization fails.


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hybrid-native.yaml")
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/nsys-workload.json")
    args = parser.parse_args(argv)
    if not 1 <= args.decode_steps <= 16:
        parser.error("Decode capture must use between 1 and 16 steps")
    cfg = load_config(args.config)
    requested = asdict(cfg)
    cfg.expert_execution.mode, cfg.expert_execution.overlap = "hybrid", True
    cfg.expert_execution.fixed_cpu_miss_fraction = 0.5
    cfg.cpu_backend.implementation, cfg.cpu_backend.native_threads = "ggml_quant", 8
    cfg.validate()
    effective = asdict(cfg)
    encoded = json.dumps(effective, sort_keys=True, default=str).encode()
    report = {"completed": False, "pid": os.getpid(), "requested": requested,
        "effective": effective, "effective_sha256": hashlib.sha256(encoded).hexdigest(),
        "captured_decode_steps": args.decode_steps, "load_and_prefill_in_capture": False,
        "capture_api": "cudaProfilerStart/Stop via torch.cuda.profiler on inference owner",
        "cpu_marker_prefix": CPU_PREFIX, "gpu_overlap_measured": False,
        "scope": "Separate Nsight evidence sample; profiler overhead excludes this from throughput comparisons",
        "cpu_range_scope": "Expert execute host envelopes including validation and native pool wait; not CPU core utilization"}
    engine, kv = Engine(cfg), None
    write_report(args.output, report)
    try:
        engine.load()
        nvtx = HostNVTX(Path(torch.__file__).resolve().parent / "lib" / "nvToolsExt64_1.dll")
        prompt = engine._prompt_tokens(MESSAGES)
        if len(prompt) != 35:
            raise ValueError(f"Expected the fixed 35-token prompt, found {len(prompt)}")
        kv = KVState.empty(engine.store.manifest.n_layers)
        with torch.inference_mode():
            logits = engine.model.forward(prompt, kv, "prefill")
            next_token = int(logits[0, -1].argmax().item())
            engine.dispatcher.drain()
            engine.cache.clear()
            torch.cuda.synchronize(engine.device)
            inputs = []
            with mark_cpu_backend(engine.cpu_backend, nvtx) as marked:
                with capture_scope(torch.cuda.profiler.start, torch.cuda.profiler.stop, nvtx,
                    engine.dispatcher.drain, lambda: torch.cuda.synchronize(engine.device)):
                    for _ in range(args.decode_steps):
                        inputs.append(next_token)
                        logits = engine.model.forward([next_token], kv, "decode")
                        next_token = int(logits[0, -1].argmax().item())
                report["cpu_expert_ranges_completed"] = marked["completed"]
        report.update({"completed": True, "prompt_ids": prompt, "decode_input_ids": inputs,
            "next_token": next_token, "hybrid": engine.dispatcher.snapshot(),
            "native_backend": engine.cpu_backend.about()})
        write_report(args.output, report)
        print(json.dumps({"completed": True, "decode_steps": len(inputs),
            "cpu_expert_ranges": report["cpu_expert_ranges_completed"],
            "gpu_overlap_measured": False, "next_step": "Export nsys report to SQLite and run scripts/analyze_hybrid_nsys.py"}), flush=True)
        return 0
    except BaseException as error:
        report["error"] = str(error)
        write_report(args.output, report)
        raise
    finally:
        if kv is not None:
            kv.keys.clear(); kv.values.clear()
        engine.unload()


if __name__ == "__main__":
    raise SystemExit(main())
