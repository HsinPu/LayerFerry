"""Matched decode benchmarks; profile changes reuse one verified GGUF load.

Run from the project root, for example:
  python benchmarks/hybrid_decode.py --profiles gpu native8-sync native8-overlap --repetitions 3
Performance runs never enable the profiler. An optional trace is a separate sample.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from threading import Event, Lock, get_native_id
import time
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from layerferry.config import load_config
from layerferry.memory.expert_cache import ExpertCache
from layerferry.models.olmoe import KVState
from layerferry.runtime.runner import Engine
from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher

DEFAULT_MESSAGES = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is the capital of France? Answer briefly."}]


@dataclass(frozen=True)
class Profile:
    name: str
    mode: str = "hybrid"
    implementation: str = "ggml_quant"
    native_threads: int = 8
    fraction: float = 0.5
    overlap: bool = True
    cache_gib: float = 2.0


PROFILES = {profile.name: profile for profile in (
    Profile("gpu", mode="gpu_only", implementation="reference_fp32", overlap=False),
    Profile("native8-sync", overlap=False), Profile("native8-overlap"),
    Profile("native12-overlap", native_threads=12), Profile("native16-overlap", native_threads=16),
    Profile("native8-f25", fraction=0.25), Profile("native8-f75", fraction=0.75),
    Profile("native8-f100", fraction=1.0), Profile("native8-cache0", fraction=1.0, cache_gib=0),
    Profile("reference-sync", implementation="reference_fp32", overlap=False),
    Profile("reference-cache0", implementation="reference_fp32", fraction=1.0, cache_gib=0, overlap=False))}


def resolve_profiles(names: list[str]) -> list[Profile]:
    if len(set(names)) != len(names):
        raise ValueError("Profiles must be unique")
    unknown = set(names) - set(PROFILES)
    if unknown:
        raise ValueError(f"Unknown benchmark profiles: {sorted(unknown)}")
    return [PROFILES[name] for name in names]


def round_profile_order(profiles: list[Profile], round_index: int) -> list[Profile]:
    """Alternate forward/reverse rounds to expose temperature/order drift."""
    if round_index < 0:
        raise ValueError("Round index must be nonnegative")
    return list(profiles) if round_index % 2 == 0 else list(reversed(profiles))


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def activate_profile(engine: Engine, profile: Profile) -> dict:
    """Replace cache FIRST, then bind the new dispatcher to that exact object."""
    old_config, old_cache = engine.config, engine.cache
    drain = getattr(engine.dispatcher, "drain", None)
    if drain:
        drain()
    torch.cuda.synchronize(engine.device)
    config = copy.deepcopy(old_config)
    config.expert_cache.capacity_gib = profile.cache_gib
    config.expert_execution.mode = profile.mode
    config.expert_execution.fixed_cpu_miss_fraction = profile.fraction
    config.expert_execution.overlap = profile.overlap
    config.cpu_backend.implementation = profile.implementation
    config.cpu_backend.native_threads = profile.native_threads
    config.validate()
    replacement = ExpertCache(engine.store.experts, engine.device, int(profile.cache_gib * 1024**3),
        config.transfer.pinned_pool_mib * 1024**2, config.transfer.async_copy)
    engine.config, engine.cache = config, replacement
    try:
        engine.configure_expert_execution()
    except BaseException:
        engine.config, engine.cache = old_config, old_cache
        raise
    del old_cache
    gc.collect()
    torch.cuda.empty_cache()
    return {"requested": asdict(profile), "effective": {
        "execution": asdict(config.expert_execution), "cpu_backend_config": asdict(config.cpu_backend),
        "runtime": asdict(config.runtime), "cache": asdict(config.expert_cache),
        "transfer": asdict(config.transfer), "hybrid_buffers": asdict(config.hybrid_buffers),
        "backend": engine.cpu_backend.about() if engine.cpu_backend is not None else None}}


def numeric_delta(before: dict, after: dict) -> dict:
    result = {}
    for key, value in after.items():
        previous = before.get(key, 0)
        if isinstance(value, dict):
            result[key] = numeric_delta(previous if isinstance(previous, dict) else {}, value)
        elif type(value) in (int, float) and math.isfinite(value):
            result[key] = value - previous if type(previous) in (int, float) else value
    return result


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("Percentile needs samples")
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize_samples(samples: list[dict]) -> dict:
    if not samples:
        return {"completed_repetitions": 0}
    result = {"completed_repetitions": len(samples), "statistic": "linear interpolated percentiles; 3 samples give limited tail evidence"}
    for key in ("prefill_seconds", "decode_seconds", "total_seconds", "decode_tokens_per_second", "peak_vram_allocated_bytes"):
        values = [float(sample[key]) for sample in samples]
        result[key] = {"median": statistics.median(values), "p95": percentile(values, 0.95)}
    return result


def describe_cache_regime(clear_decode_cache: bool) -> str:
    if clear_decode_cache:
        return "clear before prefill and again before decode; decode starts cold and later tokens can warm cache"
    return "preserve entry cache and post-prefill cache at decode start; retained experts may not cover routed experts"


def run_decode(engine: Engine, messages: list[dict], output_tokens: int,
               continuation_ids: list[int] | None = None, expected_prompt_tokens: int | None = 35,
               clear_decode_cache: bool = True) -> dict:
    """A fixed workload with an explicitly measured decode-start cache regime."""
    if output_tokens < 2 or (continuation_ids is not None and len(continuation_ids) != output_tokens):
        raise ValueError("Decode needs at least two output tokens and a matching continuation")
    prompt = engine._prompt_tokens(messages)
    if expected_prompt_tokens is not None and len(prompt) != expected_prompt_tokens:
        raise ValueError(f"Expected {expected_prompt_tokens} prompt tokens, got {len(prompt)}")
    if len(prompt) + output_tokens > engine.config.runtime.max_context:
        raise ValueError("Benchmark exceeds configured context")
    resident_at_entry = engine.cache.snapshot()["resident_experts"]
    if clear_decode_cache:
        engine.cache.clear()
    before_cache = engine.cache.snapshot()
    before_hybrid = engine.dispatcher.snapshot() if hasattr(engine.dispatcher, "snapshot") else {}
    kv = KVState.empty(engine.store.manifest.n_layers)
    actual_ids, predicted_ids = [], []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(engine.device)
    try:
        with torch.inference_mode():
            chunk = engine.config.runtime.prefill_chunk_tokens
            for start in range(0, len(prompt), chunk):
                logits = engine.model.forward(prompt[start:start + chunk], kv, "prefill")
            torch.cuda.synchronize(engine.device)
            prefill_seconds = time.perf_counter() - started
            resident_after_prefill = engine.cache.snapshot()["resident_experts"]
            if clear_decode_cache:
                engine.cache.clear()
            resident_at_decode_start = engine.cache.snapshot()["resident_experts"]
            # A requested reset is outside decode timing and preserves existing allocations.
            torch.cuda.synchronize(engine.device)
            decode_started = time.perf_counter()
            for index in range(output_tokens):
                predicted = int(logits[0, -1].argmax().item())
                predicted_ids.append(predicted)
                token = continuation_ids[index] if continuation_ids is not None else predicted
                actual_ids.append(token)
                if index + 1 < output_tokens:
                    logits = engine.model.forward([token], kv, "decode")
            torch.cuda.synchronize(engine.device)
            decode_seconds = time.perf_counter() - decode_started
            engine.cache.collect_timings(synchronize=True)
        after_hybrid = engine.dispatcher.snapshot() if hasattr(engine.dispatcher, "snapshot") else {}
        return {"prompt_tokens": len(prompt), "output_tokens": output_tokens, "decode_forward_steps": output_tokens - 1,
            "input_ids": prompt, "continuation_ids": actual_ids, "predicted_ids": predicted_ids,
            "decoded_text": engine.tokenizer.decode(actual_ids, skip_special_tokens=True),
            "prefill_seconds": prefill_seconds, "decode_seconds": decode_seconds,
            "decode_tokens_per_second": (output_tokens - 1) / decode_seconds,
            "total_seconds": time.perf_counter() - started,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(engine.device),
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(engine.device),
            "cache_delta": numeric_delta(before_cache, engine.cache.snapshot()),
            "hybrid_delta": numeric_delta(before_hybrid, after_hybrid),
            "hybrid_snapshot": after_hybrid,
            "cache_regime": describe_cache_regime(clear_decode_cache),
            "clear_decode_cache": clear_decode_cache,
            "resident_experts_at_request_entry": resident_at_entry,
            "resident_experts_after_prefill": resident_after_prefill,
            "resident_experts_at_decode_start": resident_at_decode_start,
            "workload": "fixed token budget, EOS ignored, teacher forced continuation after baseline"}
    finally:
        drain = getattr(engine.dispatcher, "drain", None)
        if drain:
            drain()
        torch.cuda.synchronize(engine.device)
        kv.keys.clear()
        kv.values.clear()


def seed_cache_gpu(engine: Engine, output_tokens: int, continuation_ids: list[int] | None = None) -> dict:
    """Seed this exact cache using a separate GPU-only fixed-token warmup.

    The candidate dispatcher/backend stay alive and are restored even on error.
    This is an experimental cache state, not the normal cold startup of CPU f=1.
    """
    original_hook = engine.model.expert_layer_execute
    engine.model.expert_layer_execute = GPUOnlyDispatcher(engine._execute_expert)
    try:
        sample = run_decode(engine, DEFAULT_MESSAGES, output_tokens, continuation_ids,
                            clear_decode_cache=True)
        return {"continuation_ids": sample["continuation_ids"],
                "resident_experts_after_seed": engine.cache.snapshot()["resident_experts"],
                "cache_delta": sample["cache_delta"], "total_seconds": sample["total_seconds"],
                "source": "Separate same-prompt same-token GPU-only warmup; excluded from performance timing",
                "forced_mode": "gpu_only"}
    finally:
        engine.model.expert_layer_execute = original_hook


def merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    result = []
    for start, end in sorted(intervals):
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            raise ValueError("Invalid timeline interval")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        elif end > start:
            result.append((start, end))
    return result


def intersection_duration(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> float:
    a, b = merge_intervals(first), merge_intervals(second)
    total = 0.0
    left = right = 0
    while left < len(a) and right < len(b):
        total += max(0.0, min(a[left][1], b[right][1]) - max(a[left][0], b[right][0]))
        if a[left][1] <= b[right][1]:
            left += 1
        else:
            right += 1
    return total


def anchor_offset(event: dict, anchor: dict) -> tuple[float, float]:
    trace_start, trace_end = event["ts"], event["ts"] + event["dur"]
    low = max(trace_start - anchor["inside_start"] * 1e6, trace_end - anchor["after"] * 1e6)
    high = min(trace_start - anchor["before"] * 1e6, trace_end - anchor["inside_end"] * 1e6)
    if high < low:
        raise ValueError("Profiler clock anchor intervals do not intersect")
    return (low + high) / 2, (high - low) / 2


def analyze_device_trace(trace: dict, cpu_spans: list[dict], anchors: list[dict]) -> dict:
    events = trace.get("traceEvents", [])
    kernels = [item for item in events if item.get("ph") == "X" and item.get("cat") == "kernel"
               and item.get("dur", 0) > 0]
    report = {"overlap_measured": False, "gpu_kernel_count": len(kernels), "cpu_call_count": len(cpu_spans),
              "scope": "CPU expert calls versus actual CUDA kernels; memcpy and host GPU submissions excluded"}
    if not kernels or not cpu_spans:
        report["proof_status"] = "incomplete: CUDA kernels or CPU call spans unavailable"
        return report
    offsets = []
    try:
        for anchor in anchors:
            matching = [item for item in events if item.get("ph") == "X" and item.get("name") == anchor["name"]]
            if len(matching) != 1:
                raise ValueError("Missing or ambiguous profiler clock anchor")
            offsets.append(anchor_offset(matching[0], anchor))
        if len(offsets) != 2:
            raise ValueError("Two profiler clock anchors are required")
    except (ValueError, KeyError, TypeError) as error:
        report["proof_status"] = f"incomplete: {error}"
        return report
    offset = (offsets[0][0] + offsets[1][0]) / 2
    uncertainty = max(item[1] for item in offsets) + abs(offsets[0][0] - offsets[1][0]) / 2
    cpu = [(item["start"] * 1e6 + offset, item["end"] * 1e6 + offset) for item in cpu_spans]
    gpu = [(item["ts"], item["ts"] + item["dur"]) for item in kernels]
    lower = [(start + uncertainty, end - uncertainty) for start, end in cpu if end - start > 2 * uncertainty]
    upper = [(start - uncertainty, end + uncertainty) for start, end in cpu]
    report.update(overlap_measured=True, proof_status="observed in separately profiled sample",
        cpu_clock_anchor_uncertainty_us=uncertainty,
        cuda_clock_uncertainty="Kineto GPU-to-host correlation uncertainty is not exposed; bounds cover CPU anchoring only",
        overlap_ms=intersection_duration(cpu, gpu) / 1000,
        overlap_lower_ms=intersection_duration(lower, gpu) / 1000,
        overlap_upper_ms=intersection_duration(upper, gpu) / 1000,
        cpu_union_ms=sum(end - start for start, end in merge_intervals(cpu)) / 1000,
        gpu_kernel_union_ms=sum(end - start for start, end in merge_intervals(gpu)) / 1000)
    trace.setdefault("traceEvents", []).extend({"ph": "X", "cat": "layerferry_cpu_expert", "name": "CPU expert",
        "pid": os.getpid(), "tid": item["thread_id"], "ts": start, "dur": end - start,
        "args": {"layer": item["layer"], "expert_id": item["expert_id"]}}
        for item, (start, end) in zip(cpu_spans, cpu))
    return report


def collect_device_trace(engine: Engine, continuation: list[int], path: Path,
                         clear_decode_cache: bool = True, seeded: bool = False) -> dict:
    if engine.cpu_backend is None:
        raise ValueError("Device trace requires a hybrid CPU profile")
    warmup = seed_cache_gpu(engine, len(continuation), continuation) if seeded else None
    spans, anchors = [], []
    lock = Lock()
    original = engine.cpu_backend.execute

    def measured(expert, hidden, cancel=None):
        started = time.perf_counter()
        try:
            return original(expert, hidden, cancel=cancel)
        finally:
            with lock:
                spans.append({"start": started, "end": time.perf_counter(), "thread_id": get_native_id(),
                              "layer": expert.layer, "expert_id": expert.expert_id})

    def anchor(name):
        row = {"name": name, "before": time.perf_counter()}
        with torch.profiler.record_function(name):
            row["inside_start"] = time.perf_counter()
            row["inside_end"] = time.perf_counter()
        row["after"] = time.perf_counter()
        anchors.append(row)

    engine.cpu_backend.execute = measured
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            anchor("layerferry.clock_anchor.before")
            trace_sample = run_decode(engine, DEFAULT_MESSAGES, len(continuation), continuation,
                                      clear_decode_cache=clear_decode_cache)
            anchor("layerferry.clock_anchor.after")
        path.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(path))
        trace = json.loads(path.read_text(encoding="utf-8"))
        report = analyze_device_trace(trace, spans, anchors)
        path.write_text(json.dumps(trace), encoding="utf-8")
        return {**report, "trace_path": str(path), "performance_sample": False,
                "clear_decode_cache": clear_decode_cache, "cache_regime": trace_sample["cache_regime"],
                "resident_experts_at_decode_start": trace_sample["resident_experts_at_decode_start"],
                "seeded_gpu_warmup": warmup}
    finally:
        engine.cpu_backend.execute = original


def environment(engine: Engine) -> dict:
    properties = torch.cuda.get_device_properties(engine.device)
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "gpu": properties.name,
            "gpu_total_memory_bytes": properties.total_memory, "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "global_torch_threads": torch.get_num_threads(), "source": engine.about()["model"],
            "cpu_topology": copy.deepcopy(getattr(engine, "cpu_topology", {"status": "unknown"}))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--profiles", nargs="+", default=["gpu", "native8-sync", "native8-overlap"], choices=list(PROFILES))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/hybrid-decode.json")
    parser.add_argument("--device-trace", type=Path)
    parser.add_argument("--decode-cache", choices=["clear", "prefill", "seeded"], default="clear",
                        help="clear resets cache; prefill retains state; seeded uses separate GPU-only warmup outside timing")
    args = parser.parse_args(argv)
    if args.repetitions < 1 or not 2 <= args.decode_tokens <= 128:
        parser.error("Repetitions must be positive and decode tokens between 2 and 128")
    profiles = resolve_profiles(args.profiles)
    clear_decode_cache = args.decode_cache == "clear"
    config = load_config(args.config)
    # Keep Torch intra-op settings fixed for GPU and every native worker profile.
    config.expert_execution.mode, config.expert_execution.overlap = "gpu_only", False
    engine = Engine(config)
    report = {"completed": False, "workload": "raw model.forward, fixed teacher-forced IDs, EOS ignored",
        "cache_regime": describe_cache_regime(clear_decode_cache), "decode_cache": args.decode_cache,
        "messages": DEFAULT_MESSAGES, "requested_repetitions": args.repetitions,
        "requested_output_tokens": args.decode_tokens, "profiles": [],
        "timing_note": "CUDA event transfers can contain stream submission gaps; do not infer PCIe bandwidth"}
    if args.decode_cache == "seeded":
        report["cache_regime"] = "Separate GPU-only same-prompt same-token warmup before every sample; retained through candidate prefill"
        report["seeded_scope"] = "Experimental cached state; not normal cold CPU f=1 startup or a claim that every route is hot"
    continuation = None
    try:
        engine.load()
        report["environment"] = environment(engine)
        if profiles[0].name != "gpu" and args.decode_cache != "seeded":
            activate_profile(engine, PROFILES["gpu"])
            calibration = run_decode(engine, DEFAULT_MESSAGES, args.decode_tokens,
                                     clear_decode_cache=clear_decode_cache)
            continuation = calibration["continuation_ids"]
            report["baseline_calibration"] = calibration
        rows = {profile.name: {"profile": profile.name, "samples": []} for profile in profiles}
        report["profiles"] = [rows[profile.name] for profile in profiles]
        report["round_orders"] = []
        report["ordering_policy"] = "Interleaved profiles per round; forward order then reverse order, repeated"
        for round_index in range(args.repetitions):
            ordering = round_profile_order(profiles, round_index)
            report["round_orders"].append([profile.name for profile in ordering])
            for order_index, profile in enumerate(ordering):
                details = activate_profile(engine, profile)
                row = rows[profile.name]
                if "requested" not in row:
                    row.update(details)
                warmup = None
                if args.decode_cache == "seeded":
                    warmup = seed_cache_gpu(engine, args.decode_tokens, continuation)
                    continuation = continuation or warmup["continuation_ids"]
                    print(json.dumps({"profile": profile.name, "round": round_index + 1,
                                      "warmup_resident_experts": warmup["resident_experts_after_seed"]}), flush=True)
                sample = run_decode(engine, DEFAULT_MESSAGES, args.decode_tokens, continuation,
                                    clear_decode_cache=clear_decode_cache)
                if warmup is not None:
                    sample["seeded_gpu_warmup"] = warmup
                    sample["cache_regime"] = "Separate GPU-only seeded cache retained through candidate prefill; not all routed experts guaranteed hot"
                continuation = continuation or sample["continuation_ids"]
                sample.update(round=round_index + 1, order=order_index + 1, profile_settings=details)
                row["samples"].append(sample)
                row["summary"] = summarize_samples(row["samples"])
                write_report(args.output, report)
                print(json.dumps({"profile": profile.name, "round": round_index + 1, "order": order_index + 1,
                                  "decode_tokens_per_second": sample["decode_tokens_per_second"]}), flush=True)
        report["continuation_ids"] = continuation
        if args.device_trace:
            profile = next((item for item in profiles if item.mode == "hybrid" and item.overlap), None)
            if profile is None:
                raise ValueError("Device trace needs a selected overlapping hybrid profile")
            activate_profile(engine, profile)
            report["device_trace"] = {"profile": profile.name, **collect_device_trace(engine, continuation, args.device_trace,
                clear_decode_cache=clear_decode_cache, seeded=args.decode_cache == "seeded")}
        report["completed"] = True
        write_report(args.output, report)
        return 0
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        write_report(args.output, report)
        raise
    finally:
        engine.unload()


if __name__ == "__main__":
    raise SystemExit(main())
