"""Real GGUF fixed-route decode replay: isolate expert arithmetic from route drift.

Run explicitly after the optional native DLL is built. This captures one GPU-only
forward and replays its exact per-layer input and model-provided routing weights.
It is a numerical integration gate, not a model quality or throughput benchmark.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from layerferry.backends.cpu_reference import CPUReferenceBackend
from layerferry.config import load_config
from layerferry.memory.expert_cache import ExpertCache
from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher, HybridExpertDispatcher
from layerferry.runtime.route_plan import LayerRoutes
from layerferry.runtime.runner import Engine

MESSAGES = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France? Answer briefly."}]
# Declared before collecting any result. No CLI option permits relaxing this gate.
GATES = {"native_vs_gpu_relative_l2_max": 0.05, "require_finite": True,
         "require_all_layers": 16, "require_shape_equality": True,
         "require_unchanged_routes": True, "require_bounded_workspace": True}


def config_identity(value: Any) -> dict:
    plain = asdict(value) if hasattr(value, "__dataclass_fields__") else value
    encoded = json.dumps(plain, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return {"configuration": json.loads(encoded), "sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def frozen_routes(routes: LayerRoutes) -> LayerRoutes:
    return LayerRoutes(routes.groups, routes.routing_weights.detach().clone(), routes.token_count)


def route_identity(routes: LayerRoutes) -> dict:
    weights = routes.routing_weights.detach().cpu().contiguous()
    grouping = [{"expert_id": group.expert_id, "token_indices": list(group.token_indices),
                 "topk_indices": list(group.topk_indices)} for group in routes.groups]
    encoded = json.dumps({"groups": grouping, "token_count": routes.token_count}, sort_keys=True).encode()
    digest = hashlib.sha256(encoded + weights.numpy().tobytes()).hexdigest()
    selected = [[None] * weights.shape[1] for _ in range(routes.token_count)]
    for group in routes.groups:
        for token, topk in zip(group.token_indices, group.topk_indices):
            if selected[token][topk] is not None:
                raise ValueError("Repeated token/top-k contribution in frozen routes")
            selected[token][topk] = group.expert_id
    if any(value is None for row in selected for value in row):
        raise ValueError("Frozen routes omit a token/top-k contribution")
    return {"sha256": digest, "groups": grouping, "selected_topk": selected,
            "routing_weights": weights.tolist(), "routing_weight_sums": weights.float().sum(-1).tolist(),
            "renormalized": False}


def compare_outputs(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    shape_equal = reference.shape == candidate.shape
    result = {"reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape),
              "shape_equal": shape_equal, "finite": False, "max_abs": None, "relative_l2": None}
    if not shape_equal or not reference.numel():
        return result
    old, new = reference.detach().to(device="cpu", dtype=torch.float64), candidate.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(old).all() and torch.isfinite(new).all()):
        return result
    delta, denominator = torch.linalg.vector_norm(new - old).item(), torch.linalg.vector_norm(old).item()
    relative = delta / denominator if denominator else (0.0 if delta == 0 else None)
    return {**result, "finite": True, "max_abs": (new - old).abs().max().item(),
            "relative_l2": relative, "reference_l2": denominator, "difference_l2": delta}


def aggregate_layers(rows: list[dict], gates: dict | None = None) -> dict:
    gates = GATES if gates is None else gates
    expected = set(range(gates["require_all_layers"]))
    observed = [row["layer"] for row in rows]
    checks = {"all_layers": len(observed) == len(expected) and set(observed) == expected,
              "finite": bool(rows) and all(all(metric.get("finite") for metric in row["comparisons"].values()) for row in rows),
              "shape": bool(rows) and all(all(metric.get("shape_equal") for metric in row["comparisons"].values()) for row in rows),
              "native_vs_gpu_relative_l2": bool(rows) and all(
                  row["comparisons"]["native_vs_gpu"].get("relative_l2") is not None
                  and row["comparisons"]["native_vs_gpu"]["relative_l2"] <= gates["native_vs_gpu_relative_l2_max"]
                  for row in rows),
              "unchanged_routes": bool(rows) and all(row.get("routes_unchanged", False) for row in rows),
              "bounded_workspace": bool(rows) and all(row.get("workspace_bounded", False) for row in rows)}
    return {"passed": all(checks.values()), "checks": checks, "layers": len(rows), "predeclared_gates": dict(gates)}


@dataclass(frozen=True)
class LayerSnapshot:
    layer: int
    flat: torch.Tensor
    routes: LayerRoutes
    gpu_output: torch.Tensor


class CaptureDispatcher:
    def __init__(self, expert_execute):
        self.delegate = GPUOnlyDispatcher(expert_execute)
        self.snapshots: dict[int, LayerSnapshot] = {}

    def __call__(self, layer, flat, routes, phase, cancel=None):
        saved_flat, saved_routes = (flat.detach().clone(), frozen_routes(routes)) if phase == "decode" else (None, None)
        if phase == "decode" and layer in self.snapshots:
            raise RuntimeError("Fixed-route replay captures exactly one decode forward")
        output = self.delegate.execute_layer(layer, flat, routes, phase, cancel)
        if phase == "decode":
            self.snapshots[layer] = LayerSnapshot(layer, saved_flat, saved_routes, output.detach().clone())
        return output


def q8_roundtrip(value: np.ndarray) -> np.ndarray:
    if value.dtype != np.float32 or value.ndim != 2 or value.shape[1] % 256:
        raise ValueError("Q8_K oracle requires FP32 rows with block width divisible by 256")
    if not np.isfinite(value).all():
        raise ValueError("Q8_K oracle input must be finite")
    blocks = value.reshape(-1, 256)
    output = np.zeros_like(blocks)
    for index, block in enumerate(blocks):
        signed_max = block[np.argmax(np.abs(block))]
        if signed_max == 0:
            continue
        scale_inverse = np.float32(-127) / signed_max
        if not np.isfinite(scale_inverse):
            raise ValueError("Q8_K oracle activation scale must be finite")
        quantized = np.minimum(np.rint(scale_inverse * block), 127).astype(np.int8)
        output[index] = quantized.astype(np.float32) * (np.float32(1) / scale_inverse)
    return output.reshape(value.shape)


class Q8ActivationOracle:
    """Independent official GGUF row-tile decoder and NumPy activation quantizer.

    Only one 64-row dense tile is retained. Upstream NumPy temporary allocations
    are diagnostic oracle overhead and are not counted as production workspace.
    """
    peak_tile_bytes = 0
    def _linear(self, projection, value):
        result = np.empty((value.shape[0], projection.shape[0]), dtype=np.float32)
        row_bytes = projection.nbytes // projection.shape[0]
        for start in range(0, projection.shape[0], 64):
            end = min(start + 64, projection.shape[0])
            raw = projection.data[start * row_bytes:end * row_bytes]
            dense = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[projection.quant_type]).reshape(end - start, projection.shape[1])
            self.peak_tile_bytes = max(self.peak_tile_bytes, dense.nbytes)
            result[:, start:end] = value @ dense.T
        return result

    def execute(self, expert, hidden, cancel=None):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Fixed-route oracle cancelled")
        quantized = q8_roundtrip(hidden.numpy())
        gate, up = self._linear(expert.gate, quantized), self._linear(expert.up, quantized)
        middle = F.silu(torch.from_numpy(gate)).numpy() * up
        output = self._linear(expert.down, q8_roundtrip(middle))
        if not np.isfinite(output).all():
            raise ValueError("Fixed-route oracle output is non-finite")
        return torch.from_numpy(output)

    def about(self):
        return {"backend": "diagnostic_q8_activation_oracle", "math_policy": "independent_q8_k_activation_numpy_fp32",
                "tile_rows": 64, "peak_dense_tile_bytes": self.peak_tile_bytes,
                "persistent_dense_expert_bytes": 0,
                "workspace_scope": "Diagnostic NumPy temporaries excluded from production scratch gate"}


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def replay_layer(engine, snapshot: LayerSnapshot, backend) -> tuple[torch.Tensor, dict]:
    cfg = engine.config
    cache = ExpertCache(engine.store.experts, engine.device, 0,
                        cfg.transfer.pinned_pool_mib * 1024**2, False)
    def unexpected_gpu(*_args, **_kwargs):
        raise RuntimeError("Cache-zero all-CPU fixed-route replay unexpectedly selected GPU")
    dispatcher = HybridExpertDispatcher(cache, unexpected_gpu, backend, mode="hybrid", cpu_miss_fraction=1,
        pinned_pool_bytes=cfg.hybrid_buffers.pinned_mib * 1024**2,
        gpu_workspace_limit_bytes=cfg.hybrid_buffers.gpu_workspace_mib * 1024**2,
        max_expert_groups=engine.store.manifest.n_experts_used, overlap=False)
    try:
        with torch.inference_mode():
            result = dispatcher.execute_layer(snapshot.layer, snapshot.flat, snapshot.routes, "decode")
            dispatcher.drain()
            torch.cuda.synchronize(engine.device)
            owned = result.detach().cpu().clone()
        status = dispatcher.snapshot()
        if status["cpu_finished_groups"] != len(snapshot.routes.groups) or status["gpu_submitted_groups"]:
            raise RuntimeError("Fixed-route replay did not execute every selected expert exactly once on CPU")
        return owned, status
    finally:
        dispatcher.close()
        cache.clear()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hybrid-native.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/cpu-fixed-routes.json")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    requested = config_identity(cfg)
    cfg.expert_execution.mode, cfg.expert_execution.overlap = "hybrid", False
    cfg.cpu_backend.implementation, cfg.cpu_backend.native_threads = "ggml_quant", 8
    cfg.validate()
    effective = config_identity(cfg)
    report = {"completed": False, "passed": False, "predeclared_gates": dict(GATES),
        "scope": "One frozen-route decode forward across all verified model layers; isolates expert math, not model-level accuracy or throughput",
        "requested": requested, "effective": effective,
        "replay_policy": {"cache_capacity_gib": 0, "cpu_miss_fraction": 1,
                          "overlap": False, "routing_weights_renormalized": False},
        "messages": MESSAGES, "layers": []}
    engine, reference, original_dispatcher, kv = Engine(cfg), None, None, None
    write_report(args.output, report)
    try:
        engine.load()
        report["predeclared_gates"]["require_all_layers"] = engine.store.manifest.n_layers
        original_dispatcher = engine.model.expert_layer_execute
        capture = CaptureDispatcher(engine._execute_expert)
        engine.model.expert_layer_execute = capture
        prompt = engine._prompt_tokens(MESSAGES)
        if cfg.model.adapter == "olmoe" and len(prompt) != 35:
            raise ValueError(f"Expected the fixed 35-token OLMoE prompt, found {len(prompt)}")
        if not prompt or len(prompt) + 1 > cfg.runtime.max_context:
            raise ValueError("Fixed-route prompt plus decode does not fit configured context")
        kv = engine.model.create_state()
        with torch.inference_mode():
            logits = engine.model.forward(prompt, kv, "prefill")
            next_token = int(logits[0, -1].argmax().item())
            engine.model.forward([next_token], kv, "decode")
            torch.cuda.synchronize(engine.device)
        engine.model.expert_layer_execute = original_dispatcher
        report["prompt_ids"], report["decode_token"] = prompt, next_token
        report["model"] = {"sha256": engine.store.manifest.sha256,
            "revision": engine.store.manifest.revision, "architecture": engine.store.manifest.architecture,
             "n_layers": engine.store.manifest.n_layers, "n_experts_used": engine.store.manifest.n_experts_used,
            "norm_topk_prob": engine.store.manifest.norm_topk_prob}
        reference = CPUReferenceBackend(cfg.cpu_backend.scratch_mib * 1024**2)
        oracle = Q8ActivationOracle()
        native = engine.cpu_backend
        for layer in range(engine.store.manifest.n_layers):
            snapshot = capture.snapshots[layer]
            identity = route_identity(snapshot.routes)
            reference_output, reference_status = replay_layer(engine, snapshot, reference)
            native_output, native_status = replay_layer(engine, snapshot, native)
            oracle_output, oracle_status = replay_layer(engine, snapshot, oracle)
            quant = [{"expert_id": group.expert_id,
                      "types": {name: getattr(engine.store.experts[layer, group.expert_id], name).quant_type
                                for name in ("gate", "up", "down")}}
                     for group in snapshot.routes.groups]
            budget = cfg.cpu_backend.scratch_mib * 1024**2
            production_buffers = [state["buffers"] for state in (reference_status, native_status)]
            pinned_budget = cfg.hybrid_buffers.pinned_mib * 1024**2
            gpu_buffer_budget = cfg.hybrid_buffers.gpu_workspace_mib * 1024**2
            bounded_buffers = all(state["pinned_allocated_bytes"] <= pinned_budget
                and state["gpu_workspace_allocated_bytes"] <= gpu_buffer_budget for state in production_buffers)
            row = {"layer": layer, "flat_shape": list(snapshot.flat.shape), "flat_dtype": str(snapshot.flat.dtype),
                "flat_sha256": hashlib.sha256(snapshot.flat.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                "routes": identity, "expert_quant_types": quant,
                "routes_unchanged": identity["sha256"] == route_identity(snapshot.routes)["sha256"],
                "comparisons": {"native_vs_gpu": compare_outputs(snapshot.gpu_output, native_output),
                    "reference_vs_gpu": compare_outputs(snapshot.gpu_output, reference_output),
                    "native_vs_reference": compare_outputs(reference_output, native_output),
                    "native_vs_q8_oracle": compare_outputs(oracle_output, native_output)},
                "workspace_bounded": native.peak_workspace_bytes <= budget and reference.peak_workspace_bytes <= budget and bounded_buffers,
                "workspace": {"budget_bytes_per_backend": budget, "native_peak_bytes": native.peak_workspace_bytes,
                    "reference_peak_bytes": reference.peak_workspace_bytes,
                    "pinned_ring_budget_bytes": pinned_budget, "gpu_buffer_budget_bytes": gpu_buffer_budget,
                    "pinned_ring_peak_bytes": max(state["pinned_allocated_bytes"] for state in production_buffers),
                    "gpu_buffer_peak_bytes": max(state["gpu_workspace_allocated_bytes"] for state in production_buffers),
                    "oracle_peak_dense_tile_bytes": oracle.peak_tile_bytes,
                    "oracle_temporary_scope": "Diagnostic NumPy oracle overhead is not production CPU scratch"},
                "replays": {"reference": reference_status, "native": native_status, "oracle": oracle_status}}
            report["layers"].append(row)
            report["gate"] = aggregate_layers(report["layers"], report["predeclared_gates"])
            write_report(args.output, report)
            print(json.dumps({"layer": layer, "native_vs_gpu": row["comparisons"]["native_vs_gpu"],
                "reference_vs_gpu": row["comparisons"]["reference_vs_gpu"]}), flush=True)
        report["completed"] = True
        report["passed"] = report["gate"]["passed"]
        write_report(args.output, report)
        return 0 if report["passed"] else 1
    except Exception as error:
        report["error"] = str(error)
        write_report(args.output, report)
        raise
    finally:
        if engine.model is not None and original_dispatcher is not None:
            engine.model.expert_layer_execute = original_dispatcher
        if kv is not None:
            kv.clear()
        engine.unload()


if __name__ == "__main__":
    raise SystemExit("Historical helper only. Use scripts/validate_flash_model.py for the supported Flash-Next model.")
