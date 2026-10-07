"""Small teacher-forced GGUF numerical gate for CPU expert execution.

This compares approximations against the current GPU FP16 engine. It is not a
broad model accuracy assessment and uses no human ground-truth answers.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from benchmarks.hybrid_decode import (PROFILES, activate_profile, environment,
    numeric_delta, resolve_profiles, write_report)
from layerferry.config import load_config
from layerferry.models.olmoe import KVState
from layerferry.runtime.runner import Engine


CASES = [
    {"name": "knowledge", "prompt": "What is the capital of France? Answer briefly."},
    {"name": "arithmetic", "prompt": "Calculate 17 * 23 and give the integer result."},
    {"name": "code", "prompt": "Write a Python function that adds two numbers."},
    {"name": "summary", "prompt": "Summarize in one sentence: Bees pollinate flowers. This helps plants make seeds and supports ecosystems."},
    {"name": "planets", "prompt": "Name the first three planets in order from the Sun."},
]
# Declared before any measured result. Do not relax these after observing failures.
GATES = {"mean_nll_delta_max": 0.05, "mean_kl_max": 0.01, "top1_agreement_min": 0.95}


def compare_logits(reference: torch.Tensor, candidate: torch.Tensor, targets: list[int]) -> dict:
    if reference.ndim != 2 or candidate.shape != reference.shape or reference.shape[0] != len(targets):
        raise ValueError("Teacher-forced logits and targets have incompatible shapes")
    finite = bool(torch.isfinite(reference).all().item() and torch.isfinite(candidate).all().item())
    if not finite:
        return {"finite": False, "positions": len(targets), "error": "Non-finite logits"}
    if any(type(token) is not int or not 0 <= token < reference.shape[1] for token in targets):
        raise ValueError("Quality target is outside the vocabulary")
    log_p = F.log_softmax(reference.double(), dim=-1)
    log_q = F.log_softmax(candidate.double(), dim=-1)
    indices = torch.tensor(targets, dtype=torch.long, device=reference.device)[:, None]
    nll_reference = -log_p.gather(-1, indices).squeeze(-1)
    nll_candidate = -log_q.gather(-1, indices).squeeze(-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1).clamp_min(0)
    matches = reference.argmax(-1) == candidate.argmax(-1)
    return {"finite": True, "positions": len(targets),
        "reference_nll": nll_reference.tolist(), "candidate_nll": nll_candidate.tolist(),
        "nll_delta": (nll_candidate - nll_reference).tolist(), "kl": kl.tolist(),
        "top1_matches": matches.tolist(), "top1_agreement": matches.double().mean().item(),
        "mean_nll_delta": (nll_candidate - nll_reference).mean().item(), "mean_kl": kl.mean().item(),
        "max_abs_logit_difference": (reference.double() - candidate.double()).abs().max().item()}


def compare_decode_logits(reference: torch.Tensor, candidate: torch.Tensor, targets: list[int]) -> dict:
    """Position zero is a shared GPU prefill result and cannot inflate CPU gates."""
    if len(targets) < 2:
        raise ValueError("Quality gates require at least one CPU-affected decode position")
    return compare_logits(reference[1:], candidate[1:], targets[1:])


def compare_routes(reference: list[dict[int, torch.Tensor]], candidate: list[dict[int, torch.Tensor]]) -> dict:
    if len(reference) != len(candidate):
        raise ValueError("Routing traces have different position counts")
    total = changed = membership = order_changed = 0
    for old_position, new_position in zip(reference, candidate):
        if set(old_position) != set(new_position):
            raise ValueError("Routing trace layers differ")
        for layer in old_position:
            old, new = old_position[layer], new_position[layer]
            if old.shape != new.shape or old.ndim != 1:
                raise ValueError("Routing expert sets have incompatible shapes")
            old_ids, new_ids = old.tolist(), new.tolist()
            total += 1
            changed += set(old_ids) != set(new_ids)
            order_changed += old_ids != new_ids
            membership += len(set(old_ids).symmetric_difference(new_ids)) / (2 * max(1, len(old_ids)))
    return {"layer_positions": total, "changed_layer_positions": changed,
            "route_set_agreement": 1 - changed / total if total else None,
            "mean_expert_membership_change_fraction": membership / total if total else None,
            "ordered_topk_changed_layer_positions": order_changed}


def aggregate_quality(cases: list[dict], gates: dict = GATES) -> dict:
    positions = sum(item.get("positions", 0) for item in cases)
    finite = bool(cases and all(item.get("finite") for item in cases))
    result = {"finite": finite, "positions": positions, "predeclared_gates": dict(gates), "passed": False}
    if not finite or not positions:
        return result
    nll = [value for item in cases for value in item["nll_delta"]]
    kl = [value for item in cases for value in item["kl"]]
    matches = [value for item in cases for value in item["top1_matches"]]
    if not (len(nll) == len(kl) == len(matches) == positions):
        raise ValueError("Quality position counts disagree")
    mean_nll, mean_kl, agreement = sum(nll) / positions, sum(kl) / positions, sum(matches) / positions
    checks = {"nll_delta": mean_nll <= gates["mean_nll_delta_max"],
              "kl": mean_kl <= gates["mean_kl_max"], "top1": agreement >= gates["top1_agreement_min"]}
    return {**result, "mean_nll_delta": mean_nll, "mean_kl": mean_kl, "top1_agreement": agreement,
            "gate_checks": checks, "passed": all(checks.values())}


def collect_case(engine: Engine, case: dict, positions: int, targets: list[int] | None = None) -> dict:
    if positions < 1 or (targets is not None and len(targets) != positions):
        raise ValueError("Invalid quality position budget")
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": case["prompt"]}]
    prompt = engine._prompt_tokens(messages)
    if len(prompt) + positions > engine.config.runtime.max_context:
        raise ValueError("Quality case exceeds configured context")
    engine.cache.clear()
    kv = KVState.empty(engine.store.manifest.n_layers)
    collected_logits, collected_routes, ids = [], [], []
    before = engine.dispatcher.snapshot() if hasattr(engine.dispatcher, "snapshot") else {}
    try:
        with torch.inference_mode():
            trace = {}
            # These short fixed cases fit one prefill; model native context is still enforced.
            logits = engine.model.forward(prompt, kv, "prefill", trace=trace)
            engine.cache.clear()
            for index in range(positions):
                collected_logits.append(logits[0, -1].detach().cpu().clone())
                collected_routes.append({layer: item["selected"][-1].clone() for layer, item in trace.items()})
                token = targets[index] if targets is not None else int(logits[0, -1].argmax().item())
                ids.append(token)
                if index + 1 < positions:
                    trace = {}
                    logits = engine.model.forward([token], kv, "decode", trace=trace)
            torch.cuda.synchronize(engine.device)
            engine.cache.collect_timings(synchronize=True)
        after = engine.dispatcher.snapshot() if hasattr(engine.dispatcher, "snapshot") else {}
        return {"input_ids": prompt, "target_ids": ids, "logits": torch.stack(collected_logits),
                "routes": collected_routes, "hybrid_delta": numeric_delta(before, after)}
    finally:
        drain = getattr(engine.dispatcher, "drain", None)
        if drain:
            drain()
        torch.cuda.synchronize(engine.device)
        kv.keys.clear()
        kv.values.clear()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=["native8-overlap", "native8-cache0"])
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=[case["name"] for case in CASES], default=[case["name"] for case in CASES])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/cpu-model-quality.json")
    args = parser.parse_args(argv)
    if not 2 <= args.positions <= 32:
        parser.error("Positions must be between 2 and 32 to include CPU-affected decode logits")
    profiles = resolve_profiles(args.profiles)
    if any(profile.mode != "hybrid" for profile in profiles):
        parser.error("Quality candidates must be hybrid profiles; GPU baseline is automatic")
    if len(set(args.cases)) != len(args.cases):
        parser.error("Quality cases must be unique")
    selected = [case for case in CASES if case["name"] in args.cases]
    config = load_config(args.config)
    config.expert_execution.mode, config.expert_execution.overlap = "gpu_only", False
    engine = Engine(config)
    report = {"completed": False, "passed": False, "predeclared_gates": GATES,
        "scope": "Small teacher-forced numerical comparison against GPU FP16; not broad accuracy or ground-truth correctness",
        "positions_per_case": args.positions, "compared_decode_positions_per_case": args.positions - 1,
        "gate_scope": "Shared GPU prefill position zero excluded; only subsequent CPU-affected decode positions count",
        "cases": selected, "profiles": [],
        "cache_regime": "cold at decode start of each case; later positions can warm cache",
        "eos_policy": "Fixed position count; EOS does not stop numerical comparison"}
    references = {}
    try:
        engine.load()
        report["environment"] = environment(engine)
        activate_profile(engine, PROFILES["gpu"])
        report["baseline"] = []
        for case in selected:
            value = collect_case(engine, case, args.positions)
            references[case["name"]] = value
            report["baseline"].append({"case": case["name"], "input_ids": value["input_ids"], "target_ids": value["target_ids"]})
            write_report(args.output, report)
            print(json.dumps({"baseline_case": case["name"], "positions": args.positions}), flush=True)
        for profile in profiles:
            details = activate_profile(engine, profile)
            row = {"profile": profile.name, **details, "cases": []}
            report["profiles"].append(row)
            for case in selected:
                reference = references[case["name"]]
                value = collect_case(engine, case, args.positions, reference["target_ids"])
                if value["input_ids"] != reference["input_ids"]:
                    raise RuntimeError("Candidate and baseline prompts differ")
                metrics = compare_decode_logits(reference["logits"], value["logits"], reference["target_ids"])
                result = {"case": case["name"], **metrics,
                    "route_drift": compare_routes(reference["routes"][1:], value["routes"][1:]), "hybrid_delta": value["hybrid_delta"]}
                row["cases"].append(result)
                row["quality"] = aggregate_quality(row["cases"])
                write_report(args.output, report)
                print(json.dumps({"profile": profile.name, "case": case["name"],
                    "mean_nll_delta": metrics.get("mean_nll_delta"), "mean_kl": metrics.get("mean_kl"),
                    "top1_agreement": metrics.get("top1_agreement")}), flush=True)
            row["quality"] = aggregate_quality(row["cases"])
        report["completed"] = True
        report["passed"] = all(row["quality"]["passed"] for row in report["profiles"])
        write_report(args.output, report)
        return 0 if report["passed"] else 1
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        write_report(args.output, report)
        raise
    finally:
        engine.unload()


if __name__ == "__main__":
    raise SystemExit(main())
