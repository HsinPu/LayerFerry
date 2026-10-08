from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.hybrid_decode import (PROFILES, activate_profile, analyze_device_trace,
    anchor_offset, intersection_duration, merge_intervals, numeric_delta, resolve_profiles,
    summarize_samples)
from layerferry.config import EngineConfig
from scripts.validate_cpu_model import (GATES, aggregate_quality, compare_logits, compare_routes)


def test_profiles_explicitly_distinguish_native_threads_fraction_and_cache():
    profiles = resolve_profiles(["gpu", "native12-overlap", "native8-cache0"])
    assert profiles[0].mode == "gpu_only"
    assert profiles[1].native_threads == 12 and profiles[1].overlap
    assert profiles[2].fraction == 1 and profiles[2].cache_gib == 0
    with pytest.raises(ValueError, match="unique"):
        resolve_profiles(["gpu", "gpu"])
    with pytest.raises(ValueError, match="Unknown"):
        resolve_profiles(["not-a-profile"])


@pytest.mark.parametrize("fails", [False, True])
def test_profile_activation_replaces_cache_before_rebinding_and_rolls_back(monkeypatch, fails):
    import benchmarks.hybrid_decode as module
    log = []
    old_cache, new_cache = object(), object()
    config = EngineConfig()
    engine = SimpleNamespace(config=config, cache=old_cache, cpu_backend=None,
        dispatcher=SimpleNamespace(drain=lambda: log.append("drain")), device=torch.device("cpu"),
        store=SimpleNamespace(experts={}))
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda device: log.append("sync"))
    monkeypatch.setattr(module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(module, "ExpertCache", lambda *args: new_cache)
    def configure():
        assert engine.cache is new_cache
        assert engine.config.model.adapter == "qwen4exp"
        assert engine.config.expert_execution.mode == "gpu_only"
        log.append("configure")
        if fails: raise RuntimeError("configure failed")
    engine.configure_expert_execution = configure
    if fails:
        with pytest.raises(RuntimeError, match="configure failed"):
            activate_profile(engine, PROFILES["gpu"])
        assert engine.cache is old_cache and engine.config is config
    else:
        details = activate_profile(engine, PROFILES["gpu"])
        assert engine.cache is new_cache
        assert details["effective"]["execution"]["mode"] == "gpu_only"
    assert log == ["drain", "sync", "configure"]


def test_numeric_deltas_do_not_treat_boolean_modes_as_counts():
    result = numeric_delta({"hits": 2, "buffers": {"bytes": 7}, "flag": False},
                           {"hits": 9, "buffers": {"bytes": 11}, "flag": True, "name": "native"})
    assert result == {"hits": 7, "buffers": {"bytes": 4}}


def test_summary_reports_median_p95_and_completed_count():
    samples = [{key: number for key in ("prefill_seconds", "decode_seconds", "total_seconds",
                "decode_tokens_per_second", "peak_vram_allocated_bytes")} for number in (1, 2, 3)]
    summary = summarize_samples(samples)
    assert summary["completed_repetitions"] == 3
    assert summary["decode_seconds"] == {"median": 2, "p95": 2.9}
    assert summarize_samples([])["completed_repetitions"] == 0


def test_interval_union_prevents_concurrent_gpu_kernels_double_count():
    assert merge_intervals([(0, 4), (2, 6), (7, 9)]) == [(0, 6), (7, 9)]
    assert intersection_duration([(1, 8)], [(0, 4), (2, 6), (7, 9)]) == 6
    with pytest.raises(ValueError, match="Invalid"):
        merge_intervals([(3, 2)])


def anchors_and_trace():
    anchors = [{"name": name, "before": start, "inside_start": start + 2e-6,
                "inside_end": start + 8e-6, "after": start + 10e-6}
               for name, start in (("before", 100.0), ("after", 101.0))]
    trace = {"traceEvents": [
        {"ph": "X", "cat": "cpu_op", "name": "before", "ts": 1_000_001, "dur": 8},
        {"ph": "X", "cat": "cpu_op", "name": "after", "ts": 2_000_001, "dur": 8},
        {"ph": "X", "cat": "kernel", "name": "real CUDA", "ts": 1_000_120, "dur": 40},
        {"ph": "X", "cat": "kernel", "name": "real CUDA 2", "ts": 1_000_140, "dur": 60},
        {"ph": "X", "cat": "cpu_op", "name": "gpu_submission_host", "ts": 1_000_100, "dur": 100},
        {"ph": "X", "cat": "gpu_memcpy", "name": "transfer", "ts": 1_000_100, "dur": 100}]}
    spans = [{"start": 100.000100, "end": 100.000200, "thread_id": 3, "layer": 15, "expert_id": 7}]
    return anchors, trace, spans


def test_trace_uses_real_kernels_and_calibrated_cpu_spans_with_error_bound():
    anchors, trace, spans = anchors_and_trace()
    result = analyze_device_trace(trace, spans, anchors)
    assert result["overlap_measured"] and result["gpu_kernel_count"] == 2
    assert result["overlap_ms"] == pytest.approx(0.08, abs=1e-6)
    assert result["overlap_lower_ms"] <= result["overlap_ms"] <= result["overlap_upper_ms"]
    assert result["cpu_clock_anchor_uncertainty_us"] <= 1.01
    assert trace["traceEvents"][-1]["cat"] == "layerferry_cpu_expert"


@pytest.mark.parametrize("missing", ["kernels", "anchors", "cpu"])
def test_incomplete_trace_does_not_claim_measured_overlap(missing):
    anchors, trace, spans = anchors_and_trace()
    if missing == "kernels":
        trace["traceEvents"] = [item for item in trace["traceEvents"] if item["cat"] != "kernel"]
    elif missing == "anchors":
        anchors = []
    else:
        spans = []
    assert not analyze_device_trace(trace, spans, anchors)["overlap_measured"]


def test_identical_logits_have_zero_drift_and_pass_frozen_gates():
    logits = torch.tensor([[1., 2., -1.], [3., 1., 0.]])
    result = compare_logits(logits, logits.clone(), [1, 0])
    assert result["mean_nll_delta"] == result["mean_kl"] == 0
    assert result["top1_agreement"] == 1
    summary = aggregate_quality([result])
    assert summary["passed"] and summary["predeclared_gates"] == GATES
    assert GATES == {"mean_nll_delta_max": 0.05, "mean_kl_max": 0.01, "top1_agreement_min": 0.95}


def test_quality_drift_or_nonfinite_cannot_be_accepted():
    reference = torch.tensor([[0., 6., -1.]])
    candidate = torch.tensor([[6., 0., -1.]])
    result = compare_logits(reference, candidate, [1])
    assert result["mean_nll_delta"] > 0.05 and result["mean_kl"] > 0.01
    assert not aggregate_quality([result])["passed"]
    result = compare_logits(reference, torch.tensor([[float("nan"), 0., 1.]]), [1])
    assert not result["finite"] and not aggregate_quality([result])["passed"]
    with pytest.raises(ValueError, match="vocabulary"):
        compare_logits(reference, candidate, [3])


def test_route_set_drift_distinguishes_membership_from_topk_order():
    reference = [{0: torch.tensor([0, 1]), 1: torch.tensor([2, 3])}]
    candidate = [{0: torch.tensor([1, 0]), 1: torch.tensor([2, 0])}]
    result = compare_routes(reference, candidate)
    assert result["changed_layer_positions"] == 1 and result["route_set_agreement"] == 0.5
    assert result["ordered_topk_changed_layer_positions"] == 2
    assert result["mean_expert_membership_change_fraction"] == 0.25
    with pytest.raises(ValueError, match="layers"):
        compare_routes(reference, [{0: torch.tensor([0, 1])}])


def test_rounds_interleave_all_profiles_and_reverse_order():
    from benchmarks.hybrid_decode import round_profile_order
    profiles = resolve_profiles(["gpu", "native8-sync", "native8-overlap"])
    assert [item.name for item in round_profile_order(profiles, 0)] == ["gpu", "native8-sync", "native8-overlap"]
    assert [item.name for item in round_profile_order(profiles, 1)] == ["native8-overlap", "native8-sync", "gpu"]
    assert round_profile_order(profiles, 2) == profiles
    assert round_profile_order(profiles, 0) is not profiles


def test_cpu_quality_gate_excludes_shared_prefill_that_would_inflate_agreement():
    from scripts.validate_cpu_model import compare_decode_logits
    reference = torch.tensor([[0., 1e-6]] * 20)
    candidate = reference.clone()
    candidate[-1] = torch.tensor([1e-6, 0.])
    targets = [1] * 20
    assert aggregate_quality([compare_logits(reference, candidate, targets)])["passed"]
    affected = compare_decode_logits(reference, candidate, targets)
    assert affected["positions"] == 19
    assert affected["top1_agreement"] == pytest.approx(18 / 19)
    assert not aggregate_quality([affected])["passed"]
    with pytest.raises(ValueError, match="decode position"):
        compare_decode_logits(reference[:1], candidate[:1], [1])


def test_environment_includes_observed_cpu_topology(monkeypatch):
    from benchmarks.hybrid_decode import environment
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(name="fixture", total_memory=123))
    topology = {"status": "observed", "groups": [{"group": 0, "logical_processors": 36}]}
    engine = SimpleNamespace(device="cpu", cpu_topology=topology, about=lambda: {"model": {"sha256": "fixture"}})
    report = environment(engine)
    assert report["cpu_topology"] == topology and report["cpu_topology"] is not topology


@pytest.mark.parametrize("clear_decode_cache", [True, False])
def test_decode_cache_policy_preserves_entry_and_prefill_states(monkeypatch, clear_decode_cache):
    from benchmarks.hybrid_decode import run_decode
    import benchmarks.hybrid_decode as module
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(module.torch.cuda, name, lambda *args: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(module.torch.cuda, name, lambda *args: 0)

    class Cache:
        resident = 3
        clears = 0

        def snapshot(self):
            return {"resident_experts": self.resident}

        def clear(self):
            self.clears += 1
            self.resident = 0

        def collect_timings(self, synchronize=False):
            pass

    cache = Cache()
    seen_decode_resident = []

    class Model:
        def create_state(self):
            # Opaque model-owned state: the benchmark must not reach into KV lists.
            return SimpleNamespace(length=0, nbytes=0, clear=lambda: None)

        def forward(self, ids, kv, phase):
            if phase == "decode":
                seen_decode_resident.append(cache.resident)
            return torch.tensor([[[0., 1., 2.]]])

    engine = SimpleNamespace(cache=cache, device="cpu", model=Model(),
        dispatcher=SimpleNamespace(snapshot=lambda: {}, drain=lambda: None),
        store=SimpleNamespace(manifest=SimpleNamespace(n_layers=1)),
        config=SimpleNamespace(runtime=SimpleNamespace(max_context=16, prefill_chunk_tokens=128)),
        tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: "fixture"), _prompt_tokens=lambda messages: [1])
    sample = run_decode(engine, [], 2, expected_prompt_tokens=None, clear_decode_cache=clear_decode_cache)
    assert sample["clear_decode_cache"] is clear_decode_cache
    assert sample["resident_experts_at_request_entry"] == 3
    assert cache.clears == (2 if clear_decode_cache else 0)
    assert sample["resident_experts_after_prefill"] == (0 if clear_decode_cache else 3)
    assert sample["resident_experts_at_decode_start"] == (0 if clear_decode_cache else 3)
    assert seen_decode_resident == [0 if clear_decode_cache else 3]
    if not clear_decode_cache:
        assert "may not cover" in sample["cache_regime"]


@pytest.mark.parametrize("fails", [False, True])
def test_gpu_seed_restores_candidate_hook_and_reuses_exact_cache(monkeypatch, fails):
    import benchmarks.hybrid_decode as module
    from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher
    candidate = object()
    cache = SimpleNamespace(snapshot=lambda: {"resident_experts": 7})
    engine = SimpleNamespace(cache=cache, model=SimpleNamespace(expert_layer_execute=candidate),
                             _execute_expert=lambda *args: None)

    def run(engine_arg, messages, budget, continuation, clear_decode_cache):
        assert engine_arg is engine and engine_arg.cache is cache
        assert isinstance(engine.model.expert_layer_execute, GPUOnlyDispatcher)
        assert budget == 2 and continuation == [1, 2] and clear_decode_cache
        if fails:
            raise RuntimeError("warmup failed")
        return {"continuation_ids": continuation, "cache_delta": {"hits": 3}, "total_seconds": 1.2}

    monkeypatch.setattr(module, "run_decode", run)
    if fails:
        with pytest.raises(RuntimeError, match="warmup failed"):
            module.seed_cache_gpu(engine, 2, [1, 2])
    else:
        warmup = module.seed_cache_gpu(engine, 2, [1, 2])
        assert warmup["resident_experts_after_seed"] == 7 and warmup["forced_mode"] == "gpu_only"
    assert engine.model.expert_layer_execute is candidate
