"""CPU-only checks for the fixed-route numerical report and capture contract."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from layerferry.runtime.route_plan import ExpertRoute, LayerRoutes
from layerferry.weights.types import PackedExpert, PackedTensor

SOURCE = Path(__file__).resolve().parents[2] / "scripts" / "validate_cpu_routes.py"
spec = importlib.util.spec_from_file_location("cpu_route_report", SOURCE)
# Dataclasses resolve their module through sys.modules during script loading.
import sys
report = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = report
spec.loader.exec_module(report)


def routes():
    return LayerRoutes((ExpertRoute(3, (0,), (1,)), ExpertRoute(5, (0,), (0,))),
                       torch.tensor([[0.2, 0.3]], dtype=torch.float16), 1)


def metric(relative=0.01):
    return {"shape_equal": True, "finite": True, "relative_l2": relative, "max_abs": 0.02}


def layer_rows():
    return [{"layer": layer, "routes_unchanged": True, "workspace_bounded": True,
        "comparisons": {"native_vs_gpu": metric(), "reference_vs_gpu": metric(0.7),
                        "native_vs_reference": metric(0.7), "native_vs_q8_oracle": metric()}}
        for layer in range(16)]


def test_predeclared_gate_is_all_layers_and_does_not_gate_reference_precision():
    rows = layer_rows()
    assert report.aggregate_layers(rows)["passed"]
    # Reference versus GPU drift is reported, not reinterpreted as exact parity.
    assert rows[0]["comparisons"]["reference_vs_gpu"]["relative_l2"] == 0.7
    assert report.GATES["native_vs_gpu_relative_l2_max"] == 0.05
    assert not report.aggregate_layers(rows[:-1])["passed"]
    rows[-1]["layer"] = 0
    assert not report.aggregate_layers(rows)["passed"]


@pytest.mark.parametrize("change", ["precision", "finite", "shape", "routes", "workspace", "undefined_relative"])
def test_fixed_route_gate_rejects_bad_numerical_or_lifecycle_evidence(change):
    rows = layer_rows()
    if change == "precision":
        rows[4]["comparisons"]["native_vs_gpu"]["relative_l2"] = 0.050001
    elif change in {"finite", "shape"}:
        key = "finite" if change == "finite" else "shape_equal"
        rows[4]["comparisons"]["native_vs_q8_oracle"][key] = False
    elif change == "undefined_relative":
        rows[4]["comparisons"]["native_vs_gpu"]["relative_l2"] = None
    else:
        rows[4]["routes_unchanged" if change == "routes" else "workspace_bounded"] = False
    assert not report.aggregate_layers(rows)["passed"]


def test_report_metrics_keep_finite_failure_and_zero_denominator_explicit(tmp_path):
    actual = report.compare_outputs(torch.tensor([[1.,2.]]),torch.tensor([[1.01,2.02]]))
    assert actual["finite"] and actual["shape_equal"]
    assert actual["relative_l2"] == pytest.approx(0.01, rel=1e-5)
    assert actual["max_abs"] == pytest.approx(0.02, rel=1e-5)
    zero = report.compare_outputs(torch.zeros(1,2),torch.zeros(1,2))
    assert zero["relative_l2"] == 0
    nonzero = report.compare_outputs(torch.zeros(1,2),torch.ones(1,2))
    assert nonzero["relative_l2"] is None
    bad = report.compare_outputs(torch.ones(1,2),torch.tensor([[float('nan'),1.]]))
    assert bad["finite"] is False and bad["max_abs"] is None
    assert not report.compare_outputs(torch.ones(1,2),torch.ones(2,1))["shape_equal"]
    path = tmp_path / "routes.json"
    report.write_report(path,{"metrics":bad,"completed":False})
    assert json.loads(path.read_text())["metrics"]["finite"] is False
    assert not path.with_suffix('.json.tmp').exists()


def test_configuration_digest_and_route_digest_capture_actual_weights_without_renormalization():
    assert report.config_identity({"b":2,"a":1})["sha256"] == report.config_identity({"a":1,"b":2})["sha256"]
    assert report.config_identity({"a":2})["sha256"] != report.config_identity({"a":1})["sha256"]
    source = routes()
    frozen = report.frozen_routes(source)
    identity = report.route_identity(frozen)
    assert identity["selected_topk"] == [[5,3]]
    assert identity["renormalized"] is False
    assert identity["routing_weight_sums"][0] == pytest.approx(0.5, abs=1e-4)
    source.routing_weights.fill_(1)
    assert report.route_identity(frozen)["sha256"] == identity["sha256"]
    assert report.route_identity(source)["sha256"] != identity["sha256"]


def test_route_identity_rejects_duplicate_or_missing_contributions():
    bad = LayerRoutes((ExpertRoute(3,(0,),(0,)),ExpertRoute(5,(0,),(0,))),torch.ones(1,2),1)
    with pytest.raises(ValueError,match="Repeated"):
        report.route_identity(bad)
    bad = LayerRoutes((ExpertRoute(3,(0,),(0,)),),torch.ones(1,2),1)
    with pytest.raises(ValueError,match="omit"):
        report.route_identity(bad)


def test_gpu_dispatcher_capture_freezes_one_decode_forward_on_cpu_test_double():
    def fake_gpu(layer, expert_id, value, phase):
        return value * (2 if expert_id == 3 else 3)
    capture = report.CaptureDispatcher(fake_gpu)
    flat = torch.tensor([[1.,2.]],dtype=torch.float16)
    frozen_source = routes()
    capture(0,flat,frozen_source,'prefill')
    assert not capture.snapshots
    output = capture(0,flat,frozen_source,'decode')
    saved = capture.snapshots[0]
    expected = flat * (3 * frozen_source.routing_weights[0,0] + 2 * frozen_source.routing_weights[0,1])
    torch.testing.assert_close(output,expected,rtol=0,atol=0)
    flat.zero_(); frozen_source.routing_weights.zero_(); output.zero_()
    torch.testing.assert_close(saved.flat,torch.tensor([[1.,2.]],dtype=torch.float16),rtol=0,atol=0)
    assert saved.routes.routing_weights.sum() > 0
    assert saved.gpu_output.count_nonzero() == 2
    with pytest.raises(RuntimeError,match="exactly one"):
        capture(0,flat,frozen_source,'decode')


def test_independent_q8_roundtrip_zero_signed_extrema_and_ties():
    assert np.array_equal(report.q8_roundtrip(np.zeros((1,256),dtype=np.float32)),np.zeros((1,256),dtype=np.float32))
    values = np.zeros((1,256),dtype=np.float32)
    values[0,:4] = [127.,-127.,0.5,1.5]
    actual = report.q8_roundtrip(values)
    # First maximum is positive, so scale=-1; round-to-nearest-even ties remain explicit.
    np.testing.assert_array_equal(actual[0,:4],np.array([127.,-127.,0.,2.],dtype=np.float32))
    with pytest.raises(ValueError,match="block width"):
        report.q8_roundtrip(np.zeros((1,255),dtype=np.float32))
    values[0,0] = np.inf
    with pytest.raises(ValueError,match="finite"):
        report.q8_roundtrip(values)


def test_oracle_uses_bounded_row_tiles_and_owned_outputs():
    blocks = np.zeros((256,144),dtype=np.uint8)
    blocks[:,:4] = np.array([[0.001,0]],dtype=np.float16).view(np.uint8)
    blocks[:,4:8] = 1; blocks[:,12:16] = 1
    blocks[:,16:] = 0x21
    tensor = PackedTensor('test',(256,256),'Q4_K',blocks.ravel())
    expert = PackedExpert(0,0,tensor,tensor,tensor)
    oracle = report.Q8ActivationOracle()
    first = oracle.execute(expert,torch.ones(1,256))
    saved = first.clone()
    second = oracle.execute(expert,torch.zeros(1,256))
    assert first.data_ptr() != second.data_ptr() and second.count_nonzero() == 0
    torch.testing.assert_close(first,saved,rtol=0,atol=0)
    assert oracle.peak_tile_bytes <= 64 * 256 * 4
    assert oracle.about()["persistent_dense_expert_bytes"] == 0


def test_verified_qwen_manifest_requires_all_48_layers_without_relaxing_precision():
    gates = {**report.GATES, "require_all_layers": 48}
    rows = layer_rows() * 3
    rows = [{**row, "layer": index} for index, row in enumerate(rows)]
    assert report.aggregate_layers(rows, gates)["passed"]
    assert not report.aggregate_layers(rows[:16], gates)["passed"]
    rows[-1]["comparisons"] = {**rows[-1]["comparisons"], "native_vs_gpu": metric(0.051)}
    assert not report.aggregate_layers(rows, gates)["passed"]
