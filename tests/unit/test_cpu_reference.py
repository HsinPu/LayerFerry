"""Independent GGUF oracle and resource/ownership tests for CPU expert math."""

from threading import Event

import gguf
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from layerferry.backends import cpu_reference
from layerferry.backends.cpu_reference import CPUReferenceBackend
from layerferry.weights.types import PackedExpert, PackedTensor


@pytest.fixture(autouse=True)
def bounded_test_threads():
    # Test-process only: the backend itself must not change global math threads.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def projection(name, shape, quant_type, seed=19):
    rng = np.random.default_rng(seed)
    if quant_type in ("F32", "F16"):
        scalar = np.float32 if quant_type == "F32" else np.float16
        raw = rng.normal(0, 0.035, shape).astype(scalar).view(np.uint8).reshape(-1)
    else:
        size = 144 if quant_type == "Q4_K" else 210
        blocks = rng.integers(0, 256, (np.prod(shape) // 256, size), dtype=np.uint8)
        if quant_type == "Q4_K":
            blocks[:, :4] = rng.uniform(-0.001, 0.001, (blocks.shape[0], 2)).astype(np.float16).view(np.uint8)
        else:
            blocks[:, 208:] = rng.uniform(-0.0005, 0.0005, (blocks.shape[0], 1)).astype(np.float16).view(np.uint8)
        raw = blocks.reshape(-1)
    return PackedTensor(name, shape, quant_type, raw)


def expert(types=("Q4_K", "Q4_K", "Q6_K"), hidden=256, intermediate=256):
    return PackedExpert(0, 7, projection("gate", (intermediate, hidden), types[0], 11),
                        projection("up", (intermediate, hidden), types[1], 13),
                        projection("down", (hidden, intermediate), types[2], 17))


def oracle(projection):
    decoded = gguf.quants.dequantize(projection.data,
                                    gguf.GGMLQuantizationType[projection.quant_type])
    return torch.from_numpy(np.array(decoded.reshape(projection.shape), dtype=np.float32, copy=True))


@pytest.mark.parametrize("quant_type", ["F32", "F16", "Q4_K", "Q6_K"])
@pytest.mark.parametrize("tile_rows", [1, 7, 64])
@pytest.mark.parametrize("batch", [1, 3])
def test_expert_matches_independent_full_fp32_oracle(quant_type, tile_rows, batch):
    packed = expert((quant_type,) * 3)
    hidden = torch.from_numpy(np.random.default_rng(37).normal(0, 0.3, (batch, 256)).astype(np.float32))
    # A higher precision mathematical oracle avoids treating one FP32 GEMM
    # reduction order as exact. The independently decoded weights stay FP32.
    high = hidden.double()
    expected = F.linear(F.silu(F.linear(high, oracle(packed.gate).double()))
                        * F.linear(high, oracle(packed.up).double()), oracle(packed.down).double())
    backend = CPUReferenceBackend(8 * 1024**2, tile_rows)
    before = torch.get_num_threads()
    actual = backend.execute(packed, hidden)
    assert torch.get_num_threads() == before
    assert actual.dtype == torch.float32 and actual.device.type == "cpu" and actual.is_contiguous()
    # Locked 2 ppm global-scale bound for this FP32 arithmetic fixture. This is
    # a kernel test, not the separate end-to-end CPU/GPU model quality gate.
    scale = max(1.0, expected.abs().max().item())
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-6 * scale)
    assert backend.peak_workspace_bytes == backend.required_workspace_bytes(packed, batch)
    assert backend.peak_workspace_bytes <= backend.scratch_bytes


@pytest.mark.parametrize("quant_type", ["F32", "F16", "Q4_K", "Q6_K"])
def test_decoding_each_tail_tile_matches_official_bits(quant_type):
    packed = projection("weight", (73, 512), quant_type)
    scratch = cpu_reference._DecodeScratch(7 * 2, 7 * 512)
    destination = torch.empty((7, 512), dtype=torch.float32)
    expected = oracle(packed)
    for start in range(0, 73, 7):
        rows = min(7, 73 - start)
        view = destination[:rows]
        cpu_reference._decode_tile(packed, start, rows, view, scratch)
        torch.testing.assert_close(view, expected[start:start + rows], rtol=0, atol=0)


def test_mixed_types_independent_owned_output_and_no_dense_cache():
    packed = expert(("F16", "Q4_K", "Q6_K"), intermediate=512)
    backend = CPUReferenceBackend(2 * 1024**2, tile_rows=7)
    first = backend.execute(packed, torch.ones(2, 256))
    saved = first.clone()
    second = backend.execute(packed, torch.zeros(2, 256))
    torch.testing.assert_close(first, saved, rtol=0, atol=0)
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    assert not second.any()
    info = backend.about()
    assert info["dense_expert_cache_bytes"] == 0
    assert info["output_ownership"] == "independent_per_call"
    assert "torch_blas_internal" in info["scratch_excludes"]
    assert not any(isinstance(value, (torch.Tensor, np.ndarray)) for value in vars(backend).values())


def test_budget_rejects_before_allocating(monkeypatch):
    packed = expert()
    probe = CPUReferenceBackend(2 * 1024**2)
    required = probe.required_workspace_bytes(packed, 1)
    backend = CPUReferenceBackend(required - 1)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("must reject insufficient scratch before allocating")

    monkeypatch.setattr(torch, "empty", unexpected_allocation)
    with pytest.raises(ValueError, match="managed scratch bytes"):
        backend.execute(packed, torch.ones(1, 256))
    assert backend.peak_workspace_bytes == 0


def test_exact_budget_and_fixed_tile_bound(monkeypatch):
    packed = expert(("Q4_K", "Q6_K", "Q4_K"), intermediate=512)
    probe = CPUReferenceBackend(2 * 1024**2)
    required = probe.required_workspace_bytes(packed, 2)
    backend = CPUReferenceBackend(required)
    decode = cpu_reference._decode_tile
    rows_seen = []

    def checked_decode(projection, start, rows, destination, scratch):
        rows_seen.append(rows)
        assert rows <= 64
        assert destination.numel() <= 64 * 512
        return decode(projection, start, rows, destination, scratch)

    monkeypatch.setattr(cpu_reference, "_decode_tile", checked_decode)
    backend.execute(packed, torch.ones(2, 256))
    assert rows_seen and max(rows_seen) == 64
    assert backend.peak_workspace_bytes == required


@pytest.mark.parametrize("scratch,tile", [(0, 64), (-1, 64), (True, 64), (2**20, 0),
                                          (2**20, 65), (2**20, True)])
def test_constructor_limits(scratch, tile):
    with pytest.raises(ValueError):
        CPUReferenceBackend(scratch, tile)


@pytest.mark.parametrize("hidden", [torch.ones(1, 256, dtype=torch.float16), torch.ones(256),
                                    torch.ones(1, 255), torch.ones(0, 256),
                                    torch.ones(256, 2).T])
def test_input_validation(hidden):
    with pytest.raises(ValueError):
        CPUReferenceBackend(2 * 1024**2).execute(expert(), hidden)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_gpu_input_rejected():
    with pytest.raises(ValueError, match="CPU float32"):
        CPUReferenceBackend(2 * 1024**2).execute(expert(), torch.ones(1, 256, device="cuda"))


def test_mismatched_shapes_and_tampered_packed_bytes_rejected():
    packed = expert()
    wrong = PackedExpert(0, 0, packed.gate, packed.up,
                         projection("down", (256, 512), "F32"))
    with pytest.raises(ValueError, match="projection shapes"):
        CPUReferenceBackend(2 * 1024**2).execute(wrong, torch.ones(1, 256))
    object.__setattr__(packed.gate, "data", packed.gate.data[:-1])
    with pytest.raises(ValueError, match="packed bytes"):
        CPUReferenceBackend(2 * 1024**2).execute(packed, torch.ones(1, 256))


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_input_rejected(nonfinite):
    hidden = torch.ones(3, 256)
    hidden[-1, -1] = nonfinite
    with pytest.raises(ValueError, match="hidden input.*non-finite"):
        CPUReferenceBackend(2 * 1024**2).execute(expert(), hidden)


@pytest.mark.parametrize("quant_type", ["F32", "F16", "Q4_K", "Q6_K"])
def test_nonfinite_weight_rejected(quant_type):
    packed = expert((quant_type,) * 3)
    raw = packed.down.data.copy()
    if quant_type == "Q4_K":
        raw[:2] = np.array([np.inf], dtype=np.float16).view(np.uint8)
    elif quant_type == "Q6_K":
        raw[208:210] = np.array([np.inf], dtype=np.float16).view(np.uint8)
    else:
        scalar = np.float32 if quant_type == "F32" else np.float16
        raw[:np.dtype(scalar).itemsize] = np.array([np.nan], dtype=scalar).view(np.uint8)
    bad_down = PackedTensor("down", packed.down.shape, quant_type, raw)
    packed = PackedExpert(0, 0, packed.gate, packed.up, bad_down)
    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError, match="down.*non-finite"):
            CPUReferenceBackend(2 * 1024**2).execute(packed, torch.ones(1, 256))


def test_finite_weights_with_overflowing_gate_fail_before_silu():
    raw = np.full((2, 2), 1e38, dtype=np.float32).view(np.uint8).reshape(-1)
    packed = PackedExpert(0, 0, PackedTensor("gate", (2, 2), "F32", raw),
                         projection("up", (2, 2), "F32"), projection("down", (2, 2), "F32"))
    with pytest.raises(ValueError, match="gate projection.*non-finite"):
        CPUReferenceBackend(1024).execute(packed, torch.full((1, 2), -100.0))


def test_cancellation_before_allocation_and_during_tile_releases_lock(monkeypatch):
    packed = expert()
    backend = CPUReferenceBackend(2 * 1024**2, tile_rows=7)
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        backend.execute(packed, torch.ones(1, 256), cancel)
    assert backend.peak_workspace_bytes == 0
    cancel.clear()
    decode = cpu_reference._decode_tile

    def cancelled_decode(*args):
        decode(*args)
        cancel.set()

    monkeypatch.setattr(cpu_reference, "_decode_tile", cancelled_decode)
    with pytest.raises(InterruptedError, match="cancelled"):
        backend.execute(packed, torch.ones(1, 256), cancel)
    monkeypatch.setattr(cpu_reference, "_decode_tile", decode)
    backend.execute(packed, torch.ones(1, 256))


def test_concurrent_execution_rejected_and_invalid_cancel():
    backend = CPUReferenceBackend(2 * 1024**2)
    assert backend._execute_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="concurrent"):
            backend.execute(expert(), torch.ones(1, 256))
    finally:
        backend._execute_lock.release()
    with pytest.raises(TypeError, match="is_set"):
        backend.execute(expert(), torch.ones(1, 256), cancel=object())


def test_cpu_allocations_ignore_callers_default_device_context():
    packed = expert(("F32",) * 3, hidden=16, intermediate=8)
    hidden = torch.ones((1, 16), dtype=torch.float32, device="cpu")
    backend = CPUReferenceBackend(1024**2)
    with torch.device("meta"):
        result = backend.execute(packed, hidden)
    assert result.device.type == "cpu"
    assert torch.isfinite(result).all()
