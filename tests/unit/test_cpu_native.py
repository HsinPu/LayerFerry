"""Native packed CPU kernels versus independent GGUF and activation-quant oracles."""
from __future__ import annotations

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import gguf
import numpy as np
import pytest
import torch

from layerferry.backends.cpu_quant import CPUQuantBackend, _Projection
from layerferry.weights.types import PackedExpert, PackedTensor

pytestmark = pytest.mark.skipif(not CPUQuantBackend.available(), reason="Optional native CPU DLL is not built")


def projection(kind: str, rows: int, cols: int, seed: int) -> PackedTensor:
    rng = np.random.default_rng(seed)
    block_bytes = {"Q4_K": 144, "Q6_K": 210}[kind]
    blocks = rng.integers(0, 256, (rows * cols // 256, block_bytes), dtype=np.uint8)
    if kind == "Q4_K":
        blocks[:, :4] = rng.uniform(-0.003, 0.003, (len(blocks), 2)).astype(np.float16).view(np.uint8)
    else:
        blocks[:, 208:] = rng.uniform(-0.0007, 0.0007, (len(blocks), 1)).astype(np.float16).view(np.uint8)
    return PackedTensor(kind, (rows, cols), kind, blocks.ravel())


def expert(kinds=("Q4_K", "Q4_K", "Q6_K"), hidden=256, intermediate=256):
    return PackedExpert(0, 0, projection(kinds[0], intermediate, hidden, 1),
        projection(kinds[1], intermediate, hidden, 2), projection(kinds[2], hidden, intermediate, 3))


def q8_activation(values: np.ndarray) -> np.ndarray:
    blocks = values.astype(np.float32).reshape(-1, 256)
    result = np.zeros_like(blocks)
    for index, block in enumerate(blocks):
        signed = block[np.argmax(np.abs(block))]
        if signed == 0:
            continue
        inv = np.float32(-127) / signed
        quant = np.minimum(np.rint(inv * block), 127).astype(np.int8)
        scale = np.float32(1) / inv
        result[index] = quant.astype(np.float32) * scale
    return result.reshape(values.shape)


def oracle(item: PackedExpert, x: torch.Tensor) -> torch.Tensor:
    weights = [gguf.quants.dequantize(p.data, gguf.GGMLQuantizationType[p.quant_type]).reshape(p.shape)
               for p in (item.gate, item.up, item.down)]
    quantized = q8_activation(x.numpy())
    gate, up = quantized @ weights[0].T, quantized @ weights[1].T
    middle = (torch.nn.functional.silu(torch.from_numpy(gate)).numpy() * up).astype(np.float32)
    return torch.from_numpy(q8_activation(middle) @ weights[2].T)


@pytest.mark.parametrize("kinds", [("Q4_K",)*3, ("Q6_K",)*3, ("Q4_K","Q4_K","Q6_K")])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("scalar", [False, True])
def test_packed_expert_matches_q8_activation_oracle(kinds, batch, scalar):
    item = expert(kinds, hidden=512)
    x = torch.from_numpy(np.random.default_rng(20).normal(size=(batch, 512)).astype(np.float32))
    expected = oracle(item, x)
    with CPUQuantBackend(8 << 20, native_threads=3, force_scalar=scalar) as backend:
        actual = backend.execute(item, x)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-4)
        assert actual.dtype == torch.float32 and actual.device.type == "cpu" and actual.is_contiguous()
        assert backend.peak_workspace_bytes == backend.workspace_bytes(item, batch) <= backend.scratch_bytes
        meta = backend.about()
        assert meta["quant_types"] == ["Q4_K", "Q6_K"]
        assert meta["persistent_dense_expert_bytes"] == 0
        assert len(meta["worker_affinities"]) == 3
        if scalar:
            assert meta["isa"] == "baseline"


def test_zero_activations_and_independently_owned_outputs():
    item = expert()
    with CPUQuantBackend(1 << 20, native_threads=2) as backend:
        first = backend.execute(item, torch.ones(1, 256))
        saved = first.clone()
        second = backend.execute(item, torch.zeros(1, 256))
        assert second.count_nonzero() == 0
        assert first.data_ptr() != second.data_ptr()
        torch.testing.assert_close(first, saved, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="closed"):
        backend.execute(item, torch.ones(1, 256))


@pytest.mark.parametrize("bad", [torch.ones(1,256,dtype=torch.float16), torch.ones(256),
    torch.ones(256,1).T, torch.ones(1,128), torch.ones(1,256,requires_grad=True)])
def test_input_contract(bad):
    # A [1,256] transposed 256x1 tensor is contiguous; use a true strided view.
    if bad.shape == (1,256) and bad.is_contiguous() and bad.dtype == torch.float32 and not bad.requires_grad:
        bad = torch.ones(1,512)[:,::2]
    with CPUQuantBackend(1 << 20, native_threads=1) as backend:
        with pytest.raises(ValueError):
            backend.execute(expert(), bad)


def test_budget_rejected_before_execution_and_nonfinite_contract():
    item = expert()
    with CPUQuantBackend(4096, native_threads=2) as backend:
        with pytest.raises(ValueError, match="scratch budget"):
            backend.execute(item, torch.ones(1,256))
        assert backend.peak_workspace_bytes == 0
    with CPUQuantBackend(1 << 20, native_threads=2) as backend:
        for value in (np.nan, np.inf, np.float32(1e-40)):
            with pytest.raises(ValueError, match="Non-finite|too small"):
                backend.execute(item, torch.full((1,256), float(value)))
        damaged = item.gate.data.copy()
        damaged[:2] = np.array([np.inf],dtype=np.float16).view(np.uint8)
        corrupt = PackedExpert(0,0,PackedTensor("bad",item.gate.shape,"Q4_K",damaged),item.up,item.down)
        with pytest.raises(ValueError, match="non-finite"):
            backend.execute(corrupt, torch.ones(1,256))
        assert torch.isfinite(backend.execute(item, torch.ones(1,256))).all()


def test_native_abi_rejects_bad_bytes_type_and_alias_without_assert():
    item = expert()
    x = torch.ones(1,256)
    output = torch.empty_like(x)
    with CPUQuantBackend(1 << 20, native_threads=1) as backend:
        projs = [_Projection(p.data.ctypes.data,p.nbytes,{"Q4_K":12,"Q6_K":14}[p.quant_type],*p.shape)
                 for p in (item.gate,item.up,item.down)]
        error = ct.create_string_buffer(512)
        def call(dst=output):
            return backend._lib.lf_execute(backend._context,*(ct.byref(p) for p in projs),
                x.data_ptr(),x.numel(),1,dst.data_ptr(),dst.numel(),None,error,len(error))
        projs[0].bytes -= 1
        assert call() == 1 and b"byte length" in error.value
        projs[0].bytes += 1
        projs[0].type = 0
        assert call() == 1 and b"Only Q4_K" in error.value
        projs[0].type = 12
        assert call(x) == 1 and b"overlap" in error.value
        assert call() == 0


def test_native_cancellation_drains_pool_and_allows_next_execution():
    item = expert(hidden=2048,intermediate=1024)
    cancel = Event()
    with CPUQuantBackend(32 << 20,native_threads=2) as backend:
        cancel.set()
        with pytest.raises(InterruptedError):
            backend.execute(item,torch.ones(1,2048),cancel)
        cancel.clear()
        # Long enough work to make a mid-flight cancellation observable; no GPU workload.
        x = torch.ones(128,2048)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(backend.execute,item,x,cancel)
            time.sleep(0.03)
            cancel.set()
            with pytest.raises(InterruptedError):
                future.result(timeout=10)
        result = backend.execute(item,torch.ones(1,2048))
        assert torch.isfinite(result).all()


def test_native_call_releases_gil():
    item = expert(hidden=2048,intermediate=1024)
    with CPUQuantBackend(32 << 20,native_threads=1) as backend:
        x = torch.ones(64,2048)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(backend.execute,item,x)
            # Other Python work must proceed while a CDLL call is executing.
            ticks = 0
            while not future.done() and ticks < 100_000:
                ticks += 1
            result = future.result(timeout=20)
        assert ticks > 0 and torch.isfinite(result).all()


@pytest.mark.parametrize("threads", [0,73,True])
def test_native_thread_validation(threads):
    with pytest.raises(ValueError,match="native_threads"):
        CPUQuantBackend(1 << 20,native_threads=threads)

@pytest.mark.parametrize("failure", ["event_allocation", "thread_construction", "thread_start", "cancel_read", "error_buffer"])
def test_native_cancel_setup_failure_reclaims_token_and_started_monitor(monkeypatch, failure):
    import layerferry.backends.cpu_quant as module

    class SetupFailure(RuntimeError):
        pass

    def fail(*_args, **_kwargs):
        raise SetupFailure(failure)

    class Cancellation:
        calls = 0
        def is_set(self):
            self.calls += 1
            if failure == "cancel_read" and self.calls == 2:
                raise SetupFailure(failure)
            return False

    class UnstartedThread:
        def start(self):
            fail()
        def join(self):
            pytest.fail("An unsuccessfully started monitor must not be joined")

    with CPUQuantBackend(1 << 20, native_threads=1) as backend:
        made, destroyed, monitors = [], [], []
        original_create = backend._lib.lf_cancel_create
        original_destroy = backend._lib.lf_cancel_destroy
        original_thread = module.Thread
        def create():
            token = original_create()
            made.append(token)
            return token
        def destroy(token):
            destroyed.append(token)
            original_destroy(token)
        def thread(*args, **kwargs):
            worker = original_thread(*args, **kwargs)
            monitors.append(worker)
            return worker
        monkeypatch.setattr(backend._lib, "lf_cancel_create", create)
        monkeypatch.setattr(backend._lib, "lf_cancel_destroy", destroy)
        with monkeypatch.context() as injection:
            if failure == "event_allocation":
                injection.setattr(module, "Event", fail)
            elif failure == "thread_construction":
                injection.setattr(module, "Thread", fail)
            elif failure == "thread_start":
                injection.setattr(module, "Thread", lambda **_: UnstartedThread())
            else:
                injection.setattr(module, "Thread", thread)
            if failure == "error_buffer":
                injection.setattr(module.ct, "create_string_buffer", fail)
            with pytest.raises(SetupFailure, match=failure):
                backend.execute(expert(), torch.ones(1, 256), Cancellation())
        assert len(made) == 1 and destroyed == made
        assert all(not worker.is_alive() for worker in monitors)
        # Resource and execute locks must permit the next request after a setup failure.
        assert torch.isfinite(backend.execute(expert(), torch.ones(1, 256))).all()
        assert len(made) == 2 and destroyed == made
