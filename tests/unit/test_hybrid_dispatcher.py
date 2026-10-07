from threading import Event

import numpy as np
import pytest
import torch

from layerferry.memory.expert_cache import ExpertCache
from layerferry.memory.hybrid_buffers import HybridBuffers
from layerferry.models.olmoe import merge_expert_output
from layerferry.runtime.expert_dispatcher import HybridExpertDispatcher
from layerferry.runtime.route_plan import build_layer_routes, plan_fixed_routes
from layerferry.weights.types import PackedExpert, PackedTensor


CUDA = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def experts():
    result = {}
    for expert_id in range(4):
        parts = [PackedTensor(name, (16, 16), "F32", np.full((16, 16), expert_id,
                              dtype=np.float32).view(np.uint8).reshape(-1)) for name in ("gate", "up", "down")]
        result[0, expert_id] = PackedExpert(0, expert_id, *parts)
    return result


class CPUBackend:
    peak_workspace_bytes = 0

    def __init__(self, cancel_after=False, fail=False):
        self.calls = []
        self.cancel_after, self.fail = cancel_after, fail

    def execute(self, expert, hidden, cancel=None):
        assert hidden.device.type == "cpu" and hidden.dtype == torch.float32 and hidden.is_contiguous()
        self.calls.append(expert.expert_id)
        if self.fail:
            raise ValueError("CPU failure")
        result = hidden * (expert.expert_id + 1)
        if self.cancel_after:
            cancel.set()
        return result

    def about(self):
        return {"implementation": "test_exact"}


def setup(capacity_slots=1, fraction=0.5, backend=None):
    values = experts()
    size = values[0, 0].nbytes
    device = torch.device("cuda:0")
    cache = ExpertCache(values, device, capacity_slots * size, size)
    calls = []

    def execute(layer, expert_id, hidden, phase, lease=None):
        calls.append(expert_id)
        if lease is None:
            with cache.acquire((layer, expert_id), phase) as acquired:
                return execute_value(expert_id, hidden, acquired)
        return execute_value(expert_id, hidden, lease)

    def execute_value(expert_id, hidden, lease):
        assert lease.expert.expert_id == expert_id and not lease.released
        torch.testing.assert_close(lease.projection("gate")[:4].view(torch.float32),
                                   torch.tensor([expert_id], dtype=torch.float32, device=device))
        return hidden * (expert_id + 1)

    dispatcher = HybridExpertDispatcher(cache, execute, backend or CPUBackend(),
                                       cpu_miss_fraction=fraction, max_expert_groups=4)
    return cache, dispatcher, calls


def routes(device, selected=(0, 1, 2)):
    return build_layer_routes(torch.tensor([selected]),
                              torch.tensor([[0.125, 0.25, 0.5]], device=device, dtype=torch.float16), 4)


def expected(flat, selected_routes):
    result = torch.zeros_like(flat)
    for route in selected_routes.groups:
        merge_expert_output(result, route, selected_routes.routing_weights,
                            flat * (route.expert_id + 1))
    return result


def test_fixed_cpu_fraction_counts_misses_and_preserves_hits():
    current = build_layer_routes(torch.tensor([[0, 1, 2, 3]]), torch.ones(1, 4), 4)
    plan = plan_fixed_routes(current, frozenset({3}), 0.5, 8)
    assert [item.route.expert_id for item in plan.cpu_groups] == [0]
    assert [item.route.expert_id for item in plan.gpu_groups] == [1, 2, 3]
    assert plan.assignments[3].cache_hit and plan.generation == 8
    with pytest.raises(ValueError, match="fraction"):
        plan_fixed_routes(current, frozenset(), float("nan"), 0)


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75, 1.0])
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sync_mixed_miss_execution_merges_exactly_once(fraction):
    cache, dispatcher, gpu_calls = setup(0, fraction)
    flat = torch.full((1, 16), 0.25, device=cache.device, dtype=torch.float16)
    selected_routes = routes(cache.device)
    result = dispatcher(0, flat, selected_routes, "decode")
    torch.testing.assert_close(result, expected(flat, selected_routes), atol=0, rtol=0)
    stats = dispatcher.snapshot()
    assert stats["cpu_assigned_groups"] == stats["cpu_finished_groups"] == int(3 * fraction)
    assert stats["gpu_assigned_groups"] == stats["gpu_finished_groups"] == 3 - int(3 * fraction)
    assert cache.snapshot()["decode_misses"] == len(gpu_calls)
    assert cache.scratch.leases == 0
    dispatcher.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_all_gpu_hits_reserved_before_any_miss_and_original_order_merge():
    cache, dispatcher, gpu_calls = setup(1, 0.5)
    cache.acquire((0, 2)).release()
    before = cache.snapshot()
    flat = torch.full((1, 16), 0.25, device=cache.device, dtype=torch.float16)
    selected_routes = routes(cache.device)
    torch.testing.assert_close(dispatcher(0, flat, selected_routes, "decode"), expected(flat, selected_routes),
                               atol=0, rtol=0)
    assert gpu_calls == [2, 1]
    assert dispatcher.cpu_backend.calls == [0]
    assert dispatcher.snapshot()["route_hits"] == 1
    assert dispatcher.snapshot()["route_misses"] == 2
    assert cache.snapshot()["decode_hits"] - before["decode_hits"] == 1
    assert cache.snapshot()["decode_misses"] - before["decode_misses"] == 1
    assert all(slot.leases == 0 for slot in cache.slots[0])
    dispatcher.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefill_and_multitoken_decode_bypass_cpu_without_allocating_arena():
    cache, dispatcher, calls = setup(0, 1)
    for phase in ("prefill", "decode"):
        selected = build_layer_routes(torch.tensor([[0, 1], [1, 2]]),
            torch.full((2, 2), 0.25, dtype=torch.float16, device=cache.device), 4)
        dispatcher(0, torch.ones(2, 16, dtype=torch.float16, device=cache.device), selected, phase)
    assert dispatcher.cpu_backend.calls == [] and dispatcher.buffers is None
    assert dispatcher.snapshot()["gpu_only_layers"] == 2


@pytest.mark.parametrize("kind", ["cancel", "failure"])
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cancel_or_cpu_error_drains_leases_and_next_layer_is_clean(kind):
    backend = CPUBackend(cancel_after=kind == "cancel", fail=kind == "failure")
    cache, dispatcher, _ = setup(1, 0.5, backend)
    cache.acquire((0, 2)).release()
    event = Event()
    flat = torch.ones(1, 16, dtype=torch.float16, device=cache.device)
    selected = routes(cache.device)
    with pytest.raises(InterruptedError if kind == "cancel" else ValueError):
        dispatcher(0, flat, selected, "decode", event)
    assert all(slot.leases == 0 for slot in cache.slots[0])
    assert not dispatcher._active and dispatcher.buffers.generation is None
    backend.fail = backend.cancel_after = False
    event.clear()
    torch.testing.assert_close(dispatcher(0, flat, selected, "decode", event), expected(flat, selected),
                               atol=0, rtol=0)
    dispatcher.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bounded_buffers_reject_budget_and_stale_completion():
    device = torch.device("cuda:0")
    with pytest.raises(ValueError, match="pinned"):
        HybridBuffers(device, 16, 4, 1, 1024**2)
    pool = HybridBuffers(device, 16, 4, 1024, 1024)
    pool.begin(torch.ones(1, 16, device=device, dtype=torch.float16), 7)
    with pytest.raises(RuntimeError, match="Stale"):
        pool.stage_result(torch.ones(1, 16), 0, 6)
    pool.drain()
    assert pool.snapshot()["pinned_allocated_bytes"] == 192
    assert pool.snapshot()["gpu_workspace_allocated_bytes"] == 320


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_overlap_submits_gpu_while_cpu_job_is_live():
    from threading import get_ident
    signal = Event()
    owner = get_ident()

    class WaitingCPU(CPUBackend):
        def execute(self, expert, hidden, cancel=None):
            assert get_ident() != owner
            assert signal.wait(5), "GPU owner blocked behind CPU job admission"
            return super().execute(expert, hidden, cancel)

    cache, sync, calls = setup(0, 0.5)
    cpu = WaitingCPU()
    # Use the callback belonging to the same cache, and signal before its CUDA work.
    original = sync.expert_execute

    def execute(layer, expert_id, hidden, phase, lease=None):
        signal.set()
        return original(layer, expert_id, hidden, phase, lease=lease)

    dispatcher = HybridExpertDispatcher(cache, execute, cpu, cpu_miss_fraction=0.5,
                                       max_expert_groups=4, overlap=True)
    flat = torch.ones(1, 16, device=cache.device, dtype=torch.float16)
    selected = routes(cache.device)
    torch.testing.assert_close(dispatcher(0, flat, selected, "decode"), expected(flat, selected), atol=0, rtol=0)
    assert signal.is_set() and cpu.calls == [0]
    assert dispatcher.snapshot()["active_cpu_jobs"] == 0
    assert dispatcher.snapshot()["overlap_enabled"] and not dispatcher.snapshot()["overlap_measured"]
    assert {item["kind"] for item in dispatcher.snapshot()["last_layer_host_timeline"]} == {
        "cpu_compute_host", "gpu_submission_host"}
    dispatcher.close()
    sync.close()


@pytest.mark.parametrize("fraction", [0.5, 0.75, 1.0])
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_overlap_many_layers_preserve_buffers_and_exact_merge(fraction):
    cache, sync, _ = setup(0, fraction)
    dispatcher = HybridExpertDispatcher(cache, sync.expert_execute, CPUBackend(),
                                       cpu_miss_fraction=fraction, max_expert_groups=4, overlap=True)
    selected = routes(cache.device)
    for index in range(8):
        flat = torch.full((1, 16), (index + 1) / 8, device=cache.device, dtype=torch.float16)
        torch.testing.assert_close(dispatcher(0, flat, selected, "decode"), expected(flat, selected), atol=0, rtol=0)
        assert dispatcher.snapshot()["active_cpu_jobs"] == 0
        assert dispatcher.buffers.generation is None
    assert dispatcher.snapshot()["cpu_finished_groups"] == 8 * int(3 * fraction)
    assert dispatcher.snapshot()["gpu_finished_groups"] == 8 * (3 - int(3 * fraction))
    assert dispatcher.buffers.snapshot()["pinned_allocated_bytes"] == 192
    dispatcher.close()
    sync.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_overlap_cancel_live_cpu_job_drains_before_next_layer():
    class WaitingCPU(CPUBackend):
        wait = True

        def execute(self, expert, hidden, cancel=None):
            if self.wait:
                assert cancel.wait(5)
                raise InterruptedError("Request cancelled")
            return super().execute(expert, hidden, cancel)

    cache, sync, _ = setup(1, 0.5)
    backend = WaitingCPU()
    event = Event()
    original = sync.expert_execute

    def execute(layer, expert_id, hidden, phase, lease=None):
        event.set()
        return original(layer, expert_id, hidden, phase, lease=lease)

    dispatcher = HybridExpertDispatcher(cache, execute, backend, cpu_miss_fraction=0.5,
                                       max_expert_groups=4, overlap=True)
    flat = torch.ones(1, 16, device=cache.device, dtype=torch.float16)
    selected = routes(cache.device)
    with pytest.raises(InterruptedError):
        dispatcher(0, flat, selected, "decode", event)
    assert dispatcher.snapshot()["active_cpu_jobs"] == 0
    assert all(slot.leases == 0 for slot in cache.slots[0])
    backend.wait = False
    event.clear()
    dispatcher.expert_execute = original
    torch.testing.assert_close(dispatcher(0, flat, selected, "decode", event), expected(flat, selected), atol=0, rtol=0)
    dispatcher.close()
    sync.close()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_two_slot_nonblocking_ring_does_not_reuse_live_cuda_consumers():
    device = torch.device("cuda:0")
    pool = HybridBuffers(device, 16, 4, 1024, 1024, overlap=True)
    pool.begin(torch.ones(1, 16, device=device, dtype=torch.float16), 7)
    # The output copy stream can finish H2D while compute consumers still wait.
    torch.cuda._sleep(50_000_000)
    assert pool.try_stage_result(torch.full((1, 16), 11.0), 0, 7)
    assert pool.try_stage_result(torch.full((1, 16), 22.0), 1, 7)
    assert not pool.try_stage_result(torch.full((1, 16), 33.0), 2, 7)
    pool.stage_result(torch.full((1, 16), 33.0), 2, 7)
    pool.finish_merge()
    pool.drain()
    torch.testing.assert_close(pool.arena[:3, 0].cpu(), torch.tensor([[11.] * 16, [22.] * 16, [33.] * 16], dtype=torch.float16),
                               atol=0, rtol=0)
    with pytest.raises(ValueError, match="FP16"):
        pool.generation = 8
        pool.stage_result(torch.full((1, 16), 100_000.0), 0, 8)
    pool.drain()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_rejects_wrong_gpu_dtype_and_releases_reserved_hits():
    cache, sync, _ = setup(1, 0.5)
    cache.acquire((0, 2)).release()
    dispatcher = HybridExpertDispatcher(cache, lambda layer, expert_id, hidden, phase, lease=None: hidden.float(),
                                       CPUBackend(), cpu_miss_fraction=0.5, max_expert_groups=4, overlap=True)
    with pytest.raises(ValueError, match="GPU expert output"):
        dispatcher(0, torch.ones(1, 16, device=cache.device, dtype=torch.float16), routes(cache.device), "decode")
    assert all(slot.leases == 0 for slot in cache.slots[0])
    assert dispatcher.snapshot()["active_cpu_jobs"] == 0
    dispatcher.close()
    sync.close()


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_close_still_joins_cpu_executor_when_cuda_drain_fails(shutdown_fails):
    from types import SimpleNamespace
    dispatcher = HybridExpertDispatcher(SimpleNamespace(), lambda *args: None, CPUBackend())
    calls = []

    class BrokenBuffers:
        def drain(self):
            raise RuntimeError("CUDA drain failed")

    class Executor:
        def shutdown(self, wait, cancel_futures):
            calls.append((wait, cancel_futures))
            if shutdown_fails:
                raise RuntimeError("shutdown failed")

    dispatcher.buffers, dispatcher._executor = BrokenBuffers(), Executor()
    with pytest.raises(RuntimeError, match="CUDA drain failed") as error:
        dispatcher.close()
    assert calls == [(True, True)]
    assert dispatcher._executor is None and dispatcher.buffers is None
    if shutdown_fails:
        assert "shutdown failed" in error.value.__notes__[0]
