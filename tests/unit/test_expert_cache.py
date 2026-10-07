import numpy as np
import pytest
import torch

from layerferry.backends.torch_quant import dequantize
from layerferry.memory.expert_cache import ExpertCache
from layerferry.weights.types import PackedExpert, PackedTensor

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def fixtures(n_layers=2):
    result = {}
    for layer in range(n_layers):
        for expert in range(3):
            parts = [PackedTensor(name, (16, 16), "F32",
                np.full((16, 16), layer * 10 + expert + index / 10, dtype=np.float32).view(np.uint8).reshape(-1))
                for index, name in enumerate(("gate", "up", "down"))]
            result[layer, expert] = PackedExpert(layer, expert, *parts)
    return result


def cache(experts, capacity=None, asynchronous=False):
    size = max(value.nbytes for value in experts.values())
    n_layers = max(key[0] for key in experts) + 1
    return ExpertCache(experts, torch.device("cuda:0"), capacity if capacity is not None else size * n_layers,
                       size, asynchronous)


def read(cache, key, phase="decode"):
    with cache.acquire(key, phase) as lease:
        result = dequantize(lease.projection("gate"), "F32", (16, 16), dtype=torch.float16).clone()
    return result


def test_layer_key_collision_and_lru_eviction():
    experts = fixtures()
    target = cache(experts)
    first = read(target, (0, 0))
    second = read(target, (1, 0))
    assert first.cpu()[0, 0].item() == 0
    assert second.cpu()[0, 0].item() == 10
    read(target, (0, 1))
    stats = target.snapshot()
    assert stats["resident_experts"] == 2
    assert stats["allocated_bytes"] <= stats["capacity_bytes"]
    assert target.slots[0][0].key == (0, 1)


def test_live_lease_cannot_be_evicted_and_released_lease_is_invalid():
    target = cache(fixtures(1))
    lease = target.acquire((0, 0))
    with pytest.raises(RuntimeError, match="evictable"):
        target.acquire((0, 1))
    with pytest.raises(RuntimeError, match="leased"):
        target.clear()
    lease.release()
    with pytest.raises(RuntimeError, match="released"):
        lease.projection("gate")
    assert read(target, (0, 1)).cpu()[0, 0].item() == 1


def test_zero_cache_keeps_no_persistent_experts():
    target = cache(fixtures(1), capacity=0)
    assert read(target, (0, 0)).cpu()[0, 0].item() == 0
    assert read(target, (0, 1)).cpu()[0, 0].item() == 1
    assert target.snapshot()["resident_experts"] == 0
    assert target.snapshot()["allocated_bytes"] == 0


def test_cold_prefill_preserves_decode_hot_slot():
    target = cache(fixtures(1))
    read(target, (0, 0))
    read(target, (0, 1), phase="prefill")
    read(target, (0, 0), phase="prefill")
    assert target.slots[0][0].key == (0, 0)
    assert target.snapshot()["prefill_hits"] == 1


def test_async_copy_and_reuse_match_sync_for_repeated_eviction():
    experts = fixtures()
    target = cache(experts, asynchronous=True)
    results = [(key, read(target, key)) for _ in range(4) for key in experts]
    target.collect_timings(synchronize=True)
    for key, result in results:
        expected = torch.from_numpy(experts[key].gate.data.copy().view(np.float32).reshape(16, 16)).half()
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
    assert target.snapshot()["transfer_seconds"] > 0
    assert target.snapshot()["allocated_bytes"] <= target.capacity_bytes
