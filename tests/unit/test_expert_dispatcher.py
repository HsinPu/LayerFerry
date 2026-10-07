from threading import Event

import pytest
import torch

from layerferry.models.olmoe import KVState
from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher
from layerferry.runtime.route_plan import build_layer_routes
from test_olmoe_reference import create_reference


def test_routes_freeze_complete_original_topk_without_renormalization():
    selected = torch.tensor([[3, 0], [0, 2], [2, 3]])
    weights = torch.tensor([[0.2, 0.1], [0.5, 0.2], [0.1, 0.4]])
    routes = build_layer_routes(selected, weights, 4)
    assert [route.expert_id for route in routes.groups] == [0, 2, 3]
    assert sum(route.rows for route in routes.groups) == selected.numel()
    assert routes.routing_weights is weights
    assert routes.groups[0].token_indices == (0, 1)
    assert routes.groups[0].topk_indices == (1, 0)


def test_layer_seam_is_bitwise_equal_to_legacy_full_and_cached_logits():
    _, legacy = create_reference()
    _, batched = create_reference()
    calls = []
    dispatcher = GPUOnlyDispatcher(batched.expert_execute)

    def execute_layer(layer, flat, routes, phase, cancel=None):
        calls.append((layer, phase, flat.shape[0]))
        return dispatcher(layer, flat, routes, phase, cancel)

    batched.expert_layer_execute = execute_layer
    for chunks in (([2, 5, 7, 11],), ([2, 5], [7], [11])):
        old_kv, new_kv = KVState.empty(2), KVState.empty(2)
        for index, chunk in enumerate(chunks):
            phase = "prefill" if index == 0 else "decode"
            old = legacy.forward(chunk, old_kv, phase)
            new = batched.forward(chunk, new_kv, phase)
            torch.testing.assert_close(new, old, atol=0, rtol=0)
        assert old_kv.length == new_kv.length == 4
    assert (0, "decode", 1) in calls


def test_gpu_only_dispatcher_merges_once_in_expert_order():
    selected = torch.tensor([[2, 0], [1, 2]])
    weights = torch.tensor([[0.3, 0.2], [0.4, 0.1]])
    routes = build_layer_routes(selected, weights, 3)
    flat = torch.ones(2, 4)
    calls = []

    def execute(layer, expert_id, hidden, phase):
        calls.append(expert_id)
        return hidden * (expert_id + 1)

    result = GPUOnlyDispatcher(execute)(0, flat, routes, "prefill")
    torch.testing.assert_close(result, torch.tensor([[1.1] * 4, [1.1] * 4]))
    assert calls == [0, 1, 2]


def test_cancel_stops_between_experts_without_partial_layer_result():
    event = Event()
    routes = build_layer_routes(torch.tensor([[0, 1]]), torch.tensor([[0.4, 0.3]]), 2)
    calls = []

    def execute(layer, expert_id, hidden, phase):
        calls.append(expert_id)
        event.set()
        return hidden

    with pytest.raises(InterruptedError, match="cancelled"):
        GPUOnlyDispatcher(execute)(0, torch.ones(1, 4), routes, "decode", event)
    assert calls == [0]


def test_invalid_layer_callback_shape_is_rejected():
    _, model = create_reference()
    model.expert_layer_execute = lambda layer, flat, routes, phase, cancel: flat[:0]
    with pytest.raises(ValueError, match="layer output"):
        model.forward([2], KVState.empty(2), "prefill")
