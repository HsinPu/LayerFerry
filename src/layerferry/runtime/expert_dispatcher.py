"""Layer expert execution; the default keeps the original serial GPU algebra."""
from __future__ import annotations

from typing import Callable

import torch

from layerferry.models.olmoe import merge_expert_output
from layerferry.runtime.route_plan import LayerRoutes


class GPUOnlyDispatcher:
    def __init__(self, expert_execute: Callable):
        self.expert_execute = expert_execute

    def __call__(self, layer: int, flat: torch.Tensor, routes: LayerRoutes,
                 phase: str, cancel=None) -> torch.Tensor:
        return self.execute_layer(layer, flat, routes, phase, cancel)

    def execute_layer(self, layer: int, flat: torch.Tensor, routes: LayerRoutes,
                      phase: str, cancel=None) -> torch.Tensor:
        output = torch.zeros_like(flat)
        for route in routes.groups:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Request cancelled")
            token_indices, _ = route.indices(flat.device)
            result = self.expert_execute(layer, route.expert_id,
                                         flat.index_select(0, token_indices), phase)
            merge_expert_output(output, route, routes.routing_weights, result)
        return output
