"""Immutable route descriptions; placement never changes model routing weights."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ExpertRoute:
    expert_id: int
    token_indices: tuple[int, ...]
    topk_indices: tuple[int, ...]

    @property
    def rows(self) -> int:
        return len(self.token_indices)

    def indices(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(self.token_indices, dtype=torch.long, device=device),
                torch.tensor(self.topk_indices, dtype=torch.long, device=device))


@dataclass(frozen=True)
class LayerRoutes:
    groups: tuple[ExpertRoute, ...]
    routing_weights: torch.Tensor
    token_count: int


def build_layer_routes(selected_cpu: torch.Tensor, routing_weights: torch.Tensor,
                       n_experts: int) -> LayerRoutes:
    """Freeze grouping metadata in ascending expert order, without renormalizing."""
    if selected_cpu.device.type != "cpu" or selected_cpu.ndim != 2:
        raise ValueError("Selected experts must be a rank-two CPU tensor")
    if routing_weights.shape != selected_cpu.shape:
        raise ValueError("Routing weights and selected experts must have equal shapes")
    if n_experts < 1 or ((selected_cpu < 0) | (selected_cpu >= n_experts)).any().item():
        raise ValueError("Selected expert is outside the model expert range")
    groups = []
    for expert_id in range(n_experts):
        locations = (selected_cpu == expert_id).nonzero(as_tuple=False)
        if locations.numel():
            groups.append(ExpertRoute(expert_id, tuple(locations[:, 0].tolist()),
                                      tuple(locations[:, 1].tolist())))
    return LayerRoutes(tuple(groups), routing_weights, selected_cpu.shape[0])
