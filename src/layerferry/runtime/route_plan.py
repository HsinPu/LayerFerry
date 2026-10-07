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


@dataclass(frozen=True)
class RouteAssignment:
    route: ExpertRoute
    placement: str
    cache_hit: bool


@dataclass(frozen=True)
class RoutePlan:
    assignments: tuple[RouteAssignment, ...]
    generation: int

    @property
    def cpu_groups(self) -> tuple[RouteAssignment, ...]:
        return tuple(item for item in self.assignments if item.placement == "cpu")

    @property
    def gpu_groups(self) -> tuple[RouteAssignment, ...]:
        return tuple(item for item in self.assignments if item.placement == "gpu")


def plan_fixed_routes(routes: LayerRoutes, resident_ids: frozenset[int],
                      cpu_miss_fraction: float, generation: int) -> RoutePlan:
    """A fixed proportion applies to cold expert groups, never to GPU hits."""
    import math
    if not math.isfinite(cpu_miss_fraction) or not 0 <= cpu_miss_fraction <= 1:
        raise ValueError("CPU miss fraction must be finite and between zero and one")
    misses = tuple(route for route in routes.groups if route.expert_id not in resident_ids)
    cpu_count = math.floor(len(misses) * cpu_miss_fraction)
    cpu_ids = frozenset(route.expert_id for route in misses[:cpu_count])
    return RoutePlan(tuple(RouteAssignment(route, "cpu" if route.expert_id in cpu_ids else "gpu",
                                           route.expert_id in resident_ids)
                           for route in routes.groups), generation)
