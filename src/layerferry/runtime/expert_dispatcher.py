"""Layer expert execution; the default keeps the original serial GPU algebra."""
from __future__ import annotations

from typing import Callable
import math
import time

import torch

from layerferry.models.olmoe import merge_expert_output
from layerferry.runtime.route_plan import LayerRoutes, plan_fixed_routes
from layerferry.memory.hybrid_buffers import HybridBuffers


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


class HybridExpertDispatcher(GPUOnlyDispatcher):
    """Decode-only CPU misses plus one serial GPU compute lane.

    The model remains the sole owner of routing and merge algebra. Cache leases,
    CUDA buffers and all GPU submissions belong to this inference owner thread.
    """
    def __init__(self, cache, gpu_execute: Callable, cpu_backend, *, mode: str = "hybrid",
                 cpu_miss_fraction: float = 0.5, pinned_pool_bytes: int = 16 * 1024**2,
                 gpu_workspace_limit_bytes: int = 64 * 1024**2,
                 max_inflight_jobs: int = 1, ring_slots: int = 2,
                 max_expert_groups: int = 8, overlap: bool = False):
        super().__init__(gpu_execute)
        if mode not in {"gpu_only", "hybrid"}:
            raise ValueError("Unknown expert execution mode")
        if not math.isfinite(cpu_miss_fraction) or not 0 <= cpu_miss_fraction <= 1:
            raise ValueError("CPU miss fraction must be finite and between zero and one")
        if max_inflight_jobs != 1 or ring_slots != 2:
            raise ValueError("First hybrid backend supports one CPU job and two ring slots")
        if overlap:
            raise ValueError("Event overlap is not enabled in the synchronous hybrid slice")
        if mode == "hybrid" and cpu_backend is None:
            raise ValueError("Hybrid execution requires an explicit CPU backend")
        if pinned_pool_bytes < 1 or gpu_workspace_limit_bytes < 1 or max_expert_groups < 1:
            raise ValueError("Hybrid memory budgets and expert capacity must be positive")
        self.cache, self.cpu_backend, self.mode = cache, cpu_backend, mode
        self.cpu_miss_fraction, self.overlap = cpu_miss_fraction, overlap
        self.pinned_pool_bytes, self.gpu_workspace_limit_bytes = pinned_pool_bytes, gpu_workspace_limit_bytes
        self.max_expert_groups, self.ring_slots = max_expert_groups, ring_slots
        self.buffers = None
        self.generation = 0
        self._active = False
        self.stats = {"hybrid_layers": 0, "gpu_only_layers": 0, "bypass_layers": 0,
                      "route_hits": 0, "route_misses": 0,
                      "cpu_assigned_groups": 0, "gpu_assigned_groups": 0,
                      "cpu_finished_groups": 0, "gpu_finished_groups": 0,
                      "cpu_kernel_seconds": 0.0, "layer_wall_seconds": 0.0,
                      "cancelled_layers": 0, "failed_layers": 0}

    def execute_layer(self, layer: int, flat: torch.Tensor, routes: LayerRoutes,
                      phase: str, cancel=None) -> torch.Tensor:
        if self._active:
            raise RuntimeError("Hybrid dispatcher supports only one active layer")
        if (self.mode == "gpu_only" or phase != "decode" or self.cpu_miss_fraction == 0
                or flat.shape[0] != 1 or flat.dtype != torch.float16
                or len(routes.groups) > self.max_expert_groups
                or any(route.rows != 1 for route in routes.groups)):
            self.stats["gpu_only_layers"] += 1
            if self.mode == "hybrid" and phase == "decode":
                self.stats["bypass_layers"] += 1
            return super().execute_layer(layer, flat, routes, phase, cancel)
        self._active = True
        self.generation += 1
        generation = self.generation
        started = time.perf_counter()
        reservations = {}
        try:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Request cancelled")
            keys = tuple((layer, route.expert_id) for route in routes.groups)
            hits, reservations = self.cache.snapshot_and_reserve_hits(keys, phase)
            plan = plan_fixed_routes(routes, frozenset(key[1] for key in hits),
                                     self.cpu_miss_fraction, generation)
            self.stats["hybrid_layers"] += 1
            self.stats["route_hits"] += len(hits)
            self.stats["route_misses"] += len(keys) - len(hits)
            self.stats["cpu_assigned_groups"] += len(plan.cpu_groups)
            self.stats["gpu_assigned_groups"] += len(plan.gpu_groups)
            if self.buffers is None:
                self.buffers = HybridBuffers(self.cache.device, flat.shape[1], self.max_expert_groups,
                    self.pinned_pool_bytes, self.gpu_workspace_limit_bytes, self.ring_slots)
            index_by_id = {route.expert_id: index for index, route in enumerate(routes.groups)}
            if plan.cpu_groups:
                cpu_input = self.buffers.begin(flat, generation)
                for assignment in plan.cpu_groups:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Request cancelled")
                    cpu_started = time.perf_counter()
                    result = self.cpu_backend.execute(self.cache.experts[layer, assignment.route.expert_id],
                                                      cpu_input, cancel=cancel)
                    self.stats["cpu_kernel_seconds"] += time.perf_counter() - cpu_started
                    self.buffers.stage_result(result, index_by_id[assignment.route.expert_id], generation)
                    self.stats["cpu_finished_groups"] += 1
            # Hits are consumed and released before any miss can evict them.
            gpu_order = tuple(item for item in plan.gpu_groups if item.cache_hit) + tuple(
                item for item in plan.gpu_groups if not item.cache_hit)
            for assignment in gpu_order:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Request cancelled")
                key = (layer, assignment.route.expert_id)
                lease = reservations.pop(key, None)
                if lease is None:
                    lease = self.cache.acquire(key, phase)
                try:
                    result = self.expert_execute(layer, assignment.route.expert_id, flat, phase, lease=lease)
                    self.buffers.arena[index_by_id[assignment.route.expert_id]].copy_(result)
                    self.stats["gpu_finished_groups"] += 1
                finally:
                    lease.release()
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Request cancelled")
            output = torch.zeros_like(flat)
            for index, route in enumerate(routes.groups):
                merge_expert_output(output, route, routes.routing_weights, self.buffers.arena[index])
            self.buffers.finish_merge()
            return output
        except InterruptedError:
            self.stats["cancelled_layers"] += 1
            raise
        except Exception:
            self.stats["failed_layers"] += 1
            raise
        finally:
            try:
                for lease in reservations.values():
                    lease.release()
                if self.buffers is not None:
                    # Also protect queued GPU arena writes when cancellation precedes merge.
                    self.buffers.finish_merge()
                    self.buffers.drain()
            finally:
                self.stats["layer_wall_seconds"] += time.perf_counter() - started
                self._active = False

    def drain(self) -> None:
        if self._active:
            raise RuntimeError("Cannot drain a dispatcher from outside the active layer owner")
        if self.buffers is not None:
            self.buffers.drain()

    def close(self) -> None:
        self.drain()
        self.buffers = None

    def snapshot(self) -> dict:
        return {**self.stats, "mode": self.mode, "cpu_miss_fraction": self.cpu_miss_fraction,
                "overlap_enabled": self.overlap, "max_inflight_jobs": 1,
                "active_cpu_jobs": 0, "cpu_backend": self.cpu_backend.about() if self.cpu_backend else None,
                "cpu_workspace_peak_bytes": getattr(self.cpu_backend, "peak_workspace_bytes", 0),
                "buffers": self.buffers.snapshot() if self.buffers else None}
