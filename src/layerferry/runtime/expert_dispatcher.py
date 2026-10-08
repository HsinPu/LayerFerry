"""Layer expert execution; the default keeps the original serial GPU algebra."""
from __future__ import annotations

from typing import Callable
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, CancelledError

import torch

from layerferry.runtime.expert_merge import merge_expert_output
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
        if type(overlap) is not bool:
            raise ValueError("overlap must be a boolean")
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
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layerferry-cpu") if overlap and mode == "hybrid" else None
        self._future = self._pending_result = None
        self._last_layer_timeline = []
        self.stats = {"hybrid_layers": 0, "gpu_only_layers": 0, "bypass_layers": 0,
                      "route_hits": 0, "route_misses": 0,
                      "cpu_assigned_groups": 0, "gpu_assigned_groups": 0,
                      "cpu_finished_groups": 0, "gpu_finished_groups": 0,
                      "cpu_submitted_groups": 0, "gpu_submitted_groups": 0,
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
        gpu_events = []
        self._last_layer_timeline = []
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
                    self.pinned_pool_bytes, self.gpu_workspace_limit_bytes, self.ring_slots, self.overlap)
            index_by_id = {route.expert_id: index for index, route in enumerate(routes.groups)}
            cpu_input = self.buffers.begin(flat, generation) if plan.cpu_groups else None
            # Hits are consumed and released before any miss can evict them.
            gpu_order = tuple(item for item in plan.gpu_groups if item.cache_hit) + tuple(
                item for item in plan.gpu_groups if not item.cache_hit)
            if self.overlap:
                self._execute_overlap(layer, flat, plan, cpu_input, index_by_id, gpu_order,
                                      reservations, gpu_events, phase, cancel)
            else:
                for assignment in plan.cpu_groups:
                    self._check_cancel(cancel)
                    self.stats["cpu_submitted_groups"] += 1
                    result, elapsed, cpu_start, cpu_end = self._run_cpu(layer, assignment, cpu_input, cancel)
                    self.stats["cpu_kernel_seconds"] += elapsed
                    self._check_cancel(cancel)
                    self.buffers.stage_result(result, index_by_id[assignment.route.expert_id], generation)
                    self.stats["cpu_finished_groups"] += 1
                    self._last_layer_timeline.append({"kind": "cpu_compute_host", "expert_id": assignment.route.expert_id,
                                                      "start": cpu_start, "end": cpu_end})
                for assignment in gpu_order:
                    self._check_cancel(cancel)
                    self._execute_gpu(layer, assignment, flat, index_by_id, reservations, gpu_events, phase)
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
                self._drain_future()
                for lease in reservations.values():
                    lease.release()
                if self.buffers is not None:
                    # Also protect queued GPU arena writes when cancellation precedes merge.
                    self.buffers.finish_merge()
                    self.buffers.drain()
                self.stats["gpu_finished_groups"] += sum(end.query() for _, end in gpu_events)
            finally:
                self.stats["layer_wall_seconds"] += time.perf_counter() - started
                self._active = False

    @staticmethod
    def _check_cancel(cancel) -> None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Request cancelled")

    def _run_cpu(self, layer, assignment, cpu_input, cancel):
        # This worker has no CUDA, cache, LRU, KV, or result-arena operations.
        started = time.perf_counter()
        result = self.cpu_backend.execute(self.cache.experts[layer, assignment.route.expert_id],
                                          cpu_input, cancel=cancel)
        ended = time.perf_counter()
        return result, ended - started, started, ended

    def _execute_gpu(self, layer, assignment, flat, index_by_id, reservations, gpu_events, phase):
        key = (layer, assignment.route.expert_id)
        lease = reservations.pop(key, None)
        if lease is None:
            lease = self.cache.acquire(key, phase)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        try:
            begin.record()
            result = self.expert_execute(layer, assignment.route.expert_id, flat, phase, lease=lease)
            if result.shape != flat.shape or result.dtype != flat.dtype or result.device != flat.device:
                raise ValueError("GPU expert output must match model hidden states")
            self.buffers.arena[index_by_id[assignment.route.expert_id]].copy_(result)
            end.record()
            gpu_events.append((begin, end))
            self.stats["gpu_submitted_groups"] += 1
            self._last_layer_timeline.append({"kind": "gpu_submission_host", "expert_id": assignment.route.expert_id,
                                              "start": started, "end": time.perf_counter()})
        finally:
            lease.release()

    def _execute_overlap(self, layer, flat, plan, cpu_input, index_by_id, gpu_order,
                         reservations, gpu_events, phase, cancel):
        pending = deque(plan.cpu_groups)
        active_assignment = None

        def pump(block=False):
            nonlocal active_assignment
            self._check_cancel(cancel)
            if self._future is not None:
                if not block and not self._future.done():
                    return
                if self._pending_result is None:
                    self._pending_result = self._future.result()
                    result, elapsed, cpu_start, cpu_end = self._pending_result
                    self.stats["cpu_kernel_seconds"] += elapsed
                    self._last_layer_timeline.append({"kind": "cpu_compute_host", "expert_id": active_assignment.route.expert_id,
                                                      "start": cpu_start, "end": cpu_end})
                self._check_cancel(cancel)
                result = self._pending_result[0]
                staged = self.buffers.try_stage_result(result, index_by_id[active_assignment.route.expert_id], plan.generation)
                if not staged and not block:
                    return
                if not staged:
                    self.buffers.stage_result(result, index_by_id[active_assignment.route.expert_id], plan.generation)
                self.stats["cpu_finished_groups"] += 1
                self._future = self._pending_result = None
                active_assignment = None
            if pending:
                self._check_cancel(cancel)
                active_assignment = pending.popleft()
                self._future = self._executor.submit(self._run_cpu, layer, active_assignment, cpu_input, cancel)
                self.stats["cpu_submitted_groups"] += 1

        pump()
        for assignment in gpu_order:
            self._check_cancel(cancel)
            pump()
            self._execute_gpu(layer, assignment, flat, index_by_id, reservations, gpu_events, phase)
            pump()
        while pending or self._future is not None:
            pump(block=True)

    def _drain_future(self) -> None:
        if self._future is not None:
            self._future.cancel()
            try:
                self._future.result()
            except (Exception, CancelledError):
                # The active layer reports its original failure; a CPU job cannot outlive it.
                pass
            self._future = self._pending_result = None

    def drain(self) -> None:
        if self._active:
            raise RuntimeError("Cannot drain a dispatcher from outside the active layer owner")
        self._drain_future()
        if self.buffers is not None:
            self.buffers.drain()

    def close(self) -> None:
        drain_error = None
        try:
            self.drain()
        except BaseException as error:
            drain_error = error
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
        except BaseException as error:
            if drain_error is None:
                raise
            drain_error.add_note(f"CPU executor cleanup also failed: {error}")
        finally:
            self._executor = None
            self.buffers = None
        if drain_error is not None:
            raise drain_error

    def snapshot(self) -> dict:
        future, buffers, backend = self._future, self.buffers, self.cpu_backend
        return {**self.stats, "mode": self.mode, "cpu_miss_fraction": self.cpu_miss_fraction,
                "overlap_enabled": self.overlap, "max_inflight_jobs": 1,
                "active_cpu_jobs": int(future is not None and not future.done()),
                "last_layer_host_timeline": list(self._last_layer_timeline),
                "overlap_measured": False, "overlap_evidence": "Device trace required; host submission spans are not kernel timestamps",
                "cpu_backend": backend.about() if backend else None,
                "cpu_workspace_peak_bytes": getattr(backend, "peak_workspace_bytes", 0),
                "buffers": buffers.snapshot() if buffers else None}
