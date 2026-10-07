"""Bounded single-token hybrid transfers and an event-protected result arena."""
from __future__ import annotations

from dataclasses import dataclass
import time

import torch


@dataclass
class OutputSlot:
    host: torch.Tensor
    device: torch.Tensor
    copy_done: object = None
    consume_done: object = None


class HybridBuffers:
    """One shared CPU input and two owned output slots; only the owner uses CUDA."""
    def __init__(self, device: torch.device, hidden_size: int, max_expert_groups: int,
                 pinned_pool_bytes: int, gpu_workspace_limit_bytes: int,
                 ring_slots: int = 2, overlap: bool = False):
        if hidden_size < 1 or max_expert_groups < 1 or ring_slots != 2:
            raise ValueError("Hybrid buffers need a positive shape and exactly two ring slots")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Hybrid buffers require a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device, self.hidden_size = device, hidden_size
        self.group_capacity = max_expert_groups
        self.pinned_bytes = (1 + ring_slots) * hidden_size * 4
        self.gpu_bytes = (1 + ring_slots) * hidden_size * 4 + max_expert_groups * hidden_size * 2
        if self.pinned_bytes > pinned_pool_bytes:
            raise ValueError("Hybrid pinned pool budget is too small")
        if self.gpu_bytes > gpu_workspace_limit_bytes:
            raise ValueError("Hybrid GPU workspace budget is too small")
        self.host_input = torch.empty((1, hidden_size), dtype=torch.float32, pin_memory=True)
        self.device_input = torch.empty((1, hidden_size), dtype=torch.float32, device=device)
        self.arena = torch.empty((max_expert_groups, 1, hidden_size), dtype=torch.float16, device=device)
        self.output_slots = [OutputSlot(torch.empty((1, hidden_size), dtype=torch.float32, pin_memory=True),
                                       torch.empty((1, hidden_size), dtype=torch.float32, device=device))
                             for _ in range(ring_slots)]
        self.copy_stream = torch.cuda.Stream(device=device) if overlap else None
        if self.copy_stream is not None:
            self.copy_stream.wait_stream(torch.cuda.current_stream(device))
        self.input_ready = self.merge_done = None
        self.generation = None
        self.stats = {"activation_d2h_bytes": 0, "result_h2d_bytes": 0,
                      "activation_d2h_seconds": 0.0, "result_h2d_seconds": 0.0,
                      "input_wait_seconds": 0.0, "buffer_wait_seconds": 0.0}
        self._timings = []

    def begin(self, flat: torch.Tensor, generation: int) -> torch.Tensor:
        if flat.shape != self.host_input.shape or flat.dtype != torch.float16 or flat.device != self.device:
            raise ValueError("Hybrid buffers support only one FP16 CUDA token")
        current = torch.cuda.current_stream(self.device)
        if self.merge_done is not None:
            current.wait_event(self.merge_done)
        self.device_input.copy_(flat)
        stream = self.copy_stream or current
        if self.copy_stream is not None:
            stream.wait_stream(current)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            begin.record(stream)
            self.host_input.copy_(self.device_input, non_blocking=True)
            end.record(stream)
        self.input_ready, self.generation = end, generation
        self._timings.append((begin, end, "activation_d2h_seconds"))
        self.stats["activation_d2h_bytes"] += self.host_input.numel() * 4
        started = time.perf_counter()
        end.synchronize()
        self.stats["input_wait_seconds"] += time.perf_counter() - started
        return self.host_input

    def _validate_result(self, result: torch.Tensor, index: int, generation: int) -> None:
        if generation != self.generation:
            raise RuntimeError("Stale hybrid completion generation")
        if result.device.type != "cpu" or result.dtype != torch.float32 or result.shape != self.host_input.shape:
            raise ValueError("CPU expert output must be contiguous CPU FP32 with the input shape")
        if not result.is_contiguous() or not torch.isfinite(result).all().item():
            raise ValueError("CPU expert output must be contiguous and finite")
        if (result.abs() > torch.finfo(torch.float16).max).any().item():
            raise ValueError("CPU expert output exceeds finite FP16 join range")
        if not 0 <= index < self.group_capacity:
            raise ValueError("Hybrid result exceeds bounded arena")

    def try_stage_result(self, result: torch.Tensor, index: int, generation: int) -> bool:
        """Nonblocking ring admission, so the owner can keep submitting GPU work."""
        self._validate_result(result, index, generation)
        slot = next((item for item in self.output_slots
                     if item.consume_done is None or item.consume_done.query()), None)
        if slot is None:
            return False
        slot.host.copy_(result)
        current = torch.cuda.current_stream(self.device)
        stream = self.copy_stream or current
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            if slot.consume_done is not None:
                stream.wait_event(slot.consume_done)
            begin.record(stream)
            slot.device.copy_(slot.host, non_blocking=True)
            end.record(stream)
        slot.copy_done = end
        current.wait_event(end)
        self.arena[index].copy_(slot.device)
        consumed = torch.cuda.Event()
        consumed.record(current)
        slot.consume_done = consumed
        self.stats["result_h2d_bytes"] += result.numel() * 4
        self._timings.append((begin, end, "result_h2d_seconds"))
        return True

    def stage_result(self, result: torch.Tensor, index: int, generation: int) -> None:
        while not self.try_stage_result(result, index, generation):
            self.wait_for_slot()

    def wait_for_slot(self) -> None:
        started = time.perf_counter()
        for slot in self.output_slots:
            if slot.consume_done is not None:
                slot.consume_done.synchronize()
                break
        self.stats["buffer_wait_seconds"] += time.perf_counter() - started

    def finish_merge(self) -> None:
        self.merge_done = torch.cuda.Event()
        self.merge_done.record()

    def drain(self) -> None:
        # Successful synchronization is required before recycling any owned buffer.
        if self.input_ready is not None:
            self.input_ready.synchronize()
        for slot in self.output_slots:
            if slot.copy_done is not None:
                slot.copy_done.synchronize()
            if slot.consume_done is not None:
                slot.consume_done.synchronize()
        if self.merge_done is not None:
            self.merge_done.synchronize()
        self.collect_timings()
        self.generation = None

    def collect_timings(self) -> None:
        pending = []
        for begin, end, name in self._timings:
            if end.query():
                self.stats[name] += begin.elapsed_time(end) / 1000
            else:
                pending.append((begin, end, name))
        self._timings = pending

    def snapshot(self) -> dict:
        return {**self.stats, "pinned_allocated_bytes": self.pinned_bytes,
                "gpu_workspace_allocated_bytes": self.gpu_bytes,
                "ring_slots": len(self.output_slots)}
