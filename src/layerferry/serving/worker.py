"""Bounded FIFO dispatcher: exactly one thread owns all engine generation."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
import threading
import time
import math
from typing import Any

from .protocol import Engine


class QueueFull(Exception):
    """All waiting positions are occupied."""


class WorkerClosed(Exception):
    """The service is shutting down."""


@dataclass
class Job:
    id: str
    messages: list[dict]
    options: dict
    source: str
    loop: asyncio.AbstractEventLoop
    created: int
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=128))
    cancel: threading.Event = field(default_factory=threading.Event)
    accepted_at: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    first_token_at: float | None = None
    summary: dict[str, Any] = field(default_factory=dict)


class InferenceWorker:
    def __init__(self, engine: Engine, queue_depth: int = 4, history_size: int = 200):
        if queue_depth < 1 or history_size < 1:
            raise ValueError("Queue depth and history size must be positive")
        self.engine = engine
        self.queue_depth = queue_depth
        self._condition = threading.Condition()
        self._pending: deque[Job] = deque()
        self._active: Job | None = None
        self._history: deque[dict] = deque(maxlen=history_size)
        self._sequence = 0
        self._closed = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._condition:
            if self._closed:
                raise WorkerClosed()
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="layerferry-inference", daemon=True,
                )
                self._thread.start()

    def submit(
        self, request_id: str, messages: list[dict], options: dict,
        source: str, created: int,
    ) -> Job:
        self.start()
        with self._condition:
            if self._closed:
                raise WorkerClosed()
            if len(self._pending) >= self.queue_depth:
                raise QueueFull()
            self._sequence += 1
            job = Job(request_id, messages, dict(options), source,
                      asyncio.get_running_loop(), created)
            job.summary = {
                "sequence": self._sequence, "id": request_id, "source": source,
                "status": "queued", "created": created,
                "prompt_tokens": None, "completion_tokens": None,
                "reused_tokens": 0, "queue_seconds": None,
                "total_seconds": None, "ttft_seconds": None,
                "prefill_tokens_per_second": None, "decode_tokens_per_second": None,
                "finish_reason": None, "error": None, "cache": None,
            }
            self._history.append(job.summary)
            self._pending.append(job)
            self._condition.notify()
            return job

    def cancel(self, job: Job) -> None:
        job.cancel.set()
        with self._condition:
            if job in self._pending:
                self._pending.remove(job)
                self._finish(job, "cancelled")
                self._notify(job, {"type": "_complete"})

    def status(self) -> dict:
        with self._condition:
            return {
                "request_id": self._active.id if self._active else None,
                "queue_length": len(self._pending),
                "queue_capacity": self.queue_depth,
                "active": self._active is not None,
            }

    def recent(self, limit: int = 20, cursor: int | None = None) -> dict:
        with self._condition:
            items = [dict(row) for row in reversed(self._history)
                     if cursor is None or row["sequence"] < cursor]
        page = items[:limit]
        return {"data": page,
                "next_cursor": page[-1]["sequence"] if len(items) > limit else None}

    def latest(self) -> dict | None:
        with self._condition:
            return dict(self._history[-1]) if self._history else None

    def close(self) -> None:
        """Cancel jobs, wait for engine cleanup, then optionally unload it."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            if self._active:
                self._active.cancel.set()
            for job in self._pending:
                job.cancel.set()
                self._finish(job, "cancelled")
                self._notify(job, {"type": "_complete"})
            self._pending.clear()
            self._condition.notify_all()
        if self._thread:
            self._thread.join()
        unload = getattr(self.engine, "unload", None)
        if callable(unload):
            unload()

    def _notify(self, job: Job, event: dict) -> None:
        """Deliver terminal events without blocking a discarded consumer."""
        def put() -> None:
            while not job.events.empty() and job.cancel.is_set():
                job.events.get_nowait()
            if job.events.full():
                job.events.get_nowait()
            job.events.put_nowait(event)
        if not job.loop.is_closed():
            try:
                job.loop.call_soon_threadsafe(put)
            except RuntimeError:
                pass

    def _emit(self, job: Job, event: dict) -> bool:
        if job.cancel.is_set() or job.loop.is_closed():
            return False
        future = asyncio.run_coroutine_threadsafe(job.events.put(event), job.loop)
        while True:
            try:
                future.result(timeout=0.1)
                return True
            except FutureTimeout:
                if job.cancel.is_set() or self._closed or job.loop.is_closed():
                    future.cancel()
                    return False
            except (RuntimeError, asyncio.CancelledError):
                future.cancel()
                return False

    def _finish(self, job: Job, status: str, error: str | None = None) -> None:
        job.summary.update(status=status, error=error,
                           total_seconds=time.perf_counter() - job.accepted_at)

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if self._closed:
                    return
                job = self._pending.popleft()
                self._active = job
                job.started_at = time.perf_counter()
                job.summary.update(status="running",
                                   queue_seconds=job.started_at - job.accepted_at)
            iterator = None
            end = None
            error = None
            try:
                if job.cancel.is_set():
                    raise InterruptedError()
                iterator = iter(self.engine.generate(
                    job.messages, job.options, job.cancel, job.id, source=job.source,
                ))
                for event in iterator:
                    if job.cancel.is_set():
                        break
                    if not isinstance(event, dict) or event.get("type") not in ("token", "end"):
                        raise ValueError("Engine returned an invalid generation event")
                    if end is not None:
                        raise ValueError("Engine returned events after completion")
                    if event["type"] == "token":
                        if not isinstance(event.get("content"), str):
                            raise ValueError("Engine token content must be text")
                        if job.first_token_at is None:
                            job.first_token_at = time.perf_counter()
                            with self._condition:
                                job.summary["ttft_seconds"] = job.first_token_at - job.started_at
                        if not self._emit(job, event):
                            break
                    else:
                        for key in ("prompt_tokens", "completion_tokens"):
                            if type(event.get(key)) is not int or event[key] < 0:
                                raise ValueError("Engine must return exact nonnegative token counts")
                        if event.get("finish_reason") not in ("stop", "length"):
                            raise ValueError("Engine returned an unsupported finish reason")
                        end = event
                if not job.cancel.is_set() and end is None:
                    raise RuntimeError("Engine ended without a completion event")
            except InterruptedError:
                if not job.cancel.is_set():
                    error = "Generation interrupted unexpectedly"
            except Exception as exc:
                # Runtime logs can retain the exception; response summaries do not retain prompts.
                import logging
                logging.getLogger(__name__).exception("Generation failed: %s", job.id)
                error = "Generation failed" if not isinstance(exc, ValueError) else "Invalid engine response"
            finally:
                try:
                    close = getattr(iterator, "close", None)
                    if close:
                        close()
                except Exception:
                    error = "Generation cleanup failed"
                with self._condition:
                    if job.cancel.is_set():
                        self._finish(job, "cancelled")
                    elif error:
                        self._finish(job, "error", error)
                    else:
                        assert end is not None
                        job.summary.update(
                            prompt_tokens=end["prompt_tokens"],
                            completion_tokens=end["completion_tokens"],
                            finish_reason=end["finish_reason"],
                        )
                        timings = end.get("timings") or {}
                        for key in ("prefill_tokens_per_second", "decode_tokens_per_second"):
                            value = timings.get(key, end.get(key))
                            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                                job.summary[key] = value
                        if isinstance(end.get("cache"), dict):
                            cache = {}
                            for key in ("prefill_hits", "prefill_misses", "decode_hits", "decode_misses",
                                        "h2d_bytes", "transfer_seconds", "dequant_seconds"):
                                value = end["cache"].get(key)
                                cache[key] = value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None
                            for phase in ("prefill", "decode"):
                                hits, misses = cache[f"{phase}_hits"], cache[f"{phase}_misses"]
                                denominator = hits + misses if hits is not None and misses is not None else None
                                cache[f"{phase}_requests"] = denominator
                                cache[f"{phase}_hit_rate"] = hits / denominator if denominator else None
                            job.summary["cache"] = cache
                        if isinstance(end.get("hybrid"), dict):
                            job.summary["hybrid"] = hybrid_summary(end["hybrid"])
                        if job.summary["decode_tokens_per_second"] is None and job.first_token_at:
                            decode_seconds = time.perf_counter() - job.first_token_at
                            if end["completion_tokens"] > 1 and decode_seconds > 0:
                                job.summary["decode_tokens_per_second"] = (end["completion_tokens"] - 1) / decode_seconds
                        self._finish(job, "completed")
                    self._active = None
                # The idle worker must not retain the last request's input text.
                job.messages = []
                job.options = {}
                if not job.cancel.is_set():
                    self._emit(job, {"type": "error", "message": error} if error else end)
                    self._emit(job, {"type": "_complete"})
                else:
                    self._notify(job, {"type": "_complete"})


def hybrid_summary(values: dict) -> dict:
    """Keep bounded, finite request counters; never store backend dumps or text."""
    def numeric(source, keys):
        result = {}
        for key in keys:
            value = source.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                result[key] = value
        return result
    result = numeric(values, ("hybrid_layers", "gpu_only_layers", "bypass_layers", "route_hits", "route_misses",
        "cpu_assigned_groups", "gpu_assigned_groups", "cpu_finished_groups", "gpu_finished_groups",
        "cpu_submitted_groups", "gpu_submitted_groups", "cpu_kernel_seconds", "layer_wall_seconds",
        "cancelled_layers", "failed_layers", "cpu_workspace_peak_bytes", "pinned_allocated_bytes"))
    if values.get("mode") in ("gpu_only", "hybrid"):
        result["mode"] = values["mode"]
    fraction = values.get("cpu_miss_fraction")
    if isinstance(fraction, (int, float)) and not isinstance(fraction, bool) and math.isfinite(fraction) and 0 <= fraction <= 1:
        result["cpu_miss_fraction"] = fraction
    for key in ("overlap_enabled", "overlap_measured"):
        if type(values.get(key)) is bool:
            result[key] = values[key]
    if isinstance(values.get("buffers"), dict):
        result["buffers"] = numeric(values["buffers"], ("activation_d2h_bytes", "result_h2d_bytes",
            "activation_d2h_seconds", "result_h2d_seconds", "input_wait_seconds", "buffer_wait_seconds"))
    return result
