"""Single-request GGUF inference, bounded experts and per-request KV state."""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from contextlib import nullcontext
import gc
import json
import logging
import math
from pathlib import Path
from threading import Event, Lock
import time
from typing import Iterator

import torch
import psutil
import torch.nn.functional as F
from transformers import AutoTokenizer

from layerferry import __version__
from layerferry.backends.torch_quant import dequantize
from layerferry.config import EngineConfig
from layerferry.memory.expert_cache import ExpertCache
from layerferry.memory.planner import check_host_ram, plan_cpu_memory, plan_memory
from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher, HybridExpertDispatcher
from layerferry.models.olmoe import KVState, OlmoeModel
from layerferry.runtime.cpu_topology import cpu_topology
from layerferry.runtime.sampling import TextEmitter, sample_token
from layerferry.runtime.context import ContextLengthExceeded
from layerferry.weights.store import GGUFModelStore
from layerferry.weights import validate_tokenizer_sidecar

LOGGER = logging.getLogger(__name__)


class Engine:
    def __init__(self, config: EngineConfig):
        config.validate()
        self.config, self.model_id = config, config.model.id
        self.ready = False
        self.store = self.model = self.cache = self.tokenizer = None
        self.cpu_backend = self.dispatcher = None
        self.device = torch.device(config.runtime.device)
        self.workspace: dict[str, torch.Tensor] = {}
        self._lock, self._generation_lock = Lock(), Lock()
        self._state, self._request_id, self._error = "Unloaded", None, None
        self._context_used, self._kv_bytes = 0, 0
        self._latest_request = None
        self.memory_plan: dict = {}
        self.runtime_cpu_plan: dict = {}
        self._effective_execution = None
        self.cpu_topology = cpu_topology()

    def load(self) -> None:
        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError("Cannot load while inference or reconfiguration is active")
        try:
            if self.ready:
                return
            self.ready = False
            if self._state == "Error":
                errors = self._release_runtime()
                if errors:
                    raise errors[0]
            self._load_impl()
            self._error = None
        except Exception as error:
            self.ready, self._state, self._error = False, "Error", str(error)
            cleanup_errors = self._release_runtime()
            for cleanup_error in cleanup_errors:
                error.add_note("Runtime cleanup: " + str(cleanup_error))
            raise
        finally:
            self._generation_lock.release()

    def _load_impl(self) -> None:
        if self.ready:
            return
        self._state = "Loading"
        started = time.perf_counter()
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; install the pinned CUDA Torch environment")
            torch.cuda.set_device(self.device)
            torch.set_num_threads(self.config.runtime.cpu_threads)
            model_path = self.config.resolve(self.config.model.local_path)
            cpu_extra = ((self.config.cpu_backend.scratch_mib + self.config.hybrid_buffers.pinned_mib + 1) * 1024**2
                         if self.config.expert_execution.mode == "hybrid" else 0)
            host_plan = check_host_ram(model_path.stat().st_size, psutil.virtual_memory().available, cpu_extra)
            LOGGER.info("Reading and verifying GGUF")
            self.store = GGUFModelStore(model_path,
                prepared_dir=self.config.resolve(self.config.model.prepared_dir),
                expected_sha256=self.config.model.expected_sha256)
            manifest = self.store.manifest
            if self.config.runtime.max_context > manifest.n_ctx:
                raise ValueError("Configured context exceeds the actual model native context")
            tokenizer_dir = self.config.resolve(self.config.model.tokenizer_path)
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True,
                                                           trust_remote_code=False)
            self.tokenizer_validation = validate_tokenizer_sidecar(self.store, self.tokenizer, tokenizer_dir)
            original_config = json.loads((tokenizer_dir / "config.json").read_text(encoding="utf-8"))
            for key, expected in (("hidden_size", manifest.n_embd), ("num_hidden_layers", manifest.n_layers),
                                  ("num_attention_heads", manifest.n_heads), ("num_experts", manifest.n_experts),
                                  ("num_experts_per_tok", manifest.n_experts_used)):
                if original_config.get(key) != expected:
                    raise ValueError(f"Tokenizer sidecar model config disagrees with GGUF: {key}")
            if original_config.get("norm_topk_prob", False):
                raise ValueError("OLMoE normalized top-k variant is not implemented")
            tokens = self.store.metadata.get("tokenizer.ggml.tokens", [])
            for marker in ("<|endoftext|>",):
                ids = self.tokenizer.encode(marker, add_special_tokens=False)
                if len(ids) != 1 or ids[0] >= manifest.vocab_size or (tokens and tokens[ids[0]] != marker):
                    raise ValueError(f"Tokenizer/GGUF special token mismatch: {marker}")
            if not self.tokenizer.chat_template:
                raise ValueError("Official tokenizer chat template is required")
            cache_bytes = int(self.config.expert_cache.capacity_gib * 1024 ** 3)
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            self.memory_plan = plan_memory(self.store, self.config, free_bytes, total_bytes)
            self.memory_plan.update(host_plan)
            self.cache = ExpertCache(self.store.experts, self.device, cache_bytes,
                self.config.transfer.pinned_pool_mib * 1024 ** 2, self.config.transfer.async_copy)
            self.workspace = {"gate": torch.empty((manifest.n_ff, manifest.n_embd), dtype=torch.float16, device=self.device),
                              "up": torch.empty((manifest.n_ff, manifest.n_embd), dtype=torch.float16, device=self.device),
                              "down": torch.empty((manifest.n_embd, manifest.n_ff), dtype=torch.float16, device=self.device)}
            self._configure_expert_execution_locked()
            LOGGER.info("Loading nonexpert GPU weights")
            self.model = OlmoeModel(self.store, self.device, self._execute_expert,
                                    clip_qkv=original_config.get("clip_qkv"),
                                    expert_layer_execute=self.dispatcher)
            self.store.clear_dense_cache()
            torch.cuda.synchronize(self.device)
            self.ready, self._state = True, "Idle"
            self.memory_plan["load_seconds"] = time.perf_counter() - started
            LOGGER.info("Model ready in %.2f s, experts=owned packed RAM, cache=%.2f GiB",
                        self.memory_plan["load_seconds"], self.config.expert_cache.capacity_gib)
        except Exception as error:
            self._state, self._error = "Error", str(error)
            raise

    def configure_expert_execution(self) -> None:
        """Transactionally replace an idle dispatcher; no active inference can race."""
        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError("Expert execution cannot change while inference is active")
        try:
            self._configure_expert_execution_locked()
        finally:
            self._generation_lock.release()

    @staticmethod
    def _close_pair(dispatcher, backend) -> list[Exception]:
        errors = []
        for owned in (dispatcher, backend):
            close = getattr(owned, "close", None)
            if close:
                try:
                    close()
                except Exception as error:
                    errors.append(error)
        return errors

    def _configure_expert_execution_locked(self) -> None:
        if self._state not in {"Loading", "Idle"}:
            raise RuntimeError("Expert execution can only be configured while idle")
        candidate_backend = candidate_dispatcher = None
        fields = ("expert_execution", "cpu_backend", "hybrid_buffers")
        try:
            self.config.validate()
            old_execution = None
            if self.ready and self._effective_execution is not None:
                old_execution, old_cpu, old_buffers = self._effective_execution
                budgets = (self.config.cpu_backend.scratch_mib,
                           self.config.hybrid_buffers.pinned_mib,
                           self.config.hybrid_buffers.gpu_workspace_mib)
                old_budgets = (old_cpu.scratch_mib, old_buffers.pinned_mib,
                               old_buffers.gpu_workspace_mib)
                if budgets != old_budgets:
                    raise ValueError("Runtime memory budgets cannot change while loaded; unload and reload the model")
            candidate_cpu_plan = plan_cpu_memory(self.store.manifest, self.config)
            if (old_execution is not None and old_execution.mode == "gpu_only"
                    and self.config.expert_execution.mode == "hybrid"):
                # Check added pools only; model and cache already occupy memory.
                host_extra = candidate_cpu_plan["hybrid_host_extra_budget_bytes"]
                host_available = psutil.virtual_memory().available
                if host_extra > host_available:
                    raise RuntimeError(f"Insufficient RAM for enabling hybrid experts: additional budget {host_extra}, available {host_available}")
                gpu_extra = candidate_cpu_plan["hybrid_gpu_workspace_bytes"]
                gpu_available, _ = torch.cuda.mem_get_info(self.device)
                if gpu_extra > gpu_available:
                    raise RuntimeError(f"Insufficient VRAM for enabling hybrid experts: additional budget {gpu_extra}, free {gpu_available}")
            if self.config.expert_execution.mode == "gpu_only":
                candidate_dispatcher = GPUOnlyDispatcher(self._execute_expert)
            else:
                settings = self.config.cpu_backend
                if settings.implementation == "reference_fp32":
                    from layerferry.backends.cpu_reference import CPUReferenceBackend
                    candidate_backend = CPUReferenceBackend(settings.scratch_mib * 1024**2)
                else:
                    from layerferry.backends.cpu_quant import CPUQuantBackend
                    candidate_backend = CPUQuantBackend(settings.scratch_mib * 1024**2, settings.native_threads)
                candidate_dispatcher = HybridExpertDispatcher(self.cache, self._execute_expert, candidate_backend,
                    mode="hybrid", cpu_miss_fraction=self.config.expert_execution.fixed_cpu_miss_fraction,
                    pinned_pool_bytes=self.config.hybrid_buffers.pinned_mib * 1024**2,
                    gpu_workspace_limit_bytes=self.config.hybrid_buffers.gpu_workspace_mib * 1024**2,
                    max_inflight_jobs=settings.max_inflight_jobs, ring_slots=self.config.hybrid_buffers.ring_slots,
                    max_expert_groups=self.store.manifest.n_experts_used,
                    overlap=self.config.expert_execution.overlap)
        except Exception as error:
            for cleanup_error in self._close_pair(candidate_dispatcher, candidate_backend):
                error.add_note("Candidate cleanup: " + str(cleanup_error))
            if self._effective_execution is not None:
                for field, value in zip(fields, self._effective_execution):
                    setattr(self.config, field, deepcopy(value))
            raise
        retire_errors = self._close_pair(self.dispatcher, self.cpu_backend)
        if retire_errors:
            self._close_pair(candidate_dispatcher, candidate_backend)
            self.ready, self._state, self._error = False, "Error", str(retire_errors[0])
            raise retire_errors[0]
        self.dispatcher, self.cpu_backend = candidate_dispatcher, candidate_backend
        self.runtime_cpu_plan = candidate_cpu_plan
        self._effective_execution = tuple(deepcopy(getattr(self.config, field)) for field in fields)
        if self.model is not None:
            self.model.expert_layer_execute = self.dispatcher

    def _execute_expert(self, layer: int, expert_id: int, hidden: torch.Tensor, phase: str,
                        lease=None) -> torch.Tensor:
        # Reserved hit leases belong to the dispatcher; scalar calls retain ownership here.
        manager = self.cache.acquire((layer, expert_id), phase) if lease is None else nullcontext(lease)
        with manager as lease:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for name in ("gate", "up", "down"):
                packed = getattr(lease.expert, name)
                dequantize(lease.projection(name), packed.quant_type, packed.shape,
                           dtype=torch.float16, out=self.workspace[name])
            end.record()
            self.cache.record_timing(begin, end, "dequant_seconds")
            activated = F.silu(F.linear(hidden, self.workspace["gate"])) * F.linear(hidden, self.workspace["up"])
            return F.linear(activated, self.workspace["down"])

    def _prompt_tokens(self, messages: list[dict]) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Model tokenizer not loaded")
        if not messages:
            raise ValueError("messages cannot be empty")
        for message in messages:
            if message.get("role") not in {"system", "user", "assistant"} or not isinstance(message.get("content"), str):
                raise ValueError("Only text system/user/assistant messages are supported")
        if messages[-1]["role"] != "user":
            raise ValueError("The final message must be a user message")
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if any(token < 0 or token >= self.store.manifest.vocab_size for token in ids):
            raise ValueError("Tokenizer returned token IDs outside the GGUF vocabulary")
        return ids

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self._prompt_tokens(messages))

    def _options(self, options: dict) -> dict:
        result = {**asdict(self.config.sampling), **options}
        for key in ("temperature", "top_p"):
            if not isinstance(result[key], (int, float)) or not math.isfinite(result[key]):
                raise ValueError(f"Invalid {key}")
        if not 0 <= result["temperature"] <= 2 or not 0 < result["top_p"] <= 1:
            raise ValueError("Invalid temperature or top_p")
        for key in ("max_tokens", "top_k"):
            if type(result[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        if result["max_tokens"] < 1 or not 0 <= result["top_k"] <= self.store.manifest.vocab_size:
            raise ValueError("Invalid max_tokens or top_k")
        if result.get("seed") is not None and type(result["seed"]) is not int:
            raise ValueError("seed must be an integer")
        if result.get("seed") is not None and not -(2 ** 63) <= result["seed"] < 2 ** 64:
            raise ValueError("seed is outside the supported 64-bit range")
        if result.get("repetition_penalty", 1) != 1:
            raise ValueError("Repetition penalties are not supported")
        stops = result.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or len(stops) > 4 or any(not isinstance(stop, str) or not stop for stop in stops):
            raise ValueError("stop must contain at most four nonempty strings")
        result["stop"] = stops
        return result

    def validate_request(self, messages: list[dict], options: dict) -> None:
        if not self.ready:
            raise RuntimeError("Model is not ready")
        options = self._options(options)
        prompt_tokens = self.count_tokens(messages)
        if prompt_tokens + options["max_tokens"] > self.config.runtime.max_context:
            raise ContextLengthExceeded(prompt_tokens, options["max_tokens"], self.config.runtime.max_context)

    def generate(self, messages: list[dict], options: dict, cancel: Event,
                 request_id: str, source: str = "api") -> Iterator[dict]:
        self.validate_request(messages, options)
        options = self._options(options)
        prompt = self._prompt_tokens(messages)
        with self._generation_lock, torch.inference_mode():
            kv = KVState.empty(self.store.manifest.n_layers)
            generated: list[int] = []
            emitter = TextEmitter(options["stop"])
            generator = None
            if options.get("seed") is not None:
                generator = torch.Generator(device=self.device).manual_seed(options["seed"])
            started = time.perf_counter()
            stats_before = self.cache.snapshot()
            hybrid_before = self.dispatcher.snapshot() if hasattr(self.dispatcher, "snapshot") else None
            first_text_at = None
            prefill_seconds, decode_seconds = 0.0, 0.0
            decode_steps = 0
            reason = "length"
            self._state, self._request_id = "Prefill", request_id
            self._context_used = self._kv_bytes = 0
            try:
                torch.cuda.reset_peak_memory_stats(self.device)
                for start in range(0, len(prompt), self.config.runtime.prefill_chunk_tokens):
                    if cancel.is_set():
                        raise InterruptedError("Request cancelled")
                    logits = self.model.forward(prompt[start:start + self.config.runtime.prefill_chunk_tokens], kv, "prefill", cancel)
                    self._context_used, self._kv_bytes = kv.length, kv.nbytes
                torch.cuda.synchronize(self.device)
                prefill_seconds = time.perf_counter() - started
                self._state = "Decode"
                decode_started = time.perf_counter()
                eos = set(self.store.manifest.eos_ids) | {self.tokenizer.eos_token_id}
                for index in range(options["max_tokens"]):
                    if cancel.is_set():
                        raise InterruptedError("Request cancelled")
                    token = sample_token(logits[0, -1], options["temperature"], options["top_p"], options["top_k"], generator)
                    generated.append(token)
                    self._context_used = len(prompt) + len(generated)
                    if token in eos:
                        reason = "stop"
                        break
                    decoded = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    delta = emitter.update(decoded)
                    if delta:
                        first_text_at = first_text_at or time.perf_counter()
                        yield {"type": "token", "content": delta}
                    if emitter.stopped:
                        reason = "stop"
                        break
                    if index + 1 < options["max_tokens"]:
                        logits = self.model.forward([token], kv, "decode", cancel)
                        decode_steps += 1
                        self._kv_bytes = kv.nbytes
                final_text = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                delta = emitter.update(final_text, final=True)
                if delta:
                    first_text_at = first_text_at or time.perf_counter()
                    yield {"type": "token", "content": delta}
                self.cache.collect_timings(synchronize=True)
                ended = time.perf_counter()
                decode_seconds = ended - decode_started
                stats_after = self.cache.snapshot()
                cache_delta = {key: stats_after[key] - stats_before.get(key, 0) for key in self.cache.stats}
                timings = {"prefill_seconds": prefill_seconds, "decode_seconds": decode_seconds,
                    "total_seconds": ended - started, "ttft_seconds": first_text_at - started if first_text_at else None,
                    "prefill_tokens_per_second": len(prompt) / prefill_seconds,
                    "decode_tokens_per_second": decode_steps / decode_seconds if decode_steps else None,
                    "decode_steps": decode_steps,
                    "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                    "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}
                summary = {"request_id": request_id, "source": source, "status": "completed",
                    "prompt_tokens": len(prompt), "completion_tokens": len(generated), "prefix_reused_tokens": 0,
                    "finish_reason": reason, "timings": timings, "cache": cache_delta}
                if hybrid_before is not None:
                    hybrid_after = self.dispatcher.snapshot()
                    summary["hybrid"] = self._hybrid_delta(hybrid_before, hybrid_after)
                self._latest_request = summary
                yield {"type": "end", **summary}
            except RuntimeError as error:
                if self._fatal_device_error(error):
                    self.ready, self._state, self._error = False, "Error", str(error)
                raise
            finally:
                try:
                    drain = getattr(self.dispatcher, "drain", None)
                    if drain:
                        drain()
                    torch.cuda.synchronize(self.device)
                    self.cache.collect_timings()
                except Exception as cleanup_error:
                    self.ready, self._state, self._error = False, "Error", str(cleanup_error)
                    raise
                finally:
                    kv.keys.clear()
                    kv.values.clear()
                    self._request_id, self._context_used, self._kv_bytes = None, 0, 0
                    if self.ready:
                        self._state = "Idle"

    @staticmethod
    def _fatal_device_error(error: Exception) -> bool:
        message = str(error).lower()
        return any(marker in message for marker in ("cuda error", "device-side assert", "illegal memory access",
                                                     "cuda driver", "device lost", "native backend corrupted"))

    @staticmethod
    def _hybrid_delta(before: dict, after: dict) -> dict:
        keys = ("hybrid_layers", "gpu_only_layers", "bypass_layers", "route_hits", "route_misses",
                "cpu_assigned_groups", "gpu_assigned_groups", "cpu_finished_groups", "gpu_finished_groups",
                "cpu_submitted_groups", "gpu_submitted_groups", "cpu_kernel_seconds", "layer_wall_seconds", "cancelled_layers", "failed_layers")
        delta = {key: after.get(key, 0) - before.get(key, 0) for key in keys}
        old_buffers, new_buffers = before.get("buffers") or {}, after.get("buffers") or {}
        delta["buffers"] = {key: new_buffers.get(key, 0) - old_buffers.get(key, 0) for key in
            ("activation_d2h_bytes", "result_h2d_bytes", "activation_d2h_seconds", "result_h2d_seconds",
             "input_wait_seconds", "buffer_wait_seconds")}
        delta.update(mode=after.get("mode"), cpu_miss_fraction=after.get("cpu_miss_fraction"),
                     overlap_enabled=after.get("overlap_enabled"), overlap_measured=after.get("overlap_measured", False), cpu_backend=after.get("cpu_backend"),
                     cpu_workspace_peak_bytes=after.get("cpu_workspace_peak_bytes"),
                     pinned_allocated_bytes=new_buffers.get("pinned_allocated_bytes", 0))
        return delta

    def status(self) -> dict:
        return {"state": self._state, "ready": self.ready, "request_id": self._request_id, "error": self._error,
                "expert_execution": asdict(self.config.expert_execution)}

    def metrics(self) -> dict:
        return {"cache": self.cache.snapshot() if self.cache else None,
                "context": {"used_tokens": self._context_used, "max_context": self.config.runtime.max_context,
                            "kv_allocated_bytes": self._kv_bytes},
                "latest_request": self._latest_request, "memory_plan": self.memory_plan,
                "runtime_cpu_plan": self.runtime_cpu_plan,
                "hybrid": self.dispatcher.snapshot() if hasattr(self.dispatcher, "snapshot") else None}

    def about(self) -> dict:
        manifest = self.store.manifest if self.store else None
        return {"version": __version__, "model": {"id": self.model_id, "source_repo": self.config.model.source_repo,
            "revision": self.config.model.revision, "sha256": manifest.sha256 if manifest else None,
            "adapter": "olmoe", "weight_format": "gguf", "quantization": self.config.model.quantization_label,
            "compute_dtype": "float16", "max_context": self.config.runtime.max_context,
            "native_context": manifest.n_ctx if manifest else 4096, "vocab_size": manifest.vocab_size if manifest else None,
            "tensor_types": list(manifest.quantization_types) if manifest else []},
            "runtime": asdict(self.config.runtime), "expert_cache": asdict(self.config.expert_cache),
            "transfer": asdict(self.config.transfer), "sampling": asdict(self.config.sampling),
            "memory_plan": self.memory_plan,
            "runtime_cpu_plan": self.runtime_cpu_plan,
            "expert_execution": asdict(self.config.expert_execution),
            "cpu_backend": {**asdict(self.config.cpu_backend), "enabled": self.cpu_backend is not None,
                            **(self.cpu_backend.about() if self.cpu_backend else {})},
            "hybrid_buffers": asdict(self.config.hybrid_buffers),
            "cpu_topology": self.cpu_topology,
            "tokenizer_validation": getattr(self, "tokenizer_validation", None),
            "capabilities": {"chat": True, "streaming": True, "tool_calling": False, "reasoning": False,
                             "vision": False, "responses": False, "mtp": False, "dflash": False}}

    def _release_runtime(self) -> list[Exception]:
        # Join CPU work before dropping its packed weights, even if CUDA is poisoned.
        errors = self._close_pair(self.dispatcher, self.cpu_backend)
        self.dispatcher = self.cpu_backend = None
        if self.model is not None or self.workspace:
            try:
                torch.cuda.synchronize(self.device)
            except Exception as error:
                errors.append(error)
        self.model = self.cache = self.store = self.tokenizer = None
        self.workspace.clear()
        self._effective_execution = None
        self.runtime_cpu_plan = {}
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as error:
            errors.append(error)
        return errors

    def unload(self) -> None:
        with self._generation_lock:
            self.ready = False
            errors = self._release_runtime()
            self._request_id, self._context_used, self._kv_bytes = None, 0, 0
            if errors:
                self._state, self._error = "Error", str(errors[0])
                for extra in errors[1:]:
                    errors[0].add_note("Runtime cleanup: " + str(extra))
                raise errors[0]
            self._state, self._error = "Unloaded", None
