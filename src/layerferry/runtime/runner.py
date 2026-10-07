"""Single-request GGUF inference, bounded experts and per-request KV state."""
from __future__ import annotations

from dataclasses import asdict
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
from layerferry.memory.planner import check_host_ram, plan_memory
from layerferry.models.olmoe import KVState, OlmoeModel
from layerferry.runtime.sampling import TextEmitter, sample_token
from layerferry.weights.store import GGUFModelStore
from layerferry.weights import validate_tokenizer_sidecar

LOGGER = logging.getLogger(__name__)


class Engine:
    def __init__(self, config: EngineConfig):
        config.validate()
        self.config, self.model_id = config, config.model.id
        self.ready = False
        self.store = self.model = self.cache = self.tokenizer = None
        self.device = torch.device(config.runtime.device)
        self.workspace: dict[str, torch.Tensor] = {}
        self._lock, self._generation_lock = Lock(), Lock()
        self._state, self._request_id, self._error = "Unloaded", None, None
        self._context_used, self._kv_bytes = 0, 0
        self._latest_request = None
        self.memory_plan: dict = {}

    def load(self) -> None:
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
            host_plan = check_host_ram(model_path.stat().st_size, psutil.virtual_memory().available)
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
            LOGGER.info("Loading nonexpert GPU weights")
            self.model = OlmoeModel(self.store, self.device, self._execute_expert,
                                    clip_qkv=original_config.get("clip_qkv"))
            self.store.clear_dense_cache()
            torch.cuda.synchronize(self.device)
            self.ready, self._state = True, "Idle"
            self.memory_plan["load_seconds"] = time.perf_counter() - started
            LOGGER.info("Model ready in %.2f s, experts=owned packed RAM, cache=%.2f GiB",
                        self.memory_plan["load_seconds"], self.config.expert_cache.capacity_gib)
        except Exception as error:
            self._state, self._error = "Error", str(error)
            raise

    def _execute_expert(self, layer: int, expert_id: int, hidden: torch.Tensor, phase: str) -> torch.Tensor:
        with self.cache.acquire((layer, expert_id), phase) as lease:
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
        if self.count_tokens(messages) + options["max_tokens"] > self.config.runtime.max_context:
            raise ValueError("Prompt plus output budget exceeds the configured context")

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
                self._latest_request = summary
                yield {"type": "end", **summary}
            finally:
                torch.cuda.synchronize(self.device)
                self.cache.collect_timings()
                kv.keys.clear()
                kv.values.clear()
                self._state, self._request_id, self._context_used, self._kv_bytes = "Idle", None, 0, 0

    def status(self) -> dict:
        return {"state": self._state, "ready": self.ready, "request_id": self._request_id, "error": self._error}

    def metrics(self) -> dict:
        return {"cache": self.cache.snapshot() if self.cache else None,
                "context": {"used_tokens": self._context_used, "max_context": self.config.runtime.max_context,
                            "kv_allocated_bytes": self._kv_bytes},
                "latest_request": self._latest_request, "memory_plan": self.memory_plan}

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
            "tokenizer_validation": getattr(self, "tokenizer_validation", None),
            "capabilities": {"chat": True, "streaming": True, "tool_calling": False, "reasoning": False,
                             "vision": False, "responses": False, "mtp": False, "dflash": False}}

    def unload(self) -> None:
        with self._generation_lock:
            if self.model is not None:
                torch.cuda.synchronize(self.device)
            self.ready = False
            self.model = self.cache = self.store = self.tokenizer = None
            self.workspace.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._state = "Unloaded"
