"""Conservative budget including dense nonexperts and temporary quant decoding."""
import math


def check_host_ram(file_bytes: int, available_bytes: int, extra_bytes: int = 0) -> dict:
    # Budget the owned copy, mapped file/CPU conversion peak, and interpreter.
    if type(extra_bytes) is not int or extra_bytes < 0:
        raise ValueError("Extra host memory budget must be a nonnegative integer")
    requested = 2 * file_bytes + 1024**3 + extra_bytes
    if requested > available_bytes:
        raise RuntimeError(f"Insufficient RAM before GGUF copy: conservative budget {requested}, available {available_bytes}")
    return {"host_ram_budget_bytes": requested, "available_ram_bytes_at_load": available_bytes}


def plan_cpu_memory(manifest, config) -> dict:
    enabled = config.expert_execution.mode == "hybrid"
    scratch = config.cpu_backend.scratch_mib * 1024**2 if enabled else 0
    hidden = manifest.n_embd
    slots = config.hybrid_buffers.ring_slots
    pinned = (1 + slots) * hidden * 4 if enabled else 0
    arena = manifest.n_experts_used * hidden * 2 if enabled else 0
    device_staging = (1 + slots) * hidden * 4 if enabled else 0
    # Single decode row, one backend job. Output ownership can outlive the job.
    output = hidden * 4 if enabled else 0
    metadata = 64 * 1024 if enabled else 0
    gpu = arena + device_staging
    if pinned > config.hybrid_buffers.pinned_mib * 1024**2:
        raise RuntimeError("Hybrid pinned buffer budget is too small")
    if gpu > config.hybrid_buffers.gpu_workspace_mib * 1024**2:
        raise RuntimeError("Hybrid GPU workspace budget is too small")
    return {"cpu_expert_enabled": enabled, "cpu_workspace_budget_bytes": scratch,
            "hybrid_pinned_bytes": pinned, "hybrid_result_arena_bytes": arena,
            "hybrid_device_staging_bytes": device_staging,
            "hybrid_gpu_workspace_bytes": gpu, "cpu_result_bytes": output,
            "hybrid_host_extra_budget_bytes": scratch + pinned + output + metadata}


def plan_memory(store, config, free_bytes: int, total_bytes: int) -> dict:
    manifest = store.manifest
    nonexpert = sum(math.prod(value.shape) * 2 for value in store.tensors.values())
    cache = int(config.expert_cache.capacity_gib * 1024**3)
    scratch = max(value.nbytes for value in store.experts.values())
    head_dim = manifest.head_dim
    layer_kv = 2 * config.runtime.max_context * manifest.n_kv_heads * head_dim * 2
    kv = manifest.n_layers * layer_kv
    # torch.cat grows one layer while its old KV buffers still exist.
    kv_growth = layer_kv
    workspace = manifest.n_embd * manifest.n_ff * 2 * 3
    chunk = config.runtime.prefill_chunk_tokens
    attention = (chunk * manifest.n_heads * config.runtime.max_context * 4
                 + 2 * config.runtime.max_context * manifest.n_heads * head_dim * 2)
    logits = chunk * manifest.vocab_size * 6  # FP16 projection plus FP32 returned logits
    temporary = 64 * 1024**2 + attention + logits
    safety = 1024**3
    cpu_plan = plan_cpu_memory(manifest, config)
    requested = nonexpert + cache + scratch + kv + kv_growth + workspace + temporary + safety + cpu_plan["hybrid_gpu_workspace_bytes"]
    if requested > free_bytes:
        raise RuntimeError(f"Insufficient VRAM: need budget {requested}, free {free_bytes}")
    return {**cpu_plan, "free_vram_bytes_at_load": free_bytes, "total_vram_bytes": total_bytes,
            "nonexpert_dense_bytes": nonexpert, "expert_packed_ram_bytes": store.expert_nbytes,
            "cache_budget_bytes": cache, "packed_scratch_bytes": scratch, "kv_max_bytes": kv,
            "kv_growth_temporary_bytes": kv_growth, "attention_temporary_bytes": attention,
            "logits_temporary_bytes": logits,
            "fp16_expert_workspace_bytes": workspace, "dequant_temporary_budget_bytes": temporary,
            "framework_safety_bytes": safety, "requested_budget_bytes": requested}
