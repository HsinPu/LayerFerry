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
    compute_dtype = getattr(config.model, "compute_dtype", "float16")
    element_bytes = 4 if compute_dtype == "float32" else 2
    nonexpert = sum(math.prod(value.shape) * element_bytes for value in store.tensors.values())
    cache = int(config.expert_cache.capacity_gib * 1024**3)
    scratch = max(value.nbytes for value in store.experts.values())
    head_dim = manifest.head_dim
    layer_kv = 2 * config.runtime.max_context * manifest.n_kv_heads * head_dim * element_bytes
    kv = manifest.n_layers * layer_kv
    state_cache = indexer_cache = 0
    if getattr(manifest, "architecture", None) == "qwen4exp":
        p = manifest.architecture_params
        recurrent = sum(ratio == 0 for ratio in p["compress_ratios"])
        attention_layers = manifest.n_layers - recurrent
        s, nk, nv = p["ssm_state_size"], p["ssm_key_heads"], p["ssm_value_heads"]
        state_cache = recurrent * (nv*s*s + s*(2*nk+nv)*(p["ssm_conv_kernel"]-1))*4
        state_cache += len(p["ple_layers"])*manifest.n_embd*p["hc_count"]*(p["ple_conv_kernel"]-1)*p["ple_ngram_size"]*4
        indexer_cache = attention_layers*config.runtime.max_context*p["indexer_dim"]*4
        kv = attention_layers*layer_kv + state_cache + indexer_cache
    # torch.cat grows one layer while its old KV buffers still exist.
    kv_growth = layer_kv
    workspace = manifest.n_embd * manifest.n_ff * element_bytes * 3
    chunk = config.runtime.prefill_chunk_tokens
    attention = (chunk * manifest.n_heads * config.runtime.max_context * 4
                 + 2 * config.runtime.max_context * manifest.n_heads * head_dim * element_bytes)
    logits = chunk * manifest.vocab_size * (element_bytes+4)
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
            "expert_workspace_bytes": workspace, "expert_compute_dtype": compute_dtype,
            "fp16_expert_workspace_bytes": workspace if element_bytes == 2 else 0,
            "fp32_expert_workspace_bytes": workspace if element_bytes == 4 else 0,
            "recurrent_state_max_bytes": state_cache, "indexer_kv_max_bytes": indexer_cache,
            "mapped_row_table_bytes": sum(t.nbytes for t in getattr(store, "row_tables", {}).values()),
            "dequant_temporary_budget_bytes": temporary,
            "framework_safety_bytes": safety, "requested_budget_bytes": requested}
