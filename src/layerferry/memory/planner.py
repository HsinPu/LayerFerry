"""Conservative budget including dense nonexperts and temporary quant decoding."""
import math


def check_host_ram(file_bytes: int, available_bytes: int) -> dict:
    # Budget the owned copy, mapped file/CPU conversion peak, and interpreter.
    requested = 2 * file_bytes + 1024**3
    if requested > available_bytes:
        raise RuntimeError(f"Insufficient RAM before GGUF copy: conservative budget {requested}, available {available_bytes}")
    return {"host_ram_budget_bytes": requested, "available_ram_bytes_at_load": available_bytes}


def plan_memory(store, config, free_bytes: int, total_bytes: int) -> dict:
    manifest = store.manifest
    nonexpert = sum(math.prod(value.shape) * 2 for value in store.tensors.values())
    cache = int(config.expert_cache.capacity_gib * 1024**3)
    scratch = max(value.nbytes for value in store.experts.values())
    kv = 2 * manifest.n_layers * config.runtime.max_context * manifest.n_kv_heads * (manifest.n_embd // manifest.n_heads) * 2
    workspace = manifest.n_embd * manifest.n_ff * 2 * 3
    temporary = 64 * 1024**2
    safety = 1024**3
    requested = nonexpert + cache + scratch + kv + workspace + temporary + safety
    if requested > free_bytes:
        raise RuntimeError(f"Insufficient VRAM: need budget {requested}, free {free_bytes}")
    return {"free_vram_bytes_at_load": free_bytes, "total_vram_bytes": total_bytes,
            "nonexpert_dense_bytes": nonexpert, "expert_packed_ram_bytes": store.expert_nbytes,
            "cache_budget_bytes": cache, "packed_scratch_bytes": scratch, "kv_max_bytes": kv,
            "fp16_expert_workspace_bytes": workspace, "dequant_temporary_budget_bytes": temporary,
            "framework_safety_bytes": safety, "requested_budget_bytes": requested}
