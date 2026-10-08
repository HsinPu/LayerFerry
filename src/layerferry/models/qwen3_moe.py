"""Qwen3 MoE algebra with per-head Q/K norm and normalized top-k routing."""
from __future__ import annotations
from typing import Callable
import torch
import torch.nn.functional as F
from layerferry.models.common import KVState, apply_rope, rms_norm
from layerferry.runtime.expert_merge import merge_expert_output
from layerferry.runtime.route_plan import build_layer_routes

class Qwen3MoeModel:
    def __init__(self, store, device: torch.device, expert_execute: Callable,
                 dtype: torch.dtype = torch.float16, expert_layer_execute: Callable | None = None):
        self.store, self.manifest, self.device = store, store.manifest, device
        if self.manifest.architecture != "qwen3moe" or not self.manifest.norm_topk_prob:
            raise ValueError("Qwen3 MoE requires its normalized-routing manifest")
        self.expert_execute, self.expert_layer_execute = expert_execute, expert_layer_execute
        self.weights = {name: store.dense(name, device=device, dtype=dtype) for name in store.tensors}
        self.resident_bytes = sum(value.numel() * value.element_size() for value in self.weights.values())

    def create_state(self) -> KVState:
        return KVState.empty(self.manifest.n_layers)

    @torch.inference_mode()
    def forward(self, token_ids: list[int], kv: KVState, phase: str, cancel=None,
                trace: dict | None = None) -> torch.Tensor:
        manifest = self.manifest
        if not token_ids or kv.length + len(token_ids) > manifest.n_ctx:
            raise ValueError("Token sequence is empty or exceeds native context")
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        hidden = F.embedding(ids, self.weights["token_embd.weight"])[None, :, :]
        positions = torch.arange(kv.length, kv.length + len(token_ids), device=self.device)
        dim = manifest.head_dim
        for layer in range(manifest.n_layers):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Request cancelled")
            prefix = f"blk.{layer}."
            residual = hidden
            current = rms_norm(hidden, self.weights[prefix + "attn_norm.weight"], manifest.rms_eps)
            query = F.linear(current, self.weights[prefix + "attn_q.weight"]).view(1, -1, manifest.n_heads, dim)
            key = F.linear(current, self.weights[prefix + "attn_k.weight"]).view(1, -1, manifest.n_kv_heads, dim)
            value = F.linear(current, self.weights[prefix + "attn_v.weight"]).view(1, -1, manifest.n_kv_heads, dim)
            query = rms_norm(query, self.weights[prefix + "attn_q_norm.weight"], manifest.rms_eps).transpose(1, 2)
            key = rms_norm(key, self.weights[prefix + "attn_k_norm.weight"], manifest.rms_eps).transpose(1, 2)
            value = value.transpose(1, 2)
            query, key = apply_rope(query, key, positions, manifest.rope_base)
            if kv.keys[layer] is not None:
                key = torch.cat((kv.keys[layer], key), dim=2)
                value = torch.cat((kv.values[layer], value), dim=2)
            kv.keys[layer], kv.values[layer] = key, value
            groups = manifest.n_heads // manifest.n_kv_heads
            if groups != 1:
                key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
            allowed = torch.arange(key.shape[2], device=self.device)[None, :] <= positions[:, None]
            attention = F.scaled_dot_product_attention(query, key, value,
                attn_mask=allowed[None, None, :, :], dropout_p=0.0)
            attention = attention.transpose(1, 2).contiguous().view(1, len(token_ids), manifest.n_heads * dim)
            hidden = residual + F.linear(attention, self.weights[prefix + "attn_output.weight"])
            residual = hidden
            current = rms_norm(hidden, self.weights[prefix + "ffn_norm.weight"], manifest.rms_eps)
            flat = current.view(-1, manifest.n_embd)
            router = F.linear(flat, self.weights[prefix + "ffn_gate_inp.weight"])
            probabilities = F.softmax(router, dim=-1, dtype=torch.float32)
            routing_weights, selected = torch.topk(probabilities, manifest.n_experts_used, dim=-1)
            routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True)).to(flat.dtype)
            selected_cpu = selected.cpu()
            routes = build_layer_routes(selected_cpu, routing_weights, manifest.n_experts)
            if self.expert_layer_execute is not None:
                output = self.expert_layer_execute(layer, flat, routes, phase, cancel)
                if output.shape != flat.shape or output.device != flat.device or output.dtype != flat.dtype:
                    raise ValueError("Expert layer output must match model hidden states")
            else:
                output = torch.zeros_like(flat)
                for route in routes.groups:
                    token_indices, _ = route.indices(self.device)
                    result = self.expert_execute(layer, route.expert_id, flat.index_select(0, token_indices), phase)
                    merge_expert_output(output, route, routing_weights, result)
            hidden = residual + output.view_as(hidden)
            if trace is not None:
                trace[layer] = {"hidden": hidden.detach().cpu(), "selected": selected_cpu,
                    "routing_weights": routing_weights.detach().cpu(), "router_logits": router.detach().cpu()}
        kv.length += len(token_ids)
        hidden = rms_norm(hidden, self.weights["output_norm.weight"], manifest.rms_eps)
        logits = F.linear(hidden, self.weights["output.weight"]).float()
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite model logits")
        return logits
