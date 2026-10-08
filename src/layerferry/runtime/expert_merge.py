"""Merge expert results with model-owned routing semantics."""
from __future__ import annotations
import torch
from layerferry.runtime.route_plan import ExpertRoute

def merge_expert_output(output: torch.Tensor, route: ExpertRoute,
                        routing_weights: torch.Tensor, expert_output: torch.Tensor) -> None:
    """Apply the model's routing weights without renormalizing or changing accumulation."""
    token_indices, topk_indices = route.indices(output.device)
    if expert_output.shape != (route.rows, output.shape[1]):
        raise ValueError("Invalid expert output shape")
    if expert_output.device != output.device or expert_output.dtype != output.dtype:
        raise ValueError("Expert output device and dtype must match model hidden states")
    weighted = expert_output * routing_weights[token_indices, topk_indices, None]
    output.index_add_(0, token_indices, weighted)
