"""Qwen3 MoE schema, normalized routing, and explicit non-thinking template."""
import math
from .base import ModelAdapter

class Qwen3MoeAdapter(ModelAdapter):
    architecture = "qwen3moe"
    norm_per_head = True
    norm_topk_prob = True
    rope_default = 1000000.0
    tokenizer_files = ModelAdapter.tokenizer_files | {"merges.txt", "vocab.json"}
    special_tokens = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
    template_kwargs = {"enable_thinking": False}

    def validate_model_config(self, config, manifest):
        super().validate_model_config(config, manifest)
        expected = {"model_type": "qwen3_moe", "num_key_value_heads": manifest.n_kv_heads,
                    "head_dim": manifest.head_dim, "moe_intermediate_size": manifest.n_ff,
                    "vocab_size": manifest.vocab_size, "max_position_embeddings": manifest.n_ctx,
                    "norm_topk_prob": True, "hidden_act": "silu", "attention_bias": False,
                    "decoder_sparse_step": 1, "tie_word_embeddings": False}
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"Qwen3 MoE sidecar config disagrees with supported GGUF: {key}")
        for key, value in (("rms_norm_eps", manifest.rms_eps), ("rope_theta", manifest.rope_base)):
            actual = config.get(key)
            if type(actual) not in (int, float) or not math.isclose(actual, value, rel_tol=1e-6):
                raise ValueError(f"Qwen3 MoE sidecar config disagrees with GGUF: {key}")
        if (config.get("rope_scaling") is not None or config.get("use_sliding_window", False)
                or config.get("sliding_window") is not None or config.get("mlp_only_layers", [])):
            raise ValueError("Qwen3 MoE scaled RoPE, sliding windows or dense MLP layers are not implemented")

    def create_model(self, store, device, expert_execute, model_config, *, expert_layer_execute=None):
        from layerferry.models.qwen3_moe import Qwen3MoeModel
        return Qwen3MoeModel(store, device, expert_execute, expert_layer_execute=expert_layer_execute)
