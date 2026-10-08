"""Model-specific policy around the shared store and expert dispatcher."""
from __future__ import annotations
from abc import ABC, abstractmethod
import math

class ModelAdapter(ABC):
    architecture: str
    unloaded_native_context: int | None = None
    tokenizer_files = frozenset({"config.json", "tokenizer.json", "tokenizer_config.json"})
    special_tokens = ("<|endoftext|>",)
    template_kwargs: dict = {}

    norm_per_head = False
    norm_topk_prob = False
    rope_default = 10000.0

    def manifest_dimensions(self, metadata: dict) -> dict:
        prefix = self.architecture + "."
        def positive_int(key):
            value = metadata.get(prefix + key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Missing or invalid positive integer metadata: {prefix + key}")
            return value
        def positive_float(key, default=None):
            value = metadata.get(prefix + key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Missing or invalid positive numeric metadata: {prefix + key}")
            return float(value)
        dims = {name: positive_int(key) for name, key in (
            ("n_layers", "block_count"), ("n_experts", "expert_count"),
            ("n_experts_used", "expert_used_count"), ("n_embd", "embedding_length"),
            ("n_heads", "attention.head_count"), ("n_kv_heads", "attention.head_count_kv"),
            ("n_ctx", "context_length"))}
        dims["n_ff"] = positive_int("expert_feed_forward_length" if self.norm_per_head else "feed_forward_length")
        if self.norm_per_head:
            dims["head_dim"] = positive_int("attention.key_length")
            if positive_int("attention.value_length") != dims["head_dim"]:
                raise ValueError("Different key/value head dimensions are not implemented")
        else:
            if dims["n_embd"] % dims["n_heads"]:
                raise ValueError("Inconsistent OLMoE expert or attention dimensions")
            dims["head_dim"] = dims["n_embd"] // dims["n_heads"]
        if (dims["n_experts_used"] > dims["n_experts"] or dims["n_heads"] % dims["n_kv_heads"]
                or dims["head_dim"] < 2 or dims["head_dim"] % 2):
            raise ValueError(f"Inconsistent {self.architecture} expert or attention dimensions")
        dims.update(rope_base=positive_float("rope.freq_base", self.rope_default),
                    rms_eps=positive_float("attention.layer_norm_rms_epsilon"),
                    norm_topk_prob=self.norm_topk_prob)
        return dims

    def tensor_shapes(self, dims: dict, vocab_size: int) -> dict[str, tuple[int, ...]]:
        hidden, head = dims["n_embd"], dims["head_dim"]
        query_width, kv_width = dims["n_heads"] * head, dims["n_kv_heads"] * head
        experts, width = dims["n_experts"], dims["n_ff"]
        expected = {"token_embd.weight": (vocab_size, hidden), "output_norm.weight": (hidden,),
                    "output.weight": (vocab_size, hidden)}
        for layer in range(dims["n_layers"]):
            prefix = f"blk.{layer}."
            expected.update({
                prefix + "attn_norm.weight": (hidden,),
                prefix + "attn_q.weight": (query_width, hidden),
                prefix + "attn_k.weight": (kv_width, hidden),
                prefix + "attn_v.weight": (kv_width, hidden),
                prefix + "attn_output.weight": (hidden, query_width),
                prefix + "attn_q_norm.weight": (head if self.norm_per_head else query_width,),
                prefix + "attn_k_norm.weight": (head if self.norm_per_head else kv_width,),
                prefix + "ffn_norm.weight": (hidden,),
                prefix + "ffn_gate_inp.weight": (experts, hidden),
                prefix + "ffn_gate_exps.weight": (experts, width, hidden),
                prefix + "ffn_up_exps.weight": (experts, width, hidden),
                prefix + "ffn_down_exps.weight": (experts, hidden, width)})
        return expected

    def validate_model_config(self, config: dict, manifest) -> None:
        for key, expected in (("hidden_size", manifest.n_embd), ("num_hidden_layers", manifest.n_layers),
                              ("num_attention_heads", manifest.n_heads), ("num_experts", manifest.n_experts),
                              ("num_experts_per_tok", manifest.n_experts_used)):
            if config.get(key) != expected:
                raise ValueError(f"Tokenizer sidecar model config disagrees with GGUF: {key}")

    def validate_special_tokens(self, store, tokenizer) -> None:
        tokens = store.metadata.get("tokenizer.ggml.tokens", [])
        for marker in self.special_tokens:
            ids = tokenizer.encode(marker, add_special_tokens=False)
            if (len(ids) != 1 or not 0 <= ids[0] < store.manifest.vocab_size
                    or (tokens and tokens[ids[0]] != marker)):
                raise ValueError(f"Tokenizer/GGUF special token mismatch: {marker}")
        if not tokenizer.chat_template:
            raise ValueError("Official tokenizer chat template is required")

    def format_prompt(self, tokenizer, messages, *, tokenize: bool = True):
        return tokenizer.apply_chat_template(messages, tokenize=tokenize,
            add_generation_prompt=True, **self.template_kwargs)

    def capabilities(self) -> dict:
        return {"chat": True, "streaming": True, "tool_calling": False, "reasoning": False,
                "vision": False, "responses": False, "mtp": False, "dflash": False}

    @abstractmethod
    def create_model(self, store, device, expert_execute, model_config: dict,
                     *, expert_layer_execute=None):
        raise NotImplementedError
