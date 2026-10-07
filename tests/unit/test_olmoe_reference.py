"""Attention, routing and cache math compared with an independent HF model."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import OlmoeConfig, OlmoeForCausalLM

from layerferry.models.olmoe import KVState, OlmoeModel


def create_reference():
    torch.manual_seed(17)
    config = OlmoeConfig(hidden_size=32, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, num_experts=4, num_experts_per_tok=2,
        vocab_size=64, max_position_embeddings=64, rms_norm_eps=1e-5, rope_theta=10000,
        attention_dropout=0, norm_topk_prob=False, clip_qkv=None)
    config._attn_implementation = "sdpa"
    reference = OlmoeForCausalLM(config).eval()
    tensors = {"token_embd.weight": reference.model.embed_tokens.weight,
               "output_norm.weight": reference.model.norm.weight,
               "output.weight": reference.lm_head.weight}
    for index, layer in enumerate(reference.model.layers):
        prefix = f"blk.{index}."
        mapping = {"attn_norm": layer.input_layernorm, "ffn_norm": layer.post_attention_layernorm,
            "attn_q": layer.self_attn.q_proj, "attn_k": layer.self_attn.k_proj,
            "attn_v": layer.self_attn.v_proj, "attn_output": layer.self_attn.o_proj,
            "attn_q_norm": layer.self_attn.q_norm, "attn_k_norm": layer.self_attn.k_norm,
            "ffn_gate_inp": layer.mlp.gate}
        tensors.update({prefix + name + ".weight": module.weight for name, module in mapping.items()})

    class Store:
        manifest = SimpleNamespace(n_layers=2, n_experts=4, n_experts_used=2, n_embd=32, n_ff=16,
            n_heads=4, n_kv_heads=4, n_ctx=64, rms_eps=1e-5, rope_base=10000)

        def __init__(self):
            self.tensors = tensors

        def dense(self, name, device, dtype):
            return self.tensors[name].detach().to(device=device, dtype=dtype)

    def execute(layer, expert, hidden, phase):
        return reference.model.layers[layer].mlp.experts[expert](hidden)

    own = OlmoeModel(Store(), torch.device("cpu"), execute, dtype=torch.float32)
    return reference, own


def test_logits_match_independent_huggingface_reference():
    reference, own = create_reference()
    ids = [2, 5, 7, 11, 13, 3]
    with torch.inference_mode():
        expected = reference(torch.tensor([ids]), use_cache=False).logits
        actual = own.forward(ids, KVState.empty(2), "prefill")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_chunked_and_token_decode_match_full_reference():
    reference, own = create_reference()
    ids = [2, 5, 7, 11, 13, 3]
    kv = KVState.empty(2)
    with torch.inference_mode():
        expected = reference(torch.tensor([ids]), use_cache=False).logits
        actual = torch.cat([own.forward(ids[:3], kv, "prefill"), own.forward(ids[3:5], kv, "prefill"),
                            own.forward(ids[5:], kv, "decode")], dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert kv.length == 6 and kv.nbytes > 0
