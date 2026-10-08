"""Independent HF Qwen3 MoE tests exercise the non-OLMoE head geometry."""
from types import SimpleNamespace
from threading import Event
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from layerferry.models.qwen3_moe import Qwen3MoeModel
from layerferry.runtime.expert_dispatcher import GPUOnlyDispatcher

def create_reference(device="cpu", dtype=torch.float32):
    torch.manual_seed(29)
    config = Qwen3MoeConfig(hidden_size=32, intermediate_size=72, moe_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2, vocab_size=64, max_position_embeddings=64,
        rms_norm_eps=1e-6, rope_theta=1000000, attention_dropout=0,
        norm_topk_prob=True, attention_bias=False, use_sliding_window=False)
    config._attn_implementation = "sdpa"
    reference = Qwen3MoeForCausalLM(config).to(device=device, dtype=dtype).eval()
    tensors = {"token_embd.weight": reference.model.embed_tokens.weight,
               "output_norm.weight": reference.model.norm.weight, "output.weight": reference.lm_head.weight}
    for index, layer in enumerate(reference.model.layers):
        prefix = f"blk.{index}."
        mapping = {"attn_norm": layer.input_layernorm, "ffn_norm": layer.post_attention_layernorm,
            "attn_q": layer.self_attn.q_proj, "attn_k": layer.self_attn.k_proj,
            "attn_v": layer.self_attn.v_proj, "attn_output": layer.self_attn.o_proj,
            "attn_q_norm": layer.self_attn.q_norm, "attn_k_norm": layer.self_attn.k_norm,
            "ffn_gate_inp": layer.mlp.gate}
        tensors.update({prefix + name + ".weight": module.weight for name, module in mapping.items()})
    class Store:
        manifest = SimpleNamespace(architecture="qwen3moe", n_layers=2, n_experts=4,
            n_experts_used=2, n_embd=32, n_ff=16, n_heads=4, n_kv_heads=2, head_dim=16,
            n_ctx=64, rms_eps=1e-6, rope_base=1000000, norm_topk_prob=True)
        def __init__(self):
            self.tensors = tensors
        def dense(self, name, device, dtype):
            return self.tensors[name].detach().to(device=device, dtype=dtype)
    def execute(layer, expert, hidden, phase):
        return reference.model.layers[layer].mlp.experts[expert](hidden)
    own = Qwen3MoeModel(Store(), torch.device(device), execute, dtype=dtype)
    return reference, own

def test_logits_and_normalized_router_match_transformers():
    reference, own = create_reference()
    ids = [2, 5, 7, 11, 13, 3]
    routers = {}
    handles = [layer.mlp.gate.register_forward_hook(
        lambda module, inputs, output, i=i: routers.__setitem__(i, output.detach()))
        for i, layer in enumerate(reference.model.layers)]
    try:
        with torch.inference_mode():
            expected = reference(torch.tensor([ids]), use_cache=False).logits
            trace = {}
            actual = own.forward(ids, own.create_state(), "prefill", trace=trace)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for index, router in routers.items():
            weights, selected = torch.topk(F.softmax(router, dim=-1, dtype=torch.float32), 2, dim=-1)
            weights /= weights.sum(-1, keepdim=True)
            assert torch.equal(trace[index]["selected"], selected)
            torch.testing.assert_close(trace[index]["routing_weights"], weights, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(trace[index]["routing_weights"].sum(-1), torch.ones(len(ids)))
    finally:
        for handle in handles:
            handle.remove()

def test_chunked_prefill_and_decode_match_full_reference_and_kv_shape():
    reference, own = create_reference()
    ids = [2, 5, 7, 11, 13, 3]
    kv = own.create_state()
    with torch.inference_mode():
        expected = reference(torch.tensor([ids]), use_cache=False).logits
        actual = torch.cat([own.forward(ids[:2], kv, "prefill"), own.forward(ids[2:5], kv, "prefill"),
                            own.forward(ids[5:], kv, "decode")], dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert kv.length == 6 and kv.keys[0].shape == (1, 2, 6, 16)
    assert kv.nbytes == 2 * 2 * 2 * 6 * 16 * 4
    kv.clear()
    assert kv.length == kv.nbytes == 0

def test_shared_dispatcher_keeps_qwen_normalized_route_algebra():
    reference, own = create_reference()
    ids = [2, 5, 7, 11, 13, 3]
    expected = own.forward(ids, own.create_state(), "prefill")
    own.expert_layer_execute = GPUOnlyDispatcher(own.expert_execute)
    actual = own.forward(ids, own.create_state(), "prefill")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

def test_cancelled_and_invalid_sequences_are_rejected():
    _, own = create_reference()
    cancel = Event()
    cancel.set()
    kv = own.create_state()
    with pytest.raises(InterruptedError, match="cancelled"):
        own.forward([2], kv, "prefill", cancel)
    kv.clear()
    assert not kv.keys and kv.nbytes == 0
    with pytest.raises(ValueError, match="empty"):
        own.forward([], own.create_state(), "prefill")
    with pytest.raises(ValueError, match="native context"):
        own.forward([2] * 65, own.create_state(), "prefill")

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp16_cuda_logits_match_same_weights_transformers():
    reference, own = create_reference("cuda:0", torch.float16)
    ids = [2, 5, 7, 11, 13, 3]
    with torch.inference_mode():
        expected = reference(torch.tensor([ids], device="cuda:0"), use_cache=False).logits.float()
        actual = own.forward(ids, own.create_state(), "prefill")
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
