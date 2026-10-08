"""Explicit text schema for Qwen3.8-Flash-Next GGUF (qwen4exp)."""
from __future__ import annotations
import math
from .base import ModelAdapter


class Qwen4ExpAdapter(ModelAdapter):
    architecture = "qwen4exp"
    norm_per_head = True
    norm_topk_prob = True
    rope_default = 10_000_000.0
    tokenizer_files = ModelAdapter.tokenizer_files | {"merges.txt", "vocab.json", "chat_template.jinja"}
    special_tokens = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
    template_kwargs = {"enable_thinking": False}

    def manifest_dimensions(self, metadata):
        dims = super().manifest_dimensions(metadata)
        def positive(key):
            v = metadata.get(self.architecture + "." + key)
            if type(v) is not int or v <= 0:
                raise ValueError(f"Invalid qwen4exp metadata: {key}")
            return v
        mapping = {"ssm_state_size": "ssm.state_size", "ssm_key_heads": "ssm.group_count",
            "ssm_value_heads": "ssm.time_step_rank", "ssm_conv_kernel": "ssm.conv_kernel",
            "ssm_inner_size": "ssm.inner_size", "shared_ff": "expert_shared_feed_forward_length",
            "hc_count": "hyper_connection.count", "hc_low_rank": "hyper_connection.low_rank",
            "full_attention_interval": "full_attention_interval", "rope_dim": "rope.dimension_count",
            "indexer_heads": "attention.indexer.head_count", "indexer_dim": "attention.indexer.key_length",
            "indexer_top_k": "attention.indexer.top_k", "ple_ngram_size": "ple.ngram_size",
            "ple_heads_per_ngram": "ple.heads_per_ngram", "ple_conv_kernel": "ple.conv_kernel",
            "ple_head_dim": "embedding_length_per_layer_input", "ple_eos_id": "ple.eos_token_id"}
        p = {name: positive(key) for name, key in mapping.items()}
        for name,key in (("compress_ratios", "attention.compress_ratios"), ("ple_layers", "ple.layers"),
                ("ple_multipliers", "ple.layer_multipliers"), ("ple_offsets", "ple.head_offsets"),
                ("ple_vocab_sizes", "ple.head_vocab_sizes")):
            value = metadata.get(self.architecture + "." + key)
            if not isinstance(value, list) or any(type(x) is not int or x < 0 for x in value):
                raise ValueError(f"Invalid qwen4exp metadata array: {key}")
            p[name] = list(value)
        p["ple_image_id"] = metadata.get("qwen4exp.ple.image_token_id", p["ple_eos_id"])
        if type(p["ple_image_id"]) is not int or p["ple_image_id"] < 0:
            raise ValueError("Invalid PLE image token ID")
        if (p["hc_count"] <= 1 or p["ssm_value_heads"] % p["ssm_key_heads"]
                or p["ssm_inner_size"] != p["ssm_value_heads"] * p["ssm_state_size"]
                or p["rope_dim"] % 2 or p["rope_dim"] > min(dims["head_dim"],p["indexer_dim"])):
            raise ValueError("Inconsistent qwen4exp GDN/HC/RoPE geometry")
        if len(p["compress_ratios"]) != dims["n_layers"]:
            raise ValueError("QSA compress ratios must describe every layer")
        for layer,ratio in enumerate(p["compress_ratios"]):
            if ((layer+1) % p["full_attention_interval"] == 0) != (ratio > 0):
                raise ValueError("QSA compress ratios disagree with recurrent layer schedule")
            if ratio and p["indexer_top_k"] % ratio:
                raise ValueError("QSA token budget must divide into whole blocks")
        if (len(p["ple_layers"]) != 1 or not 0 <= p["ple_layers"][0] < dims["n_layers"]
                or p["compress_ratios"][p["ple_layers"][0]] != 0 or not 2 <= p["ple_ngram_size"] <= 8):
            raise ValueError("Expected one PLE module on a recurrent layer")
        heads = (p["ple_ngram_size"]-1) * p["ple_heads_per_ngram"]
        if (heads*p["ple_head_dim"] != dims["n_embd"] or len(p["ple_multipliers"]) != p["ple_ngram_size"]
                or len(p["ple_offsets"]) != heads or len(p["ple_vocab_sizes"]) != heads
                or any(not 0 < x < 2**64 for x in p["ple_multipliers"])):
            raise ValueError("Inconsistent PLE hash/table geometry")
        end=0
        for offset,size in zip(p["ple_offsets"],p["ple_vocab_sizes"]):
            if offset != end or size <= 0:
                raise ValueError("PLE head ranges must be positive, contiguous and nonoverlapping")
            end=offset+size
        p["ple_table_rows"] = (end+255)//256*256
        dims["architecture_params"] = p
        return dims

    def tensor_shapes(self, dims, vocab_size):
        h,f,e = dims["n_embd"],dims["n_ff"],dims["n_experts"]
        p=dims["architecture_params"]
        hc,lr = h*p["hc_count"],p["hc_low_rank"]
        expected={"token_embd.weight": (vocab_size,h), "output.weight": (vocab_size,h),
            "output_hc_norm.weight": (hc,), "output_hc_down.weight": (lr,hc),
            "output_hc_up.weight": (hc,lr),
            "per_layer_token_embd.weight": (p["ple_table_rows"],p["ple_head_dim"])}
        s,nk,nv = p["ssm_state_size"],p["ssm_key_heads"],p["ssm_value_heads"]
        for layer in range(dims["n_layers"]):
            b=f"blk.{layer}."
            for module in ("hc_attn", "hc_ffn"):
                expected.update({b+module+"_norm.weight": (hc,),b+module+"_down.weight": (lr,hc),
                    b+module+"_up.weight": (hc,lr),b+module+"_inject.weight": (p["hc_count"],hc)})
            expected.update({b+"ffn_gate_inp.weight": (e,h),b+"ffn_gate_exps.weight": (e,f,h),
                b+"ffn_up_exps.weight": (e,f,h),b+"ffn_down_exps.weight": (e,h,f),
                b+"ffn_gate_inp_shexp.weight": (h,),b+"ffn_gate_shexp.weight": (p["shared_ff"],h),
                b+"ffn_up_shexp.weight": (p["shared_ff"],h),b+"ffn_down_shexp.weight": (h,p["shared_ff"])})
            if p["compress_ratios"][layer]:
                d,q,k=dims["head_dim"],dims["n_heads"],dims["n_kv_heads"]
                expected.update({b+"attn_q.weight": (q*d*2,h),b+"attn_k.weight": (k*d,h),
                    b+"attn_v.weight": (k*d,h),b+"attn_output.weight": (h,q*d),
                    b+"attn_q_norm.weight": (d,),b+"attn_k_norm.weight": (d,),
                    b+"indexer.q_proj.weight": (p["indexer_heads"]*p["indexer_dim"],h),
                    b+"indexer.k_proj.weight": (p["indexer_dim"],h),
                    b+"indexer.q_norm.weight": (p["indexer_dim"],),b+"indexer.k_norm.weight": (p["indexer_dim"],)})
            else:
                channels=s*(2*nk+nv)
                expected.update({b+"attn_qkv.weight": (channels,h),b+"attn_gate.weight": (s*nv,h),
                    b+"ssm_alpha.weight": (nv,h),b+"ssm_beta.weight": (nv,h),b+"ssm_a": (nv,),
                    b+"ssm_dt.bias": (nv,),b+"ssm_norm.weight": (s,),
                    b+"ssm_conv1d.weight": (channels,p["ssm_conv_kernel"]),b+"ssm_out.weight": (h,s*nv)})
            if layer in p["ple_layers"]:
                expected.update({b+"ple_key.weight": (hc,h),b+"ple_value.weight": (h,h),
                    b+"ple_norm_key.weight": (hc,),b+"ple_norm_query.weight": (hc,),
                    b+"ple_norm_conv.weight": (hc,),b+"ple_conv1d.weight": (hc,p["ple_conv_kernel"])})
        return expected

    def validate_model_config(self, config, manifest):
        if config.get("model_type") != "qwen4_exp":
            raise ValueError("Expected official qwen4_exp sidecar")
        text=config.get("text_config", {})
        super().validate_model_config(text,manifest)
        for key,expected in (("num_key_value_heads",manifest.n_kv_heads), ("head_dim",manifest.head_dim),
                ("moe_intermediate_size",manifest.n_ff), ("vocab_size",manifest.vocab_size),
                ("max_position_embeddings",manifest.n_ctx)):
            if text.get(key) != expected:
                raise ValueError(f"Flash-Next sidecar disagrees with GGUF: {key}")
        if text.get("hidden_act") != "silu" or text.get("attention_bias", False):
            raise ValueError("Unsupported Flash-Next activation or attention bias")
        if not math.isclose(text.get("rms_norm_eps",0),manifest.rms_eps,rel_tol=1e-6):
            raise ValueError("Flash-Next RMS epsilon disagrees with GGUF")
        p=manifest.architecture_params
        for key,param in (("hc_count","hc_count"), ("hc_lowrank","hc_low_rank"),
                ("linear_key_head_dim","ssm_state_size"),("linear_value_head_dim","ssm_state_size"),
                ("linear_num_key_heads","ssm_key_heads"),("linear_num_value_heads","ssm_value_heads"),
                ("linear_conv_kernel_dim","ssm_conv_kernel"),("shared_expert_intermediate_size","shared_ff"),
                ("indexer_budget","indexer_top_k"),("indexer_n_heads","indexer_heads"),
                ("indexer_head_dim","indexer_dim"),("ngram_size","ple_ngram_size"),
                ("heads_per_ngram","ple_heads_per_ngram"),("ple_conv_kernel_size","ple_conv_kernel")):
            if text.get(key)!=p[param]:
                raise ValueError(f"Flash-Next sidecar geometry disagrees with GGUF: {key}")
        if text.get("ple_layer_ids") != [layer+1 for layer in p["ple_layers"]]:
            raise ValueError("Flash-Next sidecar PLE layer IDs disagree with GGUF")
        schedule=["full_attention" if ratio else "linear_attention" for ratio in p["compress_ratios"]]
        if text.get("layer_types")!=schedule or text.get("output_gate_type")!="sigmoid":
            raise ValueError("Unsupported Flash-Next layer schedule or output gate")
        rope=text.get("rope_parameters", {})
        if (rope.get("rope_type")!="default" or not math.isclose(rope.get("rope_theta",0),manifest.rope_base)
                or not math.isclose(rope.get("partial_rotary_factor",0)*manifest.head_dim,p["rope_dim"])):
            raise ValueError("Unsupported Flash-Next rotary scaling")

    def capabilities(self):
        return {**super().capabilities(), "experimental": True}

    def create_model(self, store, device, expert_execute, model_config, *, expert_layer_execute=None):
        from layerferry.models.qwen4_exp import Qwen4ExpModel
        return Qwen4ExpModel(store,device,expert_execute,expert_layer_execute=expert_layer_execute)
