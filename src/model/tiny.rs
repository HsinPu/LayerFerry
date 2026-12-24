use super::{
    profiles::*,
    safetensors::{Kind, Tensor},
};
use crate::contract::{Error, Result, source};
use serde_json::{Value, json};

pub(super) fn config(cfg: &[u8], generation: &[u8]) -> Result<()> {
    let parse = |bytes: &[u8]| {
        source::parse(bytes)
            .map_err(|_| Error::model("INVALID_HEADER", "invalid Tiny configuration"))
    };
    let c = parse(cfg)?;
    let g = parse(generation)?;
    let t = &c["text_config"];
    let profile = super::config::ModelConfig::tiny();
    profile.validate().map_err(Error::mismatch)?;
    if c["architectures"] != json!(["Qwen4MoeForConditionalGeneration"])
        || c["model_type"] != "qwen4_moe"
        || t["model_type"] != "qwen4_moe_text"
        || t["tie_word_embeddings"] != false
        || t["eos_token_id"] != SEPARATOR
        || t["ple_layer_ids"] != json!([2])
        || t["output_gate_type"] != "sigmoid"
        || t["rope_parameters"]["mrope_section"] != json!([3, 3, 2])
        || g["eos_token_id"] != json!([STOPS[1], STOPS[0]])
    {
        return Err(Error::mismatch("Tiny text or generation profile"));
    }
    for (name, want) in [
        ("hidden_size", profile.hidden),
        ("hc_count", 4),
        ("hc_lowrank", 4),
        ("vocab_size", profile.vocab),
        ("num_hidden_layers", profile.roles.len()),
        ("num_experts", profile.experts),
        ("num_experts_per_tok", profile.top_k),
        ("moe_intermediate_size", 128),
        ("shared_expert_intermediate_size", 128),
        ("linear_num_key_heads", 4),
        ("linear_num_value_heads", 8),
        ("linear_key_head_dim", 32),
        ("linear_value_head_dim", 32),
        ("linear_conv_kernel_dim", 4),
        ("num_attention_heads", profile.heads),
        ("num_key_value_heads", profile.kv_heads),
        ("head_dim", 64),
        ("indexer_n_heads", 4),
        ("indexer_kv_heads", 1),
        ("indexer_head_dim", 128),
        ("indexer_budget", 2048),
        ("indexer_compress_ratio", 4),
        ("ngram_size", 3),
        ("heads_per_ngram", 8),
        ("ple_embed_dim", 16),
        ("split_ngram_parts", 128),
    ] {
        if t[name] != want {
            return Err(Error::mismatch(format!("text_config.{name}")));
        }
    }
    let valid = t["layer_types"].as_array().is_some_and(|v| {
        v.len() == profile.roles.len()
            && v.iter().zip(profile.roles).all(|(x, role)| {
                x == &Value::from(if *role == super::config::Role::Indexed {
                    "indexed_attention"
                } else {
                    "linear_attention"
                })
            })
    });
    if !valid {
        return Err(Error::mismatch("attention schedule"));
    }
    Ok(())
}

pub(crate) const SHARD: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";

pub(super) fn check_geometry(tensors: &[Tensor]) -> Result<()> {
    let mut seen = [false; 128];
    let mut counts = [0usize; 8];
    for t in tensors {
        if let Some(layer) = t.name.strip_prefix("model.language_model.layers.") {
            let n = layer
                .split('.')
                .next()
                .and_then(|x| x.parse::<usize>().ok())
                .filter(|n| *n < 8)
                .ok_or_else(|| Error::mismatch("layer number"))?;
            counts[n] += 1;
        }
        if let Some(suffix) = t.name.strip_prefix(SHARD) {
            let n = suffix
                .strip_suffix(".weight")
                .and_then(|x| x.parse::<usize>().ok())
                .filter(|n| *n < 128)
                .ok_or_else(|| Error::mismatch("PLE shard number"))?;
            if seen[n]
                || suffix != format!("{n}.weight")
                || t.shape != [72, 1]
                || t.kind != Kind::BF16
            {
                return Err(Error::mismatch("PLE shard shape or numbering"));
            }
            seen[n] = true;
        }
    }
    if seen.contains(&false) || counts != [24, 161, 24, 24, 24, 24, 24, 24] || tensors.len() != 398
    {
        return Err(Error::mismatch("incomplete layer or PLE shard set"));
    }
    Ok(())
}
