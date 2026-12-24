//! Lab only: repack immutable, pinned Tiny bytes. Never read a station trace.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};
type Result<T> = std::result::Result<T, String>;
const GDN: [&str; 9] = [
    "in_proj_qkv.weight",
    "in_proj_a.weight",
    "in_proj_b.weight",
    "in_proj_z.weight",
    "conv1d.weight",
    "A_log",
    "dt_bias",
    "norm.weight",
    "out_proj.weight",
];
const QSA: [&str; 9] = [
    "k_proj.weight",
    "v_proj.weight",
    "k_norm.weight",
    "indexer.index_qk_proj.weight",
    "indexer.q_layernorm.weight",
    "indexer.k_layernorm.weight",
    "q_proj.weight",
    "q_norm.weight",
    "o_proj.weight",
];
const MOE: [&str; 7] = [
    "gate.weight",
    "experts.gate_up_proj",
    "experts.down_proj",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
    "shared_expert_gate.weight",
];
const ATTN_PINS: [&str; 8] = [
    "bb2e4db439e159ff4d1e538317c504b250b29c28ed3c609e9ae5da12bb264c3b",
    "9851f459120b106126242bd2f7010d02dc5cdb0e0e5174da867617d8844fc465",
    "7abeb8bdee496b4f510a3fc347b8d6fca2964ed27780fd58c7a0002d71bc3339",
    "0f32302b1a3db5ba047f03d56ec572c8349661e5e80e92812747138cc57cba4b",
    "45fc868c291f62962848972bd66364fd60c5dcebcaad06ec79c6465bb3526782",
    "070c19018b25496ef26ac8a01df1aa58a120dd22325067b38f83f2d9969ad443",
    "eb5384da9162b0d2fea434de30084b4c273bb0370278fc8f5d079469c8eefbf9",
    "199b104858665fe7a044f8cc46fb6098e3be0658657e1bdc2b639cd8165d70eb",
];
const MOE_PINS: [&str; 8] = [
    "401f15c629a60d068b648ceafe72a5d125c7d91aaf1668730cb2fd4d272a4aff",
    "eb516ef5a80917753c03be83a9048bf8b6c4fec60fafc7cdfbde268b87c738f4",
    "7951c065db6d4b7d272020f78b0210cb886ad9b263b8dfba30091ffe7256dc14",
    "d174f9a3128ab69a6e8a15a6533f3d49831131d21d4d278f8b0ade2e285fef76",
    "3838b39dda0cf625b26cbbde3f3a02e039ffd9a52f87698ccf69bb4a5ef76e2a",
    "78bc83dc1f315cb76278131cd107fefc2302dce4f5bff4f2951b3419597e7afc",
    "4a3549f1fc046ba441b7810f7fd14f685f1f047df8f5a2eb2f946f0df49b956d",
    "b6db036c7ea9b495fedb7526de1825a6bdc1d73ea43368f3bb50ccde09620b32",
];
fn verify(b: &[u8], len: usize, pin: &str) -> Result<()> {
    if b.len() != len || format!("{:x}", Sha256::digest(b)) != pin {
        return Err("Tiny graph source or layout mismatch".into());
    }
    Ok(())
}
fn source(name: &str, len: usize, pin: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(Path::new("models/Tiny-Qwen4").join(name))
        .and_then(|f| f.take(len as u64 + 1).read_to_end(&mut buf))
        .map_err(|e| e.to_string())?;
    verify(&buf, len, pin)?;
    Ok(buf)
}
struct Table<'a> {
    header: Value,
    bytes: &'a [u8],
}
impl Table<'_> {
    fn raw(&self, name: &str) -> Result<&[u8]> {
        let key = if name == "lm_head.weight" {
            name.to_owned()
        } else {
            format!("model.language_model.{name}")
        };
        let offsets = &self.header[key]["data_offsets"];
        let lo = offsets[0].as_u64().ok_or("missing tensor")? as usize;
        let hi = offsets[1].as_u64().ok_or("missing tensor")? as usize;
        self.bytes.get(lo..hi).ok_or_else(|| "tensor bounds".into())
    }
    fn expand(&self, to: &mut Vec<u8>, name: &str) -> Result<()> {
        let (words, tail) = self.raw(name)?.as_chunks::<2>();
        if !tail.is_empty() {
            return Err("invalid BF16".into());
        }
        for &[a, b] in words {
            to.extend_from_slice(&[0, 0, a, b]);
        }
        Ok(())
    }
    fn model(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for key in [
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
        ] {
            out.extend_from_slice(self.raw(&format!("layers.1.ple.ple_embedding.{key}"))?);
        }
        for key in ["embed_tokens.weight", "lm_head.weight"] {
            out.extend_from_slice(self.raw(key)?);
        }
        for i in 0..128 {
            out.extend_from_slice(self.raw(&format!(
                "layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            ))?);
        }
        for i in 0..17 {
            let name = if i == 16 {
                "hyper_connection_mixer".to_owned()
            } else {
                format!(
                    "layers.{}.{}_hyper_connection",
                    i / 2,
                    if i % 2 == 0 { "attn" } else { "mlp" }
                )
            };
            for k in [
                "hc_norm",
                "input_mix_weight_down",
                "input_mix_weight_up",
                "block_inject_weight",
            ] {
                if i == 16 && k == "block_inject_weight" {
                    out.extend_from_slice(&[0; 512]);
                } else {
                    self.expand(&mut out, &format!("{name}.{k}.weight"))?;
                }
            }
        }
        for k in [
            "key_proj",
            "value_proj",
            "norm_key",
            "norm_query",
            "norm_conv",
            "conv1d",
        ] {
            self.expand(&mut out, &format!("layers.1.ple.{k}.weight"))?;
        }
        verify(
            &out,
            7996696,
            "2280236aca86b2d0ed21294649a66a115a2398fbb0a82b6a1596f62517497192",
        )?;
        Ok(out)
    }
}
// This cubin is not a generic inference backend. Reject incompatible ABI inputs
// before opening the weights or allocating any model buffers.
fn admit(config: &Value, cc: (i32, i32)) -> Result<()> {
    let text = &config["text_config"];
    if cc != (7, 5)
        || config["model_type"] != "qwen4_moe"
        || text["hidden_size"] != 8
        || text["num_hidden_layers"] != 8
        || text["vocab_size"] != 248320
        || text["dtype"] != "bfloat16"
    {
        return Err("unsupported Tiny graph architecture, shape, precision or device".into());
    }
    Ok(())
}
pub(crate) fn load(cc: (i32, i32)) -> Result<Vec<Vec<u8>>> {
    let config = source(
        "config.json",
        3254,
        "d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81",
    )?;
    admit(
        &serde_json::from_slice(&config).map_err(|e| e.to_string())?,
        cc,
    )?;
    source(
        "generation_config.json",
        201,
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    )?;
    let raw = source(
        "model.safetensors",
        10944512,
        "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f",
    )?;
    // Exact source hash and length checked before reading the known header.
    let end = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let table = Table {
        header: serde_json::from_slice(&raw[8..end]).map_err(|e| e.to_string())?,
        bytes: &raw[end..],
    };
    let mut blocks = vec![table.model()?];
    for i in 0..8 {
        let (kind, keys, n) = if i % 4 == 3 {
            ("self_attn", QSA, 128512)
        } else {
            ("linear_attn", GDN, 41664)
        };
        let mut a = Vec::new();
        let mut m = Vec::new();
        for k in keys {
            table.expand(&mut a, &format!("layers.{i}.{kind}.{k}"))?;
        }
        for k in MOE {
            table.expand(&mut m, &format!("layers.{i}.mlp.{k}"))?;
        }
        verify(&a, n, ATTN_PINS[i])?;
        verify(&m, 406560, MOE_PINS[i])?;
        // The station ABI reserves space for 73 synthetic inputs. The graph
        // build reads only the live device pointer and this padding stays zero.
        m.resize(406560 + 73 * 32, 0);
        blocks.push(a);
        blocks.push(m);
    }
    Ok(blocks)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_incompatible_layout() {
        let cfg = serde_json::json!({"model_type":"qwen4_moe","text_config":{"hidden_size":8,"num_hidden_layers":8,"vocab_size":248320,"dtype":"bfloat16"}});
        assert!(admit(&cfg, (7, 5)).is_ok());
        assert!(admit(&cfg, (7, 0)).is_err());
        for (key, v) in [
            ("hidden_size", serde_json::json!(16)),
            ("num_hidden_layers", serde_json::json!(9)),
            ("vocab_size", serde_json::json!(0)),
            ("dtype", serde_json::json!("q8")),
        ] {
            let mut bad = cfg.clone();
            bad["text_config"][key] = v;
            assert!(admit(&bad, (7, 5)).is_err());
        }
        let mut bad = cfg;
        bad["model_type"] = serde_json::json!("other");
        assert!(admit(&bad, (7, 5)).is_err());
    }
    #[test]
    fn wrong_length_and_digest() {
        assert!(verify(&[], 1, "invalid").is_err());
        assert!(verify(&[0], 1, "invalid").is_err());
    }
    #[test]
    #[ignore = "fixed Tiny sources"]
    fn all_graph_weights() {
        assert_eq!(load((7, 5)).unwrap().len(), 17);
    }
}
