use super::{
    profiles::CSV_HASH,
    safetensors::{Kind, Tensor},
    tiny::SHARD,
};
use crate::contract::{
    Error, Result,
    identity::{Hash, hash, hex},
};
use std::fmt::Write;

pub(crate) const HEADER: &str =
    "source_key,dtype,shape,start_byte,end_byte,role,layer,transform,sha256\n";
pub(super) fn role(key: &str) -> Result<&'static str> {
    match key {
        k if k.starts_with("model.visual.") => Ok("vision"),
        k if k.starts_with("mtp.") => Ok("mtp"),
        k if k.starts_with("model.language_model.") || k == "lm_head.weight" => Ok("text"),
        _ => Err(Error::mismatch("unknown tensor family")),
    }
}
pub(super) fn transform(t: &Tensor, role: &str) -> &'static str {
    let k = t.name.as_str();
    if role != "text" {
        "inactive"
    } else if t.kind == Kind::I64 {
        "keep_i64"
    } else if k.starts_with(SHARD) {
        "lookup_bf16"
    } else if k.ends_with("linear_attn.norm.weight") {
        "direct_gamma"
    } else if k.ends_with("norm.weight") || k.contains(".ple.norm_") {
        "one_plus_gamma"
    } else if k.ends_with("linear_attn.A_log") {
        "neg_exp"
    } else if k.ends_with("experts.gate_up_proj") {
        "split_gate_up"
    } else if k.ends_with("experts.down_proj") {
        "expert_down"
    } else {
        "expand_fp32"
    }
}
pub(super) fn row(out: &mut String, t: &Tensor, digest: &Hash) -> Result<()> {
    let role = role(&t.name)?;
    let layer = t
        .name
        .strip_prefix("model.language_model.layers.")
        .and_then(|s| s.split('.').next())
        .unwrap_or("");
    let shape = t
        .shape
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("x");
    writeln!(
        out,
        "{},{:?},{shape},{},{},{role},{layer},{},{}",
        t.name,
        t.kind,
        t.span.start,
        t.span.end,
        transform(t, role),
        hex(digest)
    )
    .expect("write to String");
    Ok(())
}

pub(crate) fn compare(derived: &str, provided: Option<&[u8]>) -> Result<Hash> {
    let mismatch = || Error::model("DIGEST_MISMATCH", "inventory SHA-256");
    if let Some(csv) = provided {
        if !csv.is_ascii() {
            return Err(mismatch());
        }
        let lf = std::str::from_utf8(csv)
            .map_err(|_| mismatch())?
            .replace("\r\n", "\n");
        if hex(&hash(lf.as_bytes())) != CSV_HASH {
            return Err(mismatch());
        }
        if derived != lf {
            for (i, (a, b)) in derived.lines().zip(lf.lines()).enumerate() {
                if a != b {
                    if a.rsplit_once(',').map(|v| v.0) != b.rsplit_once(',').map(|v| v.0) {
                        return Err(Error::mismatch(format!(
                            "inventory structure row {}",
                            i + 1
                        )));
                    }
                    return Err(Error::model(
                        "DIGEST_MISMATCH",
                        format!("tensor digest row {}", i + 1),
                    ));
                }
            }
            return Err(Error::mismatch("inventory row count"));
        }
    }
    let digest = hash(derived.as_bytes());
    if hex(&digest) != CSV_HASH {
        return Err(mismatch());
    }
    Ok(digest)
}
