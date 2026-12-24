//! CPU loader observations before role-specific mathematical transforms.
use super::{ModelReader, Weights, inventory, safetensors::Tensor};
use crate::{
    Error, Result,
    contract::{
        Clock,
        identity::{hash, hex},
    },
    planner::WeightBudget,
    qwen4::Qwen4Graph,
    storage::Tracker,
};
use serde_json::{Value, json};
use std::io::Write;
fn strides(t: &Tensor, mut step: u64) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    for &n in t.shape.iter().rev() {
        out.push(step);
        step = step
            .checked_mul(n)
            .ok_or_else(|| Error::compute("stride overflow"))?;
    }
    out.reverse();
    Ok(out)
}
pub(super) fn record(
    log: &mut Vec<Value>,
    t: &Tensor,
    bytes: &[u8],
    width: u64,
    offset: usize,
) -> Result<()> {
    let role = inventory::role(&t.name)?;
    let mut parts = Vec::new();
    let transform = inventory::transform(t, role);
    if matches!(transform, "split_gate_up" | "expert_down") {
        let (blocks, tail) = bytes.as_chunks::<4096>();
        if !tail.is_empty() {
            return Err(Error::compute("partial expert view"));
        }
        for (i, block) in blocks.iter().enumerate() {
            parts.push(json!([i * 2048, i * 4096, hex(&hash(block))]));
        }
    }
    let allocation = if transform == "lookup_bf16" {
        "ple_table"
    } else {
        t.name.as_str()
    };
    log.push(json!({"key":t.name,"source":[t.span.start,t.span.end],"shape":t.shape,"source_stride":strides(t,if width==8{8}else{2})?,"destination_stride":strides(t,width)?,"transform":transform,"allocation":allocation,"offset":offset,"bytes":bytes.len(),"digest":hex(&hash(bytes)),"parts":parts}));
    Ok(())
}
pub(super) fn expanded(log: &mut Vec<Value>, t: &Tensor, out: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(out));
    for v in out {
        if v.to_bits() & 65535 != 0 {
            return Err(Error::compute("inexact BF16 expansion"));
        }
        bytes.extend(v.to_le_bytes());
    }
    record(log, t, &bytes, 4, 0)
}
#[doc(hidden)]
pub fn workstation_views() -> Result<()> {
    let clock = Clock::verify();
    let tracker = Tracker::default();
    let mut log = Vec::new();
    let result = {
        let root = std::env::current_dir()
            .map_err(Error::write)?
            .join("models/Tiny-Qwen4");
        let model = ModelReader::inspect(&root, &tracker, &clock)?.verify(None, &clock)?;
        let budget = WeightBudget::tiny(&model)?;
        let mut weights = Weights::new(&model, &clock, budget.resident_bytes)?;
        weights.audit = Some(&mut log);
        let _graph = Qwen4Graph::load(weights)?;
        json!({"format":"safetensors","stage":"cpu-load-before-transform","model":hex(&model.id),"layout":hex(&model.layout()),"inventory":model.inventory,"resident":budget.resident_bytes,"views":log})
    };
    if tracker.snapshot() != [0; 4] {
        return Err(Error::compute("live Y06 leases"));
    }
    writeln!(std::io::stdout().lock(), "{result}").map_err(Error::write)
}
