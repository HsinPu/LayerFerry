//! Fixed Tiny routed-down projection experiment. No public inference switch.
use crate::{Request, Result, TinyEngine};
fn series(n: u32) -> Vec<u32> {
    (0..n).map(|i| (17 * i + 42) % 8192).collect()
}
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn workstation_q8() -> Result<()> {
    let root = std::env::current_dir()
        .map_err(crate::Error::write)?
        .join("models/Tiny-Qwen4");
    let fp = TinyEngine::load(&root)?;
    let mut mixed = TinyEngine::load(&root)?;
    mixed.enable_q8()?;
    let bytes: Vec<_> = mixed.graph.packed_layers().flatten().copied().collect();
    export(&fp, &mixed, &bytes)
}
impl TinyEngine {
    pub(crate) fn enable_q8(&mut self) -> Result<()> {
        let layout = self.graph.quantize_down(&self.raw_id)?;
        self.layout = layout;
        let old = 8 * 32 * 8 * 128 * 4;
        self.budget.fp32_bytes -= old;
        self.budget.resident_bytes =
            self.budget.resident_bytes - old + 8 * crate::model::quant::layout::LAYER_BYTES as u64;
        Ok(())
    }
}

pub(crate) fn export(fp: &TinyEngine, mixed: &TinyEngine, bytes: &[u8]) -> Result<()> {
    use crate::cpu::quant::q8_0::expand;
    use serde_json::json;
    let mut decoded = Vec::new();
    let x: [f32; 128] = std::array::from_fn(|i| (((17 * i + 3) % 31) as f32 - 15.) / 16.);
    let mut matvec = Vec::new();
    for layer in mixed.graph.packed_layers() {
        for i in 0..32 {
            let down = expand(layer, i)?;
            matvec.push(crate::cpu::project::<8>(&down, &x));
            decoded.extend(down);
        }
    }
    let mut rows = Vec::new();
    for ids in [vec![42], vec![7, 0, 42], series(32), series(39)] {
        let req = Request {
            trace: true,
            ..Request::new(&ids, 0)
        };
        let a = fp.generate(req)?;
        let b = mixed.generate(req)?;
        let routes: Vec<_> = a
            .trace
            .ok_or_else(|| crate::Error::compute("missing FP32 trace"))?
            .layers
            .iter()
            .map(|l| l.experts)
            .collect();
        rows.push(json!({"ids":ids,"trace":b.trace,"logits":floats(&b.logits),
            "fp32_logits":floats(&a.logits),"fp32_routes":routes}));
    }
    let greedy = mixed.generate(Request::new(&series(32), 8))?;
    use std::io::Write;
    writeln!(std::io::stdout().lock(),
        "LFQ8:{}",
        json!({"model":mixed.model_id(),"layout":mixed.layout,"fp32":fp.layout,
        "matvec":matvec,"packed":hex(bytes),"decoded":floats(&decoded),"rows":rows,"generated":greedy.generated_ids,
        "resident":mixed.budget.resident_bytes,"fp32_resident":fp.budget.resident_bytes})
    ).map_err(crate::Error::write)
}
fn hex(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(2 * data.len());
    for b in data {
        write!(text, "{b:02x}").unwrap();
    }
    text
}
pub(crate) fn floats(x: &[f32]) -> String {
    hex(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}
