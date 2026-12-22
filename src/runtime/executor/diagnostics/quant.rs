use super::*;
mod long;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y11_mixed_graph() {
    let fp = load();
    let mut candidate = load();
    let prompt = series(32);
    candidate.enable_q8().unwrap();
    assert_eq!(candidate.model_id(), fp.model_id());
    assert_eq!(
        candidate.layout,
        "93970b45353bb938341db0f3f373790b6da888dbc80f886c88d9b1c4a5122b1b"
    );
    assert_ne!(candidate.layout, fp.layout);
    let req = Request {
        trace: true,
        ..Request::new(&prompt, 0)
    };
    let base = fp.generate(req).unwrap();
    let result = candidate.generate(req).unwrap();
    assert_eq!(result.quant_layout_digest, candidate.layout);
    assert_eq!(result.processed, 32);
    assert_eq!(result.logits.len(), 248320);
    assert_ne!(base.logits, result.logits);
    assert_eq!(base.logits, fp.generate(req).unwrap().logits);
    let before = candidate.budget.resident_bytes;
    assert!(candidate.enable_q8().is_err());
    assert_eq!(before, candidate.budget.resident_bytes);
    let bytes: Vec<u8> = candidate.graph.packed_layers().flatten().copied().collect();
    assert_eq!(bytes.len(), 278528);
    let reject = |data: &[u8]| {
        crate::model::quant::layout::verified(
            &candidate.raw_id,
            &crate::contract::identity::hash(data),
        )
        .is_err()
    };
    let mut damaged = bytes.clone();
    damaged[34 + 2] ^= 1;
    assert!(reject(&damaged));
    damaged.clone_from(&bytes);
    damaged.rotate_left(crate::model::quant::layout::LAYER_BYTES);
    assert!(reject(&damaged));
    if std::env::var("LF_Y11").as_deref() == Ok("1") {
        export(&fp, &candidate, &bytes);
    }
}

impl TinyEngine {
    pub(super) fn enable_q8(&mut self) -> Result<()> {
        let layout = self.graph.quantize_down(&self.raw_id)?;
        self.layout = layout;
        let old = 8 * 32 * 8 * 128 * 4;
        self.budget.fp32_bytes -= old;
        self.budget.resident_bytes =
            self.budget.resident_bytes - old + 8 * crate::model::quant::layout::LAYER_BYTES as u64;
        Ok(())
    }
}

fn export(fp: &TinyEngine, mixed: &TinyEngine, bytes: &[u8]) {
    use crate::cpu::quant::q8_0::expand;
    use serde_json::json;
    let mut decoded = Vec::new();
    let x: [f32; 128] = std::array::from_fn(|i| (((17 * i + 3) % 31) as f32 - 15.) / 16.);
    let mut matvec = Vec::new();
    for layer in mixed.graph.packed_layers() {
        for i in 0..32 {
            let down = expand(layer, i).unwrap();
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
        let a = fp.generate(req).unwrap();
        let b = mixed.generate(req).unwrap();
        let routes: Vec<_> = a.trace.unwrap().layers.iter().map(|l| l.experts).collect();
        rows.push(json!({"ids":ids,"trace":b.trace,"logits":floats(&b.logits),
            "fp32_logits":floats(&a.logits),"fp32_routes":routes}));
    }
    let greedy = mixed.generate(Request::new(&series(32), 8)).unwrap();
    println!(
        "LFQ8:{}",
        json!({"model":mixed.model_id(),"layout":mixed.layout,"fp32":fp.layout,
        "matvec":matvec,"packed":hex(bytes),"decoded":floats(&decoded),"rows":rows,"generated":greedy.generated_ids,
        "resident":mixed.budget.resident_bytes,"fp32_resident":fp.budget.resident_bytes})
    );
}
fn hex(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(2 * data.len());
    for b in data {
        write!(text, "{b:02x}").unwrap();
    }
    text
}
pub(super) fn floats(x: &[f32]) -> String {
    hex(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}
