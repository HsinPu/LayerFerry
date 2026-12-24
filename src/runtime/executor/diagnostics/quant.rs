use super::*;
use crate::runtime::q8_lab::export;
pub(super) use crate::runtime::q8_lab::floats;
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
        export(&fp, &candidate, &bytes).unwrap();
    }
}
