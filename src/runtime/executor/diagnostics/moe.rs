use super::*;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_moe_stream() {
    use crate::contract::identity::{hash, hex};
    use std::io::Read;
    let engine = load();
    if std::env::var("LF_MOE_STREAM").as_deref() != Ok("1") {
        for layer in 0..8 {
            engine.graph.probe_moe(layer, &[0.; 8]).unwrap();
        }
        return;
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((8 << 20) + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 8 << 20);
    let cases = engine.graph.moe_stations(&bytes).unwrap();
    let result = serde_json::json!({"receipt":{"model":engine.model_id(),"layout":engine.layout,"input":hex(&hash(&bytes))},"cases":cases});
    println!("LFMOE1:{result}");
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_moe_late_failure_retries() {
    let mut engine = load();
    engine.graph.break_shared_gate();
    let good = load();
    let mut state = Sequence::default();
    state
        .commit_span(0, 1, |s| good.graph.row(42, s, None))
        .unwrap();
    let before = state.clone();
    let err = state
        .commit_span(1, 2, |s| {
            good.graph.row(59, s, None)?;
            engine.graph.row_with_moe(76, s, None, |i, x| {
                if i == 7 {
                    engine.graph.probe_moe(i, &[1.; 8])
                } else {
                    engine.graph.probe_moe(i, x)
                }
            })
        })
        .unwrap_err();
    assert_eq!(err.code, "NONFINITE");
    assert_eq!(err.reason, "row 2 layer 7: shared gate logit");
    super::state::compare(&before, &state);
    state
        .commit_span(1, 2, |s| {
            good.graph.row(59, s, None)?;
            good.graph.row(76, s, None)
        })
        .unwrap();
    let mut cold = Sequence::default();
    for id in [42, 59, 76] {
        good.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
}
