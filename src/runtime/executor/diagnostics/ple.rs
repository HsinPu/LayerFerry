use super::*;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_ple_torn_table_rolls_back() {
    let mut bad = load();
    bad.graph.truncate_ple();
    let clean = load();
    let mut state = Sequence::default();
    state
        .commit_span(0, 1, |s| clean.graph.row(7, s, None))
        .unwrap();
    let before = state.clone();
    let err = state
        .commit_span(1, 2, |s| {
            clean.graph.row(0, s, None)?;
            bad.graph.row(42, s, None)
        })
        .expect_err("truncated PLE accepted");
    assert_eq!(err.code, "KERNEL_FAILED");
    assert_eq!(err.reason, "row 2 layer 1: invalid PLE table length");
    super::state::compare(&before, &state);
    state
        .commit_span(1, 2, |s| {
            clean.graph.row(0, s, None)?;
            clean.graph.row(42, s, None)
        })
        .unwrap();
    let mut cold = Sequence::default();
    for id in [7, 0, 42] {
        clean.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_ple_convolution_retry() {
    let mut bad = load();
    bad.graph.poison_ple();
    let clean = load();
    let ids = [7, 0, 42, 248046, 11, 248044, 0, 248319, 9, 42];
    let mut state = Sequence::default();
    state
        .commit_span(0, 9, |s| {
            for &id in &ids[..9] {
                clean.graph.row(id, s, None)?;
            }
            Ok(())
        })
        .unwrap();
    let before = state.clone();
    let err = state
        .commit_span(9, 1, |s| bad.graph.row(42, s, None))
        .unwrap_err();
    assert_eq!(err.code, "NONFINITE");
    assert_eq!(err.reason, "row 9 layer 1: PLE convolution");
    super::state::compare(&before, &state);
    state
        .commit_span(9, 1, |s| clean.graph.row(42, s, None))
        .unwrap();
    let mut cold = Sequence::default();
    for id in ids {
        clean.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
}

#[test]
#[ignore = "requires pinned Tiny files; use check_ple_stages.py for external operands"]
fn y07_ple_stream() {
    use crate::contract::identity::{hash, hex};
    use std::io::Read;
    let mut engine = load();
    if std::env::var("LF_PLE_STREAM").as_deref() != Ok("1") {
        let mut s = Sequence::default();
        for id in [7, 0, 42] {
            engine.graph.row(id, &mut s, None).unwrap();
        }
        return;
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((1 << 20) + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 1 << 20);
    let mut data = engine.graph.ple_stream(&bytes).unwrap();
    data["receipt"] = serde_json::json!({"model":engine.model_id(),"layout":engine.layout,"input":hex(&hash(&bytes))});
    println!("LFPLE1:{data}");
}
