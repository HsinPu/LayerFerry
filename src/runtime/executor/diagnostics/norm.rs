//! Y07: the real output projection must not silently normalize overflow to zero.
use super::*;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_norm_rejects_finite_square_overflow_before_projection() {
    let engine = load();
    let mut x = [1.; 32];
    x[17] = 1.0e25;
    let mut trace = RowTrace {
        hidden: [-9.; 8],
        ..Default::default()
    };
    let err = engine
        .graph
        .project(&x, Some(&mut trace))
        .expect_err("finite input overflow was silently projected");
    assert_eq!(err.code, "NONFINITE");
    assert!(
        err.reason.contains("hc_norm") && err.reason.contains("group 2"),
        "{}",
        err.reason
    );
    assert_eq!(trace.hidden, [-9.; 8]);
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_norm_embeddings_cannot_poison_the_previous_commit() {
    let mut engine = load();
    let mut state = Sequence::default();
    let ids = [0, 42, 248319];
    state
        .commit_span(0, 3, |st| {
            for id in ids {
                engine.graph.row(id, st, None)?;
            }
            Ok(())
        })
        .unwrap();
    let before = state.clone();
    let err = state
        .commit_span(3, 1, |st| engine.graph.row(248320, st, None))
        .unwrap_err();
    assert_eq!(err.argument, Some("--ids"));
    assert_eq!(err.outer_exit, 2);
    super::state::compare(&before, &state);
    engine.graph.test_embedding()[42 * 8] = 1.0e25;
    let error = state
        .commit_span(3, 1, |st| engine.graph.row(42, st, None))
        .expect_err("nonfinite RMS energy was committed");
    assert_eq!(error.code, "NONFINITE");
    assert!(
        error
            .reason
            .starts_with("row 3 layer 0: hc_norm: RMSNorm group 0"),
        "{}",
        error.reason
    );
    super::state::compare(&before, &state);
    engine.graph.test_embedding().pop();
    let error = state
        .commit_span(3, 1, |st| engine.graph.row(248319, st, None))
        .expect_err("truncated embedding accepted");
    assert_eq!(error.code, "KERNEL_FAILED");
    assert!(error.reason.contains("embedding"));
    super::state::compare(&before, &state);
    let clean = load();
    state
        .commit_span(3, 1, |st| clean.graph.row(42, st, None))
        .unwrap();
    let mut cold = Sequence::default();
    for id in [0, 42, 248319, 42] {
        clean.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
}

#[test]
#[ignore = "requires pinned Tiny files; frozen operands supplied by check_norm.py"]
fn y07_norm_station_stream() {
    use crate::contract::identity::{hash, hex};
    use std::io::Read;
    let mut engine = load();
    if std::env::var("LF_NORM_STREAM").as_deref() != Ok("1") {
        engine.graph.probe_norm(None).unwrap();
        return;
    }
    let mut packet = vec![];
    std::io::stdin()
        .lock()
        .take((4 << 20) + 1)
        .read_to_end(&mut packet)
        .unwrap();
    assert!(!packet.is_empty() && packet.len() <= 4 << 20);
    let mut report = engine.graph.probe_norm(Some(&packet)).unwrap();
    report["receipt"] = serde_json::json!({"model":engine.model_id(),"layout":engine.layout,
        "input":hex(&hash(&packet)),"ids":[42,59,76,93],"boundary":[0,42,248319],"invalid":248320});
    println!("LFNORM1:{report}");
}
