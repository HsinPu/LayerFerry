use super::*;
use serde_json::json;

#[test]
#[ignore = "requires pinned Tiny files"]
fn ple_hc_boundaries() {
    let engine = load();
    let graph = &engine.graph;
    let ids = [7, 0, 42, 248046, 11, 248044, 0, 248319, 9, 42];
    let mut baseline = None;
    let lanes = graph.probe_lanes();
    for chunks in [&[10usize][..], &[9, 1], &[3, 3, 4]] {
        let mut seq = Sequence::default();
        let mut rows = vec![];
        for &n in chunks {
            let end = seq.position + n;
            let ticket = seq
                .commit(|s| {
                    let mut ticket = Vec::new();
                    for &id in &ids[s.position..end] {
                        let mut row = RowTrace::default();
                        let x = graph.row(id, s, Some(&mut row))?;
                        graph.project(&x, Some(&mut row))?;
                        assert!(!row.ple.is_null());
                        ticket.push(json!(row));
                    }
                    Ok(ticket)
                })
                .unwrap();
            rows.extend(ticket);
        }
        assert_eq!(seq.position, ids.len());
        if let Some(expected) = &baseline {
            assert!(expected == &rows, "chunk mismatch: {chunks:?}");
        }
        if std::env::var("LF_PLE_HC").as_deref() == Ok("1") {
            println!(
                "LFHC:{}",
                json!({"ids":ids,"chunks":chunks,"rows":rows,"lanes":lanes})
            );
        }
        baseline = Some(rows);
    }
}

#[test]
fn ple_impulse() {
    let mut past = [[0.]; 9];
    let weights = [1., 2., 3., 4.];
    for t in 0..10 {
        let input = if t == 0 { 1. } else { 0. };
        let actual = crate::cpu::causal(&mut past, &[input], &weights, 3)[0];
        let z: f64 = match t {
            0 => 4.,
            3 => 3.,
            6 => 2.,
            9 => 1.,
            _ => 0.,
        };
        assert!(
            (actual as f64 - z / (1. + (-z).exp())).abs() < 1e-6,
            "position {t}"
        );
    }
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_hc_failed_second_row_rolls_back() {
    let mut engine = load();
    let mut state = Sequence::default();
    state
        .commit_span(0, 1, |s| engine.graph.row(42, s, None))
        .unwrap();
    let before = state.clone();
    let error = state
        .commit_span(1, 2, |s| {
            engine.graph.row(59, s, None)?;
            engine.graph.corrupt_hc();
            engine.graph.row(93, s, None)
        })
        .unwrap_err();
    assert_eq!(error.code, "NONFINITE");
    assert_eq!(error.reason, "row 2 layer 0: HC inject channel 0");
    super::state::compare(&before, &state);
    let clean = load();
    state
        .commit_span(1, 2, |s| {
            clean.graph.row(59, s, None)?;
            clean.graph.row(93, s, None)
        })
        .unwrap();
    let mut cold = Sequence::default();
    for id in [42, 59, 93] {
        clean.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
}

#[test]
#[ignore = "requires pinned Tiny files; input supplied by check_hc.py"]
fn y07_hc_stream() {
    use crate::contract::identity::{hash, hex};
    use std::io::Read;
    let engine = load();
    if std::env::var("LF_HC_STREAM").as_deref() != Ok("1") {
        assert_eq!(engine.graph.probe_lanes().len(), 4);
        return;
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((2 << 20) + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 2 << 20);
    let cases = engine.graph.hc_cases(&bytes).unwrap();
    let result = json!({"receipt":{"model":engine.model_id(),"layout":engine.layout,"input":hex(&hash(&bytes))},"cases":cases});
    println!("LFHC1:{result}");
}
