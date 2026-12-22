use super::*;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_head_requires_exact_matrix() {
    for missing in [1, 8] {
        let mut e = load();
        e.graph.test_head().truncate(VOCAB * 8 - missing);
        let err = e
            .graph
            .project(&[1.; 32], None)
            .map(|_| ())
            .expect_err("incomplete LM head produced logits");
        assert_eq!(err.code, "KERNEL_FAILED");
    }
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_head_failure_cannot_publish_hidden() {
    let mut e = load();
    e.graph.test_head()[(VOCAB - 1) * 8] = f32::NAN;
    let mut trace = RowTrace {
        hidden: [-9.; 8],
        ..Default::default()
    };
    let err = e.graph.project(&[1.; 32], Some(&mut trace)).unwrap_err();
    assert_eq!(err.code, "NONFINITE");
    assert_eq!(trace.hidden, [-9.; 8]);
    assert!(err.reason.contains("248319"));
}

// Use the real sampler with disposable weights, not a forced selected ID.
#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_head_both_stops_and_boundary_tie() {
    let mut e = load();
    let ids = [42, 59, 76, 93];
    let req = Request {
        trace: true,
        chunk_size: 3,
        ..Request::new(&ids, 0)
    };
    let hidden = e.generate(req).unwrap().trace.unwrap().hidden;
    assert!(hidden.iter().any(|&x| x != 0.));
    assert_eq!(STOPS, [248044, 248046]);
    for (expected, tie) in [(248044, false), (248046, false), (248044, true)] {
        let head = e.graph.test_head();
        head.fill(0.);
        for token in STOPS {
            if token == expected || tie {
                let i = token as usize * 8;
                head[i..i + 8].copy_from_slice(&hidden);
            }
        }
        for limit in [0, 1, 3] {
            let got = e
                .generate(Request {
                    max_new_tokens: limit,
                    ..req
                })
                .unwrap();
            assert_eq!(
                (got.processed, got.forwards, got.logits.len()),
                (4, 2, VOCAB)
            );
            assert_eq!(got.predictions[0].id, expected);
            assert_eq!(got.predictions[0].score, got.logits[expected as usize]);
            assert!(got.predictions[0].score > 0.);
            if limit == 0 {
                assert!(got.generated_ids.is_empty());
                assert_eq!(got.stop_reason, "observe");
            } else {
                assert_eq!(got.generated_ids, [expected]);
                assert_eq!(got.stop_reason, "eos");
            }
        }
    }
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_head_rejects_late_overflow_and_retries() {
    let mut bad = load();
    let good = load();
    let mut state = Sequence::default();
    state
        .commit_span(0, 1, |s| good.graph.row(42, s, None))
        .unwrap();
    let before = state.clone();
    bad.graph.test_head()[(VOCAB - 1) * 8..].fill(f32::MAX);
    let err = state
        .commit_span(1, 2, |s| {
            bad.graph.row(59, s, None)?;
            bad.graph.row(76, s, None)?;
            bad.graph.project(&[1.; 32], None)
        })
        .map(|_| ())
        .expect_err("overflow accepted");
    assert_eq!(err.code, "NONFINITE");
    assert!(err.reason.contains("248319"));
    super::state::compare(&before, &state);
    let retry = state
        .commit_span(1, 2, |s| {
            good.graph.row(59, s, None)?;
            let x = good.graph.row(76, s, None)?;
            good.graph.project(&x, None)
        })
        .unwrap();
    let mut cold = Sequence::default();
    let mut x = [0.; 32];
    for id in [42, 59, 76] {
        x = good.graph.row(id, &mut cold, None).unwrap();
    }
    super::state::compare(&cold, &state);
    assert!(retry == good.graph.project(&x, None).unwrap());
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    mode: String,
    x: Vec<[f32; 32]>,
    hidden: Vec<[f32; 8]>,
}

#[test]
#[ignore = "requires pinned Tiny files; numerical replay via check_head.py"]
fn y07_head_stream() {
    use crate::contract::identity::{hash, hex};
    use serde_json::json;
    use std::io::Read;
    let mut e = load();
    if std::env::var("LF_HEAD_STREAM").as_deref() != Ok("1") {
        assert_eq!(e.graph.isolated_head(&[0.; 8]).unwrap().len(), VOCAB);
        return;
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take(16385)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 16384);
    let Inputs { mode, x, hidden } = serde_json::from_slice(&bytes).unwrap();
    let isolated = mode == "isolated";
    assert_eq!(
        (x.len(), hidden.len()),
        if isolated { (0, 9) } else { (9, 0) }
    );
    assert!(matches!(
        mode.as_str(),
        "isolated" | "chain" | "embedding" | "previous"
    ));
    if mode == "embedding" {
        e.graph.substitute_embedding();
    }
    for row in 0..9 {
        let source = if mode == "previous" && row == 3 {
            2
        } else {
            row
        };
        let (h, logits) = if isolated {
            (
                hidden[source],
                e.graph.isolated_head(&hidden[source]).unwrap(),
            )
        } else {
            let mut trace = RowTrace::default();
            let scores = e.graph.project(&x[source], Some(&mut trace)).unwrap();
            (trace.hidden, scores)
        };
        let (id, score) = argmax(&logits).unwrap();
        println!(
            "LFHEAD1:{}",
            json!({"row":row,"hidden":h,"id":id,"score":score,"eos":STOPS.contains(&id),"stop_scores":STOPS.map(|i|logits[i as usize]),"logits":super::quant::floats(&logits)})
        );
    }
    println!(
        "LFHEADEND:{}",
        json!({"model":e.model_id(),"layout":e.layout,"input":hex(&hash(&bytes)),"mode":mode,"stops":STOPS})
    );
}
