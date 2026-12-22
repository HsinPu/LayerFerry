//! Y11: fixed continuations and greedy decoding are different tests.
use super::*;

#[test]
fn long_greedy_contract() {
    let mut ids = series(4096);
    let req = |ids| Request {
        chunk_size: 512,
        trace: true,
        ..Request::new(ids, 128)
    };
    let mut case = Case {
        capacity: 4224,
        ..Case::default()
    };
    assert!(
        case.validate(req(&ids)).is_ok(),
        "the full 4096+128 greedy case must be observable"
    );
    case.capacity = 4223;
    assert!(case.validate(req(&ids)).is_err());
    case.capacity = 4224;
    assert!(
        case.validate(Request {
            chunk_size: 511,
            ..req(&ids)
        })
        .is_err()
    );
    assert!(
        case.validate(Request {
            max_new_tokens: 127,
            ..req(&ids)
        })
        .is_err()
    );
    ids[4095] ^= 1;
    assert!(
        case.validate(Request {
            chunk_size: 512,
            ..Request::new(&ids, 128)
        })
        .is_err()
    );
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn mixed_step_observer() {
    let mut engine = load();
    engine.enable_q8().unwrap();
    let ids = series(32);
    let req = Request {
        trace: true,
        ..Request::new(&ids, 8)
    };
    let plain = engine.generate(req).unwrap();
    let mut rows = Vec::new();
    let mut watch = |trace: &RowTrace, logits: &[f32]| {
        assert_eq!((trace.layers.len(), logits.len()), (8, VOCAB));
        rows.push((trace.position, argmax(logits).unwrap()));
    };
    let mut case = Case {
        capacity: 40,
        watch: Some(&mut watch),
        ..Case::default()
    };
    let observed = engine.execute(req, Some(&mut case)).unwrap();
    assert_eq!(observed.generated_ids, plain.generated_ids);
    assert_eq!(observed.logits, plain.logits);
    assert_eq!(
        rows.len(),
        8,
        "capture exactly one trace per choice, not per prompt chunk"
    );
    for (row, pred) in rows.iter().zip(plain.predictions) {
        assert_eq!(*row, (pred.position, (pred.id, pred.score)));
    }
}

fn emit_row(mode: &str, trace: &RowTrace, logits: &[f32]) {
    // Test stdout is consumed a row at a time, never passed back to the engine.
    println!(
        "LFROW:{}",
        serde_json::json!({
            "mode":mode,"trace":trace,"logits":floats(logits)
        })
    );
}

fn decode(engine: &TinyEngine, mode: &str, ids: &[u32], emit: bool) {
    let replay = mode != "greedy";
    let req = Request {
        chunk_size: 512,
        trace: true,
        ..Request::new(&ids[..4096], if replay { 0 } else { 128 })
    };
    let mut rows = 0;
    let mut watch = |row: &RowTrace, logits: &[f32]| {
        assert_eq!(row.position, 4095 + rows);
        assert_eq!(row.layers.len(), 8);
        assert_eq!(logits.len(), VOCAB);
        if emit {
            emit_row(mode, row, logits);
        }
        rows += 1;
    };
    let mut case = Case {
        capacity: 4224,
        watch: Some(&mut watch),
        forced: if replay { &ids[4096..] } else { &[] },
        ..Case::default()
    };
    let result = engine.execute(req, Some(&mut case)).unwrap();
    assert_eq!((result.processed, result.forwards), (4223, 135));
    assert_eq!(result.quant_layout_digest, engine.layout);
    assert_eq!(case.observations.len(), 135);
    assert_eq!(result.predictions.len(), 128);
    for (pred, seen) in result.predictions.iter().zip(&case.observations[7..]) {
        assert_eq!((pred.position, pred.id, pred.score), *seen);
    }
    if replay {
        assert_eq!(result.stop_reason, "replay_complete");
        assert!(result.generated_ids.is_empty());
        assert_eq!((case.emitted, case.tail), (128, Some(6297)));
    } else {
        assert_eq!(result.stop_reason, "length");
        assert_eq!(result.generated_ids.len(), 128);
        assert_eq!((case.emitted, case.tail), (0, None));
    }
    if emit {
        println!(
            "LFEND:{}",
            serde_json::json!({
                "mode":mode,"model":result.model_id,"layout":result.quant_layout_digest,
                "processed":result.processed,"forwards":result.forwards,"chunk":req.chunk_size,
                "stop":result.stop_reason,"generated":result.generated_ids,"predictions":result.predictions,
                "forced":case.forced,"tail":case.tail
            })
        );
    }
    assert_eq!(rows, 128);
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y11_mixed_long() {
    let mut mixed = load();
    mixed.enable_q8().unwrap();
    assert_eq!(mixed.layout, crate::model::quant::layout::MIXED);
    let emit = std::env::var("LF_Y11_LONG").as_deref() == Ok("1");
    let ids = series(4224);
    for n in [256, 257, 2051, 2052, 2053] {
        let result = mixed
            .generate(Request {
                chunk_size: 512,
                trace: true,
                ..Request::new(&ids[..n], 0)
            })
            .unwrap();
        assert_eq!(result.processed, n);
        assert_eq!(result.forwards, n.div_ceil(512));
        let trace = result.trace.unwrap();
        assert_eq!(trace.position, n - 1);
        if emit {
            emit_row("prefix", &trace, &result.logits);
        }
    }
    decode(&mixed, "force", &ids, emit);
    decode(&mixed, "greedy", &ids, emit);
    // Only the fixed continuation guarantees the same history at every step.
    if emit {
        decode(&load(), "control", &ids, true);
    }
}
