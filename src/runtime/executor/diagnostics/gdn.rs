//! Y07: faults are introduced only inside a private transaction.
use super::*;

const LAYERS: [usize; 6] = [0, 1, 2, 4, 5, 6];

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_gdn_rejects_torn_history_and_retries() {
    let engine = load();
    let ids = series(4);
    let replay = |s: &mut Sequence, ids: &[u32]| -> Result<()> {
        for &id in ids {
            engine.graph.row(id, s, None)?;
        }
        Ok(())
    };
    let mut seq = Sequence::default();
    seq.commit_span(0, 3, |s| replay(s, &ids[..3])).unwrap();
    let before = seq.clone();
    for (slot, layer) in LAYERS.into_iter().enumerate() {
        for (fault, reason) in ["memory length", "history length", "history", "memory"]
            .into_iter()
            .enumerate()
        {
            let err = seq
                .commit_span(3, 1, |s| {
                    let state = &mut s.state.linear[slot];
                    match fault {
                        0 => {
                            state.memory.pop();
                        }
                        1 => {
                            state.conv.pop();
                        }
                        2 => state.conv[2][511] = f32::NAN,
                        _ => state.memory[8191] = f32::INFINITY,
                    }
                    replay(s, &ids[3..])
                })
                .expect_err("corrupt GDN must never publish");
            assert_eq!(
                err.code,
                if fault < 2 {
                    "KERNEL_FAILED"
                } else {
                    "NONFINITE"
                }
            );
            assert_eq!(
                err.reason,
                format!("row 3 layer {layer}: invalid GDN {reason}")
            );
            super::state::compare(&before, &seq);
        }
    }
    let cancelled = seq
        .commit_span(3, 1, |s| {
            replay(s, &ids[3..])?;
            Err::<(), _>(Error::cancelled("pre-commit"))
        })
        .unwrap_err();
    assert_eq!(cancelled.code, "USER_CANCELLED");
    super::state::compare(&before, &seq);
    seq.commit_span(3, 1, |s| replay(s, &ids[3..])).unwrap();
    let mut whole = Sequence::default();
    whole.commit_span(0, 4, |s| replay(s, &ids)).unwrap();
    super::state::compare(&whole, &seq);
}

#[test]
#[ignore = "requires pinned Tiny files; binary probe input only from check_gdn.py"]
fn y07_gdn_station_stream() {
    use crate::contract::identity::{hash, hex};
    use std::io::{Read, Write};
    let mut engine = load();
    let Ok(mode) = std::env::var("LF_GDN_MODE") else {
        // Cargo's regular ignored suite exercises the entire short prefix without stdin.
        let x: Vec<_> = (0..39 * 8)
            .map(|j| (((37 * j + 11) % 127) as f32 - 63.) / 64.)
            .collect();
        for layer in LAYERS {
            let chain = engine.graph.probe_gdn(layer, "chain", &[39], &x).unwrap();
            let split = engine
                .graph
                .probe_gdn(layer, "split", &[3, 1, 4, 1, 30], &x)
                .unwrap();
            assert!(
                !chain.is_empty() && chain == split,
                "GDN split layer {layer}"
            );
        }
        return;
    };
    let layer: usize = std::env::var("LF_GDN_LAYER").unwrap().parse().unwrap();
    assert!(LAYERS.contains(&layer));
    let chunks: &[usize] = match mode.as_str() {
        "isolated" | "chain" | "reverse" => &[39],
        "split" | "drop" => &[3, 1, 4, 1, 30],
        _ => panic!("unknown GDN test mode"),
    };
    let mut input = Vec::new();
    std::io::stdin()
        .lock()
        .take((4 << 20) + 1)
        .read_to_end(&mut input)
        .unwrap();
    assert!(input.len() <= 4 << 20 && input.len().is_multiple_of(4));
    let words: Vec<_> = input
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert!(words.iter().all(|v| v.is_finite()));
    let data = engine
        .graph
        .probe_gdn(layer, &mode, chunks, &words)
        .unwrap();
    let receipt = serde_json::json!({"model":engine.model_id(),"layout":engine.layout,"layer":layer,
        "mode":mode,"chunks":chunks,"input":hex(&hash(&input)),"rows":39});
    let mut out = std::io::stdout().lock();
    out.write_all(b"LFGDN1:").unwrap();
    out.write_all(&data).unwrap();
    writeln!(out, "\nLFGEND:{receipt}").unwrap();
}
