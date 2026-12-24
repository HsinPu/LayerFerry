//! Y07: probe the same Tiny QSA CPU path used by the graph.
use super::*;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_bad_tail_rejected_before_group_consumption() {
    let e = load();
    let mut s = Sequence::default();
    let ids = series(4);
    s.commit_span(0, 3, |st| {
        for &id in &ids[..3] {
            e.graph.row(id, st, None)?;
        }
        Ok(())
    })
    .unwrap();
    let good = s.clone();
    for layer in 0..2 {
        let result = s.commit_span(3, 1, |st| {
            // Fault AFTER admission. The fourth row would drain the malformed tail.
            st.state.indexed[layer].partial[2].0 = 1;
            e.graph.row(ids[3], st, None)
        });
        let err = result.expect_err("out-of-order raw keys became a complete group");
        assert_eq!(err.code, "KERNEL_FAILED");
        assert_eq!(
            err.reason,
            format!("row 3 layer {}: invalid QSA history span", 3 + 4 * layer)
        );
        super::state::compare(&good, &s);
    }
    s.commit_span(3, 1, |st| e.graph.row(ids[3], st, None))
        .unwrap();
    let mut clean = Sequence::default();
    for id in ids {
        e.graph.row(id, &mut clean, None).unwrap();
    }
    super::state::compare(&clean, &s);
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_six_plus_three_cannot_publish_nonfinite_group() {
    let e = load();
    let ids = series(9);
    let mut seq = Sequence::default();
    let replay = |s: &mut Sequence, part: &[u32]| -> crate::Result<()> {
        for &id in part {
            e.graph.row(id, s, None)?;
        }
        Ok(())
    };
    seq.commit_span(0, 6, |s| replay(s, &ids[..6])).unwrap();
    let good = seq.clone();
    for layer in 0..2 {
        // Scores are skipped while all groups fit. A corrupt group must not survive that shortcut.
        let error = seq
            .commit_span(6, 3, |s| {
                s.state.indexed[layer].partial[1].1[31] = f32::NAN;
                replay(s, &ids[6..])
            })
            .expect_err("published invalid compressed key before scoring");
        assert_eq!(error.code, "NONFINITE");
        assert_eq!(
            error.reason,
            format!(
                "row 7 layer {}: non-finite QSA compressed key",
                3 + 4 * layer
            )
        );
        super::state::compare(&good, &seq);
    }
    let error = seq
        .commit_span(6, 3, |s| {
            replay(s, &ids[6..])?;
            Err::<(), _>(Error::cancelled("pre-commit"))
        })
        .unwrap_err();
    assert_eq!(error.code, "USER_CANCELLED");
    super::state::compare(&good, &seq);
    seq.commit_span(6, 3, |s| replay(s, &ids[6..])).unwrap();
    let mut clean = Sequence::default();
    clean.commit_span(0, 9, |s| replay(s, &ids)).unwrap();
    super::state::compare(&clean, &seq);
    for kv in &seq.state.indexed {
        assert_eq!(kv.groups.len(), 2);
        assert_eq!(kv.partial.len(), 1);
        assert_eq!(kv.partial[0].0, 8);
    }
}

const END: usize = 2053;
const POINTS: [usize; 23] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051,
    2052, 2053,
];

#[test]
#[ignore = "requires pinned Tiny files"]
fn y07_stations() {
    use crate::{
        context::Kv,
        contract::identity::{hash, hex},
    };
    use serde_json::json;
    use std::io::Read;
    let engine = load();
    let layer = std::env::var("LF_Y07_LAYER").ok();
    let mut bytes = vec![0; END * 8 * 4];
    let layers: &[usize] = match layer.as_deref() {
        None => &[3, 7],
        Some("3") => &[3],
        Some("7") => &[7],
        _ => panic!("unexpected layer"),
    };
    let mode = std::env::var("LF_Y07_MODE").unwrap_or_else(|_| "chain".into());
    if mode == "isolated" {
        assert_eq!(layers.len(), 1);
        let i = layers[0];
        let mut stream = std::io::stdin().lock().take((8 << 20) + 1);
        bytes.clear();
        stream.read_to_end(&mut bytes).unwrap();
        assert!(bytes.len() <= 8 << 20 && bytes.len().is_multiple_of(4));
        let words: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert!(words.iter().all(|x| x.is_finite()));
        let frames = engine.graph.isolated_qsa(i, &POINTS, &words).unwrap();
        for frame in &frames {
            println!("LFQSA:{frame}");
        }
        println!(
            "LFQEND:{}",
            json!({"mode":mode,"model":engine.model_id(),"layout":engine.layout,"layer":i,"processed":frames.len(),"input":hex(&hash(&bytes))})
        );
        return;
    }
    assert_eq!(mode, "chain");
    if layer.is_some() {
        let mut stream = std::io::stdin().lock();
        stream.read_exact(&mut bytes).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    } else {
        for (j, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *word = ((((37 * j + 11) % 127) as f32 - 63.) / 64.).to_le_bytes();
        }
    }
    for &i in layers {
        let mut state = Kv::default();
        let mut mask = Vec::new();
        let mut observed = Vec::new();
        for (pos, word) in bytes.as_chunks::<32>().0.iter().enumerate() {
            let n = pos + 1;
            let x = std::array::from_fn(|j| f32::from_le_bytes(word.as_chunks::<4>().0[j]));
            assert!(x.iter().all(|v| v.is_finite()));
            let (rows, observation) = engine
                .graph
                .probe_qsa(i, &x, &mut state, POINTS.contains(&n))
                .unwrap();
            assert_eq!(rows.len(), (n / 4).min(512) * 4 + n % 4);
            assert!(rows.windows(2).all(|w| w[0] < w[1]));
            assert!(rows.iter().all(|&row| row < n));
            let offset = mask.len();
            mask.resize(offset + n, 0u8);
            for &r in &rows {
                mask[offset + r] = 1;
            }
            if let Some(detail) = observation {
                observed.push(n);
                if layer.is_some() {
                    println!(
                        "LFQSA:{}",
                        json!({"n":n,"layer":i,"rows":rows,"detail":detail})
                    );
                }
            }
        }
        assert_eq!(observed, POINTS);
        state.validate_at(END).unwrap();
        if layer.is_some() {
            println!(
                "LFQEND:{}",
                json!({"mode":mode,"model":engine.model_id(),"layout":engine.layout,"layer":i,"processed":END,"input":hex(&hash(&bytes)),"mask":hex(&hash(&mask))})
            );
        }
    }
}
