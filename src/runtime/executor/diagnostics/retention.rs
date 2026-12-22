//! Only opt-in tests connect to the independent Z06 checker. No CLI input or model writes.
use super::*;
use crate::TinyEvidenceBudget;
mod y03;

fn denied() -> Error {
    Error::new(
        "compare",
        "EVIDENCE",
        "INCOMPLETE",
        "ticket not acknowledged",
        1,
    )
}

type Check<'a> = dyn FnMut(&Sequence, &RowTrace, &[f32]) -> Result<()> + 'a;

#[test]
#[ignore = "requires pinned Tiny files"]
fn y03_long_probe_does_not_publish_partial_progress() {
    let engine = load();
    let mut seq = Sequence::default();
    let ids = series(513);
    let mut reached = vec![];
    let err = probe(&engine, &mut seq, &ids, &mut |s, _, _| {
        reached.push(s.position);
        Err(denied())
    })
    .unwrap_err();
    assert_eq!(reached, [513]);
    assert_eq!(err.category, "EVIDENCE");
    super::state::compare(&Sequence::default(), &seq);
    probe(&engine, &mut seq, &ids, &mut |_, _, _| Ok(())).unwrap();
    assert_eq!(seq.position, 513);
}

fn probe(
    engine: &TinyEngine,
    committed: &mut Sequence,
    ids: &[u32],
    check: &mut Check<'_>,
) -> Result<()> {
    // The independent Z06 probe can exceed one ticket. Keep partial forward state private.
    if committed.position != 0 || ids.is_empty() {
        return Err(denied());
    }
    let mut pending = Sequence::default();
    let mut pieces = ids.chunks(512);
    let last = pieces.next_back().ok_or_else(denied)?;
    for (i, part) in pieces.enumerate() {
        pending.commit_span(i * 512, part.len(), |s| {
            for &id in part {
                engine.graph.row(id, s, None)?;
            }
            Ok(())
        })?;
    }
    ticket(engine, &mut pending, last, check)?;
    *committed = pending;
    Ok(())
}

fn ticket(
    engine: &TinyEngine,
    committed: &mut Sequence,
    ids: &[u32],
    check: &mut Check<'_>,
) -> Result<()> {
    committed.commit_span(committed.position, ids.len(), |s| {
        let (last, prefix) = ids.split_last().ok_or_else(denied)?;
        for &id in prefix {
            engine.graph.row(id, s, None)?;
        }
        let mut trace = RowTrace::default();
        let x = engine.graph.row(*last, s, Some(&mut trace))?;
        let scores = engine.graph.project(&x, Some(&mut trace))?;
        check(s, &trace, &scores)
    })
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn z06_rollback() {
    let engine = load();
    let ids = series(9);
    let mut seq = Sequence::default();
    ticket(&engine, &mut seq, &ids[..3], &mut |_, _, _| Ok(())).unwrap();
    let saved = seq.clone();
    let mut seen = false;
    let err = ticket(&engine, &mut seq, &ids[3..], &mut |s, row, logits| {
        seen = true;
        assert_eq!((s.position, row.position, logits.len()), (9, 8, 248320));
        Err(denied())
    })
    .unwrap_err();
    assert!(seen);
    assert_eq!(err.category, "EVIDENCE");
    super::state::compare(&saved, &seq);
    ticket(&engine, &mut seq, &ids[3..], &mut |_, _, _| Ok(())).unwrap();
    let mut direct = Sequence::default();
    for id in ids {
        engine.graph.row(id, &mut direct, None).unwrap();
    }
    super::state::compare(&direct, &seq);
}

#[test]
fn z06_schedule() {
    let long = points(false);
    assert_eq!(long.len(), 139);
    assert_eq!(long[4], ("main", 512));
    assert_eq!(long[11], ("main", 4096));
    assert_eq!(long[138], ("main", 4223));
    let short = points(true);
    assert_eq!(short.len(), 78);
    assert_eq!(short[38], ("short", 39));
    assert_eq!(short[39], ("repeat", 1));
    let budget = TinyEvidenceBudget::short().unwrap();
    assert_eq!(budget.tickets, 78);
}

fn points(short: bool) -> Vec<(&'static str, usize)> {
    if short {
        return ["short", "repeat"]
            .into_iter()
            .flat_map(|label| (1..=39).map(move |n| (label, n)))
            .collect();
    }
    [256, 257, 2051, 2052]
        .into_iter()
        .map(|n| ("probe", n))
        .chain((1..=8).map(|k| ("main", 512 * k)))
        .chain((4097..=4223).map(|n| ("main", n)))
        .collect()
}

use serde_json::json;
use std::io::{self, Write};

fn confirmation() -> Result<String> {
    let mut line = String::new();
    io::stdin().read_line(&mut line).map_err(|_| denied())?;
    Ok(line.trim().to_owned())
}

/// Raw FP32 little-endian packet. The descriptor is the only line of text.
fn send(index: usize, kind: &str, s: &Sequence, row: &RowTrace, scores: &[f32]) -> Result<()> {
    let bytes = payload(s, scores)?;
    let mut out = io::stdout().lock();
    let [_, last, older] = s.ple.clone().advance(42);
    let positions = s
        .indexed
        .each_ref()
        .map(|layer| layer.partial.iter().map(|(p, _)| *p).collect::<Vec<_>>());
    let desc = json!({"index":index,"kind":kind,"n":s.position,"trace":row,"bytes":bytes.len(),
        "ple_recent":[last,older],"qsa_positions":positions});
    writeln!(out, "LFZ06:{desc}")
        .and_then(|_| out.write_all(&bytes))
        .and_then(|_| out.flush())
        .map_err(Error::write)?;
    drop(out);
    if confirmation()? != format!("OK {index}") {
        return Err(denied());
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn z06_stream() {
    let mode = std::env::var("LF_Z06").ok();
    let live = mode.is_some();
    let short = match mode.as_deref() {
        None | Some("short") => true,
        Some("long") => false,
        _ => panic!("unknown Z06 case"),
    };
    let plan = if short {
        TinyEvidenceBudget::short()
    } else {
        TinyEvidenceBudget::long()
    }
    .unwrap();
    if live {
        println!("LFPLAN:{}", json!(plan));
        io::stdout().flush().unwrap();
        let limits: Vec<u64> = confirmation()
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(limits.len(), 3);
        plan.admit(limits[0], limits[1], limits[2]).unwrap();
    }
    let engine = load();
    let tokens = series(if short { 40 } else { 4224 });
    let mut seq = Sequence::default();
    let mut accepted = 0;
    let mut aborted = false;
    let mut expected = Vec::new();
    for (i, (kind, n)) in points(short).into_iter().enumerate() {
        if matches!(kind, "probe" | "repeat") || (kind == "main" && n == 512) {
            seq = Sequence::default();
        }
        let previous = seq.position;
        let run = if kind == "probe" { probe } else { ticket };
        let result = run(
            &engine,
            &mut seq,
            &tokens[previous..n],
            &mut |s, row, scores| {
                if live {
                    send(i, kind, s, row, scores)
                } else {
                    let pred = argmax(scores)?;
                    if kind == "short" {
                        expected.push(pred);
                    } else {
                        assert_eq!(expected[n - 1], pred);
                    }
                    Ok(())
                }
            },
        );
        if let Err(err) = result {
            assert!(live && err.category == "EVIDENCE", "{err:?}");
            assert_eq!(seq.position, previous);
            aborted = true;
            break;
        }
        accepted += 1;
        assert_eq!(seq.position, n);
    }
    if live {
        println!(
            "LFDONE:{}",
            json!({"accepted":accepted,"position":seq.position,"aborted":aborted,
        "model":engine.model_id(),"layout":engine.layout})
        );
    } else {
        assert_eq!(accepted, 78);
    }
}
fn payload(s: &Sequence, scores: &[f32]) -> Result<Vec<u8>> {
    let n = s.position;
    if !(1..=4223).contains(&n) || scores.len() != 248320 {
        return Err(denied());
    }
    let floats = scores.len() + 6 * (8192 + 1536) + 9 * 32 + 2 * (2 * n + n / 4 + n % 4) * 128;
    let mut bytes = Vec::with_capacity(floats * 4);
    let mut add = |slice: &[f32]| {
        for x in slice {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    };
    add(scores);
    for layer in &s.linear {
        add(&layer.memory);
    }
    for layer in &s.linear {
        add(layer.conv.as_flattened());
    }
    add(s.ple.conv.as_flattened());
    for layer in &s.indexed {
        if layer.keys.len() != n
            || layer.values.len() != n
            || layer.groups.len() != n / 4
            || layer.partial.len() != n % 4
            || layer.partial.iter().map(|(p, _)| *p).ne(n - n % 4..n)
        {
            return Err(denied());
        }
        add(layer.keys.as_flattened());
    }
    for layer in &s.indexed {
        add(layer.values.as_flattened());
    }
    for layer in &s.indexed {
        add(layer.groups.as_flattened());
    }
    for layer in &s.indexed {
        for (_, key) in &layer.partial {
            add(key);
        }
    }
    if bytes.len() != floats * 4 {
        return Err(denied());
    }
    Ok(bytes)
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn z06_logical_history() {
    let engine = load();
    let ids = series(9);
    let mut seq = Sequence::default();
    ticket(&engine, &mut seq, &ids[..7], &mut |s, _, scores| {
        let packet = payload(s, scores)?;
        let prefix = scores.len() + 6 * (8192 + 1536) + 9 * 32;
        assert_eq!(packet.len(), 4 * (prefix + 2 * (2 * 7 + 1 + 3) * 128));
        let mut dirty = s.clone();
        dirty.indexed[0].keys[0][19] += 0.01;
        let actual = payload(&dirty, scores)?;
        let offset = (prefix + 19) * 4;
        assert_ne!(&actual[offset..offset + 4], &packet[offset..offset + 4]);
        dirty.indexed[1].partial[0].0 += 1;
        assert!(payload(&dirty, scores).is_err());
        let mut bad = s.clone();
        bad.indexed[1].groups.clear();
        assert!(payload(&bad, scores).is_err());
        Ok(())
    })
    .unwrap();
}
