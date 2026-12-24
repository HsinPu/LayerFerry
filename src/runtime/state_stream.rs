//! Shared test/workstation Y03 packet format and transactional row observation.
use crate::{Error, Result, RowTrace, TinyEngine, context::Sequence};
use serde_json::json;
use std::io::{self, BufRead, Read, Write};
pub(crate) fn denied() -> Error {
    Error::new(
        "compare",
        "EVIDENCE",
        "INCOMPLETE",
        "ticket not acknowledged",
        1,
    )
}

pub(crate) type Check<'a> = dyn FnMut(&Sequence, &RowTrace, &[f32]) -> Result<()> + 'a;

pub(crate) fn confirmation() -> Result<String> {
    let mut line = String::new();
    io::stdin()
        .lock()
        .take(96)
        .read_line(&mut line)
        .map_err(|_| denied())?;
    if !line.ends_with('\n') || line.len() >= 96 {
        return Err(denied());
    }
    Ok(line.trim().to_owned())
}

/// Raw FP32 little-endian packet. The descriptor is the only line of text.
pub(crate) fn send(
    index: usize,
    kind: &str,
    s: &Sequence,
    row: &RowTrace,
    scores: &[f32],
) -> Result<()> {
    let bytes = payload(s, scores)?;
    let mut out = io::stdout().lock();
    let [_, last, older] = s.state.ple.clone().advance(42);
    let positions = s
        .state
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

pub(crate) fn payload(s: &Sequence, scores: &[f32]) -> Result<Vec<u8>> {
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
    for layer in &s.state.linear {
        add(&layer.memory);
    }
    for layer in &s.state.linear {
        add(layer.conv.as_flattened());
    }
    add(s.state.ple.conv.as_flattened());
    for layer in &s.state.indexed {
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
    for layer in &s.state.indexed {
        add(layer.values.as_flattened());
    }
    for layer in &s.state.indexed {
        add(layer.groups.as_flattened());
    }
    for layer in &s.state.indexed {
        for (_, key) in &layer.partial {
            add(key);
        }
    }
    if bytes.len() != floats * 4 {
        return Err(denied());
    }
    Ok(bytes)
}

const SAMPLES: [usize; 6] = [256, 257, 2051, 2052, 4096, 4223];
pub(crate) fn boundaries(chunk: usize, split: bool) -> Vec<usize> {
    let (prompt, last) = if chunk == 512 { (4096, 4223) } else { (32, 39) };
    let mut ends: Vec<_> = (chunk..=prompt)
        .step_by(chunk)
        .chain(prompt + 1..=last)
        .collect();
    if split {
        ends.extend(SAMPLES);
        ends.sort_unstable();
        ends.dedup();
    }
    ends
}

pub(crate) fn observe(
    engine: &TinyEngine,
    seq: &mut Sequence,
    start: usize,
    ids: &[u32],
    short: bool,
    check: &mut Check<'_>,
) -> Result<()> {
    seq.commit_span(start, ids.len(), |pending| {
        for (offset, &id) in ids.iter().enumerate() {
            let n = start + offset + 1;
            if short || offset + 1 == ids.len() || SAMPLES.contains(&n) {
                let mut trace = RowTrace::default();
                let x = engine.graph.row(id, pending, Some(&mut trace))?;
                let scores = engine.graph.project(&x, Some(&mut trace))?;
                check(pending, &trace, &scores)?;
            } else {
                engine.graph.row(id, pending, None)?;
            }
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn workstation_state(short: bool) -> Result<()> {
    // Never accept user-supplied token streams, model paths or schedule sizes.
    let (handshake, expected, schedules): (_, _, &[(&str, usize)]) = if short {
        (
            "LF-Y03-SHORT-V1",
            (156, 73, 39),
            &[("c1", 1), ("c4", 4), ("c8", 8), ("c32", 32)],
        )
    } else {
        (
            "LF-Y03-LONG-V1",
            (278, 274, 4223),
            &[("main", 512), ("cut", 512)],
        )
    };
    if confirmation()? != handshake {
        return Err(denied());
    }
    let root = std::env::current_dir().map_err(Error::write)?;
    let engine = TinyEngine::load(&root.join("models/Tiny-Qwen4"))?;
    let ids: Vec<u32> = (0..expected.2 as u32)
        .map(|i| (17 * i + 42) % 8192)
        .collect();
    let (mut index, mut commits, mut position) = (0, 0, 0);
    let mut aborted = false;
    'runs: for &(kind, chunk) in schedules {
        let mut seq = Sequence::default();
        for end in boundaries(chunk, kind == "cut") {
            let start = seq.position;
            let result = observe(
                &engine,
                &mut seq,
                start,
                &ids[start..end],
                short,
                &mut |pending, row, scores| {
                    send(index, kind, pending, row, scores)?;
                    index += 1;
                    Ok(())
                },
            );
            position = seq.position;
            let commit = result.is_ok();
            if position != if commit { end } else { start } {
                return Err(denied());
            }
            marker(
                "LFSPAN",
                json!({"kind":kind,"start":start,"end":end,"position":position,"commit":commit}),
            )?;
            if let Err(e) = result {
                if e.category != "EVIDENCE" {
                    return Err(e);
                }
                aborted = true;
                break 'runs;
            }
            commits += 1;
        }
    }
    if !aborted && (index, commits, position) != expected {
        return Err(denied());
    }
    marker(
        "LFEND",
        json!({"model":engine.model_id(),"layout":engine.layout,"confirmed":index,"commits":commits,"position":position,"aborted":aborted}),
    )?;
    if aborted {
        return Err(denied());
    }
    Ok(())
}
#[cfg(feature = "cuda")]
fn marker(tag: &str, value: serde_json::Value) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{tag}:{value}")
        .and_then(|_| out.flush())
        .map_err(Error::write)
}
