//! CPU-only compatibility probe. No Python or C++ is linked into the binary.
use super::{running, *};
use crate::{
    context::Sequence,
    contract::identity::{hash, hex},
};
use serde_json::json;
use std::io::{self, Read, Write};

const LAST: usize = 4223;
const SIZE: usize = 24 + 4 * LAST;

pub(super) fn forward(
    engine: &TinyEngine,
    state: &mut Sequence,
    ids: &[u32],
    end: usize,
    trace: Option<&mut RowTrace>,
) -> Result<Vec<f32>> {
    let (&last, rest) = ids
        .split_last()
        .ok_or_else(|| Error::compute("empty QSA window"))?;
    if !(state.position + ids.len()..=LAST).contains(&end) {
        return Err(Error::compute("invalid QSA window extent"));
    }
    for &id in rest {
        running()?;
        engine.graph.row_window(id, state, None, end)?;
    }
    running()?;
    let mut trace = trace;
    let hidden = engine
        .graph
        .row_window(last, state, trace.as_deref_mut(), end)?;
    let scores = engine.graph.project(&hidden, trace)?;
    running()?;
    Ok(scores)
}

fn bad() -> Error {
    Error::option("stdin", "invalid Tiny QSA compatibility request")
}

fn cold_probe(engine: &TinyEngine, ids: &[u32], chunk: usize, extent: usize) -> Result<Generation> {
    let mut seq = Sequence::default();
    let mut trace = RowTrace::default();
    let (mut logits, mut forwards) = (Vec::new(), 0);
    for batch in ids.chunks(chunk) {
        let start = seq.position;
        let last = start + batch.len() == ids.len();
        logits = seq.commit_span(start, batch.len(), |s| {
            forward(engine, s, batch, extent, last.then_some(&mut trace))
        })?;
        forwards += 1;
    }
    let (id, score) = argmax(&logits)?;
    Ok(Generation {
        model_id: engine.model_id.clone(),
        quant_layout_digest: engine.layout.clone(),
        backend: "rust-cpu-fp32",
        weights: engine.budget,
        prompt_tokens: ids.len(),
        processed: seq.position,
        forwards,
        generated_ids: vec![],
        stop_reason: "observe",
        predictions: vec![Prediction {
            position: seq.position - 1,
            id,
            score,
        }],
        logits_count: logits.len(),
        logits,
        trace: Some(trace),
    })
}

#[doc(hidden)]
pub fn workstation_window(cold: bool) -> Result<()> {
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take((SIZE + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|_| bad())?;
    if !(24..=SIZE).contains(&raw.len()) || &raw[..8] != b"LFQWIN1:" {
        return Err(bad());
    }
    let [a, b, c, d] = raw[8..24].as_chunks::<4>().0 else {
        return Err(bad());
    };
    let [n, chunk, limit, extent] = [a, b, c, d].map(|w| u32::from_le_bytes(*w) as usize);
    if !(1..=LAST).contains(&n)
        || raw.len() != 24 + 4 * n
        || !(1..=512).contains(&chunk)
        || if cold {
            limit != 0 || !(extent == n || (n, extent) == (2052, 2560))
        } else {
            n > 4096 || limit > 128 || extent != 0
        }
    {
        return Err(bad());
    }
    let ids = raw[24..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>();
    if ids.iter().any(|&t| t as usize >= VOCAB)
        || (cold
            && extent != n
            && !ids
                .iter()
                .copied()
                .eq((0..n as u32).map(|j| (17 * j + 42) % 8192)))
    {
        return Err(bad());
    }
    let engine = crate::runtime::stations::load()?;
    let run = if cold {
        cold_probe(&engine, &ids, chunk, extent)?
    } else {
        engine.execute_window(
            Request {
                ids: &ids,
                max_new_tokens: limit,
                chunk_size: chunk,
                trace: true,
            },
            None,
            true,
        )?
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &json!({"policy":"cpu-window-msvc-v1","input":hex(&hash(&raw)),"run":run}),
    )
    .map_err(|e| Error::write(io::Error::other(e)))?;
    writeln!(out)
        .and_then(|_| out.flush())
        .map_err(Error::write)
}
