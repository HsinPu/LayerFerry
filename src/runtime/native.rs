//! Import only effective FP32 keys into a matching live prefix, never native padding.
use crate::{
    Error, Result, RowTrace,
    context::Sequence,
    contract::identity::{hash, hex},
};
use serde_json::json;
use std::io::{Read, Write};
const PIN: &str = "79b381f010c059ef3eeebc2c6ee65393fe070b64ab90e37474ad58360a398c52";
fn bad() -> Error {
    Error::option("stdin", "incompatible Tiny compression tail")
}
fn close(x: f32, y: f32) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-5 + 1e-5 * y.abs()
}
fn unpack(data: &[u8], seq: &mut Sequence) -> Result<()> {
    let n = seq.position;
    if data.len() != 5144 {
        return Err(bad());
    }
    for (j, block) in data.as_chunks::<2572>().0.iter().enumerate() {
        let words = block.as_chunks::<4>().0;
        if [n as u32, [3, 7][j], (n % 4) as u32]
            .into_iter()
            .enumerate()
            .any(|(i, v)| u32::from_le_bytes(words[i]) != v)
        {
            return Err(bad());
        }
        let state = &mut seq.state.indexed[j];
        state.validate_at(n)?;
        for (k, entry) in words[3..].as_chunks::<160>().0.iter().enumerate() {
            let x = entry.map(f32::from_le_bytes);
            if k >= n % 4 {
                if x.iter().any(|v| *v != 0.) {
                    return Err(bad());
                }
                continue;
            }
            let (pos, key) = &mut state.partial[k];
            if !x[128..]
                .iter()
                .zip(super::z07::trig(*pos))
                .all(|(&a, b)| close(a, b))
                || !x[..128].iter().zip(key.iter()).all(|(&a, &b)| close(a, b))
            {
                return Err(bad());
            }
            key.copy_from_slice(&x[..128]);
        }
    }
    Ok(())
}
fn id(i: usize) -> u32 {
    ((42 + 17 * i) % 8192) as u32
}
fn run(window: bool) -> Result<()> {
    let mut data = Vec::new();
    std::io::stdin()
        .lock()
        .take(30893)
        .read_to_end(&mut data)
        .map_err(|_| bad())?;
    if data.len() != 30892
        || &data[..8] != b"LFZ07V1:"
        || &data[24..28] != b"FP32"
        || data[8..24]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .ne([128, 16, 10000000, 0x030302])
    {
        return Err(bad());
    }
    let engine = super::stations::load()?;
    let row = |id, state: &mut Sequence, trace: Option<&mut RowTrace>, end| {
        if window {
            engine.graph.row_window(id, state, trace, end)
        } else {
            engine.graph.row(id, state, trace)
        }
    };
    let mut live = Sequence::default();
    let mut events = Vec::new();
    for ((start, end), block) in [(4, 8), (5, 8), (6, 9), (7, 8), (255, 256), (2051, 2052)]
        .into_iter()
        .zip(data[28..].as_chunks::<5144>().0)
    {
        while live.position < start {
            let p = live.position;
            row(id(p), &mut live, None, start)?;
        }
        let before = live.clone();
        let resume = |pending: &mut Sequence, cancel: bool| -> Result<RowTrace> {
            unpack(block, pending)?;
            let mut trace = RowTrace::default();
            for i in start..end {
                trace = RowTrace::default();
                row(id(i), pending, Some(&mut trace), end)?;
            }
            if cancel {
                return Err(Error::cancelled("forward"));
            }
            Ok(trace)
        };
        let failure = live
            .commit_span(start, end - start, |pending| resume(pending, true))
            .err()
            .ok_or_else(|| Error::compute("cancel committed"))?;
        if failure.code != "USER_CANCELLED" {
            return Err(failure);
        }
        let zeros = vec![0.; crate::model::profiles::VOCAB];
        if live.position != start
            || super::state_stream::payload(&before, &zeros)?
                != super::state_stream::payload(&live, &zeros)?
            || before.state.ple.clone().advance(42) != live.state.ple.clone().advance(42)
        {
            return Err(Error::compute("cancel drift"));
        }
        let mut retry = live.clone();
        let trace = retry.commit_span(start, end - start, |pending| resume(pending, false))?;
        let mut clean = live.clone();
        let mut control = RowTrace::default();
        for i in start..end {
            control = RowTrace::default();
            row(id(i), &mut clean, Some(&mut control), end)?;
        }
        let mut layers = Vec::new();
        for (j, k) in [3, 7].into_iter().enumerate() {
            let state = &retry.state.indexed[j];
            let group = state.groups.last().ok_or_else(bad)?;
            let selected = trace.layers[k].selected_rows.as_ref().ok_or_else(bad)?;
            if control.layers[k].selected_rows.as_ref() != Some(selected) {
                return Err(Error::compute("selection changed on resume"));
            }
            layers.push(json!({"layer":k,"group":group.as_slice(),"clean":clean.state.indexed[j].groups.last().ok_or_else(bad)?.as_slice(),"positions":state.partial.iter().map(|(pos,_)|*pos).collect::<Vec<_>>(),"selected":selected}));
        }
        events.push(
            json!({"start":start,"end":retry.position,"cancel":failure.code,"layers":layers}),
        );
    }
    if hex(&hash(&data)) != PIN {
        return Err(bad());
    }
    writeln!(
        std::io::stdout().lock(),
        "{}",
        json!({"model":engine.model_id(),"pin":PIN,"events":events})
    )
    .map_err(Error::write)
}

#[doc(hidden)]
pub fn workstation_native() -> Result<()> {
    run(false)
}

#[doc(hidden)]
pub fn workstation_window_tail() -> Result<()> {
    run(true)
}
