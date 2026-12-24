//! Sealed Tiny QSA: round-trip the effective tail in a native-shaped FP32 buffer.
use crate::{
    Error, Result,
    context::Kv,
    contract::identity::{hash, hex},
    cpu::qsa::Rope,
};
use serde_json::json;
use std::io::{Read, Write};
fn denied() -> Error {
    Error::option("stdin", "invalid QSA tail")
}
pub(super) fn trig(pos: usize) -> [f32; 32] {
    let mut unit = [0.; 16];
    unit[..8].fill(1.);
    Rope::at(pos).apply(&mut unit);
    std::array::from_fn(|i| unit[(i / 16) * 8 + i % 8])
}
#[derive(Clone)]
struct Tail {
    pos: usize,
    words: [f32; 160],
}
fn unpack(
    rows: &[Tail],
    n: usize,
    expected: &[(usize, [f32; 128])],
) -> Result<Vec<(usize, [f32; 128])>> {
    if rows.len() != n % 4 || rows.len() != expected.len() {
        return Err(denied());
    }
    let mut result = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if row.pos != n - n % 4 + i
            || row.words[128..] != trig(row.pos)
            || row.words[..128] != expected[i].1
            || !row.words.iter().all(|x| x.is_finite())
        {
            return Err(denied());
        }
        result.push((row.pos, std::array::from_fn(|j| row.words[j])));
    }
    Ok(result)
}
#[doc(hidden)]
pub fn workstation_z07() -> Result<()> {
    let mut data = Vec::new();
    std::io::stdin()
        .lock()
        .take(65700)
        .read_to_end(&mut data)
        .map_err(|_| denied())?;
    let (&layer, packet) = data.split_first().ok_or_else(denied)?;
    let pin = hex(&hash(packet));
    if !super::stations::QSA_INPUTS.contains(&(layer, 0, packet.len(), pin.as_str())) {
        return Err(denied());
    }
    let inputs: Vec<[f32; 8]> = packet
        .as_chunks::<32>()
        .0
        .iter()
        .map(|word| std::array::from_fn(|j| f32::from_le_bytes(word.as_chunks::<4>().0[j])))
        .collect();
    let engine = super::stations::load()?;
    let mut state = Kv::default();
    let mut out = std::io::stdout().lock();
    for (i, input) in inputs.iter().take(2051).enumerate() {
        engine
            .graph
            .probe_qsa(layer as usize, input, &mut state, false)?;
        let n = i + 1;
        if !matches!(n, 4..=7 | 255 | 2051) {
            continue;
        }
        state.validate_at(n)?;
        let rows: Vec<_> = state
            .partial
            .iter()
            .map(|(pos, key)| {
                let mut words = [0.; 160];
                words[..128].copy_from_slice(key);
                words[128..].copy_from_slice(&trig(*pos));
                Tail { pos: *pos, words }
            })
            .collect();
        let baseline = state.partial.clone();
        let mut rejected = Vec::new();
        if n == 7 {
            for fault in ["position", "rotated", "duplicate", "trig"] {
                let mut bad = rows.clone();
                match fault {
                    "position" => bad[0].pos += 1,
                    "rotated" => Rope::at(bad[0].pos).apply(&mut bad[0].words[..128]),
                    "duplicate" => bad[1] = bad[0].clone(),
                    _ => {
                        let (a, b) = bad[0].words[128..].split_at_mut(16);
                        a.swap_with_slice(b);
                    }
                }
                if unpack(&bad, n, &baseline).is_ok() {
                    return Err(Error::compute("invalid tail accepted"));
                }
                rejected.push(fault);
            }
        }
        for end in [8, 9, 256, 2052]
            .into_iter()
            .filter(|&e| matches!((n, e), (4..=7, 8) | (6, 9) | (255, 256) | (2051, 2052)))
        {
            let mut staged = state.clone();
            staged.partial.clear();
            staged.partial = unpack(&rows, n, &baseline)?;
            let mut selected = Vec::new();
            for x in &inputs[n..end] {
                selected = engine
                    .graph
                    .probe_qsa(layer as usize, x, &mut staged, false)?
                    .0;
            }
            staged.validate_at(end)?;
            if state.partial != baseline || state.keys.len() != n {
                return Err(Error::compute("private tail leaked"));
            }
            let encoded: Vec<_> = rows
                .iter()
                .map(|r| json!([r.pos, r.words.as_slice()]))
                .collect();
            let tail: Vec<_> = staged
                .partial
                .iter()
                .map(|(pos, key)| json!([pos, key.as_slice()]))
                .collect();
            let last = staged.groups.last().ok_or_else(denied)?;
            writeln!(out,"{}",json!({"layer":layer,"input":pin,"start":n,"end":end,"packed":encoded,"tail":tail,"group":last.as_slice(),"selected":selected,"rejected":rejected})).map_err(Error::write)?;
        }
    }
    Ok(())
}
