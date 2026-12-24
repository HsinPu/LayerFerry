use super::*;
use crate::qwen4::Qwen4Graph;
impl Qwen4Graph {
    #[cfg(test)]
    pub(crate) fn truncate_ple(&mut self) {
        self.ple.table.pop();
    }
}

use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::qwen4) struct Frozen {
    pub window: [u32; 3],
    pub rows: [usize; 16],
    pub bits: [u16; 16],
    pub embedding: [f32; 16],
    pub raw_key: [f32; 32],
    pub key: [f32; 32],
    pub query: [f32; 32],
    pub value: [f32; 8],
    pub scores: [f32; 4],
    pub gates: [f32; 4],
    pub gated: [f32; 32],
    pub input: [f32; 32],
    pub pre: [f32; 32],
    pub conv: [f32; 32],
    prior: [[f32; 32]; 9],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    mode: String,
    ids: [u32; 10],
    x: Vec<[f32; 32]>,
    frozen: Option<Vec<Frozen>>,
}

impl Qwen4Graph {
    pub(crate) fn ple_stream(&mut self, bytes: &[u8]) -> Result<Value> {
        let Packet {
            mode,
            ids,
            x,
            frozen,
        } = serde_json::from_slice(bytes).unwrap();
        assert_eq!(ids, [7, 0, 42, 248046, 11, 248044, 0, 248319, 9, 42]);
        assert_eq!(x.len(), 10);
        assert_eq!(
            frozen.as_ref().map(Vec::len),
            if mode == "isolated" { Some(10) } else { None }
        );
        let chunks: &[usize] = match mode.as_str() {
            "isolated" | "chain" | "zero" => &[10],
            "cut9" => &[9, 1],
            "cut3" => &[3, 3, 4],
            "swap" => {
                let (a, b) = self.ple.table.split_at_mut(72);
                a.swap_with_slice(&mut b[..72]);
                &[10]
            }
            _ => panic!("unknown PLE plan"),
        };
        let mut state = History::default();
        let mut rows = Vec::new();
        for &count in chunks {
            let mut pending = state.clone();
            let start = rows.len();
            for pos in start..start + count {
                let f = frozen.as_ref().map(|v| &v[pos]);
                if let Some(frame) = f {
                    pending = History::default();
                    pending.conv = frame.prior;
                    for &id in &ids[pos.saturating_sub(2)..pos] {
                        pending.advance(id);
                    }
                }
                let id = if mode == "zero" && ids[pos] == 0 {
                    248044
                } else {
                    ids[pos]
                };
                let mut row = json!({});
                let mut input = x[pos];
                self.ple
                    .apply(&mut input, id, &mut pending, Some(&mut row), f)?;
                rows.push(row);
            }
            state = pending;
        }
        Ok(json!({"mode":mode,"chunks":chunks,"rows":rows}))
    }
    #[cfg(test)]
    pub(crate) fn poison_ple(&mut self) {
        self.ple.kernel[3] = f32::NAN;
    }
}

#[test]
fn y07_ple_signed_floor() {
    for (s, want) in [
        (-4., 0.11920292),
        (-1e-8, 0.49975),
        (0., 0.5),
        (-0., 0.5),
        (1e-8, 0.50025),
        (4., 0.8807971),
    ] {
        let got = Ple::gates([s; 4]).unwrap();
        assert!(got.iter().all(|v| (*v - want).abs() < 1e-6));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(Ple::gates([bad; 4]).unwrap_err().code, "NONFINITE");
    }
}
#[cfg(feature = "cuda")]
impl Qwen4Graph {
    pub(crate) fn mapped_ple(&mut self) -> Value {
        let p = &mut self.ple;
        let rows = p.rows([42, 0, 7]);
        let original = p.table.clone();
        let clean = rows.map(|i| p.table[i]);
        let mut order: Vec<_> = (0..128usize).collect();
        order.sort_by_key(|i| i.to_string());
        for (chunk, index) in p.table.as_chunks_mut::<72>().0.iter_mut().zip(order) {
            chunk.copy_from_slice(&original[index * 72..index * 72 + 72]);
        }
        let bad = rows.map(|i| p.table[i]);
        p.table = original;
        json!({"rows":rows,"clean":clean,"lexical":bad,"restored":rows.map(|i|p.table[i])})
    }
}
