//! Private, CPU-only, Y07 operator observations. Workstation accepts only pinned operands.
use super::*;

#[cfg(test)]
fn fixture() -> Linear {
    Linear {
        qkv: vec![0.; 512 * 8],
        conv: vec![1.; 512 * 4],
        z: vec![0.; 256 * 8],
        a: vec![0.; 8 * 8],
        b: vec![0.; 8 * 8],
        neg_exp: [-1.; 8],
        bias: vec![0.; 8],
        gamma: Rms::unit(Role::Gdn),
        output: vec![1.; 8 * 256],
    }
}

#[test]
fn y07_gdn_decay_is_checked_even_for_zero_keys() {
    let mut op = fixture();
    let mut state = Recurrent::default();
    state.memory[0] = 1.;
    for _ in 0..4 {
        op.forward(&[0.; 8], &mut state).unwrap();
    }
    assert_eq!(state.memory[0], 1. / 16.);
    // Zero keys and a zero initial memory would otherwise hide invalid rates.
    for a in [-0., 1., f32::NEG_INFINITY, f32::NAN] {
        op.neg_exp[7] = a;
        let err = op.forward(&[0.; 8], &mut Recurrent::default()).unwrap_err();
        assert!(err.reason.contains("GDN decay"));
    }
    op.neg_exp[7] = -1.;
    op.bias[7] = f32::INFINITY;
    assert!(op.forward(&[0.; 8], &mut Recurrent::default()).is_err());
}

#[test]
fn y07_gdn_finite_input_overflow_cannot_publish() {
    for stage in [
        "projection",
        "convolution",
        "gate",
        "memory update",
        "output",
    ] {
        let mut op = fixture();
        let mut state = Recurrent::default();
        let mut x = [1.; 8];
        match stage {
            "projection" => {
                op.qkv[0] = 2.;
                x[0] = f32::MAX;
            }
            "convolution" => {
                op.qkv[0] = f32::MAX;
                op.conv[3] = 2.;
            }
            "gate" => {
                op.b[0] = 2.;
                x[0] = f32::MAX;
            }
            "memory update" => {
                op.bias[0] = -200.;
                for j in 0..32 {
                    op.qkv[(128 + j) * 8] = 1.;
                    state.memory[32 * j] = f32::MAX;
                }
            }
            _ => {
                op.qkv[0] = 1.;
                op.qkv[128 * 8] = 1.;
                op.qkv[256 * 8] = 1.;
                op.output[0] = f32::MAX;
            }
        }
        let error = op.forward(&x, &mut state).unwrap_err();
        assert_eq!(error.code, "NONFINITE");
        assert_eq!(error.reason, format!("invalid GDN {stage}"));
    }
}

use crate::qwen4::{Qwen4Graph, graph::Attention};
use std::collections::BTreeMap;

// Each call records the actual answer first. Only isolated runs consume another operand.
pub(super) struct Record<'a> {
    frozen: Option<&'a [f32]>,
    columns: BTreeMap<&'static str, Vec<f32>>,
}

fn take<'a>(words: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (values, rest) = words.split_at(n);
    *words = rest;
    values
}

pub(super) fn station<const D: usize>(
    rec: &mut Option<&mut Record<'_>>,
    name: &'static str,
    actual: [f32; D],
) -> [f32; D] {
    let Some(rec) = rec else { return actual };
    rec.columns
        .entry(name)
        .or_default()
        .extend_from_slice(&actual);
    match rec.frozen.as_mut() {
        None => actual,
        Some(words) => take(words, D).try_into().unwrap(),
    }
}

impl Record<'_> {
    pub(super) fn head(&mut self, pair: usize, u: &gdn::Update) {
        self.columns.entry("pair").or_default().push(pair as f32);
        self.columns
            .entry("read")
            .or_default()
            .extend_from_slice(&u.read);
        self.columns
            .entry("delta")
            .or_default()
            .extend_from_slice(&u.delta);
    }
    fn finish(mut self, x: &[f32; 8], state: &Recurrent, out: &[f32; 8], dest: &mut Vec<u8>) {
        assert!(self.frozen.is_none_or(|s| s.is_empty()));
        for name in [
            "x", "qkv", "features", "tail", "alpha", "b", "z", "rate", "decay", "beta", "pair",
            "q", "k", "v", "read", "delta", "memory", "y", "norm", "gate", "gated", "output",
        ] {
            let values: &[f32] = match name {
                "x" => x,
                "tail" => state.conv.as_flattened(),
                "memory" => &state.memory,
                "output" => out,
                _ => &self.columns[name],
            };
            for value in values {
                assert!(value.is_finite());
                dest.extend_from_slice(&value.to_le_bytes());
            }
            self.columns.remove(name);
        }
        assert!(self.columns.is_empty());
    }
}

impl Qwen4Graph {
    pub(crate) fn probe_gdn(
        &mut self,
        layer: usize,
        mode: &str,
        chunks: &[usize],
        words: &[f32],
    ) -> Result<Vec<u8>> {
        let Attention::Linear(_, op) = &mut self.layers[layer].attention else {
            panic!("not a GDN layer")
        };
        if mode == "reverse" {
            // This graph is owned by one disposable test process.
            for kernel in op.conv.as_chunks_mut::<4>().0 {
                kernel.reverse();
            }
        }
        let width = words.len() / 39;
        assert!(width >= 8 && words.len() == width * 39);
        if mode != "isolated" {
            assert_eq!(width, 8);
        }
        let mut committed = Recurrent::default();
        let mut bytes = Vec::new();
        let mut cursor = 0;
        for &count in chunks {
            let mut pending = committed.clone();
            if mode == "drop" && cursor == 3 {
                pending.conv[2].fill(0.);
            }
            for pos in cursor..cursor + count {
                let mut row = &words[pos * width..(pos + 1) * width];
                let x: &[f32; 8] = take(&mut row, 8).try_into().unwrap();
                if mode == "isolated" {
                    pending
                        .conv
                        .as_flattened_mut()
                        .copy_from_slice(take(&mut row, 3 * 512));
                    pending.memory.copy_from_slice(take(&mut row, 8 * 1024));
                }
                let mut record = Record {
                    frozen: (mode == "isolated").then_some(row),
                    columns: BTreeMap::new(),
                };
                let out = op.step(x, &mut pending, Some(&mut record))?;
                record.finish(x, &pending, &out, &mut bytes);
            }
            committed = pending;
            cursor += count;
        }
        assert_eq!(cursor, 39);
        Ok(bytes)
    }
}
#[test]
fn y07_gdn_norm_overflow_must_not_look_like_a_zero_head() {
    for channel in [0, 128] {
        let mut op = fixture();
        op.qkv[channel * 8] = 1.0e25;
        let err = op.forward(&[1.; 8], &mut Recurrent::default()).unwrap_err();
        assert_eq!(err.code, "NONFINITE");
        assert_eq!(err.reason, "invalid GDN Q/K norm");
    }
    let mut op = fixture();
    op.qkv[0] = 1.;
    let mut state = Recurrent::default();
    state.memory[0] = 1.0e25;
    let err = op.forward(&[1.; 8], &mut state).unwrap_err();
    assert_eq!(err.code, "NONFINITE");
    assert_eq!(err.reason, "invalid GDN output norm");
}
