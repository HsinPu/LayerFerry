//! Bounded single-device probes; never exposed by the inference CLI.
use super::{Context, Result, Value, check, cu, json, memory::Arena};
use sha2::{Digest, Sha256};
#[path = "edges.rs"]
pub(super) mod edges;
#[path = "gdn.rs"]
pub(super) mod gdn;
#[path = "moe.rs"]
pub(super) mod moe;
#[path = "qsa.rs"]
pub(super) mod qsa;
use std::{
    ffi::{CStr, c_void},
    ptr,
};
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ops.cubin"));
const AXES: [[usize; 3]; 7] = [
    [0; 3],
    [1; 3],
    [511; 3],
    [2048; 3],
    [4095; 3],
    [4223; 3],
    [17, 53, 91],
];
#[derive(Clone, Copy)]
enum Op {
    Rms,
    Silu,
    Rope,
}
impl Op {
    fn symbol(self) -> &'static CStr {
        match self {
            Self::Rms => c"lf_rms",
            Self::Silu => c"lf_silu",
            Self::Rope => c"lf_rope",
        }
    }
    fn layout(self, w: usize) -> Result<usize> {
        match (self, w) {
            (Self::Rms, 8 | 32 | 64 | 128) => Ok(w),
            (Self::Silu, 257) => Ok(1),
            (Self::Rope, 64 | 128) => Ok(AXES.len() * 8),
            _ => Err("bad kernel layout".into()),
        }
    }
}
struct Module(cu::CUmodule);
impl Drop for Module {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cu::cuModuleUnload(self.0);
            }
        }
    }
}
impl Module {
    fn load() -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: trusted embedded sm_75 ELF image, never a user-supplied address.
        unsafe {
            check(cu::cuModuleLoadData(&mut raw, IMAGE.as_ptr().cast()))?;
        }
        Ok(Self(raw))
    }
    fn close(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.0, ptr::null_mut());
        unsafe { check(cu::cuModuleUnload(raw)) }
    }
    fn launch(
        &self,
        arena: &Arena<'_>,
        op: Op,
        w: usize,
        x: &[f32],
        aux: &[f32],
    ) -> Result<Vec<f32>> {
        if aux.len() != op.layout(w)?
            || x.len() != AXES.len() * w
            || !x.iter().chain(aux).all(|v| v.is_finite())
        {
            return Err("invalid kernel input".into());
        }
        let bytes = |data: &[f32]| {
            data.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut input = arena.take(x.len() * 4)?;
        let mut param = arena.take(aux.len() * 4)?;
        let mut output = arena.take(x.len() * 4)?;
        let mut data = vec![0xff; 4 * x.len()];
        input.upload(&bytes(x))?;
        param.upload(&bytes(aux))?;
        output.upload(&data)?;
        let (mut a, mut b, mut c, mut width) =
            (input.address(), param.address(), output.address(), w as u32);
        let mut args = [
            ptr::from_mut(&mut a).cast::<c_void>(),
            ptr::from_mut(&mut b).cast(),
            ptr::from_mut(&mut c).cast(),
            ptr::from_mut(&mut width).cast(),
        ];
        let mut fun = ptr::null_mut();
        // SAFETY: matching CUdeviceptr × 3 and u32 ABI. Exact lengths checked above;
        // one thread/channel and one block/row. All blocks live until synchronization.
        unsafe {
            check(cu::cuModuleGetFunction(
                &mut fun,
                self.0,
                op.symbol().as_ptr(),
            ))?;
            check(cu::cuLaunchKernel(
                fun,
                AXES.len() as u32,
                1,
                1,
                width,
                1,
                1,
                0,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
            check(cu::cuCtxSynchronize())?;
        }
        output.download(&mut data)?;
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }
}
fn fixture(op: Op, w: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let mut aux = vec![0.; op.layout(w)?];
    let mut x: Vec<f32> = (0..w * AXES.len())
        .map(|i| ((i * 19 + 3) % 113) as f32 / 11. - 5.)
        .collect();
    if matches!(op, Op::Rms) {
        x[..w].fill(0.);
        x[w..2 * w].fill(1e-7);
        for (i, v) in aux.iter_mut().enumerate() {
            *v = (i % 13) as f32 / 5. - 1.;
        }
    }
    if matches!(op, Op::Silu) {
        x[..5].copy_from_slice(&[-100., -0., 0., 1e-7, 100.]);
    }
    let mut y = x.clone();
    for (r, row) in y.chunks_exact_mut(w).enumerate() {
        match op {
            Op::Rms => {
                let energy: f32 = row.iter().map(|v| v * v).sum();
                let inv = (energy / w as f32 + 1e-6).sqrt().recip();
                for (v, g) in row.iter_mut().zip(&aux) {
                    *v = *v * inv * g;
                }
            }
            Op::Silu => {
                for v in row {
                    let f = f64::from(*v);
                    *v = (f / (1. + (-f).exp())) as f32;
                }
            }
            Op::Rope => {
                for i in 0..8 {
                    let theta = AXES[r][i % 3] as f32 * 10_000_000f32.powf(i as f32 / 8.).recip();
                    aux[r * 8 + i] = theta;
                    let (s, c) = theta.sin_cos();
                    let (a, b) = (row[i], row[i + 8]);
                    row[i] = a * c - b * s;
                    row[i + 8] = b * c + a * s;
                }
            }
        }
    }
    Ok((x, aux, y))
}
fn compare(op: Op, w: usize, actual: &[f32], expected: &[f32]) -> Result<Value> {
    op.layout(w)?;
    if actual.len() != w * AXES.len() || expected.len() != actual.len() {
        return Err("truncated operator".into());
    }
    let mut peak = 0f32;
    let mut ratio = 0f32;
    let mut hash = Sha256::new();
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let delta = (a - b).abs();
        let limit = 1e-5 + 1e-5 * b.abs();
        if !a.is_finite()
            || !b.is_finite()
            || delta > limit
            || (matches!(op, Op::Rope) && i % w >= 16 && a.to_bits() != b.to_bits())
        {
            return Err(format!("{:?} at {i}: {a} vs {b}", op.symbol()));
        }
        peak = peak.max(delta);
        ratio = ratio.max(delta / limit);
        hash.update(a.to_le_bytes());
    }
    let name = &op.symbol().to_str().unwrap()[3..];
    Ok(
        json!({"op":name,"width":w,"count":actual.len(),"max_abs":peak,"max_ratio":ratio,"sha256":format!("{:x}",hash.finalize())}),
    )
}
pub(super) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let module = Module::load()?;
    let arena = Arena::new(ctx, free, 1 << 20)?;
    let mut cases = vec![];
    for (op, w) in [
        (Op::Rms, 8),
        (Op::Rms, 32),
        (Op::Rms, 64),
        (Op::Rms, 128),
        (Op::Silu, 257),
        (Op::Rope, 64),
        (Op::Rope, 128),
    ] {
        let (x, aux, y) = fixture(op, w)?;
        let got = module.launch(&arena, op, w, &x, &aux)?;
        cases.push(compare(op, w, &got, &y)?);
    }
    let (mut x, g, y) = fixture(Op::Rms, 8)?;
    x[0] = f32::MAX;
    let bad = module.launch(&arena, Op::Rms, 8, &x, &g)?;
    if !bad[..8].iter().all(|v| v.is_nan()) || compare(Op::Rms, 8, &bad, &y).is_ok() {
        return Err("RMS overflow accepted".into());
    }
    if bad[8..].iter().zip(&y[8..]).any(|(&v, &expected)| {
        !v.is_finite() || (v - expected).abs() > 1e-5 + 1e-5 * expected.abs()
    }) {
        return Err("overflow contaminated another row".into());
    }
    arena.release()?;
    module.close()?;
    Ok(
        json!({"cases":cases,"overflow_rejected":true,"cubin":format!("{:x}",Sha256::digest(IMAGE))}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shape_and_nonfinite() {
        assert!(Op::Rope.layout(8).is_err());
        let (_, _, mut y) = fixture(Op::Rms, 32).unwrap();
        assert!(compare(Op::Rms, 32, &y[1..], &y).is_err());
        y[2] = f32::NAN;
        assert!(compare(Op::Rms, 32, &y, &y).is_err());
    }
    #[test]
    fn suffix_is_bit_exact() {
        let (_, _, y) = fixture(Op::Rope, 64).unwrap();
        let mut bad = y.clone();
        bad[16] = bad[16].next_up();
        assert!(compare(Op::Rope, 64, &bad, &y).is_err());
    }
}
