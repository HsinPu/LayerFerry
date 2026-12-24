#[cfg(any(test, feature = "cuda"))]
mod probe;
use super::{
    Params,
    norm::{Rms, Role},
};
use crate::{
    Result,
    cpu::{project, sigmoid, silu},
};

pub(super) struct Mix {
    gamma: Rms,
    down: Vec<f32>,
    up: Vec<f32>,
}
pub(super) struct Residual {
    mix: Mix,
    inject: Vec<f32>,
}

// A saturated sigmoid can hide an infinite projection behind a finite gate.
fn checked<const N: usize>(values: [f32; N], stage: &str) -> Result<[f32; N]> {
    if let Some(channel) = values.iter().position(|v| !v.is_finite()) {
        return Err(crate::Error::nonfinite(format!(
            "HC {stage} channel {channel}"
        )));
    }
    Ok(values)
}

impl Mix {
    pub fn load(p: &mut Params) -> Result<Self> {
        Ok(Self {
            gamma: Rms::load(p, Role::Hc)?,
            down: p.weight("input_mix_weight_down", &[4, 32])?,
            up: p.weight("input_mix_weight_up", &[32, 4])?,
        })
    }
    pub fn apply(&self, x: &[f32; 32]) -> Result<([f32; 8], [f32; 32])> {
        let mut n = *x;
        self.gamma.apply(&mut n)?;
        let latent = Self::activate(self.down_project(&n)?);
        let gate = Self::coefficients(self.up_project(&latent)?);
        Ok((Self::reduce(&n, &gate)?, n))
    }
    fn down_project(&self, n: &[f32; 32]) -> Result<[f32; 4]> {
        checked(project(&self.down, n), "down")
    }
    fn activate(down: [f32; 4]) -> [f32; 4] {
        down.map(|v| silu(v / 4.))
    }
    fn up_project(&self, latent: &[f32; 4]) -> Result<[f32; 32]> {
        checked(project(&self.up, latent), "up")
    }
    fn coefficients(up: [f32; 32]) -> [f32; 32] {
        up.map(sigmoid)
    }
    fn reduce(n: &[f32; 32], gate: &[f32; 32]) -> Result<[f32; 8]> {
        let mixed = std::array::from_fn(|d| {
            (0..4)
                .map(|lane| {
                    let i = lane * 8 + d;
                    gate[i] * n[i]
                })
                .sum::<f32>()
                / 4.
        });
        checked(mixed, "mix")
    }
}
impl Residual {
    pub fn load(mut p: Params) -> Result<Self> {
        Ok(Self {
            mix: Mix::load(&mut p)?,
            inject: p.weight("block_inject_weight", &[4, 32])?,
        })
    }
    pub fn input(&self, x: &[f32; 32]) -> Result<([f32; 8], [f32; 4])> {
        let (mixed, n) = self.mix.apply(x)?;
        Ok((mixed, Self::gates(self.injection(&n)?)))
    }
    fn injection(&self, n: &[f32; 32]) -> Result<[f32; 4]> {
        checked(project(&self.inject, n), "inject")
    }
    fn gates(raw: [f32; 4]) -> [f32; 4] {
        raw.map(|v| 2. * sigmoid(v / 4.))
    }
    pub fn add(x: &mut [f32; 32], gate: [f32; 4], y: [f32; 8]) {
        for (lane, scale) in x.as_chunks_mut::<8>().0.iter_mut().zip(gate) {
            for (v, d) in lane.iter_mut().zip(y) {
                *v += scale * d
            }
        }
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Mix {
    pub(super) fn norm(&mut self) -> &mut Rms {
        &mut self.gamma
    }
}
#[cfg(any(test, feature = "cuda"))]
impl Residual {
    pub(super) fn norm(&mut self) -> &mut Rms {
        self.mix.norm()
    }
}
