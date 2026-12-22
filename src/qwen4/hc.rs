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
        let latent = project::<4>(&self.down, &n).map(|v| silu(v / 4.));
        let gate = project::<32>(&self.up, &latent).map(sigmoid);
        let mixed = std::array::from_fn(|d| {
            (0..4)
                .map(|lane| {
                    let i = lane * 8 + d;
                    gate[i] * n[i]
                })
                .sum::<f32>()
                / 4.
        });
        Ok((mixed, n))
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
        Ok((
            mixed,
            project::<4>(&self.inject, &n).map(|v| 2. * sigmoid(v / 4.)),
        ))
    }
    pub fn add(x: &mut [f32; 32], gate: [f32; 4], y: [f32; 8]) {
        for (lane, scale) in x.as_chunks_mut::<8>().0.iter_mut().zip(gate) {
            for (v, d) in lane.iter_mut().zip(y) {
                *v += scale * d
            }
        }
    }
}

#[cfg(test)]
impl Mix {
    pub(super) fn norm(&mut self) -> &mut Rms {
        &mut self.gamma
    }
}
#[cfg(test)]
impl Residual {
    pub(super) fn norm(&mut self) -> &mut Rms {
        self.mix.norm()
    }
}
