use super::{Params, hc::Mix};
use crate::{
    Result,
    cpu::dot,
    model::{Weights, profiles::VOCAB},
};

pub(super) struct Output {
    mix: Mix,
    head: Vec<f32>,
}
impl Output {
    pub fn load(w: &mut Weights) -> Result<Self> {
        let mix = Mix::load(&mut Params::new(
            w,
            "model.language_model.hyper_connection_mixer",
        ))?;
        Ok(Self {
            mix,
            head: w.floats("lm_head.weight", &[VOCAB as u64, 8])?,
        })
    }
    pub fn logits(&self, x: &[f32; 32]) -> Result<([f32; 8], Vec<f32>)> {
        let hidden = self.mix.apply(x)?.0;
        Ok((
            hidden,
            self.head
                .as_chunks::<8>()
                .0
                .iter()
                .map(|row| dot(row, &hidden))
                .collect(),
        ))
    }
}

#[cfg(test)]
impl Output {
    pub(super) fn norm(&mut self) -> &mut super::norm::Rms {
        self.mix.norm()
    }
}
