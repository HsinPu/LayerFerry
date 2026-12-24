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
        Ok((hidden, self.project_hidden(&hidden)?))
    }
    fn project_hidden(&self, hidden: &[f32; 8]) -> Result<Vec<f32>> {
        // A partial final row must not silently reduce the vocabulary.
        let (rows, tail) = self.head.as_chunks::<8>();
        if rows.len() != VOCAB || !tail.is_empty() {
            return Err(crate::Error::compute("invalid LM head layout"));
        }
        let scores: Vec<_> = rows.iter().map(|row| dot(row, hidden)).collect();
        if let Some(id) = scores.iter().position(|s| !s.is_finite()) {
            return Err(crate::Error::nonfinite(format!(
                "non-finite LM head at slot {id}"
            )));
        }
        Ok(scores)
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Output {
    pub(super) fn test_mix(&self) -> &Mix {
        &self.mix
    }
    pub(super) fn norm(&mut self) -> &mut super::norm::Rms {
        self.mix.norm()
    }
}

#[cfg(any(test, feature = "cuda"))]
impl super::Qwen4Graph {
    pub(crate) fn isolated_head(&self, hidden: &[f32; 8]) -> Result<Vec<f32>> {
        self.output.project_hidden(hidden)
    }
    pub(crate) fn substitute_embedding(&mut self) {
        self.output.head.copy_from_slice(&self.embedding);
    }
    pub(crate) fn test_head(&mut self) -> &mut Vec<f32> {
        &mut self.output.head
    }
}
