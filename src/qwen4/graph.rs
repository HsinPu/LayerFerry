use super::{
    Params, gdn::Linear, hc::Residual, moe::Experts, output::Output, ple::Ple, qsa::Indexed,
};
use crate::{
    Result,
    model::{Weights, profiles::VOCAB},
};

pub(crate) struct Qwen4Graph {
    pub(super) embedding: Vec<f32>,
    pub(super) ple: Ple,
    pub(super) layers: Vec<Layer>,
    pub(super) output: Output,
}
pub(super) enum Attention {
    Linear(usize, Linear),
    Indexed(usize, Indexed),
}
pub(super) struct Layer {
    pub attn_mix: Residual,
    pub attention: Attention,
    pub mlp_mix: Residual,
    pub experts: Experts,
}

impl Qwen4Graph {
    pub fn load(mut w: Weights) -> Result<Self> {
        let embedding = w.floats(
            "model.language_model.embed_tokens.weight",
            &[VOCAB as u64, 8],
        )?;
        let ple = Ple::load(Params::new(&mut w, "model.language_model.layers.1.ple"))?;
        let mut layers = Vec::with_capacity(8);
        for i in 0..8 {
            let root = format!("model.language_model.layers.{i}");
            let attention = if i % 4 == 3 {
                Attention::Indexed(
                    i / 4,
                    Indexed::load(Params::new(&mut w, format!("{root}.self_attn")))?,
                )
            } else {
                Attention::Linear(
                    i - i / 4,
                    Linear::load(Params::new(&mut w, format!("{root}.linear_attn")))?,
                )
            };
            layers.push(Layer {
                attn_mix: Residual::load(Params::new(
                    &mut w,
                    format!("{root}.attn_hyper_connection"),
                ))?,
                attention,
                mlp_mix: Residual::load(Params::new(
                    &mut w,
                    format!("{root}.mlp_hyper_connection"),
                ))?,
                experts: Experts::load(Params::new(&mut w, format!("{root}.mlp")))?,
            });
        }
        let output = Output::load(&mut w)?;
        w.finish()?;
        Ok(Self {
            embedding,
            ple,
            layers,
            output,
        })
    }
}
