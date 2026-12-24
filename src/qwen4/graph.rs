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

#[cfg(test)]
impl Qwen4Graph {
    pub(crate) fn test_embedding(&mut self) -> &mut Vec<f32> {
        &mut self.embedding
    }
    pub(crate) fn probe_lanes(&self) -> Vec<serde_json::Value> {
        use super::hc::Residual;
        use serde_json::json;
        (0..4)
            .map(|lane| {
                let mut x = [0.; 32];
                let y: [f32; 8] = std::array::from_fn(|j| (j as f32 - 3.) / 8.);
                x[8 * lane..8 * lane + 8].copy_from_slice(&y);
                let blocks: Vec<_> = self
                    .layers
                    .iter()
                    .flat_map(|layer| [&layer.attn_mix, &layer.mlp_mix])
                    .map(|mix| {
                        let (mixed, gate) = mix.input(&x).unwrap();
                        let mut injected = x;
                        Residual::add(&mut injected, gate, y);
                        json!({"mixed":mixed,"gate":gate,"injected":injected})
                    })
                    .collect();
                json!({"blocks":blocks,"hidden":self.output.logits(&x).unwrap().0})
            })
            .collect()
    }
}
#[cfg(any(test, feature = "cuda"))]
impl Qwen4Graph {
    pub(crate) fn packed_layers(&self) -> impl Iterator<Item = &[u8]> {
        self.layers.iter().map(|l| l.experts.codes())
    }
    pub(crate) fn quantize_down(&mut self, id: &crate::contract::identity::Hash) -> Result<String> {
        use crate::model::quant::layout;
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        let mut staged = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let data = layer.experts.pack_down(i)?;
            digest.update(&data);
            staged.push(data);
        }
        let layout = layout::verified(id, &digest.finalize().into())?;
        for (layer, bytes) in self.layers.iter_mut().zip(staged) {
            layer.experts.install(bytes);
        }
        Ok(layout)
    }
}
#[cfg(any(test, feature = "cuda"))]
impl Qwen4Graph {
    pub(crate) fn route_moe(&self, layer: usize, x: &[f32; 8]) -> Result<crate::experts::Route> {
        let (ids, weights) = crate::cpu::moe::route(self.layers[layer].experts.router_logits(x))?;
        Ok(crate::experts::Route { ids, weights })
    }
    pub(crate) fn moe_gates(&self, layer: usize, x: &[f32; 8]) -> Result<([f32; 32], f32)> {
        let e = &self.layers[layer].experts;
        Ok((e.router_logits(x), e.shared_scale(x)?))
    }
    pub(crate) fn probe_moe(
        &self,
        layer: usize,
        x: &[f32; 8],
    ) -> Result<([f32; 8], [usize; 8], [f32; 8])> {
        self.layers[layer].experts.forward(x)
    }
    pub(crate) fn dispatch(
        &self,
        plan: &crate::experts::Plan<'_>,
        inputs: &[[f32; 8]],
    ) -> Result<crate::experts::Batch> {
        let experts = &self.layers[plan.layer()].experts;
        plan.run(
            inputs,
            |job, x| experts.routed(job.expert, x),
            |x| experts.shared(x),
        )
    }
}
