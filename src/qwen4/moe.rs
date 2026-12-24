#[cfg(any(test, feature = "cuda"))]
mod probe;
use super::Params;
use crate::{
    Result,
    cpu::{dot, moe, project, sigmoid},
};

pub(super) struct Experts {
    router: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
    #[cfg(any(test, feature = "cuda"))]
    packed: Option<Vec<u8>>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    shared_weight: Vec<f32>,
}
impl Experts {
    pub fn load(mut p: Params) -> Result<Self> {
        Ok(Self {
            router: p.weight("gate", &[32, 8])?,
            gate_up: p.tensor("experts.gate_up_proj", &[32, 256, 8])?,
            #[cfg(any(test, feature = "cuda"))]
            packed: None,
            down: p.tensor("experts.down_proj", &[32, 8, 128])?,
            shared_gate: p.weight("shared_expert.gate_proj", &[128, 8])?,
            shared_up: p.weight("shared_expert.up_proj", &[128, 8])?,
            shared_down: p.weight("shared_expert.down_proj", &[8, 128])?,
            shared_weight: p.weight("shared_expert_gate", &[1, 8])?,
        })
    }
    pub(super) fn routed(&self, expert: usize, x: &[f32; 8]) -> Result<[f32; 8]> {
        let offset = expert * 2048;
        let (gate, up) = self.gate_up[offset..offset + 2048].split_at(1024);
        #[cfg(not(any(test, feature = "cuda")))]
        let down = &self.down[expert * 1024..(expert + 1) * 1024];
        #[cfg(any(test, feature = "cuda"))]
        let scratch;
        #[cfg(any(test, feature = "cuda"))]
        let down = if let Some(bytes) = &self.packed {
            scratch = crate::cpu::quant::q8_0::expand(bytes, expert)?;
            &scratch[..]
        } else {
            &self.down[expert * 1024..(expert + 1) * 1024]
        };
        moe::expert(gate, up, down, x).map_err(|mut e| {
            e.reason = format!("expert {expert} {}", e.reason);
            e
        })
    }
    pub(super) fn router_logits(&self, x: &[f32; 8]) -> [f32; 32] {
        project(&self.router, x)
    }
    pub(super) fn shared_scale(&self, x: &[f32; 8]) -> Result<f32> {
        Ok(sigmoid(self.shared_logit(x)?))
    }
    fn shared_logit(&self, x: &[f32; 8]) -> Result<f32> {
        let v = dot(&self.shared_weight, x);
        if !v.is_finite() {
            return Err(crate::Error::nonfinite("shared gate logit"));
        }
        Ok(v)
    }
    pub(super) fn shared(&self, x: &[f32; 8]) -> Result<[f32; 8]> {
        let shared = moe::expert(&self.shared_gate, &self.shared_up, &self.shared_down, x)
            .map_err(|mut e| {
                e.reason = format!("shared expert {}", e.reason);
                e
            })?;
        let scale = self.shared_scale(x)?;
        Ok(shared.map(|v| v * scale))
    }
    pub fn forward(&self, x: &[f32; 8]) -> Result<([f32; 8], [usize; 8], [f32; 8])> {
        let (ids, p) = moe::route(self.router_logits(x))?;
        let mut y = [0.; 8];
        for (expert, scale) in ids.into_iter().zip(p) {
            let part = self.routed(expert, x)?;
            for i in 0..8 {
                y[i] += part[i] * scale
            }
        }
        for (v, extra) in y.iter_mut().zip(self.shared(x)?) {
            *v += extra;
        }
        Ok((moe::finite(y, "MoE merge")?, ids, p))
    }
}
#[cfg(any(test, feature = "cuda"))]
impl Experts {
    pub(super) fn pack_down(&self, layer: usize) -> Result<Vec<u8>> {
        crate::cpu::quant::q8_0::convert(layer, &self.down)
    }
    pub(super) fn codes(&self) -> &[u8] {
        self.packed.as_deref().expect("missing Y11 weights")
    }
    pub(super) fn install(&mut self, codes: Vec<u8>) {
        self.down = Vec::new();
        self.packed = Some(codes);
    }
}
