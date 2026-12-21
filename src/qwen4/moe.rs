use super::Params;
use crate::{
    Result,
    cpu::{dot, moe, project, sigmoid},
};

pub(super) struct Experts {
    router: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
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
            down: p.tensor("experts.down_proj", &[32, 8, 128])?,
            shared_gate: p.weight("shared_expert.gate_proj", &[128, 8])?,
            shared_up: p.weight("shared_expert.up_proj", &[128, 8])?,
            shared_down: p.weight("shared_expert.down_proj", &[8, 128])?,
            shared_weight: p.weight("shared_expert_gate", &[1, 8])?,
        })
    }
    pub fn forward(&self, x: &[f32; 8]) -> Result<([f32; 8], [usize; 8], [f32; 8])> {
        let (ids, p) = moe::route(project(&self.router, x))?;
        let mut y = [0.; 8];
        for (expert, scale) in ids.into_iter().zip(p) {
            let offset = expert * 2048;
            let (gate, up) = self.gate_up[offset..offset + 2048].split_at(1024);
            let down = &self.down[expert * 1024..(expert + 1) * 1024];
            let part = moe::expert(gate, up, down, x);
            for i in 0..8 {
                y[i] += part[i] * scale
            }
        }
        let shared = moe::expert(&self.shared_gate, &self.shared_up, &self.shared_down, x);
        let scale = sigmoid(dot(&self.shared_weight, x));
        for i in 0..8 {
            y[i] += shared[i] * scale
        }
        Ok((y, ids, p))
    }
}
