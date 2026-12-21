use super::Params;
use crate::{
    Result,
    context::Recurrent,
    cpu::{causal, gdn, norm, project, sigmoid},
};

pub(super) struct Linear {
    qkv: Vec<f32>,
    conv: Vec<f32>,
    z: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    neg_exp: Vec<f32>,
    bias: Vec<f32>,
    gamma: Vec<f32>,
    output: Vec<f32>,
}
impl Linear {
    pub fn load(mut p: Params) -> Result<Self> {
        let mut neg_exp = p.tensor("A_log", &[8])?;
        for x in &mut neg_exp {
            *x = -x.exp()
        }
        Ok(Self {
            qkv: p.weight("in_proj_qkv", &[512, 8])?,
            conv: p.weight("conv1d", &[512, 1, 4])?,
            z: p.weight("in_proj_z", &[256, 8])?,
            a: p.weight("in_proj_a", &[8, 8])?,
            b: p.weight("in_proj_b", &[8, 8])?,
            neg_exp,
            bias: p.tensor("dt_bias", &[8])?,
            gamma: p.weight("norm", &[32])?,
            output: p.weight("out_proj", &[8, 256])?,
        })
    }
    pub fn forward(&self, x: &[f32; 8], s: &mut Recurrent) -> [f32; 8] {
        let input = project::<512>(&self.qkv, x);
        let features = causal(&mut s.conv, &input, &self.conv, 1);
        let a = project::<8>(&self.a, x);
        let b = project::<8>(&self.b, x);
        let z = project::<256>(&self.z, x);
        let mut result = [0.; 256];
        for (h, memory) in s
            .memory
            .as_chunks_mut::<{ 32 * 32 }>()
            .0
            .iter_mut()
            .enumerate()
        {
            // Native V order, with two consecutive V heads per Q/K pair.
            let qk = (h / 2) * 32;
            let j = h * 32;
            let decay = gdn::decay(a[h], self.bias[h], self.neg_exp[h]);
            let mut y = gdn::recurrent(
                memory,
                &features[qk..qk + 32],
                &features[128 + qk..160 + qk],
                &features[256 + j..288 + j],
                decay,
                b[h],
            );
            norm(&mut y, &self.gamma, 32);
            for d in 0..32 {
                result[j + d] = y[d] * sigmoid(z[j + d])
            }
        }
        project(&self.output, &result)
    }
}
