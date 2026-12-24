use super::{
    Params,
    norm::{Rms, Role},
};
use crate::{
    Result,
    context::Recurrent,
    cpu::{causal, gdn, project, sigmoid},
};

#[cfg(any(test, feature = "cuda"))]
mod probe;

// In the CLI every station is exactly its expression. Only the test or workstation
// build can record a result and substitute an independent operand for the next op.
macro_rules! station {
    ($probe:ident, $field:literal, $value:expr) => {{
        let value = $value;
        #[cfg(any(test, feature = "cuda"))]
        let value = probe::station(&mut $probe, $field, value);
        value
    }};
}

pub(super) struct Linear {
    qkv: Vec<f32>,
    conv: Vec<f32>,
    z: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    neg_exp: [f32; 8],
    bias: Vec<f32>,
    gamma: Rms,
    output: Vec<f32>,
}
fn finite(data: &[f32], stage: &'static str) -> Result<()> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(crate::Error::nonfinite(format!("invalid GDN {stage}")))
    }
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
            neg_exp: neg_exp
                .try_into()
                .map_err(|_| crate::Error::compute("GDN decay width"))?,
            bias: p.tensor("dt_bias", &[8])?,
            gamma: Rms::load(&mut p, Role::Gdn)?,
            output: p.weight("out_proj", &[8, 256])?,
        })
    }
    pub fn forward(&self, x: &[f32; 8], s: &mut Recurrent) -> Result<[f32; 8]> {
        self.step(
            x,
            s,
            #[cfg(any(test, feature = "cuda"))]
            None,
        )
    }

    fn step(
        &self,
        x: &[f32; 8],
        s: &mut Recurrent,
        #[cfg(any(test, feature = "cuda"))] mut trace: Option<&mut probe::Record<'_>>,
    ) -> Result<[f32; 8]> {
        // A ticket can have several rows. Validate the state where it is consumed,
        // not only at the two ticket boundaries (chunks would discard a remainder).
        if s.conv.len() != 3 {
            return Err(crate::Error::compute("invalid GDN history length"));
        }
        if s.memory.len() != 8 * 32 * 32 {
            return Err(crate::Error::compute("invalid GDN memory length"));
        }
        finite(s.conv.as_flattened(), "history")?;
        finite(&s.memory, "memory")?;
        let input = station!(trace, "qkv", project::<512>(&self.qkv, x));
        finite(&input, "projection")?;
        let features = station!(
            trace,
            "features",
            causal(&mut s.conv, &input, &self.conv, 1)
        );
        finite(&features, "convolution")?;
        let a = station!(trace, "alpha", project::<8>(&self.a, x));
        let b = station!(trace, "b", project::<8>(&self.b, x));
        let z = station!(trace, "z", project::<256>(&self.z, x));
        let rate = station!(trace, "rate", self.neg_exp);
        finite(&z, "gate")?;
        finite(&b, "gate")?;
        let mut result = [0.; 256];
        for (h, memory) in s.memory.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
            let [decay] = station!(trace, "decay", [gdn::decay(a[h], self.bias[h], rate[h])?]);
            let [beta] = station!(trace, "beta", [sigmoid(b[h])]);
            // Native order: adjacent V heads share a Q/K pair. Never h % 4.
            let pair = h / 2;
            let qk = pair * 32;
            let j = h * 32;
            let q = station!(
                trace,
                "q",
                gdn::l2(&features[qk..qk + 32])?.map(|v| v / 32f32.sqrt())
            );
            let k = station!(trace, "k", gdn::l2(&features[128 + qk..160 + qk])?);
            let v = station!(trace, "v", std::array::from_fn(|d| features[256 + j + d]));
            let update = gdn::recurrent(memory, q, k, v, decay, beta);
            #[cfg(any(test, feature = "cuda"))]
            if let Some(record) = trace.as_deref_mut() {
                record.head(pair, &update);
            }
            finite(memory, "memory update")?;
            let mut y = station!(trace, "y", update.y);
            finite(&y, "readout")?;
            self.gamma.apply(&mut y)?;
            let normalized = station!(trace, "norm", y);
            let gate: [f32; 32] =
                station!(trace, "gate", std::array::from_fn(|d| sigmoid(z[j + d])));
            let gated: [f32; 32] = station!(
                trace,
                "gated",
                std::array::from_fn(|d| normalized[d] * gate[d])
            );
            result[j..j + 32].copy_from_slice(&gated);
        }
        let output = project(&self.output, &result);
        finite(&output, "output")?;
        Ok(output)
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Linear {
    pub(super) fn norm(&mut self) -> &mut Rms {
        &mut self.gamma
    }
}
