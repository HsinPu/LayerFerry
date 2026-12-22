use super::{
    Params,
    norm::{Rms, Role},
};
use crate::{
    Error, Result,
    context::History,
    cpu::{causal, dot, project, sigmoid},
    model::bf16,
};

pub(super) struct Ple {
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
    table: Vec<u16>,
    key: Vec<f32>,
    value: Vec<f32>,
    key_norm: Rms,
    query_norm: Rms,
    conv_norm: Rms,
    kernel: Vec<f32>,
}
impl Ple {
    pub fn load(mut p: Params) -> Result<Self> {
        let root = format!("{}.ple_embedding", p.prefix);
        let multipliers = p.w.integers(&format!("{root}.layer_multipliers"))?;
        let sizes = p.w.integers(&format!("{root}.ngram_heads_vocab_sizes"))?;
        let offsets = p.w.integers(&format!("{root}.ngram_heads_offsets"))?;
        let mut end = 0;
        for (&n, &offset) in sizes.iter().zip(&offsets) {
            if n <= 0 || offset != end || n > 9216 - end {
                return Err(Error::mismatch("PLE row partition"));
            }
            end += n;
        }
        if end != 9186 {
            return Err(Error::mismatch("PLE logical length"));
        }
        Ok(Self {
            multipliers,
            sizes,
            offsets,
            table: p.w.table()?,
            key: p.weight("key_proj", &[32, 16])?,
            value: p.weight("value_proj", &[8, 16])?,
            key_norm: Rms::load(&mut p, Role::PleKey)?,
            query_norm: Rms::load(&mut p, Role::PleQuery)?,
            conv_norm: Rms::load(&mut p, Role::PleConv)?,
            kernel: p.weight("conv1d", &[32, 1, 4])?,
        })
    }
    pub fn rows(&self, ids: [u32; 3]) -> [usize; 16] {
        let mix = |i: usize| u64::from(ids[i]).wrapping_mul(self.multipliers[i] as u64);
        let pair = mix(0) ^ mix(1);
        let triple = pair ^ mix(2);
        std::array::from_fn(|i| {
            let x = if i < 8 { pair } else { triple };
            self.offsets[i] as usize + (x % self.sizes[i] as u64) as usize
        })
    }
    pub fn apply(
        &self,
        x: &mut [f32; 32],
        id: u32,
        state: &mut History,
        #[cfg(test)] probe: Option<&mut serde_json::Value>,
    ) -> Result<[usize; 16]> {
        let rows = self.rows(state.advance(id));
        let embedding = rows.map(|r| bf16(self.table[r]));
        let mut key = project::<32>(&self.key, &embedding);
        let value = project::<8>(&self.value, &embedding);
        let mut query = *x;
        self.key_norm.apply(&mut key)?;
        self.query_norm.apply(&mut query)?;
        let mut gated = [0.; 32];
        #[cfg(test)]
        let mut scores = Vec::new();
        #[cfg(test)]
        let mut gates = Vec::new();
        for ((q, k), out) in query
            .as_chunks::<8>()
            .0
            .iter()
            .zip(key.as_chunks::<8>().0)
            .zip(gated.as_chunks_mut::<8>().0)
        {
            let s = dot(q, k) / 8f32.sqrt();
            let gate = sigmoid(if s == 0. {
                0.
            } else {
                s.abs().max(1e-6).sqrt().copysign(s)
            });
            #[cfg(test)]
            if probe.is_some() {
                scores.push(s);
                gates.push(gate);
            }
            for (v, y) in out.iter_mut().zip(value) {
                *v = gate * y
            }
        }
        let mut input = gated;
        self.conv_norm.apply(&mut input)?;
        let conv = causal(&mut state.conv, &input, &self.kernel, 3);
        for i in 0..32 {
            x[i] += gated[i] + conv[i]
        }
        #[cfg(test)]
        if let Some(dest) = probe {
            *dest = serde_json::json!({
                "bits":rows.map(|r|self.table[r]), "embedding":embedding,
                "key":key, "query":query, "value":value, "scores":scores,
                "gates":gates, "gated":gated, "input":input, "conv":conv,
                "history":state.conv, "output":x
            });
        }
        Ok(rows)
    }
}

#[cfg(test)]
impl Ple {
    pub(super) fn norms(&mut self) -> [&mut Rms; 3] {
        [
            &mut self.key_norm,
            &mut self.query_norm,
            &mut self.conv_norm,
        ]
    }
}
