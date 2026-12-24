#[cfg(any(test, feature = "cuda"))]
mod probe;
use super::{
    Params,
    norm::{Rms, Role},
};
use crate::{
    Error, Result,
    context::History,
    cpu::{causal_raw, dot, project, sigmoid, silu},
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
        #[cfg(any(test, feature = "cuda"))] mut probe: Option<&mut serde_json::Value>,
        #[cfg(any(test, feature = "cuda"))] frozen: Option<&probe::Frozen>,
    ) -> Result<[usize; 16]> {
        // Tracing and substitution require the dedicated probe; normal inference passes None.
        macro_rules! station {
            ($field:ident,$expr:expr) => {{
                let value = $expr;
                #[cfg(any(test, feature = "cuda"))]
                let value = {
                    if let Some(dest) = probe.as_deref_mut() {
                        dest[stringify!($field)] = serde_json::json!(value);
                    }
                    frozen.map_or(value, |f| f.$field)
                };
                value
            }};
        }
        if self.table.len() != 128 * 72 {
            return Err(Error::compute("invalid PLE table length"));
        }
        let window = station!(window, state.advance(id));
        let rows = station!(rows, self.rows(window));
        let bits = station!(bits, rows.map(|r| self.table[r]));
        let embedding = station!(embedding, bits.map(bf16));
        let mut key = station!(raw_key, project::<32>(&self.key, &embedding));
        let value = station!(value, project::<8>(&self.value, &embedding));
        let mut query = *x;
        self.key_norm.apply(&mut key)?;
        self.query_norm.apply(&mut query)?;
        let key = station!(key, key);
        let query = station!(query, query);
        let scores: [f32; 4] = station!(
            scores,
            std::array::from_fn::<_, 4, _>(|lane| {
                dot(
                    &query.as_chunks::<8>().0[lane],
                    &key.as_chunks::<8>().0[lane],
                ) / 8f32.sqrt()
            })
        );
        let gates = station!(gates, Self::gates(scores)?);
        let gated = station!(
            gated,
            std::array::from_fn::<_, 32, _>(|i| gates[i / 8] * value[i % 8])
        );
        let mut input = gated;
        self.conv_norm.apply(&mut input)?;
        let input = station!(input, input);
        let pre = station!(pre, causal_raw(&mut state.conv, &input, &self.kernel, 3));
        if !pre.iter().all(|v| v.is_finite()) {
            return Err(Error::nonfinite("PLE convolution"));
        }
        let conv = station!(conv, pre.map(silu));
        let out: [f32; 32] = std::array::from_fn(|i| x[i] + (gated[i] + conv[i]));
        if !out.iter().all(|v| v.is_finite()) {
            return Err(Error::nonfinite("PLE output"));
        }
        *x = out;
        #[cfg(any(test, feature = "cuda"))]
        if let Some(dest) = probe {
            dest["history"] = serde_json::json!(state.conv);
            dest["output"] = serde_json::json!(out);
        }
        Ok(rows)
    }
    fn gates(scores: [f32; 4]) -> Result<[f32; 4]> {
        if !scores.iter().all(|v| v.is_finite()) {
            return Err(Error::nonfinite("PLE lane score"));
        }
        Ok(scores.map(|s| {
            sigmoid(if s == 0. {
                0.
            } else {
                s.abs().max(1e-6).sqrt().copysign(s)
            })
        }))
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Ple {
    pub(super) fn norms(&mut self) -> [&mut Rms; 3] {
        [
            &mut self.key_norm,
            &mut self.query_norm,
            &mut self.conv_norm,
        ]
    }
}
