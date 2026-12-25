use super::{Qwen4Graph, graph::Attention, hc::Residual};
use crate::{
    context::Sequence,
    contract::{Error, Result},
    model::profiles::VOCAB,
};
use serde::Serialize;

#[derive(Serialize, Debug)]
pub struct LayerTrace {
    pub attention_input: [f32; 8],
    pub attention_output: [f32; 8],
    pub mlp_input: [f32; 8],
    pub experts: [usize; 8],
    pub weights: [f32; 8],
    pub mlp_output: [f32; 8],
    pub residual: [f32; 32],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_rows: Option<Vec<usize>>,
}
#[derive(Serialize, Debug, Default)]
pub struct RowTrace {
    pub position: usize,
    #[cfg(test)]
    pub(crate) ple: serde_json::Value,
    pub ple_rows: [usize; 16],
    pub layers: Vec<LayerTrace>,
    pub hidden: [f32; 8],
}
type MlpOutput = ([f32; 8], [usize; 8], [f32; 8]);

impl Qwen4Graph {
    /// Broadcast the complete token vector, not each scalar, to the four HC lanes.
    pub(super) fn embed(&self, id: u32) -> Result<[f32; 32]> {
        let token = id as usize;
        if token >= VOCAB {
            return Err(Error::option("--ids", "token outside Tiny vocabulary"));
        }
        let (table, tail) = self.embedding.as_chunks::<8>();
        if !tail.is_empty() || table.len() != VOCAB {
            return Err(Error::compute("invalid Tiny embedding layout"));
        }
        let row = &table[token];
        Ok(std::array::from_fn(|d| row[d % 8]))
    }

    /// Consume one token in private sequence state. Project only requested output rows.
    pub fn row(
        &self,
        id: u32,
        s: &mut Sequence,
        trace: Option<&mut RowTrace>,
    ) -> Result<[f32; 32]> {
        self.row_with_moe(id, s, trace, |i, x| self.layers[i].experts.forward(x))
    }

    // Both schedules consume the same attention state and publish through Sequence::commit.
    pub(crate) fn row_with_moe(
        &self,
        id: u32,
        s: &mut Sequence,
        trace: Option<&mut RowTrace>,
        mlp: impl FnMut(usize, &[f32; 8]) -> Result<MlpOutput>,
    ) -> Result<[f32; 32]> {
        self.row_impl(
            id,
            s,
            trace,
            mlp,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn row_window(
        &self,
        id: u32,
        s: &mut Sequence,
        trace: Option<&mut RowTrace>,
        end: usize,
    ) -> Result<[f32; 32]> {
        self.row_impl(
            id,
            s,
            trace,
            |i, x| self.layers[i].experts.forward(x),
            Some(end),
        )
    }

    fn row_impl(
        &self,
        id: u32,
        s: &mut Sequence,
        mut trace: Option<&mut RowTrace>,
        mut mlp: impl FnMut(usize, &[f32; 8]) -> Result<MlpOutput>,
        #[cfg(feature = "cuda")] window: Option<usize>,
    ) -> Result<[f32; 32]> {
        let mut x = self.embed(id)?;
        let position = s.position;
        for (i, layer) in self.layers.iter().enumerate() {
            let at_layer = |mut err: Error| {
                err.reason = format!("row {position} layer {i}: {}", err.reason);
                err
            };
            if i == 1 {
                let rows = self
                    .ple
                    .apply(
                        &mut x,
                        id,
                        &mut s.state.ple,
                        #[cfg(test)]
                        trace.as_deref_mut().map(|t| &mut t.ple),
                        #[cfg(all(feature = "cuda", not(test)))]
                        None,
                        #[cfg(any(test, feature = "cuda"))]
                        None,
                    )
                    .map_err(at_layer)?;
                if let Some(t) = trace.as_deref_mut() {
                    t.ple_rows = rows;
                    t.position = s.position;
                }
            }
            let (a, ga) = layer.attn_mix.input(&x).map_err(at_layer)?;
            let (y, rows) = match &layer.attention {
                Attention::Linear(j, op) => (
                    op.forward(&a, &mut s.state.linear[*j]).map_err(at_layer)?,
                    None,
                ),
                Attention::Indexed(j, op) => {
                    let kv = &mut s.state.indexed[*j];
                    #[cfg(feature = "cuda")]
                    let result = match window {
                        Some(end) => op.forward_window(&a, position, kv, end),
                        None => op.forward(&a, position, kv),
                    };
                    #[cfg(not(feature = "cuda"))]
                    let result = op.forward(&a, position, kv);
                    let (out, rows) = result.map_err(at_layer)?;
                    (out, Some(rows))
                }
            };
            Residual::add(&mut x, ga, y);
            let (m, gm) = layer.mlp_mix.input(&x).map_err(at_layer)?;
            let (z, ids, weights) = mlp(i, &m).map_err(at_layer)?;
            Residual::add(&mut x, gm, z);
            if !x.iter().all(|v| v.is_finite()) {
                return Err(Error::nonfinite(format!(
                    "non-finite residual at row {} layer {i}",
                    s.position
                )));
            }
            if let Some(t) = trace.as_deref_mut() {
                t.layers.push(LayerTrace {
                    attention_input: a,
                    attention_output: y,
                    mlp_input: m,
                    experts: ids,
                    weights,
                    mlp_output: z,
                    residual: x,
                    selected_rows: rows,
                })
            }
        }
        s.position += 1;
        Ok(x)
    }
    pub fn project(&self, x: &[f32; 32], trace: Option<&mut RowTrace>) -> Result<Vec<f32>> {
        let (hidden, logits) = self.output.logits(x)?;
        if let Some(t) = trace {
            t.hidden = hidden;
        }
        Ok(logits)
    }
}
