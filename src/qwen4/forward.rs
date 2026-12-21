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
    pub ple_rows: [usize; 16],
    pub layers: Vec<LayerTrace>,
    pub hidden: [f32; 8],
}
impl Qwen4Graph {
    /// Consume one token in private sequence state. Project only requested output rows.
    pub fn row(
        &self,
        id: u32,
        s: &mut Sequence,
        mut trace: Option<&mut RowTrace>,
    ) -> Result<[f32; 32]> {
        if id as usize >= VOCAB {
            return Err(Error::option("--ids", "token outside Tiny vocabulary"));
        }
        let mut x = std::array::from_fn(|d| self.embedding[id as usize * 8 + d % 8]);
        for (i, layer) in self.layers.iter().enumerate() {
            if i == 1 {
                let rows = self.ple.apply(&mut x, id, &mut s.ple);
                if let Some(t) = trace.as_deref_mut() {
                    t.ple_rows = rows;
                    t.position = s.position;
                }
            }
            let (a, ga) = layer.attn_mix.input(&x);
            let (y, rows) = match &layer.attention {
                Attention::Linear(j, op) => (op.forward(&a, &mut s.linear[*j]), None),
                Attention::Indexed(j, op) => {
                    let (out, rows) = op.forward(&a, s.position, &mut s.indexed[*j]);
                    (out, Some(rows))
                }
            };
            Residual::add(&mut x, ga, y);
            let (m, gm) = layer.mlp_mix.input(&x);
            let (z, ids, weights) = layer.experts.forward(&m).map_err(|mut err| {
                err.reason = format!("row {} layer {i}: {}", s.position, err.reason);
                err
            })?;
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
        let (hidden, logits) = self.output.logits(x);
        if let Some(t) = trace {
            t.hidden = hidden;
        }
        if !logits.iter().all(|x| x.is_finite()) {
            return Err(Error::nonfinite("non-finite LM head"));
        }
        Ok(logits)
    }
}
