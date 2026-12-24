//! Fixed test and workstation replay. Use the actual loaded norm at each site, not a second graph.
use super::*;
use crate::{
    context::Sequence,
    cpu::sigmoid,
    qwen4::{Qwen4Graph, graph::Attention},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    frozen: Vec<Vec<f32>>,
    formula: Vec<Vec<f32>>,
    raw: Vec<Vec<f32>>,
}

#[derive(Default)]
pub(super) struct Samples {
    pub x: Vec<Vec<f32>>,
    pub y: Vec<Vec<f32>>,
}

impl Rms {
    fn isolated(&self, inputs: Inputs, lanes: &[f32; 32]) -> Result<Value> {
        let (_, width, group) = self.role.spec();
        let mut frozen = inputs.frozen;
        assert!(!frozen.is_empty());
        for x in &mut frozen {
            self.apply(x)?;
        }
        let mut formula = inputs.formula;
        assert_eq!((formula.len(), inputs.raw.len()), (5, 5));
        // The final synthetic case consumes the Rust lookup. All other rows are isolated.
        for (i, v) in formula[4].iter_mut().enumerate() {
            *v = lanes[i % 32];
        }
        let mut gamma = Vec::new();
        let mut no_eps = formula[3].clone();
        for (i, (x, w)) in formula.iter_mut().zip(inputs.raw).enumerate() {
            let synthetic = Rms::from_raw(self.role, w)?;
            if i == 3 {
                cpu::norm_with_epsilon(&mut no_eps, &synthetic.gamma, group, 0.)?;
            }
            synthetic.apply(x)?;
            gamma.push(synthetic.gamma);
        }
        let gate0 = (self.role == Role::Gdn).then(|| {
            formula
                .iter()
                .map(|row| row.iter().map(|v| v * sigmoid(0.)).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        });
        Ok(
            json!({"width":width,"group":group,"direct":self.role==Role::Gdn,
            "gamma":self.gamma,"isolated":frozen,"formula":formula,"formula_gamma":gamma,
            "gate0":gate0,"no_eps":no_eps}),
        )
    }
}

impl Qwen4Graph {
    fn all_norms(&mut self) -> Vec<&mut Rms> {
        let mut norms = Vec::new();
        norms.extend(self.ple.norms());
        for layer in &mut self.layers {
            norms.push(layer.attn_mix.norm());
            match &mut layer.attention {
                Attention::Linear(_, gdn) => norms.push(gdn.norm()),
                Attention::Indexed(_, qsa) => norms.extend(qsa.norms()),
            }
            norms.push(layer.mlp_mix.norm());
        }
        norms.push(self.output.norm());
        norms
    }

    pub(crate) fn probe_norm(&mut self, packet: Option<&[u8]>) -> Result<Value> {
        let boundary = |g: &Self| [0, 42, 248319].map(|id| g.embed(id).unwrap());
        let original = boundary(self);
        let invalid = self.embed(248320).unwrap_err();
        assert_eq!(invalid.argument, Some("--ids"));
        let wrong_row = self.embed(43)?;
        // Only a disposable test graph is touched, never the underlying model file.
        let mut synthetic = (0..self.embedding.len())
            .map(|i| (((37 * i + 11) % 127) as f32 - 63.) / 64.)
            .collect();
        std::mem::swap(&mut self.embedding, &mut synthetic);
        let formula = boundary(self);
        std::mem::swap(&mut self.embedding, &mut synthetic);
        drop(synthetic);
        let mut inputs =
            packet.map(|p| serde_json::from_slice::<BTreeMap<String, Inputs>>(p).unwrap());
        let mut sites = BTreeMap::new();
        for norm in self.all_norms() {
            let key = norm.key.clone();
            let result = if let Some(frozen) = inputs.as_mut() {
                norm.isolated(
                    frozen.remove(&key).expect("missing frozen norm"),
                    &formula[1],
                )?
            } else {
                json!({})
            };
            assert!(sites.insert(key, result).is_none());
            norm.samples = Some(Box::default());
        }
        assert_eq!(sites.len(), 34);
        assert!(inputs.is_none_or(|v| v.is_empty()));
        // Cold, no injected tensors. Project all four rows to exercise the final mixer.
        let mut seq = Sequence::default();
        for id in [42, 59, 76, 93] {
            let hidden = self.row(id, &mut seq, None)?;
            self.project(&hidden, None)?;
        }
        for norm in self.all_norms() {
            let observed = norm.samples.take().unwrap().into_inner().unwrap();
            assert!(!observed.x.is_empty() && observed.x.len() == observed.y.len());
            let site = sites.get_mut(&norm.key).unwrap();
            site["chain_x"] = json!(observed.x);
            site["chain_y"] = json!(observed.y);
        }
        Ok(
            json!({"embeddings":{"original":original,"formula":formula},"wrong_row":wrong_row,
            "invalid":invalid,"sites":sites}),
        )
    }
}
