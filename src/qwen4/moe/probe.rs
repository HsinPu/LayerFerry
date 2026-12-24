use super::*;

#[test]
fn y07_moe_overflow_cannot_hide_in_shared_sigmoid() {
    let mut e = Experts {
        router: vec![0.; 256],
        gate_up: vec![0.; 32 * 2048],
        down: vec![0.; 32 * 1024],
        packed: None,
        shared_gate: vec![0.; 1024],
        shared_up: vec![0.; 1024],
        shared_down: vec![0.; 1024],
        shared_weight: vec![f32::MAX; 8],
    };
    for sign in [1., -1.] {
        let err = e
            .forward(&[sign; 8])
            .expect_err("shared sigmoid hid overflow");
        assert_eq!(err.code, "NONFINITE");
        assert!(err.reason.contains("shared gate"));
    }
    e.shared_weight.fill(0.);
    e.gate_up[..8].fill(f32::MAX);
    let err = e.forward(&[1.; 8]).expect_err("projection overflow");
    assert_eq!(err.code, "NONFINITE");
    assert!(err.reason.contains("expert 0") && err.reason.contains("gate"));
}

use crate::qwen4::Qwen4Graph;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    logits: [f32; 32],
    prob: [f32; 32],
    top: [usize; 9],
    mass: [f32; 8],
    weights: [f32; 8],
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    product: Vec<Vec<f32>>,
    down: [[f32; 8]; 9],
    shared_logit: [f32; 1],
    scale: [f32; 1],
    shared: [f32; 8],
    routed: [f32; 8],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    row: usize,
    layer: usize,
    x: [f32; 8],
    frozen: Option<Frozen>,
}

impl Experts {
    fn stations(&self, input: Input) -> Result<Value> {
        let Input {
            row,
            layer,
            x,
            frozen,
        } = input;
        let f = frozen.as_ref();
        let logits = self.router_logits(&x);
        let prob = moe::probabilities(f.map_or(logits, |p| p.logits))?;
        let probs = f.map_or(&prob, |p| &p.prob);
        let order = moe::rank(probs);
        let top = &order[..9];
        let picks = f.map_or(top, |p| &p.top);
        let ids: [usize; 8] = picks[..8].try_into().unwrap();
        let mass = ids.map(|i| probs[i]);
        let selected = f.map_or(mass, |p| p.mass);
        let den = selected.iter().sum::<f32>();
        let weights = moe::normalize(selected)?;
        let factors = f.map_or(weights, |p| p.weights);
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut product = Vec::new();
        let mut down = [[0.; 8]; 9];
        for (slot, part) in down.iter_mut().enumerate() {
            let (a, b, d) = if slot == 8 {
                (
                    &self.shared_gate[..],
                    &self.shared_up[..],
                    &self.shared_down[..],
                )
            } else {
                let i = ids[slot];
                let (a, b) = self.gate_up[i * 2048..(i + 1) * 2048].split_at(1024);
                (a, b, &self.down[i * 1024..(i + 1) * 1024])
            };
            let g = project::<128>(a, &x);
            let u = project::<128>(b, &x);
            let z = if let Some(p) = f {
                moe::product(
                    p.gate[slot][..].try_into().unwrap(),
                    p.up[slot][..].try_into().unwrap(),
                )?
            } else {
                moe::product(g, u)?
            };
            *part = project(d, f.map_or(&z[..], |p| &p.product[slot]));
            gate.push(g.to_vec());
            up.push(u.to_vec());
            product.push(z.to_vec());
        }
        let raw = self.shared_logit(&x)?;
        let scale = sigmoid(f.map_or(raw, |p| p.shared_logit[0]));
        let parts = f.map_or(&down, |p| &p.down);
        let shared = parts[8].map(|v| v * f.map_or(scale, |p| p.scale[0]));
        let routed: [f32; 8] =
            std::array::from_fn(|j| (0..8).map(|i| parts[i][j] * factors[i]).sum());
        let output: [f32; 8] =
            std::array::from_fn(|j| f.map_or(routed[j] + shared[j], |p| p.routed[j] + p.shared[j]));
        if f.is_none() {
            assert_eq!(self.forward(&x)?, (output, ids, weights));
            assert_eq!(self.shared(&x)?, shared);
            for (slot, id) in ids.into_iter().enumerate() {
                assert_eq!(self.routed(id, &x)?, down[slot]);
            }
        }
        Ok(
            json!({"row":row,"layer":layer,"fields":{"logits":logits,"prob":prob,"top":top,"mass":mass,"den":[den],"weights":weights,"gate":gate,"up":up,"product":product,"down":down,"shared_logit":[raw],"scale":[scale],"shared":shared,"routed":routed,"output":output}}),
        )
    }
}
impl Qwen4Graph {
    pub(crate) fn moe_stations(&self, packet: &[u8]) -> Result<Vec<Value>> {
        let all: Vec<Input> = serde_json::from_slice(packet).unwrap();
        assert_eq!(all.len(), 64);
        let isolated = all[0].frozen.is_some();
        all.into_iter()
            .enumerate()
            .map(|(i, v)| {
                assert_eq!(
                    (v.row, v.layer, v.frozen.is_some()),
                    (i / 8, i % 8, isolated)
                );
                self.layers[v.layer].experts.stations(v)
            })
            .collect()
    }
    #[cfg(test)]
    pub(crate) fn break_shared_gate(&mut self) {
        self.layers[7].experts.shared_weight.fill(f32::MAX);
    }
}

#[test]
fn y07_moe_ninth_slot_not_in_denominator() {
    let logits = std::array::from_fn(|i| if i < 9 { 0. } else { -1. });
    let (ids, m) = moe::selected(logits).unwrap();
    assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert!((m.iter().sum::<f32>() - 0.45815795).abs() < 1e-6);
    let w = moe::normalize(m).unwrap();
    let out = 1. + (0..8).map(|i| w[i] * (i + 1) as f32).sum::<f32>();
    assert!((out - 5.5).abs() < 1e-6);
}
#[cfg(feature = "cuda")]
impl Qwen4Graph {
    pub(crate) fn mapped_expert(
        &mut self,
        layer: usize,
        id: usize,
        x: &[f32; 8],
    ) -> Result<serde_json::Value> {
        let e = &mut self.layers[layer].experts;
        let start = id * 2048;
        let original = e.gate_up[start..start + 2048].to_vec();
        let mut records = Vec::new();
        for kind in ["clean", "transpose", "stride", "swap", "restored"] {
            let part = &mut e.gate_up[start..start + 2048];
            part.copy_from_slice(&original);
            match kind {
                "transpose" => {
                    for (i, w) in part[..1024].iter_mut().enumerate() {
                        *w = original[(i % 128) * 8 + i / 128];
                    }
                }
                "stride" => {
                    for (i, w) in part[..1024].iter_mut().enumerate() {
                        *w = original[2 * i];
                    }
                }
                "swap" => part.rotate_left(1024),
                _ => {}
            }
            let gate: [f32; 128] = crate::cpu::project(&part[..1024], x);
            let output = e.routed(id, x);
            e.gate_up[start..start + 2048].copy_from_slice(&original);
            records.push(serde_json::json!({"kind":kind,"gate":gate.as_slice(),"output":output?}));
        }
        Ok(serde_json::json!({"layer":layer,"expert":id,"records":records}))
    }
}
