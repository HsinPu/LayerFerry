use super::*;

#[test]
fn y07_hc_rejects_overflow_before_saturation() {
    for stage in ["down", "up", "inject"] {
        let mut op = Residual {
            mix: Mix {
                gamma: Rms::unit(Role::Hc),
                down: vec![0.25; 128],
                up: vec![0.25; 128],
            },
            inject: vec![0.25; 128],
        };
        match stage {
            "down" => op.mix.down.fill(f32::MAX),
            "up" => op.mix.up.fill(f32::MAX),
            _ => op.inject.fill(f32::MAX),
        }
        let err = op
            .input(&[1.; 32])
            .expect_err("HC silently saturated an overflow");
        assert_eq!(err.code, "NONFINITE");
        assert!(err.reason.contains(stage));
    }
}

use crate::qwen4::Qwen4Graph;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    norm: [f32; 32],
    down: [f32; 4],
    latent: [f32; 4],
    up: [f32; 32],
    coeff: [f32; 32],
    inject: Option<[f32; 4]>,
    gate: Option<[f32; 4]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    site: usize,
    row: usize,
    x: [f32; 32],
    y: Option<[f32; 8]>,
    frozen: Option<Frozen>,
}
impl Case {
    fn observe(self, mix: &Mix, branch: Option<&Residual>) -> Result<Value> {
        let mut norm = self.x;
        mix.gamma.apply(&mut norm)?;
        let f = self.frozen.as_ref();
        let n = f.map_or(&norm, |b| &b.norm);
        let down = mix.down_project(n)?;
        let latent = Mix::activate(f.map_or(down, |b| b.down));
        let up = mix.up_project(f.map_or(&latent, |b| &b.latent))?;
        let coeff = Mix::coefficients(f.map_or(up, |b| b.up));
        let mixed = Mix::reduce(n, f.map_or(&coeff, |b| &b.coeff))?;
        let mut result =
            json!({"norm":norm,"down":down,"latent":latent,"up":up,"coeff":coeff,"mixed":mixed});
        if let Some(op) = branch {
            let inject = op.injection(n)?;
            let gate = Residual::gates(f.map_or(inject, |b| b.inject.unwrap()));
            let mut residual = self.x;
            Residual::add(
                &mut residual,
                f.map_or(gate, |b| b.gate.unwrap()),
                self.y.unwrap(),
            );
            if f.is_none() {
                assert_eq!(op.input(&self.x)?, (mixed, gate));
            }
            result["inject"] = json!(inject);
            result["gate"] = json!(gate);
            result["residual"] = json!(residual);
        } else {
            assert!(self.y.is_none());
            if f.is_none() {
                assert_eq!(mix.apply(&self.x)?.0, mixed);
            }
        }
        Ok(json!({"site":self.site,"row":self.row,"fields":result}))
    }
}
impl Qwen4Graph {
    #[cfg(test)]
    pub(crate) fn corrupt_hc(&mut self) {
        // Force the first normalized lane of token 93 above one before a finite projection.
        let row = &mut self.embedding[93 * 8..94 * 8];
        row.fill(0.);
        row[0] = 1.;
        self.layers[0].attn_mix.inject[0] = f32::MAX;
    }
    pub(crate) fn hc_cases(&self, packet: &[u8]) -> Result<Vec<Value>> {
        let cases: Vec<Case> = serde_json::from_slice(packet).unwrap();
        assert_eq!(cases.len(), 17 * 9);
        let isolated = cases[0].frozen.is_some();
        cases
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                assert_eq!(
                    (c.site, c.row, c.frozen.is_some()),
                    (i / 9, i % 9, isolated)
                );
                if c.site == 16 {
                    return c.observe(self.output.test_mix(), None);
                }
                let layer = &self.layers[c.site / 2];
                let op = if c.site % 2 == 0 {
                    &layer.attn_mix
                } else {
                    &layer.mlp_mix
                };
                c.observe(&op.mix, Some(op))
            })
            .collect()
    }
}
