//! Operator stations exist in CPU tests and fixed workstation diagnostics.
use super::*;
mod isolated;

#[derive(Default, serde::Serialize)]
pub(super) struct Probe {
    pub raw_k: Vec<f32>,
    pub norm_k: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub raw_index: Vec<f32>,
    pub index_norm: Vec<f32>,
    pub index_q: Vec<f32>,
    pub mean: Vec<f32>,
    pub block_norm: Vec<f32>,
    pub block: Vec<f32>,
    pub positions: Vec<usize>,
    pub tail: Vec<f32>,
    pub scores: Vec<f32>,
    pub raw_qg: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub gate: Vec<f32>,
    pub prob: Vec<f32>,
    pub attended: Vec<f32>,
    pub gated: Vec<f32>,
}

#[cfg(test)]
fn blank() -> Indexed {
    Indexed {
        q: vec![0.; 2048 * 8],
        k: vec![0.; 128 * 8],
        v: vec![0.; 128 * 8],
        o: vec![0.; 8 * 1024],
        q_norm: Rms::unit(Role::Query),
        k_norm: Rms::unit(Role::Key),
        index: vec![0.; 640 * 8],
        index_q: Rms::unit(Role::IndexQuery),
        index_k: Rms::unit(Role::IndexKey),
    }
}

#[test]
fn y07_nonfinite_projection_does_not_become_a_tail() {
    for c in [0, 512, 639] {
        let mut op = blank();
        op.index[c * 8] = 2.;
        let mut kv = Kv::default();
        let err = op
            .rows(
                &[f32::MAX; 8],
                0,
                &Rope::at(0),
                &mut kv,
                None,
                #[cfg(feature = "cuda")]
                None,
            )
            .unwrap_err();
        assert_eq!(err.code, "NONFINITE");
        assert!(kv.partial.is_empty());
    }
}

#[test]
fn y07_paired_projection_and_zero_gate() {
    let mut op = blank();
    for h in 0..16 {
        op.q[h * 128 * 8] = (h + 1) as f32;
    }
    for c in 0..128 {
        op.v[c * 8] = if c < 64 { 2. } else { 6. };
    }
    let mut cache = Kv::default();
    for i in 0..5 {
        let mut z = Probe::default();
        let (_, rows) = op
            .run(
                &[1.; 8],
                i,
                &mut cache,
                Some(&mut z),
                #[cfg(feature = "cuda")]
                None,
            )
            .unwrap();
        assert_eq!(rows.len(), i + 1);
        assert_eq!(z.gate, vec![0.; 1024]);
        assert_eq!(z.raw_qg.len(), 2048);
        assert_eq!(z.prob.len(), 16 * (i + 1));
        assert_eq!(z.mean.len(), if i == 3 { 128 } else { 0 });
        assert_eq!(z.gated.len(), 1024);
        for h in 0..16 {
            assert_eq!(z.raw_qg[128 * h], (h + 1) as f32);
            for j in 64 * h..64 * h + 64 {
                assert_eq!(z.gated[j], 0.5 * z.attended[j]);
                assert!((z.gated[j] - if h < 8 { 1. } else { 3. }).abs() < 1e-6);
            }
        }
    }
}

impl Probe {
    fn fields(self, x: &[f32; 8], output: &[f32; 8]) -> serde_json::Value {
        let mut fields = serde_json::to_value(self).unwrap();
        fields["input"] = serde_json::json!(x);
        fields["output"] = serde_json::json!(output);
        fields
    }

    pub(super) fn index(&mut self, q: &[f32], state: &Kv, pos: usize) -> Result<()> {
        self.index_q.extend_from_slice(q);
        if pos % 4 == 3 {
            self.block.extend_from_slice(&state.groups[pos / 4]);
        }
        self.k.extend_from_slice(&state.keys[pos]);
        self.v.extend_from_slice(&state.values[pos]);
        for (i, raw) in &state.partial {
            self.positions.push(*i);
            self.tail.extend_from_slice(raw);
        }
        // Below budget the production selector skips scores. Still check the arithmetic in probes.
        for group in &state.groups {
            self.scores.push(crate::cpu::qsa::group_score(q, group)?);
        }
        Ok(())
    }
}
impl crate::qwen4::Qwen4Graph {
    pub(crate) fn probe_qsa(
        &self,
        i: usize,
        x: &[f32; 8],
        state: &mut Kv,
        watch: bool,
    ) -> Result<(Vec<usize>, Option<serde_json::Value>)> {
        let crate::qwen4::graph::Attention::Indexed(_, op) = &self.layers[i].attention else {
            return Err(crate::Error::compute("not an indexed layer"));
        };
        let pos = state.keys.len();
        let mut trace = watch.then(Probe::default);
        let (output, rows) = op.run(
            x,
            pos,
            state,
            trace.as_mut(),
            #[cfg(feature = "cuda")]
            None,
        )?;
        let detail = trace.map(|r| r.fields(x, &output));
        Ok((rows, detail))
    }
}
