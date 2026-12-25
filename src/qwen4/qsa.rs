use super::{
    Params,
    norm::{Rms, Role},
};
use crate::{
    Result,
    context::Kv,
    cpu::{
        project,
        qsa::{Rope, attention, select},
        sigmoid,
    },
};

pub(super) struct Indexed {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Rms,
    k_norm: Rms,
    index: Vec<f32>,
    index_q: Rms,
    index_k: Rms,
}
#[cfg(any(test, feature = "cuda"))]
mod probe;
/// Consume exactly one raw index key. Incomplete groups remain unrotated.
fn append_raw(state: &mut Kv, pos: usize, key: [f32; 128]) -> Option<[f32; 128]> {
    debug_assert_eq!(state.partial.len(), pos % 4);
    if pos % 4 != 3 {
        state.partial.push((pos, key));
        return None;
    }
    // Keep the original chronological FP32 accumulation order.
    let mut mean = [0.; 128];
    for (offset, (position, raw)) in state.partial.drain(..).enumerate() {
        debug_assert_eq!(position, pos - 3 + offset);
        for (sum, value) in mean.iter_mut().zip(raw) {
            *sum += value;
        }
    }
    for (sum, value) in mean.iter_mut().zip(key) {
        *sum = (*sum + value) * 0.25;
    }
    Some(mean)
}

fn gate_head(result: &mut [f32], y: &[f32], gate: &[f32]) {
    for i in 0..64 {
        result[i] = y[i] * sigmoid(gate[i]);
    }
}

impl Indexed {
    pub fn load(mut p: Params) -> Result<Self> {
        Ok(Self {
            q: p.weight("q_proj", &[2048, 8])?,
            k: p.weight("k_proj", &[128, 8])?,
            v: p.weight("v_proj", &[128, 8])?,
            o: p.weight("o_proj", &[8, 1024])?,
            q_norm: Rms::load(&mut p, Role::Query)?,
            k_norm: Rms::load(&mut p, Role::Key)?,
            index: p.weight("indexer.index_qk_proj", &[640, 8])?,
            index_q: Rms::load(&mut p, Role::IndexQuery)?,
            index_k: Rms::load(&mut p, Role::IndexKey)?,
        })
    }
    fn rows(
        &self,
        x: &[f32; 8],
        pos: usize,
        rope: &Rope,
        state: &mut Kv,
        #[cfg(any(test, feature = "cuda"))] mut record: Option<&mut probe::Probe>,
        #[cfg(feature = "cuda")] window: Option<usize>,
    ) -> Result<Vec<usize>> {
        let mut qk = project::<640>(&self.index, x);
        #[cfg(any(test, feature = "cuda"))]
        if let Some(r) = record.as_deref_mut() {
            r.raw_index.extend(qk);
        }
        let (q, k) = qk.split_at_mut(512);
        for head in q.as_chunks_mut::<128>().0 {
            self.index_q.apply(head)?;
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.index_norm.extend_from_slice(head);
            }
            rope.apply(head);
        }
        // Even a short prefix keeps index keys, although it won't evaluate scores.
        if !q.iter().chain(k.iter()).all(|v| v.is_finite()) {
            return Err(crate::Error::nonfinite("non-finite QSA index projection"));
        }
        let key: [f32; 128] = k.try_into().expect("128 index channels");
        if let Some(mut mean) = append_raw(state, pos, key) {
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.mean.extend(mean);
            }
            self.index_k.apply(&mut mean)?;
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.block_norm.extend(mean);
            }
            Rope::at(pos - 3).apply(&mut mean);
            if !mean.iter().all(|v| v.is_finite()) {
                return Err(crate::Error::nonfinite("non-finite QSA compressed key"));
            }
            state.groups.push(mean);
        }
        #[cfg(any(test, feature = "cuda"))]
        if let Some(r) = record {
            r.index(q, state, pos)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(end) = window {
            return crate::cpu::qsa::compat::select_window(q, &state.groups, pos + 1, end);
        }
        select(q, &state.groups, pos + 1)
    }
    pub fn forward(
        &self,
        x: &[f32; 8],
        pos: usize,
        state: &mut Kv,
    ) -> Result<([f32; 8], Vec<usize>)> {
        self.run(
            x,
            pos,
            state,
            #[cfg(any(test, feature = "cuda"))]
            None,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_window(
        &self,
        x: &[f32; 8],
        pos: usize,
        state: &mut Kv,
        end: usize,
    ) -> Result<([f32; 8], Vec<usize>)> {
        self.run(x, pos, state, None, Some(end))
    }

    fn run(
        &self,
        x: &[f32; 8],
        pos: usize,
        state: &mut Kv,
        #[cfg(any(test, feature = "cuda"))] mut record: Option<&mut probe::Probe>,
        #[cfg(feature = "cuda")] window: Option<usize>,
    ) -> Result<([f32; 8], Vec<usize>)> {
        // The last token can drain a malformed tail before the outer commit sees it.
        state.validate_at(pos)?;
        let rope = Rope::at(pos);
        let mut k = project::<128>(&self.k, x);
        #[cfg(any(test, feature = "cuda"))]
        if let Some(r) = record.as_deref_mut() {
            r.raw_k.extend(k);
        }
        for head in k.as_chunks_mut::<64>().0 {
            self.k_norm.apply(head)?;
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.norm_k.extend_from_slice(head);
            }
            rope.apply(head);
        }
        state.keys.push(k);
        state.values.push(project(&self.v, x));
        let rows = self.rows(
            x,
            pos,
            &rope,
            state,
            #[cfg(any(test, feature = "cuda"))]
            record.as_deref_mut(),
            #[cfg(feature = "cuda")]
            window,
        )?;
        // Each projected head has its own adjacent Q and gate, not two global halves.
        let mut qg = project::<2048>(&self.q, x);
        #[cfg(any(test, feature = "cuda"))]
        if let Some(r) = record.as_deref_mut() {
            r.raw_qg.extend_from_slice(&qg);
        }
        let mut result = [0.; 1024];
        for (h, pair) in qg.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let (q, gate) = pair.split_at_mut(64);
            self.q_norm.apply(q)?;
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.q_norm.extend_from_slice(q);
            }
            rope.apply(q);
            let y = attention(
                q,
                h,
                &rows,
                &state.keys,
                &state.values,
                #[cfg(any(test, feature = "cuda"))]
                record.as_deref_mut().map(|r| &mut r.prob),
            );
            #[cfg(any(test, feature = "cuda"))]
            if let Some(r) = record.as_deref_mut() {
                r.q.extend_from_slice(q);
                r.gate.extend_from_slice(gate);
                r.attended.extend(y);
            }
            gate_head(&mut result[h * 64..h * 64 + 64], &y, gate);
        }
        #[cfg(any(test, feature = "cuda"))]
        if let Some(r) = record {
            r.gated.extend_from_slice(&result);
        }
        Ok((project(&self.o, &result), rows))
    }
}

#[cfg(any(test, feature = "cuda"))]
impl Indexed {
    pub(super) fn norms(&mut self) -> [&mut Rms; 4] {
        [
            &mut self.q_norm,
            &mut self.k_norm,
            &mut self.index_q,
            &mut self.index_k,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_preserves_order() {
        // Only the raw index key reads x[0]. Both prefixes have equal sums.
        let mut index = vec![0.; 640 * 8];
        index[512 * 8] = 1.;
        let op = Indexed {
            q: vec![],
            k: vec![],
            v: vec![],
            o: vec![],
            q_norm: Rms::unit(Role::Query),
            k_norm: Rms::unit(Role::Key),
            index,
            index_q: Rms::unit(Role::IndexQuery),
            index_k: Rms::unit(Role::IndexKey),
        };
        let prefix = |a: f32, b: f32| {
            let mut kv = Kv::default();
            for (pos, x) in [a, b].into_iter().enumerate() {
                op.rows(
                    &[x; 8],
                    pos,
                    &Rope::at(pos),
                    &mut kv,
                    None,
                    #[cfg(feature = "cuda")]
                    None,
                )
                .unwrap();
            }
            kv
        };
        let ab = prefix(1., 2.);
        let ba = prefix(2., 1.);
        assert_ne!(ab.partial, ba.partial);
        assert_eq!(
            ab.partial
                .iter()
                .map(|(p, k)| (*p, k[0]))
                .collect::<Vec<_>>(),
            [(0, 1.), (1, 2.)]
        );
    }
}
