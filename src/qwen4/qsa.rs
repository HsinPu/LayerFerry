use super::Params;
use crate::{
    Result,
    context::Kv,
    cpu::{
        norm, project,
        qsa::{Rope, attention, select},
        sigmoid,
    },
};

pub(super) struct Indexed {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index: Vec<f32>,
    index_q: Vec<f32>,
    index_k: Vec<f32>,
}
impl Indexed {
    pub fn load(mut p: Params) -> Result<Self> {
        Ok(Self {
            q: p.weight("q_proj", &[2048, 8])?,
            k: p.weight("k_proj", &[128, 8])?,
            v: p.weight("v_proj", &[128, 8])?,
            o: p.weight("o_proj", &[8, 1024])?,
            q_norm: p.gamma("q_norm", 64)?,
            k_norm: p.gamma("k_norm", 64)?,
            index: p.weight("indexer.index_qk_proj", &[640, 8])?,
            index_q: p.gamma("indexer.q_layernorm", 128)?,
            index_k: p.gamma("indexer.k_layernorm", 128)?,
        })
    }
    fn rows(&self, x: &[f32; 8], pos: usize, rope: &Rope, state: &mut Kv) -> Vec<usize> {
        let mut qk = project::<640>(&self.index, x);
        let (q, k) = qk.split_at_mut(512);
        for head in q.as_chunks_mut::<128>().0 {
            norm(head, &self.index_q, 128);
            rope.apply(head);
        }
        for (sum, &v) in state.partial.iter_mut().zip(k.iter()) {
            *sum += v
        }
        if pos % 4 == 3 {
            let mut mean = state.partial.map(|x| x * 0.25);
            state.partial = [0.; 128];
            norm(&mut mean, &self.index_k, 128);
            Rope::at(pos - 3).apply(&mut mean);
            state.groups.push(mean);
        }
        select(q, &state.groups, pos + 1)
    }
    pub fn forward(&self, x: &[f32; 8], pos: usize, state: &mut Kv) -> ([f32; 8], Vec<usize>) {
        debug_assert_eq!(state.keys.len(), pos);
        let rope = Rope::at(pos);
        let mut k = project::<128>(&self.k, x);
        for head in k.as_chunks_mut::<64>().0 {
            norm(head, &self.k_norm, 64);
            rope.apply(head);
        }
        state.keys.push(k);
        state.values.push(project(&self.v, x));
        let rows = self.rows(x, pos, &rope, state);
        // Each projected head has its own adjacent Q and gate, not two global halves.
        let mut qg = project::<2048>(&self.q, x);
        let mut result = [0.; 1024];
        for (h, pair) in qg.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let (q, gate) = pair.split_at_mut(64);
            norm(q, &self.q_norm, 64);
            rope.apply(q);
            let y = attention(q, h, &rows, &state.keys, &state.values);
            for i in 0..64 {
                result[h * 64 + i] = y[i] * sigmoid(gate[i])
            }
        }
        (project(&self.o, &result), rows)
    }
}
