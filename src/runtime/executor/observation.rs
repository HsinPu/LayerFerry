//! Internal fixed-case hooks. Selection override is limited to tests and sealed workstation cases.
use super::*;
fn series(n: u32) -> Vec<u32> {
    (0..n).map(|t| (17 * t + 42) % 8192).collect()
}
type Watch<'a> = &'a mut dyn FnMut(&RowTrace, &[f32]);

#[derive(Default)]
pub(super) struct Case<'a> {
    pub(super) watch: Option<Watch<'a>>,
    pub(super) forced: &'a [u32],
    pub(super) capacity: usize,
    pub(super) prefixes: Option<&'a [Generation]>,
    pub(super) checked: usize,
    pub(super) inject: Option<(usize, u32)>,
    pub(super) observations: Vec<(usize, u32, f32)>,
    pub(super) emitted: usize,
    pub(super) tail: Option<u32>,
}
impl Case<'_> {
    pub(super) fn validate(&self, req: Request<'_>) -> Result<()> {
        let n = req.ids.len();
        let f = self.forced.len();
        let valid = match (n, f, req.max_new_tokens) {
            (32, 8, 0) => matches!(req.chunk_size, 1 | 4 | 8 | 32),
            (4096, 128, 0) | (4096, 0, 128) => req.chunk_size == 512,
            (32, 0, 8) => req.chunk_size == 8,
            _ => false,
        };
        if !valid
            || self
                .prefixes
                .is_some_and(|refs| n != 32 || f != 8 || refs.len() != 39 || self.checked != 0)
            || self.emitted != 0
            || !self.observations.is_empty()
            || self.capacity < n + f + req.max_new_tokens
            || req
                .ids
                .iter()
                .chain(self.forced)
                .copied()
                .ne(series((n + f) as u32))
            || self.inject.is_some_and(|(step, id)| {
                !STOPS.contains(&id)
                    || if n == 32 {
                        !matches!(step, 1 | 4 | 8)
                    } else {
                        !matches!(step, 1 | 17 | 64 | 128)
                    }
            })
        {
            return Err(Error::option("diagnostic", "invalid Tiny case"));
        }
        Ok(())
    }
    pub(super) fn observe(
        &mut self,
        pos: usize,
        logits: &[f32],
        trace: Option<&RowTrace>,
    ) -> Result<()> {
        if let (Some(watch), Some(row)) = (&mut self.watch, trace) {
            watch(row, logits);
        }
        let (id, score) = argmax(logits)?;
        self.observations.push((pos, id, score));
        Ok(())
    }
    pub(super) fn select(&self, step: usize, id: u32) -> u32 {
        self.inject
            .filter(|&(n, _)| n == step)
            .map_or(id, |(_, eos)| eos)
    }
    pub(super) fn force(&mut self) -> Option<u32> {
        self.tail = Some(self.forced[self.emitted]);
        self.emitted += 1;
        if self.emitted == self.forced.len() {
            None
        } else {
            self.tail.take()
        }
    }
}
