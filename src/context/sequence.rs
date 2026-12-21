use super::{History, Kv, Recurrent};
use crate::contract::Result;
#[derive(Default, Clone)]
pub(crate) struct Sequence {
    pub position: usize,
    pub ple: History,
    pub linear: [Recurrent; 6],
    pub indexed: [Kv; 2],
}
impl Sequence {
    /// Small CPU baseline: perform the entire chunk on private state, publish once.
    pub fn commit<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut pending = self.clone();
        let result = work(&mut pending)?;
        *self = pending;
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aborted_chunk_leaves_no_history_or_kv() {
        let mut s = Sequence::default();
        let failed = s.commit::<()>(|next| {
            next.position += 1;
            next.ple.advance(7);
            next.linear[0].memory[0] = 2.;
            next.indexed[0].keys.push([1.; 128]);
            Err(crate::Error::compute("injected"))
        });
        assert!(failed.is_err());
        assert_eq!(s.position, 0);
        assert!(s.indexed[0].keys.is_empty());
        assert_eq!(s.linear[0].memory[0], 0.);
        assert_eq!(s.ple.advance(42), [42, 248044, 248044]);
    }
}
