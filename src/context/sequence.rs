use super::{History, Kv, Recurrent};
use crate::contract::Result;
#[derive(Default, Clone)]
pub(crate) struct Session<T> {
    pub position: usize,
    pub state: T,
}
pub(crate) trait Payload: Clone {
    fn validate(&self, n: usize) -> Result<()>;
}
pub(crate) type Sequence = Session<TinyState>;
#[derive(Default, Clone)]
pub(crate) struct TinyState {
    pub ple: History,
    pub linear: [Recurrent; 6],
    pub indexed: [Kv; 2],
}
impl Payload for TinyState {
    fn validate(&self, n: usize) -> Result<()> {
        if self
            .linear
            .iter()
            .any(|s| s.conv.len() != 3 || s.memory.len() != 8 * 32 * 32)
        {
            return Err(crate::Error::compute("invalid GDN history length"));
        }
        for kv in &self.indexed {
            kv.validate_at(n)?;
        }
        Ok(())
    }
}
impl<P: Payload> Session<P> {
    // Check the scheduler's absolute range, not just agreement between two cache layers.
    pub fn commit_span<T>(
        &mut self,
        start: usize,
        rows: usize,
        work: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let end = start
            .checked_add(rows)
            .filter(|_| (1..=512).contains(&rows))
            .ok_or_else(|| crate::Error::compute("invalid Tiny ticket range"))?;
        self.validate_at(start)?;
        self.commit(|pending| {
            let value = work(pending)?;
            pending.validate_at(end)?;
            Ok(value)
        })
    }

    // Bounded metadata checks; no scans of historical KV or numeric equality on hot paths.
    fn validate_at(&self, n: usize) -> Result<()> {
        if self.position != n {
            return Err(crate::Error::compute("Tiny ticket cursor mismatch"));
        }
        self.state.validate(n)
    }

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
    fn state_is_private_until_valid() {
        #[derive(Clone, Default)]
        struct Counter(usize);
        impl Payload for Counter {
            fn validate(&self, n: usize) -> Result<()> {
                if self.0 == n {
                    Ok(())
                } else {
                    Err(crate::Error::compute("stale state"))
                }
            }
        }
        let mut seq = Session::<Counter>::default();
        assert!(
            seq.commit_span(0, 1, |s| {
                s.position = 1;
                s.state.0 = 2;
                Ok(())
            })
            .is_err()
        );
        assert_eq!((seq.position, seq.state.0), (0, 0));
        seq.commit_span(0, 1, |s| {
            s.position = 1;
            s.state.0 = 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(seq.state.0, 1);
    }
    fn span(start: usize, rows: usize) -> Result<()> {
        Sequence::default().commit_span(start, rows, |_| Ok(()))
    }
    #[test]
    fn y03_ticket_bounds_are_checked_before_work() {
        for (start, len) in [(0, 0), (0, 513), (1, 1), (usize::MAX, 2)] {
            let result = Sequence::default().commit_span(start, len, |_| -> Result<()> {
                panic!("unadmitted work ran")
            });
            assert!(result.is_err());
        }
        assert!(span(0, 1).is_err(), "no progress must not publish");
    }

    fn append(s: &mut Sequence) {
        let pos = s.position;
        s.position += 1;
        for layer in &mut s.state.indexed {
            layer.keys.push([0.; 128]);
            layer.values.push([0.; 128]);
            layer.partial.push((pos, [0.; 128]));
            if layer.partial.len() == 4 {
                layer.groups.push([0.; 128]);
                layer.partial.clear();
            }
        }
    }
    #[test]
    fn y03_bad_layer_or_cursor_never_publishes() {
        let mut seq = Sequence::default();
        seq.commit_span(0, 4, |s| {
            for _ in 0..4 {
                append(s);
            }
            Ok(())
        })
        .unwrap();
        for fault in 0..8 {
            let result = seq.commit_span(4, 1, |s| {
                append(s);
                match fault {
                    0 => s.position = 0,
                    1 => s.state.linear[4].memory.clear(),
                    2 => s.state.linear[5].conv.clear(),
                    3 => s.state.indexed[1].values.clear(),
                    4 => s.state.indexed[0].keys.clear(),
                    5 => s.state.indexed[1].groups.clear(),
                    6 => s.state.indexed[0].partial[0].0 = 0,
                    _ => s.state.indexed[1].partial.clear(),
                }
                Ok(())
            });
            assert!(result.is_err(), "fault {fault}");
            assert_eq!(seq.position, 4);
        }
        seq.commit_span(4, 1, |s| {
            append(s);
            Ok(())
        })
        .unwrap();
        seq.state.linear[1].conv.clear();
        let r = seq.commit_span(5, 1, |_| -> Result<()> { panic!("corrupt input used") });
        assert!(r.is_err());
    }
    #[test]
    fn aborted_chunk_leaves_no_history_or_kv() {
        let mut s = Sequence::default();
        let failed = s.commit::<()>(|next| {
            next.position += 1;
            next.state.ple.advance(7);
            next.state.linear[0].memory[0] = 2.;
            next.state.indexed[0].keys.push([1.; 128]);
            Err(crate::Error::compute("injected"))
        });
        assert!(failed.is_err());
        assert_eq!(s.position, 0);
        assert!(s.state.indexed[0].keys.is_empty());
        assert_eq!(s.state.linear[0].memory[0], 0.);
        assert_eq!(s.state.ple.advance(42), [42, 248044, 248044]);
    }
}
