//! Static binding: selection is done once, not once per token.
use crate::{
    Error, Result, RowTrace,
    context::Sequence,
    model::{
        Weights,
        config::{ArchitectureId, ModelConfig},
    },
    qwen4::Qwen4Graph,
};

pub(super) type ActiveGraph = Qwen4Graph;

/// The scheduler owns the transaction, cancellation policy and sampling.
/// Implementations operate only on the private state supplied by commit_span.
pub(super) trait Architecture: Sized {
    type State;
    fn construct(config: ModelConfig<'_>, weights: Weights<'_>) -> Result<Self>;
    fn new_state(&self) -> Self::State;
    fn forward_span(
        &self,
        state: &mut Self::State,
        ids: &[u32],
        trace: Option<&mut RowTrace>,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>>;
}
impl Architecture for Qwen4Graph {
    type State = Sequence;
    fn construct(config: ModelConfig<'_>, weights: Weights<'_>) -> Result<Self> {
        match config.architecture {
            ArchitectureId::Qwen4Moe => Self::load(weights),
        }
    }
    fn new_state(&self) -> Sequence {
        Sequence::default()
    }
    fn forward_span(
        &self,
        state: &mut Sequence,
        ids: &[u32],
        mut trace: Option<&mut RowTrace>,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let (&last, prefix) = ids
            .split_last()
            .ok_or_else(|| Error::compute("empty architecture span"))?;
        for &id in prefix {
            checkpoint()?;
            self.row(id, state, None)?;
        }
        checkpoint()?;
        let hidden = self.row(last, state, trace.as_deref_mut())?;
        let logits = self.project(&hidden, trace)?;
        checkpoint()?;
        Ok(logits)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Request, TinyEngine};
    #[test]
    #[ignore = "requires pinned Tiny files"]
    fn boundary_rollback_and_retry() {
        let engine = TinyEngine::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Tiny-Qwen4"),
        )
        .unwrap();
        let mut state = engine.graph.new_state();
        let ids = [7, 0, 42, 248044];
        for fail in [2, 5] {
            let mut calls = 0;
            let result = state.commit_span(0, ids.len(), |s| {
                engine.graph.forward_span(s, &ids, None, || {
                    calls += 1;
                    if calls == fail {
                        Err(crate::Error::cancelled("forward"))
                    } else {
                        Ok(())
                    }
                })
            });
            assert_eq!(result.unwrap_err().category, "CANCELLED");
            assert_eq!(state.position, 0);
        }
        let mut trace = crate::RowTrace::default();
        let values = state
            .commit_span(0, ids.len(), |s| {
                engine
                    .graph
                    .forward_span(s, &ids, Some(&mut trace), || Ok(()))
            })
            .unwrap();
        let single = engine
            .generate(Request {
                trace: true,
                chunk_size: 1,
                ..Request::new(&ids, 0)
            })
            .unwrap();
        assert_eq!(state.position, 4);
        assert_eq!(values, single.logits);
        assert_eq!(
            serde_json::to_vec(&trace).unwrap(),
            serde_json::to_vec(&single.trace.unwrap()).unwrap()
        );
    }
}
