use super::architecture::{ActiveGraph, Architecture};
use crate::{
    Error, Result,
    contract::{Clock, identity::hex},
    model::config::ModelConfig,
    model::{
        ModelReader, Weights,
        profiles::PROFILE,
        registry::{Backend, REGISTRY, SOURCE},
    },
    planner::WeightBudget,
    storage::Tracker,
};
use std::path::Path;

/// A fixed CPU graph. Each call to generate gets an independent sequence.
pub struct TinyEngine {
    pub(super) graph: ActiveGraph,
    pub(super) model_id: String,
    #[cfg(any(test, feature = "cuda"))]
    pub(super) raw_id: crate::contract::identity::Hash,
    pub(super) layout: String,
    pub(super) budget: WeightBudget,
}
impl TinyEngine {
    /// Open a directory containing the three pinned files. No network or Python.
    pub fn load(model_dir: &Path) -> Result<Self> {
        REGISTRY.open(PROFILE, &SOURCE, Backend::Cpu, |config| {
            Self::load_verified(model_dir, config)
        })
    }
    fn load_verified(model_dir: &Path, config: ModelConfig<'_>) -> Result<Self> {
        let clock = Clock::verify();
        let tracker = Tracker::default();
        let engine = {
            let verified =
                ModelReader::inspect(model_dir, &tracker, &clock)?.verify(None, &clock)?;
            let budget = WeightBudget::tiny(&verified)?;
            let weights = Weights::new(&verified, &clock, budget.resident_bytes)?;
            let graph = ActiveGraph::construct(config, weights)?;
            Self {
                graph,
                budget,
                #[cfg(any(test, feature = "cuda"))]
                raw_id: verified.id,
                model_id: hex(&verified.id),
                layout: hex(&verified.layout()),
            }
        };
        if tracker.snapshot() != [0; 4] {
            return Err(Error::compute("outstanding model readers"));
        }
        Ok(engine)
    }
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}
