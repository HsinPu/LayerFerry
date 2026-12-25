use super::{TinyEngine, architecture::Architecture, sampler::argmax};
#[cfg(test)]
use crate::context::Sequence;
use crate::{
    Error, Result,
    contract::event::CANCELLED,
    model::profiles::{STOPS, VOCAB},
    qwen4::RowTrace,
};
use serde::Serialize;
use std::sync::atomic::Ordering;

/// Token IDs only. A zero generation limit observes the final prompt row.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub ids: &'a [u32],
    pub max_new_tokens: usize,
    pub chunk_size: usize,
    pub trace: bool,
}
impl<'a> Request<'a> {
    pub fn new(ids: &'a [u32], max_new_tokens: usize) -> Self {
        Self {
            ids,
            max_new_tokens,
            chunk_size: 8,
            trace: false,
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.ids.is_empty()
            || self.ids.len() > 4096
            || self.ids.iter().any(|&x| x as usize >= VOCAB)
        {
            return Err(Error::option(
                "--ids",
                "expected 1..4096 token IDs in 0..248319",
            ));
        }
        if self.max_new_tokens > 128 {
            return Err(Error::option("--max-new-tokens", "expected 0..128"));
        }
        if !(1..=512).contains(&self.chunk_size) {
            return Err(Error::option("--chunk-size", "expected 1..512"));
        }
        Ok(())
    }
}
#[derive(Debug, Serialize)]
pub struct Prediction {
    pub position: usize,
    pub id: u32,
    pub score: f32,
}
#[derive(Debug, Serialize)]
pub struct Generation {
    pub model_id: String,
    pub quant_layout_digest: String,
    pub backend: &'static str,
    pub weights: crate::WeightBudget,
    pub prompt_tokens: usize,
    pub processed: usize,
    pub forwards: usize,
    pub generated_ids: Vec<u32>,
    pub stop_reason: &'static str,
    pub predictions: Vec<Prediction>,
    pub logits_count: usize,
    /// Scores at the final processed position. The last sampled ID is not fed back.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub logits: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace: Option<RowTrace>,
}

fn running() -> Result<()> {
    if CANCELLED.load(Ordering::Acquire) {
        return Err(Error::cancelled("forward"));
    }
    Ok(())
}

impl TinyEngine {
    #[cfg(feature = "cuda")]
    pub(super) fn fixed_stop(&self, ids: &[u32], step: usize, id: u32) -> Result<Generation> {
        let mut case = observation::Case {
            capacity: 40,
            inject: Some((step, id)),
            ..Default::default()
        };
        self.execute(Request::new(ids, 8), Some(&mut case))
    }
    pub fn generate(&self, request: Request<'_>) -> Result<Generation> {
        self.execute(
            request,
            #[cfg(any(test, feature = "cuda"))]
            None,
        )
    }

    fn execute(
        &self,
        request: Request<'_>,
        #[cfg(any(test, feature = "cuda"))] diagnostic: Option<&mut observation::Case<'_>>,
    ) -> Result<Generation> {
        self.execute_window(
            request,
            #[cfg(any(test, feature = "cuda"))]
            diagnostic,
            #[cfg(feature = "cuda")]
            false,
        )
    }

    fn execute_window(
        &self,
        request: Request<'_>,
        #[cfg(any(test, feature = "cuda"))] mut diagnostic: Option<&mut observation::Case<'_>>,
        #[cfg(feature = "cuda")] window: bool,
    ) -> Result<Generation> {
        request.validate()?;
        #[cfg(any(test, feature = "cuda"))]
        if let Some(case) = diagnostic.as_ref() {
            case.validate(request)?;
        }
        let mut seq = self.graph.new_state();
        let mut forwards = 0;
        let mut cursor = 0;
        let mut generated = Vec::new();
        let mut predictions = Vec::new();
        let mut prompt = request.ids.chunks(request.chunk_size);
        let mut next = [0u32];
        // Each iteration consumes one prompt chunk or the previous sampled ID.
        loop {
            let chunk = prompt.next().unwrap_or(&next);
            let choose = prompt.len() == 0;
            let mut trace = (request.trace && choose).then(RowTrace::default);
            #[cfg(test)]
            let mut verified = 0;
            let logits = seq.commit_span(cursor, chunk.len(), |s| {
                #[cfg(test)]
                if let Some(refs) = diagnostic.as_ref().and_then(|case| case.prefixes) {
                    for (i, token) in chunk.iter().enumerate() {
                        let reference = refs
                            .get(s.position)
                            .ok_or_else(|| Error::compute("unexpected row"))?;
                        let mut row = RowTrace::default();
                        let scores = self.graph.forward_span(
                            s,
                            std::slice::from_ref(token),
                            Some(&mut row),
                            running,
                        )?;
                        diagnostics::compare_row(reference, &row, &scores)?;
                        verified += 1;
                        if i + 1 == chunk.len() {
                            if trace.is_some() {
                                trace = Some(row);
                            }
                            running()?;
                            return Ok(scores);
                        }
                    }
                }
                #[cfg(feature = "cuda")]
                if window {
                    return native_window::forward(
                        self,
                        s,
                        chunk,
                        cursor + chunk.len(),
                        trace.as_mut(),
                    );
                }
                self.graph.forward_span(s, chunk, trace.as_mut(), running)
            })?;
            cursor += chunk.len();
            forwards += 1;
            #[cfg(any(test, feature = "cuda"))]
            if let Some(case) = diagnostic.as_mut() {
                #[cfg(test)]
                {
                    case.checked += verified;
                }
                case.observe(seq.position - 1, &logits, trace.as_ref())?;
            }
            if !choose {
                continue;
            }
            let (id, score) = argmax(&logits)?;
            #[cfg(any(test, feature = "cuda"))]
            let id = diagnostic
                .as_ref()
                .map_or(id, |case| case.select(predictions.len() + 1, id));
            #[cfg(any(test, feature = "cuda"))]
            let score = if diagnostic.is_some() {
                logits[id as usize]
            } else {
                score
            };
            predictions.push(Prediction {
                position: seq.position - 1,
                id,
                score,
            });
            let stop_reason = if request.max_new_tokens == 0 {
                #[cfg(any(test, feature = "cuda"))]
                if let Some(case) = diagnostic.as_mut() {
                    if let Some(token) = case.force() {
                        next = [token];
                        continue;
                    }
                    "replay_complete"
                } else {
                    "observe"
                }
                #[cfg(not(any(test, feature = "cuda")))]
                "observe"
            } else {
                generated.push(id);
                if STOPS.contains(&id) {
                    "eos"
                } else if generated.len() == request.max_new_tokens {
                    "length"
                } else {
                    next = [id];
                    continue;
                }
            };
            return Ok(Generation {
                model_id: self.model_id.clone(),
                quant_layout_digest: self.layout.clone(),
                backend: "rust-cpu-fp32",
                weights: self.budget,
                prompt_tokens: request.ids.len(),
                processed: seq.position,
                forwards,
                generated_ids: generated,
                predictions,
                stop_reason,
                logits_count: logits.len(),
                logits,
                trace,
            });
        }
    }
}

#[cfg(test)]
mod diagnostics;
#[cfg(feature = "cuda")]
pub(crate) mod native_window;
#[cfg(any(test, feature = "cuda"))]
mod observation;
#[cfg(feature = "cuda")]
pub(crate) mod q8_long;
#[cfg(feature = "cuda")]
pub(crate) mod rows;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_and_token_bounds() {
        assert!(Request::new(&[0, 248319], 0).validate().is_ok());
        assert!(Request::new(&[], 1).validate().is_err());
        assert!(Request::new(&[248320], 1).validate().is_err());
        assert!(Request::new(&[1; 4097], 1).validate().is_err());
        assert!(Request::new(&[0], 129).validate().is_err());
        assert!(
            Request {
                chunk_size: 0,
                ..Request::new(&[0], 1)
            }
            .validate()
            .is_err()
        );
    }
}
