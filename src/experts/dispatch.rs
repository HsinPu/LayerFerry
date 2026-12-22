use super::Route;
use crate::{Error, Result};
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub ticket: u64,
    pub visit: usize,
    pub layer: usize,
    pub instance: u64,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct Job {
    pub stamp: Stamp,
    pub row: usize,
    pub slot: usize,
    pub expert: usize,
    pub weight: f32,
    pub side: usize,
}

/// The owner's immutable rows are authoritative. Jobs are disposable copies.
pub(crate) struct Plan<'a> {
    pub(super) stamp: Stamp,
    pub(super) routes: &'a [Route],
    pub(super) local_end: usize,
    pub(super) jobs: [Vec<Job>; 2],
    masks: Vec<[u8; 2]>,
}
impl<'a> Plan<'a> {
    pub fn new(stamp: Stamp, local_end: usize, routes: &'a [Route]) -> Result<Self> {
        if !matches!(local_end, 16 | 24 | 32)
            || stamp.layer >= 8
            || stamp.layer != stamp.visit
            || !(1..=512).contains(&routes.len())
        {
            return Err(Error::compute("invalid Tiny dispatch plan"));
        }
        let mut buckets: [Vec<Job>; 32] = std::array::from_fn(|_| Vec::new());
        let mut masks = vec![[0u8; 2]; routes.len()];
        for (row, route) in routes.iter().enumerate() {
            route.validate(row)?;
            for (slot, (&expert, &weight)) in route.ids.iter().zip(&route.weights).enumerate() {
                let side = usize::from(expert >= local_end);
                masks[row][side] |= 1 << slot;
                buckets[expert].push(Job {
                    stamp,
                    row,
                    slot,
                    expert,
                    weight,
                    side,
                });
            }
        }
        let mut jobs = [Vec::new(), Vec::new()];
        for (expert, bucket) in buckets.into_iter().enumerate() {
            jobs[usize::from(expert >= local_end)].extend(bucket);
        }
        Ok(Self {
            stamp,
            local_end,
            routes,
            jobs,
            masks,
        })
    }
    pub fn layer(&self) -> usize {
        self.stamp.layer
    }
    pub fn masks(&self, row: usize) -> [u8; 2] {
        self.masks[row]
    }
}

use super::{Reply, Shared};
#[derive(Debug)]
pub(crate) struct Batch {
    pub replies: Vec<Reply>,
    pub shared: Vec<Shared>,
    pub remote_inputs: usize,
    pub remote_slots: usize,
}
impl Plan<'_> {
    pub fn run(
        &self,
        inputs: &[[f32; 8]],
        compute: impl Fn(Job, &[f32; 8]) -> Result<[f32; 8]> + Sync,
        shared: impl Fn(&[f32; 8]) -> Result<[f32; 8]>,
    ) -> Result<Batch> {
        if inputs.len() != self.routes.len() || !inputs.as_flattened().iter().all(|x| x.is_finite())
        {
            return Err(Error::compute("invalid Tiny dispatch inputs"));
        }
        // Compact exactly one copy per remote row; never coalesce by value.
        let mut source = vec![None; inputs.len()];
        let mut payload = Vec::new();
        for job in &self.jobs[1] {
            if source[job.row].is_none() {
                source[job.row] = Some(payload.len());
                payload.push(inputs[job.row]);
            }
        }
        std::thread::scope(|scope| {
            let worker = (!payload.is_empty()).then(|| {
                scope.spawn(|| {
                    self.jobs[1]
                        .iter()
                        .map(|&job| {
                            let index = source[job.row]
                                .ok_or_else(|| Error::compute("missing remote input"))?;
                            Ok(Reply {
                                job,
                                raw: compute(job, &payload[index])?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
            });
            let local = self.jobs[0]
                .iter()
                .map(|&job| {
                    Ok(Reply {
                        job,
                        raw: compute(job, &inputs[job.row])?,
                    })
                })
                .collect::<Result<Vec<_>>>();
            let shared = inputs
                .iter()
                .enumerate()
                .map(|(row, x)| {
                    Ok(Shared {
                        stamp: self.stamp,
                        row,
                        value: shared(x)?,
                    })
                })
                .collect::<Result<Vec<_>>>();
            let remote = match worker {
                Some(handle) => handle
                    .join()
                    .map_err(|_| Error::compute("remote worker panicked"))??,
                None => Vec::new(),
            };
            let mut replies = local?;
            let remote_slots = remote.len();
            replies.extend(remote);
            Ok(Batch {
                replies,
                shared: shared?,
                remote_inputs: payload.len(),
                remote_slots,
            })
        })
    }
}
