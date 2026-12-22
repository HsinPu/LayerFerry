use super::{Job, Plan, Stamp};
use crate::{Error, Result};

#[derive(Debug, Copy, Clone)]
pub(crate) struct Reply {
    pub job: Job,
    pub raw: [f32; 8],
}
#[derive(Debug, Copy, Clone)]
pub(crate) struct Shared {
    pub stamp: Stamp,
    pub row: usize,
    pub value: [f32; 8],
}

#[derive(Default, Clone)]
struct Slots {
    seen: u8,
    raw: [[f32; 8]; 8],
    shared: Option<[f32; 8]>,
}

impl Stamp {
    fn check(self, other: Self) -> Result<()> {
        let key = if self.instance != other.instance {
            "instance"
        } else if self.ticket != other.ticket {
            "ticket"
        } else if self.visit != other.visit {
            "visit"
        } else if self.layer != other.layer {
            "layer"
        } else {
            return Ok(());
        };
        Err(Error::compute(format!(
            "stale {key}: expected {self:?}, got {other:?}"
        )))
    }
}

impl Plan<'_> {
    pub fn merge(&self, replies: &[Reply], shared: &[Shared]) -> Result<Vec<[f32; 8]>> {
        self.merge_parts([replies], [shared])
    }
    /// Pieces may arrive in any order. Only closing the whole ticket can yield output.
    pub fn merge_parts<'a>(
        &self,
        parts: impl IntoIterator<Item = &'a [Reply]>,
        extras: impl IntoIterator<Item = &'a [Shared]>,
    ) -> Result<Vec<[f32; 8]>> {
        let mut pending = vec![Slots::default(); self.routes.len()];
        for &Reply { job, raw } in parts.into_iter().flatten() {
            self.stamp.check(job.stamp)?;
            let (row, slot) = (job.row, job.slot);
            let at = |why: &str| Error::compute(format!("row {row} slot {slot}: {why}"));
            let record = pending.get_mut(row).ok_or_else(|| at("row index"))?;
            let route = self.routes[row];
            if slot >= 8 {
                return Err(at("slot index"));
            }
            if record.seen & (1 << slot) != 0 {
                return Err(at("duplicate"));
            }
            if job.expert != route.ids[slot] {
                return Err(at("expert"));
            }
            if job.side != usize::from(job.expert >= self.local_end) {
                return Err(at("side"));
            }
            // Echoed weight must be exactly the owner's original FP32 value.
            if job.weight.to_bits() != route.weights[slot].to_bits() {
                return Err(at("weight"));
            }
            if !raw.iter().all(|v| v.is_finite()) {
                return Err(at("nonfinite expert"));
            }
            record.raw[slot] = raw;
            record.seen |= 1 << slot;
        }
        for part in extras.into_iter().flatten() {
            self.stamp.check(part.stamp)?;
            let row = part.row;
            let record = pending
                .get_mut(row)
                .ok_or_else(|| Error::compute("shared row index"))?;
            if record.shared.is_some() {
                return Err(Error::compute(format!("row {row}: duplicate shared")));
            }
            if !part.value.iter().all(|v| v.is_finite()) {
                return Err(Error::compute(format!("row {row}: nonfinite shared")));
            }
            record.shared = Some(part.value);
        }
        let mut output = Vec::with_capacity(pending.len());
        for (row, slots) in pending.into_iter().enumerate() {
            if slots.seen != u8::MAX {
                let slot = slots.seen.trailing_ones();
                return Err(Error::compute(format!("row {row} slot {slot}: missing")));
            }
            let mut y = [0.; 8];
            for (part, weight) in slots.raw.iter().zip(self.routes[row].weights) {
                for i in 0..8 {
                    y[i] += part[i] * weight;
                }
            }
            let extra = slots
                .shared
                .ok_or_else(|| Error::compute(format!("row {row}: missing shared")))?;
            for i in 0..8 {
                y[i] += extra[i];
            }
            if !y.iter().all(|v| v.is_finite()) {
                return Err(Error::nonfinite(format!("row {row}: merged output")));
            }
            output.push(y);
        }
        Ok(output)
    }
}
