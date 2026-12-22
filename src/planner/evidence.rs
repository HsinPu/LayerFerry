//! Payload reservations for the fixed Tiny Z06 diagnostic. Not process RSS.
use crate::{Error, Result};
use serde::Serialize;

#[derive(Debug, Copy, Clone, Serialize)]
#[non_exhaustive]
pub struct TinyEvidenceBudget {
    pub tickets: u64,
    pub full_pair_bytes: u64,
    pub sample_pair_bytes: u64,
    pub retained_bytes: u64,
    pub archive_bytes: u64,
    pub event_bytes: u64,
    pub terminal_bytes: u64,
    pub workspace_bytes: u64,
    pub disk_bytes: u64,
}

fn overflow() -> Error {
    Error::new("plan", "BUDGET", "POOL_LIMIT", "Z06 byte count overflow", 1)
}
fn state(n: u64) -> Result<u64> {
    n.div_ceil(256)
        .checked_mul(589_824)
        .and_then(|n| n.checked_add(238_728))
        .ok_or_else(overflow)
}
impl TinyEvidenceBudget {
    /// 135 committed boundaries, four isolated probes, six samples and three fault slots.
    pub fn long() -> Result<Self> {
        let ends = (1..=8).map(|i| i * 512).chain(4097..=4223);
        let mut full = 0u64;
        let mut tickets = 0;
        for n in ends {
            full = full.checked_add(state(n)?).ok_or_else(overflow)?;
            tickets += 1;
        }
        Self::reserve(
            tickets,
            tickets + 4,
            4223,
            9,
            full.checked_mul(2).ok_or_else(overflow)?,
        )
    }
    /// Two passes over the same 39 prefixes. Only the first stores full pairs.
    pub fn short() -> Result<Self> {
        Self::reserve(78, 78, 39, 39, 2 * 78 * state(39)?)
    }
    fn reserve(
        tickets: u64,
        events: u64,
        last: u64,
        keep: u64,
        full_pair_bytes: u64,
    ) -> Result<Self> {
        // All factors here are fixed by the two profiles, not file or request sizes.
        let sample_pair_bytes = 2 * (state(last)? + 248_320 * 4);
        let retained_bytes = keep * sample_pair_bytes;
        let archive_bytes = sample_pair_bytes / 2 + 256 * 1024;
        let event_bytes = events * 4096;
        let terminal_bytes = 256 * 1024;
        // Include one independent staging allowance. The final file publishes in-place.
        let disk_bytes = (keep * 2 + 1) * archive_bytes + event_bytes + terminal_bytes;
        // Two previous pairs, the current pair, materialized views, wire buffers,
        // reference reconstruction and re-encoding; plus bounded comparison scratch.
        let workspace_bytes = 14 * archive_bytes + 32 * 1024 * 1024;
        Ok(Self {
            tickets,
            full_pair_bytes,
            sample_pair_bytes,
            retained_bytes,
            archive_bytes,
            event_bytes,
            terminal_bytes,
            disk_bytes,
            workspace_bytes,
        })
    }
    /// Admit the comparison buffers and output separately. No reservation of OS memory.
    pub fn admit(&self, workspace: u64, quota: u64, free: u64) -> Result<()> {
        if self.workspace_bytes > workspace {
            return Err(Error::new(
                "plan",
                "BUDGET",
                "POOL_LIMIT",
                format!(
                    "Z06 workspace needs {} bytes, available {workspace}",
                    self.workspace_bytes
                ),
                1,
            ));
        }
        if self.disk_bytes > quota.min(free) {
            return Err(Error::new(
                "plan",
                "EVIDENCE",
                "INCOMPLETE",
                format!(
                    "Z06 evidence needs {} bytes, available {}",
                    self.disk_bytes,
                    quota.min(free)
                ),
                1,
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn z06_two_histories_are_not_a_sampling_plan() {
        let p = TinyEvidenceBudget::long().unwrap();
        assert_eq!(p.tickets, 135);
        assert_eq!(p.full_pair_bytes, 2_696_251_248);
        assert!(p.full_pair_bytes > 2 << 30);
        assert_eq!(p.sample_pair_bytes, 22_518_032);
        assert_eq!(p.retained_bytes, 202_662_288);
        assert!(p.disk_bytes > p.retained_bytes);
        assert!(p.workspace_bytes >= 7 * p.sample_pair_bytes + (32 << 20));
        assert_eq!(state(256).unwrap(), 828_552);
        assert_eq!(state(257).unwrap(), 1_418_376);
        assert!(state(u64::MAX).is_err());
        p.admit(p.workspace_bytes, p.disk_bytes, p.disk_bytes)
            .unwrap();
        let error = p
            .admit(p.workspace_bytes - 1, p.disk_bytes, p.disk_bytes)
            .unwrap_err();
        assert_eq!((error.category, error.code), ("BUDGET", "POOL_LIMIT"));
        for (cap, free) in [(p.disk_bytes - 1, u64::MAX), (u64::MAX, p.disk_bytes - 1)] {
            let error = p.admit(p.workspace_bytes, cap, free).unwrap_err();
            assert_eq!((error.category, error.code), ("EVIDENCE", "INCOMPLETE"));
        }
    }
}
