use super::{Error, Result};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

pub(crate) static CANCELLED: AtomicBool = AtomicBool::new(false);
pub(crate) const VERIFY_MS: u64 = 120_000;
pub(crate) const DRAIN_MS: u64 = 5_000;
pub(crate) struct Clock {
    start: Instant,
    limit: Duration,
}
impl Clock {
    pub fn verify() -> Self {
        Self::new(VERIFY_MS)
    }
    pub fn drain() -> Self {
        Self::new(DRAIN_MS)
    }
    fn new(ms: u64) -> Self {
        Self {
            start: Instant::now(),
            limit: Duration::from_millis(ms),
        }
    }
    pub fn check(&self) -> Result<()> {
        self.decide(self.start.elapsed(), CANCELLED.load(Ordering::Acquire))
    }
    /// Keep the deadline active when draining an already failed operation.
    pub fn check_drain(&self, failed: bool) -> Result<()> {
        self.decide(
            self.start.elapsed(),
            !failed && CANCELLED.load(Ordering::Acquire),
        )
    }
    fn decide(&self, elapsed: Duration, cancel: bool) -> Result<()> {
        if elapsed >= self.limit {
            return Err(Error::new(
                "execution",
                "BACKEND",
                "TIMEOUT",
                "operation deadline reached",
                1,
            ));
        }
        if cancel {
            return Err(Error::cancelled("execution"));
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_operation_still_has_a_drain_deadline() {
        assert_eq!(Clock::new(0).check_drain(true).unwrap_err().code, "TIMEOUT");
        assert_eq!(Error::cancelled("execution").inner(), Some(130));
    }
    #[test]
    fn timeout_at_boundary_precedes_cancel() {
        for ms in [VERIFY_MS, DRAIN_MS] {
            let c = Clock::new(ms);
            assert!(c.decide(Duration::from_millis(ms - 1), false).is_ok());
            assert_eq!(
                c.decide(Duration::from_millis(ms - 1), true)
                    .unwrap_err()
                    .code,
                "USER_CANCELLED"
            );
            for t in [ms, ms + 1] {
                assert_eq!(
                    c.decide(Duration::from_millis(t), true).unwrap_err().code,
                    "TIMEOUT"
                );
            }
        }
    }
}
