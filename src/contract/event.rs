use super::{Error, Result};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

#[cfg(test)]
thread_local! { pub(crate) static CANCEL_ON_CHECK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
thread_local! { pub(crate) static CANCEL_ON_DRAIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
thread_local! {
    pub(crate) static EXPIRE_CHECK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static EXPIRE_DRAIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn expires(counter: &'static std::thread::LocalKey<std::cell::Cell<usize>>) -> bool {
    let left = counter.get();
    counter.set(left.saturating_sub(1));
    left == 1
}
pub(crate) static CANCELLED: AtomicBool = AtomicBool::new(false);
pub(crate) const VERIFY_MS: u64 = 120_000;
pub(crate) const DRAIN_MS: u64 = 5_000;
pub(crate) struct Clock {
    start: Instant,
    limit: Duration,
}
impl Clock {
    #[cfg(test)]
    pub(crate) fn expired() -> Self {
        Self::new(0)
    }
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
        #[cfg(test)]
        if expires(&EXPIRE_CHECK) {
            return self.decide(self.limit, false);
        }
        #[cfg(test)]
        if CANCEL_ON_CHECK.get() != 0 {
            let n = CANCEL_ON_CHECK.get() - 1;
            CANCEL_ON_CHECK.set(n);
            if n == 0 {
                return self.decide(self.start.elapsed(), true);
            }
        }
        self.decide(self.start.elapsed(), CANCELLED.load(Ordering::Acquire))
    }
    /// Keep the deadline active when draining an already failed operation.
    pub fn check_drain(&self, failed: bool) -> Result<()> {
        #[cfg(test)]
        if expires(&EXPIRE_DRAIN) {
            return self.decide(self.limit, false);
        }
        #[cfg(test)]
        if CANCEL_ON_DRAIN.get() != 0 {
            let n = CANCEL_ON_DRAIN.get() - 1;
            CANCEL_ON_DRAIN.set(n);
            if n == 0 {
                return self.decide(self.start.elapsed(), !failed);
            }
        }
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
