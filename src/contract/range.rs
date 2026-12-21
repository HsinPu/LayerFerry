use super::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: u64,
    pub end: u64,
}
impl Span {
    pub fn checked(start: u64, end: u64, limit: u64) -> Result<Self> {
        if start >= end || end > limit {
            return Err(Error::model("INVALID_RANGE", "invalid half-open interval"));
        }
        Ok(Self { start, end })
    }
    pub fn bytes(self) -> u64 {
        self.end - self.start
    }
    pub fn length(shape: &[u64], width: u64) -> Result<u64> {
        shape
            .iter()
            .try_fold(width, |n, &d| n.checked_mul(d).filter(|&v| v > 0))
            .ok_or_else(|| Error::model("INVALID_RANGE", "shape or element size overflow"))
    }
}
