use crate::{
    Error, Result,
    model::{StorageClass, VerifiedModel},
};
use serde::Serialize;

/// Logical data bytes in the fixed Tiny CPU graph. This excludes scratch, KV,
/// allocator overhead, telemetry and executable memory. It is not process RSS.
#[derive(Debug, Clone, Copy, Serialize, Default, PartialEq, Eq)]
pub struct WeightBudget {
    pub text_source_bytes: u64,
    pub fp32_bytes: u64,
    pub ple_bf16_bytes: u64,
    pub index_i64_bytes: u64,
    pub resident_bytes: u64,
}

impl WeightBudget {
    pub(crate) fn tiny(model: &VerifiedModel) -> Result<Self> {
        let mut bytes = Self::default();
        for (class, len) in model.payloads() {
            let dest = match class {
                StorageClass::Expand => &mut bytes.fp32_bytes,
                StorageClass::Lookup => &mut bytes.ple_bf16_bytes,
                StorageClass::Index => &mut bytes.index_i64_bytes,
                StorageClass::Inactive => continue,
            };
            bytes.text_source_bytes = bytes.text_source_bytes.checked_add(len).ok_or_else(limit)?;
            *dest = dest.checked_add(len).ok_or_else(limit)?;
        }
        bytes.fp32_bytes = bytes.fp32_bytes.checked_mul(2).ok_or_else(limit)?;
        // The fixed profile bounds the parameter payload independently of file lengths.
        bytes.check(Some(19_701_912))
    }

    fn check(mut self, limit_bytes: Option<u64>) -> Result<Self> {
        self.resident_bytes = self
            .fp32_bytes
            .checked_add(self.ple_bf16_bytes)
            .and_then(|v| v.checked_add(self.index_i64_bytes))
            .ok_or_else(limit)?;
        if !limit_bytes.is_some_and(|n| self.resident_bytes <= n) {
            return Err(limit());
        }
        Ok(self)
    }
}
fn limit() -> Error {
    Error::new(
        "plan",
        "BUDGET",
        "POOL_LIMIT",
        "Tiny CPU parameter budget exceeded or unavailable",
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parameter_budget_boundaries() {
        let b = WeightBudget {
            fp32_bytes: 19_683_200,
            ple_bf16_bytes: 18_432,
            index_i64_bytes: 280,
            ..Default::default()
        };
        assert_eq!(
            b.check(Some(19_701_912)).unwrap().resident_bytes,
            19_701_912
        );
        assert!(b.check(Some(19_701_911)).is_err());
        assert!(b.check(None).is_err());
        assert!(
            WeightBudget {
                fp32_bytes: u64::MAX,
                ..b
            }
            .check(Some(u64::MAX))
            .is_err()
        );
    }
}
