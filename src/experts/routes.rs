use crate::{Error, Result};
#[derive(Clone, Copy, Debug)]
pub(crate) struct Route {
    pub ids: [usize; 8],
    pub weights: [f32; 8],
}
impl Route {
    pub fn masses(ids: [usize; 8], values: [f32; 8]) -> Result<Self> {
        Ok(Self {
            ids,
            weights: crate::cpu::moe::normalize(values)?,
        })
    }
    pub(super) fn validate(&self, row: usize) -> Result<()> {
        let mut used = 0u32;
        for (s, (&e, &w)) in self.ids.iter().zip(&self.weights).enumerate() {
            if e >= 32 || used & (1 << e) != 0 {
                return Err(Error::compute(format!(
                    "row {row} slot {s}: invalid expert"
                )));
            }
            used |= 1 << e;
            if !(0.0..=1.).contains(&w) {
                return Err(Error::compute(format!(
                    "row {row} slot {s}: invalid weight"
                )));
            }
        }
        if (self.weights.iter().sum::<f32>() - 1.).abs() > 1e-5 {
            return Err(Error::compute(format!("row {row}: weight sum")));
        }
        Ok(())
    }
}
