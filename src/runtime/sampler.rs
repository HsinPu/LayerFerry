use crate::{Error, Result};

/// Strict comparison preserves the first (lowest) ID, including +/- zero ties.
pub(super) fn argmax(logits: &[f32]) -> Result<(u32, f32)> {
    let mut best = (0, f32::NEG_INFINITY);
    if logits.is_empty() {
        return Err(Error::compute("empty logits"));
    }
    for (id, &score) in logits.iter().enumerate() {
        if !score.is_finite() {
            return Err(Error::nonfinite(format!("invalid logit at slot {id}")));
        }
        if score > best.1 {
            best = (id as u32, score)
        }
    }
    Ok(best)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_and_invalid() {
        assert_eq!(argmax(&[-3., -0., 0.]).unwrap().0, 1);
        assert_eq!(argmax(&[3., 3.]).unwrap().0, 0);
        assert!(argmax(&[]).is_err());
        assert!(argmax(&[0., f32::NAN]).is_err());
    }
}
