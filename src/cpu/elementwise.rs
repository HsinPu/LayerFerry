use super::dot;
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
pub(super) fn shifted_exp(x: &mut [f32]) {
    let largest = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for p in x.iter_mut() {
        *p = (*p - largest).exp();
    }
}

pub(crate) fn softmax(x: &mut [f32]) {
    shifted_exp(x);
    let sum = x.iter().fold(0.0, |sum, &p| sum + p);
    for p in x {
        *p /= sum
    }
}

/// Gamma is already in its effective representation. Normalize each lane independently.
pub(crate) fn norm(x: &mut [f32], gamma: &[f32], group: usize) -> crate::Result<()> {
    norm_with_epsilon(x, gamma, group, 1e-6)
}

pub(crate) fn norm_with_epsilon(
    x: &mut [f32],
    gamma: &[f32],
    group: usize,
    epsilon: f32,
) -> crate::Result<()> {
    if x.is_empty() || group == 0 || x.len() != gamma.len() || !x.len().is_multiple_of(group) {
        return Err(crate::Error::compute("invalid RMSNorm layout"));
    }
    for (i, (row, g)) in x
        .chunks_exact_mut(group)
        .zip(gamma.chunks_exact(group))
        .enumerate()
    {
        // Do not let reciprocal(infinity) turn a finite but overflowing row into zeros.
        let energy = dot(row, row);
        if !energy.is_finite() {
            return Err(crate::Error::nonfinite(format!(
                "RMSNorm group {i} sum of squares"
            )));
        }
        let inv = (energy / group as f32 + epsilon).sqrt().recip();
        for (v, &k) in row.iter_mut().zip(g) {
            *v = *v * inv * k;
            if !v.is_finite() {
                return Err(crate::Error::nonfinite(format!("RMSNorm group {i} output")));
            }
        }
    }
    Ok(())
}

/// Channels are independent. Keep the raw convolution input, oldest first.
pub(crate) fn causal<const D: usize>(
    past: &mut [[f32; D]],
    current: &[f32; D],
    weights: &[f32],
    dilation: usize,
) -> [f32; D] {
    causal_raw(past, current, weights, dilation).map(silu)
}

pub(crate) fn causal_raw<const D: usize>(
    past: &mut [[f32; D]],
    current: &[f32; D],
    weights: &[f32],
    dilation: usize,
) -> [f32; D] {
    assert_eq!(past.len(), 3 * dilation);
    assert_eq!(weights.len(), 4 * D);
    let out = std::array::from_fn(|i| {
        let w = &weights[4 * i..4 * i + 4];
        w[0] * past[0][i]
            + w[1] * past[dilation][i]
            + w[2] * past[2 * dilation][i]
            + w[3] * current[i]
    });
    past.rotate_left(1);
    past[3 * dilation - 1] = *current;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn y07_norm_rejects_nonfinite_output_and_bad_grouping() {
        let mut x = [0., 0., 1., 0.];
        let err = norm(&mut x, &[1., 1., f32::MAX, 1.], 2).unwrap_err();
        assert_eq!(err.code, "NONFINITE");
        assert!(err.reason.contains("group 1"));
        for (len, group) in [(0, 8), (4, 0), (4, 3), (3, 2)] {
            let mut values = vec![1.; len];
            let result = norm(&mut values, &[1.; 4], group).unwrap_err();
            assert_eq!(result.code, "KERNEL_FAILED");
            assert!(values.iter().all(|&v| v == 1.));
        }
    }

    #[test]
    fn independent_groups_and_dilated_history() {
        let mut rows = [0., 0., 3., 4.];
        norm(&mut rows, &[1.; 4], 2).unwrap();
        assert_eq!(&rows[..2], &[0., 0.]);
        assert!((rows[2] - 3. / 12.500001f32.sqrt()).abs() < 1e-6);
        let mut past = [[0.]; 9];
        for t in 0..10 {
            let y = causal(&mut past, &[t as f32 + 1.], &[1., 2., 4., 8.], 3);
            if t == 9 {
                assert_eq!(y[0], silu(1. + 8. + 28. + 80.))
            }
        }
    }
}
