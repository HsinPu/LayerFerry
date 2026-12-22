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
pub(crate) fn norm(x: &mut [f32], gamma: &[f32], group: usize) {
    assert_eq!(x.len(), gamma.len());
    assert!(x.len().is_multiple_of(group));
    for (row, g) in x.chunks_exact_mut(group).zip(gamma.chunks_exact(group)) {
        let inv = (dot(row, row) / group as f32 + 1e-6).sqrt().recip();
        for (v, &k) in row.iter_mut().zip(g) {
            *v = *v * inv * k
        }
    }
}

/// Channels are independent. Keep the raw convolution input, oldest first.
pub(crate) fn causal<const D: usize>(
    past: &mut [[f32; D]],
    current: &[f32; D],
    weights: &[f32],
    dilation: usize,
) -> [f32; D] {
    assert_eq!(past.len(), 3 * dilation);
    assert_eq!(weights.len(), 4 * D);
    let out = std::array::from_fn(|i| {
        let w = &weights[4 * i..4 * i + 4];
        silu(
            w[0] * past[0][i]
                + w[1] * past[dilation][i]
                + w[2] * past[2 * dilation][i]
                + w[3] * current[i],
        )
    });
    past.rotate_left(1);
    past[3 * dilation - 1] = *current;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_groups_and_dilated_history() {
        let mut rows = [0., 0., 3., 4.];
        norm(&mut rows, &[1.; 4], 2);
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
