#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A row-major [out, in] matrix. Do not transpose the BF16 source.
#[inline]
pub(crate) fn project<const O: usize>(w: &[f32], x: &[f32]) -> [f32; O] {
    assert_eq!(w.len(), O * x.len());
    std::array::from_fn(|i| dot(&w[i * x.len()..(i + 1) * x.len()], x))
}
#[cfg(test)]
mod tests {
    #[test]
    fn asymmetric() {
        assert_eq!(
            super::project::<2>(&[1., 2., 3., 4., 5., 6.], &[0., 1., 0.]),
            [2., 5.]
        )
    }
}
