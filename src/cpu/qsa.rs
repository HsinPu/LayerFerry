use super::{dot, softmax};
#[cfg(feature = "cuda")]
pub(crate) mod compat;

/// Text has identical temporal, height and width indices. Rotate only 16 coordinates.
pub(crate) struct Rope([(f32, f32); 8]);
impl Rope {
    pub fn at(position: usize) -> Self {
        Self::axes([position; 3])
    }

    // Tiny's [3,3,2] sections interleave temporal, height, width across eight pairs.
    pub(crate) fn axes(positions: [usize; 3]) -> Self {
        Self(std::array::from_fn(|i| {
            let inv = 10_000_000f32.powf(i as f32 / 8.).recip();
            (positions[i % 3] as f32 * inv).sin_cos()
        }))
    }
    pub fn apply(&self, x: &mut [f32]) {
        for (i, &(sin, cos)) in self.0.iter().enumerate() {
            let (a, b) = (x[i], x[i + 8]);
            x[i] = a * cos - b * sin;
            x[i + 8] = b * cos + a * sin;
        }
    }
}

// Never evaluate a future or incomplete group, even if the caller has a longer backing store.
// Smaller prefixes skip scoring altogether, since all complete groups fit.
pub(crate) fn choose(
    len: usize,
    score: impl Fn(usize) -> crate::Result<f32>,
) -> crate::Result<Vec<usize>> {
    let count = len / 4;
    if count <= 512 {
        return Ok((0..len).collect());
    }
    let mut order = Vec::with_capacity(count);
    for i in 0..count {
        let x = score(i)?;
        if !x.is_finite() {
            return Err(crate::Error::nonfinite("non-finite QSA group score"));
        }
        order.push((i, x));
    }
    // All scores are finite. Numeric ties include -0 and +0; never bucket adjacent floats.
    order.select_nth_unstable_by(
        512,
        |(a, x), (b, y)| {
            if x == y { a.cmp(b) } else { y.total_cmp(x) }
        },
    );
    order[..512].sort_unstable_by_key(|e| e.0);
    let mut rows = Vec::with_capacity(2048 + len % 4);
    for &(i, _) in &order[..512] {
        rows.extend(i * 4..i * 4 + 4);
    }
    rows.extend(count * 4..len);
    Ok(rows)
}

pub(crate) fn group_score(q: &[f32], key: &[f32; 128]) -> crate::Result<f32> {
    let mut sum = 0.;
    for head in q.as_chunks::<128>().0 {
        let x = dot(head, key);
        // f32::max(NaN,0) would silently turn a corrupted score into a valid zero tie.
        if !x.is_finite() {
            return Err(crate::Error::nonfinite("non-finite QSA index dot"));
        }
        sum += x.max(0.);
    }
    Ok(sum / 128f32.sqrt())
}

pub(crate) fn select(q: &[f32], groups: &[[f32; 128]], len: usize) -> crate::Result<Vec<usize>> {
    if len == 0 || q.len() != 512 || groups.len() < len / 4 {
        return Err(crate::Error::compute("invalid QSA causal prefix"));
    }
    choose(len, |i| group_score(q, &groups[i]))
}
pub(crate) fn attention(
    q: &[f32],
    head: usize,
    rows: &[usize],
    keys: &[[f32; 128]],
    values: &[[f32; 128]],
    #[cfg(any(test, feature = "cuda"))] probabilities: Option<&mut Vec<f32>>,
) -> [f32; 64] {
    let segment = 64 * (head / 8);
    let mut scores = rows
        .iter()
        .map(|&i| dot(q, &keys[i][segment..segment + 64]) * 0.125)
        .collect::<Vec<_>>();
    softmax(&mut scores);
    #[cfg(any(test, feature = "cuda"))]
    if let Some(p) = probabilities {
        p.extend_from_slice(&scores);
    }
    let mut out = [0.; 64];
    for (&i, score) in rows.iter().zip(scores) {
        for (y, &v) in out.iter_mut().zip(&values[i][segment..segment + 64]) {
            *y += score * v
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_numeric_ties_ignore_zero_sign_but_preserve_one_ulp() {
        for n in [2052, 2053, 2560] {
            let rows = choose(n, |i| Ok(if i < 512 { -0.0 } else { 0.0 })).unwrap();
            assert_eq!(rows[2047], 2047);
            assert_eq!(&rows[2048..], &(n / 4 * 4..n).collect::<Vec<_>>());
            let better =
                choose(n, |i| Ok(if i == 512 { f32::from_bits(1) } else { -0.0 })).unwrap();
            assert_eq!(better[2047], 2051);
        }
    }

    #[test]
    fn y07_interleaved_axes_and_text_positions() {
        fn check<const W: usize>(axes: [usize; 3], rot: Rope) {
            let original: [f32; W] =
                std::array::from_fn(|j| (((37 * j + 11) % 127) as f32 - 63.) / 64.);
            let mut v = original;
            rot.apply(&mut v);
            for (i, axis) in [0, 1, 2, 0, 1, 2, 0, 1].into_iter().enumerate() {
                let angle = axes[axis] as f64 / 10_000_000_f64.powf(i as f64 / 8.);
                let (sin, cos) = angle.sin_cos();
                let (a, b) = (original[i] as f64, original[i + 8] as f64);
                for (c, expect) in [(i, a * cos - b * sin), (i + 8, a * sin + b * cos)] {
                    assert!(
                        (v[c] as f64 - expect).abs() <= 1e-5 + 1e-5 * expect.abs(),
                        "axes {axes:?} channel {c}"
                    );
                }
            }
            assert_eq!(v[16..], original[16..]);
        }
        for pos in [0, 1, 255, 256] {
            check::<64>([pos; 3], Rope::at(pos));
            check::<128>([pos; 3], Rope::at(pos));
        }
        check::<64>([1, 2, 3], Rope::axes([1, 2, 3]));
        check::<128>([1, 2, 3], Rope::axes([1, 2, 3]));
    }

    #[test]
    fn rope_pairs_and_suffix() {
        let mut x = [3.; 64];
        x[0] = 1.;
        x[8] = 0.;
        let old = x;
        Rope::at(0).apply(&mut x);
        assert_eq!(old, x);
        Rope::at(1).apply(&mut x);
        assert_eq!((x[0], x[8]), (1f32.cos(), 1f32.sin()));
        assert_eq!(x[16..], old[16..]);
    }
    #[test]
    fn y07_causal_shape_errors() {
        let full = vec![[0.; 128]; 513];
        let q = [1.; 512];
        for (w, n) in [(512, 0), (511, 4), (512, 2052)] {
            assert!(select(&q[..w], &full[..512], n).is_err());
        }
        let mut invalid = full;
        invalid[512][0] = f32::NAN;
        assert_eq!(select(&q, &invalid, 2052).unwrap_err().code, "NONFINITE");
        assert!(select(&q, &invalid, 2051).is_ok());
    }

    #[test]
    fn y07_cutoff_is_one_fp32_step() {
        let mut scores = [1f32; 513];
        for (boost, omitted) in [(None, 512), (Some(512), 511)] {
            if let Some(i) = boost {
                scores[i] = 1f32.next_up();
            }
            for n in [2052, 2053] {
                let rows = choose(n, |i| Ok(scores[i])).unwrap();
                let expected: Vec<_> = (0..n).filter(|j| j / 4 != omitted).collect();
                assert_eq!(rows, expected);
            }
        }
        let oldest = choose(2053, |i| Ok(if i == 0 { 1000. } else { i as f32 })).unwrap();
        assert!(oldest.starts_with(&[0, 1, 2, 3, 8]));
        assert_eq!(oldest.last(), Some(&2052));
    }

    #[test]
    fn y07_future_groups_never_enter_the_prefix() {
        let mut keys = vec![[0.; 128]; 640];
        keys[513][0] = 1000.;
        keys[639][1] = f32::NAN;
        let q = [1.; 512];
        for n in [3, 4, 5, 2051, 2052, 2053] {
            let actual = select(&q, &keys, n).unwrap();
            let mut causal: Vec<_> = (0..n.min(2048)).collect();
            if n > 2048 {
                causal.extend(n / 4 * 4..n);
            }
            assert_eq!(actual.len(), causal.len(), "prefix {n}");
            assert_eq!(actual, causal, "prefix {n}");
        }
    }

    #[test]
    fn changing_budget_and_partial_group() {
        let mut keys = vec![[0.; 128]; 513];
        let q = [1.; 512];
        for n in [3, 4, 5, 2048, 2051, 2052, 2053] {
            let rows = select(&q, &keys[..n / 4], n).unwrap();
            assert_eq!(rows.len(), (n / 4).min(512) * 4 + n % 4);
            assert!(rows.windows(2).all(|w| w[0] < w[1]));
            assert!(rows.iter().all(|&v| v < n));
            if n == 2053 {
                assert_eq!(&rows[2047..], &[2047, 2052])
            }
        }
        keys[512][0] = 1.;
        let rows = select(&q, &keys, 2053).unwrap();
        assert_eq!(&rows[2043..], &[2043, 2048, 2049, 2050, 2051, 2052]);
    }
}
