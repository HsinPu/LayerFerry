use super::{dot, softmax};

/// Text has identical temporal, height and width indices. Rotate only 16 coordinates.
pub(crate) struct Rope([(f32, f32); 8]);
impl Rope {
    pub fn at(position: usize) -> Self {
        Self(std::array::from_fn(|i| {
            let inv = 10_000_000f32.powf(i as f32 / 8.).recip();
            (position as f32 * inv).sin_cos()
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

pub(crate) fn select(q: &[f32], groups: &[[f32; 128]], len: usize) -> Vec<usize> {
    let mut rows = Vec::with_capacity(len.min(2051));
    if groups.len() <= 512 {
        // Every complete group fits. Its score cannot change the causal set.
        rows.extend(0..len);
    } else {
        let mut order = groups
            .iter()
            .enumerate()
            .map(|(i, key)| {
                let score = q
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .map(|head| dot(head, key).max(0.))
                    .sum::<f32>()
                    / 128f32.sqrt();
                (i, score)
            })
            .collect::<Vec<_>>();
        order.select_nth_unstable_by(512, |(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
        order[..512].sort_unstable_by_key(|e| e.0);
        for &(i, _) in &order[..512] {
            rows.extend(i * 4..i * 4 + 4)
        }
        // Incomplete tail is causal and is not charged to the complete-group budget.
        rows.extend(groups.len() * 4..len);
    }
    rows
}
pub(crate) fn attention(
    q: &[f32],
    head: usize,
    rows: &[usize],
    keys: &[[f32; 128]],
    values: &[[f32; 128]],
) -> [f32; 64] {
    let segment = 64 * (head / 8);
    let mut scores = rows
        .iter()
        .map(|&i| dot(q, &keys[i][segment..segment + 64]) * 0.125)
        .collect::<Vec<_>>();
    softmax(&mut scores);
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
    fn changing_budget_and_partial_group() {
        let mut keys = vec![[0.; 128]; 513];
        let q = [1.; 512];
        for n in [3, 4, 5, 2048, 2051, 2052, 2053] {
            let rows = select(&q, &keys[..n / 4], n);
            assert_eq!(rows.len(), (n / 4).min(512) * 4 + n % 4);
            assert!(rows.windows(2).all(|w| w[0] < w[1]));
            assert!(rows.iter().all(|&v| v < n));
            if n == 2053 {
                assert_eq!(&rows[2047..], &[2047, 2052])
            }
        }
        keys[512][0] = 1.;
        let rows = select(&q, &keys, 2053);
        assert_eq!(&rows[2043..], &[2043, 2048, 2049, 2050, 2051, 2052]);
    }
}
