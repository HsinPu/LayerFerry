use super::dot;
use crate::{Error, Result};

pub(crate) fn decay(a: f32, bias: f32, neg_exp: f32) -> Result<f32> {
    let x = a + bias;
    if !x.is_finite() || !neg_exp.is_finite() {
        return Err(Error::nonfinite("invalid GDN decay input"));
    }
    if neg_exp >= 0. {
        return Err(Error::compute("invalid GDN decay rate"));
    }
    let softplus = if x > 20. { x } else { x.exp().ln_1p() };
    // Saturation to zero is a valid FP32 decay, not a missing state.
    let d = (softplus * neg_exp).exp();
    if !(0.0..=1.0).contains(&d) {
        return Err(Error::nonfinite("invalid GDN decay"));
    }
    Ok(d)
}
pub(crate) fn l2(x: &[f32]) -> Result<[f32; 32]> {
    // Finite inputs can overflow their sum of squares. Its reciprocal
    // would otherwise become zero and hide the error in a finite output.
    let energy = dot(x, x);
    if !energy.is_finite() {
        return Err(Error::nonfinite("invalid GDN Q/K norm"));
    }
    let inv = (energy + 1e-6).sqrt().recip();
    Ok(std::array::from_fn(|i| x[i] * inv))
}
pub(crate) struct Update {
    pub y: [f32; 32],
    #[cfg(any(test, feature = "cuda"))]
    pub read: [f32; 32],
    #[cfg(any(test, feature = "cuda"))]
    pub delta: [f32; 32],
}

/// One V head, with normalized/scaled Q and normalized K. K rows, V columns.
pub(crate) fn recurrent(
    memory: &mut [f32; 1024],
    q: [f32; 32],
    k: [f32; 32],
    v: [f32; 32],
    decay: f32,
    beta: f32,
) -> Update {
    let mut read = [0.; 32];
    for (row, &key) in memory.as_chunks_mut::<32>().0.iter_mut().zip(&k) {
        for (w, s) in row.iter_mut().zip(&mut read) {
            *w *= decay;
            *s += *w * key
        }
    }
    let delta: [f32; 32] = std::array::from_fn(|i| (v[i] - read[i]) * beta);
    let mut out = [0.; 32];
    for ((row, &key), &query) in memory.as_chunks_mut::<32>().0.iter_mut().zip(&k).zip(&q) {
        for ((w, d), y) in row.iter_mut().zip(delta).zip(&mut out) {
            *w += key * d;
            *y += *w * query;
        }
    }
    Update {
        y: out,
        #[cfg(any(test, feature = "cuda"))]
        read,
        #[cfg(any(test, feature = "cuda"))]
        delta,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decay_before_update() {
        assert_eq!(decay(0., 0., -1.).unwrap(), 0.5);
        let mut mem = [0.; 1024];
        mem[0] = 2.;
        let mut axis = [0.; 32];
        axis[0] = 1.;
        let q = l2(&axis).unwrap().map(|x| x / 32f32.sqrt());
        let y = recurrent(&mut mem, q, l2(&axis).unwrap(), [3.; 32], 0.5, 0.5).y;
        assert!((mem[0] - 2.).abs() < 0.00001);
        assert!((y[1] - 1.5 / 32f32.sqrt()).abs() < 0.00001);
        assert_eq!(mem[32], 0.);
    }
}
