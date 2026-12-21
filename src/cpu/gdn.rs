use super::{dot, sigmoid};
pub(crate) fn decay(a: f32, bias: f32, neg_exp: f32) -> f32 {
    let x = a + bias;
    let softplus = if x > 20. { x } else { x.exp().ln_1p() };
    (softplus * neg_exp).exp()
}
fn l2(x: &[f32]) -> [f32; 32] {
    let inv = (dot(x, x) + 1e-6).sqrt().recip();
    std::array::from_fn(|i| x[i] * inv)
}
/// One V head owns its 32 x 32 state. Q/K are shared by adjacent V heads.
pub(crate) fn recurrent(
    memory: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta_logit: f32,
) -> [f32; 32] {
    let q = l2(q).map(|x| x / 32f32.sqrt());
    let k = l2(k);
    let mut read = [0.; 32];
    for (row, &key) in memory.as_chunks_mut::<32>().0.iter_mut().zip(&k) {
        for (w, s) in row.iter_mut().zip(&mut read) {
            *w *= decay;
            *s += *w * key
        }
    }
    let beta = sigmoid(beta_logit);
    let delta: [f32; 32] = std::array::from_fn(|i| (v[i] - read[i]) * beta);
    let mut out = [0.; 32];
    for ((row, &key), &query) in memory.as_chunks_mut::<32>().0.iter_mut().zip(&k).zip(&q) {
        for ((w, d), y) in row.iter_mut().zip(delta).zip(&mut out) {
            *w += key * d;
            *y += *w * query;
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decay_before_update() {
        assert_eq!(decay(0., 0., -1.), 0.5);
        let mut mem = [0.; 1024];
        mem[0] = 2.;
        let mut axis = [0.; 32];
        axis[0] = 1.;
        let y = recurrent(&mut mem, &axis, &axis, &[3.; 32], 0.5, 0.);
        assert!((mem[0] - 2.).abs() < 0.00001);
        assert!((y[1] - 1.5 / 32f32.sqrt()).abs() < 0.00001);
        assert_eq!(mem[32], 0.);
    }
}
