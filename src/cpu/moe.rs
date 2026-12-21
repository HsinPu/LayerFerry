use super::{project, silu, softmax};

pub(crate) fn route(mut logits: [f32; 32]) -> crate::Result<([usize; 8], [f32; 8])> {
    if let Some(slot) = logits.iter().position(|x| !x.is_finite()) {
        return Err(crate::Error::nonfinite(format!("router slot {slot}")));
    }
    softmax(&mut logits);
    let mut order: [usize; 32] = std::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let ids = std::array::from_fn(|i| order[i]);
    let weights = ids.map(|id| logits[id]);
    let sum = weights.iter().sum::<f32>();
    Ok((ids, weights.map(|x| x / sum)))
}

pub(crate) fn expert(gate: &[f32], up: &[f32], down: &[f32], x: &[f32; 8]) -> [f32; 8] {
    let mut activation = project::<128>(gate, x);
    for (a, u) in activation.iter_mut().zip(project::<128>(up, x)) {
        *a = silu(*a) * u
    }
    project(down, &activation)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonfinite_router_never_reaches_top_k() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut l = [0.; 32];
            l[23] = bad;
            let e = route(l).unwrap_err();
            assert_eq!(
                (e.category, e.code, e.inner()),
                ("NUMERIC", "NONFINITE", Some(8))
            );
            assert!(e.reason.contains("23"));
        }
    }
    #[test]
    fn ties_and_renormalization() {
        let (ids, p) = route([0.; 32]).unwrap();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(p, [0.125; 8]);
        let mut l = [0.; 32];
        l[31] = 1.;
        let (ids, p) = route(l).unwrap();
        assert_eq!(ids, [31, 0, 1, 2, 3, 4, 5, 6]);
        assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-6);
    }
}
