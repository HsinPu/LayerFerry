use super::{elementwise::shifted_exp, project, silu};

/// Match the CPU FP32 router's eight-lane grouping without requiring SIMD.
/// A 32-term left fold can round distinct probabilities into a false cutoff tie.
fn router_sum(values: &[f32; 32]) -> f32 {
    let mut lanes = [0.0; 8];
    for group in values.as_chunks::<8>().0 {
        for (lane, value) in lanes.iter_mut().zip(group) {
            *lane += value;
        }
    }
    for half in [4, 2, 1] {
        for i in 0..half {
            lanes[i] += lanes[i + half];
        }
    }
    lanes[0]
}

pub(crate) fn probabilities(mut logits: [f32; 32]) -> crate::Result<[f32; 32]> {
    if let Some(slot) = logits.iter().position(|x| !x.is_finite()) {
        return Err(crate::Error::nonfinite(format!("router slot {slot}")));
    }
    // Y01: one FP32 reciprocal shared by all expert probabilities. Per-slot
    // division can round adjacent values into a tie before ordering.
    shifted_exp(&mut logits);
    let inv = router_sum(&logits).recip();
    for p in &mut logits {
        *p *= inv;
    }
    Ok(logits)
}
pub(crate) fn rank(logits: &[f32; 32]) -> [usize; 32] {
    let mut order: [usize; 32] = std::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order
}
pub(crate) fn selected(logits: [f32; 32]) -> crate::Result<([usize; 8], [f32; 8])> {
    let logits = probabilities(logits)?;
    let order = rank(&logits);
    let ids = std::array::from_fn(|i| order[i]);
    Ok((ids, ids.map(|id| logits[id])))
}

/// Normalize once, across all eight selected slots, before any owner split.
pub(crate) fn normalize(mass: [f32; 8]) -> crate::Result<[f32; 8]> {
    let sum = mass.iter().sum::<f32>();
    if !sum.is_finite() || sum <= 0. || mass.iter().any(|&m| m < 0.) {
        return Err(crate::Error::compute("invalid selected expert mass"));
    }
    Ok(mass.map(|x| x / sum))
}

pub(crate) fn route(logits: [f32; 32]) -> crate::Result<([usize; 8], [f32; 8])> {
    let (ids, mass) = selected(logits)?;
    Ok((ids, normalize(mass)?))
}

pub(crate) fn finite<const N: usize>(v: [f32; N], stage: &str) -> crate::Result<[f32; N]> {
    if let Some(i) = v.iter().position(|s| !s.is_finite()) {
        return Err(crate::Error::nonfinite(format!("{stage} channel {i}")));
    }
    Ok(v)
}
pub(crate) fn product(gate: [f32; 128], up: [f32; 128]) -> crate::Result<[f32; 128]> {
    finite(
        std::array::from_fn(|i| silu(gate[i]) * up[i]),
        "SiLU product",
    )
}
pub(crate) fn expert(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    x: &[f32; 8],
) -> crate::Result<[f32; 8]> {
    let g = finite(project(gate, x), "gate")?;
    let u = finite(project(up, x), "up")?;
    finite(project(down, &product(g, u)?), "down")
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
    // Independent CPU B: FP32, C=512, fifth chunk, position 2187, layer 2.
    // The 8th and 9th probabilities differ by one FP32 step (1023542959 vs 1023542958).
    #[test]
    fn route_preserves_top_eight_boundary() {
        let logits = [
            1001616804, 976760814, 3180102719, 1008666112, 1005245320, 1019095795, 1017465063,
            3148293577, 1016896354, 1021450850, 3165890316, 3159773130, 1017129987, 1025483305,
            1017130026, 1018445839, 1007847675, 1012312784, 1029995106, 3140500564, 1010621019,
            1020947813, 3171254221, 1009102651, 3142719300, 3172074153, 987071436, 1003512842,
            3157543263, 3166161853, 3144187664, 3159798205,
        ]
        .map(f32::from_bits);
        let (ids, _) = selected(logits).unwrap();
        assert_eq!(ids, [18, 13, 9, 21, 5, 15, 6, 14]);
    }
    // Independent Y11 CPU B, greedy M=4,151, zero-based layer 1. Captured
    // gate input projected by the reference FP32 linear op, not engine output.
    #[test]
    fn route_preserves_adjacent_probabilities() {
        let logits = [
            3169973004, 3161283946, 3172007654, 3155462652, 3170158945, 1002143590, 1024157634,
            3170891383, 3177654918, 3164265832, 1028377321, 1002143699, 969337344, 3141534671,
            3157508300, 1028681785, 3162510354, 3175541052, 3158796296, 3166454998, 3161321778,
            3171928373, 3173791456, 3168247562, 3135704536, 1024036019, 3172338364, 3158653433,
            1017746073, 3179752990, 1009728984, 3173296626,
        ]
        .map(f32::from_bits);
        let (ids, p) = route(logits).unwrap();
        assert_eq!(ids, [15, 10, 6, 25, 28, 30, 11, 5]);
        assert!(p[6] > p[7]);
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
