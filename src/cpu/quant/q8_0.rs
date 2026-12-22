//! Y11 CPU reference for the controlled Tiny variant, not a generic GGUF reader.
use crate::{Error, Result};

// Only positive, finite, nonzero scales are converted. Binary16 rounds to
// nearest-even; Q8 signed code rounding below is deliberately different.
fn scale_bits(d: f32) -> Result<u16> {
    if !(d > 0. && d < 65520.) {
        return Err(Error::compute(format!("invalid Q8 scale {d}")));
    }
    let bits = if d < 1. / 16384. {
        (d * 16777216.).round_ties_even() as u16
    } else {
        let x = d.to_bits() - 0x38000000;
        ((x + 0xfff + ((x >> 13) & 1)) >> 13) as u16
    };
    if bits == 0 {
        return Err(Error::compute(format!("FP16 scale underflow {d}")));
    }
    Ok(bits)
}

pub(crate) fn pack(x: &[f32]) -> Result<[u8; 34]> {
    if x.len() != 32 {
        return Err(Error::compute("Q8_0 requires exactly 32 values"));
    }
    let mut peak = 0f32;
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::nonfinite(format!("input {i}: {v}")));
        }
        peak = peak.max(v.abs());
    }
    let mut block = [0; 34];
    if peak == 0. {
        return Ok(block);
    }
    let d = peak / 127.;
    let inv = d.recip();
    if !inv.is_finite() {
        return Err(Error::nonfinite(format!("reciprocal of {d}")));
    }
    for (i, (&v, q)) in x.iter().zip(&mut block[2..]).enumerate() {
        let code = (v * inv).round();
        if !(-127.0..=127.0).contains(&code) {
            return Err(Error::compute(format!("code {i}: {code}")));
        }
        *q = code as i8 as u8;
    }
    block[..2].copy_from_slice(&scale_bits(d)?.to_le_bytes());
    Ok(block)
}

pub(crate) fn decode(block: &[u8]) -> Result<[f32; 32]> {
    if block.len() != 34 {
        return Err(Error::compute("Q8_0 requires exactly 34 bytes"));
    }
    let bits = u16::from_le_bytes([block[0], block[1]]);
    if bits >= 0x7c00
        || (bits == 0 && block[2..].iter().any(|&q| q != 0))
        || block[2..].contains(&128)
    {
        return Err(Error::compute("invalid Tiny Q8_0 block"));
    }
    let scale = if bits < 1024 {
        f32::from(bits) / 16777216.
    } else {
        f32::from_bits((u32::from(bits) << 13) + 0x38000000)
    };
    Ok(std::array::from_fn(|i| {
        f32::from(block[2 + i] as i8) * scale
    }))
}

/// Source values have already been losslessly expanded from the verified BF16 file.
pub(crate) fn convert(layer: usize, down: &[f32]) -> Result<Vec<u8>> {
    use crate::model::quant::layout::{LAYER_BYTES, source};
    if layer >= 8 || down.len() != 32 * 8 * 128 {
        return Err(Error::mismatch("expected [32,8,128] routed down"));
    }
    let mut packed = Vec::with_capacity(LAYER_BYTES);
    for (i, chunk) in down.as_chunks::<32>().0.iter().enumerate() {
        let block = pack(chunk).map_err(|mut err| {
            err.reason = format!(
                "{} layer {layer} expert {} row {} block {}: {}",
                source(layer),
                i / 32,
                (i / 4) % 8,
                i % 4,
                err.reason
            );
            err
        })?;
        packed.extend_from_slice(&block);
    }
    Ok(packed)
}

/// Decode just the selected expert into row-major FP32 scratch.
pub(crate) fn expand(packed: &[u8], expert: usize) -> Result<[f32; 1024]> {
    if packed.len() != crate::model::quant::layout::LAYER_BYTES || expert >= 32 {
        return Err(Error::mismatch("invalid expert span"));
    }
    let mut scratch = [0.; 1024];
    let base = expert * 1088;
    for (target, block) in scratch
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(packed[base..base + 1088].as_chunks::<34>().0.iter())
    {
        target.copy_from_slice(&decode(block)?);
    }
    Ok(scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_0_row_and_expert_bounds() {
        let mut values = vec![0.; 32 * 8 * 128];
        values[0] = 127.;
        values[32] = -254.;
        values[1024] = 63.5;
        let bytes = convert(0, &values).unwrap();
        assert_eq!(&bytes[0..2], &0x3c00u16.to_le_bytes());
        assert_eq!(&bytes[34..36], &0x4000u16.to_le_bytes());
        assert_eq!(expand(&bytes, 0).unwrap(), values[..1024]);
        assert_eq!(expand(&bytes, 1).unwrap(), values[1024..2048]);
        assert!(expand(&bytes, 32).is_err());
        assert!(expand(&bytes[..bytes.len() - 1], 0).is_err());
        values[1024 + 128 + 64 + 3] = f32::NAN;
        assert!(
            convert(2, &values)
                .unwrap_err()
                .reason
                .contains("layer 2 expert 1 row 1 block 2: input 3")
        );
    }
    #[test]
    fn q8_0_boundaries() {
        assert_eq!(pack(&[0.; 32]).unwrap(), [0; 34]);
        let mut x = [0.; 32];
        x[..8].copy_from_slice(&[-127., 127., -0.5, 0.5, -1.5, 1.5, 0.49999997, -0.49999997]);
        let bytes = pack(&x).unwrap();
        assert_eq!(&bytes[..10], &[0, 60, 129, 127, 255, 1, 254, 2, 0, 0]);
        assert_eq!(
            &decode(&bytes).unwrap()[..8],
            &[-127., 127., -1., 1., -2., 2., 0., 0.]
        );
        for (scale, bits) in [(2f32.powi(-24), 1u16), (65504., 0x7bff)] {
            let values = [127. * scale; 32];
            let code = pack(&values).unwrap();
            assert_eq!(code[..2], bits.to_le_bytes());
            assert_eq!(decode(&code).unwrap(), values);
        }
        for bad in [
            1e-6,
            127. * 65536.,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ] {
            assert!(pack(&[bad; 32]).is_err(), "{bad}");
        }
        assert!(pack(&[1.; 31]).is_err());
        assert!(decode(&bytes[..33]).is_err());
        let mut corrupt = bytes;
        for invalid in [0u16, 0x7c00, 0x7e00, 0xbc00] {
            corrupt[..2].copy_from_slice(&invalid.to_le_bytes());
            assert!(decode(&corrupt).is_err());
        }
        corrupt = bytes;
        corrupt[2] = 128;
        assert!(decode(&corrupt).is_err());
    }
}
