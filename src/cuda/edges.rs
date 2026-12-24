//! Fixed upstream operands, not a graph runner. No user-selected device addresses.
use super::{Arena, Context, IMAGE, Module, Result, Value, check, cu, json, ptr};
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, c_void},
    io::{self, Read, Write},
};
const SIZE: usize = 8024928;
const PIN: &str = "f8ca7b253e1b8c699bad4724905490844691c42bfab7b54a369cfb0e464a2d84";
const VOCAB: usize = 248320;
const TRACE: usize = 14944 * 4;
fn validate(input: &[u8]) -> Result<u32> {
    if input.len() != SIZE + 1
        || !matches!(input[0], 1 | 10)
        || format!("{:x}", Sha256::digest(&input[1..])) != PIN
    {
        return Err("edge input identity".into());
    }
    Ok(input[0].into())
}
fn finite(data: &[u8]) -> Result<()> {
    let (words, extra) = data.as_chunks::<4>();
    if !extra.is_empty()
        || words.is_empty()
        || words.iter().any(|&w| !f32::from_le_bytes(w).is_finite())
    {
        return Err("invalid edge output".into());
    }
    Ok(())
}
fn greedy(data: &[u8]) -> Result<u32> {
    if data.len() != (VOCAB + 1) * 4 {
        return Err("partial vocabulary".into());
    }
    finite(data)?;
    let mut best = 0;
    let mut peak = f32::NEG_INFINITY;
    for (id, &word) in data.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(word);
        if id == VOCAB {
            if v != best as f32 {
                return Err("GPU argmax mismatch".into());
            }
        } else if v > peak {
            best = id;
            peak = v;
        }
    }
    Ok(best as u32)
}
pub(in crate::cuda) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut input = Vec::new();
    io::stdin()
        .lock()
        .take((SIZE + 2) as u64)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    let chunk = validate(&input)?;
    let module = Module::load()?;
    let arena = Arena::new(ctx, free, 10 << 20)?;
    let mut params = arena.take(SIZE)?;
    params.upload(&input[1..])?;
    let mut data = vec![0xff; TRACE];
    let mut out = arena.take(TRACE)?;
    out.upload(&data)?;
    let mut scores = vec![0xff; (VOCAB + 1) * 4];
    let mut scratch = arena.take(scores.len())?;
    let addresses = (params.address(), out.address(), scratch.address());
    let run =
        |sym: &CStr, blocks: u32, threads: u32, mut start: u32, mut count: u32| -> Result<()> {
            let (mut a, mut b, mut c) = addresses;
            let mut func = ptr::null_mut();
            let mut args = [
                ptr::from_mut(&mut a).cast::<c_void>(),
                ptr::from_mut(&mut b).cast(),
                ptr::from_mut(&mut c).cast(),
                ptr::from_mut(&mut start).cast(),
                ptr::from_mut(&mut count).cast(),
            ];
            // SAFETY: only the four fixed entry points below are used. Pinned packet
            // supplies validated token IDs, offset partitions and tensor dimensions.
            // Device buffers remain live through synchronization, never aliasing.
            unsafe {
                check(cu::cuModuleGetFunction(&mut func, module.0, sym.as_ptr()))?;
                check(cu::cuLaunchKernel(
                    func,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ))?;
                check(cu::cuCtxSynchronize())
            }
        };
    run(c"lf_edges", 1, 256, 0, 0)?;
    for start in (0..10).step_by(chunk as usize) {
        run(c"lf_ple", 1, 2, start, chunk)?;
    }
    out.download(&mut data)?;
    finite(&data)?;
    let mut argmax = Vec::new();
    for row in 0..9 {
        scores.fill(0xff);
        scratch.upload(&scores)?;
        run(c"lf_head", (VOCAB as u32).div_ceil(256), 256, row, 0)?;
        run(c"lf_greedy", 1, 256, 0, 0)?;
        scratch.download(&mut scores)?;
        argmax.push(greedy(&scores)?);
        data.extend_from_slice(&scores[..VOCAB * 4]);
    }
    arena.release()?;
    module.close()?;
    io::stdout()
        .lock()
        .write_all(&data)
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"chunk":chunk,"argmax":argmax,"trace":format!("{:x}",Sha256::digest(&data)),"cubin":format!("{:x}",Sha256::digest(IMAGE))}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_input() {
        assert!(validate(&[]).is_err());
        assert!(validate(&[1]).is_err());
    }
    #[test]
    fn tie_prefers_first_and_rejects_nan() {
        let mut data = vec![0; 4 * (VOCAB + 1)];
        assert_eq!(greedy(&data).unwrap(), 0);
        data[VOCAB * 4..].copy_from_slice(&1f32.to_le_bytes());
        assert!(greedy(&data).is_err());
        data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(finite(&data).is_err());
        assert!(greedy(&data[4..]).is_err());
    }
}
