//! Finite QSA trace protocol; device history never restored by the host.
use super::{Arena, Context, IMAGE, Module, Result, Value, check, cu, json, ptr};
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, c_void},
    io::{self, Read, Write},
};
const POINTS: [u32; 22] = [
    1, 3, 4, 5, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055,
    2056, 4096, 4224,
];
const MAX: u32 = 4224;
const CACHE: usize = 4224 * 416 * 4;
const FRAME: usize = 40539 * 4;
const WEIGHTS: usize = 128512;
const PINS: [(u32, &str); 2] = [
    (
        3,
        "0f32302b1a3db5ba047f03d56ec572c8349661e5e80e92812747138cc57cba4b",
    ),
    (
        7,
        "199b104858665fe7a044f8cc46fb6098e3be0658657e1bdc2b639cd8165d70eb",
    ),
];
fn header(bytes: &[u8]) -> Result<(u32, u32)> {
    if bytes.len() != WEIGHTS + 8 {
        return Err("QSA input length".into());
    }
    let words = bytes[..8].as_chunks::<4>().0;
    let layer = u32::from_le_bytes(words[0]);
    let chunk = u32::from_le_bytes(words[1]);
    if !matches!(chunk, 17 | 512)
        || !PINS.contains(&(layer, format!("{:x}", Sha256::digest(&bytes[8..])).as_str()))
    {
        return Err("QSA input identity".into());
    }
    Ok((layer, chunk))
}
fn finite(data: &[u8]) -> Result<()> {
    if data
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&b| !f32::from_le_bytes(b).is_finite())
    {
        return Err("nonfinite QSA data".into());
    }
    Ok(())
}
fn controls(mode: u32, data: &[u8]) -> Result<()> {
    let row = |i: usize| f32::from_le_bytes(data.as_chunks::<4>().0[512 + 1056 + i]);
    let good = match mode {
        1 => (0..2048).all(|i| row(i) == i as f32),
        2 => {
            (0..2044).all(|i| row(i) == i as f32) && (2044..2048).all(|i| row(i) == (i + 4) as f32)
        }
        3 => row(0) == -1. && finite(data).is_err(),
        _ => false,
    };
    if !good {
        return Err(format!("QSA selector control {mode}"));
    }
    Ok(())
}
pub(in crate::cuda) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut input = Vec::new();
    io::stdin()
        .lock()
        .take((WEIGHTS + 9) as u64)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    let (layer, chunk) = header(&input)?;
    let module = Module::load()?;
    let arena = Arena::new(ctx, free, 8 << 20)?;
    let mut weights = arena.take(WEIGHTS)?;
    weights.upload(&input[8..])?;
    let mut state = arena.take(CACHE)?;
    let mut cache = vec![0xff; CACHE];
    state.upload(&cache)?;
    let mut output = arena.take(FRAME)?;
    let mut data = vec![0; FRAME];
    let addresses = (weights.address(), state.address(), output.address());
    // All launch sites below are internal. Same ABI for every kernel: three
    // live non-overlapping device buffers followed by two bounded u32 values.
    let run =
        |symbol: &CStr, blocks: u32, threads: u32, mut start: u32, mut end: u32| -> Result<()> {
            if blocks == 0 || end > MAX || end == 0 {
                return Err("QSA launch bounds".into());
            }
            let (mut a, mut b, mut c) = addresses;
            let mut func = ptr::null_mut();
            let mut args = [
                ptr::from_mut(&mut a).cast::<c_void>(),
                ptr::from_mut(&mut b).cast(),
                ptr::from_mut(&mut c).cast(),
                ptr::from_mut(&mut start).cast(),
                ptr::from_mut(&mut end).cast(),
            ];
            // SAFETY: private context, fixed cubin, parameter storage lives through launch.
            unsafe {
                check(cu::cuModuleGetFunction(
                    &mut func,
                    module.0,
                    symbol.as_ptr(),
                ))?;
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
    let mut cursor = 0u32;
    let mut trace = Vec::with_capacity(POINTS.len() * FRAME);
    for n in POINTS {
        // 17-row schedule stops exactly at each requested prefix. The 512-row
        // schedule can contain future keys, which must not affect a query.
        while cursor < n {
            let end = (cursor + chunk).min(if chunk == 17 { n } else { MAX });
            run(c"lf_append", end - cursor, 128, cursor, end)?;
            let groups = end / 4 - cursor / 4;
            if groups > 0 {
                run(c"lf_group", groups, 128, cursor, end)?;
            }
            cursor = end;
        }
        data.fill(0);
        output.upload(&data)?;
        run(c"lf_select", 1, 256, 0, n)?;
        run(c"lf_attend", 16, 256, 0, n)?;
        run(c"lf_output", 1, 8, 0, n)?;
        output.download(&mut data)?;
        finite(&data)?;
        trace.extend_from_slice(&data);
    }
    for mode in 1..=3 {
        run(c"lf_select", 1, 256, mode, 2052)?;
        output.download(&mut data)?;
        controls(mode, &data)?;
    }
    state.download(&mut cache)?;
    finite(&cache)?;
    arena.release()?;
    module.close()?;
    let mut hash = Sha256::new();
    hash.update(&trace);
    hash.update(&cache);
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(&trace)
        .and_then(|_| stdout.write_all(&cache))
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"layer":layer,"chunk":chunk,"points":POINTS,"controls":3,"trace":format!("{:x}",hash.finalize()),"cubin":format!("{:x}",Sha256::digest(IMAGE))}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_is_rejected() {
        assert!(header(&[]).is_err());
        assert!(header(&vec![0; WEIGHTS + 8]).is_err());
    }
    #[test]
    fn corrupt_controls_fail() {
        for mode in 1..=3 {
            assert!(controls(mode, &vec![0; FRAME]).is_err());
        }
    }
}
