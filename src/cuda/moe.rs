//! Fixed Tiny MoE inputs; no caller-selected addresses, shapes or CUDA code.
use super::{Arena, Context, IMAGE, Module, Result, Value, check, cu, json, ptr};
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    io::{self, Read, Write},
};
const ROWS: u32 = 73;
const WEIGHTS: usize = 406560;
const SIZE: usize = WEIGHTS + ROWS as usize * 32;
const FRAME: usize = 14576;
const PINS: [(&str, &str); 8] = [
    (
        "401f15c629a60d068b648ceafe72a5d125c7d91aaf1668730cb2fd4d272a4aff",
        "1b0feb2775c802853a5854e0023f40f197a09f00632fae7800e020989adc6beb",
    ),
    (
        "eb516ef5a80917753c03be83a9048bf8b6c4fec60fafc7cdfbde268b87c738f4",
        "5b6b0563b2bd8496c50f083ef152c081938689cb45079a1d884af351fe256164",
    ),
    (
        "7951c065db6d4b7d272020f78b0210cb886ad9b263b8dfba30091ffe7256dc14",
        "8497dcd3034b23f176386c98f8f0102bc791f95ee2644a33882e4509b63c350f",
    ),
    (
        "d174f9a3128ab69a6e8a15a6533f3d49831131d21d4d278f8b0ade2e285fef76",
        "420af71e28184aa2ac71b209e9e361494d88dd3852421871a3469cd41ffd2ecb",
    ),
    (
        "3838b39dda0cf625b26cbbde3f3a02e039ffd9a52f87698ccf69bb4a5ef76e2a",
        "6c18c1c4dfb34491e9e7364b177b7d61f73339483dd319fc97a1055d8c629c24",
    ),
    (
        "78bc83dc1f315cb76278131cd107fefc2302dce4f5bff4f2951b3419597e7afc",
        "eb3ea14b56792c2712840e875be9266915183d77daf2766b7b006806c0addd04",
    ),
    (
        "4a3549f1fc046ba441b7810f7fd14f685f1f047df8f5a2eb2f946f0df49b956d",
        "07e1c4a64c51395017ca4d0142bd1e177cf76232404e21e27bc27763561c7b3c",
    ),
    (
        "b6db036c7ea9b495fedb7526de1825a6bdc1d73ea43368f3bb50ccde09620b32",
        "2b818deca5d3d2aa45ce42038b5edf2ef40c5373298fcecc9684c4200b65344b",
    ),
];
fn header(bytes: &[u8]) -> Result<(u32, u32)> {
    if bytes.len() != SIZE + 8 {
        return Err("MoE input length".into());
    }
    let words = bytes[..8].as_chunks::<4>().0;
    let layer = u32::from_le_bytes(words[0]);
    let chunk = u32::from_le_bytes(words[1]);
    let &(w, x) = PINS.get(layer as usize).ok_or("MoE input layer")?;
    let (weights, inputs) = bytes[8..].split_at(WEIGHTS);
    if !matches!(chunk, 7 | 73)
        || format!("{:x}", Sha256::digest(weights)) != w
        || format!("{:x}", Sha256::digest(inputs)) != x
    {
        return Err("MoE input identity".into());
    }
    Ok((layer, chunk))
}
fn control(mode: u32, data: &[u8]) -> Result<()> {
    let f = |i: usize| f32::from_le_bytes(data.as_chunks::<4>().0[i]);
    let ids: [f32; 8] = std::array::from_fn(|i| f(64 + i));
    let ok = match mode {
        1 => {
            ids == [18., 13., 9., 21., 5., 15., 6., 14.] && f(72) == 12. && f(32 + 14) > f(32 + 12)
        }
        2 => ids == [15., 10., 6., 25., 28., 30., 11., 5.] && f(82 + 6) > f(82 + 7),
        3 => f(0).is_nan() && f(64) == -1.,
        _ => false,
    };
    if !ok {
        return Err(format!("MoE control {mode}: {ids:?} next {}", f(72)));
    }
    Ok(())
}
pub(in crate::cuda) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut input = Vec::new();
    io::stdin()
        .lock()
        .take((SIZE + 9) as u64)
        .read_to_end(&mut input)
        .map_err(|e| e.to_string())?;
    let (layer, chunk) = header(&input)?;
    let module = Module::load()?;
    let arena = Arena::new(ctx, free, 2 << 20)?;
    let mut params = arena.take(SIZE)?;
    params.upload(&input[8..])?;
    let mut data = vec![0xff; FRAME * ROWS as usize];
    let mut out = arena.take(data.len())?;
    let mut kernel = ptr::null_mut();
    // SAFETY: symbol belongs to the embedded module retained through all launches.
    unsafe {
        check(cu::cuModuleGetFunction(
            &mut kernel,
            module.0,
            c"lf_moe".as_ptr(),
        ))?;
    }
    let addresses = (params.address(), out.address());
    let run = |mut start: u32, count: u32, mut mode: u32| -> Result<()> {
        if count == 0 || start >= ROWS || count > ROWS - start || mode > 3 {
            return Err("MoE bounds".into());
        }
        let (mut a, mut b) = addresses;
        let mut args = [
            ptr::from_mut(&mut a).cast::<c_void>(),
            ptr::from_mut(&mut b).cast(),
            ptr::from_mut(&mut start).cast(),
            ptr::from_mut(&mut mode).cast(),
        ];
        // SAFETY: fixed ABI, one block per bounded row, nonoverlapping allocations,
        // private context and synchronous completion before any host read or free.
        unsafe {
            check(cu::cuLaunchKernel(
                kernel,
                count,
                1,
                1,
                256,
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
    for mode in 1..=3 {
        data.fill(0xff);
        out.upload(&data)?;
        run(0, 1, mode)?;
        out.download(&mut data)?;
        control(mode, &data)?;
    }
    data.fill(0xff);
    out.upload(&data)?;
    for start in (0..ROWS).step_by(chunk as usize) {
        run(start, chunk.min(ROWS - start), 0)?;
    }
    out.download(&mut data)?;
    if data
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&x| !f32::from_le_bytes(x).is_finite())
    {
        return Err("nonfinite MoE trace".into());
    }
    arena.release()?;
    module.close()?;
    io::stdout()
        .lock()
        .write_all(&data)
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"layer":layer,"rows":ROWS,"chunk":chunk,"controls":3,"trace":format!("{:x}",Sha256::digest(&data)),"cubin":format!("{:x}",Sha256::digest(IMAGE))}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_short_or_wrong_layer() {
        assert!(header(&[]).is_err());
        assert!(header(&vec![0xff; SIZE + 8]).is_err());
    }
    #[test]
    fn stale_control_fails() {
        for i in 1..=3 {
            assert!(control(i, &[0; FRAME]).is_err());
        }
    }
}
