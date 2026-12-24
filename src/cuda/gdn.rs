//! Y07 diagnostic stream. Never accept arbitrary tensor layouts or device code.
use super::{Arena, Context, IMAGE, Module, Result, Value, check, cu, json, ptr};
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    io::{self, Read, Write},
};
const WEIGHTS: usize = 10416 * 4;
const FRAME: usize = 13376 * 4;
const CARRY: usize = 9728 * 4;
const PINS: [(u32, &str); 6] = [
    (
        0,
        "bb2e4db439e159ff4d1e538317c504b250b29c28ed3c609e9ae5da12bb264c3b",
    ),
    (
        1,
        "9851f459120b106126242bd2f7010d02dc5cdb0e0e5174da867617d8844fc465",
    ),
    (
        2,
        "7abeb8bdee496b4f510a3fc347b8d6fca2964ed27780fd58c7a0002d71bc3339",
    ),
    (
        4,
        "45fc868c291f62962848972bd66364fd60c5dcebcaad06ec79c6465bb3526782",
    ),
    (
        5,
        "070c19018b25496ef26ac8a01df1aa58a120dd22325067b38f83f2d9969ad443",
    ),
    (
        6,
        "eb5384da9162b0d2fea434de30084b4c273bb0370278fc8f5d079469c8eefbf9",
    ),
];
fn header(data: &[u8]) -> Result<(u32, u32, u32)> {
    if data.len() != 12 + WEIGHTS {
        return Err("GDN input length".into());
    }
    let words = data[..12].as_chunks::<4>().0;
    let layer = u32::from_le_bytes(words[0]);
    let n = u32::from_le_bytes(words[1]);
    let chunk = u32::from_le_bytes(words[2]);
    if n != if layer == 0 { 4224 } else { 39 } || !matches!(chunk, 17 | 128) {
        return Err("GDN input schedule".into());
    }
    let digest = format!("{:x}", Sha256::digest(&data[12..]));
    if !PINS.contains(&(layer, digest.as_str())) {
        return Err("GDN input weights".into());
    }
    Ok((layer, n, chunk))
}
fn check_carry(frame: &[u8], carry: &[u8]) -> Result<()> {
    if frame.len() != FRAME
        || carry.len() != CARRY
        || frame[1032 * 4..2568 * 4] != carry[..1536 * 4]
        || frame[4152 * 4..12344 * 4] != carry[1536 * 4..]
    {
        return Err("GDN device state mismatch".into());
    }
    Ok(())
}
pub(in crate::cuda) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut packet = Vec::new();
    io::stdin()
        .lock()
        .take((WEIGHTS + 13) as u64)
        .read_to_end(&mut packet)
        .map_err(|e| e.to_string())?;
    let (layer, n, chunk) = header(&packet)?;
    let module = Module::load()?;
    let arena = Arena::new(ctx, free, 8 << 20)?;
    let mut weights = arena.take(WEIGHTS)?;
    weights.upload(&packet[12..])?;
    let mut state = arena.take(CARRY)?;
    let mut carry = vec![0; CARRY];
    state.upload(&carry)?;
    let mut buffer = vec![0xff; FRAME * chunk as usize];
    let mut trace = arena.take(buffer.len())?;
    let mut func = ptr::null_mut();
    // SAFETY: embedded module stays alive through all launches, fixed C symbol.
    unsafe {
        check(cu::cuModuleGetFunction(
            &mut func,
            module.0,
            c"lf_gdn".as_ptr(),
        ))?;
    }
    let mut digest = Sha256::new();
    let mut launches = 0;
    let mut output = io::stdout().lock();
    for mut start in (0..n).step_by(chunk as usize) {
        buffer.fill(0xff);
        trace.upload(&buffer)?;
        let mut count = chunk.min(n - start);
        let (mut a, mut b, mut c) = (weights.address(), state.address(), trace.address());
        let mut args = [
            ptr::from_mut(&mut a).cast::<c_void>(),
            ptr::from_mut(&mut b).cast(),
            ptr::from_mut(&mut c).cast(),
            ptr::from_mut(&mut start).cast(),
            ptr::from_mut(&mut count).cast(),
        ];
        // SAFETY: one 256-thread block. The pinned schedule bounds count by trace
        // capacity. Only the device updates carry, including across launch boundaries.
        unsafe {
            check(cu::cuLaunchKernel(
                func,
                1,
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
            check(cu::cuCtxSynchronize())?;
        }
        launches += 1;
        trace.download(&mut buffer)?;
        state.download(&mut carry)?;
        let (valid, unused) = buffer.split_at(count as usize * FRAME);
        if unused.iter().any(|&v| v != 0xff)
            || valid
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&v| !f32::from_le_bytes(v).is_finite())
        {
            return Err(format!("invalid GDN trace at chunk {start}"));
        }
        check_carry(&valid[valid.len() - FRAME..], &carry)?;
        digest.update(valid);
        output.write_all(valid).map_err(|e| e.to_string())?;
    }
    arena.release()?;
    module.close()?;
    Ok(
        json!({"layer":layer,"rows":n,"chunk":chunk,"launches":launches,"trace":format!("{:x}",digest.finalize()),"cubin":format!("{:x}",Sha256::digest(IMAGE))}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_never_admitted() {
        assert!(header(&[]).is_err());
        assert!(header(&vec![0; WEIGHTS + 12]).is_err());
    }
    #[test]
    fn carry_checks_both_ends() {
        let frame = vec![0; FRAME];
        for i in [0, 1536 * 4 - 1, 1536 * 4, CARRY - 1] {
            let mut carry = vec![0; CARRY];
            carry[i] = 1;
            assert!(check_carry(&frame, &carry).is_err());
        }
    }
}
