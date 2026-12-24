//! Diagnostic, not an allocation guarantee. Do not trust a single WDDM counter.
use super::{Context, Result, Value, check, cu, json, memory::Arena, uuid};
use libloading::os::windows::Library;
use serde::Serialize;
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
    time::Instant,
};
pub(super) const RESERVE: usize = 256 << 20;
const PROBE: usize = 16 << 20;
#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}
type Handle = *mut c_void;
type Lifecycle = unsafe extern "C" fn() -> i32;
type ByPci = unsafe extern "C" fn(*const c_char, *mut Handle) -> i32;
type GetUuid = unsafe extern "C" fn(Handle, *mut c_char, u32) -> i32;
type Info = unsafe extern "C" fn(Handle, *mut Memory) -> i32;
fn ok(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("NVML status {code}"))
    }
}
fn bound(df: usize, dt: usize, nf: usize, nt: usize) -> Result<usize> {
    if dt == 0 || nt == 0 || df > dt || nf > nt {
        return Err("invalid memory sample".into());
    }
    Ok(df.min(nf))
}
fn usable(free: usize) -> usize {
    free.saturating_sub(RESERVE)
}
#[derive(Serialize)]
pub(super) struct Sample {
    pub(super) id: String,
    pci: String,
    pub(super) driver_free: usize,
    driver_total: usize,
    nvml_free: usize,
    nvml_total: usize,
    pub(super) ceiling: usize,
    usable: usize,
    window_us: u128,
}
pub(super) fn sample(_ctx: &Context) -> Result<Sample> {
    let mut raw = 0;
    let mut uid = cu::CUuuid { bytes: [0; 16] };
    let mut bus = [0i8; 32];
    // SAFETY: current private context, fixed writable buffers and exact C ABI.
    unsafe {
        check(cu::cuCtxSynchronize())?;
        check(cu::cuCtxGetDevice(&mut raw))?;
        check(cu::cuDeviceGetUuid_v2(&mut uid, raw))?;
        check(cu::cuDeviceGetPCIBusId(bus.as_mut_ptr(), 32, raw))?;
    }
    let id = uuid(uid.bytes);
    let pci = CStr::from_bytes_until_nul(&bus.map(|x| x as u8))
        .map_err(|_| "PCI address")?
        .to_str()
        .map_err(|_| "PCI encoding")?
        .to_owned();
    if pci.is_empty() {
        return Err("empty PCI address".into());
    }
    // SAFETY: System32 only. Resolve all functions before init, keep module alive
    // through shutdown, use the v1 memory ABI (not the versioned v2 struct).
    unsafe {
        let lib = Library::load_with_flags("nvml.dll", 0x800).map_err(|e| e.to_string())?;
        let init = lib
            .get::<Lifecycle>(b"nvmlInit_v2\0")
            .map_err(|e| e.to_string())?;
        let end = lib
            .get::<Lifecycle>(b"nvmlShutdown\0")
            .map_err(|e| e.to_string())?;
        let find = lib
            .get::<ByPci>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
            .map_err(|e| e.to_string())?;
        let uuid_of = lib
            .get::<GetUuid>(b"nvmlDeviceGetUUID\0")
            .map_err(|e| e.to_string())?;
        let info = lib
            .get::<Info>(b"nvmlDeviceGetMemoryInfo\0")
            .map_err(|e| e.to_string())?;
        ok(init())?;
        let result = (|| -> Result<Sample> {
            let mut device = ptr::null_mut();
            let mut name = [0i8; 96];
            ok(find(bus.as_ptr(), &mut device))?;
            if device.is_null() {
                return Err("missing PCI device".into());
            }
            ok(uuid_of(device, name.as_mut_ptr(), 96))?;
            if CStr::from_bytes_until_nul(&name.map(|x| x as u8))
                .map_err(|_| "invalid NVML UUID")?
                .to_bytes()
                != id.as_bytes()
            {
                return Err("GPU identity mismatch".into());
            }
            let (mut df, mut dt) = (0, 0);
            let mut mem = Memory::default();
            let start = Instant::now();
            check(cu::cuMemGetInfo_v2(&mut df, &mut dt))?;
            ok(info(device, &mut mem))?;
            let window_us = start.elapsed().as_micros();
            let nf = usize::try_from(mem.free).map_err(|_| "free overflow")?;
            let nt = usize::try_from(mem.total).map_err(|_| "total overflow")?;
            let ceiling = bound(df, dt, nf, nt)?;
            Ok(Sample {
                id,
                pci,
                driver_free: df,
                driver_total: dt,
                nvml_free: nf,
                nvml_total: nt,
                ceiling,
                usable: usable(ceiling),
                window_us,
            })
        })();
        ok(end())?;
        result
    }
}
pub(super) fn probe(ctx: &Context, before: Sample) -> Result<Value> {
    let arena = Arena::new(ctx, before.ceiling, PROBE)?;
    let mut block = arena.take(PROBE)?;
    block.upload(&vec![0x5a; PROBE])?;
    let held = sample(ctx)?;
    let mut bytes = vec![0; PROBE];
    block.download(&mut bytes)?;
    if bytes.iter().any(|x| *x != 0x5a) {
        return Err("probe bytes".into());
    }
    arena.release()?;
    let after = sample(ctx)?;
    Ok(json!({"reserve":RESERVE,"probe_bytes":PROBE,"before":before,"held":held,"after":after}))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smaller_source_wins() {
        assert_eq!(bound(700, 1000, 300, 1000).unwrap(), 300);
        assert_eq!(bound(200, 1000, 800, 1000).unwrap(), 200);
        assert_eq!(bound(200, 1000, 0, 1000).unwrap(), 0);
        assert!(bound(1001, 1000, 300, 1000).is_err());
        assert!(bound(200, 1000, 1001, 1000).is_err());
        assert!(bound(0, 0, 0, 1000).is_err());
    }
    #[test]
    fn reserve_floor() {
        assert_eq!(usable(RESERVE + 17), 17);
        assert_eq!(usable(RESERVE + 16), 16);
        assert_eq!(usable(RESERVE - 1), 0);
        assert_eq!(usable(0), 0);
    }
}
