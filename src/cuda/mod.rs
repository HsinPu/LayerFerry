//! CUDA lab only. This module is not compiled into the CPU library or CLI.
mod budget;
mod gemm;
mod memory;
#[cfg(feature = "cuda-ops")]
mod ops;
#[cfg(feature = "cuda-ops")]
mod workspace;
use cudarc::driver::sys as cu;
use serde_json::{Value, json};
use std::ptr;

type Result<T> = std::result::Result<T, String>;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetDefaultDllDirectories(flags: u32) -> i32;
}

fn check(status: cu::CUresult) -> Result<()> {
    if status == cu::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("driver: {status:?}"))
    }
}

fn uuid(bytes: [i8; 16]) -> String {
    let mut id = String::from("GPU-");
    for (i, x) in bytes.into_iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            id.push('-');
        }
        id.push_str(&format!("{:02x}", x as u8));
    }
    id
}

struct Device {
    id: String,
    raw: cu::CUdevice,
    name: String,
    bytes: usize,
    cc: (i32, i32),
}
fn devices() -> Result<(i32, Vec<Device>)> {
    let (mut version, mut count) = (0, 0);
    // SAFETY: process-local loader policy before any cudarc access. Only System32 is searched.
    unsafe {
        if SetDefaultDllDirectories(0x800) == 0 || !cu::is_culib_present() {
            return Err("system CUDA driver unavailable".into());
        }
        check(cu::cuInit(0))?;
        check(cu::cuDriverGetVersion(&mut version))?;
        check(cu::cuDeviceGetCount(&mut count))?;
    }
    if version < 12060 || !(1..=64).contains(&count) {
        return Err("CUDA 12.6 driver and device required".into());
    }
    let mut list = Vec::new();
    for index in 0..count {
        let mut name = [0i8; 256];
        let mut uid = cu::CUuuid { bytes: [0; 16] };
        let (mut raw, mut bytes, mut major, mut minor) = (0, 0, 0, 0);
        // SAFETY: valid ordinal and writable fixed-size buffers. No context is created here.
        unsafe {
            check(cu::cuDeviceGet(&mut raw, index))?;
            check(cu::cuDeviceGetName(name.as_mut_ptr(), 256, raw))?;
            check(cu::cuDeviceGetUuid_v2(&mut uid, raw))?;
            check(cu::cuDeviceTotalMem_v2(&mut bytes, raw))?;
            check(cu::cuDeviceComputeCapability(&mut major, &mut minor, raw))?;
        }
        let id = uuid(uid.bytes);
        if uid.bytes == [0; 16] || list.iter().any(|d: &Device| d.id == id) {
            return Err("invalid or ambiguous GPU UUID".into());
        }
        let name = String::from_utf8(
            name.into_iter()
                .take_while(|x| *x != 0)
                .map(|x| x as u8)
                .collect(),
        )
        .map_err(|_| "invalid name")?;
        list.push(Device {
            id,
            raw,
            name,
            bytes,
            cc: (major, minor),
        });
    }
    Ok((version, list))
}

struct Context(cu::CUcontext, #[cfg(feature = "cuda-graph-lab")] (i32, i32));
impl Context {
    fn open(device: &Device) -> Result<Self> {
        if device.cc != (7, 5) {
            return Err("requires sm_75".into());
        }
        let mut ctx = ptr::null_mut();
        // SAFETY: only one private context on this process's main thread.
        unsafe {
            check(cu::cuCtxCreate_v2(&mut ctx, 0, device.raw))?;
        }
        Ok(Self(
            ctx,
            #[cfg(feature = "cuda-graph-lab")]
            device.cc,
        ))
    }
    fn close(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.0, ptr::null_mut());
        // SAFETY: this consumes the owner after all dependent resources were freed.
        unsafe { check(cu::cuCtxDestroy_v2(raw)) }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cu::cuCtxDestroy_v2(self.0);
            }
        }
    }
}

pub fn run(args: Vec<String>) -> Result<Value> {
    let (driver, list) = devices()?;
    let version = env!("CARGO_PKG_VERSION");
    if args == ["list"] {
        let rows: Vec<_> = list
            .iter()
            .map(|d| json!({"id":d.id,"name":d.name,"bytes":d.bytes,"cc":d.cc}))
            .collect();
        return Ok(json!({"version":version,"driver":driver,"devices":rows}));
    }
    let [action, id] = args.as_slice() else {
        return Err("expected list or action GPU-UUID".into());
    };
    #[cfg(feature = "cuda-graph-lab")]
    let graph = workspace::graph::Schedule::parse(action);
    #[cfg(feature = "cuda-graph-lab")]
    let allowed = graph.is_some() || matches!(action.as_str(), "graph-resident" | "graph-reload");
    #[cfg(not(feature = "cuda-graph-lab"))]
    let allowed = false;
    if !(allowed
        || matches!(
            action.as_str(),
            "init" | "budget" | "memory" | "transfer" | "gemm"
        )
        || cfg!(feature = "cuda-ops")
            && matches!(
                action.as_str(),
                "ops" | "gdn" | "qsa" | "moe" | "edges" | "workspace" | "handoff"
            ))
    {
        return Err("unknown operation".into());
    }
    let device = list
        .iter()
        .find(|d| d.id == *id)
        .ok_or("unknown GPU UUID")?;
    let ctx = Context::open(device)?;
    let sample = budget::sample(&ctx)?;
    if sample.id != device.id {
        return Err("context UUID mismatch".into());
    }
    let free = sample.ceiling;
    let result = match action.as_str() {
        "budget" => budget::probe(&ctx, sample)?,
        "init" => json!({"free_bytes":free,"total_bytes":device.bytes,"sample":sample}),
        "memory" => memory::probe(&ctx, free)?,
        "transfer" => memory::transfer(&ctx, free)?,
        "gemm" => gemm::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "ops" => ops::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "gdn" => ops::gdn::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "qsa" => ops::qsa::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "moe" => ops::moe::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "edges" => ops::edges::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "workspace" => workspace::probe(&ctx, free)?,
        #[cfg(feature = "cuda-ops")]
        "handoff" => workspace::handoff::probe(&ctx, free)?,
        #[cfg(feature = "cuda-graph-lab")]
        _ if allowed => workspace::graph::probe(&ctx, sample, action, graph)?,
        _ => return Err("unknown operation".into()),
    };
    ctx.close()?;
    Ok(
        json!({"version":version,"device":id,"driver":driver,"action":action,"result":result,"context_released":true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uuid_has_unsigned_octets() {
        assert_eq!(uuid([-1; 16]), "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff");
    }
}
