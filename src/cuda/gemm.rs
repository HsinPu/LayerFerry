//! Fixed cuBLAS probes on the calling thread's private CUDA context.
use super::{Context, Result, Value, check, cu, json, memory::Arena};
use cudarc::cublas::sys as blas;
use sha2::{Digest, Sha256};
use std::{
    env,
    ffi::c_void,
    fs::OpenOptions,
    io,
    os::windows::{ffi::OsStrExt, fs::OpenOptionsExt},
    path::PathBuf,
    ptr,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
}

// Verified against the two members of the pinned 2.14.0+cu126 Windows wheel.
const DLLS: [(&str, &str); 2] = [
    (
        "cublasLt64_12.dll",
        "0d59d264782cec2782b9ac72483e53c9ba485a9d3a1e19b34071a17b8152102e",
    ),
    (
        "cublas64_12.dll",
        "01d8172b25d8e2d2cb6a276e76e719f5908c6124f484c8c8ca310fbe7b6634f3",
    ),
];
fn load() -> Result<()> {
    let base = PathBuf::from(env::var_os("LOCALAPPDATA").ok_or("missing application data")?)
        .join("LayerFerry/ref312/Lib/site-packages/torch/lib");
    if !base.is_absolute() {
        return Err("absolute cuBLAS directory required".into());
    }
    let mut pins = Vec::new();
    for (name, digest) in DLLS {
        let path = base.join(name).canonicalize().map_err(|e| e.to_string())?;
        let mut file = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash).map_err(|e| e.to_string())?;
        if format!("{:x}", hash.finalize()) != digest {
            return Err(format!("untrusted {name}"));
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        pins.push((wide, file));
    }
    for (path, _) in &pins {
        // SAFETY: both files remain read-locked, absolute NUL-terminated paths. Only
        // System32 dependencies or already loaded modules; retain handles until process exit.
        if unsafe { LoadLibraryExW(path.as_ptr(), ptr::null_mut(), 0x800) }.is_null() {
            return Err(io::Error::last_os_error().to_string());
        }
    }
    if !unsafe { blas::is_culib_present() } {
        return Err("cuBLAS 12 unavailable".into());
    }
    Ok(())
}
fn status(code: blas::cublasStatus_t) -> Result<()> {
    if code == blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(format!("cuBLAS: {code:?}"))
    }
}
struct Handle(blas::cublasHandle_t);
impl Drop for Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = blas::cublasDestroy_v2(self.0);
            }
        }
    }
}
fn cpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    (0..m * n)
        .map(|i| (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum())
        .collect()
}
fn encode(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn compare(bytes: &[u8], expected: &[f32]) -> Result<f32> {
    if bytes.len() != std::mem::size_of_val(expected) || bytes.is_empty() {
        return Err("incomplete result".into());
    }
    let mut peak = 0.0_f32;
    for (i, (&v, &want)) in bytes.as_chunks::<4>().0.iter().zip(expected).enumerate() {
        let got = f32::from_le_bytes(v);
        let diff = (got - want).abs();
        if !got.is_finite() || !want.is_finite() || diff > 1e-5 + 1e-5 * want.abs() {
            return Err(format!("matrix mismatch at {i}: {got} != {want}"));
        }
        peak = peak.max(diff);
    }
    Ok(peak)
}

pub(super) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    load()?;
    if free < 512 << 20 {
        return Err("insufficient free VRAM for cuBLAS lab".into());
    }
    let mut raw = ptr::null_mut();
    // SAFETY: created once after the device context became current, same thread throughout.
    unsafe {
        status(blas::cublasCreate_v2(&mut raw))?;
    }
    let mut handle = Handle(raw);
    let mut version = 0;
    unsafe {
        status(blas::cublasGetVersion_v2(handle.0, &mut version))?;
    }
    let mut cases = vec![];
    for (m, k, n) in [(2usize, 3usize, 2usize), (17, 13, 11), (128, 256, 64)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 + 7) % 31) as f32 / 16.0 - 1.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5 + 3) % 23) as f32 / 8.0 - 1.0)
            .collect();
        let arena = Arena::new(ctx, free, 1 << 20)?;
        let mut left = arena.take(4 * m * k)?;
        let mut right = arena.take(4 * k * n)?;
        let mut out = arena.take(4 * m * n)?;
        left.upload(&encode(&a))?;
        right.upload(&encode(&b))?;
        let mut data = vec![0xff; 4 * m * n];
        out.upload(&data)?;
        let no = blas::cublasOperation_t::CUBLAS_OP_N;
        // SAFETY: static, small shapes. C^T=B^T A^T in column-major order.
        // Non-overlapping device regions, valid leading dimensions, host scalars,
        // default stream synchronized before DtoH or releasing the arena.
        unsafe {
            status(blas::cublasSgemm_v2(
                handle.0,
                no,
                no,
                n as i32,
                m as i32,
                k as i32,
                &1.0,
                right.address() as *const f32,
                n as i32,
                left.address() as *const f32,
                k as i32,
                &0.0,
                out.address() as *mut f32,
                n as i32,
            ))?;
            check(cu::cuCtxSynchronize())?;
        }
        out.download(&mut data)?;
        let peak = compare(&data, &cpu(&a, &b, m, k, n))?;
        cases.push(json!({"m":m,"k":k,"n":n,"outputs":m*n,"max_abs":peak,"sha256":format!("{:x}",Sha256::digest(&data))}));
        arena.release()?;
    }
    let raw = std::mem::replace(&mut handle.0, ptr::null_mut());
    unsafe {
        status(blas::cublasDestroy_v2(raw))?;
    }
    Ok(json!({"backend":"cuBLAS SGEMM","cublas":version,"cases":cases,"released":true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn non_square_reference() {
        assert_eq!(
            cpu(&[1., 2., 3., 4., 5., 6.], &[7., 8., 9.], 2, 3, 1),
            [50., 122.]
        );
    }
    #[test]
    fn rejects_bad_results() {
        for x in [f32::NAN, f32::INFINITY, 1.1] {
            assert!(compare(&encode(&[x]), &[1.]).is_err());
        }
        assert!(compare(&[], &[0.]).is_err());
    }
}
