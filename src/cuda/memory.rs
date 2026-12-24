use super::{Context, Result, Value, check, cu, json};
use std::cell::Cell;

// The lab owns its context on a single thread. Count only successful driver calls;
// emergency Drop cleanup cannot qualify as an explicitly verified release.
#[cfg(feature = "cuda-graph-lab")]
thread_local! { static COUNTS:Cell<[u64;4]>=const { Cell::new([0;4]) }; }
#[cfg(feature = "cuda-graph-lab")]
pub(super) fn counts() -> [u64; 4] {
    COUNTS.with(Cell::get)
}
#[cfg(feature = "cuda-graph-lab")]
fn account(offset: usize, bytes: usize) {
    COUNTS.with(|slot| {
        let mut v = slot.get();
        v[offset] += 1;
        v[offset + 1] += bytes as u64;
        slot.set(v);
    });
}
const MAX: usize = 16 << 20;
fn reserve(cap: usize, cursor: usize, n: usize) -> Result<(usize, usize)> {
    let start = cursor.checked_add(255).ok_or("alignment overflow")? & !255;
    let end = start.checked_add(n).ok_or("size overflow")?;
    if n == 0 || end > cap {
        return Err("outside arena budget".into());
    }
    Ok((start, end))
}

pub(super) struct Arena<'ctx> {
    _owner: &'ctx Context,
    base: cu::CUdeviceptr,
    cap: usize,
    cursor: Cell<usize>,
}
impl<'ctx> Arena<'ctx> {
    pub(super) fn new(ctx: &'ctx Context, free: usize, cap: usize) -> Result<Self> {
        if cap == 0 || cap > MAX || cap > free.saturating_sub(super::budget::RESERVE) {
            return Err("insufficient device budget".into());
        }
        let mut base = 0;
        // SAFETY: the borrowed context remains current on this thread until drop.
        unsafe {
            check(cu::cuMemAlloc_v2(&mut base, cap))?;
        }
        #[cfg(feature = "cuda-graph-lab")]
        account(0, cap);
        Ok(Self {
            _owner: ctx,
            base,
            cap,
            cursor: Cell::new(0),
        })
    }
    pub(super) fn take(&self, n: usize) -> Result<Block<'_>> {
        let (start, end) = reserve(self.cap, self.cursor.get(), n)?;
        let ptr = self
            .base
            .checked_add(start as u64)
            .ok_or("device address overflow")?;
        self.cursor.set(end);
        Ok(Block {
            _arena: self,
            ptr,
            len: n,
        })
    }
    // Byte-only sentinel buffer includes alignment padding up to the next slot.
    #[cfg(feature = "cuda-ops")]
    pub(super) fn guard(&self) -> Result<(Block<'_>, usize)> {
        let start = self.cursor.get();
        let (_, end) = reserve(self.cap, start, 256)?;
        let ptr = self
            .base
            .checked_add(start as u64)
            .ok_or("guard address overflow")?;
        self.cursor.set(end);
        Ok((
            Block {
                _arena: self,
                ptr,
                len: end - start,
            },
            end - start,
        ))
    }
    fn reset(&mut self) {
        self.cursor.set(0);
    }
    pub(super) fn release(mut self) -> Result<()> {
        let raw = std::mem::take(&mut self.base);
        // SAFETY: no blocks can outlive the owner. A completed free is required for PASS.
        unsafe {
            check(cu::cuMemFree_v2(raw))?;
        }
        #[cfg(feature = "cuda-graph-lab")]
        account(2, self.cap);
        Ok(())
    }
}
impl Drop for Arena<'_> {
    fn drop(&mut self) {
        if self.base != 0 {
            unsafe {
                let _ = cu::cuMemFree_v2(self.base);
            }
        }
    }
}
pub(super) struct Block<'a> {
    _arena: &'a Arena<'a>,
    ptr: cu::CUdeviceptr,
    len: usize,
}

impl Block<'_> {
    #[cfg(feature = "cuda-ops")]
    pub(super) fn copy_from(&mut self, src: &Self) -> Result<()> {
        self.exact(src.len)?;
        self.copy_range(src, 0, 0, src.len)
    }
    #[cfg(feature = "cuda-ops")]
    pub(super) fn copy_range(
        &mut self,
        src: &Self,
        read: usize,
        write: usize,
        n: usize,
    ) -> Result<()> {
        if n == 0
            || read.checked_add(n).is_none_or(|end| end > src.len)
            || write.checked_add(n).is_none_or(|end| end > self.len)
        {
            return Err("invalid device span".into());
        }
        if !std::ptr::eq(self._arena._owner, src._arena._owner) || self.ptr == src.ptr {
            return Err("invalid device copy".into());
        }
        // SAFETY: Arena issues unique ranges. Equal lengths, same context, no overlap.
        unsafe {
            check(cu::cuMemcpyDtoD_v2(
                self.ptr + write as u64,
                src.ptr + read as u64,
                n,
            ))?;
            check(cu::cuCtxSynchronize())
        }
    }

    pub(super) fn address(&self) -> cu::CUdeviceptr {
        self.ptr
    }
    fn exact(&self, n: usize) -> Result<()> {
        if n != self.len {
            return Err("transfer length mismatch".into());
        }
        Ok(())
    }
    pub(super) fn upload(&mut self, data: &[u8]) -> Result<()> {
        self.exact(data.len())?;
        // SAFETY: block bounds match the slice. Wait for any staged HtoD before returning.
        unsafe {
            check(cu::cuMemcpyHtoD_v2(
                self.ptr,
                data.as_ptr().cast(),
                self.len,
            ))?;
            check(cu::cuCtxSynchronize())
        }
    }
    pub(super) fn download(&self, data: &mut [u8]) -> Result<()> {
        self.exact(data.len())?;
        // SAFETY: synchronous copy into a unique host slice with the exact allocation length.
        unsafe {
            check(cu::cuMemcpyDtoH_v2(
                data.as_mut_ptr().cast(),
                self.ptr,
                self.len,
            ))
        }
    }
}
pub(super) fn transfer(ctx: &Context, free: usize) -> Result<Value> {
    let mut arena = Arena::new(ctx, free, MAX)?;
    let sizes = [1usize, 255, 256, 257, 4097, 1 << 20, 4 << 20];
    for n in sizes {
        let input: Vec<_> = (0..n)
            .map(|i| ((i * 73 + i / 251 + 19) % 256) as u8)
            .collect();
        let mut output: Vec<_> = input.iter().map(|x| !x).collect();
        let mut block = arena.take(n)?;
        if block.upload(&input[1..]).is_ok() || block.download(&mut output[1..]).is_ok() {
            return Err("bad transfer accepted".into());
        }
        block.upload(&input)?;
        block.download(&mut output)?;
        if input != output {
            return Err(format!("round trip mismatch at length {n}"));
        }
        arena.reset();
    }
    arena.release()?;
    Ok(
        json!({"sizes":sizes,"bytes_each_direction":sizes.iter().sum::<usize>(),"byte_exact":true,"released":true}),
    )
}
pub(super) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut arena = Arena::new(ctx, free, MAX)?;
    for _ in 0..64 {
        let first = arena.take(255)?;
        let last = arena.take(MAX - 256)?;
        if first.ptr != arena.base
            || last.ptr != first.ptr + 256
            || last.len != MAX - 256
            || arena.take(1).is_ok()
        {
            return Err("arena boundary failure".into());
        }
        arena.reset();
    }
    arena.release()?;
    Ok(
        json!({"allocated_bytes":MAX,"rounds":64,"alignment":256,"overflow_rejected":true,"released":true}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligned_exact_fit() {
        assert_eq!(reserve(512, 1, 256).unwrap(), (256, 512));
        assert!(reserve(511, 1, 256).is_err());
    }
    #[test]
    fn rejects_zero_and_overflow() {
        assert!(reserve(512, 0, 0).is_err());
        assert!(reserve(512, usize::MAX, 1).is_err());
        assert!(reserve(512, 1, usize::MAX).is_err());
    }
}
