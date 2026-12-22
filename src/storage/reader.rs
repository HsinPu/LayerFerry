use super::Lease;
use crate::contract::{Clock, Error, Result};
use std::{io, os::windows::fs::FileExt};
pub(crate) const CHUNK: usize = 1024 * 1024;
impl Lease {
    pub fn read_at(&self, offset: u64, buf: &mut [u8], clock: &Clock) -> Result<()> {
        clock.check()?;
        if buf.len() > CHUNK
            || offset
                .checked_add(buf.len() as u64)
                .is_none_or(|end| end > self.len)
        {
            return Err(Error::model("INVALID_RANGE", "read outside verified range"));
        }
        let _read = self.guard.tracker().begin_read();
        let n = self.file.seek_read(buf, offset).map_err(|e: io::Error| {
            Error::new("read", "IO", "READ_FAILED", "source read failed", 1).io(e)
        })?;
        clock.check()?;
        #[cfg(test)]
        super::source_probe::read(self.id, offset, n);
        if n != buf.len() {
            return Err(Error::new(
                "read",
                "IO",
                "SHORT_READ",
                format!("offset {offset}, expected {}, got {n}", buf.len()),
                1,
            ));
        }
        Ok(())
    }
    pub fn small(&self, limit: usize, clock: &Clock) -> Result<Vec<u8>> {
        if self.len > limit.min(CHUNK) as u64 {
            return Err(Error::model("LIMIT_EXCEEDED", "input size limit"));
        }
        let mut data = vec![0; self.len as usize];
        self.read_at(0, &mut data, clock)?;
        self.recheck()?;
        Ok(data)
    }
}
