use super::{
    check_absolute, contains,
    win32::{Directories, open_file},
};
use crate::contract::{
    Error, Result,
    identity::{Hash, hash},
};
use std::{
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    os::windows::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

/// Own a new evidence directory, with ancestor handles held until publication.
pub(crate) struct Output {
    path: PathBuf,
    pins: Directories,
    _writer: File,
    remaining: usize,
}
fn invalid() -> Error {
    Error::input(
        "INVALID_OUTPUT_PATH",
        "--out",
        "expected a new, independent evidence directory",
    )
}
impl Output {
    pub fn create(path: &Path, exclude: &[&Path]) -> Result<Self> {
        check_absolute(path).map_err(|_| invalid())?;
        if exclude
            .iter()
            .any(|p| contains(p, path) || contains(path, p))
            || path.try_exists().map_err(|_| invalid())?
        {
            return Err(invalid());
        }
        let parent = path.parent().ok_or_else(invalid)?;
        let mut pins = Directories::pin(parent).map_err(|_| invalid())?;
        std::fs::create_dir(path).map_err(Error::write)?;
        pins.extend(path).map_err(Error::write)?;
        let writer = OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(path.join(".writer"))
            .map_err(Error::write)?;
        Ok(Self {
            path: path.to_owned(),
            pins,
            _writer: writer,
            remaining: 16 * 1024 * 1024,
        })
    }
    pub fn subdir(&mut self, base: &Path, name: &str) -> Result<PathBuf> {
        // Only internal fixed components and hex IDs may reach this boundary.
        if !base.starts_with(&self.path)
            || name.is_empty()
            || !name.bytes().all(|x| x.is_ascii_alphanumeric() || x == b'-')
        {
            return Err(Error::write(io::Error::other("invalid identifier")));
        }
        let next = base.join(name);
        std::fs::create_dir(&next).map_err(Error::write)?;
        self.pins.extend(&next).map_err(Error::write)?;
        Ok(next)
    }
    pub fn root(&self) -> PathBuf {
        self.path.clone()
    }
    pub fn publish(&mut self, folder: &Path, name: &'static str, data: &[u8]) -> Result<Hash> {
        if !folder.starts_with(&self.path) || data.len() > self.remaining {
            return Err(Error::write(io::Error::other("output limit")));
        }
        self.remaining -= data.len();
        let temp = folder.join(format!("{name}.tmp"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&temp)
            .map_err(Error::write)?;
        file.write_all(data)
            .and_then(|()| file.sync_all())
            .map_err(Error::write)?;
        drop(file);
        let expected = hash(data);
        check(&temp, data.len(), &expected)?;
        let dest = folder.join(name);
        // Windows rename through MoveFileW has no replace-existing flag.
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::MoveFileW;
        let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
        let (from, to) = (wide(&temp), wide(&dest));
        // SAFETY: the two nul-terminated path buffers remain alive for the call.
        if unsafe { MoveFileW(from.as_ptr(), to.as_ptr()) } == 0 {
            return Err(Error::write(io::Error::last_os_error()));
        }
        check(&dest, data.len(), &expected)?;
        Ok(expected)
    }
}
pub(crate) fn check(path: &Path, bytes: usize, digest: &Hash) -> Result<()> {
    let mut actual = vec![];
    open_file(path)
        .map_err(Error::write)?
        .take(bytes as u64 + 1)
        .read_to_end(&mut actual)
        .map_err(Error::write)?;
    if actual.len() != bytes || hash(&actual) != *digest {
        return Err(Error::write(io::Error::other("evidence content changed")));
    }
    Ok(())
}
