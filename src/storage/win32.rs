use crate::contract::event::CANCELLED;
use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io,
    mem::size_of,
    os::windows::{
        ffi::OsStringExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Path, PathBuf},
    sync::atomic::Ordering,
};
use windows_sys::Win32::{
    Storage::FileSystem::*,
    System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler},
};

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub(crate) struct Id(u64, [u8; 16]);

pub(crate) fn id(f: &File) -> io::Result<Id> {
    let mut info = FILE_ID_INFO::default();
    // SAFETY: live file handle and correctly sized writable FILE_ID_INFO.
    if unsafe {
        GetFileInformationByHandleEx(
            f.as_raw_handle(),
            FileIdInfo,
            (&raw mut info).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(Id(info.VolumeSerialNumber, info.FileId.Identifier))
}

fn final_name(f: &File) -> io::Result<PathBuf> {
    let mut buf = vec![0u16; 32768];
    // SAFETY: the buffer stays alive and length is in UTF-16 units.
    let n = unsafe {
        GetFinalPathNameByHandleW(f.as_raw_handle(), buf.as_mut_ptr(), buf.len() as u32, 0)
    } as usize;
    if n == 0 || n >= buf.len() {
        return Err(io::Error::last_os_error());
    }
    let name = OsString::from_wide(&buf[..n]);
    Ok(PathBuf::from(
        name.to_str()
            .and_then(|s| s.strip_prefix(r"\\?\"))
            .ok_or_else(|| io::Error::other("non-local handle"))?,
    ))
}

fn validate(file: &File, path: &Path, is_dir: bool) -> io::Result<()> {
    let m = file.metadata()?;
    if m.is_dir() != is_dir
        || m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || !final_name(file)?
            .to_string_lossy()
            .replace('/', r"\")
            .eq_ignore_ascii_case(&path.to_string_lossy().replace('/', r"\"))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unexpected file location or type",
        ));
    }
    Ok(())
}

pub(crate) fn open_file(path: &Path) -> io::Result<File> {
    #[cfg(test)]
    super::source_probe::opened(path);
    let f = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    validate(&f, path, false)?;
    Ok(f)
}

/// Deny directory renames for the complete ancestry while the file is in use.
pub(crate) struct Directories(Vec<File>);
impl Directories {
    pub(crate) fn pin(path: &Path) -> io::Result<Self> {
        let mut dirs = Self(Vec::new());
        for p in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
            dirs.extend(p)?;
        }
        Ok(dirs)
    }
    pub(crate) fn extend(&mut self, p: &Path) -> io::Result<()> {
        let dir = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(p)?;
        validate(&dir, p, true)?;
        self.0.push(dir);
        Ok(())
    }
}

unsafe extern "system" fn on_interrupt(code: u32) -> i32 {
    if matches!(code, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
        CANCELLED.store(true, Ordering::Release);
        1
    } else {
        0
    }
}
pub fn interrupts() -> io::Result<()> {
    // SAFETY: no captured state, callback accesses only a process-lifetime atomic.
    if unsafe { SetConsoleCtrlHandler(Some(on_interrupt), 1) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
