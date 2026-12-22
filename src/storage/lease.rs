use super::{check_absolute, win32};
use crate::contract::{Error, Result};
use std::{cell::Cell, fs::File, io, path::Path, rc::Rc};

#[derive(Default, Clone)]
pub(crate) struct Tracker(Rc<Counts>);
#[derive(Default)]
struct Counts {
    model: Cell<usize>,
    input: Cell<usize>,
    reads: Cell<usize>,
}

impl Tracker {
    pub fn snapshot(&self) -> [usize; 4] {
        // All reads are synchronous. No OS cancellation requests are issued.
        [
            self.0.reads.get(),
            0,
            self.0.model.get(),
            self.0.input.get(),
        ]
    }
    pub(super) fn begin_read(&self) -> Guard {
        Guard::new(self.clone(), Kind::Read)
    }
}
enum Kind {
    Model,
    Input,
    Read,
}
pub(super) struct Guard(Tracker, Kind);
impl Guard {
    fn new(tracker: Tracker, kind: Kind) -> Self {
        let g = Self(tracker, kind);
        g.cell().set(g.cell().get() + 1);
        g
    }
    fn cell(&self) -> &Cell<usize> {
        let c = &self.0.0;
        match self.1 {
            Kind::Read => &c.reads,
            Kind::Input => &c.input,
            Kind::Model => &c.model,
        }
    }
    pub(super) fn tracker(&self) -> &Tracker {
        &self.0
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        self.cell().set(self.cell().get() - 1)
    }
}

pub(crate) struct Lease {
    pub(super) file: File,
    _dirs: win32::Directories,
    pub(super) guard: Guard,
    pub id: win32::Id,
    pub len: u64,
}
impl Lease {
    pub fn open(path: &Path, t: &Tracker, model: bool) -> Result<Self> {
        check_absolute(path)?;
        let err = |e: io::Error| {
            match e.kind() {
                io::ErrorKind::NotFound => Error::new(
                    "open",
                    "MODEL",
                    "MODEL_NOT_FOUND",
                    "required file or directory is missing",
                    3,
                ),
                io::ErrorKind::InvalidInput => {
                    Error::mismatch("invalid file location or reparse point")
                }
                _ => Error::new(
                    "open",
                    "IO",
                    "READ_FAILED",
                    "cannot acquire read-only file",
                    3,
                ),
            }
            .io(e)
        };
        let dirs = win32::Directories::pin(
            path.parent()
                .ok_or_else(|| Error::mismatch("file name required"))?,
        )
        .map_err(err)?;
        let file = win32::open_file(path).map_err(err)?;
        let id = win32::id(&file).map_err(err)?;
        #[cfg(test)]
        if model {
            super::source_probe::leased(path, id);
        }
        let len = file.metadata().map_err(err)?.len();
        Ok(Self {
            file,
            _dirs: dirs,
            guard: Guard::new(t.clone(), if model { Kind::Model } else { Kind::Input }),
            id,
            len,
        })
    }
    pub fn recheck(&self) -> Result<()> {
        if win32::id(&self.file).ok() != Some(self.id)
            || self.file.metadata().map(|m| m.len()).ok() != Some(self.len)
        {
            return Err(Error::model(
                "SOURCE_CHANGED",
                "lost source identity or length",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Clock;
    use std::fs;

    #[test]
    fn pinned_source_refuses_writes_and_tracks_short_reads() {
        let dir = std::env::temp_dir().join(format!("lf-lease-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("input");
        let moved = dir.join("moved");
        fs::write(&path, [42]).unwrap();
        let t = Tracker::default();
        let mut lease = Lease::open(&path, &t, true).unwrap();
        assert_eq!(t.snapshot(), [0, 0, 1, 0]);
        assert_eq!(fs::read(&path).unwrap(), [42]);
        assert!(File::options().write(true).open(&path).is_err());
        assert!(fs::rename(&path, &moved).is_err());
        let clock = Clock::verify();
        let mut buf = [0u8; 2];
        assert_eq!(
            lease.read_at(0, &mut buf, &clock).unwrap_err().code,
            "INVALID_RANGE"
        );
        // Simulate stale size metadata without changing the protected file.
        lease.len += 1;
        assert_eq!(
            lease.read_at(0, &mut buf, &clock).unwrap_err().code,
            "SHORT_READ"
        );
        assert_eq!(lease.recheck().unwrap_err().code, "SOURCE_CHANGED");
        assert_eq!(t.snapshot(), [0, 0, 1, 0]);
        drop(lease);
        assert_eq!(t.snapshot(), [0; 4]);
        fs::rename(&path, &moved).unwrap();
        fs::remove_file(moved).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
