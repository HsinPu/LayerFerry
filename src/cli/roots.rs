use crate::{
    Error, Result,
    contract::Clock,
    model::profiles::TINY_DIR,
    storage::{Lease, Tracker, check_absolute, win32},
};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
};

fn is(p: &Path, name: &str) -> bool {
    p.file_name()
        .is_some_and(|x| x.eq_ignore_ascii_case(OsStr::new(name)))
}
fn development(exe: &Path) -> Option<&Path> {
    let build = exe.parent()?;
    let target_triple = build.parent()?;
    let flavor = target_triple.parent()?;
    let target = flavor.parent()?;
    if is(exe, "layerferry.exe")
        && (is(build, "release") || is(build, "debug"))
        && is(target_triple, "x86_64-pc-windows-msvc")
        && (is(flavor, "cpu") || is(flavor, "gpu"))
        && is(target, "target")
    {
        target.parent()
    } else {
        None
    }
}
pub(super) struct Roots {
    pub project: Option<PathBuf>,
    pub model: PathBuf,
    pub protected: PathBuf,
}
impl Roots {
    /// A missing model library differs from a missing member in an existing one.
    pub fn pin_root(&self) -> Result<Option<win32::Directories>> {
        if self.model == self.protected {
            return Ok(None);
        }
        win32::Directories::pin(&self.protected)
            .map(Some)
            .map_err(|e| {
                match e.kind() {
                    std::io::ErrorKind::NotFound => Error::new(
                        "open",
                        "MODEL",
                        "ROOT_NOT_FOUND",
                        "missing model library",
                        3,
                    ),
                    std::io::ErrorKind::InvalidInput => {
                        Error::mismatch("unexpected model root location")
                    }
                    _ => Error::new("open", "IO", "READ_FAILED", "cannot open model root", 3),
                }
                .io(e)
            })
    }
}
pub(super) fn resolve(
    exe: &Path,
    source: Option<PathBuf>,
    root: Option<PathBuf>,
    project: Option<PathBuf>,
    clock: &Clock,
) -> Result<Roots> {
    let bad = || {
        Error::input(
            "INVALID_MODEL_PATH",
            "--models-root",
            "specify one absolute source or use the documented build directory",
        )
    };
    let bin = exe.parent().ok_or_else(bad)?;
    check_absolute(exe)?;
    let _binary = win32::open_file(exe).map_err(|_| bad())?;
    let marker = bin.join("layerferry.portable");
    let detected = if let Some(p) = development(exe) {
        Some(p.to_owned())
    } else if is(exe, "layerferry.exe") && marker.try_exists().map_err(|_| bad())? {
        let bytes = Lease::open(&marker, &Tracker::default(), false)
            .and_then(|l| l.small(64, clock))
            .map_err(|e| super::preflight_read(e, bad))?;
        if bytes != b"layerferry-portable-v1\n" {
            return Err(bad());
        }
        Some(bin.to_path_buf())
    } else {
        None
    };
    if let Some(p) = &project {
        if detected.is_some() {
            return Err(Error::option(
                "--project-root",
                "project already established",
            ));
        }
        check_absolute(p)?;
        win32::Directories::pin(p).map_err(|_| bad())?;
    }
    if source.is_some() && root.is_some() {
        return Err(Error::option(
            "--models-root",
            "absolute source already supplied",
        ));
    }
    let (model, protected) = if let Some(s) = source {
        check_absolute(&s)?;
        (s.clone(), s)
    } else {
        let r = root
            .or_else(|| detected.as_ref().map(|p| p.join("models")))
            .ok_or_else(bad)?;
        check_absolute(&r)?;
        (r.join(TINY_DIR), r)
    };
    Ok(Roots {
        project: detected.or(project),
        model,
        protected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_suffix() {
        let p = Path::new("C:/p/target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe");
        assert_eq!(development(p), Some(Path::new("C:/p")));
        assert!(development(Path::new("C:/p/target/cpu/release/layerferry.exe")).is_none());
    }
}
