use crate::contract::{Error, Result};
use std::path::{Component, Path, Prefix};

/// Be stricter than Windows normalization (notably device names and ADS).
pub(crate) fn check_absolute(p: &Path) -> Result<()> {
    let bad = || {
        Error::input(
            "INVALID_MODEL_PATH",
            "path",
            "expected a local absolute path without aliases",
        )
    };
    let name = p.to_str().ok_or_else(bad)?;
    let Some(Component::Prefix(prefix)) = p.components().next() else {
        return Err(bad());
    };
    if !p.is_absolute() || !matches!(prefix.kind(), Prefix::Disk(_)) {
        return Err(bad());
    }
    let tail = &name[3..];
    if !tail.is_empty()
        && tail.split(['\\', '/']).any(|x| {
            let stem = x
                .split('.')
                .next()
                .unwrap_or("")
                .trim_end()
                .to_ascii_uppercase();
            x.is_empty()
                || x.ends_with([' ', '.'])
                || x.contains([':', '*', '?', '"', '<', '>', '|'])
                || x.chars().any(char::is_control)
                || matches!(
                    stem.as_str(),
                    "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                )
                || (stem.starts_with("COM") || stem.starts_with("LPT"))
                    && matches!(
                        &stem[3..],
                        "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                    )
        })
    {
        return Err(bad());
    }
    Ok(())
}
pub(crate) fn contains(root: &Path, path: &Path) -> bool {
    let mut parts = path.components();
    root.components().all(|a| {
        parts.next().is_some_and(|b| {
            a.as_os_str().to_string_lossy().to_uppercase()
                == b.as_os_str().to_string_lossy().to_uppercase()
        })
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_only() {
        for p in [
            r"\\server\share",
            r"\\?\C:\test",
            r"C:x",
            r"C:\a\.\b",
            r"C:\a\..",
            r"C:\a\NUL.bin",
            r"C:\a\COM2",
            r"C:\x:ads",
            r"C:\foo.",
            r"C:\x ",
            r"C:\\a",
        ] {
            assert!(check_absolute(Path::new(p)).is_err(), "{p}")
        }
        assert!(check_absolute(Path::new("C:/資料/weights")).is_ok());
        assert!(!contains(
            Path::new("C:/models"),
            Path::new("c:/models-old/a")
        ));
        assert!(contains(Path::new("C:/Models"), Path::new("c:/models/a")));
    }
}
