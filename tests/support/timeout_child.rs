//! Standalone Windows test fixture, never linked into the inference binary.
use std::{
    env,
    fs::{self, OpenOptions},
    os::windows::fs::OpenOptionsExt,
    path::PathBuf,
    thread,
    time::Duration,
};
fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(), 8);
    assert_eq!(args[6], "--out");
    let dir = PathBuf::from(&args[7]);
    assert_eq!(dir.file_name().unwrap(), "t00-001");
    fs::create_dir(&dir).unwrap();
    let _exclusive = OpenOptions::new()
        .write(true)
        .create_new(true)
        .share_mode(0)
        .open(dir.join(".writer"))
        .unwrap();
    fs::write(dir.join("held.pid"), std::process::id().to_string()).unwrap();
    eprintln!("fixture holding exclusive marker");
    // A bounded fallback in case the test supervisor itself is interrupted.
    thread::sleep(Duration::from_secs(155));
    std::process::exit(7);
}
