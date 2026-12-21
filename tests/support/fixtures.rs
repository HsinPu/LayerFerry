use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static N: AtomicUsize = AtomicUsize::new(0);
pub struct Scratch {
    pub dir: PathBuf,
}
impl Scratch {
    pub fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "lf-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self { dir: path }
    }
    pub fn executable(&self) -> PathBuf {
        let exe = self.dir.join("layerferry.exe");
        fs::copy(env!("CARGO_BIN_EXE_layerferry"), &exe).unwrap();
        exe
    }
    pub fn suite(&self) -> PathBuf {
        let suite = self.dir.join("suite.json");
        let csv = self.dir.join("fake.csv");
        fs::write(&csv, "fake\n").unwrap();
        fs::write(&suite,json!({"schema":1,"scope":"verify","profile":"tiny-qwen4-v1","model_dir":"Tiny-Qwen4","inventory":csv}).to_string()).unwrap();
        suite
    }
    pub fn invoke(&self, exe: &Path, args: &[&str], code: i32) -> Value {
        let out = Command::new(exe)
            .args(args)
            .current_dir(&self.dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(code), "{args:?} {stdout} {stderr}");
        assert!(stdout.is_empty() || stderr.is_empty());
        serde_json::from_str(if stdout.is_empty() { &stderr } else { &stdout }).unwrap()
    }
    pub fn run(&self, args: &[&str], code: i32) -> Value {
        self.invoke(Path::new(env!("CARGO_BIN_EXE_layerferry")), args, code)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if self.dir.parent() == Some(std::env::temp_dir().as_path())
            && self
                .dir
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("lf-test-")
        {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}
