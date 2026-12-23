use super::{roots, suite::Frozen};
use crate::{
    contract::{Clock, event::CANCEL_ON_CHECK},
    storage::Tracker,
};
use std::{fs, path::PathBuf};

struct Temp(PathBuf);
impl Temp {
    fn new(case: &str) -> Self {
        let p = std::env::temp_dir().join(format!("lf-k04-{case}-{}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        CANCEL_ON_CHECK.set(0);
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn k04_suite_cancel_not_bad_input() {
    let dir = Temp::new("suite");
    let path = dir.0.join("suite.json");
    fs::write(&path, b"{}").unwrap();
    let t = Tracker::default();
    for step in [1, 2] {
        CANCEL_ON_CHECK.set(step);
        let err = Frozen::open(&path, &t, &Clock::verify()).err().unwrap();
        assert_eq!(
            (err.code, err.outer_exit, err.inner()),
            ("USER_CANCELLED", 3, None)
        );
        assert_eq!(t.snapshot(), [0; 4]);
    }
    let e = Frozen::open(&path, &t, &Clock::expired()).err().unwrap();
    assert_eq!((e.code, e.outer_exit, e.inner()), ("TIMEOUT", 1, None));
    assert_eq!(
        Frozen::open(&path, &t, &Clock::verify())
            .err()
            .unwrap()
            .code,
        "OPTION_CONFLICT"
    );
    fs::remove_file(&path).unwrap();
}

#[test]
fn k04_marker_timeout_not_bad_path() {
    let dir = Temp::new("marker");
    let exe = dir.0.join("layerferry.exe");
    let marker = dir.0.join("layerferry.portable");
    fs::write(&exe, b"fixture").unwrap();
    fs::write(&marker, b"layerferry-portable-v1\n").unwrap();
    let resolve = |clock: &Clock| roots::resolve(&exe, None, None, None, clock);
    let err = resolve(&Clock::expired()).err().unwrap();
    assert_eq!(
        (err.code, err.outer_exit, err.inner()),
        ("TIMEOUT", 1, None)
    );
    CANCEL_ON_CHECK.set(2);
    let e = resolve(&Clock::verify()).err().unwrap();
    assert_eq!(
        (e.code, e.outer_exit, e.inner()),
        ("USER_CANCELLED", 3, None)
    );
    assert!(resolve(&Clock::verify()).is_ok());
    fs::write(&marker, b"bad").unwrap();
    assert_eq!(
        resolve(&Clock::verify()).err().unwrap().code,
        "INVALID_MODEL_PATH"
    );
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn k04_cancel_during_verification_and_drain() {
    use crate::contract::event::CANCEL_ON_DRAIN;
    let temp = Temp::new("full");
    let project = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suite = temp.0.join("suite.json");
    let manifest = serde_json::json!({"schema":1,"scope":"verify","profile":"tiny-qwen4-v1","model_dir":project.join("models/Tiny-Qwen4"),"inventory":project.join("docs/tiny-qwen4-tensors.csv")});
    fs::write(&suite, manifest.to_string()).unwrap();
    let run = |name: &str, completed: &mut Option<u8>| {
        super::verify::verify(
            &std::env::current_exe().unwrap(),
            suite.clone(),
            temp.0.join(name),
            None,
            Some(project.clone()),
            completed,
        )
    };
    for stage in [1, 2] {
        let name = format!("drain-{stage}");
        CANCEL_ON_DRAIN.set(stage);
        let mut completed = None;
        let e = run(&name, &mut completed).unwrap_err();
        assert_eq!((e.code, e.outer_exit), ("USER_CANCELLED", 3));
        assert_eq!(
            completed.or_else(|| e.inner()),
            Some(0),
            "late cancel must retain the completed inner status"
        );
        let variant = fs::read_dir(temp.0.join(name))
            .unwrap()
            .flatten()
            .find(|e| e.path().is_dir())
            .unwrap()
            .path()
            .join("tiny-verify/source");
        let mut runs = 0;
        for e in fs::read_dir(variant).unwrap().flatten() {
            if e.file_name() == "batches" {
                for batch in fs::read_dir(e.path()).unwrap().flatten() {
                    assert!(!batch.path().join("batch.complete.json").exists());
                }
            } else {
                runs += 1;
                assert_eq!(e.path().join("run.complete.json").exists(), stage == 2);
            }
        }
        assert_eq!(runs, 1);
    }
    // On the fixed fixture these checks straddle an actual weight read.
    for n in [16, 17, 400, 401] {
        let mut completed = None;
        CANCEL_ON_CHECK.set(n);
        let (receipt, exit) = run(&format!("cancel-{n}"), &mut completed).unwrap();
        let result = &receipt["result"];
        assert_eq!((exit, completed), (3, Some(130)));
        assert_eq!(result["error"]["code"], "USER_CANCELLED");
        assert_eq!(result["inner_exit"], 130);
        assert_eq!(result["status"], "BLOCKED");
        assert!(result["model_id"].is_null());
        let counts = result["cleanup"].as_object().unwrap();
        assert_eq!(counts.len(), 4);
        assert!(counts.values().all(|v| v == 0));
        let moved = temp.0.join("moved.json");
        fs::rename(&suite, &moved).unwrap();
        fs::rename(&moved, &suite).unwrap();
    }
    let mut completed = None;
    let (receipt, exit) = run("retry", &mut completed).unwrap();
    assert_eq!((exit, completed), (0, Some(0)));
    assert_eq!(receipt["result"]["status"], "PASS");
}
#[test]
#[ignore = "requires pinned Tiny files"]
fn k04_timeout_releases_inputs_and_preserves_inner_status() {
    use crate::contract::event::{EXPIRE_CHECK, EXPIRE_DRAIN};
    let temp = Temp::new("expiry");
    let project = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let suite = temp.0.join("suite.json");
    let manifest = serde_json::json!({"schema":1,"scope":"verify","profile":"tiny-qwen4-v1","model_dir":project.join("models/Tiny-Qwen4"),"inventory":project.join("docs/tiny-qwen4-tensors.csv")});
    fs::write(&suite, manifest.to_string()).unwrap();
    let run = |name: &str, completed: &mut Option<u8>| {
        super::verify::verify(
            &std::env::current_exe().unwrap(),
            suite.clone(),
            temp.0.join(name),
            None,
            Some(project.clone()),
            completed,
        )
    };
    for n in [16, 17, 400, 401] {
        EXPIRE_CHECK.set(n);
        let mut completed = None;
        let (receipt, exit) = run(&format!("timeout-{n}"), &mut completed).unwrap();
        assert_eq!((exit, completed), (1, Some(8)));
        let result = &receipt["result"];
        assert_eq!(result["status"], "FAIL");
        assert_eq!(result["error"]["code"], "TIMEOUT");
        assert!(result["model_id"].is_null());
        let cleanup = result["cleanup"].as_object().unwrap();
        assert_eq!(cleanup.len(), 4);
        assert!(cleanup.values().all(|v| v == 0));
    }
    for (stage, failed) in [(1, false), (2, false), (1, true), (2, true)] {
        if failed {
            CANCEL_ON_CHECK.set(400);
        }
        EXPIRE_DRAIN.set(stage);
        let name = format!("end-{stage}-{failed}");
        let mut completed = None;
        let err = run(&name, &mut completed).unwrap_err();
        assert_eq!((err.code, err.outer_exit), ("TIMEOUT", 1));
        assert_eq!(completed, Some(if failed { 130 } else { 0 }));
        let root = temp.0.join(name);
        let mut stack = vec![root];
        while let Some(dir) = stack.pop() {
            for e in fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                assert_ne!(p.file_name().unwrap(), "batch.complete.json");
                if p.is_dir() {
                    stack.push(p);
                }
            }
        }
        let moved = temp.0.join("move.json");
        fs::rename(&suite, &moved).unwrap();
        fs::rename(&moved, &suite).unwrap();
    }
    let mut completed = None;
    let (_, exit) = run("retry", &mut completed).unwrap();
    assert_eq!((exit, completed), (0, Some(0)));
}
