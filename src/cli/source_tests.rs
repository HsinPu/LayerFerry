use super::roots;
use crate::contract::Clock;
use std::{fs, path::PathBuf};
struct Temp(PathBuf);
impl Temp {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("lf-s08-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn s08_renamed_binary_cannot_infer_a_portable_root() {
    let tmp = Temp::new("renamed");
    let exe = tmp.0.join("unrelated.exe");
    fs::write(&exe, b"fixture").unwrap();
    fs::write(
        tmp.0.join("layerferry.portable"),
        b"layerferry-portable-v1\n",
    )
    .unwrap();
    let err = roots::resolve(&exe, None, None, None, &Clock::verify())
        .err()
        .expect("unexpected implicit model root");
    assert_eq!(err.code, "INVALID_MODEL_PATH");
    let explicit = tmp.0.join("absolute");
    let selected =
        roots::resolve(&exe, Some(explicit.clone()), None, None, &Clock::verify()).unwrap();
    assert_eq!(selected.model, explicit);
    assert!(selected.project.is_none());
}

use crate::{
    contract::identity::{hash, hex},
    model::profiles::{CONFIG, FILES, GENERATION, MODEL_ID, TINY_DIR, WEIGHTS},
    storage::{Lease, Tracker, source_probe::observe},
};
use std::path::Path;
fn executable(base: &Path, portable: bool) -> PathBuf {
    let bin = if portable {
        base.to_owned()
    } else {
        base.join("target/cpu/x86_64-pc-windows-msvc/release")
    };
    fs::create_dir_all(&bin).unwrap();
    let exe = bin.join("layerferry.exe");
    fs::write(&exe, b"fixture").unwrap();
    fs::write(
        bin.join("layerferry.portable"),
        if portable {
            b"layerferry-portable-v1\n".as_slice()
        } else {
            b"invalid"
        },
    )
    .unwrap();
    exe
}

#[test]
fn s08_synthetic_selection_and_conflict() {
    let tmp = Temp::new("offline");
    let root = tmp.0.join("另一個 模型庫");
    let mut data = 64u64.to_le_bytes().to_vec();
    data.extend(br#"{"x":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}      "#);
    data.extend([0, 0, 128, 63, 0, 192, 64, 64, 128, 64, 160, 64]);
    assert_eq!(
        hex(&hash(&data)),
        "242459fb73255f67499f6dd511f53ad94dc892179faa54bb9de0285314b033c9"
    );
    for portable in [false, true] {
        let base = tmp
            .0
            .join(if portable { "portable" } else { "development" });
        let exe = executable(&base, portable);
        let default = base.join("models");
        let candidates = [default.join(TINY_DIR), root.join(TINY_DIR)];
        for p in &candidates {
            fs::create_dir_all(p).unwrap();
            fs::write(p.join(WEIGHTS), &data).unwrap();
        }
        for (source, selected, i) in [
            (None, None, 0),
            (None, Some(root.clone()), 1),
            (Some(candidates[1].clone()), None, 1),
        ] {
            let tracker = Tracker::default();
            let clock = Clock::verify();
            let (bytes, trace) = observe(|| {
                let location = roots::resolve(&exe, source, selected, None, &clock).unwrap();
                let _pin = location.pin_root().unwrap();
                Lease::open(&location.model.join(WEIGHTS), &tracker, true)
                    .unwrap()
                    .small(84, &clock)
                    .unwrap()
            });
            assert_eq!(bytes, data);
            assert_eq!(tracker.snapshot(), [0; 4]);
            let selected_path = candidates[i].join(WEIGHTS);
            assert_eq!(
                trace
                    .opens
                    .iter()
                    .filter(|p| p.starts_with(&default) || p.starts_with(&root))
                    .collect::<Vec<_>>(),
                [&selected_path]
            );
            let id = trace
                .leases
                .iter()
                .find(|(p, _)| p == &selected_path)
                .unwrap()
                .1;
            assert!(trace.reads.contains(&(id, 0, 84)));
        }
        let (bad, trace) = observe(|| {
            roots::resolve(
                &exe,
                Some(candidates[1].clone()),
                Some(root.clone()),
                None,
                &Clock::verify(),
            )
        });
        assert_eq!(bad.err().unwrap().code, "OPTION_CONFLICT");
        assert!(
            trace
                .opens
                .iter()
                .all(|p| !p.starts_with(&default) && !p.starts_with(&root))
        );
    }
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn s08_two_physical_sources_reopen_and_read_only_the_selected_root() {
    let tmp = Temp::new("real");
    let project = Path::new(env!("CARGO_MANIFEST_DIR"));
    let original = project.join("models").join(TINY_DIR);
    let base = tmp.0.join("可攜 A");
    let exe = executable(&base, true);
    let a = base.join("models").join(TINY_DIR);
    let b = tmp.0.join("外部 B").join(TINY_DIR);
    let names = [CONFIG, GENERATION, WEIGHTS];
    for root in [&a, &b] {
        fs::create_dir_all(root).unwrap();
        for name in names {
            fs::copy(original.join(name), root.join(name)).unwrap();
        }
    }
    let ids = [&a, &b].map(|dir| {
        names.map(|name| {
            let file = crate::storage::win32::open_file(&dir.join(name)).unwrap();
            crate::storage::win32::id(&file).unwrap()
        })
    });
    assert!(ids[0].iter().all(|id| !ids[1].contains(id)));
    let mut runs = std::collections::HashSet::new();
    for (step, i) in [0, 1, 0, 1].into_iter().enumerate() {
        let selected = [&a, &b][i];
        let other = [&a, &b][1 - i];
        let suite = tmp.0.join(format!("suite-{step}.json"));
        let model = if step == 3 {
            b.clone()
        } else {
            PathBuf::from(TINY_DIR)
        };
        let explicit = match step {
            1 | 2 => Some(selected.parent().unwrap().to_path_buf()),
            _ => None,
        };
        let schema = serde_json::json!({"schema":1,"scope":"verify","profile":"tiny-qwen4-v1","model_dir":model,"inventory":project.join("docs/tiny-qwen4-tensors.csv")});
        fs::write(&suite, schema.to_string()).unwrap();
        let mut completed = None;
        let (result, trace) = observe(|| {
            super::verify::verify(
                &exe,
                suite,
                tmp.0.join(format!("out-{step}")),
                explicit,
                None,
                &mut completed,
            )
        });
        let (receipt, exit) = result.unwrap();
        assert_eq!((exit, completed), (0, Some(0)));
        assert_eq!(receipt["result"]["model_id"], MODEL_ID);
        assert!(runs.insert(receipt["run_id"].clone()));
        assert_eq!(
            receipt["result"]["cleanup"],
            serde_json::json!({"pending_reads":0,"pending_cancels":0,"source_leases":0,"input_handles":0})
        );
        let expected = names.map(|name| selected.join(name));
        let actual = trace
            .opens
            .iter()
            .filter(|p| p.starts_with(&a) || p.starts_with(&b))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert_eq!(
            trace.leases,
            expected.into_iter().zip(ids[i]).collect::<Vec<_>>()
        );
        assert!(
            trace
                .reads
                .iter()
                .all(|(id, _, _)| !ids[1 - i].contains(id))
        );
        let mut total = 0;
        for (id, (len, _)) in ids[i].iter().zip(FILES) {
            let mut end = 0;
            for (_, offset, n) in trace.reads.iter().filter(|(v, _, _)| v == id) {
                assert_eq!(*offset, end);
                end += *n as u64;
            }
            assert_eq!(end, len);
            total += end;
        }
        let parked = tmp.0.join("released");
        fs::rename(selected, &parked).unwrap();
        fs::rename(&parked, selected).unwrap();
        println!(
            "S08:{}",
            serde_json::json!({"step":step,"selected":selected,"other":other,"run":receipt["run_id"],"model":receipt["result"]["model_id"],"ids":ids[i].map(|v|format!("{v:?}")),"leases":trace.leases.len(),"bytes":total,"other_opens":actual.iter().filter(|p|p.starts_with(other)).count(),"other_reads":trace.reads.iter().filter(|(id,_,_)|ids[1-i].contains(id)).count()})
        );
    }
}
