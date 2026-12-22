use super::*;
use std::{cell::Cell, fs, path::Path};

thread_local! {static CUT: Cell<&'static str> = const { Cell::new("") };}

pub(super) fn checkpoint(stage: &str, run: &Path) -> Result<()> {
    let cut = CUT.get();
    if cut == stage {
        // A reader must not obtain a shared lease while the real writer is live.
        let root = run.ancestors().nth(4).unwrap();
        let marker = root.join(".writer");
        std::thread::spawn(move || {
            assert_eq!(fs::File::open(marker).unwrap_err().raw_os_error(), Some(32))
        })
        .join()
        .unwrap();
        return Err(Error::write(std::io::Error::other("test interruption")));
    }
    if cut == "damage" && stage == "run" {
        fs::write(run.join("result.json"), b"changed").unwrap();
    }
    Ok(())
}

#[test]
fn k02_partial_publication_never_becomes_a_batch() {
    let base = std::env::temp_dir().join(format!("lf-k02-{}", std::process::id()));
    fs::create_dir(&base).unwrap();
    for cut in ["start", "result", "run", "damage", "clean"] {
        let m = Manifest::new(&std::env::current_exe().unwrap(), &[0; 32], "default").unwrap();
        let root = base.join(cut);
        let out = Output::create(&root, &[]).unwrap();
        let variant = root.join(&m.suite_id).join(m.case_id).join(m.variant_id);
        let dir = variant.join(&m.run_id);
        let batch = variant
            .join("batches")
            .join(&m.batch_id)
            .join("batch.complete.json");
        CUT.set(cut);
        let result = publish(
            out,
            &m,
            Ok(Report {
                id: [0; 32],
                inventory: String::new(),
                hashes: [[0; 32]; 3],
            }),
            [0; 4],
            0,
            &Clock::drain(),
        );
        CUT.set("");
        if cut == "clean" {
            assert_eq!(result.unwrap().1, 0);
        } else {
            assert_eq!(result.unwrap_err().outer_exit, 4);
        }
        assert_eq!(dir.join("result.json").exists(), cut != "start");
        assert_eq!(
            dir.join("run.complete.json").exists(),
            matches!(cut, "run" | "damage" | "clean")
        );
        assert_eq!(batch.exists(), cut == "clean");
        assert!(fs::File::open(root.join(".writer")).is_ok());
        assert!(Output::create(&root, &[]).is_err());
    }
    fs::remove_dir_all(base).unwrap();
}
