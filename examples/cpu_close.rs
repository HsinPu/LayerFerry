//! Development-only CPU acceptance coordinator. Never part of the portable CLI.
use layerferry::{Request, TinyEngine};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn ensure(ok: bool, msg: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}
fn receipt(text: &str, label: &str) -> Result<String> {
    let mut rows = text
        .lines()
        .map(str::split_whitespace)
        .filter(|s| s.clone().next() == Some(label));
    let h = rows
        .next()
        .and_then(|mut row| row.nth(1))
        .ok_or("missing receipt")?;
    ensure(
        rows.next().is_none()
            && h.len() == 64
            && h.bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "invalid receipt",
    )?;
    Ok(h.into())
}
fn verdict(run: i32, audit: i32, native: u64, stable: u64) -> Result<u8> {
    let expected = u8::from(native != 50 || stable != 50);
    ensure(
        native <= 50 && stable <= 50 && run == i32::from(expected) && audit == run,
        "inconsistent comparison or audit",
    )?;
    Ok(expected)
}
fn steady(samples: &[u64], limit: u64) -> bool {
    samples.len() >= 4
        && samples
            .iter()
            .skip(1)
            .all(|x| x.saturating_sub(samples[0]) <= limit)
}
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn publish(path: &Path, data: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = fs::File::create_new(&tmp)?;
    let raw = serde_json::to_vec_pretty(data)?;
    f.write_all(&raw)?;
    f.sync_all()?;
    drop(f);
    ensure(fs::read(&tmp)? == raw, "incomplete report")?;
    fs::rename(tmp, path)?;
    Ok(())
}
fn resources() -> Result<(u64, u64)> {
    let shell = PathBuf::from(env::var_os("SystemRoot").ok_or("Windows required")?)
        .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let data = Command::new(shell)
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!(
                "$p=Get-Process -Id {}; $p.PrivateMemorySize64; $p.HandleCount",
                std::process::id()
            ),
        ])
        .output()?;
    ensure(data.status.success(), "process sample failed")?;
    let nums = std::str::from_utf8(&data.stdout)?
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure(
        nums.len() == 2 && nums[0] > 0 && nums[1] > 0,
        "missing process counters",
    )?;
    Ok((nums[0], nums[1]))
}
fn soak(model: &Path) -> Result<Value> {
    let start = Instant::now();
    let mut memory = vec![];
    let mut handles = vec![];
    let mut golden = None;
    let mut requests = 0;
    let prompts: [&[u32]; 4] = [&[42], &[7, 0, 42], &[248044, 42, 0], &[9, 248319, 7, 0, 42]];
    for _ in 0..=12 {
        for _ in 0..4 {
            let engine = TinyEngine::load(model)?;
            for i in 0..64 {
                let ids = prompts[i % 4];
                let mut req = Request::new(ids, 8);
                req.chunk_size = [1, 3, 8, 512][(i / 4) % 4];
                if i == 32 {
                    ensure(
                        engine.generate(Request::new(&[248320], 1)).is_err(),
                        "invalid token accepted",
                    )?;
                }
                let g = engine.generate(req)?;
                ensure(
                    g.processed == ids.len() + 7 && g.generated_ids.len() == 8,
                    "truncated generation",
                )?;
                let row = (
                    g.generated_ids,
                    g.predictions
                        .iter()
                        .map(|p| p.score.to_bits())
                        .collect::<Vec<_>>(),
                );
                let refs = golden.get_or_insert_with(|| vec![None; 4]);
                let expected = refs[i % 4].get_or_insert_with(|| row.clone());
                ensure(*expected == row, "state leakage or changed output")?;
                requests += 1;
            }
        }
        let (m, h) = resources()?;
        memory.push(m);
        handles.push(h);
    }
    let within = steady(&memory, 32 * 1024 * 1024) && steady(&handles, 4);
    Ok(
        json!({"requests":requests,"loads":52,"invalid":52,"private_bytes":memory,"handles":handles,"within_limits":within,"elapsed_ms":start.elapsed().as_millis()}),
    )
}
fn batch(path: &Path, pin: &str) -> Result<Value> {
    let raw = fs::read(path.join("batch.json"))?;
    ensure(digest(&raw) == pin, "receipt mismatch")?;
    let record: Value = serde_json::from_slice(&raw)?;
    ensure(record["seal_version"] == 2, "unbound seal")?;
    Ok(record)
}
fn coordinate() -> Result<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let base = PathBuf::from(env::var_os("LOCALAPPDATA").ok_or("missing application data")?)
        .join("LayerFerry");
    let mut args = env::args().skip(1);
    let name = args.next().ok_or("provide a fresh run name")?;
    let resume: Vec<_> = args.collect();
    ensure(
        (resume.is_empty() || (resume.len() == 3 && resume[0] == "--resume"))
            && name.starts_with("close-")
            && (7..=40).contains(&name.len())
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
        "invalid run name",
    )?;
    let dir = base.join(name);
    fs::create_dir(&dir)?;
    let python = base.join("ref312/Scripts/python.exe");
    let script = root.join("tests/phase1.py");
    let source = digest(&fs::read(&script)?);
    let refs = if resume.is_empty() {
        dir.join("refs")
    } else {
        let previous = &resume[1];
        ensure(
            previous.starts_with("close-")
                && (7..=40).contains(&previous.len())
                && previous
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid prior run name",
        )?;
        ensure(
            resume[2].len() == 64 && resume[2].bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid reference digest",
        )?;
        base.join(previous).join("refs")
    };
    let candidate = dir.join("candidate");
    let call = |label: &str, dest: &Path, extra: &[&str]| -> Result<(i32, String)> {
        ensure(digest(&fs::read(&script)?) == source, "driver changed")?;
        let mut log = fs::File::create_new(dir.join(format!("{label}.log")))?;
        let output = Command::new(&python)
            .current_dir(root)
            .env("HF_HUB_OFFLINE", "1")
            .arg("-I")
            .arg(&script)
            .arg("--out")
            .arg(dest)
            .args(extra)
            .output()?;
        log.write_all(&output.stdout)?;
        log.write_all(&output.stderr)?;
        log.sync_all()?;
        let rc = output.status.code().ok_or("child failed")?;
        println!("{label} exit {rc}");
        Ok((rc, String::from_utf8(output.stdout)?))
    };
    let pin = if resume.is_empty() {
        let (rc, stdout) = call("prepare", &refs, &["--prepare"])?;
        ensure(rc == 0, "reference preparation failed")?;
        receipt(&stdout, "CHECKPOINT")?
    } else {
        let (rc, _) = call("check-parent", &refs, &["--audit", "--pin", &resume[2]])?;
        ensure(rc == 0, "parent audit failed")?;
        resume[2].clone()
    };
    let before = batch(&refs, &pin)?;
    ensure(
        before["status"] == "PASS" && before["details"]["scope"] == "references",
        "invalid reference checkpoint",
    )?;
    println!("CHECKPOINT {pin}");
    let (rc, text) = call(
        "compare",
        &candidate,
        &[
            "--resume",
            refs.to_str().ok_or("invalid path")?,
            "--pin",
            &pin,
        ],
    )?;
    ensure(matches!(rc, 0 | 1), "candidate did not finish")?;
    let id = receipt(&text, if rc == 0 { "PASS" } else { "FAIL" })?;
    let (audit, _) = call("audit", &candidate, &["--audit", "--pin", &id])?;
    let actual = batch(&candidate, &id)?;
    let detail = &actual["details"];
    ensure(
        detail["parent"]["pin"] == pin
            && detail["key"] == before["details"]["key"]
            && detail["scope"] == "cpu"
            && actual["status"] == if rc == 0 { "PASS" } else { "FAIL" },
        "wrong checkpoint or status",
    )?;
    let count = |name: &str| {
        detail["comparisons"][name]["passed"]
            .as_u64()
            .ok_or("missing count")
    };
    let code = verdict(rc, audit, count("native")?, count("stable")?)?;
    let stress = soak(&root.join("models/Tiny-Qwen4"))?;
    let (last, _) = call("final-audit", &candidate, &["--audit", "--pin", &id])?;
    ensure(
        last == audit && batch(&refs, &pin)? == before && batch(&candidate, &id)? == actual,
        "changed after stress",
    )?;
    let code = code.max(u8::from(stress["within_limits"] != true));
    let result = json!({"version":env!("CARGO_PKG_VERSION"),"coordinator":digest(&fs::read(env::current_exe()?)?),"driver":source,"references":pin,"reference_root":refs,"candidate":id,"exit":code,"gate":detail["gate"],"comparisons":detail["comparisons"],"timing":detail["timing"],"stress":stress});
    let path = dir.join("close.json");
    publish(&path, &result)?;
    println!("{} {}", path.display(), digest(&fs::read(&path)?));
    Ok(code)
}
fn main() -> ExitCode {
    match coordinate() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("INCOMPLETE: {e}");
            ExitCode::from(4)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_summary_floats() {
        let raw = "-0.013590562157332897";
        let n: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(
            n.as_f64().unwrap().to_bits(),
            raw.parse::<f64>().unwrap().to_bits()
        );
    }
    #[test]
    fn strict_receipt() {
        let h = "a".repeat(64);
        let ok = format!("RECHECK PASS 31\nCHECKPOINT {h}\n");
        assert_eq!(receipt(&ok, "CHECKPOINT").unwrap(), h);
        for s in [
            format!("{ok}{ok}"),
            "CHECKPOINT 123".to_owned(),
            format!("CHECKPOINT {}", "Z".repeat(64)),
            format!("PASS {h}"),
        ] {
            assert!(receipt(&s, "CHECKPOINT").is_err());
        }
    }
    #[test]
    fn failed_exit_cannot_be_promoted() {
        assert_eq!(verdict(1, 1, 48, 50).unwrap(), 1);
        assert_eq!(verdict(0, 0, 50, 50).unwrap(), 0);
        for args in [
            (0, 0, 48, 50),
            (1, 0, 48, 50),
            (0, 1, 50, 50),
            (1, 1, 50, 50),
            (0, 0, 51, 50),
            (4, 4, 48, 50),
        ] {
            assert!(verdict(args.0, args.1, args.2, args.3).is_err());
        }
    }
    #[test]
    fn detectable_growth() {
        assert!(steady(&[100, 102, 101, 104], 5));
        assert!(!steady(&[100, 102, 105, 110], 5));
        assert!(!steady(&[], 5));
    }
}
