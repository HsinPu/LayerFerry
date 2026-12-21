use crate::fixtures::Scratch;
use std::fs;

#[test]
fn bad_suite_precedes_bad_destination() {
    let t = Scratch::new();
    let suite = t.suite();
    let args = [
        "test",
        "tiny",
        "verify",
        "--suite",
        suite.to_str().unwrap(),
        "--out",
        "relative",
    ];
    let valid = fs::read_to_string(&suite).unwrap();
    for key in ["scope", "unknown", "expected_sha256", r"sc\u006fpe"] {
        fs::write(&suite, format!(r#"{{"{key}":"verify",{}"#, &valid[1..])).unwrap();
        let error = t.run(&args, 2);
        assert_eq!(error["code"], "OPTION_CONFLICT");
        assert_eq!(error["argument"], "--suite");
        assert!(error["suite_id"].is_null());
        assert!(!error.to_string().contains("lf-test-"));
    }
    fs::write(&suite, valid).unwrap();
    assert_eq!(t.run(&args, 2)["code"], "INVALID_OUTPUT_PATH");
    assert!(!t.dir.join("relative").exists());
}

#[test]
fn failed_verify_is_sealed_without_any_success_or_retry_overwrite() {
    let t = Scratch::new();
    let root = t.dir.join("empty");
    fs::create_dir(&root).unwrap();
    let out = t.dir.join("proof");
    let suite = t.suite();
    let verify = |path: &str, code| {
        t.run(
            &[
                "test",
                "tiny",
                "verify",
                "--suite",
                suite.to_str().unwrap(),
                "--models-root",
                root.to_str().unwrap(),
                "--out",
                path,
            ],
            code,
        )
    };
    let blocked = verify(out.to_str().unwrap(), 3);
    assert_eq!(blocked["result"]["status"], "BLOCKED");
    assert!(blocked["result"]["model_id"].is_null());
    assert!(
        blocked["result"]["cleanup"]
            .as_object()
            .unwrap()
            .values()
            .all(|v| v == 0)
    );
    let variant = out
        .join(blocked["suite_id"].as_str().unwrap())
        .join("tiny-verify/source");
    let batch = variant
        .join("batches")
        .join(blocked["batch_id"].as_str().unwrap())
        .join("batch.complete.json");
    let seal = fs::read(&batch).unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&seal).unwrap()["status"],
        "BLOCKED"
    );
    assert_eq!(
        verify(out.to_str().unwrap(), 2)["code"],
        "INVALID_OUTPUT_PATH"
    );
    assert_eq!(fs::read(&batch).unwrap(), seal);
    let nested = root.join("evidence");
    assert_eq!(
        verify(nested.to_str().unwrap(), 2)["code"],
        "INVALID_OUTPUT_PATH"
    );
    assert!(!nested.exists());
}
