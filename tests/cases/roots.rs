use crate::fixtures::Scratch;
use std::fs;
#[test]
fn invalid_cli_does_not_read_weights() {
    let t = Scratch::new();
    for args in [
        vec!["--ids", "-1"],
        vec!["--ids", "248320"],
        vec!["--ids", "42", "--chunk-size", "0"],
        vec!["--ids", "42", "--ids", "7"],
        vec!["--ids", "42", "--max-new-tokens", "129"],
        vec!["--ids", "42", "--gpu"],
        vec!["--ids", "42", "--models-root", "x", "--model-dir", "y"],
    ] {
        let a = [&["tiny", "infer"][..], &args[..]].concat();
        let err = t.run(&a, 2);
        assert_eq!(err["category"], "INPUT");
        assert!(err["inner_exit"].is_null());
    }
    for dir in [r"C:\a\..\b", r"C:\folder\NUL", r"C:\root:x", "relative"] {
        let e = t.run(&["tiny", "infer", "--ids", "42", "--model-dir", dir], 2);
        assert_eq!(e["code"], "INVALID_MODEL_PATH")
    }
}
#[test]
fn portable_requires_marker_and_prefers_explicit_root() {
    let t = Scratch::new();
    let exe = t.executable();
    let args = ["tiny", "infer", "--ids", "42"];
    assert_eq!(t.invoke(&exe, &args, 2)["code"], "INVALID_MODEL_PATH");
    let marker = t.dir.join("layerferry.portable");
    fs::write(&marker, "corrupt").unwrap();
    assert_eq!(t.invoke(&exe, &args, 2)["code"], "INVALID_MODEL_PATH");
    fs::write(&marker, "layerferry-portable-v1\n").unwrap();
    let fake = t.dir.join("models/Tiny-Qwen4");
    fs::create_dir_all(&fake).unwrap();
    for item in ["config.json", "generation_config.json", "model.safetensors"] {
        fs::write(fake.join(item), [0]).unwrap();
    }
    assert_eq!(t.invoke(&exe, &args, 1)["code"], "INVALID_HEADER");
    let root = t.dir.join("另一組 模型");
    let missing = t.invoke(
        &exe,
        &[
            "tiny",
            "infer",
            "--ids",
            "42",
            "--models-root",
            root.to_str().unwrap(),
        ],
        3,
    );
    assert_eq!(missing["code"], "ROOT_NOT_FOUND");
    assert!(!root.exists());
    fs::create_dir(&root).unwrap();
    let err = t.invoke(
        &exe,
        &[
            "tiny",
            "infer",
            "--ids",
            "42",
            "--models-root",
            root.to_str().unwrap(),
        ],
        3,
    );
    assert_eq!(err["code"], "MODEL_NOT_FOUND");
    assert!(!root.join("Tiny-Qwen4").exists());
}
