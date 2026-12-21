//! Opt-in integration tests. The offline target has no dependency on model files.
#[path = "support/fixtures.rs"]
mod fixtures;

use fixtures::Scratch;
use layerferry::{Request, TinyEngine};
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
};

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/Tiny-Qwen4")
}

#[test]
#[ignore = "requires the three pinned Tiny files"]
fn full_vocabulary_and_ple() {
    let engine = TinyEngine::load(&model_dir()).unwrap();
    assert_eq!(
        engine.model_id(),
        "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"
    );
    let one = engine.generate(Request::new(&[42], 0)).unwrap();
    assert_eq!(
        one.quant_layout_digest,
        "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9"
    );
    assert_eq!(one.weights.text_source_bytes, 9_860_312);
    assert_eq!(one.weights.fp32_bytes, 19_683_200);
    assert_eq!(one.weights.ple_bf16_bytes, 18_432);
    assert_eq!(one.weights.index_i64_bytes, 280);
    assert_eq!(one.weights.resident_bytes, 19_701_912);
    assert_eq!(one.logits.len(), 248320);
    assert!(one.logits.iter().all(|x| x.is_finite()));
    assert!(one.generated_ids.is_empty());
    assert_eq!(
        (one.forwards, one.processed, one.stop_reason),
        (1, 1, "observe")
    );
    assert_eq!(one.predictions[0].id, 14510);
    assert!((one.logits[14510] - 0.13725555).abs() < 1e-5);
    let ple = engine
        .generate(Request {
            ids: &[7, 0, 42],
            chunk_size: 2,
            max_new_tokens: 0,
            trace: true,
        })
        .unwrap();
    assert_eq!((ple.forwards, ple.processed), (2, 3));
    let trace = ple.trace.unwrap();
    assert_eq!(
        trace.ple_rows,
        [
            190, 862, 1286, 1954, 2348, 3164, 3609, 4103, 4777, 5511, 6116, 6608, 6868, 7490, 8320,
            9125
        ]
    );
    assert_eq!(trace.layers.len(), 8);
    assert_eq!(
        trace
            .layers
            .iter()
            .filter(|l| l.selected_rows.is_some())
            .count(),
        2
    );
    assert_eq!(
        engine.generate(Request::new(&[42], 0)).unwrap().logits,
        one.logits
    );
}

#[test]
#[ignore = "requires the three pinned Tiny files"]
fn generated_tokens_and_final_state_are_chunk_invariant() {
    let engine = TinyEngine::load(&model_dir()).unwrap();
    let prompt: Vec<u32> = (0..32).map(|i| 17 * i + 42).collect();
    let mut first = None;
    for (chunk, forwards) in [(8, 11), (1, 39), (4, 15), (32, 8)] {
        let r = engine
            .generate(Request {
                ids: &prompt,
                max_new_tokens: 8,
                chunk_size: chunk,
                trace: true,
            })
            .unwrap();
        assert_eq!(
            r.generated_ids,
            [218014, 93142, 19462, 1289, 100491, 113844, 60881, 222536]
        );
        assert_eq!(
            (r.processed, r.forwards, r.stop_reason),
            (39, forwards, "length")
        );
        assert_eq!(r.trace.unwrap().position, 38);
        if let Some(ref scores) = first {
            assert_eq!(scores, &r.logits)
        } else {
            first = Some(r.logits)
        }
    }
    let r = engine.generate(Request::new(&[42], 8)).unwrap();
    assert_eq!(
        r.generated_ids,
        [
            14510, 147909, 106987, 195814, 183478, 130744, 195814, 216620
        ]
    );
}

#[test]
#[ignore = "requires the three pinned Tiny files"]
fn long_greedy_matches_the_independent_cpu_sequence() {
    use sha2::{Digest, Sha256};
    let engine = TinyEngine::load(&model_dir()).unwrap();
    let ids: Vec<u32> = (0..4096).map(|i| (17 * i + 42) % 8192).collect();
    let r = engine
        .generate(Request {
            ids: &ids,
            chunk_size: 512,
            max_new_tokens: 128,
            trace: true,
        })
        .unwrap();
    assert_eq!(
        (r.forwards, r.processed, r.stop_reason),
        (135, 4223, "length")
    );
    assert_eq!(r.trace.unwrap().position, 4222);
    assert_eq!(r.generated_ids.len(), 128);
    assert_eq!(r.predictions.len(), 128);
    let mut hash = Sha256::new();
    for (step, (id, pred)) in r.generated_ids.iter().zip(&r.predictions).enumerate() {
        assert_eq!((*id, 4095 + step), (pred.id, pred.position));
        hash.update(id.to_le_bytes());
    }
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "154a0f873d6226560f4dc2dd89882a3323db59b035bb0ceaec2d3f6fc78d06aa"
    );
}

#[test]
#[ignore = "requires the three pinned Tiny files"]
fn portable_copy_and_same_length_corruption() {
    let t = Scratch::new();
    let exe = t.executable();
    fs::write(
        t.dir.join("layerferry.portable"),
        b"layerferry-portable-v1\n",
    )
    .unwrap();
    let root = t.dir.join("models");
    let copy = root.join("Tiny-Qwen4");
    fs::create_dir_all(&copy).unwrap();
    for name in ["config.json", "generation_config.json", "model.safetensors"] {
        fs::copy(model_dir().join(name), copy.join(name)).unwrap();
    }
    let sample = ["tiny", "infer", "--ids", "42", "--max-new-tokens", "1"];
    let portable = t.invoke(&exe, &sample, 0);
    assert_eq!(portable, t.run(&sample, 0));
    let suite = t.suite();
    let csv = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/tiny-qwen4-tensors.csv"),
    )
    .unwrap();
    fs::write(
        t.dir.join("fake.csv"),
        csv.replace("\r\n", "\n").replace('\n', "\r\n"),
    )
    .unwrap();
    let run = |name: &str, code| {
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
                t.dir.join(name).to_str().unwrap(),
            ],
            code,
        )
    };
    let good = run("before", 0);
    assert_eq!(good["result"]["model_id"], portable["model_id"]);
    let path = copy.join("model.safetensors");
    let original = fs::read(&path).unwrap();
    let patch = |offset: usize, bytes: &[u8]| {
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(offset as u64)).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    };
    patch(52880, &[original[52880] ^ 1]);
    let failed = run("corrupt", 1);
    assert_eq!(failed["result"]["error"]["code"], "DIGEST_MISMATCH");
    assert!(failed["result"]["model_id"].is_null());
    assert_eq!(t.invoke(&exe, &sample, 1)["code"], "DIGEST_MISMATCH");
    patch(52880, &original[52880..52881]);
    let needle = b"[248320,8]";
    let index = original[..52600]
        .windows(needle.len())
        .position(|s| s == needle)
        .unwrap();
    patch(index, b"[8,248320]");
    assert_eq!(run("axes", 1)["result"]["error"]["code"], "SHARD_MISMATCH");
    assert_eq!(portable, t.run(&sample, 0));
}
