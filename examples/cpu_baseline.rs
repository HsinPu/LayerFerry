//! CPU baseline only: load once, fresh request state, no trace or logits export.
use layerferry::{Request, TinyEngine};
use std::{path::Path, time::Instant};
fn main() -> layerferry::Result<()> {
    let start = Instant::now();
    let engine = TinyEngine::load(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/Tiny-Qwen4")
            .as_path(),
    )?;
    let load_ns = start.elapsed().as_nanos() as u64;
    let mut samples = Vec::new();
    for label in ["cold", "warm"] {
        let start = Instant::now();
        let output = engine.generate(Request::new(&[42], 32))?;
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        assert_eq!(output.processed, 32);
        assert_eq!(output.generated_ids.len(), 32);
        assert_eq!(output.backend, "rust-cpu-fp32");
        samples.push(serde_json::json!({"label":label,"elapsed_ns":elapsed_ns,"ids":output.generated_ids,"processed":output.processed}));
    }
    assert_eq!(samples[0]["ids"], samples[1]["ids"]);
    println!(
        "{}",
        serde_json::json!({"version":env!("CARGO_PKG_VERSION"),"pid":std::process::id(),"model":engine.model_id(),"load_ns":load_ns,"samples":samples})
    );
    Ok(())
}
