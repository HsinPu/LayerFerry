//! Y11 workstation CPU: fixed replay, autoregressive decode, FP32 replay control.
use super::{observation::Case, *};
use crate::runtime::q8_lab::floats;
use serde_json::json;
use std::io::Write;

fn emit(mode: &str, row: &RowTrace, logits: &[f32]) -> Result<()> {
    if row.layers.len() != 8 || logits.len() != VOCAB {
        return Err(Error::compute("incomplete Y11 observation"));
    }
    writeln!(
        std::io::stdout().lock(),
        "LFROW:{}",
        json!({"mode":mode,"trace":row,"logits":floats(logits)})
    )
    .map_err(Error::write)
}

fn sequence(engine: &TinyEngine, mode: &str, ids: &[u32], window: bool) -> Result<()> {
    let greedy = mode == "greedy";
    let req = Request {
        chunk_size: 512,
        trace: true,
        ..Request::new(&ids[..4096], if greedy { 128 } else { 0 })
    };
    let mut rows = 0;
    let mut status = Ok(());
    let mut watch = |trace: &RowTrace, scores: &[f32]| {
        if status.is_ok() {
            status = if trace.position == 4095 + rows {
                emit(mode, trace, scores)
            } else {
                Err(Error::compute("invalid Y11 position"))
            };
        }
        rows += 1;
    };
    let mut case = Case {
        capacity: 4224,
        watch: Some(&mut watch),
        forced: if greedy { &[] } else { &ids[4096..] },
        ..Case::default()
    };
    let result = engine.execute_window(req, Some(&mut case), window)?;
    if (
        result.processed,
        result.forwards,
        result.predictions.len(),
        case.observations.len(),
    ) != (4223, 135, 128, 135)
        || result.quant_layout_digest != engine.layout
        || !result
            .predictions
            .iter()
            .map(|p| (p.position, p.id, p.score))
            .eq(case.observations[7..].iter().copied())
        || (case.emitted, case.tail)
            != if greedy {
                (0, None)
            } else {
                (128, Some(ids[4223]))
            }
    {
        return Err(Error::compute("incomplete Y11 sequence"));
    }
    let end = json!({"mode":mode,"model":result.model_id,"layout":result.quant_layout_digest,"processed":result.processed,"forwards":result.forwards,"chunk":req.chunk_size,"stop":result.stop_reason,"generated":result.generated_ids,"predictions":result.predictions,"forced":case.forced,"tail":case.tail});
    status?;
    if rows != 128 {
        return Err(Error::compute("missing Y11 predictions"));
    }
    writeln!(std::io::stdout().lock(), "LFEND:{end}").map_err(Error::write)
}

fn run(window: bool) -> Result<()> {
    let root = std::env::current_dir()
        .map_err(Error::write)?
        .join("models/Tiny-Qwen4");
    let mut mixed = TinyEngine::load(&root)?;
    mixed.enable_q8()?;
    let ids: Vec<_> = (0..4224).map(|i| (17 * i + 42) % 8192).collect();
    for n in [256, 257, 2051, 2052, 2053] {
        let out = mixed.execute_window(
            Request {
                chunk_size: 512,
                trace: true,
                ..Request::new(&ids[..n], 0)
            },
            None,
            window,
        )?;
        let trace = out
            .trace
            .ok_or_else(|| Error::compute("missing Y11 prefix"))?;
        if (out.processed, out.forwards, trace.position) != (n, n.div_ceil(512), n - 1) {
            return Err(Error::compute("bad Y11 prefix"));
        }
        emit("prefix", &trace, &out.logits)?;
    }
    sequence(&mixed, "force", &ids, window)?;
    sequence(&mixed, "greedy", &ids, window)?;
    drop(mixed);
    sequence(&TinyEngine::load(&root)?, "control", &ids, window)
}

#[doc(hidden)]
pub fn workstation_q8_long() -> Result<()> {
    run(false)
}

#[doc(hidden)]
pub fn workstation_window_q8() -> Result<()> {
    run(true)
}
