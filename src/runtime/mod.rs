mod architecture;
mod engine;
pub(crate) mod executor;
#[cfg(feature = "cuda")]
pub(crate) mod mapped;
#[cfg(feature = "cuda")]
pub(crate) mod native;
#[cfg(any(test, feature = "cuda"))]
pub(crate) mod q8_lab;
mod sampler;
#[cfg(any(test, feature = "cuda"))]
pub(crate) mod state_stream;
#[cfg(feature = "cuda")]
pub(crate) mod stations;
#[cfg(feature = "cuda")]
pub(crate) mod z05;
#[cfg(feature = "cuda")]
pub(crate) mod z06;
#[cfg(feature = "cuda")]
pub(crate) mod z07;
pub use engine::TinyEngine;

/// Do not parse user-supplied matrices. Only the frozen Y07 input packet is admitted.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn workstation_norm() -> crate::Result<()> {
    use crate::contract::identity::{hash, hex};
    use std::io::{Read, Write};
    const SIZE: usize = 592832;
    let mut packet = Vec::with_capacity(SIZE + 1);
    std::io::stdin()
        .lock()
        .take((SIZE + 1) as u64)
        .read_to_end(&mut packet)
        .map_err(|e| crate::Error::option("stdin", "Y07 read failed").io(e))?;
    let digest = hex(&hash(&packet));
    if packet.len() != SIZE
        || digest != "a2fd18323acfe6a4be898a30ea9df0e947a5601572e395a5838c2ffa671ff1ed"
    {
        return Err(crate::Error::option("stdin", "unknown Y07 input"));
    }
    let mut engine = TinyEngine::load(
        &std::env::current_dir()
            .map_err(crate::Error::write)?
            .join("models/Tiny-Qwen4"),
    )?;
    let mut report = engine.graph.probe_norm(Some(&packet))?;
    report["receipt"] = serde_json::json!({"model":engine.model_id(),"layout":engine.layout,"input":digest,"ids":[42,59,76,93],"boundary":[0,42,248319],"invalid":248320});
    writeln!(std::io::stdout().lock(), "LFNORM1:{report}").map_err(crate::Error::write)
}
pub use executor::{Generation, Prediction, Request};
