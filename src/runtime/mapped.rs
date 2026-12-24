//! Workstation-only, in-memory post-load controls. No writable model files.
use crate::{Error, Result};
use std::io::Write;
#[doc(hidden)]
pub fn workstation_mapped() -> Result<()> {
    let mut e = super::stations::load()?;
    let x = std::array::from_fn(|i| (((37 * i + 11) % 127) as f32 - 63.) / 64.);
    let mut cases = Vec::new();
    for layer in 0..8 {
        for id in [0, 31] {
            cases.push(e.graph.mapped_expert(layer, id, &x)?);
        }
    }
    let ple = e.graph.mapped_ple();
    let retry = e.generate(super::executor::Request::new(&[42], 1))?;
    writeln!(std::io::stdout().lock(),"{}",serde_json::json!({"model":e.model_id(),"cases":cases,"ple":ple,"retry":retry.generated_ids})).map_err(Error::write)
}
