//! Offline validation and native CPU inference for Tiny Qwen4.
//!
//! [TinyEngine] owns immutable parameters. Each [Request] starts with empty
//! state. Token IDs are consumed exactly as supplied, without a tokenizer.
//!
//! ```no_run
//! use layerferry::{Request, TinyEngine};
//! use std::path::Path;
//!
//! # fn main() -> layerferry::Result<()> {
//! let engine = TinyEngine::load(Path::new(r"D:\models\Tiny-Qwen4"))?;
//! let result = engine.generate(Request::new(&[42], 8))?;
//! assert_eq!(result.generated_ids[0], 14510);
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_op_in_unsafe_fn)]

mod cli;
mod context;
mod contract;
mod cpu;
#[cfg(test)]
mod experts;
mod model;
mod planner;
mod qwen4;
mod runtime;
mod storage;
mod telemetry;

#[cfg(feature = "cuda")]
#[path = "contract/workstation.rs"]
mod workstation_contract;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use workstation_contract::workstation_preview;

pub use cli::entry;
pub use contract::{Error, Result};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use model::y06::workstation_views;
pub use planner::{TinyEvidenceBudget, WeightBudget};
pub use qwen4::{LayerTrace, RowTrace};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::executor::q8_long::workstation_q8_long;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::q8_lab::workstation_q8;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::state_stream::workstation_state;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::workstation_norm;
pub use runtime::{Generation, Prediction, Request, TinyEngine};
