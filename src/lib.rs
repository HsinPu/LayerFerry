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
#[cfg(any(test, feature = "cuda"))]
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
pub use cpu::qsa::compat::workstation_qsa_replay;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use model::y06::workstation_views;
pub use planner::{TinyEvidenceBudget, WeightBudget};
pub use qwen4::{LayerTrace, RowTrace};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::executor::native_window::workstation_window;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::executor::q8_long::{workstation_q8_long, workstation_window_q8};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::executor::rows::workstation_rows;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::mapped::workstation_mapped;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::native::{workstation_native, workstation_window_tail};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::q8_lab::workstation_q8;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::state_stream::workstation_state;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_gdn;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_hc;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_head;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_moe;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_ple;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_qsa;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_rope;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::stations::workstation_stops;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::workstation_norm;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::z05::workstation_z05;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::z06::workstation_z06;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::z07::workstation_z07;
pub use runtime::{Generation, Prediction, Request, TinyEngine};
