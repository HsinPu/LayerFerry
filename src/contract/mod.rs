mod error;
pub(crate) mod event;
pub(crate) mod identity;
mod range;
pub(crate) mod source;
pub use error::{Error, Result};
pub(crate) use event::Clock;
pub(crate) use range::Span;
