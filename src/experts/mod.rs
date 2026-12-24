//! Private Tiny, two logical CPU destinations. No CUDA or device transfer claims.
mod dispatch;
mod merge;
mod routes;
#[cfg(test)]
mod tests;

pub(crate) use dispatch::{Batch, Job, Plan, Stamp};
pub(crate) use merge::{Reply, Shared};
pub(crate) use routes::Route;
