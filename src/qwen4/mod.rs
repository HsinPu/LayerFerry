mod forward;
mod gdn;
mod graph;
mod hc;
mod moe;
mod output;
mod ple;
mod qsa;
pub use forward::{LayerTrace, RowTrace};
pub(crate) use graph::Qwen4Graph;

/// Per-module namespace within an already verified text graph.
struct Params<'a, 'b> {
    w: &'a mut crate::model::Weights<'b>,
    prefix: String,
}
impl<'a, 'b> Params<'a, 'b> {
    fn new(w: &'a mut crate::model::Weights<'b>, prefix: impl Into<String>) -> Self {
        Self {
            w,
            prefix: prefix.into(),
        }
    }
    fn tensor(&mut self, name: &str, shape: &[u64]) -> crate::Result<Vec<f32>> {
        self.w.floats(&format!("{}.{}", self.prefix, name), shape)
    }
    fn weight(&mut self, name: &str, shape: &[u64]) -> crate::Result<Vec<f32>> {
        self.tensor(&format!("{name}.weight"), shape)
    }
    fn gamma(&mut self, name: &str, len: u64) -> crate::Result<Vec<f32>> {
        let mut gamma = self.weight(name, &[len])?;
        for x in &mut gamma {
            *x += 1.
        }
        Ok(gamma)
    }
}
