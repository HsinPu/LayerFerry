#[derive(Clone)]
pub(crate) struct Recurrent {
    pub conv: Vec<[f32; 512]>,
    pub memory: Vec<f32>,
}
impl Default for Recurrent {
    fn default() -> Self {
        Self {
            conv: vec![[0.; 512]; 3],
            memory: vec![0.; 8 * 32 * 32],
        }
    }
}
