/// Uncompressed per-token KV, plus the QSA index of complete four-token groups.
#[derive(Clone)]
pub(crate) struct Kv {
    pub keys: Vec<[f32; 128]>,
    pub values: Vec<[f32; 128]>,
    pub groups: Vec<[f32; 128]>,
    pub partial: [f32; 128],
}
impl Default for Kv {
    fn default() -> Self {
        Self {
            keys: vec![],
            values: vec![],
            groups: vec![],
            partial: [0.; 128],
        }
    }
}
