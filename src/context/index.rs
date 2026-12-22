/// Uncompressed per-token KV, plus the QSA index of complete four-token groups.
#[derive(Clone, Default)]
pub(crate) struct Kv {
    pub keys: Vec<[f32; 128]>,
    pub values: Vec<[f32; 128]>,
    pub groups: Vec<[f32; 128]>,
    /// Absolute position and unrotated raw index key; zero to three rows.
    pub partial: Vec<(usize, [f32; 128])>,
}

impl Kv {
    /// Called at ticket boundaries and before consuming the next raw index key.
    pub(crate) fn validate_at(&self, n: usize) -> crate::Result<()> {
        if self.keys.len() != n
            || self.values.len() != n
            || self.groups.len() != n / 4
            || self.partial.len() != n % 4
            || self.partial.iter().map(|(pos, _)| *pos).ne(n - n % 4..n)
        {
            return Err(crate::Error::compute("invalid QSA history span"));
        }
        Ok(())
    }
}
