use super::{
    profiles::*,
    safetensors::{self, Tensor},
    tiny,
};
use crate::{
    contract::{
        Clock, Error, Result,
        identity::{Hash, hash},
    },
    storage::{Lease, Tracker},
};
use std::path::Path;

pub(crate) struct ModelReader {
    pub(super) files: [Lease; 3],
    pub(super) prefix: Vec<u8>,
    pub(super) configs: [Hash; 2],
    pub(super) tensors: Vec<Tensor>,
}
impl ModelReader {
    pub(crate) fn inspect(dir: &Path, t: &Tracker, clock: &Clock) -> Result<Self> {
        clock.check()?;
        let open = |name: &str| Lease::open(&dir.join(name), t, true);
        let [config, generation, weights] = super::registry::SOURCE;
        let files = [open(config)?, open(generation)?, open(weights)?];
        for (i, file) in files.iter().enumerate() {
            if files[..i].iter().any(|p| p.id == file.id) {
                return Err(Error::mismatch("duplicate physical source"));
            }
        }
        let c = files[0].small(65536, clock)?;
        let g = files[1].small(65536, clock)?;
        tiny::config(&c, &g)?;
        let w = &files[2];
        if w.len < 8 {
            return Err(Error::model("INVALID_HEADER", "missing header length"));
        }
        let mut start = [0; 8];
        w.read_at(0, &mut start, clock)?;
        let n = safetensors::header_len(&start, w.len)?;
        let mut prefix = vec![0; 8 + n];
        prefix[..8].copy_from_slice(&start);
        w.read_at(8, &mut prefix[8..], clock)?;
        let tensors = safetensors::directory(&prefix[8..], w.len)?;
        tiny::check_geometry(&tensors)?;
        if n != 52592 || files.iter().zip(FILES).any(|(f, (len, _))| f.len != len) {
            return Err(Error::mismatch("wrong header or file length"));
        }
        Ok(Self {
            files,
            prefix,
            tensors,
            configs: [hash(&c), hash(&g)],
        })
    }
}
