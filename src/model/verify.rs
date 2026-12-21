use super::{ModelReader, identity, inventory, profiles::*, safetensors::Tensor};
use crate::{
    contract::{
        Clock, Error, Result,
        identity::{Hash, hex},
    },
    storage::{CHUNK, Lease},
};
use sha2::{Digest, Sha256};

/// Only verification can construct this capability. Keep the exact open files alive.
pub(crate) struct VerifiedModel {
    pub(super) files: [Lease; 3],
    pub(super) tensors: Vec<Tensor>,
    pub inventory: String,
    pub hashes: [Hash; 3],
    pub id: Hash,
}
impl ModelReader {
    pub(crate) fn verify(
        self,
        inventory_bytes: Option<&[u8]>,
        clock: &Clock,
    ) -> Result<VerifiedModel> {
        let mut total = Sha256::new();
        total.update(&self.prefix);
        let mut inventory = inventory::HEADER.to_owned();
        let mut buf = vec![0; CHUNK];
        for t in &self.tensors {
            let mut digest = Sha256::new();
            let mut pos = t.span.start;
            while pos < t.span.end {
                let n = (t.span.end - pos).min(CHUNK as u64) as usize;
                self.files[2].read_at(pos, &mut buf[..n], clock)?;
                total.update(&buf[..n]);
                digest.update(&buf[..n]);
                pos += n as u64;
            }
            inventory::row(&mut inventory, t, &digest.finalize().into())?;
        }
        for file in &self.files {
            file.recheck()?;
        }
        let hashes = [self.configs[0], self.configs[1], total.finalize().into()];
        let csv = inventory::compare(&inventory, inventory_bytes)?;
        for (i, (h, (_, expected))) in hashes.iter().zip(FILES).enumerate() {
            if hex(h) != expected {
                return Err(Error::model(
                    "DIGEST_MISMATCH",
                    format!("source {i} SHA-256"),
                ));
            }
        }
        let id = identity::model_id(&hashes, &csv);
        if hex(&id) != MODEL_ID {
            return Err(Error::model("DIGEST_MISMATCH", "model identity"));
        }
        clock.check()?;
        Ok(VerifiedModel {
            files: self.files,
            tensors: self.tensors,
            inventory,
            hashes,
            id,
        })
    }
}
impl VerifiedModel {
    pub(crate) fn layout(&self) -> Hash {
        identity::fp32_layout(&self.id)
    }
}
