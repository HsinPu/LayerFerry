use super::{
    VerifiedModel, inventory,
    safetensors::{Kind, Tensor},
    tiny::SHARD,
};
use crate::{
    contract::{
        Clock, Error, Result,
        identity::{hash, hex},
    },
    storage::{CHUNK, Lease},
};
use std::collections::BTreeMap;

pub(crate) enum StorageClass {
    Expand,
    Lookup,
    Index,
    Inactive,
}
impl VerifiedModel {
    pub(crate) fn payloads(&self) -> impl Iterator<Item = (StorageClass, u64)> + '_ {
        self.tensors.iter().map(|t| {
            // Only the pinned release can reach this view. Every family was
            // checked by inventory::role and bound by the inventory digest.
            let class = if t.name.starts_with("model.visual.") || t.name.starts_with("mtp.") {
                StorageClass::Inactive
            } else if t.kind == Kind::I64 {
                StorageClass::Index
            } else if t.name.starts_with(SHARD) {
                StorageClass::Lookup
            } else {
                StorageClass::Expand
            };
            (class, t.span.bytes())
        })
    }
}

/// Every active key is removed exactly once. The header digest and inventory
/// bind axis order as well as length, before any data can become executable.
pub(crate) struct Weights<'a> {
    #[cfg(feature = "cuda")]
    pub(super) audit: Option<&'a mut Vec<serde_json::Value>>,
    file: &'a Lease,
    remaining: BTreeMap<&'a str, &'a Tensor>,
    clock: &'a Clock,
    available: u64,
}
impl<'a> Weights<'a> {
    pub fn new(model: &'a VerifiedModel, clock: &'a Clock, available: u64) -> Result<Self> {
        let mut remaining = BTreeMap::new();
        for t in &model.tensors {
            if inventory::role(&t.name)? == "text" {
                remaining.insert(t.name.as_str(), t);
            }
        }
        if remaining.len() != 334 {
            return Err(Error::mismatch("text tensor count"));
        }
        Ok(Self {
            #[cfg(feature = "cuda")]
            audit: None,
            file: &model.files[2],
            remaining,
            clock,
            available,
        })
    }
    fn take(&mut self, name: &str, kind: Kind, shape: &[u64]) -> Result<&'a Tensor> {
        self.remaining
            .remove(name)
            .filter(|t| t.kind == kind && t.shape == shape)
            .ok_or_else(|| Error::mismatch(format!("missing, repeated or incompatible {name}")))
    }
    fn reserve(&mut self, n: u64) -> Result<()> {
        self.available = self
            .available
            .checked_sub(n)
            .ok_or_else(|| Error::mismatch("unplanned weight bytes"))?;
        Ok(())
    }
    pub fn floats(&mut self, name: &str, shape: &[u64]) -> Result<Vec<f32>> {
        let t = self.take(name, Kind::BF16, shape)?;
        self.reserve(
            t.span
                .bytes()
                .checked_mul(2)
                .ok_or_else(|| Error::mismatch("FP32 size overflow"))?,
        )?;
        let mut out = Vec::with_capacity(t.span.bytes() as usize / 2);
        let mut chunk = vec![0; CHUNK.min(t.span.bytes() as usize)];
        let mut off = t.span.start;
        while off < t.span.end {
            let n = (t.span.end - off).min(chunk.len() as u64) as usize;
            self.file.read_at(off, &mut chunk[..n], self.clock)?;
            out.extend(
                chunk[..n]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16(u16::from_le_bytes([b[0], b[1]]))),
            );
            off += n as u64;
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(Error::nonfinite(format!("invalid weight {name}")));
        }
        #[cfg(feature = "cuda")]
        if let Some(log) = self.audit.as_mut() {
            super::y06::expanded(log, t, &out)?;
        }
        Ok(out)
    }
    pub fn integers<const N: usize>(&mut self, name: &str) -> Result<[i64; N]> {
        let t = self.take(name, Kind::I64, &[N as u64])?;
        self.reserve(t.span.bytes())?;
        let mut bytes = vec![0; N * 8];
        self.file.read_at(t.span.start, &mut bytes, self.clock)?;
        #[cfg(feature = "cuda")]
        if let Some(log) = self.audit.as_mut() {
            super::y06::record(log, t, &bytes, 8, 0)?;
        }
        Ok(std::array::from_fn(|i| {
            i64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap())
        }))
    }
    pub fn table(&mut self) -> Result<Vec<u16>> {
        self.reserve(128 * 144)?;
        let mut rows = vec![0u8; 128 * 144];
        for (i, part) in rows.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            let t = self.take(&format!("{SHARD}{i}.weight"), Kind::BF16, &[72, 1])?;
            self.file.read_at(t.span.start, part, self.clock)?;
            #[cfg(feature = "cuda")]
            if let Some(log) = self.audit.as_mut() {
                super::y06::record(log, t, part, 2, i * 144)?;
            }
        }
        if hex(&hash(&rows)) != "bb517bb5ec8c5f07cb098fc6915df0a071901fa69bd9753781692676f6fa9a15" {
            return Err(Error::mismatch("numeric PLE shard order"));
        }
        Ok(rows
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect())
    }
    pub fn finish(self) -> Result<()> {
        if let Some((k, _)) = self.remaining.first_key_value() {
            return Err(Error::mismatch(format!("unused key {k}")));
        }
        if self.available != 0 {
            return Err(Error::mismatch("unconsumed weight budget"));
        }
        self.file.recheck()
    }
}
pub(crate) fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
mod tests {
    #[test]
    fn bf16_expansion() {
        for i in 0..=u16::MAX {
            assert_eq!(super::bf16(i).to_bits(), (i as u32) << 16)
        }
    }
}
