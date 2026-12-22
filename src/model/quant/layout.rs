//! K08: only the pinned eight routed down tensors, in layer order.
use crate::{
    Error, Result,
    contract::identity::{Hash, Value::*, hex},
};
pub(crate) const LAYER_BYTES: usize = 32 * 8 * 4 * 34;
pub(crate) const CODES: &str = "2c846454d92416e2ee74b4daeabe91311ff12136b5b6671c935df306446bb954";
pub(crate) const MIXED: &str = "93970b45353bb938341db0f3f373790b6da888dbc80f886c88d9b1c4a5122b1b";

pub(crate) fn source(layer: usize) -> String {
    format!("model.language_model.layers.{layer}.mlp.experts.down_proj")
}

pub(crate) fn verified(id: &Hash, codes: &Hash) -> Result<String> {
    if hex(codes) != CODES {
        return Err(Error::mismatch("Y11 down code digest"));
    }
    let names: Vec<_> = (0..8).map(source).collect();
    let entries = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            List(vec![
                U64(i as u64),
                Text(name),
                List(vec![U64(32), U64(8), U64(128)]),
                U64(32),
                U64(34),
                U64(136),
                U64(1088),
                U64(LAYER_BYTES as u64),
            ])
        })
        .collect();
    let desc = List(vec![
        U64(1),
        Text("tiny-down-q8-0-v1"),
        Bytes(id),
        List(entries),
        Bytes(codes),
    ]);
    if desc.encoded_len() != 2135 {
        return Err(Error::mismatch("K08 descriptor length"));
    }
    let digest = hex(&desc.digest());
    if digest != MIXED {
        return Err(Error::mismatch("K08 model or layout"));
    }
    Ok(digest)
}
