use super::profiles::{PROFILE, SEPARATOR, STOPS};
use crate::contract::identity::{Hash, Value::*};

pub(crate) fn model_id(files: &[Hash; 3], csv: &Hash) -> Hash {
    let settings = List(vec![
        Text(PROFILE),
        Text("fixed_ids"),
        Text("greedy-lowest-id"),
        List(STOPS.map(|id| U64(id.into())).into()),
        U64(SEPARATOR.into()),
        Bool(false),
        Bool(false),
    ])
    .digest();
    let input = List(vec![Bytes(&settings), Null, Null, Null, Bool(false)]).digest();
    let arch = List(vec![
        Text("qwen4_moe_text"),
        Text("tiny-map-v1"),
        Bytes(&files[0]),
        Bytes(csv),
    ])
    .digest();
    let sources = List(
        ["config", "generation", "weights"]
            .iter()
            .zip(files)
            .map(|(name, h)| List(vec![Text(name), Bytes(h)]))
            .collect(),
    );
    List(vec![sources, Bytes(&input), Bytes(&arch)]).digest()
}
pub(crate) fn fp32_layout(id: &Hash) -> Hash {
    List(vec![
        U64(1),
        Text("tiny-fp32-v1"),
        Bytes(id),
        List(vec![]),
        Null,
    ])
    .digest()
}
