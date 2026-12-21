use crate::{
    contract::{Error, Result, Span, source},
    storage::CHUNK,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    BF16,
    I64,
}
impl Kind {
    fn width(self) -> u64 {
        match self {
            Self::BF16 => 2,
            Self::I64 => 8,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    dtype: Kind,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}
#[derive(Debug)]
pub(super) struct Tensor {
    pub name: String,
    pub kind: Kind,
    pub shape: Vec<u64>,
    pub span: Span,
}
fn invalid() -> Error {
    Error::model("INVALID_HEADER", "invalid Safetensors directory")
}
pub(super) fn header_len(prefix: &[u8], file_size: u64) -> Result<usize> {
    let n = u64::from_le_bytes(prefix.try_into().map_err(|_| invalid())?);
    if n > CHUNK as u64 {
        return Err(Error::model(
            "LIMIT_EXCEEDED",
            "Safetensors header exceeds 1 MiB",
        ));
    }
    if n == 0 || 8 + n > file_size {
        return Err(invalid());
    }
    Ok(n as usize)
}
pub(super) fn directory(data: &[u8], file_size: u64) -> Result<Vec<Tensor>> {
    if data.first() != Some(&b'{') || data.len() > CHUNK {
        return Err(invalid());
    }
    let Value::Object(entries) = source::parse(data).map_err(|_| invalid())? else {
        return Err(invalid());
    };
    let base = 8 + data.len() as u64;
    let range = || {
        Error::model(
            "INVALID_RANGE",
            "invalid data offset or incomplete coverage",
        )
    };
    let mut tensors = Vec::new();
    for (name, value) in entries {
        if name == "__metadata__" {
            if !value
                .as_object()
                .is_some_and(|m| m.values().all(Value::is_string))
            {
                return Err(invalid());
            }
            continue;
        }
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.'))
        {
            return Err(invalid());
        }
        let Metadata {
            dtype,
            shape,
            data_offsets: [lo, hi],
        } = serde_json::from_value(value).map_err(|_| invalid())?;
        if tensors.len() >= 1024 || shape.len() > 8 {
            return Err(Error::model("LIMIT_EXCEEDED", "tensor or rank limit"));
        }
        let span = Span::checked(
            base.checked_add(lo).ok_or_else(range)?,
            base.checked_add(hi).ok_or_else(range)?,
            file_size,
        )?;
        if span.bytes() != Span::length(&shape, dtype.width())? {
            return Err(range());
        }
        tensors.push(Tensor {
            name,
            kind: dtype,
            shape,
            span,
        });
    }
    tensors.sort_unstable_by_key(|x| x.span.start);
    let mut cursor = base;
    for t in &tensors {
        if t.span.start != cursor {
            return Err(range());
        }
        cursor = t.span.end;
    }
    if tensors.is_empty() || cursor != file_size {
        return Err(range());
    }
    Ok(tensors)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::identity::{hash, hex};
    #[test]
    fn documented_84_byte_file() {
        let mut data = 64u64.to_le_bytes().to_vec();
        data.extend(br#"{"x":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}      "#);
        data.extend([0, 0, 128, 63, 0, 192, 64, 64, 128, 64, 160, 64]);
        assert_eq!(
            hex(&hash(&data)),
            "242459fb73255f67499f6dd511f53ad94dc892179faa54bb9de0285314b033c9"
        );
        let n = header_len(&data[..8], data.len() as u64).unwrap();
        let t = directory(&data[8..8 + n], 84).unwrap();
        assert_eq!(t[0].span, Span { start: 72, end: 84 });
        assert_eq!(
            hex(&hash(&data[72..])),
            "29ae0068bf4492cc6538b64ac925ee19a2d10e7ae065b1f22a37f0d3215a91a9"
        );
        data[83] = 0;
        assert_ne!(
            hex(&hash(&data[72..])),
            "29ae0068bf4492cc6538b64ac925ee19a2d10e7ae065b1f22a37f0d3215a91a9"
        );
    }
    #[test]
    fn reject_truncation_overlap_holes_and_overflow() {
        assert_eq!(header_len(&[0; 7], 8).unwrap_err().code, "INVALID_HEADER");
        assert_eq!(header_len(&[255; 8], 8).unwrap_err().code, "LIMIT_EXCEEDED");
        for (n, offset) in [(4, 1), (5, 3), (3, 2), (5, 2)] {
            let h = format!(
                r#"{{"a":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}},"b":{{"dtype":"BF16","shape":[1],"data_offsets":[{offset},{}]}}}}"#,
                offset + 2
            );
            assert_eq!(
                directory(h.as_bytes(), 8 + h.len() as u64 + n)
                    .unwrap_err()
                    .code,
                "INVALID_RANGE"
            )
        }
        let h = br#"{"a":{"dtype":"I64","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#;
        assert_eq!(
            directory(h, h.len() as u64 + 16).unwrap_err().code,
            "INVALID_RANGE"
        );
        for h in [br#"{"a":null,"\u0061":null}"#.as_slice(), b"{\xff}", b"[]"] {
            assert_eq!(directory(h, 99).unwrap_err().code, "INVALID_HEADER");
        }
    }
}
