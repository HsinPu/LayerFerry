use sha2::{Digest, Sha256};
pub(crate) type Hash = [u8; 32];
pub(crate) fn hash(data: &[u8]) -> Hash {
    Sha256::digest(data).into()
}
pub(crate) fn hex(data: &Hash) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for v in data {
        write!(s, "{v:02x}").expect("write to String")
    }
    s
}

/// N09 typed canonical encoding. Only digests and small descriptors live here.
pub(crate) enum Value<'a> {
    Null,
    Bool(bool),
    U64(u64),
    Text(&'a str),
    Bytes(&'a [u8]),
    List(Vec<Self>),
    Dict(std::collections::BTreeMap<&'a str, Self>),
}
impl Value<'_> {
    pub fn digest(&self) -> Hash {
        let mut data = vec![];
        self.encode(&mut data);
        hash(&data)
    }
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn encoded_len(&self) -> usize {
        let mut buf = Vec::new();
        self.encode(&mut buf);
        buf.len()
    }
    fn encode(&self, out: &mut Vec<u8>) {
        use Value::*;
        out.push(match self {
            Null => 0,
            Bool(_) => 1,
            U64(_) => 2,
            Text(_) => 4,
            Bytes(_) => 5,
            List(_) => 7,
            Dict(_) => 8,
        });
        let at = out.len();
        out.extend(0u64.to_le_bytes());
        match self {
            Null => {}
            Bool(x) => out.push(u8::from(*x)),
            U64(x) => out.extend(x.to_le_bytes()),
            Text(x) => out.extend(x.as_bytes()),
            Bytes(x) => out.extend(*x),
            List(xs) => {
                out.extend((xs.len() as u64).to_le_bytes());
                for v in xs {
                    v.encode(out)
                }
            }
            Dict(entries) => {
                out.extend((entries.len() as u64).to_le_bytes());
                for (k, v) in entries {
                    Text(k).encode(out);
                    v.encode(out)
                }
            }
        }
        let n = (out.len() - at - 8) as u64;
        out[at..at + 8].copy_from_slice(&n.to_le_bytes());
    }
}
