//! Bounded JSON with duplicate-key rejection before conversion to user types.
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

pub(crate) fn parse(data: &[u8]) -> serde_json::Result<Value> {
    let mut d = serde_json::Deserializer::from_slice(data);
    let value = Unique(0).deserialize(&mut d)?;
    d.end()?;
    Ok(value)
}
#[derive(Clone, Copy)]
struct Unique(u8);
impl<'de> DeserializeSeed<'de> for Unique {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        if self.0 > 16 {
            return Err(D::Error::custom("maximum depth exceeded"));
        }
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Unique {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bounded JSON")
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: Error>(self, v: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(k) = map.next_key::<String>()? {
            if out.len() >= 1025 || k.len() > 1024 || out.contains_key(&k) {
                return Err(A::Error::custom("duplicate or oversized object"));
            }
            out.insert(k, map.next_value_seed(Unique(self.0 + 1))?);
        }
        Ok(Value::Object(out))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = seq.next_element_seed(Unique(self.0 + 1))? {
            if out.len() == 1024 {
                return Err(A::Error::custom("oversized array"));
            }
            out.push(v);
        }
        Ok(Value::Array(out))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_nested_duplicate_escapes_and_trailing_values() {
        assert!(parse(br#"{"x":[{"a":1,"\u0061":2}]}"#).is_err());
        assert!(parse(b"{}{}").is_err());
        assert!(parse(format!("{}0{}", "[".repeat(17), "]".repeat(17)).as_bytes()).is_err());
    }
}
