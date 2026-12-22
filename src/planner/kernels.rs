//! Synthetic X04 / K07 conformance fixtures. No device capabilities are granted here.
use crate::{
    Error, Result,
    contract::identity::{Hash, Value, Value::*, hex},
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Endpoint {
    Cpu,
    Gpu(u64),
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    visit: u64,
    role: &'static str,
    op: &'static str,
    phase: &'static str,
    executor: Endpoint,
    shape: &'static Hash,
    layout: &'static Hash,
}

const CPU: Key = Key {
    visit: 0,
    role: "routed_down",
    op: "matvec",
    phase: "decode",
    executor: Endpoint::Cpu,
    shape: &[0; 32],
    layout: &[1; 32],
};
const GPU: Key = Key {
    executor: Endpoint::Gpu(0),
    ..CPU
};

#[test]
fn k07_distinct_endpoints() {
    let need = [CPU, GPU];
    let a = (CPU, "cpu_ref");
    let b = (GPU, "cuda_ref");
    let first = kernels(&need, &[a, b]).unwrap();
    assert_eq!(first.encoded_len(), 411);
    assert_eq!(
        hex(&first.digest()),
        "6283f46d17c259d4a2ad3e352a89d7ebb122456ad24561230c9f0c63b109f6d3"
    );
    assert_eq!(first.digest(), kernels(&need, &[b, a]).unwrap().digest());
    for entries in [
        &[a][..],
        &[b],
        &[a, b, b],
        &[a, a],
        &[a, b, (GPU, "other")],
        &[
            a,
            (
                Key {
                    executor: Endpoint::Gpu(1),
                    ..GPU
                },
                "cuda_ref",
            ),
        ],
    ] {
        assert!(kernels(&need, entries).is_err());
    }
}

fn kernels(required: &[Key], supplied: &[(Key, &'static str)]) -> Result<Value<'static>> {
    use std::collections::{BTreeMap, BTreeSet};
    let required: BTreeSet<_> = required.iter().copied().collect();
    let mut selected = BTreeMap::new();
    for &(k, name) in supplied {
        if name.is_empty() || !required.contains(&k) || selected.insert(k, name).is_some() {
            return Err(Error::compute("unknown or duplicate kernel binding"));
        }
    }
    if selected.len() != required.len() {
        return Err(Error::compute("missing kernel binding"));
    }
    Ok(List(
        selected
            .into_iter()
            .map(|(k, name)| {
                let endpoint = match k.executor {
                    Endpoint::Cpu => Text("cpu"),
                    Endpoint::Gpu(i) => U64(i),
                };
                List(vec![
                    U64(k.visit),
                    Text(k.role),
                    Text(k.op),
                    Text(k.phase),
                    endpoint,
                    Bytes(k.shape),
                    Bytes(k.layout),
                    Text(name),
                ])
            })
            .collect(),
    ))
}

#[test]
fn x04_schema_2() {
    for (a, len, digest) in [
        (
            true,
            1158,
            "d999042eb15a6719d12e344e26b130e1d93e9a35eccb9d447d9d75a48733ccab",
        ),
        (
            false,
            1167,
            "cc594fa5591c47dbc94257140d4c8331c71e216194ea43ac64e9d4cce2c1f1f4",
        ),
    ] {
        let fixture = plan(a, List(vec![]));
        assert_eq!(fixture.encoded_len(), len);
        assert_eq!(hex(&fixture.digest()), digest);
    }
    let gpu1 = Key {
        executor: Endpoint::Gpu(1),
        ..GPU
    };
    let needs = [CPU, GPU, gpu1];
    let a = (CPU, "cpu_ref");
    let b = (GPU, "cuda_ref");
    let c = (gpu1, "cuda_alt");
    let id =
        |entries: [(Key, &'static str); 3]| plan(true, kernels(&needs, &entries).unwrap()).digest();
    assert_eq!(id([a, b, c]), id([c, b, a]));
    assert_eq!(id([a, b, c]), id([b, c, a]));
    assert_ne!(id([a, b, c]), id([a, b, (gpu1, "other")]));
}

// Complete X04 outer vectors use synthetic fields and must never be loaded as plans.
fn plan(a: bool, kernels: Value<'static>) -> Value<'static> {
    let nums = |values: &[u64]| List(values.iter().copied().map(U64).collect());
    let (name, cut, helpers, last) = if a {
        ("A", U64(1), nums(&[]), 1)
    } else {
        ("B", Null, nums(&[1]), 0)
    };
    List(vec![
        U64(2),
        Bytes(&[0; 32]),
        Bytes(&[1; 32]),
        List(vec![
            U64(1),
            U64(1),
            U64(1),
            nums(&[8, 8]),
            U64(8),
            U64(8),
            U64(0),
            Bool(false),
            Bytes(&[0; 32]),
        ]),
        List(vec![Bytes(&[0; 16]), Bytes(&[1; 16])]),
        List(vec![
            Text(name),
            cut,
            U64(0),
            helpers,
            List(vec![nums(&[0, 0, 0, 0]), nums(&[1, 1, 1, last])]),
            Text("raw_per_slot"),
        ]),
        List(vec![nums(&[0, 0, 0]), nums(&[1, 0, 1])]),
        List(vec![]),
        List(vec![
            Text("none"),
            Text("none"),
            U64(0),
            U64(0),
            Text("none"),
        ]),
        List(vec![]),
        List(vec![Text("all_rows"), List(vec![])]),
        List(vec![Text("off"), U64(0), Null, U64(0), U64(0)]),
        List(vec![]),
        kernels,
        List(vec![]),
    ])
}
