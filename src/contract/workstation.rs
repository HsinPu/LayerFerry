//! Bounded workstation prerequisites. No execution, admission or checkpoint import.
use crate::{
    contract::identity::{Hash, Value as N, hash, hex},
    model::profiles::{CSV_HASH, MODEL_ID, PROFILE},
    storage::win32,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Read;

fn typed(v: &Value) -> Result<N<'_>, String> {
    match v {
        Value::String(s) => Ok(N::Text(s)),
        Value::Number(n) => n.as_u64().map(N::U64).ok_or_else(|| "not u64".into()),
        Value::Array(a) => a.iter().map(typed).collect::<Result<_, _>>().map(N::List),
        Value::Object(o) => o
            .iter()
            .map(|(k, v)| Ok((k.as_str(), typed(v)?)))
            .collect::<Result<_, _>>()
            .map(N::Dict),
        _ => Err("invalid descriptor type".into()),
    }
}
fn spec() -> Value {
    let mut cases = Vec::new();
    for (id, target, variant, depends, repeat, timeout, expected) in [
        (
            "verify",
            "T00",
            "directory",
            vec![],
            2,
            130000,
            "two-audited-runs",
        ),
        (
            "p1",
            "T01",
            "synthetic",
            vec!["verify"],
            1,
            300000,
            "52-rows-117-samples-6-faults",
        ),
        (
            "y12-native",
            "T01",
            "native",
            vec!["verify", "p1"],
            2,
            2400000,
            "50-pinned-arrays-per-install",
        ),
        (
            "y12-stable",
            "T01",
            "stable-index-v1",
            vec!["verify", "p1"],
            2,
            2400000,
            "50-pinned-arrays-per-install",
        ),
        (
            "y03-native",
            "T01",
            "native",
            vec!["y12-native"],
            1,
            2400000,
            "284-events-six-prefixes",
        ),
        (
            "y03-stable",
            "T01",
            "stable-index-v1",
            vec!["y12-stable"],
            1,
            2400000,
            "284-events-six-prefixes",
        ),
        (
            "native",
            "T02",
            "native",
            vec!["verify", "p1", "y12-native"],
            1,
            900000,
            "50-of-50",
        ),
        (
            "stable",
            "T02",
            "stable-index-v1",
            vec!["verify", "p1", "y12-stable"],
            1,
            900000,
            "50-of-50",
        ),
        (
            "rust-y03-native",
            "T02",
            "native",
            vec!["y03-native"],
            1,
            900000,
            "278-rows-274-commits",
        ),
        (
            "rust-y03-stable",
            "T02",
            "stable-index-v1",
            vec!["y03-stable"],
            1,
            900000,
            "278-rows-274-commits",
        ),
        (
            "y03-short-native",
            "T01",
            "native",
            vec!["y12-native"],
            1,
            2400000,
            "156-events-39-prefixes",
        ),
        (
            "y03-short-stable",
            "T01",
            "stable-index-v1",
            vec!["y12-stable"],
            1,
            2400000,
            "156-events-39-prefixes",
        ),
        (
            "rust-y03-short-native",
            "T02",
            "native",
            vec!["y03-short-native"],
            1,
            900000,
            "156-rows-73-commits",
        ),
        (
            "rust-y03-short-stable",
            "T02",
            "stable-index-v1",
            vec!["y03-short-stable"],
            1,
            900000,
            "156-rows-73-commits",
        ),
        (
            "y06",
            "T02",
            "cpu-load",
            vec!["verify"],
            1,
            120000,
            "398-sources-334-views-768-expert-parts",
        ),
        (
            "y07-norm",
            "T02",
            "embedding-rms",
            vec!["y06"],
            1,
            180000,
            "34-stations-35-controls-450-calls",
        ),
        (
            "y11-short",
            "T02",
            "tiny-q8-down",
            vec!["verify", "p1", "y06"],
            1,
            600000,
            "8192-blocks-256-experts-4-prompts-8-ids",
        ),
        (
            "y11-long",
            "T02",
            "tiny-q8-down-long",
            vec!["y11-short"],
            1,
            900000,
            "261-points-per-selector-128-fp32-controls",
        ),
    ] {
        cases.push(json!({"id":id,"target":target,"variant":variant,"depends":depends,"repeat":repeat,"timeout_ms":timeout,"expected":expected,"required":1,"injection":"none"}));
    }
    for c in &mut cases {
        if c["id"] == "y07-norm" {
            c["injection"] = json!("wrong-row-no-epsilon-bad-packet");
        }
    }
    cases[1]["injection"] = json!("p1-six-fixed-negative-controls");
    for c in cases.iter_mut().filter(|c| {
        c["target"] == "T01" && c["id"].as_str().is_some_and(|id| id.starts_with("y03-"))
    }) {
        c["injection"] = json!("clear-layer-old-id-zero-position");
    }
    json!({"cases":cases,"inventory":CSV_HASH,
    "q8_long":{"native": "d1ca43570e65ea1ba46ddbc61d6f4bc41040a521e9e391c9b960d201e2310e72", "stable": "fdec9637c91c659556c06dfbce8aa61cea239d30d2ff4164fddcb9377eb3d501"},
    "evidence_bytes": 2147483648u64,
    "native": "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef",
    "p1": "28f331e989dce8d257c69d3e4f3e355168ce9bc937cd2808a53213250db13299",
    "prefixes": [
        256,
        257,
        2051,
        2052,
        4096,
        4223
    ],
    "protocol": "tiny-prerequisites-v8",
    "norm_reference":"85e07ec9b243cb47d10378a4c5a35bd8cea27363f21f6fcfcc1a7741294b53c5",
    "stable": "6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd",
    "tools": {
        "audit_verify.py": "6b51327821ca670867d7de96684148edb45133b9041bf2982029012a6f09154f",
        "reference/check_offline_long.py": "26592e61a46494ff522dd45de6a9faacb09cd1a4a679fe119bb9604502b76818",
        "reference/check_p1.py": "bc3d11a93801a1fb4ea4a42a288e6f7a8c7fa6f64ca8e90df20ac1487e210561",
        "reference/check_quant_long.py": "0baf2721c40936ac014aeb27f482ef2bd41471a9dbb2ab67ad96e29d15f9ecf4",
        "reference/check_retention.py": "3680d853d23645620e404b388696732e7cf5d05860f5037edc3028bd438250b6",
        "reference/check_y03.py": "10ad89ee16b9204b09a3b7e55e3d8e940ea66fd0f8a550185585b6119e72aa32",
        "reference/compare.py": "af06108c8d1de1f10d33a6a4de8e85b197273530379d707d97a0b065f49c0e6b",
        "reference/generate.py": "8ca40bf53d8ed111aac583b32c71eda986a3cf44b30ee425e5f8eddcb210abfe",
        "reference/offline_env.py": "31181de2482dbe7c8e7aaeb5f2aa2039ea9f2af223ffd64b5aafbda1b219a33a",
        "reference/offline_replay.py": "8f48d004f6ec474b869aacdc4655507692bfba800fc1ca1363c15d6e7c8250cc",
        "reference/offline_sources.json": "2b6b5592b173c05f4cb6262aaf77bdf2143f7303271581781ad7cce07df0f797",
        "reference/p1_ref.py": "004c34fa47bb1ae44da04a7a1558e64edcaf11f790312068453ff004513adff9",
        "reference/qualify_y03.py": "a15eea4f1e10c1b587c1b661aea1714376faf86baa6ba1c1bd6154672fb54ee9",
        "reference/workstation_q8.py":"c2a8c4585477076edde736ae5ac516d6fc5f60c166c0bd574972a391c1e6ae21",
        "reference/workstation_norm.py":"f4d3d46128ab2d788c3cc720afc7bef0c8d71fa454f763a024b4654bff7f1781",
        "reference/check_norm.py":"a9b725ffcaf6ed1095f3c5f39fb2ace5a4f91705a6b513fb504e89110c79b668",
        "reference/norm_ref.py":"ca466a942d839ec42d3bfea654104759248ac701bd18968cdd0c8d17b9c062e1",
        "reference/check_qsa.py":"3a8b7d8f6a961b2f849681e2cfed7d1040fb76c3b21b1da37cae73963248d0a3",
        "reference/qsa_ref.py":"45166000d020a5b513bf2b9f8ca7b133c614d5b0556ca4dd6aa8ddd585fe1f6d",
        "reference/workstation_views.py":"b6baacadaf68213ebb6b1669b3ddea49e3dcb4de95f41edcbd7fc6befbca73d8",
        "reference/quant.py": "3ef2de8423a249cb1c8781b55c3dfb6106905595592b55872eb804ffd1f6befb",
        "reference/quant_long.py": "19ba15c9e1d676ae85e532dee4319743d1949b813fd69929d9e5e41a11190a43",
        "reference/retention.py": "c88a2dd704f2fc6cfcf3eb6b77dcba27d5b83572105a71bfc064c51d3c98748b",
        "reference/retention_ref.py": "91f46dd153fa5db80ff572c3a842840f70abb1c5ac5d2adf35e7d85c18b84db9",
        "reference/y03_oracle.py": "e53adb511a6a99159a48c4b80506473332d77e2e591a82e8ef9753fbd07343bb",
        "verify-seal.ps1": "66030b2ddff77f5f593d27303cad6c14645ee3c6f81c02f98e4aabd1a557d3c8",
        "verify-watch.ps1": "8b2703153f19748ac73377356f54e8a1737d400f22c0022f843c64aaea7db94d",
        "verify.ps1": "5a7b0dbd605916adfccc633bc47ca670542f816d0516069c6292eab1cf7b9bef"
    },
    "short_chunks":[1,4,8,32],
    "y03": {
        "short-native":"4c6e0b6490e81a30c488df418ae933700e201258d380e9cbb8a35de4ded279ac",
        "short-stable":"b357850df29d0ec720ff035893afb549b9b99f7eae5f4115dcf0a3a9048b84d0",
        "native": "ee7d1ddeef0369000ca78be802f51a472caae4c79f945767580c410c94b8e696",
        "stable": "02119429b88f671d1b5d37e55ac98eb0ff90d4dafdfef1a2d61ce0ee5d7e9492"
    }
    })
}
fn describe(inv: &Value, exe: Hash, host: &str) -> Result<Value, String> {
    let driver = inv["driver"]
        .as_u64()
        .filter(|v| *v >= 12060)
        .ok_or("driver")?;
    let mut devices = Vec::new();
    for d in inv["devices"].as_array().ok_or("inventory")? {
        let id = d["id"].as_str().ok_or("UUID")?;
        if !id.starts_with("GPU-")
            || id.len() != 40
            || d["cc"] != json!([7, 5])
            || d["name"].as_str().is_none_or(str::is_empty)
        {
            return Err("unexpected device".into());
        }
        devices.push(json!({"id":id,"cc":d["cc"],"name":d["name"]}));
    }
    devices.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    if devices.len() != 2 || devices[0]["id"] == devices[1]["id"] || host.is_empty() {
        return Err("ambiguous workstation".into());
    }
    let environment = json!({"target":"x86_64-pc-windows-msvc","host_sha256":hex(&hash(host.as_bytes())),"driver":driver,"devices":devices,"features":["cuda"],"version":env!("CARGO_PKG_VERSION"),"python":"3.12.10","numpy":"2.5.3","lock":"d08a01abd68cb0261ae4e6efd133ceb2fe3e59419151bc990bb1471f6b699d3e"});
    let plan = spec();
    let spec_hash = typed(&plan)?.digest();
    let contract = typed(&environment)?.digest();
    let model: Hash =
        std::array::from_fn(|i| u8::from_str_radix(&MODEL_ID[2 * i..2 * i + 2], 16).unwrap());
    let id = N::List(vec![
        N::U64(3),
        N::Text("workstation"),
        N::Text(PROFILE),
        N::Bytes(&model),
        N::Bytes(&spec_hash),
        N::Bytes(&exe),
        N::Bytes(&contract),
    ])
    .digest();
    Ok(
        json!({"status":"PLAN_ONLY","executed":false,"schema":3,"scope":"workstation","profile":PROFILE,"suite_id":hex(&id),"expected_model_id":MODEL_ID,"spec":plan,"spec_sha256":hex(&spec_hash),"exe_sha256":hex(&exe),"environment":environment,"environment_sha256":hex(&contract),"t03":false,"release":false}),
    )
}
pub fn workstation_preview(inv: Value) -> Result<Value, String> {
    let path = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut f = win32::open_file(&path).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetComputerNameW(buffer: *mut u16, size: *mut u32) -> i32;
    }
    let mut buf = [0u16; 256];
    let mut size = buf.len() as u32;
    // SAFETY: writable buffer and capacity in UTF-16 units. Do not trust an environment override.
    if unsafe { GetComputerNameW(buf.as_mut_ptr(), &mut size) } == 0 {
        return Err("missing host identity".into());
    }
    let host = String::from_utf16(&buf[..size as usize])
        .map_err(|_| "invalid host identity")?
        .to_lowercase();
    describe(&inv, h.finalize().into(), &host)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workstation_identity_boundaries() {
        let ids = [
            "GPU-00000000-0000-0000-0000-000000000001",
            "GPU-00000000-0000-0000-0000-000000000002",
        ];
        let mut inv = json!({"driver":13030,"devices":ids.map(|id|json!({"id":id,"name":"test","cc":[7,5],"bytes":1}))});
        let key = |v: &Value, b, h: &str| describe(v, [b; 32], h).unwrap()["suite_id"].clone();
        let orig = key(&inv, 1, "host");
        inv["devices"][0]["bytes"] = json!(456);
        inv["devices"].as_array_mut().unwrap().reverse();
        assert_eq!(key(&inv, 1, "host"), orig);
        assert_ne!(key(&inv, 2, "host"), orig);
        assert_ne!(key(&inv, 1, "other"), orig);
        inv["devices"][1]["id"] = json!(ids[1]);
        assert!(describe(&inv, [1; 32], "host").is_err());
        assert!(typed(&json!(-1)).is_err());
        assert!(typed(&json!(3.0)).is_err());
    }
}
