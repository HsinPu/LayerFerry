//! K06 CPU preview. An exact allowlist, not an execution capability.
use crate::{
    Error, Result,
    contract::{
        Clock,
        identity::{hash, hex},
        source,
    },
    storage::{Lease, Tracker, check_absolute, contains},
};
use serde_json::{Value, json};
use std::path::Path;

fn bad() -> Error {
    Error::option(
        "--suite",
        "expected K06 CPU short or phase1 plan v1 (schema 2)",
    )
}

fn fixed(model: &str, inventory: &str) -> Value {
    json!({
        "schema": 2,
        "scope": "cpu",
        "profile": crate::model::profiles::PROFILE,
        "model_dir": model,
        "inventory": inventory,
        "reference": {
            "python": "cp312-y12-pair",
            "runner": "offline_replay.py",
            "lock": "requirements.lock",
            "lock_sha256": "d08a01abd68cb0261ae4e6efd133ceb2fe3e59419151bc990bb1471f6b699d3e",
            "runner_sha256": "8f48d004f6ec474b869aacdc4655507692bfba800fc1ca1363c15d6e7c8250cc",
            "source_sha256": "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef"
        },
        "limits": {
            "timeout_ms": 900000,
            "evidence_bytes": 536870912
        },
        "work_dir": null,
        "cases": [
            {
                "id": "t00",
                "target": "verify",
                "depends": [],
                "input": "tiny",
                "repeat": 2,
                "variant": "directory",
                "expected": "PASS",
                "injection": null
            },
            {
                "id": "p1",
                "target": "reference",
                "depends": [
                    "t00"
                ],
                "input": "lf-p1-v1",
                "repeat": 1,
                "variant": "synthetic",
                "expected": "PASS",
                "injection": null
            },
            {
                "id": "y12",
                "target": "reference",
                "depends": [
                    "t00"
                ],
                "input": "short",
                "repeat": 2,
                "variant": "native",
                "expected": "PASS",
                "injection": null
            },
            {
                "id": "fp32",
                "target": "cpu",
                "depends": [
                    "p1",
                    "y12"
                ],
                "input": "short",
                "repeat": 1,
                "variant": "rust-cpu-fp32",
                "expected": "PASS",
                "injection": null
            }
        ]
    })
}

fn extended(model: &str, inventory: &str) -> Value {
    let mut p = fixed(model, inventory);
    p["limits"] = json!({"timeout_ms":3600000,"evidence_bytes":2147483648_u64});
    p["reference"]["stable_sha256"] =
        json!("6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd");
    let cases = p["cases"].as_array_mut().expect("fixed array");
    for mode in ["native", "stable"] {
        let replay = format!("{mode}-replay");
        cases.push(json!({"id":replay,"target":"reference","depends":["fp32"],"input":"extended-4096-128","repeat":2,"variant":mode,"expected":"PASS","injection":null}));
        cases.push(json!({"id":format!("{mode}-compare"),"target":"cpu","depends":[replay],"input":"extended-4096-128","repeat":1,"variant":mode,"expected":"PASS","injection":null}));
    }
    cases.push(json!({"id":"timing","target":"cpu","depends":["fp32"],"input":"42+32","repeat":3,"variant":"cold-warm-restart","expected":"PASS","injection":null}));
    p
}

fn decode(bytes: &[u8]) -> Result<Value> {
    let plan = source::parse(bytes).map_err(|_| bad())?;
    let model = plan["model_dir"].as_str().ok_or_else(bad)?;
    let inventory = plan["inventory"].as_str().ok_or_else(bad)?;
    for p in [model, inventory] {
        check_absolute(Path::new(p)).map_err(|_| bad())?;
    }
    if contains(Path::new(model), Path::new(inventory))
        || (plan != fixed(model, inventory) && plan != extended(model, inventory))
    {
        return Err(bad());
    }
    Ok(plan)
}

pub(super) fn preview(path: &Path) -> Result<Value> {
    check_absolute(path).map_err(|_| bad())?;
    let t = Tracker::default();
    let clock = Clock::verify();
    let lease = Lease::open(path, &t, false).map_err(|e| super::preflight_read(e, bad))?;
    let bytes = lease
        .small(65536, &clock)
        .map_err(|e| super::preflight_read(e, bad))?;
    let plan = decode(&bytes)?;
    lease.recheck()?;
    clock.check()?;
    Ok(json!({"status":"PLAN_ONLY","executed":false,"suite_sha256":hex(&hash(&bytes)),"plan":plan}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phase1_accepts_both_selectors_or_neither() {
        let mut p = extended("C:/data/Tiny-Qwen4", "C:/docs/inventory.csv");
        assert_eq!(decode(p.to_string().as_bytes()).unwrap(), p);
        assert_eq!(p["cases"].as_array().unwrap().len(), 9);
        p["cases"].as_array_mut().unwrap().remove(5);
        assert!(decode(p.to_string().as_bytes()).is_err());
    }
    #[test]
    fn k06_allow_only_frozen_graph() {
        let p = fixed("C:/data/Tiny-Qwen4", "C:/docs/inventory.csv");
        let parse = |x: &Value| decode(x.to_string().as_bytes());
        assert_eq!(parse(&p).unwrap(), p);
        for (key, val) in [
            ("/cases/1/depends", json!(["fp32"])),
            ("/cases/2/repeat", json!(1)),
            ("/cases/3/injection", json!("fake")),
            ("/cases/0/id", json!("../a")),
            ("/limits/timeout_ms", json!(0)),
            ("/reference/runner", json!("cmd.exe")),
            ("/work_dir", json!(false)),
            ("/model_dir", json!("relative")),
            ("/schema", json!(2.0)),
        ] {
            let mut x = p.clone();
            *x.pointer_mut(key).unwrap() = val;
            assert!(parse(&x).is_err(), "{key}");
        }
        let mut extra = p.clone();
        extra["cases"][0]["args"] = json!([]);
        assert!(parse(&extra).is_err());
        let duplicate = p.to_string().replacen('{', r#"{"schema":2,"#, 1);
        assert!(decode(duplicate.as_bytes()).is_err());
    }
}
