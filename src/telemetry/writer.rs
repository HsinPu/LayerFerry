#[cfg(test)]
mod tests;
use super::Manifest;
use crate::{
    contract::{
        Clock, Error, Result,
        identity::{Hash, hex},
    },
    model::profiles::CSV_HASH,
    storage::output::{Output, check},
};
use serde_json::{Value, json};

pub(crate) struct Report {
    pub id: Hash,
    pub inventory: String,
    pub hashes: [Hash; 3],
}
fn bytes(value: &Value) -> Vec<u8> {
    let mut data = value.to_string().into_bytes();
    data.push(b'\n');
    data
}

pub(crate) fn publish(
    mut out: Output,
    m: &Manifest,
    report: Result<Report>,
    counters: [usize; 4],
    elapsed: u128,
    drain: &Clock,
) -> Result<(Value, u8)> {
    let [reads, cancels, leases, inputs] = counters;
    let cleanup = json!({"pending_reads":reads,"pending_cancels":cancels,"source_leases":leases,"input_handles":inputs});
    let fault = report.as_ref().err();
    let exit = fault.map_or(0, |e| e.outer_exit);
    let status = match exit {
        0 => "PASS",
        3 => "BLOCKED",
        _ => "FAIL",
    };
    let verified = report.as_ref().ok();
    let actual = verified.map(|v| hex(&v.id));
    let result = json!({"model_id":actual,"expected_model_id":m.expected_model_id,
        "status":status,"outer_exit":exit,"inner_exit":fault.map_or(Some(0),Error::inner),
        "version":env!("CARGO_PKG_VERSION"),"verify_ms":elapsed,"cleanup":cleanup,"error":fault,
        "inventory":verified.map(|v|json!({"sha256":CSV_HASH,"source_sha256":v.hashes.iter().map(hex).collect::<Vec<_>>(),
            "tensors":v.inventory.lines().skip(1).count(),"text":v.inventory.lines().filter(|l|l.contains(",text,")).count(),
            "vision":v.inventory.lines().filter(|l|l.contains(",vision,")).count(),"mtp":v.inventory.lines().filter(|l|l.contains(",mtp,")).count(),
            "bf16":v.inventory.lines().filter(|l|l.contains(",BF16,")).count(),"i64":v.inventory.lines().filter(|l|l.contains(",I64,")).count()}))});
    let mut events = bytes(&json!({"event":"verify_start","ms":0,"run_id":m.run_id}));
    events.extend(bytes(
        &json!({"event":"verify_end","ms":elapsed,"status":status}),
    ));
    events.extend(bytes(
        &json!({"event":"source_cleanup","ms":elapsed,"counts":cleanup}),
    ));
    let mut assets = vec![
        ("manifest.json", bytes(&json!(m))),
        ("events.jsonl", events),
        ("diff.json", bytes(&json!({"first_difference":fault}))),
        ("result.json", bytes(&result)),
    ];
    if let Ok(v) = &report {
        assets.push(("inventory.csv", v.inventory.as_bytes().to_vec()))
    }
    assets.sort_unstable_by_key(|a| a.0);
    let suite = out.subdir(&out.root(), &m.suite_id)?;
    let case = out.subdir(&suite, m.case_id)?;
    let variant = out.subdir(&case, m.variant_id)?;
    let run = out.subdir(&variant, &m.run_id)?;
    #[cfg(test)]
    tests::checkpoint("start", &run)?;
    let mut entries = Vec::new();
    let mut checks = Vec::new();
    for (name, data) in assets {
        let digest = out.publish(&run, name, &data)?;
        checks.push((run.join(name), data.len(), digest));
        entries.push(json!({"name":name,"bytes":data.len(),"sha256":hex(&digest)}));
    }
    #[cfg(test)]
    tests::checkpoint("result", &run)?;
    if counters != [0; 4] {
        return Err(Error::new(
            "drain",
            "IO",
            "READ_FAILED",
            "source cleanup incomplete",
            1,
        ));
    }
    let seal = bytes(
        &json!({"suite_id":m.suite_id,"case_id":m.case_id,"variant_id":m.variant_id,
        "run_id":m.run_id,"batch_id":m.batch_id,"files":entries,"status":status}),
    );
    drain.check_drain(fault.is_some())?;
    let run_hash = out.publish(&run, "run.complete.json", &seal)?;
    checks.push((run.join("run.complete.json"), seal.len(), run_hash));
    #[cfg(test)]
    tests::checkpoint("run", &run)?;
    let batches = out.subdir(&variant, "batches")?;
    let batch = out.subdir(&batches, &m.batch_id)?;
    for (path, len, digest) in &checks {
        check(path, *len, digest)?;
    }
    let end = bytes(
        &json!({"suite_id":m.suite_id,"case_id":m.case_id,"variant_id":m.variant_id,"batch_id":m.batch_id,
        "runs":[{"run_id":m.run_id,"sha256":hex(&run_hash)}],"upstream":[],"attempt":m.attempt,"status":status}),
    );
    drain.check_drain(fault.is_some())?;
    let batch_hash = out.publish(&batch, "batch.complete.json", &end)?;
    drop(out);
    Ok((
        json!({"suite_id":m.suite_id,"case_id":m.case_id,"variant_id":m.variant_id,"run_id":m.run_id,"batch_id":m.batch_id,
        "batch_sha256":hex(&batch_hash),"result":result}),
        exit,
    ))
}
