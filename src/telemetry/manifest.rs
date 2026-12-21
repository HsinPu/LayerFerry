use crate::{
    Error, Result,
    contract::{
        event::{DRAIN_MS, VERIFY_MS},
        identity::{Hash, Value::*, hex},
    },
    model::profiles::{MODEL_ID, PROFILE},
    storage::win32,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Serialize)]
pub(crate) struct Manifest {
    pub suite_id: String,
    pub run_id: String,
    pub batch_id: String,
    pub case_id: &'static str,
    pub variant_id: &'static str,
    pub profile: &'static str,
    pub expected_model_id: &'static str,
    pub scope: &'static str,
    pub schema: u64,
    pub attempt: u32,
    version: &'static str,
    executable_sha256: String,
    source_suite_sha256: String,
    verify_timeout_ms: u64,
    verify_drain_ms: u64,
    output_limit: u64,
    model_root_mode: &'static str,
}
impl Manifest {
    pub fn new(exe: &Path, source: &Hash, mode: &'static str) -> Result<Self> {
        let mut f = win32::open_file(exe).map_err(Error::write)?;
        let mut h = Sha256::new();
        let mut buf = [0; 65536];
        loop {
            let n = f.read(&mut buf).map_err(Error::write)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        let binary: Hash = h.finalize().into();
        let spec = Dict(
            [
                ("cases", List(vec![Text("tiny-verify")])),
                ("drain_ms", U64(DRAIN_MS)),
                ("output_bytes", U64(16 * 1024 * 1024)),
                ("timeout_ms", U64(VERIFY_MS)),
                ("variant", Text("source")),
                ("repetitions", U64(1)),
                ("expected", Text("PASS")),
            ]
            .into(),
        )
        .digest();
        let contract = Dict(
            [
                ("target", Text("x86_64-pc-windows-msvc")),
                ("devices", List(vec![])),
            ]
            .into(),
        )
        .digest();
        let expected: Hash =
            std::array::from_fn(|i| u8::from_str_radix(&MODEL_ID[2 * i..2 * i + 2], 16).unwrap());
        let suite_id = hex(&List(vec![
            U64(1),
            Text("verify"),
            Text(PROFILE),
            Bytes(&expected),
            Bytes(&spec),
            Bytes(&binary),
            Bytes(&contract),
        ])
        .digest());
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::write(std::io::Error::other("invalid system time")))?
            .as_nanos();
        let name = format!("{nonce:x}-{:x}", std::process::id());
        Ok(Self {
            suite_id,
            run_id: format!("r-{name}"),
            batch_id: format!("b-{name}"),
            case_id: "tiny-verify",
            variant_id: "source",
            profile: PROFILE,
            expected_model_id: MODEL_ID,
            scope: "verify",
            schema: 1,
            attempt: 1,
            version: env!("CARGO_PKG_VERSION"),
            executable_sha256: hex(&binary),
            source_suite_sha256: hex(source),
            verify_timeout_ms: VERIFY_MS,
            verify_drain_ms: DRAIN_MS,
            output_limit: 16 * 1024 * 1024,
            model_root_mode: mode,
        })
    }
}
