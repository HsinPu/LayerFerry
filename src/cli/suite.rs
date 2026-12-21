use crate::{
    Error, Result,
    contract::{
        Clock,
        identity::{Hash, hash},
        source,
    },
    model::profiles::{PROFILE, TINY_DIR},
    storage::{Lease, Tracker, check_absolute},
};
use serde::Deserialize;
use std::path::{Path, PathBuf};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    schema: u64,
    scope: String,
    profile: String,
    model_dir: String,
    inventory: PathBuf,
}
pub(super) struct Frozen {
    pub source: Option<PathBuf>,
    pub inventory: PathBuf,
    pub digest: Hash,
    _lease: Lease,
}
impl Frozen {
    pub fn open(path: &Path, t: &Tracker, c: &Clock) -> Result<Self> {
        let bad = || {
            Error::option(
                "--suite",
                "expected the five-field schema 1 Tiny verification suite",
            )
        };
        let lease = Lease::open(path, t, false).map_err(|e| Error {
            native_code: e.native_code,
            ..bad()
        })?;
        let bytes = lease.small(65536, c).map_err(|e| {
            if e.category == "BACKEND" {
                e
            } else {
                Error {
                    native_code: e.native_code,
                    ..bad()
                }
            }
        })?;
        let suite: Suite =
            serde_json::from_value(source::parse(&bytes).map_err(|_| bad())?).map_err(|_| bad())?;
        if suite.schema != 1 || suite.scope != "verify" || suite.profile != PROFILE {
            return Err(bad());
        }
        check_absolute(&suite.inventory).map_err(|_| bad())?;
        let source = if suite.model_dir == TINY_DIR {
            None
        } else {
            let path = PathBuf::from(suite.model_dir);
            check_absolute(&path)?;
            Some(path)
        };
        Ok(Self {
            source,
            inventory: suite.inventory,
            digest: hash(&bytes),
            _lease: lease,
        })
    }
}
