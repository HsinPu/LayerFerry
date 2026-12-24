//! Explicit device diagnostics in the opt-in workstation binary, not a T03 gate.
use serde_json::json;
use std::{
    ffi::OsString,
    io::{self, Write},
    process::ExitCode,
};

fn valid_uuid(id: &str) -> bool {
    let Some(body) = id.strip_prefix("GPU-") else {
        return false;
    };
    body.len() == 36
        && body.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit() && !b.is_ascii_uppercase()
            }
        })
        && body.bytes().any(|x| x != b'-' && x != b'0')
}
// No wildcard pass-through to the lab: fault injection and arbitrary paths are excluded.
fn parse(args: &[OsString]) -> Option<Vec<String>> {
    match args {
        [op] if op == "list" || op == "plan" => Some(vec![op.to_str()?.to_owned()]),
        [op, id] if (op == "budget" || op == "graph-eight") && valid_uuid(id.to_str()?) => {
            Some(vec![op.to_str()?.to_owned(), id.to_str()?.to_owned()])
        }
        _ => None,
    }
}
pub(super) fn entry(args: &[OsString]) -> ExitCode {
    let Some(request) = parse(args) else {
        let _ = writeln!(
            io::stderr().lock(),
            "{}",
            json!({"category":"INPUT","code":"OPTION_CONFLICT","phase":"preflight","outer_exit":2,"reason":"expected lab cuda {list|plan} or lab cuda {budget|graph-eight} GPU-UUID"})
        );
        return ExitCode::from(2);
    };
    let outcome = if request == ["plan"] {
        // Discovery only: no context or model. The CPU routes do not call this.
        crate::cuda::run(vec!["list".into()]).and_then(layerferry::workstation_preview)
    } else {
        crate::cuda::run(request)
    };
    match outcome {
        Ok(row) => {
            // graph-eight already wrote its binary frame prefix. Append the same
            // receipt as the standalone lab; a partial write cannot be a pass.
            let mut out = io::stdout().lock();
            if writeln!(out, "{row}").and_then(|_| out.flush()).is_err() {
                return ExitCode::from(4);
            }
            ExitCode::SUCCESS
        }
        Err(reason) => {
            let _ = writeln!(
                io::stderr().lock(),
                "{}",
                json!({"scope":"cuda-lab","outer_exit":4,"reason":reason,"fallback":false})
            );
            ExitCode::from(4)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }
    #[test]
    fn plan_has_no_arguments() {
        assert_eq!(parse(&args(&["plan"])).unwrap(), ["plan"]);
        assert!(parse(&args(&["plan", "--resume"])).is_none());
    }
    #[test]
    fn narrow_device_surface() {
        let id = "GPU-0f594e9e-fb89-ac49-a60b-7f8239897add";
        assert_eq!(parse(&args(&["list"])).unwrap(), ["list"]);
        for verb in ["budget", "graph-eight"] {
            assert_eq!(parse(&args(&[verb, id])).unwrap(), [verb, id]);
        }
        for verb in [
            "graph-stop44-1",
            "graph-eight-retry",
            "graph-reload",
            "ops",
            "list",
            "graph-one",
        ] {
            assert!(parse(&args(&[verb, id])).is_none());
        }
        for bad in [
            "0",
            "GPU-",
            "GPU-00000000-0000-0000-0000-000000000000",
            "GPU-0f594e9e-fb89-ac49-a60b-7f8239897adg",
        ] {
            assert!(parse(&args(&["budget", bad])).is_none());
        }
        assert!(parse(&args(&["graph-eight", id, "extra"])).is_none());
    }
}
