mod args;
mod roots;
mod suite;
mod verify;
use crate::{Error, Request, Result, TinyEngine, contract::Clock, storage::win32};
use args::Command;
use serde_json::json;
use std::{
    ffi::OsString,
    io::{self, Write},
    path::Path,
};

fn print_json(value: &impl serde::Serialize) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, value).map_err(|e| Error::write(io::Error::other(e)))?;
    out.write_all(b"\n")
        .and_then(|_| out.flush())
        .map_err(Error::write)
}
fn dispatch(exe: &Path, argv: Vec<OsString>) -> Result<u8> {
    let command = args::parse(argv)?;
    win32::interrupts().map_err(|e| {
        Error::new(
            "preflight",
            "CAPABILITY",
            "UNVERIFIED_CAPABILITY",
            "cannot register interrupt handler",
            3,
        )
        .io(e)
    })?;
    match command {
        Command::Help => println!("{}", args::HELP),
        Command::Version => println!("layerferry {}", env!("CARGO_PKG_VERSION")),
        Command::Infer {
            ids,
            limit,
            chunk,
            trace,
            logits,
            dir,
            root,
        } => {
            let loc = roots::resolve(exe, dir, root, None, &Clock::verify())?;
            let engine = {
                let _root = loc.pin_root()?;
                TinyEngine::load(&loc.model)?
            };
            let mut result = engine.generate(Request {
                ids: &ids,
                max_new_tokens: limit,
                chunk_size: chunk,
                trace,
            })?;
            if !logits {
                result.logits.clear()
            }
            print_json(&result)?;
        }
        Command::Verify {
            suite,
            out,
            root,
            project,
        } => {
            let (value, exit) = verify::verify(exe, suite, out, root, project)?;
            print_json(&value)?;
            return Ok(exit);
        }
    }
    Ok(0)
}

/// Process boundary. Keep failures machine-readable even before an output is safe.
pub fn entry(exe: std::io::Result<std::path::PathBuf>, args: Vec<OsString>) -> u8 {
    let run = exe
        .map_err(|e| Error::input("INVALID_MODEL_PATH", "exe", "cannot resolve executable").io(e))
        .and_then(|p| dispatch(&p, args));
    match run {
        Ok(code) => code,
        Err(e) => {
            let mut message = json!(e);
            message["component_index"] = json!(null);
            message["suite_id"] = json!(null);
            message["inner_exit"] = json!(e.inner());
            let _ = writeln!(io::stderr().lock(), "{message}");
            e.outer_exit
        }
    }
}
