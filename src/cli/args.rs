use crate::{Error, Request, Result};
use std::{collections::BTreeMap, ffi::OsString, path::PathBuf};

pub(super) const HELP: &str = "LayerFerry — Tiny Qwen4 MoE (Rust CPU, fixed token IDs)
  layerferry tiny infer --ids 42,7 [--max-new-tokens 8] [--chunk-size 8]
      [--models-root ABS | --model-dir ABS] [--trace] [--logits]
  layerferry test tiny verify --suite ABS --out NEW_ABS
      [--models-root ABS] [--project-root ABS]
  layerferry test tiny plan --suite ABS (schema 2 preview only)
  layerferry --version
Zero new tokens observes the next-token scores without sampling.
--trace and --logits include the final processed row only.";
pub(super) enum Command {
    Help,
    Version,
    Plan(PathBuf),
    Infer {
        ids: Vec<u32>,
        limit: usize,
        chunk: usize,
        trace: bool,
        logits: bool,
        dir: Option<PathBuf>,
        root: Option<PathBuf>,
    },
    Verify {
        suite: PathBuf,
        out: PathBuf,
        root: Option<PathBuf>,
        project: Option<PathBuf>,
    },
}
pub(super) fn parse(args: Vec<OsString>) -> Result<Command> {
    let mut words = args
        .into_iter()
        .map(|s| {
            s.into_string()
                .map_err(|_| Error::option("argv", "invalid argument encoding"))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter();
    let first = words.next();
    let infer = match first.as_deref() {
        None => return Ok(Command::Help),
        Some("--help" | "-h") if words.len() == 0 => return Ok(Command::Help),
        Some("--version" | "-V") if words.len() == 0 => return Ok(Command::Version),
        Some("tiny") if words.next().as_deref() == Some("infer") => true,
        Some("test") if words.next().as_deref() == Some("tiny") => match words.next().as_deref() {
            Some("verify") => false,
            Some("plan") if words.len() == 2 && words.next().as_deref() == Some("--suite") => {
                return Ok(Command::Plan(PathBuf::from(words.next().unwrap())));
            }
            _ => return Err(Error::option("argv", "unknown test target or options")),
        },
        _ => return Err(Error::option("argv", "unknown command, see --help")),
    };
    let mut opts = BTreeMap::new();
    while let Some(name) = words.next() {
        let val = match name.as_str() {
            "--trace" | "--logits" if infer => String::new(),
            _ => words
                .next()
                .filter(|x| !x.is_empty() && !x.starts_with("--"))
                .ok_or_else(|| Error::option("argv", "missing option value"))?,
        };
        if opts.insert(name, val).is_some() {
            return Err(Error::option("argv", "duplicate option"));
        }
    }
    let root = opts.remove("--models-root").map(PathBuf::from);
    let command = if infer {
        let dir = opts.remove("--model-dir").map(PathBuf::from);
        if root.is_some() && dir.is_some() {
            return Err(Error::option("--model-dir", "conflicts with --models-root"));
        }
        let raw = opts
            .remove("--ids")
            .ok_or_else(|| Error::option("--ids", "supply comma-separated token IDs"))?;
        let ids = raw
            .split(',')
            .map(|x| {
                if !x.bytes().all(|v| v.is_ascii_digit()) {
                    return Err(Error::option(
                        "--ids",
                        "unsigned decimal token IDs required",
                    ));
                }
                x.parse::<u32>()
                    .map_err(|_| Error::option("--ids", "invalid token ID"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut number = |flag: &'static str, default: usize| -> Result<usize> {
            let Some(s) = opts.remove(flag) else {
                return Ok(default);
            };
            s.parse()
                .map_err(|_| Error::option(flag, "unsigned number required"))
        };
        let limit = number("--max-new-tokens", 8)?;
        let chunk = number("--chunk-size", 8)?;
        let trace = opts.remove("--trace").is_some();
        let logits = opts.remove("--logits").is_some();
        Request {
            ids: &ids,
            max_new_tokens: limit,
            chunk_size: chunk,
            trace,
        }
        .validate()?;
        Command::Infer {
            ids,
            limit,
            chunk,
            trace,
            logits,
            dir,
            root,
        }
    } else {
        let mut required = |name: &'static str| {
            opts.remove(name)
                .map(PathBuf::from)
                .ok_or_else(|| Error::option(name, "required option"))
        };
        Command::Verify {
            suite: required("--suite")?,
            out: required("--out")?,
            root,
            project: opts.remove("--project-root").map(PathBuf::from),
        }
    };
    if !opts.is_empty() {
        return Err(Error::option("argv", "unknown or conflicting option"));
    }
    Ok(command)
}
