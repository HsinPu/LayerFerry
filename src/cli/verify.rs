use super::{roots, suite::Frozen};
use crate::{
    Error, Result,
    contract::Clock,
    model::ModelReader,
    storage::{CHUNK, Lease, Tracker, contains, output::Output},
    telemetry::{Manifest, Report, publish},
};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub(super) fn verify(
    exe: &Path,
    suite: PathBuf,
    out: PathBuf,
    root: Option<PathBuf>,
    project: Option<PathBuf>,
    completed: &mut Option<u8>,
) -> Result<(serde_json::Value, u8)> {
    let started = Instant::now();
    let clock = Clock::verify();
    let tracker = Tracker::default();
    let frozen = Frozen::open(&suite, &tracker, &clock)?;
    let mode = if frozen.source.is_some() {
        "directory"
    } else if root.is_some() {
        "models-root"
    } else {
        "default"
    };
    let location = roots::resolve(exe, frozen.source.clone(), root, project, &clock)?;
    let project = location.project.as_deref().ok_or_else(|| {
        Error::option(
            "--project-root",
            "custom builds require an explicit project exclusion",
        )
    })?;
    if contains(project, &suite) || contains(&location.protected, &suite) {
        return Err(Error::option(
            "--suite",
            "place the suite outside the project and model tree",
        ));
    }
    let output = Output::create(
        &out,
        &[
            project,
            exe.parent().unwrap(),
            &location.protected,
            &suite,
            &frozen.inventory,
        ],
    )?;
    let manifest = Manifest::new(exe, &frozen.digest, mode)?;
    let report = (|| {
        let csv = Lease::open(&frozen.inventory, &tracker, false)?;
        let bytes = csv.small(CHUNK, &clock)?;
        let _root = location.pin_root()?;
        let verified = ModelReader::inspect(&location.model, &tracker, &clock)?
            .verify(Some(&bytes), &clock)?;
        csv.recheck()?;
        clock.check()?;
        Ok(Report {
            id: verified.id,
            inventory: verified.inventory,
            hashes: verified.hashes,
        })
    })();
    let drain = Clock::drain();
    // Publishing can still fail or be cancelled. Preserve the inner outcome
    // before dropping the last input lease and entering the writer.
    *completed = report.as_ref().err().map_or(Some(0), Error::inner);
    drop(frozen);
    publish(
        output,
        &manifest,
        report,
        tracker.snapshot(),
        started.elapsed().as_millis(),
        &drain,
    )
}
