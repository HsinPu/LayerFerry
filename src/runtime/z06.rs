//! Fixed Z06 CPU comparison workspace and evidence budgets, in bytes.
use crate::Result;
use serde::Serialize;
use std::io::Write;

#[derive(Serialize)]
struct Plan {
    tickets: u64,
    full_pair_bytes: u64,
    sample_pair_bytes: u64,
    retained_bytes: u64,
    archive_bytes: u64,
    event_bytes: u64,
    terminal_bytes: u64,
    disk_bytes: u64,
    workspace_bytes: u64,
}
fn state(rows: u64) -> u64 {
    238728 + 589824 * rows.div_ceil(256)
}
impl Plan {
    fn new(long: bool) -> Self {
        let (last, tickets, events, samples, full) = if long {
            let ends = (1..=8).map(|i| 512 * i).chain(4097..=4223);
            (4223, 135, 139, 9, 2 * ends.map(state).sum::<u64>())
        } else {
            (39, 78, 78, 39, 156 * state(39))
        };
        let bytes = state(last) + 4 * crate::model::profiles::VOCAB as u64;
        let archive = bytes + (256 << 10);
        let terminal = 256 << 10;
        Self {
            tickets,
            full_pair_bytes: full,
            sample_pair_bytes: 2 * bytes,
            retained_bytes: 2 * samples * bytes,
            archive_bytes: archive,
            event_bytes: events * 4096,
            terminal_bytes: terminal,
            disk_bytes: (2 * samples + 1) * archive + events * 4096 + terminal,
            workspace_bytes: 14 * archive + (32 << 20),
        }
    }
    fn admit(&self, work: u64, quota: u64, free: u64) -> &'static str {
        if work < self.workspace_bytes {
            "BUDGET/POOL_LIMIT"
        } else if quota.min(free) < self.disk_bytes {
            "EVIDENCE/INCOMPLETE"
        } else {
            "ADMIT"
        }
    }
}
#[doc(hidden)]
pub fn workstation_z06() -> Result<()> {
    let mut out = std::io::stdout().lock();
    for long in [false, true] {
        let plan = Plan::new(long);
        let w = plan.workspace_bytes;
        let d = plan.disk_bytes;
        let limits = [
            [w, d, d],
            [w - 1, d, d],
            [w, d - 1, d],
            [w, d, d - 1],
            [w, d, 0],
            [w - 1, 0, 0],
            [1 << 30, 2 << 30, u64::MAX],
        ];
        let decisions = limits.map(|[work, quota, free]| plan.admit(work, quota, free));
        writeln!(out,"{}",serde_json::json!({"mode":if long{"long"}else{"short"},"plan":plan,"limits":limits,"decisions":decisions,"full_exceeds":plan.full_pair_bytes>(2<<30)})).map_err(crate::Error::write)?;
    }
    Ok(())
}
