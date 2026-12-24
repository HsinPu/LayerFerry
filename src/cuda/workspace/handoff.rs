//! Synthetic transport: state slots are opaque sinks, not real KV or GDN data.
use super::{Arena, Bank, Context, Cursor, Digest, Plan, Result, Sha256, Value, Workspace, json};
use std::io::{self, Read};
const PIN: &str = "1c58a4bd2aa13ac5460c673f500f8f20d04fb986780f4b52e54e61ebf0ab059e";
const WIDTH: usize = 128;
const COUNT: usize = 8;
const SOURCE: usize = 3; // temporarily borrow the unused GDN diagnostic scratch
fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
#[derive(Default)]
struct Ticket {
    generation: usize,
    next: usize,
    failed: bool,
}
impl Ticket {
    fn step(&mut self, generation: usize, index: usize, matching: bool) -> Result<()> {
        if self.failed
            || generation != self.generation
            || index != self.next
            || index >= COUNT
            || !matching
        {
            self.failed = true;
            return Err("invalid handoff".into());
        }
        self.next += 1;
        Ok(())
    }
    fn finish(self, ws: &mut Workspace<'_>) -> Result<()> {
        if self.failed || self.next != COUNT {
            return Err("incomplete handoff".into());
        }
        ws.commit(self.generation, self.next)
    }
}
fn transfer(
    ws: &mut Workspace<'_>,
    ticket: &mut Ticket,
    index: usize,
    expected: &[u8],
    corrupt: bool,
) -> Result<String> {
    if index >= COUNT || expected.len() != WIDTH {
        return Err("bad slot".into());
    }
    let (ping, source) = ws.scratch.parts.split_at_mut(SOURCE);
    let dst = &mut ping[index % 2];
    dst.copy_range(&source[0], index * WIDTH, 0, WIDTH)?;
    if corrupt {
        dst.copy_range(&source[0], 0, 0, WIDTH)?;
    }
    let mut observed = [0; WIDTH];
    dst.download(&mut observed)?;
    ticket.step(ws.cursor.position, index, observed == expected)?;
    ws.private.parts[index].copy_range(dst, 0, 0, WIDTH)?;
    Ok(digest(&observed))
}
pub(in crate::cuda) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let mut packet = Vec::new();
    io::stdin()
        .lock()
        .take((WIDTH * COUNT + 1) as u64)
        .read_to_end(&mut packet)
        .map_err(|e| e.to_string())?;
    if packet.len() != WIDTH * COUNT || digest(&packet) != PIN {
        return Err("handoff input mismatch".into());
    }
    let rows = packet.as_chunks::<WIDTH>().0;
    let plan = Plan::new()?;
    plan.admit(free)?;
    let a = Arena::new(ctx, free, plan.state.bytes)?;
    let b = Arena::new(ctx, free - plan.state.bytes, plan.state.bytes)?;
    let scratch = Arena::new(ctx, free - 2 * plan.state.bytes, plan.work.bytes)?;
    let mut ws = Workspace {
        live: Bank::bind(&a, &plan.state)?,
        private: Bank::bind(&b, &plan.state)?,
        scratch: Bank::bind(&scratch, &plan.work)?,
        cursor: Cursor::default(),
    };
    for (block, s) in ws.live.parts.iter_mut().zip(&plan.state.slots) {
        block.upload(&vec![0; s.bytes])?;
    }
    let mut src = vec![0; plan.work.slots[SOURCE].bytes];
    src[..packet.len()].copy_from_slice(&packet);
    ws.scratch.parts[SOURCE].upload(&src)?;
    let before = ws.live.digest(&plan.state)?;
    let mut partial = vec![];
    for cut in 1..=COUNT {
        ws.stage()?;
        let mut ticket = Ticket::default();
        for (i, row) in rows.iter().take(cut).enumerate() {
            transfer(&mut ws, &mut ticket, i, row, false)?;
        }
        partial.push(ws.private.digest(&plan.state)?);
        // Also cancel after the final slot but before the publication barrier.
        if cut == COUNT {
            ticket.failed = true;
        }
        if ticket.finish(&mut ws).is_ok()
            || ws.cursor.position != 0
            || ws.live.digest(&plan.state)? != before
        {
            return Err("cancel leaked".into());
        }
    }
    ws.stage()?;
    let mut fault = Ticket::default();
    for (i, row) in rows.iter().take(4).enumerate() {
        transfer(&mut ws, &mut fault, i, row, false)?;
    }
    if transfer(&mut ws, &mut fault, 4, &rows[4], true)
        .as_ref()
        .err()
        .map(String::as_str)
        != Some("invalid handoff")
        || fault.finish(&mut ws).is_ok()
        || ws.live.digest(&plan.state)? != before
    {
        return Err("corruption accepted".into());
    }
    ws.stage()?;
    if ws.private.digest(&plan.state)? != before {
        return Err("dirty retry".into());
    }
    let mut ticket = Ticket::default();
    let mut hashes = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        hashes.push(transfer(&mut ws, &mut ticket, i, row, false)?);
    }
    if ws.private.parts[0]
        .copy_range(&ws.scratch.parts[0], 1, 0, WIDTH)
        .is_ok()
        || ws.private.parts[0]
            .copy_range(&ws.scratch.parts[0], 0, usize::MAX, 1)
            .is_ok()
    {
        return Err("bounds accepted".into());
    }
    ticket.finish(&mut ws)?;
    let after = ws.live.digest(&plan.state)?;
    if ws.commit(0, COUNT).is_ok()
        || ws.cursor.position != 1
        || after != partial[COUNT - 1]
        || ws.private.digest(&plan.state)? != before
    {
        return Err("handoff publication failure".into());
    }
    drop(ws);
    scratch.release()?;
    b.release()?;
    a.release()?;
    Ok(
        json!({"scope":"transport-only","graph":false,"position":1,"before":before,"partial":partial,"after":after,"rows":hashes,"corrupt_rejected":true,"stale_rejected":true}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skip_duplicate_and_stale_poison_ticket() {
        for (g, i) in [(0, 0), (0, 2), (1, 1)] {
            let mut t = Ticket::default();
            t.step(0, 0, true).unwrap();
            assert!(t.step(g, i, true).is_err());
            assert!(t.step(0, 1, true).is_err());
        }
    }
    #[test]
    fn bad_bytes_poison_ticket() {
        let mut t = Ticket::default();
        assert!(t.step(0, 0, false).is_err());
        assert!(t.step(0, 0, true).is_err());
    }
}
