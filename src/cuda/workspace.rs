//! One device, two versioned state banks, one reusable transient workspace.
//! This diagnostic exercises memory and failure boundaries, not model inference.
use super::{
    Context, Result, Value, json,
    memory::{Arena, Block},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
#[cfg(feature = "cuda-graph-lab")]
pub(super) mod graph;
pub(super) mod handoff;
use super::budget::RESERVE;
const GUARD: usize = 256;
const LIMIT: usize = 4224;
const CANARY: u8 = 0xa5;
#[derive(Serialize)]
struct Slot {
    name: &'static str,
    start: usize,
    bytes: usize,
}
#[derive(Default, Serialize)]
struct Layout {
    slots: Vec<Slot>,
    bytes: usize,
}
impl Layout {
    fn add(&mut self, name: &'static str, bytes: usize) -> Result<()> {
        if bytes == 0 || self.slots.iter().any(|s| s.name == name) {
            return Err("invalid workspace slot".into());
        }
        let start = self
            .bytes
            .max(GUARD)
            .checked_next_multiple_of(GUARD)
            .ok_or("alignment overflow")?;
        let end = start
            .checked_add(bytes)
            .and_then(|v| v.checked_next_multiple_of(GUARD))
            .and_then(|v| v.checked_add(GUARD))
            .ok_or("workspace overflow")?;
        if end > 16 << 20 {
            return Err("arena cap".into());
        }
        self.slots.push(Slot { name, start, bytes });
        self.bytes = end;
        Ok(())
    }
}
#[derive(Serialize)]
struct Plan {
    state: Layout,
    work: Layout,
    total: usize,
}
impl Plan {
    fn new() -> Result<Self> {
        let mut state = Layout::default();
        let mut work = Layout::default();
        for name in [
            "gdn0", "gdn1", "gdn2", "qsa3", "gdn4", "gdn5", "gdn6", "qsa7",
        ] {
            let bytes = if name.starts_with("gdn") {
                (3 * 512 + 8 * 32 * 32) * 4
            } else {
                LIMIT * (128 * 3 + 128 / 4) * 4
            };
            state.add(name, bytes)?;
        }
        state.add("ple", 9 * 32 * 4 + 2 * 4)?;
        for (name, n) in [
            ("residual_a", 32),
            ("residual_b", 32),
            ("hidden", 8),
            ("gdn_frame", 13376),
            ("qsa_frame", 40539),
            ("moe_frame", 3644),
            ("logits_and_id", 248321),
        ] {
            work.add(name, n * 4)?;
        }
        let total = state
            .bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(work.bytes))
            .ok_or("budget overflow")?;
        Ok(Self { state, work, total })
    }
    fn admit(&self, free: usize) -> Result<()> {
        if free.saturating_sub(RESERVE) < self.total {
            return Err("workspace budget".into());
        }
        Ok(())
    }
}
struct Bank<'a> {
    parts: Vec<Block<'a>>,
    guards: Vec<(Block<'a>, usize)>,
}
impl<'a> Bank<'a> {
    fn bind(arena: &'a Arena<'a>, layout: &Layout) -> Result<Self> {
        let mut guards = vec![];
        let mut parts = vec![];
        let mut base = None;
        for s in &layout.slots {
            let (mut guard, n) = arena.guard()?;
            guard.upload(&vec![CANARY; n])?;
            let origin = *base.get_or_insert(guard.address());
            let block = arena.take(s.bytes)?;
            if block.address() != origin + s.start as u64 {
                return Err("workspace offset mismatch".into());
            }
            guards.push((guard, n));
            parts.push(block);
        }
        let (mut end, n) = arena.guard()?;
        end.upload(&vec![CANARY; n])?;
        guards.push((end, n));
        Ok(Self { parts, guards })
    }
    fn verify(&self) -> Result<()> {
        for (g, n) in &self.guards {
            let mut b = vec![0; *n];
            g.download(&mut b)?;
            if b.iter().any(|&v| v != CANARY) {
                return Err("workspace guard".into());
            }
        }
        Ok(())
    }
    fn copy_from(&mut self, old: &Self) -> Result<()> {
        if self.parts.len() != old.parts.len() {
            return Err("state bank layout".into());
        }
        for (dst, src) in self.parts.iter_mut().zip(&old.parts) {
            dst.copy_from(src)?;
        }
        Ok(())
    }
    fn pattern(&mut self, layout: &Layout, count: usize, tag: u8) -> Result<()> {
        for (i, s) in layout.slots.iter().take(count).enumerate() {
            self.parts[i].upload(&vec![tag + i as u8; s.bytes])?;
        }
        Ok(())
    }
    fn digest(&self, layout: &Layout) -> Result<String> {
        self.verify()?;
        let mut h = Sha256::new();
        for (s, b) in layout.slots.iter().zip(&self.parts) {
            let mut data = vec![0; s.bytes];
            b.download(&mut data)?;
            h.update(data);
        }
        Ok(format!("{:x}", h.finalize()))
    }
}
#[derive(Default)]
struct Cursor {
    position: usize,
}
impl Cursor {
    #[cfg(any(test, feature = "cuda-graph-lab"))]
    fn advance_span(&mut self, start: usize, len: usize, done: usize) -> Result<()> {
        if start != self.position || !(1..=512).contains(&len) || done != len || start > LIMIT - len
        {
            return Err("stale or incomplete span".into());
        }
        self.position = start + len;
        Ok(())
    }
    fn advance(&mut self, expected: usize, layers: usize) -> Result<()> {
        if self.position != expected || layers != 8 || expected >= LIMIT {
            return Err("stale or incomplete transition".into());
        }
        self.position += 1;
        Ok(())
    }
}
struct Workspace<'a> {
    live: Bank<'a>,
    private: Bank<'a>,
    scratch: Bank<'a>,
    cursor: Cursor,
}
impl Workspace<'_> {
    #[cfg(feature = "cuda-graph-lab")]
    fn commit_span(&mut self, start: usize, len: usize, done: usize) -> Result<()> {
        self.live.verify()?;
        self.private.verify()?;
        self.scratch.verify()?;
        self.cursor.advance_span(start, len, done)?;
        std::mem::swap(&mut self.live, &mut self.private);
        Ok(())
    }
    fn stage(&mut self) -> Result<()> {
        self.live.verify()?;
        self.private.verify()?;
        self.private.copy_from(&self.live)
    }
    fn commit(&mut self, expected: usize, layers: usize) -> Result<()> {
        self.live.verify()?;
        self.private.verify()?;
        self.scratch.verify()?;
        self.cursor.advance(expected, layers)?;
        std::mem::swap(&mut self.live, &mut self.private);
        Ok(())
    }
}
pub(super) fn probe(ctx: &Context, free: usize) -> Result<Value> {
    let plan = Plan::new()?;
    plan.admit(free)?;
    let a = Arena::new(ctx, free, plan.state.bytes)?;
    let b = Arena::new(ctx, free - plan.state.bytes, plan.state.bytes)?;
    let work = Arena::new(ctx, free - 2 * plan.state.bytes, plan.work.bytes)?;
    let mut ws = Workspace {
        live: Bank::bind(&a, &plan.state)?,
        private: Bank::bind(&b, &plan.state)?,
        scratch: Bank::bind(&work, &plan.work)?,
        cursor: Cursor::default(),
    };
    ws.live.pattern(&plan.state, 9, 1)?;
    let before = ws.live.digest(&plan.state)?;
    ws.stage()?;
    if ws.private.digest(&plan.state)? != before {
        return Err("device clone mismatch".into());
    }
    ws.private.pattern(&plan.state, 4, 32)?;
    if ws.private.digest(&plan.state)? == before
        || ws.commit(0, 4).is_ok()
        || ws.live.digest(&plan.state)? != before
    {
        return Err("partial commit".into());
    }
    ws.stage()?;
    if ws.private.digest(&plan.state)? != before {
        return Err("retry contaminated".into());
    }
    ws.private.pattern(&plan.state, 9, 64)?;
    ws.scratch.pattern(&plan.work, 7, 96)?;
    let (guard, n) = ws.private.guards.last_mut().unwrap();
    let mut corrupted = vec![CANARY; *n];
    corrupted[0] = 0;
    guard.upload(&corrupted)?;
    if ws.commit(0, 8).as_ref().err().map(String::as_str) != Some("workspace guard")
        || ws.live.digest(&plan.state)? != before
    {
        return Err("guard not enforced".into());
    }
    // Intentional corruption is confined to this disposable probe.
    corrupted[0] = CANARY;
    ws.private.guards.last_mut().unwrap().0.upload(&corrupted)?;
    ws.stage()?;
    ws.private.pattern(&plan.state, 9, 64)?;
    ws.commit(0, 8)?;
    let after = ws.live.digest(&plan.state)?;
    if after == before
        || ws.private.digest(&plan.state)? != before
        || ws.commit(0, 8).is_ok()
        || ws.cursor.position != 1
    {
        return Err("stale commit".into());
    }
    ws.stage()?;
    ws.scratch.pattern(&plan.work, 7, 112)?;
    if ws.live.digest(&plan.state)? != after || ws.private.digest(&plan.state)? != after {
        return Err("scratch alias".into());
    }
    let scratch = ws.scratch.digest(&plan.work)?;
    drop(ws);
    work.release()?;
    b.release()?;
    a.release()?;
    Ok(
        json!({"plan":plan,"reserved_bytes":RESERVE,"before":before,"after":after,"scratch":scratch,"position":1,"partial_rejected":true,"guard_rejected":true,"stale_rejected":true,"released":true}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_budget() {
        let plan = Plan::new().unwrap();
        assert!(plan.admit(plan.total + RESERVE).is_ok());
        assert!(plan.admit(plan.total + RESERVE - 1).is_err());
        assert!(plan.admit(0).is_err());
    }
    #[test]
    fn layout() {
        let plan = Plan::new().unwrap();
        for layout in [&plan.state, &plan.work] {
            let mut end = 0;
            for s in &layout.slots {
                assert_eq!(s.start % 256, 0);
                assert!(s.start >= end + 256);
                end = s.start + s.bytes;
            }
            assert_eq!(end.next_multiple_of(256) + 256, layout.bytes);
        }
    }
    #[test]
    fn span_atomicity() {
        let mut cursor = Cursor::default();
        for (start, len, done) in [
            (0, 0, 0),
            (0, 513, 513),
            (1, 127, 127),
            (0, 127, 126),
            (0, 127, 128),
            (0, usize::MAX, 0),
        ] {
            assert!(cursor.advance_span(start, len, done).is_err());
            assert_eq!(cursor.position, 0);
        }
        cursor.advance_span(0, 512, 512).unwrap();
        assert_eq!(cursor.position, 512);
        cursor.position = LIMIT - 4;
        assert!(cursor.advance_span(LIMIT - 4, 5, 5).is_err());
        cursor.advance_span(LIMIT - 4, 4, 4).unwrap();
        assert_eq!(cursor.position, LIMIT);
    }
    #[test]
    fn stale_and_partial() {
        let mut state = Cursor::default();
        assert!(state.advance(0, 7).is_err());
        assert_eq!(state.position, 0);
        state.advance(0, 8).unwrap();
        assert!(state.advance(0, 8).is_err());
        assert_eq!(state.position, 1);
        state.position = 4224;
        assert!(state.advance(4224, 8).is_err());
    }
    #[test]
    fn capacity_rejects_overflow() {
        let mut layout = Layout::default();
        assert!(layout.add("bad", usize::MAX).is_err());
        assert!(layout.add("bad", 0).is_err());
        assert!(layout.slots.is_empty());
    }
}
