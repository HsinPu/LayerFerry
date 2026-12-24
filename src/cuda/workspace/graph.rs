//! Opt-in Tiny bounded greedy graph. CPU only packs, launches and audits.
use super::{
    Arena, Bank, Block, Context, Cursor, Digest, Plan, Result, Sha256, Value, Workspace, json,
};
use crate::cuda::{check, cu};
use std::{
    ffi::{CStr, c_void},
    io::{self, Write},
    ptr,
};
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/graph.cubin"));
const EXTRA: usize = 12 << 20;
const VOCAB: usize = 248320;
const POINTS: [usize; 19] = [
    4, 5, 9, 10, 39, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4096,
];
fn width(n: usize) -> usize {
    (n / 4).min(512) * 4 + n % 4
}
pub(in crate::cuda) struct Schedule {
    prompt: Vec<u32>,
    limit: usize,
    retry: Option<usize>,
    chunk: usize,
    injection: Option<(usize, u32)>,
}
impl Schedule {
    pub(in crate::cuda) fn parse(action: &str) -> Option<Self> {
        let formula = |n: usize| {
            (0..n)
                .map(|i| ((17 * i + 42) % 8192) as u32)
                .collect::<Vec<_>>()
        };
        let injection = match action {
            "graph-stop44-1" => Some((1, 248044)),
            "graph-stop44-4" => Some((4, 248044)),
            "graph-stop44-8" => Some((8, 248044)),
            "graph-stop46-1" => Some((1, 248046)),
            "graph-stop46-4" => Some((4, 248046)),
            "graph-stop46-8" => Some((8, 248046)),
            _ => None,
        };
        let (prompt, limit, retry) = match action {
            _ if injection.is_some() => (formula(32), 8, None),
            "graph-one" => (vec![42], 1, None),
            "graph-retry" => (vec![42], 1, Some(0)),
            "graph-eight" => (vec![42], 8, None),
            "graph-eight-retry" => (vec![42], 8, Some(4)),
            "graph-ple" => (vec![7, 0, 42], 8, None),
            "graph-separator" => (vec![7, 248044, 42], 1, None),
            "graph-other-stop" => (vec![7, 248046, 42], 1, None),
            "graph-bounds" => (vec![0, 248319], 1, None),
            "graph-prompt" => (formula(32), 8, None),
            "graph-chunk127" | "graph-chunk512" => (formula(4096), 128, None),
            "graph-long" => (formula(4096), 128, None),
            "graph-long-retry" => (formula(4096), 128, Some(4159)),
            _ => return None,
        };
        Some(Self {
            prompt,
            limit,
            retry,
            injection,
            chunk: match action {
                "graph-chunk127" => 127,
                "graph-chunk512" => 512,
                _ => 1,
            },
        })
    }
}

struct Module(cu::CUmodule);
impl Drop for Module {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = cu::cuModuleUnload(self.0);
            }
        }
    }
}
impl Module {
    fn load() -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: only the embedded graph-specific sm_75 image, never user code.
        unsafe {
            check(cu::cuModuleLoadData(&mut raw, IMAGE.as_ptr().cast()))?;
        }
        Ok(Self(raw))
    }
    fn close(mut self) -> Result<()> {
        let raw = std::mem::replace(&mut self.0, ptr::null_mut());
        unsafe { check(cu::cuModuleUnload(raw)) }
    }
    fn run(
        &self,
        symbol: &CStr,
        grid: (u32, u32),
        buffers: [u64; 3],
        params: [u32; 2],
        extra: u64,
    ) -> Result<()> {
        let [mut a, mut b, mut c] = buffers;
        let [mut i, mut n] = params;
        let mut live = extra;
        let mut args = [
            ptr::from_mut(&mut a).cast::<c_void>(),
            ptr::from_mut(&mut b).cast(),
            ptr::from_mut(&mut c).cast(),
            ptr::from_mut(&mut i).cast(),
            ptr::from_mut(&mut n).cast(),
            ptr::from_mut(&mut live).cast(),
        ];
        let mut f = ptr::null_mut();
        // SAFETY: fixed private dispatch sites use three device pointers, two
        // u32s and optionally a fourth device pointer. Driver reads kernel arity.
        // All referenced storage is owned by probe until after synchronization.
        unsafe {
            check(cu::cuModuleGetFunction(&mut f, self.0, symbol.as_ptr()))?;
            check(cu::cuLaunchKernel(
                f,
                grid.0,
                1,
                1,
                grid.1,
                1,
                1,
                0,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
            check(cu::cuCtxSynchronize())
        }
    }
}
fn read(block: &Block<'_>, n: usize) -> Result<Vec<u8>> {
    let mut b = vec![0; n];
    block.download(&mut b)?;
    Ok(b)
}
fn finite(bytes: &[u8]) -> Result<()> {
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() || words.iter().any(|&x| !f32::from_le_bytes(x).is_finite()) {
        return Err("nonfinite graph output".into());
    }
    Ok(())
}
struct Graph<'a> {
    module: Module,
    params: Vec<Block<'a>>,
    link: Block<'a>,
    rows: Block<'a>,
}
impl Graph<'_> {
    fn forward(
        &self,
        ws: &mut Workspace<'_>,
        position: usize,
        stop: usize,
        project: bool,
        force: Option<u32>,
    ) -> Result<Vec<u8>> {
        if !matches!(stop, 4 | 8)
            || position >= super::LIMIT
            || position < ws.cursor.position
            || position - ws.cursor.position >= 512
        {
            return Err("decode bound".into());
        }
        let pos = position as u32;
        let n = pos + 1;
        let s = &ws.scratch.parts;
        let x = s[0].address();
        let tmp = s[1].address();
        let hidden = s[2].address();
        let head = s[6].address();
        let model = self.params[0].address();
        let link = self.link.address();
        let m = &self.module;
        let mut trace = vec![0xff; 64];
        m.run(
            c"graph_embed",
            (1, 32),
            [model, x, self.rows.address() + 64],
            [pos, 0],
            0,
        )?;
        for i in 0..stop {
            if i == 1 {
                m.run(
                    c"graph_ple",
                    (1, 1),
                    [model, x, ws.private.parts[8].address()],
                    [pos, 0],
                    self.rows.address(),
                )?;
                trace[..64].copy_from_slice(&read(&self.rows, 68)?[..64]);
            }
            let p = self.params[1 + 2 * i].address();
            let state = ws.private.parts[i].address();
            let qsa = i % 4 == 3;
            let frame = s[if qsa { 4 } else { 3 }].address();
            m.run(c"graph_mix", (1, 1), [model, x, link], [2 * i as u32, 0], 0)?;
            if qsa {
                m.run(c"lf_append", (1, 128), [p, state, frame], [pos, n], link)?;
                if n.is_multiple_of(4) {
                    m.run(c"lf_group", (1, 128), [p, state, frame], [pos, n], 0)?;
                }
                m.run(c"lf_select", (1, 256), [p, state, frame], [0, n], link)?;
                m.run(c"lf_attend", (16, 256), [p, state, frame], [0, n], link)?;
                m.run(c"lf_output", (1, 8), [p, state, frame], [0, 1], 0)?;
            } else {
                m.run(c"lf_gdn", (1, 256), [p, state, frame], [pos, 1], link)?;
            }
            m.run(
                c"graph_add",
                (1, 32),
                [frame, x, tmp],
                [u32::from(qsa), 0],
                link,
            )?;
            // Read-only diagnostics. All layer-to-layer operands stay on the device.
            let att = read(&self.link, 148)?;
            trace.extend_from_slice(&att[..32]);
            trace.extend_from_slice(&att[48..80]);
            m.run(
                c"graph_mix",
                (1, 1),
                [model, tmp, link],
                [2 * i as u32 + 1, 0],
                0,
            )?;
            let moe = s[5].address();
            m.run(
                c"lf_moe",
                (1, 256),
                [self.params[2 + 2 * i].address(), moe, 0],
                [0, 0],
                link,
            )?;
            m.run(c"graph_add", (1, 32), [moe, tmp, x], [2, 0], link)?;
            let mlp = read(&self.link, 148)?;
            trace.extend_from_slice(&mlp[..32]);
            trace.extend_from_slice(&mlp[80..144]);
            trace.extend_from_slice(&mlp[48..80]);
            trace.extend_from_slice(&read(&s[0], 128)?);
            if qsa {
                let indexes = read(&s[4], 40539 * 4)?;
                let start = (512 + 1056) * 4;
                trace.extend_from_slice(&indexes[start..start + 4 * width(n as usize)]);
            }
            // PLE rows are populated only when layer 1 starts.
            finite(&trace[if i == 0 { 64 } else { 0 }..]).map_err(|e| format!("layer {i}: {e}"))?;
        }
        if stop == 8 && project {
            m.run(c"graph_hidden", (1, 1), [model, x, hidden], [0, 0], 0)?;
            m.run(
                c"graph_logits",
                ((VOCAB as u32).div_ceil(256), 256),
                [model, hidden, head],
                [0, 0],
                0,
            )?;
            if let Some(id) = force {
                if !stopped(id) {
                    return Err("invalid controlled stop".into());
                }
                m.run(c"graph_stop_score", (1, 1), [0, 0, head], [id, 0], 0)?;
            }
            m.run(c"lf_greedy", (1, 256), [0, 0, head], [0, 0], 0)?;
            trace.extend_from_slice(&read(&s[2], 32)?);
            trace.extend_from_slice(&read(&s[6], (VOCAB + 1) * 4)?);
            finite(&trace)?;
        }
        Ok(trace)
    }
}
const CYCLE: [&str; 8] = [
    "graph-prompt",
    "graph-stop44-1",
    "graph-eight-retry",
    "graph-ple",
    "graph-stop46-4",
    "graph-one",
    "graph-stop44-8",
    "graph-bounds",
];
fn available() -> Result<usize> {
    let (mut free, mut total) = (0, 0);
    // SAFETY: current private context, no pending transfers when sampling.
    unsafe {
        check(cu::cuCtxSynchronize())?;
        check(cu::cuMemGetInfo_v2(&mut free, &mut total))?;
    }
    Ok(free)
}
fn clear(graph: &mut Graph<'_>, ws: &mut Workspace<'_>, plan: &Plan) -> Result<()> {
    ws.live.verify()?;
    ws.private.verify()?;
    ws.scratch.verify()?;
    for bank in [&mut ws.live, &mut ws.private] {
        for (block, s) in bank.parts.iter_mut().zip(&plan.state.slots) {
            block.upload(&vec![0; s.bytes])?;
        }
    }
    for (block, s) in ws.scratch.parts.iter_mut().zip(&plan.work.slots) {
        block.upload(&vec![0xff; s.bytes])?;
    }
    graph.link.upload(&[0xff; 148])?;
    graph.rows.upload(&[0xff; 68])?;
    ws.cursor = Cursor::default();
    Ok(())
}
fn reset_proof(graph: &Graph<'_>, ws: &Workspace<'_>, plan: &Plan) -> Result<Value> {
    let mut hash = Sha256::new();
    hash.update(read(&graph.link, 148)?);
    hash.update(read(&graph.rows, 68)?);
    Ok(
        json!({"cursor":ws.cursor.position,"live":ws.live.digest(&plan.state)?,"private":ws.private.digest(&plan.state)?,"scratch":ws.scratch.digest(&plan.work)?,"feedback":format!("{:x}",hash.finalize())}),
    )
}
pub(in crate::cuda) fn probe(
    ctx: &Context,
    admission: crate::cuda::budget::Sample,
    action: &str,
    schedule: Option<Schedule>,
) -> Result<Value> {
    if action != "graph-reload" {
        return cycle(ctx, admission, action, schedule);
    }
    let mut rounds = Vec::new();
    for index in 0..3 {
        let before = crate::cuda::memory::counts();
        let report = cycle(ctx, crate::cuda::budget::sample(ctx)?, action, None)?;
        let after = crate::cuda::memory::counts();
        let bytes = report["arena_bytes"]
            .as_u64()
            .ok_or("missing arena budget")?;
        if before[..2] != before[2..]
            || after[..2] != after[2..]
            || after[0] - before[0] != 4
            || after[1] - before[1] != bytes
        {
            return Err("arena lifecycle mismatch".into());
        }
        rounds.push(json!({"index":index,"start":before,"end":after,"run":report}));
    }
    Ok(json!({"pid":std::process::id(),"rounds":rounds}))
}
fn cycle(
    ctx: &Context,
    admission: crate::cuda::budget::Sample,
    action: &str,
    schedule: Option<Schedule>,
) -> Result<Value> {
    let free = admission.ceiling;
    let multiple = matches!(action, "graph-resident" | "graph-reload");
    let packed = crate::graph_pack::load(ctx.1)?;
    let plan = Plan::new()?;
    plan.admit(free.saturating_sub(EXTRA))?;
    let a = Arena::new(ctx, free, plan.state.bytes)?;
    let b = Arena::new(ctx, free - plan.state.bytes, plan.state.bytes)?;
    let work = Arena::new(ctx, free - 2 * plan.state.bytes, plan.work.bytes)?;
    let extra = Arena::new(ctx, free - plan.total, EXTRA)?;
    let mut ws = Workspace {
        live: Bank::bind(&a, &plan.state)?,
        private: Bank::bind(&b, &plan.state)?,
        scratch: Bank::bind(&work, &plan.work)?,
        cursor: Cursor::default(),
    };
    let mut params = Vec::new();
    for bytes in packed {
        let mut p = extra.take(bytes.len())?;
        p.upload(&bytes)?;
        params.push(p);
    }
    let mut graph = Graph {
        module: Module::load()?,
        params,
        link: extra.take(148)?,
        rows: extra.take(68)?,
    };
    clear(&mut graph, &mut ws, &plan)?;
    let (trace, mut result) = if multiple {
        let initial = reset_proof(&graph, &ws, &plan)?;
        let baseline = available()?;
        let mut requests = Vec::new();
        let mut jobs = CYCLE.repeat(4);
        if action == "graph-reload" {
            jobs.insert(16, "graph-chunk512");
        }
        for (seq, name) in jobs.into_iter().enumerate() {
            let job = Schedule::parse(name).ok_or("missing resident schedule")?;
            let (bytes, receipt) = request(&mut graph, &mut ws, &plan, job)?;
            drop(bytes);
            clear(&mut graph, &mut ws, &plan)?;
            let proof = reset_proof(&graph, &ws, &plan)?;
            if proof != initial {
                return Err("residual request state".into());
            }
            requests.push(
                json!({"seq":seq,"action":name,"result":receipt,"reset":proof,"free":available()?}),
            );
        }
        (
            Vec::new(),
            json!({"pid":std::process::id(),"before":admission.driver_free,"admission":admission,"resident":baseline,"initial":initial,"requests":requests,"arena_bytes":plan.total+EXTRA}),
        )
    } else {
        request(
            &mut graph,
            &mut ws,
            &plan,
            schedule.ok_or("unknown schedule")?,
        )?
    };
    graph.module.close()?;
    drop(ws);
    work.release()?;
    b.release()?;
    a.release()?;
    extra.release()?;
    if multiple {
        result["after_release"] = json!(available()?);
    }
    io::stdout()
        .lock()
        .write_all(&trace)
        .map_err(|e| e.to_string())?;
    Ok(result)
}
fn request<'a>(
    graph: &mut Graph<'a>,
    ws: &mut Workspace<'a>,
    plan: &Plan,
    schedule: Schedule,
) -> Result<(Vec<u8>, Value)> {
    if ws.cursor.position != 0 {
        return Err("stale request cursor".into());
    }
    let Schedule {
        prompt,
        limit,
        retry: retry_at,
        chunk,
        injection,
    } = schedule;
    if prompt.is_empty() || !matches!(limit, 1 | 8 | 128) || prompt.len() > super::LIMIT - limit + 1
    {
        return Err("unsupported graph length".into());
    }
    graph.link.upload(&[0xff; 148])?;
    // Only prompt IDs are uploaded; generated tokens are copied on device.
    let mut seed = [0xff; 68];

    let mut states = Vec::new();
    let mut generated = Vec::new();
    let mut consumed = Vec::new();
    let mut trace = Vec::new();
    let mut reason = "limit";
    let mut sampled = Vec::new();
    let mut scores = Vec::new();
    let mut memory = Vec::new();
    let mut feedback_count = 0usize;
    let mut retried = false;
    let mut boundary = Value::Null;
    let total = prompt.len() + limit - 1;
    let mut commits = Vec::new();
    let mut done = 0;
    let mut prefix = None;
    for pos in 0..total {
        // Cursor stays at the published prefix until every row has completed eight layers.
        let start = ws.cursor.position;
        let span = if start < prompt.len() {
            chunk.min(prompt.len() - start)
        } else {
            1
        };
        if pos != start + done || done >= span {
            return Err("noncontiguous span".into());
        }
        let n = pos + 1;
        let decode = n >= prompt.len();
        let capture = if limit == 128 {
            POINTS.contains(&n) || n == total
        } else {
            decode
        };
        let project = decode || capture;
        if let Some(&id) = prompt.get(pos) {
            seed[64..].copy_from_slice(&(id as f32).to_le_bytes());
            graph.rows.upload(&seed)?;
        }
        let input = token(&read(&graph.rows, 68)?)?;
        if Some(&input) != prompt.get(pos).or_else(|| generated.last()) {
            return Err("device feedback mismatch".into());
        }
        let paired = limit == 128 && pos == 4159;
        let audit = capture || paired || retry_at == Some(pos) || span > 1;
        let mut discard = Value::Null;
        if done == 0 {
            prefix = if audit {
                Some(ws.live.digest(&plan.state)?)
            } else {
                None
            };
        }
        let before = prefix.as_ref();
        if retry_at == Some(pos) {
            ws.stage()?;
            let _discard = graph.forward(ws, pos, 4, false, None)?;
            let dirty = ws.private.digest(&plan.state)?;
            if before == Some(&dirty)
                || ws.commit(pos, 4).err().as_deref() != Some("stale or incomplete transition")
            {
                return Err("partial commit was not rejected as expected".into());
            }
            let live = ws.live.digest(&plan.state)?;
            if before != Some(&live)
                || ws.cursor.position != pos
                || token(&read(&graph.rows, 68)?)? != input
            {
                return Err("prefix rollback failure".into());
            }
            discard = json!({"dirty":dirty,"live":live,"position":ws.cursor.position,"layers":4});
            retried = true;
        }
        if done == 0 {
            ws.stage()?;
        }
        let restored = if audit && done == 0 {
            Some(ws.private.digest(&plan.state)?)
        } else {
            None
        };
        if done == 0 && restored.as_ref() != before {
            return Err("dirty retry".into());
        }
        let force =
            injection.and_then(|(at, id)| (decode && generated.len() + 1 == at).then_some(id));
        let mut step = graph.forward(ws, pos, 8, project, force)?;
        let mut prediction = None;
        if project {
            let id = token(&step)?;
            step.truncate(step.len() - 4);
            let k = step.len() - 4 * VOCAB + id as usize * 4;
            let score = f32::from_le_bytes(step[k..k + 4].try_into().unwrap());
            if decode {
                prediction = Some((id, score));
            }
        }
        done += 1;
        let publish = done == span;
        let state = if capture || paired || (audit && publish) {
            Some(ws.private.digest(&plan.state)?)
        } else {
            None
        };
        if state.is_some() && state.as_ref() == before {
            return Err("no device state".into());
        }
        if publish {
            ws.commit_span(start, span, done)?;
            if audit
                && (Some(ws.live.digest(&plan.state)?) != state
                    || Some(&ws.private.digest(&plan.state)?) != before)
            {
                return Err("commit mismatch".into());
            }
            if n <= prompt.len() {
                commits.push(ws.cursor.position);
            }
            done = 0;
        } else if capture && Some(&ws.live.digest(&plan.state)?) != before {
            return Err("unpublished span changed live state".into());
        }
        if paired {
            boundary = json!({"position":pos,"input":input,"before":before,"discard":discard,"restored":restored,"committed":state});
        }
        consumed.push(input);
        if capture {
            states.push(state.ok_or("missing snapshot")?);
            sampled.push(n);
            trace.extend_from_slice(&step);
        }
        if n == 1 || n % 512 == 0 || n == total {
            let (mut available, mut size) = (0, 0);
            unsafe {
                check(cu::cuMemGetInfo_v2(&mut available, &mut size))?;
            }
            memory.push((n, available));
            if limit == 128 {
                eprintln!("position {n} free {available}");
            }
        }
        if let Some((id, score)) = prediction {
            generated.push(id);
            scores.push(score);
            if stopped(id) {
                reason = "stop";
                break;
            }
            if n < total {
                graph
                    .rows
                    .copy_range(&ws.scratch.parts[6], VOCAB * 4, 64, 4)?;
                feedback_count += 1;
            }
        }
    }
    if done != 0 || ws.cursor.position != consumed.len() {
        return Err("incomplete publication".into());
    }
    let steps = ws.cursor.position;
    let id = *generated.last().ok_or("no generated ID")?;
    let state = states.last().ok_or("missing final state")?;
    let last_input = token(&read(&graph.rows, 68)?)?;
    if feedback_count + 1 != generated.len()
        || Some(&last_input) != consumed.last()
        || &ws.live.digest(&plan.state)? != state
    {
        return Err("post-generation state changed".into());
    }
    if let Some((at, target)) = injection
        && (reason != "stop" || id != target || generated.len() != at)
    {
        return Err("stop control not observed".into());
    }
    let result = json!({"last_input":last_input,"feedback_count":feedback_count,"injection":injection,"chunk":chunk,"prefill_commits":commits,"boundary":boundary,"input":prompt[0],"prompt_len":prompt.len(),"sampled":sampled,"scores":scores,"memory":memory,"layers":8,"position":steps,"steps":steps,"rollback":retried,"retry_at":retry_at,"fallback":false,"id":id,"generated":generated,"consumed":consumed,"states":states,"reason":reason,"feedback":"device","state":state,"trace":format!("{:x}",Sha256::digest(&trace)),"cubin":format!("{:x}",Sha256::digest(IMAGE)),"arena_bytes":plan.total+EXTRA});
    Ok((trace, result))
}
fn token(data: &[u8]) -> Result<u32> {
    let (words, tail) = data.as_chunks::<4>();
    if !tail.is_empty() {
        return Err("misaligned ID".into());
    }
    let raw = f32::from_le_bytes(*words.last().ok_or("missing ID")?);
    if !raw.is_finite() || raw < 0. || raw >= VOCAB as f32 || raw.fract() != 0. {
        return Err("bad device ID".into());
    }
    Ok(raw as u32)
}
fn stopped(id: u32) -> bool {
    matches!(id, 248044 | 248046)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stop_and_bounds() {
        assert!(stopped(248044) && stopped(248046));
        assert!(!stopped(0) && !stopped(248319));
        for v in [f32::NAN, -1., 0.5, 248320.] {
            assert!(token(&v.to_le_bytes()).is_err());
        }
        assert!(token(&[]).is_err());
        assert_eq!(token(&248319f32.to_le_bytes()).unwrap(), 248319);
    }
}
