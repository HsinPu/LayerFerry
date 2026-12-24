//! Fixed T02 diagnostic. Digest each vocabulary immediately; never retain all rows.
use super::*;
use crate::{
    context::Sequence as State,
    contract::identity::{hash, hex},
};
use serde_json::json;
use std::io::Write;
fn digest(scores: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(scores));
    for score in scores {
        bytes.extend_from_slice(&score.to_le_bytes());
    }
    hex(&hash(&bytes))
}
#[doc(hidden)]
pub fn workstation_rows() -> Result<()> {
    let engine = super::super::stations::load()?;
    let series: Vec<_> = (0..4224).map(|i| (17 * i + 42) % 8192).collect();
    let mut out = std::io::stdout().lock();
    for (name, n, chunk, force, greedy) in [
        ("one", 1, 1, 0, 0),
        ("ple", 3, 3, 0, 0),
        ("ple-cut", 3, 2, 0, 0),
        ("replay", 32, 8, 8, 0),
        ("greedy", 32, 8, 0, 8),
        ("long", 4096, 512, 128, 0),
    ] {
        let prompt = if n == 3 {
            &[7, 0, 42][..]
        } else {
            &series[..n]
        };
        let req = Request {
            ids: prompt,
            max_new_tokens: greedy,
            chunk_size: chunk,
            trace: false,
        };
        let mut case = observation::Case {
            capacity: n + force,
            forced: &series[n..n + force],
            ..Default::default()
        };
        let result = if force > 0 {
            engine.execute(req, Some(&mut case))?
        } else {
            engine.generate(req)?
        };
        let feedback = if force > 0 {
            case.forced
        } else {
            &result.generated_ids
        };
        let mut state = State::default();
        let mut ticket = 0;
        let mut last = String::new();
        for part in prompt.chunks(chunk).chain(
            feedback
                .iter()
                .take(feedback.len().saturating_sub(1))
                .map(std::slice::from_ref),
        ) {
            let start = state.position;
            let mut packet = Vec::new();
            state.commit_span(start,part.len(),|s|{
                for &id in part{
                    running()?;
                    let pos=s.position;let mut trace=RowTrace::default();
                    let x=engine.graph.row(id,s,Some(&mut trace))?;
                    let logits=engine.graph.project(&x,Some(&mut trace))?;
                    let (best,score)=argmax(&logits)?;last=digest(&logits);
                    if force>0 && pos+1==start+part.len() && case.observations.get(ticket)!=Some(&(pos,best,score)){return Err(Error::compute("boundary prediction drift"));}
                    writeln!(packet,"{}",json!({"case":name,"position":pos,"ticket":ticket,"id":id,"residual":x,"hidden":trace.hidden,"best":best,"score":score,"sha":last,"ple":if n==3{Some(trace.ple_rows)}else{None}})).map_err(Error::write)?;
                }Ok(())
            })?;
            out.write_all(&packet).map_err(Error::write)?;
            ticket += 1;
        }
        if result.processed != state.position
            || result.forwards != ticket
            || last != digest(&result.logits)
            || case.emitted != force
            || case.tail != case.forced.last().copied()
        {
            return Err(Error::compute("all row replay drift"));
        }
        writeln!(out,"{}",json!({"end":name,"processed":result.processed,"forwards":ticket,"model":engine.model_id(),"forced":case.emitted,"tail":case.tail,"generated":result.generated_ids,"stop":result.stop_reason,"last":last})).map_err(Error::write)?;
    }
    Ok(())
}
