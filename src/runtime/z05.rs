//! Two logical CPU owners. Return raw slots for independent NumPy verification.
use crate::{
    Error, Result, RowTrace, TinyEngine,
    context::Sequence,
    experts::{Plan, Route, Stamp},
};
use serde_json::json;
use std::io::Write;
fn split_row(
    engine: &TinyEngine,
    state: &mut Sequence,
    token: u32,
    limit: usize,
    ticket: u64,
    lose_last: bool,
) -> Result<([f32; 32], usize)> {
    let graph = &engine.graph;
    let mut visits = 0;
    let instance = 1 + u64::from(engine.layout == crate::model::quant::layout::MIXED);
    let out = graph.row_with_moe(token, state, None, |layer, x| {
        let route = graph.route_moe(layer, x)?;
        let routes = [route];
        let plan = Plan::new(
            Stamp {
                instance,
                ticket,
                layer,
                visit: layer,
            },
            limit,
            &routes,
        )?;
        let mut batch = graph.dispatch(&plan, std::slice::from_ref(x))?;
        if lose_last && layer == 7 {
            batch.replies.pop();
        }
        let output = plan.merge_parts(batch.replies.chunks(3).rev(), [batch.shared.as_slice()])?;
        visits += 1;
        Ok((output[0], route.ids, route.weights))
    })?;
    Ok((out, visits))
}

fn pass(
    engine: &TinyEngine,
    layer: usize,
    inputs: &[[f32; 8]],
    routes: &[Route],
    kind: &str,
) -> Result<Vec<[f32; 8]>> {
    let mut out = std::io::stdout().lock();
    let mut baseline = None;
    for (index, local_end) in [32, 24, 16].into_iter().enumerate() {
        let stamp = Stamp {
            ticket: 1 + index as u64 + 3 * u64::from(kind == "observed"),
            layer,
            visit: layer,
            instance: 1 + u64::from(engine.layout == crate::model::quant::layout::MIXED),
        };
        let plan = Plan::new(stamp, local_end, routes)?;
        let mut got = engine.graph.dispatch(&plan, inputs)?;

        let output = plan.merge(&got.replies, &got.shared)?;
        got.replies.reverse();
        got.shared.reverse();
        if output != plan.merge_parts(got.replies.chunks(5).rev(), got.shared.chunks(2))?
            || baseline.as_ref().is_some_and(|x| x != &output)
        {
            return Err(Error::compute("partition drift"));
        }
        let mut slots = vec![[[0.; 8]; 8]; inputs.len()];
        let mut shared = vec![[0.; 8]; inputs.len()];
        for part in &got.replies {
            slots[part.job.row][part.job.slot] = part.raw;
        }
        for part in &got.shared {
            shared[part.row] = part.value;
        }
        let (router, shared_scale): (Vec<_>, Vec<_>) = inputs
            .iter()
            .map(|x| engine.graph.moe_gates(layer, x))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let masks: Vec<_> = (0..routes.len()).map(|r| plan.masks(r)).collect();
        let ids: Vec<_> = routes.iter().map(|r| r.ids).collect();
        let weights: Vec<_> = routes.iter().map(|r| r.weights).collect();
        baseline = Some(output.clone());
        writeln!(
            out,
            "{}",
            json!({"layer":layer,"kind":kind,"layout":engine.layout,
                "model":engine.model_id(),"inputs":inputs,"ids":ids,"weights":weights,
                "router":router,"shared_scale":shared_scale,"slots":slots,"shared":shared,
                "masks":masks,"limit":local_end,"remote_rows":got.remote_inputs,
                "remote_slots":got.remote_slots,"output":output})
        )
        .map_err(Error::write)?;
    }

    baseline.ok_or_else(|| Error::compute("missing dispatch"))
}
fn fixed(engine: &TinyEngine, layer: usize) -> Result<()> {
    let input = std::array::from_fn(|i| (((37 * i + 11) % 127) as f32 - 63.) / 64.);
    let (serial, ids, weights) = engine.graph.probe_moe(layer, &input)?;
    let mut routes = vec![Route { ids, weights }];
    let mass = [8., 7., 6., 5., 4., 3., 2., 1.];
    for last in [24, 15, 16, 23, 31] {
        routes.push(Route::masses([0, 1, 2, 3, 4, 5, 6, last], mass)?);
    }
    for ids in [
        [24, 25, 26, 27, 28, 29, 30, 31],
        [0, 1, 2, 3, 24, 25, 26, 27],
        [0, 24, 25, 26, 27, 28, 29, 30],
    ] {
        routes.push(Route::masses(ids, mass)?);
    }

    if pass(engine, layer, &vec![input; routes.len()], &routes, "fixed")?[0] != serial {
        return Err(Error::compute("fixed drift"));
    }
    Ok(())
}
#[doc(hidden)]
pub fn workstation_z05() -> Result<()> {
    for mixed in [false, true] {
        let mut engine = super::stations::load()?;
        if mixed {
            engine.enable_q8()?;
        }
        let mut seq = Sequence::default();
        let mut traces = Vec::new();
        for i in 0..39 {
            let mut row = RowTrace::default();
            seq.commit_span(i, 1, |s| {
                engine.graph.row(42 + 17 * i as u32, s, Some(&mut row))
            })?;
            traces.push(row);
        }
        for layer in [0, 4] {
            fixed(&engine, layer)?;
        }
        for layer in 0..8 {
            let inputs: Vec<_> = traces.iter().map(|r| r.layers[layer].mlp_input).collect();
            let routes: Vec<_> = traces
                .iter()
                .map(|r| Route {
                    ids: r.layers[layer].experts,
                    weights: r.layers[layer].weights,
                })
                .collect();
            let got = pass(&engine, layer, &inputs, &routes, "observed")?;
            if got
                .iter()
                .zip(&traces)
                .any(|(x, r)| *x != r.layers[layer].mlp_output)
            {
                return Err(Error::compute("observed drift"));
            }
        }
        let mut state = Sequence::default();
        let mut cold = Sequence::default();
        let first = state.commit_span(0, 1, |s| engine.graph.row(42, s, None))?;
        let scores = engine.graph.project(&first, None)?;
        let original = super::state_stream::payload(&state, &scores)?;
        if state
            .commit_span(1, 1, |s| split_row(&engine, s, 59, 16, 40, true))
            .is_ok()
            || state.position != 1
            || original != super::state_stream::payload(&state, &scores)?
        {
            return Err(Error::compute("lost reply accepted"));
        }
        let (x, visits) = state.commit_span(1, 1, |s| split_row(&engine, s, 59, 16, 41, false))?;
        engine.graph.row(42, &mut cold, None)?;
        let y = engine.graph.row(59, &mut cold, None)?;
        if visits != 8
            || super::state_stream::payload(&state, &engine.graph.project(&x, None)?)?
                != super::state_stream::payload(&cold, &engine.graph.project(&y, None)?)?
        {
            return Err(Error::compute("retry drift"));
        }
        writeln!(
            std::io::stdout().lock(),
            "{}",
            json!({"retry":visits,"layout":engine.layout,"restored":1})
        )
        .map_err(Error::write)?;
    }
    Ok(())
}
