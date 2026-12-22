//! Replay actual MoE inputs, separating layer-owner work and a second CPU worker.
use super::*;
use crate::experts::{Plan, Route, Stamp};
use serde_json::json;

fn pass(
    engine: &TinyEngine,
    layer: usize,
    inputs: &[[f32; 8]],
    routes: &[Route],
    kind: &str,
) -> Vec<[f32; 8]> {
    let mut baseline = None;
    for (index, local_end) in [32, 24, 16].into_iter().enumerate() {
        let stamp = Stamp {
            ticket: 1 + index as u64 + 3 * u64::from(kind == "observed"),
            layer,
            visit: layer,
            instance: 1 + u64::from(engine.layout == crate::model::quant::layout::MIXED),
        };
        let plan = Plan::new(stamp, local_end, routes).unwrap();
        let mut got = engine.graph.dispatch(&plan, inputs).unwrap();
        let expected = routes
            .iter()
            .map(|r| r.ids.iter().filter(|e| **e >= local_end).count())
            .collect::<Vec<_>>();
        assert_eq!(
            got.remote_inputs,
            expected.iter().filter(|&&v| v > 0).count()
        );
        assert_eq!(got.remote_slots, expected.iter().sum::<usize>());
        assert_eq!(got.replies.len(), 8 * inputs.len());
        assert_eq!(got.shared.len(), inputs.len());
        let output = plan.merge(&got.replies, &got.shared).unwrap();
        got.replies.reverse();
        got.shared.reverse();
        assert_eq!(output, plan.merge(&got.replies, &got.shared).unwrap());
        got.replies.sort_by_key(|r| (r.job.slot % 3, r.job.row));
        assert_eq!(output, plan.merge(&got.replies, &got.shared).unwrap());
        let fragments = plan
            .merge_parts(got.replies.chunks(5).rev(), got.shared.chunks(2))
            .unwrap();
        assert_eq!(output, fragments);
        if std::env::var("LF_Z05").as_deref() == Ok("1") {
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
                .map(|x| engine.graph.moe_gates(layer, x).unwrap())
                .unzip();
            let masks: Vec<_> = (0..routes.len()).map(|r| plan.masks(r)).collect();
            let ids: Vec<_> = routes.iter().map(|r| r.ids).collect();
            let weights: Vec<_> = routes.iter().map(|r| r.weights).collect();
            println!(
                "LFZ05:{}",
                json!({"layer":layer,"kind":kind,"layout":engine.layout,
                "model":engine.model_id(),"inputs":inputs,"ids":ids,"weights":weights,
                "router":router,"shared_scale":shared_scale,"slots":slots,"shared":shared,
                "masks":masks,"limit":local_end,"remote_rows":got.remote_inputs,
                "remote_slots":got.remote_slots,"output":output})
            );
        }
        if let Some(first) = &baseline {
            assert_eq!(&output, first);
        } else {
            baseline = Some(output);
        }
    }
    baseline.unwrap()
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn z05_real_experts() {
    for mixed in [false, true] {
        let mut engine = load();
        if mixed {
            engine.enable_q8().unwrap();
        }
        let mut seq = Sequence::default();
        let mut traces = Vec::new();
        for token in series(39) {
            let mut row = RowTrace::default();
            seq.commit(|s| engine.graph.row(token, s, Some(&mut row)))
                .unwrap();
            traces.push(row);
        }
        for layer in [0, 4] {
            fixed(&engine, layer);
        }
        for layer in 0..8 {
            let observations: Vec<_> = traces.iter().map(|r| &r.layers[layer]).collect();
            let inputs: Vec<_> = observations.iter().map(|l| l.mlp_input).collect();
            let routes: Vec<_> = observations
                .iter()
                .map(|l| Route {
                    ids: l.experts,
                    weights: l.weights,
                })
                .collect();
            let output = pass(&engine, layer, &inputs, &routes, "observed");
            for (row, y) in observations.iter().zip(output) {
                assert_eq!(row.mlp_output, y);
            }
        }
    }
}

fn fixed(engine: &TinyEngine, layer: usize) {
    let input = std::array::from_fn(|i| (((37 * i + 11) % 127) as f32 - 63.) / 64.);
    let (serial, ids, weights) = engine.graph.probe_moe(layer, &input).unwrap();
    if layer == 0 {
        assert_eq!(ids, [24, 26, 19, 9, 31, 11, 13, 8]);
        for (limit, local) in [(32, 8), (24, 5), (16, 4)] {
            assert_eq!(ids.iter().filter(|&&i| i < limit).count(), local);
        }
    }
    let mut routes = vec![Route { ids, weights }];
    let mass = [8., 7., 6., 5., 4., 3., 2., 1.];
    for last in [24, 15, 16, 23, 31] {
        routes.push(Route::masses([0, 1, 2, 3, 4, 5, 6, last], mass).unwrap());
    }
    for ids in [
        [24, 25, 26, 27, 28, 29, 30, 31],
        [0, 1, 2, 3, 24, 25, 26, 27],
        [0, 24, 25, 26, 27, 28, 29, 30],
    ] {
        routes.push(Route::masses(ids, mass).unwrap());
    }
    let actual = pass(engine, layer, &vec![input; routes.len()], &routes, "fixed");
    assert_eq!(actual[0], serial);
}

// Exercise the routed results as inputs to the next layer, not just detached FFNs.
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

#[test]
#[ignore = "requires pinned Tiny files"]
fn z05_full_graph_and_rollback() {
    let ids = series(39);
    for mixed in [false, true] {
        let mut engine = load();
        if mixed {
            engine.enable_q8().unwrap();
        }
        let mut direct = Sequence::default();
        let mut candidates = [
            Sequence::default(),
            Sequence::default(),
            Sequence::default(),
        ];
        let mut ticket = 0;
        for (pos, &token) in ids.iter().enumerate() {
            let reference = direct.commit(|s| engine.graph.row(token, s, None)).unwrap();
            let logits = engine.graph.project(&reference, None).unwrap();
            for (local_end, seq) in [32, 24, 16].into_iter().zip(&mut candidates) {
                if pos == 7 {
                    let before = seq.clone();
                    ticket += 1;
                    let err = seq
                        .commit(|s| split_row(&engine, s, token, local_end, ticket, true))
                        .unwrap_err();
                    assert!(
                        err.reason.contains("row 7 layer 7:") && err.reason.contains("missing"),
                        "{}",
                        err.reason
                    );
                    super::state::compare(&before, seq);
                }
                ticket += 1;
                let (got, visits) = seq
                    .commit(|s| split_row(&engine, s, token, local_end, ticket, false))
                    .unwrap();
                assert_eq!(visits, 8, "bypassed dispatch at position {pos}");
                assert_eq!(reference, got);
                super::state::compare(&direct, seq);
                let full = engine.graph.project(&got, None).unwrap();
                assert_eq!(full.len(), 248_320);
                assert!(
                    logits == full,
                    "logits at {pos}, local_end={local_end}, mixed={mixed}"
                );
            }
        }
    }
}
