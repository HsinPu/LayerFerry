use super::*;
use crate::cpu::moe;
const STAMP: Stamp = Stamp {
    ticket: 17,
    visit: 4,
    layer: 4,
    instance: 1,
};
const MASS: [f32; 8] = [8., 7., 6., 5., 4., 3., 2., 1.];
fn ids(k: usize) -> [usize; 8] {
    std::array::from_fn(|s| if s < k { s } else { 24 + s - k })
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() <= 1e-5 + 1e-5 * b.abs(), "{a} vs {b}");
}

#[test]
fn z05_global_denominator_and_masks() {
    for (k, masks) in [(7, [0x7f, 0x80]), (4, [0x0f, 0xf0]), (1, [0x01, 0xfe])] {
        let route = Route::masses(ids(k), MASS).unwrap();
        for (got, x) in route.weights.into_iter().zip(MASS) {
            close(got, x / 36.);
        }
        for limit in [32, 24, 16] {
            let rows = [route];
            let plan = Plan::new(STAMP, limit, &rows).unwrap();
            assert_eq!(plan.masks(0), if limit == 32 { [255, 0] } else { masks });
        }
    }
}

fn from_logits(experts: [usize; 8]) -> Route {
    let mut logits = [0.5_f32.ln(); 32];
    for (e, m) in experts.into_iter().zip(MASS) {
        logits[e] = m.ln();
    }
    let (ids, mass) = moe::selected(logits).unwrap();
    assert_eq!(ids, experts);
    close(mass.iter().sum(), 0.75);
    let (ids, weights) = moe::route(logits).unwrap();
    for (w, m) in weights.into_iter().zip(MASS) {
        close(w, m / 36.);
    }
    Route { ids, weights }
}
fn vector(x: f32) -> [f32; 8] {
    [x, 0., 0., 0., 0., 0., 0., 0.]
}
fn synthetic(plan: &Plan<'_>) -> (Vec<Reply>, Vec<Shared>) {
    let replies = plan
        .jobs
        .iter()
        .flatten()
        .map(|&job| Reply {
            job,
            raw: vector((job.slot + 1) as f32),
        })
        .collect();
    let shared = (0..plan.routes.len())
        .map(|row| Shared {
            stamp: plan.stamp,
            row,
            value: vector(1.),
        })
        .collect();
    (replies, shared)
}

#[test]
fn z05_slot_order_and_shared_once() {
    for k in [7, 4, 1] {
        let rows = [Route::masses(ids(k), MASS).unwrap(), from_logits(ids(k))];
        let mut expected = None;
        for limit in [32, 24, 16] {
            let plan = Plan::new(STAMP, limit, &rows).unwrap();
            let (mut replies, mut shared) = synthetic(&plan);
            let ordered = plan.merge(&replies, &shared).unwrap();
            assert_eq!(ordered.len(), 2);
            for y in &ordered {
                close(y[0], 13. / 3.);
                assert_eq!(y[1..], [0.; 7]);
            }
            if let Some(reference) = &expected {
                assert_eq!(reference, &ordered);
            } else {
                expected = Some(ordered.clone());
            }
            replies.reverse();
            shared.reverse();
            assert_eq!(plan.merge(&replies, &shared).unwrap(), ordered);
            replies.sort_by_key(|r| (r.job.slot % 2, r.job.row));
            assert_eq!(plan.merge(&replies, &shared).unwrap(), ordered);
        }
    }
}

fn rejected(plan: &Plan<'_>, replies: &[Reply], shared: &[Shared], want: &str) {
    let mut seq = crate::context::Sequence {
        position: 9,
        ..Default::default()
    };
    let err = seq
        .commit(|pending| {
            pending.position += plan.routes.len();
            plan.merge(replies, shared)
        })
        .unwrap_err();
    assert_eq!(seq.position, 9);
    assert!(err.reason.contains(want), "expected {want}: {}", err.reason);
}

#[test]
fn z05_reject_per_endpoint_normalization() {
    for (k, left, refused) in [(7, 35., 12.2), (4, 26., 60. / 26. + 6. + 1.), (1, 8., 6.)] {
        for route in [Route::masses(ids(k), MASS).unwrap(), from_logits(ids(k))] {
            for limit in [24, 16] {
                let rows = [route];
                let plan = Plan::new(STAMP, limit, &rows).unwrap();
                let (mut replies, shared) = synthetic(&plan);
                let mut wrong = 1.;
                for part in &mut replies {
                    let job = &mut part.job;
                    job.weight = MASS[job.slot] / [left, 36. - left][job.side];
                    wrong += part.raw[0] * job.weight;
                }
                close(wrong, refused);
                rejected(&plan, &replies, &shared, "row 0 slot 0: weight");
            }
        }
    }
}

#[test]
fn z05_receipt_faults_are_atomic() {
    let rows = [from_logits(ids(1)), from_logits(ids(4))];
    let plan = Plan::new(STAMP, 16, &rows).unwrap();
    let (replies, shared) = synthetic(&plan);
    for row in 0..2 {
        for slot in 0..8 {
            let mut bad = replies.clone();
            let i = bad
                .iter()
                .position(|r| r.job.row == row && r.job.slot == slot)
                .unwrap();
            let lost = bad.remove(i);
            rejected(
                &plan,
                &bad,
                &shared,
                &format!("row {row} slot {slot}: missing"),
            );
            bad.extend([lost, lost]);
            rejected(&plan, &bad, &shared, "duplicate");
        }
    }
    for issue in [
        "ticket",
        "visit",
        "instance",
        "layer",
        "side",
        "expert",
        "weight",
        "nonfinite",
        "row index",
        "slot index",
    ] {
        let mut bad = replies.clone();
        let j = &mut bad[0].job;
        match issue {
            "ticket" => j.stamp.ticket += 1,
            "visit" => j.stamp.visit -= 1,
            "instance" => j.stamp.instance += 1,
            "layer" => j.stamp.layer -= 1,
            "side" => j.side ^= 1,
            "expert" => j.expert += 1,
            "weight" => j.weight = f32::NAN,
            "nonfinite" => bad[0].raw[3] = f32::INFINITY,
            "row index" => j.row = 2,
            "slot index" => j.slot = 8,
            _ => unreachable!(),
        }
        rejected(&plan, &bad, &shared, issue);
    }
    rejected(&plan, &replies, &shared[..1], "row 1: missing shared");
    let mut extra = shared.clone();
    extra.push(shared[0]);
    rejected(&plan, &replies, &extra, "duplicate shared");
    let mut stale = shared.clone();
    stale[1].stamp.ticket -= 1;
    rejected(&plan, &replies, &stale, "ticket");
    let mut nan = shared.clone();
    nan[0].value[7] = f32::NAN;
    rejected(&plan, &replies, &nan, "nonfinite shared");
    let mut seq = crate::context::Sequence::default();
    let clean = seq
        .commit(|s| {
            s.position += 2;
            plan.merge(&replies, &shared)
        })
        .unwrap();
    assert_eq!((seq.position, clean.len()), (2, 2));
}

#[test]
fn z05_empty_sides_and_worker_batches() {
    let here = std::thread::current().id();
    let rows = [from_logits([24, 25, 26, 27, 28, 29, 30, 31]); 3];
    let inputs = [vector(1.), vector(2.), vector(3.)];
    for limit in [16, 24, 32] {
        let plan = Plan::new(STAMP, limit, &rows).unwrap();
        let remote = limit != 32;
        let batch = plan
            .run(
                &inputs,
                |j, x| {
                    assert_eq!(std::thread::current().id() != here, remote);
                    assert_eq!(*x, inputs[j.row]);
                    Ok(vector((j.slot + 1) as f32 * x[0]))
                },
                |_| Ok(vector(1.)),
            )
            .unwrap();
        assert_eq!(
            (batch.remote_inputs, batch.remote_slots),
            if remote { (3, 24) } else { (0, 0) }
        );
        assert_eq!(batch.replies.len(), 24);
        for (s, group) in batch.replies.as_chunks::<3>().0.iter().enumerate() {
            for (row, r) in group.iter().enumerate() {
                assert_eq!((r.job.expert, r.job.row), (24 + s, row));
            }
        }
        let output = plan.merge(&batch.replies, &batch.shared).unwrap();
        for (i, y) in output.iter().enumerate() {
            close(y[0], (i + 1) as f32 * 120. / 36. + 1.);
        }
    }
    let plan = Plan::new(STAMP, 16, &rows).unwrap();
    assert!(
        plan.run(&inputs[..2], |_, _| unreachable!(), |_| unreachable!())
            .is_err()
    );
    let failure = plan
        .run(
            &inputs,
            |_, _| Err(crate::Error::compute("worker failed")),
            |_| Ok(vector(1.)),
        )
        .unwrap_err();
    assert_eq!(failure.reason, "worker failed");
}

#[test]
fn z05_invalid_plans_rejected() {
    let route = from_logits(ids(7));
    for bad in [[0.; 8], [-1.; 8], [f32::NAN; 8], [f32::INFINITY; 8]] {
        assert!(Route::masses(ids(7), bad).is_err());
    }
    for e in [32, 0] {
        let mut bad = route;
        bad.ids[7] = e;
        assert!(Plan::new(STAMP, 16, &[bad]).is_err());
    }
    for v in [-1., 0., f32::INFINITY, f32::NAN] {
        let mut bad = route;
        bad.weights[0] = v;
        assert!(Plan::new(STAMP, 16, &[bad]).is_err());
    }
    assert!(Plan::new(STAMP, 16, &[]).is_err());
    assert!(Plan::new(STAMP, 16, &vec![route; 513]).is_err());
    assert!(Plan::new(STAMP, 16, &vec![route; 512]).is_ok());
    assert!(Plan::new(STAMP, 20, &[route]).is_err());
}
#[test]
fn z05_split_receipts_one_commit() {
    let rows = [
        from_logits(ids(7)),
        from_logits(ids(4)),
        from_logits(ids(1)),
    ];
    let plan = Plan::new(STAMP, 24, &rows).unwrap();
    let (replies, shared) = synthetic(&plan);
    let want = plan.merge(&replies, &shared).unwrap();
    let split = plan
        .merge_parts(replies.chunks(5).rev(), shared.chunks(2).rev())
        .unwrap();
    assert_eq!(split, want);
    let dup = [&replies[..9], &replies[8..]];
    assert!(
        plan.merge_parts(dup, shared.chunks(1))
            .unwrap_err()
            .reason
            .contains("duplicate")
    );
    let lost = [&replies[..9], &replies[10..]];
    assert!(
        plan.merge_parts(lost, shared.chunks(1))
            .unwrap_err()
            .reason
            .contains("missing")
    );
    let stale = Stamp {
        ticket: STAMP.ticket + 1,
        ..STAMP
    };
    let next = Plan::new(stale, 24, &rows).unwrap();
    assert!(
        next.merge_parts(replies.chunks(3), shared.chunks(1))
            .unwrap_err()
            .reason
            .contains("ticket")
    );
}
