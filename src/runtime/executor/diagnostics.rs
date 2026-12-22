use super::*;
mod dispatch;
mod gdn;
mod head;
mod moe;
mod norm;
mod ple;
mod ple_hc;
mod qsa;
mod quant;
mod retention;
mod state;

type Watch<'a> = &'a mut dyn FnMut(&RowTrace, &[f32]);

#[derive(Default)]
pub(super) struct Case<'a> {
    watch: Option<Watch<'a>>,
    forced: &'a [u32],
    capacity: usize,
    pub(super) prefixes: Option<&'a [Generation]>,
    pub(super) checked: usize,
    inject: Option<(usize, u32)>,
    observations: Vec<(usize, u32, f32)>,
    emitted: usize,
    tail: Option<u32>,
}
impl Case<'_> {
    pub(super) fn validate(&self, req: Request<'_>) -> Result<()> {
        let n = req.ids.len();
        let f = self.forced.len();
        let valid = match (n, f, req.max_new_tokens) {
            (32, 8, 0) => matches!(req.chunk_size, 1 | 4 | 8 | 32),
            (4096, 128, 0) | (4096, 0, 128) => req.chunk_size == 512,
            (32, 0, 8) => req.chunk_size == 8,
            _ => false,
        };
        if !valid
            || self
                .prefixes
                .is_some_and(|refs| n != 32 || f != 8 || refs.len() != 39 || self.checked != 0)
            || self.emitted != 0
            || !self.observations.is_empty()
            || self.capacity < n + f + req.max_new_tokens
            || req
                .ids
                .iter()
                .chain(self.forced)
                .copied()
                .ne(series((n + f) as u32))
            || self.inject.is_some_and(|(step, id)| {
                !STOPS.contains(&id)
                    || if n == 32 {
                        !matches!(step, 1 | 4 | 8)
                    } else {
                        !matches!(step, 1 | 17 | 64 | 128)
                    }
            })
        {
            return Err(Error::option("diagnostic", "invalid Tiny case"));
        }
        Ok(())
    }
    pub(super) fn observe(
        &mut self,
        pos: usize,
        logits: &[f32],
        trace: Option<&RowTrace>,
    ) -> Result<()> {
        if let (Some(watch), Some(row)) = (&mut self.watch, trace) {
            watch(row, logits);
        }
        let (id, score) = argmax(logits)?;
        self.observations.push((pos, id, score));
        Ok(())
    }
    pub(super) fn select(&self, step: usize, id: u32) -> u32 {
        self.inject
            .filter(|&(n, _)| n == step)
            .map_or(id, |(_, eos)| eos)
    }
    pub(super) fn force(&mut self) -> Option<u32> {
        self.tail = Some(self.forced[self.emitted]);
        self.emitted += 1;
        if self.emitted == self.forced.len() {
            None
        } else {
            self.tail.take()
        }
    }
}

fn load() -> TinyEngine {
    TinyEngine::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Tiny-Qwen4"))
        .unwrap()
}
fn series(n: u32) -> Vec<u32> {
    (0..n).map(|t| (17 * t + 42) % 8192).collect()
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn tiny_replay() {
    let engine = load();
    let ids = series(40);
    let baseline = engine.generate(Request::new(&ids[..39], 0)).unwrap();
    let injected = engine.generate(Request::new(&ids[..35], 0)).unwrap();
    for (chunk_size, count) in [(1, 39), (4, 15), (8, 11), (32, 8)] {
        let req = Request {
            chunk_size,
            ..Request::new(&ids[..32], 0)
        };
        let mut case = Case {
            capacity: 40,
            forced: &ids[32..],
            inject: Some((4, 248046)),
            ..Case::default()
        };
        let result = engine.execute(req, Some(&mut case)).unwrap();
        assert_eq!((case.emitted, case.tail), (8, Some(705)));
        assert_eq!(case.observations.len(), count);
        assert_eq!(result.predictions[3].id, 248046);
        assert_eq!(result.predictions[3].score, injected.logits[248046]);
        assert_eq!(case.observations[count - 5].1, injected.predictions[0].id);
        assert_eq!(result.stop_reason, "replay_complete");
        assert_eq!((result.forwards, result.processed), (count, 39));
        assert!(result.generated_ids.is_empty());
        assert_eq!(result.logits, baseline.logits);
    }
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn tiny_stops() {
    let engine = load();
    let ids = series(32);
    let req = Request::new(&ids, 8);
    let baseline = engine.generate(req).unwrap();
    assert_eq!(baseline.stop_reason, "length");
    for eos in STOPS {
        for n in [1, 4, 8] {
            let mut case = Case {
                capacity: 40,
                inject: Some((n, eos)),
                ..Case::default()
            };
            let result = engine.execute(req, Some(&mut case)).unwrap();
            assert_eq!(result.stop_reason, "eos");
            assert_eq!((result.forwards, result.processed), (3 + n, 31 + n));
            assert_eq!(result.generated_ids.len(), n);
            assert_eq!(
                &result.generated_ids[..n - 1],
                &baseline.generated_ids[..n - 1]
            );
            assert_eq!(result.generated_ids.last(), Some(&eos));
        }
    }
}
#[test]
fn reject_before_dispatch() {
    let mut ids = series(40);
    for (pos, capacity) in [(None, 39), (Some(0), 40), (Some(39), 40)] {
        if let Some(i) = pos {
            ids[i] += 1;
        }
        let case = Case {
            forced: &ids[32..],
            capacity,
            ..Case::default()
        };
        assert!(case.validate(Request::new(&ids[..32], 0)).is_err());
        if let Some(i) = pos {
            ids[i] -= 1;
        }
    }
    let ids = series(4224);
    let case = Case {
        forced: &ids[4096..],
        capacity: 4223,
        ..Case::default()
    };
    assert!(
        case.validate(Request {
            chunk_size: 512,
            ..Request::new(&ids[..4096], 0)
        })
        .is_err()
    );
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn tiny_long() {
    let engine = load();
    let ids = series(4224);
    let req = Request {
        chunk_size: 512,
        ..Request::new(&ids[..4096], 0)
    };
    let mut case = Case {
        forced: &ids[4096..],
        capacity: 4224,
        ..Case::default()
    };
    let result = engine.execute(req, Some(&mut case)).unwrap();
    assert_eq!((case.emitted, case.tail), (128, Some(6297)));
    assert_eq!((result.forwards, result.processed), (135, 4223));
    assert_eq!(case.observations.len(), 135);
    assert_eq!(result.stop_reason, "replay_complete");
    assert!(result.generated_ids.is_empty());
    assert_eq!(result.predictions.len(), 128);
    for (i, p) in result.predictions.iter().enumerate() {
        assert_eq!(p.position, 4095 + i);
    }
}
#[test]
#[ignore = "requires pinned Tiny files"]
fn all_rows() {
    let engine = load();
    let ids = series(40);
    let mut prefixes: Vec<_> = (1..=39)
        .map(|end| {
            engine
                .generate(Request {
                    trace: true,
                    chunk_size: 32,
                    ..Request::new(&ids[..end], 0)
                })
                .unwrap()
        })
        .collect();
    for (chunk_size, tickets) in [(1, 39), (4, 15), (8, 11), (32, 8)] {
        let req = Request {
            chunk_size,
            ..Request::new(&ids[..32], 0)
        };
        let mut case = Case {
            capacity: 40,
            forced: &ids[32..],
            prefixes: Some(&prefixes),
            ..Case::default()
        };
        let out = engine.execute(req, Some(&mut case)).unwrap();
        assert_eq!(case.checked, 39);
        assert_eq!(
            (out.forwards, case.emitted, case.tail),
            (tickets, 8, Some(705))
        );
        assert!(out.generated_ids.is_empty());
        println!(
            "C={chunk_size} rows={} forwards={} forced={}",
            case.checked, out.forwards, case.emitted
        );
    }
    prefixes[9].trace.as_mut().unwrap().layers[3].experts[2] ^= 1;
    prefixes[15].logits[17] += 1.;
    let run = |refs: &[Generation]| {
        let mut case = Case {
            capacity: 40,
            forced: &ids[32..],
            prefixes: Some(refs),
            ..Case::default()
        };
        engine
            .execute(Request::new(&ids[..32], 0), Some(&mut case))
            .unwrap_err()
            .reason
    };
    assert_eq!(run(&prefixes), "row 9 layer 3 experts[2]");
    prefixes[9].trace.as_mut().unwrap().layers[3].experts[2] ^= 1;
    assert_eq!(run(&prefixes), "row 15 logits[17]");
}

// Exact comparisons are for two paths in this CPU build, not cross-backend tolerances.
pub(super) fn compare_row(reference: &Generation, row: &RowTrace, logits: &[f32]) -> Result<()> {
    let expected = reference
        .trace
        .as_ref()
        .ok_or_else(|| Error::compute("missing prefix trace"))?;
    let pos = reference.processed - 1;
    if row.position != pos || expected.position != pos {
        return Err(Error::compute(format!("row {pos} position")));
    }
    if row.layers.len() != 8 || expected.layers.len() != 8 {
        return Err(Error::compute(format!("row {pos} layer count")));
    }
    fn compare<T: PartialEq>(a: &[T], b: &[T], at: &str, field: &str) -> Result<()> {
        if a.len() != b.len() {
            return Err(Error::compute(format!("{at} {field} length")));
        }
        if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
            return Err(Error::compute(format!("{at} {field}[{i}]")));
        }
        Ok(())
    }
    let label = format!("row {pos}");
    for (i, (x, y)) in row.layers.iter().zip(&expected.layers).enumerate() {
        let at = format!("{label} layer {i}");
        if i == 1 {
            compare(&row.ple_rows, &expected.ple_rows, &at, "ple_rows")?;
        }
        compare(
            &x.attention_input,
            &y.attention_input,
            &at,
            "attention_input",
        )?;
        match (&x.selected_rows, &y.selected_rows) {
            (Some(a), Some(b)) => compare(a, b, &at, "selected_rows")?,
            (None, None) => {}
            _ => return Err(Error::compute(format!("{at} selected_rows presence"))),
        }
        compare(
            &x.attention_output,
            &y.attention_output,
            &at,
            "attention_output",
        )?;
        compare(&x.mlp_input, &y.mlp_input, &at, "mlp_input")?;
        compare(&x.experts, &y.experts, &at, "experts")?;
        compare(&x.weights, &y.weights, &at, "weights")?;
        compare(&x.mlp_output, &y.mlp_output, &at, "mlp_output")?;
        compare(&x.residual, &y.residual, &at, "residual")?;
    }
    compare(&row.hidden, &expected.hidden, &label, "hidden")?;
    if logits.len() != VOCAB {
        return Err(Error::compute(format!("{label} vocabulary")));
    }
    compare(logits, &reference.logits, &label, "logits")
}
