//! Y03: observe a row without shortening or committing its enclosing ticket.
use super::*;

const SAMPLES: [usize; 6] = [256, 257, 2051, 2052, 4096, 4223];
fn boundaries(chunk: usize, split: bool) -> Vec<usize> {
    let (prompt, last) = if chunk == 512 { (4096, 4223) } else { (32, 39) };
    let mut ends: Vec<_> = (chunk..=prompt)
        .step_by(chunk)
        .chain(prompt + 1..=last)
        .collect();
    if split {
        ends.extend(SAMPLES);
        ends.sort_unstable();
        ends.dedup();
    }
    ends
}

#[test]
fn y03_no_extra_forwards() {
    for (size, count) in [(1, 39), (4, 15), (8, 11), (32, 8)] {
        let ends = boundaries(size, false);
        assert_eq!(ends.len(), count);
        assert!(ends.ends_with(&[32, 33, 34, 35, 36, 37, 38, 39]));
    }
    let regular = boundaries(512, false);
    let split = boundaries(512, true);
    assert_eq!(regular.len(), 135);
    assert_eq!(split.len(), 139);
    assert_eq!(regular[..5], [512, 1024, 1536, 2048, 2560]);
    assert_eq!(
        split[..9],
        [256, 257, 512, 1024, 1536, 2048, 2051, 2052, 2560]
    );
    assert_eq!(regular[7..], split[11..]);
    assert_eq!(regular.last(), Some(&4223));
}

fn observe(
    engine: &TinyEngine,
    seq: &mut Sequence,
    start: usize,
    ids: &[u32],
    short: bool,
    check: &mut Check<'_>,
) -> Result<()> {
    seq.commit_span(start, ids.len(), |pending| {
        for (offset, &id) in ids.iter().enumerate() {
            let n = start + offset + 1;
            if short || offset + 1 == ids.len() || SAMPLES.contains(&n) {
                let mut trace = RowTrace::default();
                let x = engine.graph.row(id, pending, Some(&mut trace))?;
                let scores = engine.graph.project(&x, Some(&mut trace))?;
                check(pending, &trace, &scores)?;
            } else {
                engine.graph.row(id, pending, None)?;
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn y03_inside_ticket_is_not_a_commit() {
    let engine = load();
    let ids = series(512);
    let mut seq = Sequence::default();
    let mut first = vec![];
    let result = observe(
        &engine,
        &mut seq,
        0,
        &ids,
        false,
        &mut |s, trace, scores| {
            assert_eq!(trace.position + 1, s.position);
            assert_eq!(scores.len(), 248320);
            first.push(s.position);
            if s.position == 257 {
                return Err(denied());
            }
            Ok(())
        },
    );
    assert_eq!(first, [256, 257]);
    assert!(result.is_err());
    super::super::state::compare(&seq, &Sequence::default());
    let mut retried = vec![];
    observe(&engine, &mut seq, 0, &ids, false, &mut |s, _, _| {
        retried.push(s.position);
        Ok(())
    })
    .unwrap();
    assert_eq!(retried, [256, 257, 512]);
    let mut split = Sequence::default();
    for end in [256, 257, 512] {
        let start = split.position;
        ticket(&engine, &mut split, &ids[start..end], &mut |_, _, _| Ok(())).unwrap();
    }
    super::super::state::compare(&seq, &split);
}

// Rows are checked as they are computed. Only a receipt for the whole span is a commit.
#[test]
#[ignore = "requires pinned Tiny files"]
fn y03_stream() {
    let mode = std::env::var("LF_Y03").ok();
    let short = match mode.as_deref() {
        None | Some("short") => true,
        Some("long") => false,
        _ => panic!("invalid Y03 mode"),
    };
    let live = mode.is_some();
    let engine = load();
    let ids = series(if short { 40 } else { 4224 });
    let schedules: &[(&str, usize)] = if short {
        &[("c1", 1), ("c4", 4), ("c8", 8), ("c32", 32)]
    } else {
        &[("main", 512), ("cut", 512)]
    };
    let mut index = 0;
    let mut commits = 0;
    let mut baseline = None;
    let mut position = 0;
    let mut aborted = false;
    'outer: for &(kind, chunk) in schedules {
        let mut seq = Sequence::default();
        let mut start = 0;
        for end in boundaries(chunk, kind == "cut") {
            let result = observe(
                &engine,
                &mut seq,
                start,
                &ids[start..end],
                short,
                &mut |pending, row, scores| {
                    if live {
                        send(index, kind, pending, row, scores)?;
                    }
                    index += 1;
                    Ok(())
                },
            );
            let ok = result.is_ok();
            position = seq.position;
            assert_eq!(position, if ok { end } else { start });
            if live {
                println!(
                    "LFSPAN:{}",
                    json!({"kind":kind,"start":start,"end":end,"position":position,"commit":ok})
                );
                io::stdout().flush().unwrap();
            }
            if let Err(error) = result {
                assert!(live && error.category == "EVIDENCE");
                aborted = true;
                break 'outer;
            }
            start = end;
            commits += 1;
        }
        if let Some(first) = &baseline {
            super::super::state::compare(first, &seq);
        } else {
            baseline = Some(seq);
        }
    }
    if !aborted {
        assert_eq!(
            (index, commits, position),
            if short {
                (156, 73, 39)
            } else {
                (278, 274, 4223)
            }
        );
    }
    if live {
        println!(
            "LFEND:{}",
            json!({"model":engine.model_id(),"layout":engine.layout,
             "confirmed":index,"commits":commits,"position":position,"aborted":aborted})
        );
    }
}
