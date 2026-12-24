use super::*;
use serde_json::json;

pub(super) fn compare(a: &Sequence, b: &Sequence) {
    assert_eq!(a.position, b.position);
    for (i, (left, right)) in a.state.linear.iter().zip(&b.state.linear).enumerate() {
        assert!(left.conv == right.conv, "GDN {i} convolution");
        assert!(left.memory == right.memory, "GDN {i} recurrence");
    }
    for (i, (left, right)) in a.state.indexed.iter().zip(&b.state.indexed).enumerate() {
        assert!(left.keys == right.keys, "QSA {i} keys");
        assert!(left.values == right.values, "QSA {i} values");
        assert!(left.groups == right.groups, "QSA {i} groups");
        assert!(left.partial == right.partial, "QSA {i} tail");
    }
    assert!(a.state.ple.conv == b.state.ple.conv);
    assert_eq!(
        a.state.ple.clone().advance(42),
        b.state.ple.clone().advance(42)
    );
}

// Emit only from the opt-in test binary, after commit. No state files or CLI flags.
fn emit(seq: &Sequence, trace: &RowTrace) {
    let gdn: Vec<_> = seq
        .state
        .linear
        .iter()
        .map(|s| json!({"conv":s.conv.as_flattened(),"memory":s.memory}))
        .collect();
    let qsa:Vec<_>=seq.state.indexed.iter().map(|s|json!({
        "keys":s.keys.as_flattened(),"values":s.values.as_flattened(),"groups":s.groups.as_flattened(),
        "positions":s.partial.iter().map(|x|x.0).collect::<Vec<_>>(),
        "tail":s.partial.iter().flat_map(|x|x.1).collect::<Vec<_>>()
    })).collect();
    let inputs: Vec<_> = trace.layers.iter().map(|l| l.attention_input).collect();
    println!(
        "LFSTATE:{}",
        json!({"n":seq.position,"inputs":inputs,"gdn":gdn,"qsa":qsa})
    );
}

#[test]
#[ignore = "requires pinned Tiny files"]
fn state_boundaries() {
    let engine = load();
    let graph = &engine.graph;
    let ids = series(2053);
    let mut seq = Sequence::default();
    let capture = std::env::var("LF_STATE_TRACE").as_deref() == Ok("1");
    let mut resumed = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        let mut trace = RowTrace::default();
        seq.commit(|s| graph.row(id, s, (capture && pos < 39).then_some(&mut trace)))
            .unwrap();
        let n = pos + 1;
        assert_eq!(seq.position, n);
        for kv in &seq.state.indexed {
            assert_eq!(
                (
                    kv.keys.len(),
                    kv.values.len(),
                    kv.groups.len(),
                    kv.partial.len()
                ),
                (n, n, n / 4, n % 4)
            );
            assert!(kv.partial.iter().map(|v| v.0).eq(n - n % 4..n));
        }
        if capture && n <= 39 {
            emit(&seq, &trace);
        }
        if matches!(n, 3..=8 | 255 | 2051) {
            let target = match n {
                3 => 4,
                4..=7 => 8,
                8 => 9,
                255 => 257,
                _ => 2053,
            };
            let mut saved = seq.clone();
            let run = |s: &mut Sequence| -> Result<()> {
                for &token in &ids[n..target] {
                    graph.row(token, s, None)?;
                }
                Ok(())
            };
            let aborted = saved.commit(|s| {
                run(s)?;
                Err::<(), _>(Error::cancelled("boundary"))
            });
            assert_eq!(
                aborted.unwrap_err().reason,
                Error::cancelled("boundary").reason
            );
            compare(&saved, &seq);
            saved.commit(run).unwrap();
            resumed.push((target, saved));
        }
        resumed.retain(|(target, state)| {
            if *target == n {
                compare(state, &seq);
                false
            } else {
                true
            }
        });
    }
    assert!(resumed.is_empty());
}
