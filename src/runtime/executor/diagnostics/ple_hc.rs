use super::*;
use serde_json::json;

#[test]
#[ignore = "requires pinned Tiny files"]
fn ple_hc_boundaries() {
    let engine = load();
    let graph = &engine.graph;
    let ids = [7, 0, 42, 248046, 11, 248044, 0, 248319, 9, 42];
    let mut baseline = None;
    let lanes = graph.probe_lanes();
    for chunks in [&[10usize][..], &[9, 1], &[3, 3, 4]] {
        let mut seq = Sequence::default();
        let mut rows = vec![];
        for &n in chunks {
            let end = seq.position + n;
            let ticket = seq
                .commit(|s| {
                    let mut ticket = Vec::new();
                    for &id in &ids[s.position..end] {
                        let mut row = RowTrace::default();
                        let x = graph.row(id, s, Some(&mut row))?;
                        graph.project(&x, Some(&mut row))?;
                        assert!(!row.ple.is_null());
                        ticket.push(json!(row));
                    }
                    Ok(ticket)
                })
                .unwrap();
            rows.extend(ticket);
        }
        assert_eq!(seq.position, ids.len());
        if let Some(expected) = &baseline {
            assert!(expected == &rows, "chunk mismatch: {chunks:?}");
        }
        if std::env::var("LF_PLE_HC").as_deref() == Ok("1") {
            println!(
                "LFHC:{}",
                json!({"ids":ids,"chunks":chunks,"rows":rows,"lanes":lanes})
            );
        }
        baseline = Some(rows);
    }
}

#[test]
fn ple_impulse() {
    let mut past = [[0.]; 9];
    let weights = [1., 2., 3., 4.];
    for t in 0..10 {
        let input = if t == 0 { 1. } else { 0. };
        let actual = crate::cpu::causal(&mut past, &[input], &weights, 3)[0];
        let z: f64 = match t {
            0 => 4.,
            3 => 3.,
            6 => 2.,
            9 => 1.,
            _ => 0.,
        };
        assert!(
            (actual as f64 - z / (1. + (-z).exp())).abs() < 1e-6,
            "position {t}"
        );
    }
}
