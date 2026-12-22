//! Isolate each CPU operator with its frozen independent input, not the preceding result.
use super::*;

#[test]
fn y07_isolation_never_feeds_the_previous_answer() {
    // Projections must be zero. The independently injected, nonzero operands below
    // must still reach normalization, attention, gating and the final projection.
    let mut op = blank();
    op.o.fill(1.);
    let h = History {
        keys: &[[0.; 128]],
        values: &[[7.; 128]],
        raw: &[[6.; 128]],
        groups: &[],
    };
    let mut data = vec![1.; 8 + 128 + 128 + 640 + 512 + 512 + 2048 + 1024 + 1024];
    data.extend([0.; 1024]); // gate
    data.extend([10.; 1024]); // attended
    data.extend([2.; 1024]); // gated
    data.push(0.); // selected row
    let mut words = &data[..];
    let (z, rows, _, out) = op.isolate(1, &h, &mut words).unwrap();
    assert!(words.is_empty());
    assert_eq!(rows, vec![0]);
    assert_eq!(z.raw_k, vec![0.; 128]);
    assert!((z.norm_k[0] - 1.).abs() < 1e-6);
    assert_eq!(z.k, vec![1.; 128]);
    assert_eq!(z.tail, vec![1.; 128]);
    assert_eq!(z.attended, vec![7.; 1024]);
    assert_eq!(z.gated, vec![5.; 1024]);
    assert_eq!(out, [2048.; 8]);
}

struct History<'a> {
    keys: &'a [[f32; 128]],
    values: &'a [[f32; 128]],
    raw: &'a [[f32; 128]],
    groups: &'a [[f32; 128]],
}

type Snapshot = (Probe, Vec<usize>, [f32; 8], [f32; 8]);

// All data are little-endian FP32. Only the test process accepts this protocol.
fn take<'a>(data: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (head, rest) = data.split_at(n);
    *data = rest;
    head
}
fn normalized(x: &[f32], gamma: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    let (heads, rem) = y.as_chunks_mut::<128>();
    assert!(rem.is_empty());
    for head in heads {
        norm(head, gamma, 128);
    }
    y
}
fn rotated<const W: usize>(x: &[f32], pos: usize) -> Vec<f32> {
    let mut y = x.to_vec();
    let (heads, rem) = y.as_chunks_mut::<W>();
    assert!(rem.is_empty());
    for head in heads {
        Rope::at(pos).apply(head);
    }
    y
}
impl Indexed {
    fn isolate(&self, n: usize, h: &History<'_>, words: &mut &[f32]) -> Result<Snapshot> {
        let pos = n - 1;
        let x: [f32; 8] = take(words, 8).try_into().unwrap();
        let mut z = Probe {
            raw_k: project::<128>(&self.k, &x).to_vec(),
            v: project::<128>(&self.v, &x).to_vec(),
            raw_index: project::<640>(&self.index, &x).to_vec(),
            raw_qg: project::<2048>(&self.q, &x).to_vec(),
            norm_k: take(words, 128).to_vec(),
            ..Probe::default()
        };
        for head in z.norm_k.as_chunks_mut::<64>().0 {
            norm(head, &self.k_norm, 64);
        }
        z.k = rotated::<64>(take(words, 128), pos);
        let iqk = take(words, 640);
        z.index_norm = normalized(&iqk[..512], &self.index_q);
        z.index_q = rotated::<128>(take(words, 512), pos);
        let iq = take(words, 512);
        let mut kv = Kv::default();
        for i in pos - pos % 4..pos {
            kv.partial.push((i, h.raw[i]));
        }
        if let Some(mean) = append_raw(&mut kv, pos, iqk[512..].try_into().unwrap()) {
            z.mean = mean.to_vec();
            z.block_norm = normalized(take(words, 128), &self.index_k);
            z.block = rotated::<128>(take(words, 128), pos - 3);
        }
        for (i, k) in kv.partial {
            z.positions.push(i);
            z.tail.extend(k);
        }
        for key in &h.groups[..n / 4] {
            z.scores.push(crate::cpu::qsa::group_score(iq, key)?);
        }
        let scores = take(words, n / 4);
        let rows = crate::cpu::qsa::choose(n, |i| Ok(scores[i]))?;
        for pair in take(words, 2048).as_chunks::<128>().0 {
            let (query, gate) = pair.split_at(64);
            let mut head = query.to_vec();
            norm(&mut head, &self.q_norm, 64);
            z.q_norm.extend(head);
            z.gate.extend_from_slice(gate);
        }
        z.q = rotated::<64>(take(words, 1024), pos);
        let q = take(words, 1024);
        let gate = take(words, 1024);
        let attended = take(words, 1024);
        let out = project(&self.o, take(words, 1024));
        let fixed: Vec<_> = take(words, (n / 4).min(512) * 4 + n % 4)
            .iter()
            .map(|&x| {
                assert!(x >= 0. && x.fract() == 0. && x < n as f32);
                x as usize
            })
            .collect();
        assert!(fixed.windows(2).all(|a| a[0] < a[1]));
        z.gated.resize(1024, 0.);
        for (i, head) in q.as_chunks::<64>().0.iter().enumerate() {
            z.attended.extend(attention(
                head,
                i,
                &fixed,
                &h.keys[..n],
                &h.values[..n],
                Some(&mut z.prob),
            ));
            let range = 64 * i..64 * i + 64;
            gate_head(
                &mut z.gated[range.clone()],
                &attended[range.clone()],
                &gate[range],
            );
        }
        Ok((z, rows, x, out))
    }
}

impl crate::qwen4::Qwen4Graph {
    pub(crate) fn isolated_qsa(
        &self,
        i: usize,
        points: &[usize],
        mut words: &[f32],
    ) -> Result<Vec<serde_json::Value>> {
        let crate::qwen4::graph::Attention::Indexed(_, op) = &self.layers[i].attention else {
            return Err(crate::Error::compute("not an indexed layer"));
        };
        let n = *points.last().unwrap();
        let history = History {
            keys: take(&mut words, n * 128).as_chunks::<128>().0,
            values: take(&mut words, n * 128).as_chunks::<128>().0,
            raw: take(&mut words, n * 128).as_chunks::<128>().0,
            groups: take(&mut words, (n / 4) * 128).as_chunks::<128>().0,
        };
        let mut frames = Vec::with_capacity(points.len());
        for &p in points {
            let (z, rows, x, y) = op.isolate(p, &history, &mut words)?;
            let detail = z.fields(&x, &y);
            frames.push(serde_json::json!({"n":p,"layer":i,"rows":rows,"detail":detail}));
        }
        assert!(words.is_empty(), "trailing station input");
        Ok(frames)
    }
}
