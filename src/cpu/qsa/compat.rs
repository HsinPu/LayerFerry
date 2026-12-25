//! Experimental membership matching the pinned Windows CPU top-k implementation.
//! IEEE numeric equality includes both signs of zero. The order *within* the
//! selected set is not exposed; attention still gathers in chronological order.
//!
//! Partition schedule adapted to Rust from microsoft/STL vs-2022-17.14,
//! stl/inc/algorithm (MSVC 14.44). Copyright (c) Microsoft Corporation.
//! SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! See docs/third-party/msvc-stl-{LICENSE,NOTICE}.txt.

use crate::{Error, Result};
use std::io::{self, Read, Write};

const MAX_WIDTH: usize = 1056;
const BUDGET: usize = 512;
const COUNT_LIMIT: u32 = 5000;
type Entry = (u16, f32);

fn median3(a: &mut [Entry], x: usize, y: usize, z: usize) {
    if a[y].1 > a[x].1 {
        a.swap(x, y);
    }
    if a[z].1 > a[y].1 {
        a.swap(y, z);
        if a[y].1 > a[x].1 {
            a.swap(x, y);
        }
    }
}

fn partition(a: &mut [Entry]) -> (usize, usize) {
    let n = a.len();
    let (middle, last) = (n / 2, n - 1);
    if n > 41 {
        let step = n / 8;
        for [l, m, r] in [
            [0, step, 2 * step],
            [middle - step, middle, middle + step],
            [last - 2 * step, last - step, last],
            [step, middle, last - step],
        ] {
            median3(a, l, m, r);
        }
    } else {
        median3(a, 0, middle, last);
    }
    let pivot = a[middle].1;
    let (mut lo, mut hi) = (middle, middle + 1);
    while lo > 0 && a[lo - 1].1 == pivot {
        lo -= 1;
    }
    while hi < n && a[hi].1 == pivot {
        hi += 1;
    }
    // Enlarge the equal band inward from each frontier. When one frontier
    // runs out, rotate the band rather than changing its membership order.
    let (mut left, mut right) = (lo, hi);
    loop {
        while right < n && a[right].1 <= pivot {
            if a[right].1 == pivot {
                a.swap(hi, right);
                hi += 1;
            }
            right += 1;
        }
        while left > 0 && a[left - 1].1 >= pivot {
            left -= 1;
            if a[left].1 == pivot {
                lo -= 1;
                a.swap(lo, left);
            }
        }
        match (left == 0, right == n) {
            (true, true) => return (lo, hi),
            (true, false) => {
                if hi != right {
                    a.swap(lo, hi);
                }
                a.swap(lo, right);
                lo += 1;
                hi += 1;
                right += 1;
            }
            (false, true) => {
                left -= 1;
                lo -= 1;
                hi -= 1;
                a.swap(left, lo);
                a.swap(lo, hi);
            }
            (false, false) => {
                left -= 1;
                a.swap(left, right);
                right += 1;
            }
        }
    }
}

fn select_nth(mut a: &mut [Entry], mut rank: usize) {
    while a.len() > 32 {
        let (lo, hi) = partition(a);
        if rank < lo {
            a = &mut a[..lo];
        } else if rank >= hi {
            a = &mut a[hi..];
            rank -= hi;
        } else {
            return;
        }
    }
    // Strict comparison keeps each small partition's original tie order.
    for i in 1..a.len() {
        let mut j = i;
        while j > 0 && a[j].1 > a[j - 1].1 {
            a.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn invalid() -> Error {
    Error::option("stdin", "invalid bounded QSA selector packet")
}

pub(crate) fn members(scores: &[f32], visible: usize) -> Result<Vec<u16>> {
    if scores.len() > MAX_WIDTH
        || visible > scores.len()
        || !scores[..visible].iter().all(|x| x.is_finite())
        || !scores[visible..].iter().all(|&x| x == f32::NEG_INFINITY)
    {
        return Err(invalid());
    }
    if visible <= BUDGET {
        return Ok((0..visible as u16).collect());
    }
    let mut groups: Vec<_> = scores
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u16, x))
        .collect();
    select_nth(&mut groups, BUDGET - 1);
    let mut ids: Vec<_> = groups[..BUDGET].iter().map(|&(i, _)| i).collect();
    ids.sort_unstable();
    if ids.last().is_none_or(|&i| i as usize >= visible) {
        return Err(Error::compute("QSA compatibility selected a masked group"));
    }
    Ok(ids)
}

/// Replay the upstream allocated width without scoring any masked group.
pub(crate) fn select_window(
    q: &[f32],
    groups: &[[f32; 128]],
    n: usize,
    end: usize,
) -> Result<Vec<usize>> {
    let visible = n / 4;
    if n == 0 || !(n..=4223).contains(&end) || q.len() != 512 || groups.len() != visible {
        return Err(Error::compute("invalid QSA experimental window"));
    }
    if visible <= BUDGET {
        return Ok((0..n).collect());
    }
    let mut scores = vec![f32::NEG_INFINITY; end.div_ceil(4)];
    for (slot, key) in scores.iter_mut().zip(groups) {
        *slot = super::group_score(q, key)?;
    }
    let mut rows = Vec::with_capacity(4 * BUDGET + n % 4);
    for group in members(&scores, visible)? {
        let start = usize::from(group) * 4;
        rows.extend(start..start + 4);
    }
    rows.extend(visible * 4..n);
    Ok(rows)
}

fn take<const W: usize>(r: &mut impl Read) -> Result<[u8; W]> {
    let mut a = [0; W];
    r.read_exact(&mut a).map_err(|_| invalid())?;
    Ok(a)
}

fn replay(mut r: impl Read) -> Result<Vec<u8>> {
    if &take::<8>(&mut r)? != b"LFQSEL1:" {
        return Err(invalid());
    }
    let count = u32::from_le_bytes(take(&mut r)?);
    if !(1..=COUNT_LIMIT).contains(&count) {
        return Err(invalid());
    }
    let mut out = Vec::with_capacity(count as usize * 2 * BUDGET);
    let mut scores = [0.; MAX_WIDTH];
    let mut raw = [0; MAX_WIDTH * 4];
    for _ in 0..count {
        let visible = u32::from_le_bytes(take(&mut r)?) as usize;
        let width = u32::from_le_bytes(take(&mut r)?) as usize;
        if visible > width || width > MAX_WIDTH {
            return Err(invalid());
        }
        r.read_exact(&mut raw[..width * 4]).map_err(|_| invalid())?;
        for (dst, x) in scores.iter_mut().zip(raw[..width * 4].as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*x);
        }
        for group in members(&scores[..width], visible)? {
            out.extend_from_slice(&group.to_le_bytes());
        }
    }
    if r.read(&mut [0]).map_err(|_| invalid())? != 0 {
        return Err(invalid());
    }
    Ok(out)
}

#[doc(hidden)]
pub fn workstation_qsa_replay() -> Result<()> {
    let out = replay(io::stdin().lock())?;
    let mut writer = io::stdout().lock();
    writer
        .write_all(&out)
        .and_then(|_| writer.flush())
        .map_err(Error::write)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_is_numeric_and_future_stays_masked() {
        let mut scores = vec![f32::NEG_INFINITY; 640];
        scores[..513].fill(-0.);
        assert_eq!(members(&scores, 513).unwrap(), (0..512).collect::<Vec<_>>());
        scores[512] = f32::from_bits(1);
        let chosen = members(&scores, 513).unwrap();
        assert_eq!(chosen.len(), 512);
        assert_eq!(chosen[511], 512);
        scores[513] = 8.;
        assert!(members(&scores, 513).is_err());
        scores[513] = f32::NEG_INFINITY;
        scores[512] = f32::NAN;
        assert!(members(&scores, 513).is_err());
    }

    #[test]
    fn replay_is_complete_or_rejected() {
        let mut case = b"LFQSEL1:".to_vec();
        case.extend(1u32.to_le_bytes());
        case.extend(2u32.to_le_bytes());
        case.extend(3u32.to_le_bytes());
        for x in [0f32, 0., f32::NEG_INFINITY] {
            case.extend(x.to_le_bytes());
        }
        assert_eq!(replay(case.as_slice()).unwrap(), [0, 0, 1, 0]);
        assert!(replay(&case[..case.len() - 1]).is_err());
        case.push(10);
        assert!(replay(case.as_slice()).is_err());
    }
}
