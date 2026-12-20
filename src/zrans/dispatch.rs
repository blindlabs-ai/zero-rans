#![forbid(unsafe_code)]
//! Fast `O(n)` (`<= 16 KiB` strided sample) pure-integer structural router for `MaxRatio` mode.

use super::bwt_block::{should_apply_arm64, should_apply_x86};
use super::filters::{
    is_incompressible_fast, perm16_fast_gate, probe_stride_entropy, FILTER_NONE, FILTER_PAETH,
    FILTER_TRANSPOSE_D1,
};
use super::rans8::shannon_h0_q16;
use super::{FAST_BLOCK_SIZE, H0_RAW_THRESHOLD_Q16, MED_BLOCK_SIZE};

const SAMPLE_CAP: usize = 16_384;
const WIN_LEN: usize = 2_048;

/// Target compression route selected by the structural classifier for a `MaxRatio` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxRoute {
    /// Store uncompressed bytes (`MODE_RAW`).
    Raw,
    /// Encode with 0-order 8-way interleaved rANS (`MODE_RANS0`).
    Rans0,
    /// Encode with 2D/columnar stride-filtered LZ77 (`MODE_STRIDE_LZ`).
    StrideLz,
    /// Encode directly with BWT + context range coder (`MODE_BWT`).
    Bwt,
    /// Encode directly with optimal-parse 4-rep context LZ (`MODE_OPT_LZ`).
    OptLz,
    /// Evaluate `min(BWT, OPT_LZ)` in borderline text regimes.
    TrialBwtOpt,
    /// Evaluate `min(STRIDE_LZ, BWT, OPT_LZ)` with `perm16` enabled.
    TrialAll,
}

/// Output of [`classify_max_ratio`], bundling the chosen [`MaxRoute`] with any stride probe result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxDispatch {
    /// Selected encoder route.
    pub route: MaxRoute,
    /// Cached `(filter_tag, stride, best_h0_q16)` from `probe_stride_entropy`, if computed.
    pub stride_probe: Option<(u8, u16, u32)>,
}

/// Estimates lag-`1..=8` byte predictability to detect flat-lag and memoryless IID sources.
pub fn l1_iid_probe(src: &[u8]) -> (bool, bool) {
    let n = src.len();
    if n < 32 { return (true, false); }
    let wins = if n >= 1024 { [(0usize, 512usize), (n >> 1, (n >> 1) + 512)] } else { [(0, n), (n, n)] };
    let (mut counts, mut eq, mut tot) = ([0u32; 256], [0u32; 8], 0u32);
    for &(st, en) in &wins {
        if st >= en { continue; }
        tot += (en - st) as u32;
        for i in st..en {
            let b = src[i];
            counts[b as usize] += 1;
            for lag in 1..=8usize { if i >= st + lag && b == src[i - lag] { eq[lag - 1] += 1; } }
        }
    }
    let exp_eq = (counts.iter().map(|&c| (c as u64) * (c as u64)).sum::<u64>() / (tot as u64).max(1)) as u32;
    let max_eq = *eq.iter().max().unwrap_or(&0);
    (max_eq <= exp_eq.saturating_add(24), max_eq <= exp_eq.saturating_add(exp_eq >> 2).saturating_add(12))
}

fn sample_features(smp: &[u8]) -> (u32, u32, u32, u32) {
    let (mut asc, mut o1h, mut m4, mut m16) = (0u32, 0u32, 0u32, 0u32);
    let (mut last1, mut h4) = ([0u8; 256], [u16::MAX; 4096]);
    for (i, &b) in smp.iter().enumerate() {
        if matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7E) { asc += 1; }
        if i >= 1 {
            let p = smp[i - 1] as usize;
            if last1[p] == b { o1h += 1; }
            last1[p] = b;
        }
    }
    if smp.len() >= 16 {
        for i in 0..=smp.len() - 16 {
            let v4 = u32::from_le_bytes([smp[i], smp[i + 1], smp[i + 2], smp[i + 3]]);
            let h = ((v4.wrapping_mul(0x9E37_79B1)) >> 20) as usize & 4095;
            let prev = h4[h];
            h4[h] = i as u16;
            if prev != u16::MAX {
                let p = prev as usize;
                if smp[p..p + 4] == smp[i..i + 4] {
                    m4 += 1;
                    if smp[p..p + 16] == smp[i..i + 16] { m16 += 1; }
                }
            }
        }
    }
    let sn = smp.len().max(1) as u32;
    let pairs = smp.len().saturating_sub(1).max(1) as u32;
    let mtot = smp.len().saturating_sub(15).max(1) as u32;
    ((asc * 1000) / sn, (o1h * 1000) / pairs, (m4 * 1000) / mtot, (m16 * 1000) / mtot)
}

/// Classifies a `MaxRatio` block into its optimal encoder route in `O(n)` (`< 0.3 ms` on `3 MiB`).
pub fn classify_max_ratio(src: &[u8]) -> MaxDispatch {
    if src.is_empty() || is_incompressible_fast(src) {
        return MaxDispatch { route: MaxRoute::Raw, stride_probe: None };
    }
    let (raw_h0, (flat_lag, is_iid)) = (shannon_h0_q16(src), l1_iid_probe(src));
    if raw_h0 > H0_RAW_THRESHOLD_Q16 && flat_lag {
        return MaxDispatch { route: MaxRoute::Raw, stride_probe: None };
    }
    let probe = probe_stride_entropy(src);
    let (ftag, _stride, best_h0) = probe;
    if is_iid && ftag == FILTER_NONE && src.len() <= FAST_BLOCK_SIZE && raw_h0 <= 300_000 {
        return MaxDispatch { route: MaxRoute::Rans0, stride_probe: Some(probe) };
    }
    if perm16_fast_gate(src) { return MaxDispatch { route: MaxRoute::TrialAll, stride_probe: Some(probe) }; }
    let mut stack_buf = [0u8; SAMPLE_CAP];
    let smp: &[u8] = if src.len() <= SAMPLE_CAP { src } else {
        let span = src.len() - WIN_LEN;
        let q = span / 7;
        let r = span - q * 7;
        let (mut off, mut rem) = (0usize, 0usize);
        for w in 0..8usize {
            stack_buf[w * WIN_LEN..(w + 1) * WIN_LEN].copy_from_slice(&src[off..off + WIN_LEN]);
            if w < 7 {
                off += q;
                rem += r;
                if rem >= 7 {
                    rem -= 7;
                    off += 1;
                }
            }
        }
        &stack_buf
    };
    let (ascii_pm, o1_hit_pm, match4_pm, match16_pm) = sample_features(smp);
    let is_2d = raw_h0 >= 65_536 && ((ftag == FILTER_PAETH && best_h0.saturating_mul(4) <= raw_h0)
        || (ftag == FILTER_TRANSPOSE_D1 && best_h0 > 0
            && best_h0.saturating_mul(5) <= raw_h0.saturating_mul(2) && match16_pm < 250));
    let route = if is_2d { MaxRoute::StrideLz }
        else if should_apply_x86(smp) || should_apply_arm64(smp) || ascii_pm < 920 { MaxRoute::OptLz }
        else if src.len() <= MED_BLOCK_SIZE { MaxRoute::TrialBwtOpt }
        else if o1_hit_pm >= 295 { MaxRoute::Bwt }
        else if o1_hit_pm < 250 && match4_pm >= 350 { MaxRoute::OptLz }
        else { MaxRoute::TrialBwtOpt };
    MaxDispatch { route, stride_probe: Some(probe) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    #[test]
    fn classify_structural_regimes_cleanly() {
        assert_eq!(classify_max_ratio(&[]).route, MaxRoute::Raw);
        assert_eq!(classify_max_ratio(b"hello").route, MaxRoute::TrialBwtOpt);
        let (mut s, mut rnd, mut iid) = (0xCAFE_BABE_1234_5678u64, Vec::new(), Vec::new());
        for _ in 0..65_536 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rnd.push((s >> 56) as u8);
            iid.push((((s >> 33) % 11) as i8 - 5) as u8);
        }
        assert_eq!((classify_max_ratio(&rnd).route, classify_max_ratio(&iid).route), (MaxRoute::Raw, MaxRoute::Rans0));
        let mut ui = vec![0u8; 512 * 512];
        for y in 0..512usize { for x in 0..512usize { ui[y * 512 + x] = (((x >> 2) * 3 + (y >> 2) * 5) & 255) as u8; } }
        assert_eq!(classify_max_ratio(&ui).route, MaxRoute::StrideLz);
        let mut db = vec![0u8; 320_000];
        for i in (0..db.len()).step_by(4096) { db[i] = (i >> 12) as u8; db[i + 1] = 0xAA; }
        assert_eq!(classify_max_ratio(&db).route, MaxRoute::OptLz);
        let mut rs = Vec::with_capacity(320_000);
        while rs.len() < 320_000 { rs.extend_from_slice(b"pub fn step(x: usize) -> usize { x + 1 }\n"); }
        assert_eq!(classify_max_ratio(&rs).route, MaxRoute::Bwt);
    }
}
