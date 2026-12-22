//! 4-way Order-1 + post-match rANS (`O1_RANS4`) literal codec and greedy MDL context clusterer.
//!
//! Uses `8`-bit (`256`-slot) decode LUTs across up to `16` MDL-clustered contexts (`16 KiB == L1D / 2`)
//! with a compact nibble-packed bucket-to-cluster map and branchless 4-way interleaved refill.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::lz_fused_seq::{read_bounded_freq, write_bounded_freq};
use crate::lz_split::copy_lz_match_slice;
use crate::rans8::{
    decode_packed_slot, finish_shared_stream, parse_shared_stream, rans_enc_step_scalar,
    rans_refill_branchless, refill_checked_u16, verify_terminal_shared, EncSym, MAX_STAGE_WORDS, RANS_L,
};
use crate::socket_lz2d::{
    cold_reserve, cold_resize, fast_log2_u64, fill_enc_bits, fill_lut_bits, initial_reps, mtf_update,
    normalize_counts_bits, predict_literal, RawBitReader, RawBitWriter, LIT_XFORM_RAW,
};
use crate::wire::{Error, Reader, Result};

/// Scale precision (`8` bits -> `256`-slot LUTs) for Order-1 4-way literal rANS.
pub(crate) const O1_SCALE_BITS: u32 = 8;
/// Normalization sum (`256`) for 8-bit Order-1 literal rANS tables.
pub(crate) const O1_SCALE_TOTAL: u32 = 1 << O1_SCALE_BITS;
/// Number of LUT slots per 8-bit Order-1 decode table (`256`).
pub(crate) const O1_LUT_LEN: usize = 1 << O1_SCALE_BITS;
/// Maximum MDL-clustered Order-1 literal contexts (`16 * 256 * 4 = 16 KiB == L1D / 2`).
pub(crate) const O1_NUM_CTXS: usize = 16;
/// Maximum distinct frequent previous-byte slots before fallback base classes.
pub(crate) const O1_MAX_TOP: usize = 40;
/// Number of ASCII/structural fallback previous-byte classes (`0..7`).
pub(crate) const O1_NUM_BASE_CLASSES: usize = 7;
/// Maximum raw bucket count (`O1_MAX_TOP + O1_NUM_BASE_CLASSES + 1` post-match bucket).
pub(crate) const O1_RAW_BKTS: usize = O1_MAX_TOP + O1_NUM_BASE_CLASSES + 1;

/// Flag bit in O1 literal header selecting static 2-stage 4-bit nibble 4-way rANS (`16 KiB` LUT).
const FLAG_NIB_2STAGE: u8 = 0x40;
/// Flag bit in NIB4 header enabling Stage-1 post-match `pm_hi` XOR residual clusters.
const FLAG_NIB_PM: u8 = 0x80;
/// Scale precision (`6` bits -> `64`-slot `u16` LUTs) for 2-stage nibble rANS.
const NIB_SCALE_BITS: u32 = 6;
/// Normalization sum (`64`) for 6-bit 2-stage nibble rANS tables.
const NIB_SCALE_TOTAL: u32 = 1 << NIB_SCALE_BITS;
/// Number of `u16` LUT slots per 6-bit nibble decode table (`64`).
const NIB_LUT_LEN: usize = NIB_SCALE_TOTAL as usize;
/// Total `u16` LUT clusters (`128 * 64 * 2 B = 16,384 B == L1D / 2`).
const NIB_MAX_CLUSTERS: usize = 128;
/// Maximum non-pm `hi`-nibble clusters (rest of `128` goes to `pm_hi` + per-`hi` `lo` clusters).
const NIB_MAX_HI_CL: usize = 36;
/// Maximum post-match `pm_hi` XOR residual clusters.
const NIB_MAX_PM_CL: usize = 16;
/// Maximum frequent `prev_byte` slots shared across Stage 1 (`hi`) and Stage 2 (`lo`).
const NIB_MAX_TOP: usize = 36;
/// Structural ASCII fallback buckets (`o1_class7(prev)` -> `0..7`) shared across Stage 1 & 2.
const NIB_FB: usize = O1_NUM_BASE_CLASSES;
/// Maximum raw bucket count across normal (`<= 43`) and `pm_hi` (`<= 49`) MDL passes.
const NIB_MAX_RAW: usize = 56;
/// Cached `c * log2(c)` LUT size inside `O1RansArena`.
const NIB_CLOG2_LEN: usize = 2048;

#[inline(always)]
fn clog2_fast(c: u64, lut: &[f64; 256]) -> f64 {
    if c < 256 {
        lut[c as usize]
    } else {
        (c as f64) * fast_log2_u64(c)
    }
}

#[inline]
fn hist_stats_mask(counts: &[u64; 256], lut: &[f64; 256]) -> (u64, f64, usize, usize, usize, [u64; 4]) {
    let (mut total, mut sum, mut nnz, mut lo, mut hi) = (0u64, 0.0f64, 0usize, 255usize, 0usize);
    let mut mask = [0u64; 4];
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            total += c;
            nnz += 1;
            mask[s >> 6] |= 1u64 << (s & 63);
            if s < lo {
                lo = s;
            }
            if s > hi {
                hi = s;
            }
            if c > 1 {
                sum += clog2_fast(c, lut);
            }
        }
    }
    (total, sum, nnz, lo, hi, mask)
}

#[inline]
fn merged_pair_bits_fast(
    ca: &[u64; 256],
    cb: &[u64; 256],
    ma: &[u64; 4],
    mb: &[u64; 4],
    sum_ab: f64,
    nnz_ab: usize,
    tot: u64,
    lut: &[f64; 256],
) -> (f64, usize) {
    if tot <= 1 {
        return (0.0, usize::from(tot == 1));
    }
    let (mut delta, mut shared) = (0.0f64, 0usize);
    for w in 0..4usize {
        let mut bits = ma[w] & mb[w];
        while bits != 0 {
            let s = (w << 6) | (bits.trailing_zeros() as usize);
            bits &= bits - 1;
            let (a, b) = (ca[s], cb[s]);
            delta += clog2_fast(a + b, lut) - clog2_fast(a, lut) - clog2_fast(b, lut);
            shared += 1;
        }
    }
    (clog2_fast(tot, lut) - (sum_ab + delta), nnz_ab - shared)
}

#[inline]
pub(crate) fn o1_hdr_bits(nnz: usize, _lo: usize, _hi: usize) -> f64 {
    if nnz <= 1 {
        return 8.0;
    }
    let n1 = (nnz - 1) as f64;
    let mask = 92.0f64.min(5.0 + (nnz as f64) * 7.0);
    1.0 + mask + n1 * 4.0
}

/// Greedy pairwise MDL context merger over up to `K` 256-symbol histograms.
pub(crate) fn cluster_mdl<const K: usize>(
    counts: &mut [[u64; 256]],
    n_buckets: usize,
    max_clusters: usize,
    hdr_fn: fn(usize, usize, usize) -> f64,
) -> (usize, [u8; K]) {
    let mut clog2 = [0.0f64; 256];
    for c in 2..256usize {
        clog2[c] = (c as f64) * fast_log2_u64(c as u64);
    }
    let nb = n_buckets.min(K).min(counts.len());
    let (mut totals, mut active, mut cost) = ([0u64; K], [false; K], [0.0f64; K]);
    let (mut self_sum, mut nnz_arr, mut masks) = ([0.0f64; K], [0usize; K], [[0u64; 4]; K]);
    let (mut lo, mut hi, mut map) = ([255usize; K], [0usize; K], [0u8; K]);
    let (mut first_act, mut has_first, mut n_active) = (0usize, false, 0usize);
    let mut act_list = [0usize; K];
    for s in 0..nb {
        let (t, ss, nz, s_lo, s_hi, m) = hist_stats_mask(&counts[s], &clog2);
        totals[s] = t;
        self_sum[s] = ss;
        nnz_arr[s] = nz;
        masks[s] = m;
        if t > 0 {
            if !has_first {
                first_act = s;
                has_first = true;
            }
            active[s] = true;
            act_list[n_active] = s;
            n_active += 1;
            lo[s] = s_lo;
            hi[s] = s_hi;
            let eb = if t <= 1 { 0.0 } else { clog2_fast(t, &clog2) - ss };
            cost[s] = eb + hdr_fn(nz, s_lo, s_hi);
            map[s] = s as u8;
        }
    }
    for s in 0..nb {
        if !active[s] {
            map[s] = first_act as u8;
        }
    }

    let mut gains = [[f64::NEG_INFINITY; K]; K];
    for i in 0..n_active {
        let a = act_list[i];
        for j in (i + 1)..n_active {
            let b = act_list[j];
            let (mlo, mhi) = (lo[a].min(lo[b]), hi[a].max(hi[b]));
            let (mb, mnz) = merged_pair_bits_fast(
                &counts[a],
                &counts[b],
                &masks[a],
                &masks[b],
                self_sum[a] + self_sum[b],
                nnz_arr[a] + nnz_arr[b],
                totals[a] + totals[b],
                &clog2,
            );
            gains[a][b] = (cost[a] + cost[b]) - (mb + hdr_fn(mnz, mlo, mhi));
        }
    }

    while n_active > 1 {
        let must_merge = n_active > max_clusters;
        let mut best_gain = if must_merge { f64::NEG_INFINITY } else { 0.0f64 };
        let mut best_pair: Option<(usize, usize)> = None;
        for i in 0..n_active {
            let a = act_list[i];
            for j in (i + 1)..n_active {
                let b = act_list[j];
                let (p, q) = if a < b { (a, b) } else { (b, a) };
                let g = gains[p][q];
                if g >= best_gain {
                    best_gain = g;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((bi, bj)) = best_pair else { break };
        let (a_raw, b_raw) = (act_list[bi], act_list[bj]);
        let (a, b, drop_idx) = if a_raw < b_raw {
            (a_raw, b_raw, bj)
        } else {
            (b_raw, a_raw, bi)
        };
        let (mlo, mhi) = (lo[a].min(lo[b]), hi[a].max(hi[b]));
        for w in 0..4usize {
            let mut bits = masks[b][w];
            while bits != 0 {
                let s = (w << 6) | (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                counts[a][s] += counts[b][s];
            }
            masks[a][w] |= masks[b][w];
        }
        totals[a] += totals[b];
        lo[a] = mlo;
        hi[a] = mhi;
        let (mut ss, mut mnz) = (0.0f64, 0usize);
        for w in 0..4usize {
            let mut bits = masks[a][w];
            while bits != 0 {
                let s = (w << 6) | (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                let c = counts[a][s];
                mnz += 1;
                if c > 1 {
                    ss += clog2_fast(c, &clog2);
                }
            }
        }
        self_sum[a] = ss;
        nnz_arr[a] = mnz;
        let mb = if totals[a] <= 1 {
            0.0
        } else {
            clog2_fast(totals[a], &clog2) - ss
        };
        cost[a] = mb + hdr_fn(mnz, mlo, mhi);
        active[b] = false;
        n_active -= 1;
        act_list[drop_idx] = act_list[n_active];
        for m in map.iter_mut().take(nb) {
            if usize::from(*m) == b {
                *m = a as u8;
            }
        }
        for k in 0..n_active {
            let x = act_list[k];
            if x == a {
                continue;
            }
            let (p, q) = if x < a { (x, a) } else { (a, x) };
            let (plo, phi) = (lo[p].min(lo[q]), hi[p].max(hi[q]));
            let (pb, pnz) = merged_pair_bits_fast(
                &counts[p],
                &counts[q],
                &masks[p],
                &masks[q],
                self_sum[p] + self_sum[q],
                nnz_arr[p] + nnz_arr[q],
                totals[p] + totals[q],
                &clog2,
            );
            gains[p][q] = (cost[p] + cost[q]) - (pb + hdr_fn(pnz, plo, phi));
        }
    }
    let (mut n_cl, mut remap) = (0usize, [0u8; K]);
    for s in 0..nb {
        if active[s] {
            if n_cl != s {
                counts[n_cl] = counts[s];
            }
            remap[s] = n_cl as u8;
            n_cl += 1;
        }
    }
    for i in 0..nb {
        let old = usize::from(map[i]);
        map[i] = remap[old];
    }
    (n_cl.max(1), map)
}

/// Maps any previous byte to one of `7` structural/ASCII fallback classes (`0..7`).
#[inline(always)]
pub(crate) const fn o1_class7(b: u8) -> usize {
    match b {
        b' ' | b'\t' => 0,
        b'\n' | b'\r' => 1,
        b'a'..=b'z' => 2,
        b'A'..=b'Z' => 3,
        b'0'..=b'9' => 4,
        b'_' | b'.' | b':' | b'(' | b')' | b',' | b';' | b'=' | b'[' | b']' | b'{' | b'}' | b'<'
        | b'>' | b'"' | b'\'' => 5,
        _ => 6,
    }
}

#[repr(C, align(64))]
struct O1Maps {
    raw: [u8; 256],
    cls: [u8; 256],
}

#[repr(C, align(64))]
struct O1Map([u8; 256]);

/// Cache-line-aligned `16 KiB` (`16 * 256 * 4 B == L1D / 2`) Order-1 decode LUT table.
#[repr(C, align(64))]
pub(crate) struct O1Luts(pub(crate) [[u32; O1_LUT_LEN]; O1_NUM_CTXS]);

/// Cache-line-aligned `16 KiB` (`128 * 64 * 2 B == L1D / 2`) 2-stage 6-bit nibble LUT bank.
#[repr(C, align(64))]
pub(crate) struct NibLuts(pub(crate) [[u16; NIB_LUT_LEN]; NIB_MAX_CLUSTERS]);

/// Precomputed `o1_class7` lookup table for 1-cycle post-match previous-byte classification.
const PCLS7_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = o1_class7(b as u8) as u8;
        b += 1;
    }
    t
};

/// Reusable zero-allocation scratch tables for Order-1 4-way literal rANS.
pub(crate) struct O1RansArena {
    pub(crate) luts: Option<Box<O1Luts>>,
    pub(crate) nib_luts: Option<Box<NibLuts>>,
    pub(crate) counts: Vec<[u64; 256]>,
    pub(crate) enc: Vec<[EncSym; 256]>,
    pub(crate) nib_enc: Vec<[EncSym; 16]>,
    pub(crate) nib_gains: Vec<f32>,
    nib_cnt32: Vec<[u32; 16]>,
    nib_cl_sc: Vec<Cluster16Scratch>,
    nib_clog2: [f32; NIB_CLOG2_LEN],
    nib_log2_64: [f32; 65],
    nib_luts_ready: bool,
}

impl O1RansArena {
    pub(crate) fn new() -> Self {
        Self {
            luts: None,
            nib_luts: None,
            counts: Vec::new(),
            enc: Vec::new(),
            nib_enc: Vec::new(),
            nib_gains: Vec::new(),
            nib_cnt32: Vec::new(),
            nib_cl_sc: Vec::new(),
            nib_clog2: [0.0f32; NIB_CLOG2_LEN],
            nib_log2_64: [0.0f32; 65],
            nib_luts_ready: false,
        }
    }

    #[inline]
    pub(crate) fn luts_mut(&mut self) -> &mut O1Luts {
        self.luts.get_or_insert_with(|| Box::new(O1Luts([[0u32; O1_LUT_LEN]; O1_NUM_CTXS])))
    }

    #[inline]
    pub(crate) fn nib_luts_mut(&mut self) -> &mut NibLuts {
        self.nib_luts.get_or_insert_with(|| {
            Box::new(NibLuts([[0u16; NIB_LUT_LEN]; NIB_MAX_CLUSTERS]))
        })
    }

    #[inline]
    pub(crate) fn ensure_enc(&mut self) {
        if self.enc.len() < O1_NUM_CTXS {
            cold_resize(&mut self.enc, O1_NUM_CTXS, [EncSym::default(); 256]);
        }
    }

    #[inline]
    pub(crate) fn ensure_nib_enc(&mut self) {
        self.reset_nib_enc();
    }

    #[inline]
    fn reset_nib_enc(&mut self) {
        let need_cnt = NIB_MAX_RAW * 18;
        if self.nib_cnt32.len() < need_cnt {
            cold_resize(&mut self.nib_cnt32, need_cnt, [0u32; 16]);
        }
        if self.nib_enc.len() < NIB_MAX_CLUSTERS {
            cold_resize(&mut self.nib_enc, NIB_MAX_CLUSTERS, [EncSym::default(); 16]);
        }
        let g_need = NIB_MAX_RAW * NIB_MAX_RAW;
        if self.nib_gains.len() < g_need {
            cold_resize(&mut self.nib_gains, g_need, f32::NEG_INFINITY);
        }
        if self.nib_cl_sc.is_empty() {
            cold_init_cluster16_vec(&mut self.nib_cl_sc);
        }
        if !self.nib_luts_ready {
            for c in 2..NIB_CLOG2_LEN {
                self.nib_clog2[c] = (c as f32) * (fast_log2_u64(c as u64) as f32);
            }
            for f in 1..=64usize {
                self.nib_log2_64[f] = 6.0f32 - (fast_log2_u64(f as u64) as f32);
            }
            self.nib_luts_ready = true;
        }
    }
}

/// Encodes literals using 4-way Order-1 rANS (2-stage 4-bit nibble when `!use_pm_diff`).
pub(crate) fn encode_o1_rans4_into(
    lits: &[u8],
    prevs: &[u8],
    match_bytes: &[u8],
    is_pm: &[bool],
    use_pm_diff: bool,
    o1: &mut O1RansArena,
    rans_words: &mut Vec<u16>,
    out: &mut Vec<u8>,
) -> Result<bool> {
    let n = lits.len();
    if n < 64 || prevs.len() != n || match_bytes.len() != n || is_pm.len() != n {
        return Ok(false);
    }
    if !use_pm_diff && n >= 512 {
        o1.reset_nib_enc();
        return encode_o1_nib4_into(lits, prevs, match_bytes, is_pm, o1, rans_words, out);
    }
    let mut prev_freq = [0u32; 256];
    for i in 0..n {
        if !(use_pm_diff && is_pm[i]) {
            prev_freq[usize::from(prevs[i])] += 1;
        }
    }
    let max_top = 36usize;
    let (mut top_bytes, mut n_top, mut used) = ([0u8; O1_MAX_TOP], 0usize, [false; 256]);
    for slot in &mut top_bytes[..max_top] {
        let (mut best_b, mut best_f) = (0usize, 9u32);
    for b in 0..256usize {
            if !used[b] && prev_freq[b] > best_f {
                best_f = prev_freq[b];
                best_b = b;
            }
        }
        if best_f < 10 {
            break;
        }
        *slot = best_b as u8;
        used[best_b] = true;
        n_top += 1;
    }
    let mut maps = O1Maps {
        raw: [0u8; 256],
        cls: [0u8; 256],
    };
    for b in 0..256usize {
        maps.raw[b] = (n_top + o1_class7(b as u8)) as u8;
    }
    for i in 0..n_top {
        maps.raw[usize::from(top_bytes[i])] = i as u8;
    }

    let pm_bkt = n_top + O1_NUM_BASE_CLASSES;
    let nb = pm_bkt + usize::from(use_pm_diff);
    if o1.counts.len() < nb {
        cold_resize(&mut o1.counts, nb, [0u64; 256]);
    }
    o1.ensure_enc();
    let counts = &mut o1.counts[..nb];
    for row in counts.iter_mut() {
        row.fill(0);
    }
    for i in 0..n {
        if use_pm_diff && is_pm[i] {
            let sym = lits[i].wrapping_sub(match_bytes[i]);
            counts[pm_bkt][usize::from(sym)] += 1;
        } else {
            counts[usize::from(maps.raw[usize::from(prevs[i])])][usize::from(lits[i])] += 1;
        }
    }
    let (n_cl, b2c) = cluster_mdl::<O1_RAW_BKTS>(counts, nb, O1_NUM_CTXS, o1_hdr_bits);
    if n_cl <= 1 {
        return Ok(false);
    }

    for b in 0..256usize {
        maps.cls[b] = b2c[usize::from(maps.raw[b])];
    }
    let pm_cid = if use_pm_diff { usize::from(b2c[pm_bkt]) } else { 0 };

    out.clear();
    cold_reserve(out, n + 256);
    out.push(if use_pm_diff {
        (n_cl as u8) | 0x80
    } else {
        n_cl as u8
    });
    out.push(n_top as u8);
    out.extend_from_slice(&top_bytes[..n_top]);
    let n_b2c_bytes = (nb + 1) / 2;
    for i in 0..n_b2c_bytes {
        let lo = b2c[i * 2] & 0x0F;
        let hi = if i * 2 + 1 < nb { b2c[i * 2 + 1] & 0x0F } else { 0 };
        out.push(lo | (hi << 4));
    }

    let encs = &mut o1.enc[..O1_NUM_CTXS];
    let mut all_freqs = [[0u16; 256]; O1_NUM_CTXS];
    let (mut present, mut g_lo, mut g_hi) = ([false; 256], 255usize, 0usize);
    for c in 0..n_cl {
        all_freqs[c] = normalize_counts_bits(&counts[c], O1_SCALE_TOTAL);
        for (s, &f) in all_freqs[c].iter().enumerate() {
            if f > 0 {
                present[s] = true;
                if s < g_lo {
                    g_lo = s;
                }
                if s > g_hi {
                    g_hi = s;
                }
            }
        }
        fill_enc_bits(&all_freqs[c], O1_SCALE_BITS, &mut encs[c]);
    }
    let (mut alpha, mut n_alpha) = ([0u8; 256], 0usize);
    for s in g_lo..=g_hi {
        if present[s] {
            alpha[n_alpha] = s as u8;
            n_alpha += 1;
        }
    }
    let g_nbytes = ((g_hi - g_lo) >> 3) + 1;
    out.extend_from_slice(&[g_lo as u8, g_hi as u8]);
    let g_bmp_start = out.len();
    out.resize(g_bmp_start + g_nbytes, 0u8);
    for &sym in &alpha[..n_alpha] {
        let d = usize::from(sym) - g_lo;
        out[g_bmp_start + (d >> 3)] |= 1u8 << (d & 7);
    }
    let alpha_bits = if n_alpha <= 1 {
        0u8
    } else {
        (32 - ((n_alpha - 1) as u32).leading_zeros()) as u8
    };
    let mut bw = RawBitWriter {
        buf: out,
        acc: 0,
        bits: 0,
    };
    for freqs in all_freqs.iter().take(n_cl) {
        let (mut nnz, mut last_ai) = (0usize, 0usize);
        for ai in 0..n_alpha {
            if freqs[usize::from(alpha[ai])] > 0 {
                nnz += 1;
                last_ai = ai;
            }
        }
        if nnz <= 1 {
            bw.write(0, 1);
            bw.write(0, 4);
            if alpha_bits > 0 {
                bw.write(last_ai as u32, alpha_bits);
            }
        } else {
            if nnz <= 16 && 4 + nnz * usize::from(alpha_bits) < n_alpha {
                bw.write(0, 1);
                bw.write((nnz - 1) as u32, 4);
                for ai in 0..n_alpha {
                    if freqs[usize::from(alpha[ai])] > 0 {
                        bw.write(ai as u32, alpha_bits);
                    }
                }
            } else {
                bw.write(1, 1);
                for ai in 0..n_alpha {
                    bw.write(u32::from(freqs[usize::from(alpha[ai])] > 0), 1);
                }
            }
            let (mut sum, mut left) = (0u32, (nnz - 1) as u32);
            for ai in 0..last_ai {
                let f = freqs[usize::from(alpha[ai])];
                if f > 0 {
                    let max_v = O1_SCALE_TOTAL - sum - left - 1;
                    write_bounded_freq(&mut bw, f, max_v);
                    sum += u32::from(f);
                    left -= 1;
                }
            }
        }
    }
    bw.finish();

    rans_words.clear();
    cold_reserve(rans_words, n / 2 + 64);
    let (mut states, mut stage, mut idx) = ([RANS_L; 4], [0u16; MAX_STAGE_WORDS], n);
    while idx > 0 {
        let start = idx.saturating_sub(64);
        let mut lp = 0usize;
        for i in (start..idx).rev() {
            let (cid, sym) = if use_pm_diff && is_pm[i] {
                (pm_cid, lits[i].wrapping_sub(match_bytes[i]))
            } else {
                (usize::from(maps.cls[usize::from(prevs[i])]), lits[i])
            };
            let enc = &encs[cid][usize::from(sym)];
            let k = i & 3;
            states[k] = rans_enc_step_scalar(states[k], enc, O1_SCALE_BITS, &mut stage, &mut lp);
        }
        rans_words.extend_from_slice(&stage[..lp]);
        idx = start;
    }
    finish_shared_stream::<4>(out, &states, rans_words)?;
    Ok(true)
}

/// Borrowed packet arrays and metadata for fused `O1_RANS4` literal decode + LZ replay.
pub(crate) struct O1DecodeInput<'a> {
    pub(crate) lit_s: &'a [u8],
    pub(crate) total_lits: usize,
    pub(crate) enc_stride: usize,
    pub(crate) xform: u8,
    pub(crate) orig_len: usize,
    pub(crate) pkt_ll: &'a [usize],
    pub(crate) pkt_ml: &'a [usize],
    pub(crate) pkt_off: &'a [usize],
}

/// Decodes 4-way Order-1 literals (byte or 2-stage nibble) and replays LZ packets into `out`.
pub(crate) fn decode_lz2d_o1_rans4_into(
    inp: &O1DecodeInput<'_>,
    o1: &mut O1RansArena,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut reader = Reader::new(inp.lit_s);
    let n_cl_tag = reader.read_u8()?;
    if (n_cl_tag & FLAG_NIB_2STAGE) != 0 {
        return decode_lz2d_o1_nib4_into(n_cl_tag, &mut reader, inp, o1, out);
    }
    let has_pm = (n_cl_tag & 0x80) != 0;
    let n_cl = usize::from(n_cl_tag & 0x7F);
    let n_top = usize::from(reader.read_u8()?);
    if n_cl == 0 || n_cl > O1_NUM_CTXS || n_top > O1_MAX_TOP {
        return Err(Error::CorruptProbabilityTable);
    }
    let top_bytes = reader.read_bytes(n_top)?;
    let pm_bkt = n_top + O1_NUM_BASE_CLASSES;
    let nb = pm_bkt + usize::from(has_pm);
    let n_b2c_bytes = (nb + 1) / 2;
    let b2c_raw = reader.read_bytes(n_b2c_bytes)?;
    let mut b2c = [0u8; O1_RAW_BKTS];
    for i in 0..n_b2c_bytes {
        let (lo, hi) = (b2c_raw[i] & 0x0F, b2c_raw[i] >> 4);
        if usize::from(lo) >= n_cl {
            return Err(Error::CorruptProbabilityTable);
        }
        b2c[i * 2] = lo;
        if i * 2 + 1 < nb {
            if usize::from(hi) >= n_cl {
                return Err(Error::CorruptProbabilityTable);
            }
            b2c[i * 2 + 1] = hi;
        } else if hi != 0 {
            return Err(Error::CorruptProbabilityTable);
        }
    }
    let pm_cid = if has_pm { usize::from(b2c[pm_bkt]) } else { 0 };
    let mut o1_map = O1Map([0u8; 256]);
    for b in 0..256usize {
        o1_map.0[b] = b2c[n_top + o1_class7(b as u8)];
    }
    for (i, &tb) in top_bytes.iter().enumerate() {
        o1_map.0[usize::from(tb)] = b2c[i];
    }

    let (g_lo, g_hi) = (usize::from(reader.read_u8()?), usize::from(reader.read_u8()?));
    if g_lo > g_hi {
        return Err(Error::CorruptProbabilityTable);
    }
    let g_bmp = reader.read_bytes(((g_hi - g_lo) >> 3) + 1)?;
    let (mut alpha, mut n_alpha) = ([0u8; 256], 0usize);
    for s in g_lo..=g_hi {
        let d = s - g_lo;
        if (g_bmp[d >> 3] & (1u8 << (d & 7))) != 0 {
            alpha[n_alpha] = s as u8;
            n_alpha += 1;
        }
    }
    if n_alpha == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    let alpha_bits = if n_alpha <= 1 {
        0u8
    } else {
        (32 - ((n_alpha - 1) as u32).leading_zeros()) as u8
    };
    let luts = o1.luts_mut();
    let rest = reader.read_rest();
    let mut br = RawBitReader::new(rest);
    let mut sym_list = [0u8; 256];
    for lut in luts.0.iter_mut().take(n_cl) {
        let mut freqs = [0u16; 256];
        let count = if br.read(1)? == 0 {
            let cnt = (br.read(4)? as usize) + 1;
            let mut prev: Option<usize> = None;
            for k in 0..cnt {
                let ai = if alpha_bits > 0 {
                    br.read(alpha_bits)? as usize
                } else {
                    0
                };
                if ai >= n_alpha || prev.map_or(false, |p| ai <= p) {
                    return Err(Error::CorruptProbabilityTable);
                }
                prev = Some(ai);
                sym_list[k] = alpha[ai];
            }
            cnt
        } else {
            let mut cnt = 0usize;
            for &sym in &alpha[..n_alpha] {
                if br.read(1)? != 0 {
                    sym_list[cnt] = sym;
                    cnt += 1;
                }
            }
            cnt
        };
        if count == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        if count == 1 {
            freqs[usize::from(sym_list[0])] = O1_SCALE_TOTAL as u16;
        } else {
            let mut sum = 0u32;
            for (idx, &sym) in sym_list[..count - 1].iter().enumerate() {
                let left = (count - 1 - idx) as u32;
                let rem = O1_SCALE_TOTAL
                    .checked_sub(sum)
                    .and_then(|r| r.checked_sub(left))
                    .ok_or(Error::CorruptProbabilityTable)?;
                if rem == 0 {
                    return Err(Error::CorruptProbabilityTable);
                }
                let f = read_bounded_freq(&mut br, rem - 1)?;
                freqs[usize::from(sym)] = f;
                sum += u32::from(f);
            }
            let last = O1_SCALE_TOTAL
                .checked_sub(sum)
                .ok_or(Error::CorruptProbabilityTable)?;
            if last == 0 {
                return Err(Error::CorruptProbabilityTable);
            }
            freqs[usize::from(sym_list[count - 1])] = last as u16;
        }
        fill_lut_bits::<O1_LUT_LEN, O1_SCALE_BITS>(&freqs, lut);
    }
    let used = br.finish_stream()?;
    reader = Reader::new(&rest[used..]);
    let (mut states, stream) = parse_shared_stream::<4>(&mut reader)?;
    let raw_1d = inp.xform == LIT_XFORM_RAW && inp.enc_stride == 0;
    let stream_len = stream.len();
    cold_resize(out, inp.orig_len, 0u8);
    let dst = out.as_mut_slice();
    let (mut reps, mut off_idx, mut pos, mut lit_idx, mut spos, mut prev_b) =
        (initial_reps(inp.enc_stride), 0usize, 0usize, 0usize, 0usize, 0u8);
    let mut after_match = false;

    for (&lit_len, &match_len) in inp.pkt_ll.iter().zip(inp.pkt_ml.iter()) {
        let mut rem = lit_len;
        if raw_1d {
            while rem > 0 && ((has_pm && after_match) || (lit_idx & 3) != 0) {
                let k = lit_idx & 3;
                let use_pm = has_pm && after_match && pos >= reps[0] && reps[0] > 0;
                after_match = false;
                let cid = if use_pm {
                    pm_cid
                } else {
                    usize::from(o1_map.0[usize::from(prev_b)])
                };
                let (raw_sym, freq, bias) =
                    decode_packed_slot::<u32, O1_LUT_LEN, O1_SCALE_BITS>(&luts.0[cid], states[k]);
                let next = freq * (states[k] >> O1_SCALE_BITS) + bias;
                if spos + 2 <= stream_len {
                    let word = u16::from_le_bytes([stream[spos], stream[spos + 1]]);
                    let (st, adv) = rans_refill_branchless(next, word);
                    states[k] = st;
                    spos += adv;
                } else {
                    states[k] = refill_checked_u16(next, stream, &mut spos)?;
                }
                let sym = if use_pm {
                    raw_sym.wrapping_add(dst[pos - reps[0]])
                } else {
                    raw_sym
                };
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem -= 1;
            }
            while rem >= 4 && spos + 8 <= stream_len {
                for k in 0..4usize {
                    let cid = usize::from(o1_map.0[usize::from(prev_b)]);
                    let (sym, freq, bias) =
                        decode_packed_slot::<u32, O1_LUT_LEN, O1_SCALE_BITS>(&luts.0[cid], states[k]);
                    let next = freq * (states[k] >> O1_SCALE_BITS) + bias;
                    let word = u16::from_le_bytes([stream[spos], stream[spos + 1]]);
                    let (st, adv) = rans_refill_branchless(next, word);
                    states[k] = st;
                    spos += adv;
                    dst[pos] = sym;
                    prev_b = sym;
                    pos += 1;
                }
                lit_idx += 4;
                rem -= 4;
            }
            while rem > 0 {
                let k = lit_idx & 3;
                let cid = usize::from(o1_map.0[usize::from(prev_b)]);
                let (sym, freq, bias) =
                    decode_packed_slot::<u32, O1_LUT_LEN, O1_SCALE_BITS>(&luts.0[cid], states[k]);
                let next = freq * (states[k] >> O1_SCALE_BITS) + bias;
                states[k] = refill_checked_u16(next, stream, &mut spos)?;
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem -= 1;
            }
        } else {
            for _ in 0..rem {
                let k = lit_idx & 3;
                let use_pm = has_pm && after_match && pos >= reps[0] && reps[0] > 0;
                after_match = false;
                let cid = if use_pm {
                    pm_cid
                } else {
                    usize::from(o1_map.0[usize::from(prev_b)])
                };
                let (r, freq, bias) =
                    decode_packed_slot::<u32, O1_LUT_LEN, O1_SCALE_BITS>(&luts.0[cid], states[k]);
                let next = freq * (states[k] >> O1_SCALE_BITS) + bias;
                states[k] = refill_checked_u16(next, stream, &mut spos)?;
                let pred = predict_literal(&dst[..pos], pos, reps[0], inp.enc_stride, inp.xform);
                let sym = if use_pm {
                    r.wrapping_add(dst[pos - reps[0]])
                } else {
                    r.wrapping_add(pred)
                };
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
            }
        }
        if match_len > 0 {
            let offset = inp.pkt_off[off_idx];
            off_idx += 1;
            copy_lz_match_slice(dst, pos, offset, match_len)?;
            pos += match_len;
            prev_b = dst[pos - 1];
            mtf_update(&mut reps, offset);
            after_match = true;
        }
    }
    if lit_idx != inp.total_lits || pos != inp.orig_len || off_idx != inp.pkt_off.len() {
        return Err(Error::CorruptLzStream);
    }
    verify_terminal_shared(&states, stream.len(), spos)
}

/// Bit width required to encode indices in `0..=max_val` (`0` when `max_val == 0`).
/// @domain max_val: 0..=255
#[inline(always)]
const fn nib_idx_bits(max_val: u32) -> u8 {
    if max_val == 0 {
        0
    } else {
        (32 - max_val.leading_zeros()) as u8
    }
}

/// Bit count of LSB-first truncated binary for `v in 0..=max_v`.
/// @domain v: 0..=255, max_v: 0..=255
#[inline(always)]
const fn bounded_u32_bits(v: u32, max_v: u32) -> usize {
    if max_v == 0 {
        return 0;
    }
    let k = nib_idx_bits(max_v);
    let thresh = (1u32 << k) - (max_v + 1);
    if v < thresh {
        (k - 1) as usize
    } else {
        k as usize
    }
}

/// Write `v in 0..=max_v` using LSB-first truncated binary.
#[inline]
fn write_bounded_u32(bw: &mut RawBitWriter<'_>, v: u32, max_v: u32) {
    if max_v == 0 {
        return;
    }
    let k = nib_idx_bits(max_v);
    let thresh = (1u32 << k) - (max_v + 1);
    if v < thresh {
        bw.write(v, k - 1);
    } else {
        let code = v + thresh;
        bw.write(code >> 1, k - 1);
        bw.write(code & 1, 1);
    }
}

/// Read `v in 0..=max_v` using LSB-first truncated binary.
#[inline]
fn read_bounded_u32(br: &mut RawBitReader<'_>, max_v: u32) -> Result<u32> {
    if max_v == 0 {
        return Ok(0);
    }
    let k = nib_idx_bits(max_v);
    let thresh = (1u32 << k) - (max_v + 1);
    let mut v = br.read(k - 1)?;
    if v >= thresh {
        v = ((v << 1) | br.read(1)?) - thresh;
    }
    if v > max_v {
        return Err(Error::CorruptProbabilityTable);
    }
    Ok(v)
}

/// Pack one 6-bit (`M = 64`) 4-bit-nibble LUT slot: `sym(4b) | bias(6b) | (freq-1)(6b)`.
/// @domain sym: 0..=15, bias: 0..=63, freq: 1..=64
#[inline(always)]
const fn pack_nib6_slot(sym: u8, bias: u8, freq: u8) -> u16 {
    ((sym as u16) & 0x0F) | (((bias as u16) & 0x3F) << 4) | ((((freq - 1) as u16) & 0x3F) << 10)
}

/// Decode one 6-bit (`M = 64`) packed 4-bit-nibble LUT entry into `(sym, freq, bias)`.
/// @domain entry: 0..=65535
#[inline(always)]
const fn decode_nib6_slot(entry: u16) -> (u8, u32, u32) {
    let sym = (entry & 0x0F) as u8;
    let bias = ((entry >> 4) & 0x3F) as u32;
    let freq = ((entry >> 10) as u32) + 1;
    (sym, freq, bias)
}

/// Fill one `64`-slot `u16` decode LUT from normalized 6-bit nibble frequencies (`sum == 64`).
fn fill_nib6_lut(freqs: &[u16; 16], lut: &mut [u16; NIB_LUT_LEN]) {
    let mut cum = 0usize;
    for (sym, &fv) in freqs.iter().enumerate() {
        let f = usize::from(fv);
        let end = (cum + f).min(NIB_LUT_LEN);
        for (bias, slot) in lut[cum..end].iter_mut().enumerate() {
            *slot = pack_nib6_slot(sym as u8, bias as u8, f as u8);
        }
        cum = end;
    }
}

/// Exact integer KL-optimal normalization over active `syms[..nnz]` using precomputed `recip`.
fn normalize_active_16_m(
    counts: &[u32; 16],
    syms: &[u8; 16],
    nnz: usize,
    m: u32,
    recip: u64,
    freqs: &mut [u16; 16],
) {
    let mut sum = 0u32;
    for &sym in syms.iter().take(nnz) {
        let s = usize::from(sym);
        let c = u64::from(counts[s]);
        let est = ((c * recip + (1u64 << 31)) >> 32) as u32;
        let f = est.max(1).min(m) as u16;
        freqs[s] = f;
        sum += u32::from(f);
    }
    while sum > m {
        let mut best_s = 16usize;
        let (mut best_c, mut best_d) = (0u64, 1u64);
        for &sym in syms.iter().take(nnz) {
            let s = usize::from(sym);
            let f = u64::from(freqs[s]);
            let c = u64::from(counts[s]);
            let d = f.wrapping_mul(2).wrapping_sub(1);
            if f > 1 && (best_s == 16 || c * best_d < best_c * d) {
                best_s = s;
                best_c = c;
                best_d = d;
            }
        }
        if best_s >= 16 {
            return;
        }
        freqs[best_s] -= 1;
        sum -= 1;
    }
    while sum < m {
        let mut best_s = 16usize;
        let (mut best_c, mut best_d) = (0u64, 1u64);
        for &sym in syms.iter().take(nnz) {
            let s = usize::from(sym);
            let f = u64::from(freqs[s]);
            let c = u64::from(counts[s]);
            let d = f * 2 + 1;
            if best_s == 16 || c * best_d > best_c * d {
                best_s = s;
                best_c = c;
                best_d = d;
            }
        }
        if best_s >= 16 {
            return;
        }
        freqs[best_s] += 1;
        sum += 1;
    }
}

/// Fill 16 nibble rANS encode descriptors from normalized 6-bit frequencies (`sum == 64`).
fn fill_nib_enc(freqs: &[u16; 16], enc: &mut [EncSym; 16]) {
    let mut cum = 0u32;
    for (dst, &fv) in enc.iter_mut().zip(freqs.iter()) {
        let f = u32::from(fv);
        *dst = EncSym::from_freq_cum(f, cum, NIB_SCALE_BITS);
        cum += f;
    }
}

/// Unpack a 16-bit nibble support mask into ascending `syms[..cnt]` and inverse map `rev`.
fn unpack_nib_mask(mask: u16, syms: &mut [u8], rev: &mut [u8]) -> usize {
    if syms.len() < 16 || rev.len() < 16 {
        return 0;
    }
    let mut cnt = 0usize;
    for s in 0..16usize {
        if (mask & (1u16 << s)) != 0 {
            syms[cnt] = s as u8;
            rev[s] = cnt as u8;
            cnt += 1;
        } else {
            rev[s] = 0;
        }
    }
    cnt
}

/// Coarsen a 7-class `o1_class7` bucket into `0..n_pcls` (`n_pcls in 1..=7`) for `pm_hi`.
/// @domain c7: 0..=6, n_pcls: 1..=7
#[inline(always)]
const fn pm_pcls_from_c7(c7: usize, n_pcls: usize) -> usize {
    match n_pcls {
        7 => c7,
        6 => {
            if c7 == 6 {
                5
            } else {
                c7
            }
        }
        5 => [0, 0, 1, 2, 2, 3, 4][c7],
        4 => [0, 0, 1, 2, 2, 3, 3][c7],
        3 => [0, 0, 1, 1, 1, 2, 2][c7],
        2 => [0, 0, 1, 1, 1, 0, 0][c7],
        _ => 0,
    }
}

#[inline(always)]
fn clog2_f32(c: u64, lut: &[f32]) -> f32 {
    if (c as usize) < lut.len() {
        lut[c as usize]
    } else {
        (c as f32) * (fast_log2_u64(c) as f32)
    }
}

/// Summarize an 8-symbol half-nibble histogram into `(total, nnz, bitmask)`.
#[inline]
fn hist8_stats(c8: &[u32; 8]) -> (u64, u32, u8) {
    let mut total = 0u64;
    let mut nnz = 0u32;
    let mut mask = 0u8;
    for s in 0..8usize {
        let c = c8[s];
        if c > 0 {
            total = total.wrapping_add(u64::from(c));
            nnz += 1;
            mask |= 1u8 << s;
        }
    }
    (total, nnz, mask)
}

/// Summarize one 16-symbol nibble histogram into `(total, nnz, bitmask)`.
#[inline]
fn hist16_stats(counts: &[u32; 16]) -> (u64, usize, u16) {
    let lo = [
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7],
    ];
    let hi = [
        counts[8], counts[9], counts[10], counts[11], counts[12], counts[13], counts[14],
        counts[15],
    ];
    let (t0, n0, m0) = hist8_stats(&lo);
    let (t1, n1, m1) = hist8_stats(&hi);
    (
        t0.wrapping_add(t1),
        (n0 + n1) as usize,
        u16::from(m0) | (u16::from(m1) << 8),
    )
}

/// Exact algebraic MDL merge gain between two L1D-hot `u32` 16-symbol nibble buckets.
#[inline(always)]
fn merged_pair_gain_16(
    ca: &[u32; 16],
    cb: &[u32; 16],
    la: &[f32; 16],
    lb: &[f32; 16],
    ma: u16,
    mb: u16,
    base_ab: f32,
    nnz_ab: usize,
    tot_ab: u64,
    hdr_lut: &[f32; 17],
    lut: &[f32; NIB_CLOG2_LEN],
) -> f32 {
    let mut ov = ma & mb;
    if ov == 0 {
        return base_ab - clog2_f32(tot_ab, lut) - hdr_lut[nnz_ab];
    }
    let shared = ov.count_ones() as usize;
    let mut delta = 0.0f32;
    let t_cost = if tot_ab < NIB_CLOG2_LEN as u64 {
        while ov != 0 {
            let s = ov.trailing_zeros() as usize;
            ov &= ov - 1;
            let ab = (ca[s] + cb[s]) as usize;
            delta += lut[ab & (NIB_CLOG2_LEN - 1)] - la[s] - lb[s];
        }
        lut[(tot_ab as usize) & (NIB_CLOG2_LEN - 1)]
    } else {
        while ov != 0 {
            let s = ov.trailing_zeros() as usize;
            ov &= ov - 1;
            let ab = u64::from(ca[s]) + u64::from(cb[s]);
            delta += clog2_f32(ab, lut) - la[s] - lb[s];
        }
        clog2_f32(tot_ab, lut)
    };
    base_ab + delta - t_cost - hdr_lut[nnz_ab - shared]
}

/// Recalibrated MDL cluster-header bit model for multi-precision nibble tables + sorted `b2c`.
#[inline]
fn nib_hdr_bits(nnz: usize, n_act: usize) -> f32 {
    if n_act <= 1 {
        return 0.0;
    }
    let idx_b = f32::from(nib_idx_bits((n_act - 1) as u32));
    let b2c_pen = 8.0f32;
    if nnz <= 1 {
        return 2.0 + idx_b + b2c_pen;
    }
    let mask_b = if nnz == 2 {
        (2.0 + 2.0 * idx_b).min(1.0 + n_act as f32)
    } else {
        3.0 + n_act as f32
    };
    let per_sym = if nnz <= 3 {
        3.6
    } else if nnz <= 6 {
        2.9
    } else {
        2.3
    };
    mask_b + (nnz - 1) as f32 * per_sym + b2c_pen
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Cluster16Scratch {
    c32: [[u32; 16]; NIB_MAX_RAW],
    clog: [[f32; 16]; NIB_MAX_RAW],
    totals: [u64; NIB_MAX_RAW],
    base_cost: [f32; NIB_MAX_RAW],
    row_best_g: [f32; NIB_MAX_RAW],
    hdr_lut: [f32; 17],
    masks: [u16; NIB_MAX_RAW],
    bkt_hits: [u16; NIB_MAX_RAW],
    row_best_q: [u8; NIB_MAX_RAW],
    nnz_arr: [u8; NIB_MAX_RAW],
    act_list: [u8; NIB_MAX_RAW],
    had_data: [u8; NIB_MAX_RAW],
    raw_id: [u8; NIB_MAX_RAW],
    cl_of: [u8; NIB_MAX_RAW],
    map: [u8; NIB_MAX_RAW],
    ord: [u8; NIB_MAX_RAW],
}

#[cold]
#[inline(never)]
fn cold_init_cluster16_vec(dst: &mut Vec<Cluster16Scratch>) {
    cold_resize(
        dst,
        1,
        Cluster16Scratch {
            c32: [[0u32; 16]; NIB_MAX_RAW],
            clog: [[0.0f32; 16]; NIB_MAX_RAW],
            totals: [0u64; NIB_MAX_RAW],
            base_cost: [0.0f32; NIB_MAX_RAW],
            row_best_g: [f32::NEG_INFINITY; NIB_MAX_RAW],
            hdr_lut: [0.0f32; 17],
            masks: [0u16; NIB_MAX_RAW],
            bkt_hits: [0u16; NIB_MAX_RAW],
            row_best_q: [0u8; NIB_MAX_RAW],
            nnz_arr: [0u8; NIB_MAX_RAW],
            act_list: [0u8; NIB_MAX_RAW],
            had_data: [0u8; NIB_MAX_RAW],
            raw_id: [0u8; NIB_MAX_RAW],
            cl_of: [0u8; NIB_MAX_RAW],
            map: [0u8; NIB_MAX_RAW],
            ord: [0u8; NIB_MAX_RAW],
        },
    );
}

#[inline]
fn argmax_hist16(c: &[u32; 16], mut bits: u16) -> usize {
    let (mut best_s, mut best_c) = (0usize, 0u32);
    while bits != 0 {
        let sym = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let v = c[sym];
        if v > best_c {
            best_c = v;
            best_s = sym;
        }
    }
    best_s
}

#[inline]
fn merge_bucket16_into(sc: &mut Cluster16Scratch, dst: usize, src: usize) {
    let mut mb = sc.masks[src];
    while mb != 0 {
        let sym = mb.trailing_zeros() as usize;
        mb &= mb - 1;
        sc.c32[dst][sym] += sc.c32[src][sym];
    }
    sc.masks[dst] |= sc.masks[src];
    sc.totals[dst] += sc.totals[src];
    sc.nnz_arr[dst] = sc.masks[dst].count_ones() as u8;
}

#[repr(C, align(16))]
struct Cluster16Cfg {
    tiny_thresh: u64,
    nb: u16,
    max_clusters: u16,
    n_act: u16,
    max_init: u16,
}

/// Greedy pairwise MDL merger over `<= NIB_MAX_RAW` 16-symbol nibble histograms.
/// Reuses arena `Cluster16Scratch` (no per-call 8.6 KiB stack zeroing) and bounds `n_init`.
fn cluster_mdl_16(
    sc: &mut Cluster16Scratch,
    counts: &mut [[u32; 16]],
    gains: &mut [f32],
    clog2: &[f32; NIB_CLOG2_LEN],
    cfg: Cluster16Cfg,
) -> (usize, [u8; NIB_MAX_RAW]) {
    let nb = usize::from(cfg.nb);
    let max_clusters = usize::from(cfg.max_clusters);
    let n_act = usize::from(cfg.n_act);
    let max_init = usize::from(cfg.max_init);
    let tiny_thresh = cfg.tiny_thresh;
    for (nz, dst) in sc.hdr_lut.iter_mut().enumerate() {
        *dst = nib_hdr_bits(nz, n_act);
    }
    let mut n_raw = 0usize;
    sc.map[..16].fill(0xFF);
    for s in 0..nb {
        let (t, nz, m) = hist16_stats(&counts[s]);
        if t == 0 {
            sc.had_data[s] = 0;
            continue;
        }
        sc.had_data[s] = 1;
        if nz == 1 {
            let sym = m.trailing_zeros() as usize;
            let owner = sc.map[sym];
            if owner != 0xFF {
                let o = usize::from(owner);
                sc.c32[o][sym] += counts[s][sym];
                sc.totals[o] += t;
                sc.raw_id[s] = owner;
                continue;
            }
            sc.map[sym] = n_raw as u8;
        }
        let id = n_raw;
        sc.c32[id] = counts[s];
        sc.totals[id] = t;
        sc.nnz_arr[id] = nz as u8;
        sc.masks[id] = m;
        sc.raw_id[s] = id as u8;
        n_raw += 1;
    }
    if n_raw == 0 {
        return (1, [0u8; NIB_MAX_RAW]);
    }

    // O(nb) argmax pre-merge for tiny buckets (`total <= tiny_thresh`) when many buckets are active.
    let mut n_init = 0usize;
    if n_raw > 16 {
        sc.map[..16].fill(0xFF);
        for r in 0..n_raw {
            if sc.totals[r] <= tiny_thresh {
                let best_s = argmax_hist16(&sc.c32[r], sc.masks[r]);
                let owner = sc.map[best_s];
                if owner != 0xFF {
                    let o = usize::from(owner);
                    merge_bucket16_into(sc, o, r);
                    sc.act_list[r] = owner;
                    continue;
                }
                sc.map[best_s] = n_init as u8;
            }
            if n_init != r {
                sc.c32[n_init] = sc.c32[r];
                sc.totals[n_init] = sc.totals[r];
                sc.masks[n_init] = sc.masks[r];
                sc.nnz_arr[n_init] = sc.nnz_arr[r];
            }
            sc.act_list[r] = n_init as u8;
            n_init += 1;
        }
        for s in 0..nb {
            if sc.had_data[s] != 0 {
                sc.raw_id[s] = sc.act_list[usize::from(sc.raw_id[s])];
            }
        }
    } else {
        n_init = n_raw;
    }

    // Bound `n_init <= max_init` by keeping top-mass buckets and folding tail into matching argmax.
    if n_init > max_init {
        for i in 0..n_init {
            sc.ord[i] = i as u8;
        }
        for i in 1..n_init {
            let key = sc.ord[i];
            let kt = sc.totals[usize::from(key)];
            let mut j = i;
            while j > 0 && sc.totals[usize::from(sc.ord[j - 1])] < kt {
                sc.ord[j] = sc.ord[j - 1];
                j -= 1;
            }
            sc.ord[j] = key;
        }
        sc.map[..16].fill(0xFF);
        for pos in 0..max_init {
            let k = usize::from(sc.ord[pos]);
            let best_s = argmax_hist16(&sc.c32[k], sc.masks[k]);
            if sc.map[best_s] == 0xFF {
                sc.map[best_s] = k as u8;
            }
            sc.cl_of[k] = k as u8;
        }
        let fallback = usize::from(sc.ord[max_init - 1]);
        for pos in max_init..n_init {
            let r = usize::from(sc.ord[pos]);
            let best_s = argmax_hist16(&sc.c32[r], sc.masks[r]);
            let o = if sc.map[best_s] != 0xFF {
                usize::from(sc.map[best_s])
            } else {
                fallback
            };
            merge_bucket16_into(sc, o, r);
            sc.cl_of[r] = o as u8;
        }
        let mut kept_n = 0usize;
        for r in 0..n_init {
            if usize::from(sc.cl_of[r]) == r {
                if kept_n != r {
                    sc.c32[kept_n] = sc.c32[r];
                    sc.totals[kept_n] = sc.totals[r];
                    sc.masks[kept_n] = sc.masks[r];
                    sc.nnz_arr[kept_n] = sc.nnz_arr[r];
                }
                sc.act_list[r] = kept_n as u8;
                kept_n += 1;
            }
        }
        for s in 0..nb {
            if sc.had_data[s] != 0 {
                let r = usize::from(sc.raw_id[s]);
                sc.raw_id[s] = sc.act_list[usize::from(sc.cl_of[r])];
            }
        }
        n_init = kept_n;
    }

    let mut n_active = n_init;
    for k in 0..n_init {
        sc.act_list[k] = k as u8;
        sc.cl_of[k] = k as u8;
        sc.base_cost[k] = clog2_f32(sc.totals[k], clog2) + sc.hdr_lut[usize::from(sc.nnz_arr[k])];
        let mut bits = sc.masks[k];
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            sc.clog[k][s] = clog2_f32(u64::from(sc.c32[k][s]), clog2);
        }
    }

    let stride = n_init.max(1);
    for a in 0..n_init {
        let row = a * stride;
        let (mut bg, mut bq) = (f32::NEG_INFINITY, 0u8);
        for b in (a + 1)..n_init {
            let g = merged_pair_gain_16(
                &sc.c32[a],
                &sc.c32[b],
                &sc.clog[a],
                &sc.clog[b],
                sc.masks[a],
                sc.masks[b],
                sc.base_cost[a] + sc.base_cost[b],
                usize::from(sc.nnz_arr[a]) + usize::from(sc.nnz_arr[b]),
                sc.totals[a] + sc.totals[b],
                &sc.hdr_lut,
                clog2,
            );
            gains[row + b] = g;
            if g >= bg {
                bg = g;
                bq = b as u8;
            }
        }
        sc.row_best_g[a] = bg;
        sc.row_best_q[a] = bq;
    }

    while n_active > 1 {
        let must_merge = n_active > max_clusters;
        let mut best_gain = if must_merge { f32::NEG_INFINITY } else { 0.0f32 };
        let mut best_ab: Option<(usize, usize)> = None;
        for i in 0..n_active {
            let a = usize::from(sc.act_list[i]);
            let g = sc.row_best_g[a];
            if g >= best_gain {
                best_gain = g;
                best_ab = Some((a, usize::from(sc.row_best_q[a])));
            }
        }
        let Some((a, b)) = best_ab else { break };
        let mut drop_idx = 0usize;
        for i in 0..n_active {
            if usize::from(sc.act_list[i]) == b {
                drop_idx = i;
                break;
            }
        }
        let mut bits = sc.masks[b];
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let prev_a = sc.c32[a][s];
            let add_b = sc.c32[b][s];
            if prev_a == 0 {
                sc.c32[a][s] = add_b;
                sc.clog[a][s] = sc.clog[b][s];
            } else {
                let v = prev_a + add_b;
                sc.c32[a][s] = v;
                sc.clog[a][s] = clog2_f32(u64::from(v), clog2);
            }
        }
        sc.masks[a] |= sc.masks[b];
        sc.totals[a] += sc.totals[b];
        let mnz = sc.masks[a].count_ones() as usize;
        sc.nnz_arr[a] = mnz as u8;
        sc.base_cost[a] = clog2_f32(sc.totals[a], clog2) + sc.hdr_lut[mnz];
        n_active -= 1;
        sc.act_list[drop_idx] = sc.act_list[n_active];
        let (a_u8, b_u8) = (a as u8, b as u8);
        for k in 0..n_init {
            if sc.cl_of[k] == b_u8 {
                sc.cl_of[k] = a_u8;
            }
        }
        let (mut a_bg, mut a_bq) = (f32::NEG_INFINITY, 0u8);
        for k in 0..n_active {
            let x = usize::from(sc.act_list[k]);
            if x == a {
                continue;
            }
            let (p, q) = if x < a { (x, a) } else { (a, x) };
            let g = merged_pair_gain_16(
                &sc.c32[p],
                &sc.c32[q],
                &sc.clog[p],
                &sc.clog[q],
                sc.masks[p],
                sc.masks[q],
                sc.base_cost[p] + sc.base_cost[q],
                usize::from(sc.nnz_arr[p]) + usize::from(sc.nnz_arr[q]),
                sc.totals[p] + sc.totals[q],
                &sc.hdr_lut,
                clog2,
            );
            gains[p * stride + q] = g;
            if p == a {
                if g >= a_bg {
                    a_bg = g;
                    a_bq = q as u8;
                }
            } else if g >= sc.row_best_g[p] {
                sc.row_best_g[p] = g;
                sc.row_best_q[p] = q as u8;
            } else if sc.row_best_q[p] == a_u8 || sc.row_best_q[p] == b_u8 {
                sc.row_best_g[p] = f32::NEG_INFINITY;
            }
        }
        sc.row_best_g[a] = a_bg;
        sc.row_best_q[a] = a_bq;
        for k in 0..n_active {
            let x = usize::from(sc.act_list[k]);
            let need = (x < a && (sc.row_best_q[x] == b_u8 || sc.row_best_g[x] == f32::NEG_INFINITY))
                || (x > a && x < b && sc.row_best_q[x] == b_u8);
            if need {
                let row = x * stride;
                let (mut bg, mut bq) = (f32::NEG_INFINITY, 0u8);
                for m in 0..n_active {
                    let y = usize::from(sc.act_list[m]);
                    if y > x {
                        let gy = gains[row + y];
                        if gy >= bg {
                            bg = gy;
                            bq = y as u8;
                        }
                    }
                }
                sc.row_best_g[x] = bg;
                sc.row_best_q[x] = bq;
            }
        }
    }

    let n_cl = n_active;
    sc.ord[..n_cl].copy_from_slice(&sc.act_list[..n_cl]);
    sc.bkt_hits[..n_init].fill(0);
    for s in 0..nb {
        if sc.had_data[s] != 0 {
            let c = sc.cl_of[usize::from(sc.raw_id[s])];
            sc.map[s] = c;
            sc.bkt_hits[usize::from(c)] += 1;
        }
    }
    // Sort surviving dense cluster IDs by bucket-hit count descending for minimal b2c codes.
    for i in 1..n_cl {
        let key = sc.ord[i];
        let kh = sc.bkt_hits[usize::from(key)];
        let mut j = i;
        while j > 0 {
            let prev = sc.ord[j - 1];
            let ph = sc.bkt_hits[usize::from(prev)];
            if ph < kh || (ph == kh && prev > key) {
                sc.ord[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        sc.ord[j] = key;
    }
    for new_c in 0..n_cl {
        let src = usize::from(sc.ord[new_c]);
        sc.act_list[src] = new_c as u8;
        counts[new_c] = sc.c32[src];
    }
    for s in 0..nb {
        if sc.had_data[s] != 0 {
            sc.map[s] = sc.act_list[usize::from(sc.map[s])];
        } else {
            sc.map[s] = 0;
        }
    }
    sc.map[nb..].fill(0);
    (n_cl.max(1), sc.map)
}

/// Write a sorted bucket-to-cluster map (`nb` entries in `0..n_cl`), competing 4 compact modes.
fn write_b2c_compact(bw: &mut RawBitWriter<'_>, b2c: &[u8], nb: usize, n_cl: usize) {
    if n_cl <= 1 {
        return;
    }
    let mut nz_cnt = 0usize;
    let mut ge2_cnt = 0usize;
    for &c in b2c.iter().take(nb) {
        if c != 0 {
            nz_cnt += 1;
            if c >= 2 {
                ge2_cnt += 1;
            }
        }
    }
    if n_cl == 2 {
        let sparse_cost = if nz_cnt > 0 {
            1 + bounded_u32_bits((nz_cnt - 1) as u32, (nb - 1) as u32)
                + nz_cnt * bounded_u32_bits((nb - 1) as u32, (nb - 1) as u32)
        } else {
            usize::MAX
        };
        if nz_cnt > 0 && sparse_cost < 1 + nb {
            bw.write(1, 1);
            write_bounded_u32(bw, (nz_cnt - 1) as u32, (nb - 1) as u32);
            for (s, &c) in b2c.iter().take(nb).enumerate() {
                if c != 0 {
                    write_bounded_u32(bw, s as u32, (nb - 1) as u32);
                }
            }
        } else {
            bw.write(0, 1);
            for &c in b2c.iter().take(nb) {
                bw.write(u32::from(c & 1), 1);
            }
        }
        return;
    }
    let (m0, m1, m2) = ((n_cl - 1) as u32, (n_cl - 2) as u32, (n_cl - 3) as u32);
    let mut flat_cost = 2usize;
    let mut t1_cost = 2 + nb;
    let mut t2_cost = 2 + nb + nz_cnt;
    let mut sp_cost = if nz_cnt > 0 {
        2 + bounded_u32_bits((nz_cnt - 1) as u32, (nb - 1) as u32)
    } else {
        usize::MAX
    };
    for (s, &c) in b2c.iter().take(nb).enumerate() {
        let cu = u32::from(c);
        flat_cost += bounded_u32_bits(cu, m0);
        if c != 0 {
            t1_cost += bounded_u32_bits(cu - 1, m1);
            if sp_cost < usize::MAX {
                sp_cost += bounded_u32_bits(s as u32, (nb - 1) as u32) + bounded_u32_bits(cu - 1, m1);
            }
            if c >= 2 {
                t2_cost += bounded_u32_bits(cu - 2, m2);
            }
        }
    }
    let _ = ge2_cnt;
    let mut best_mode = 0u32;
    let mut best_cost = flat_cost;
    if t1_cost < best_cost {
        best_cost = t1_cost;
        best_mode = 1;
    }
    if t2_cost < best_cost {
        best_cost = t2_cost;
        best_mode = 2;
    }
    if sp_cost < best_cost {
        best_mode = 3;
    }
    bw.write(best_mode, 2);
    match best_mode {
        0 => {
            for &c in b2c.iter().take(nb) {
                write_bounded_u32(bw, u32::from(c), m0);
            }
        }
        1 => {
            for &c in b2c.iter().take(nb) {
                if c == 0 {
                    bw.write(0, 1);
                } else {
                    bw.write(1, 1);
                    write_bounded_u32(bw, u32::from(c - 1), m1);
                }
            }
        }
        2 => {
            for &c in b2c.iter().take(nb) {
                if c == 0 {
                    bw.write(0, 1);
                } else if c == 1 {
                    bw.write(0b01, 2);
                } else {
                    bw.write(0b11, 2);
                    write_bounded_u32(bw, u32::from(c - 2), m2);
                }
            }
        }
        _ => {
            write_bounded_u32(bw, (nz_cnt - 1) as u32, (nb - 1) as u32);
            for (s, &c) in b2c.iter().take(nb).enumerate() {
                if c != 0 {
                    write_bounded_u32(bw, s as u32, (nb - 1) as u32);
                    write_bounded_u32(bw, u32::from(c - 1), m1);
                }
            }
        }
    }
}

/// Read a bucket-to-cluster map (`nb` entries in `0..n_cl`) written by `write_b2c_compact`.
fn read_b2c_compact(br: &mut RawBitReader<'_>, nb: usize, n_cl: usize, out: &mut [u8]) -> Result<()> {
    if n_cl <= 1 {
        out[..nb].fill(0);
        return Ok(());
    }
    if n_cl == 2 {
        if br.read(1)? == 0 {
            for slot in out.iter_mut().take(nb) {
                *slot = br.read(1)? as u8;
            }
        } else {
            out[..nb].fill(0);
            let nz_cnt = (read_bounded_u32(br, (nb - 1) as u32)? as usize) + 1;
            for _ in 0..nz_cnt {
                let s = read_bounded_u32(br, (nb - 1) as u32)? as usize;
                out[s] = 1;
            }
        }
        return Ok(());
    }
    let (m0, m1, m2) = ((n_cl - 1) as u32, (n_cl - 2) as u32, (n_cl - 3) as u32);
    let mode = br.read(2)?;
    match mode {
        0 => {
            for slot in out.iter_mut().take(nb) {
                *slot = read_bounded_u32(br, m0)? as u8;
            }
        }
        1 => {
            for slot in out.iter_mut().take(nb) {
                if br.read(1)? == 0 {
                    *slot = 0;
                } else {
                    *slot = (read_bounded_u32(br, m1)? + 1) as u8;
                }
            }
        }
        2 => {
            for slot in out.iter_mut().take(nb) {
                if br.read(1)? == 0 {
                    *slot = 0;
                } else if br.read(1)? == 0 {
                    *slot = 1;
                } else {
                    *slot = (read_bounded_u32(br, m2)? + 2) as u8;
                }
            }
        }
        _ => {
            out[..nb].fill(0);
            let nz_cnt = (read_bounded_u32(br, (nb - 1) as u32)? as usize) + 1;
            for _ in 0..nz_cnt {
                let s = read_bounded_u32(br, (nb - 1) as u32)? as usize;
                let c = (read_bounded_u32(br, m1)? + 1) as u8;
                out[s] = c;
            }
        }
    }
    Ok(())
}

/// Division-free adaptive Rice order `k` matching `max_v / (left + 1)` thresholds bit-exact.
/// @domain max_v: 0..=64, left: 0..=15
#[inline(always)]
const fn rice_k_for_mean(max_v: u32, left: u32) -> u8 {
    let lp1 = left + 1;
    if max_v < 3 * lp1 {
        0
    } else if max_v < 6 * lp1 {
        1
    } else if max_v < 12 * lp1 {
        2
    } else if max_v < 24 * lp1 {
        3
    } else {
        4
    }
}

/// Bit count for encoding normalized frequency `f >= 1` via adaptive 2-tier Rice + truncated binary.
/// @domain f: 1..=64, max_v: 0..=64, left: 0..=15
#[inline]
const fn rice_freq_bits(f: u16, max_v: u32, left: u32) -> usize {
    if max_v == 0 {
        return 0;
    }
    let v = (f as u32) - 1;
    let k = rice_k_for_mean(max_v, left);
    let step = 1u32 << k;
    if max_v < (step << 1) {
        return bounded_u32_bits(v, max_v);
    }
    if v < step {
        1 + (k as usize)
    } else if v < (step << 1) {
        2 + (k as usize)
    } else {
        2 + bounded_u32_bits(v - (step << 1), max_v - (step << 1))
    }
}

#[inline]
fn write_nib_rice_freq(bw: &mut RawBitWriter<'_>, f: u16, max_v: u32, left: u32) {
    if max_v == 0 {
        return;
    }
    let v = u32::from(f) - 1;
    let k = rice_k_for_mean(max_v, left);
    let step = 1u32 << k;
    if max_v < (step << 1) {
        write_bounded_u32(bw, v, max_v);
        return;
    }
    if v < step {
        bw.write(0, 1);
        if k > 0 {
            bw.write(v, k);
        }
    } else if v < (step << 1) {
        bw.write(0b01, 2);
        if k > 0 {
            bw.write(v - step, k);
        }
    } else {
        bw.write(0b11, 2);
        write_bounded_u32(bw, v - (step << 1), max_v - (step << 1));
    }
}

#[inline]
fn read_nib_rice_freq(br: &mut RawBitReader<'_>, max_v: u32, left: u32) -> Result<u16> {
    if max_v == 0 {
        return Ok(1);
    }
    let k = rice_k_for_mean(max_v, left);
    let step = 1u32 << k;
    let v = if max_v < (step << 1) {
        read_bounded_u32(br, max_v)?
    } else if br.read(1)? == 0 {
        if k > 0 { br.read(k)? } else { 0 }
    } else if br.read(1)? == 0 {
        step + if k > 0 { br.read(k)? } else { 0 }
    } else {
        (step << 1) + read_bounded_u32(br, max_v - (step << 1))?
    };
    if v > max_v {
        return Err(Error::CorruptProbabilityTable);
    }
    Ok((v as u16) + 1)
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct NibTable([u8; 32]); // [0..16] = freqs_m (0..=64), [16] = mode (0=unif, 1=M16, 2=M32, 3=M64)

impl NibTable {
    const fn zero() -> Self {
        let mut raw = [0u8; 32];
        raw[16] = 3;
        Self(raw)
    }

    #[inline]
    fn from_freqs(freqs: &[u16; 16], mode: u8) -> Self {
        let mut raw = [0u8; 32];
        for (dst, &fv) in raw[..16].iter_mut().zip(freqs.iter()) {
            *dst = fv as u8;
        }
        raw[16] = mode;
        Self(raw)
    }

    #[inline(always)]
    fn freq(&self, sym: usize) -> u16 {
        u16::from(self.0[sym])
    }

    #[inline(always)]
    fn mode(&self) -> u8 {
        self.0[16]
    }

    #[inline]
    fn target_m(self) -> u32 {
        match self.0[16] {
            0 => 0,
            1 => 16,
            2 => 32,
            _ => NIB_SCALE_TOTAL,
        }
    }
}

#[inline]
fn eval_freqs64_bits(
    counts: &[u32; 16],
    freqs64: &[u16; 16],
    syms: &[u8],
    nnz: usize,
    log2_64: &[f32; 65],
) -> f32 {
    let mut bits = 0.0f32;
    for &sym in syms.iter().take(nnz) {
        let s = usize::from(sym);
        bits += (counts[s] as f32) * log2_64[usize::from(freqs64[s])];
    }
    bits
}

fn fill_uniform_nib6(syms: &[u8], nnz: usize) -> [u16; 16] {
    let mut freqs = [0u16; 16];
    let base = (NIB_SCALE_TOTAL as usize / nnz) as u16;
    let mut rem = NIB_SCALE_TOTAL as usize % nnz;
    for &sym in syms.iter().take(nnz) {
        freqs[usize::from(sym)] = base + u16::from(rem > 0);
        rem = rem.saturating_sub(1);
    }
    freqs
}

fn nib_table_freq_bits(freqs_m: &[u16; 16], mode: u8, syms: &[u8], nnz: usize, is_2sym: bool) -> usize {
    if is_2sym {
        return if mode == 0 {
            1
        } else {
            1 + bounded_u32_bits(u32::from(freqs_m[usize::from(syms[0])]) - 1, NIB_SCALE_TOTAL - 2)
        };
    }
    let m = match mode {
        0 => return 2,
        1 => 16u32,
        2 => 32u32,
        _ => NIB_SCALE_TOTAL,
    };
    let mut bits = 2usize;
    let (mut sum, mut left) = (0u32, (nnz - 1) as u32);
    for &sym in syms.iter().take(nnz - 1) {
        let f = freqs_m[usize::from(sym)];
        let max_v = m - sum - left - 1;
        bits += rice_freq_bits(f, max_v, left);
        sum += u32::from(f);
        left -= 1;
    }
    bits
}

/// Choose the rate-distortion-optimal precision (`uniform`, `M16`, `M32`, or `M64`) for one cluster.
fn choose_nib_table(
    counts: &[u32; 16],
    act: &[u8],
    n_act: usize,
    log2_64: &[f32; 65],
    enc_out: &mut [EncSym; 16],
) -> NibTable {
    let mut syms = [0u8; 16];
    let mut nnz = 0usize;
    let mut total = 0u64;
    for &sym in act.iter().take(n_act) {
        let c = counts[usize::from(sym)];
        if c > 0 {
            syms[nnz] = sym;
            nnz += 1;
            total += u64::from(c);
        }
    }
    if nnz <= 1 {
        let mut f64 = [0u16; 16];
        let s0 = if nnz == 1 { syms[0] } else { act[0] };
        f64[usize::from(s0)] = NIB_SCALE_TOTAL as u16;
        fill_nib_enc(&f64, enc_out);
        return NibTable::from_freqs(&f64, 3);
    }
    let idx_b = usize::from(nib_idx_bits((n_act - 1) as u32));
    let is_2sym = nnz == 2 && (2 + 2 * idx_b) < (1 + n_act);

    let fu = fill_uniform_nib6(&syms, nnz);
    let mut best_tbl = NibTable::from_freqs(&fu, 0);
    let mut best_f64 = fu;
    let mut best_cost = nib_table_freq_bits(&fu, 0, &syms, nnz, is_2sym) as f32
        + eval_freqs64_bits(counts, &fu, &syms, nnz, log2_64);

    let inv64 = ((u64::from(NIB_SCALE_TOTAL) << 32) + (total >> 1)) / total;
    if is_2sym {
        let s0 = usize::from(syms[0]);
        let s1 = usize::from(syms[1]);
        let c0 = u64::from(counts[s0]);
        let f0 = (((c0 * inv64 + (1u64 << 31)) >> 32) as u32)
            .max(1)
            .min(NIB_SCALE_TOTAL - 1) as u16;
        let mut fm = [0u16; 16];
        fm[s0] = f0;
        fm[s1] = (NIB_SCALE_TOTAL as u16) - f0;
        let cost = nib_table_freq_bits(&fm, 3, &syms, nnz, true) as f32
            + eval_freqs64_bits(counts, &fm, &syms, nnz, log2_64);
        if cost < best_cost {
            best_tbl = NibTable::from_freqs(&fm, 3);
            best_f64 = fm;
        }
        fill_nib_enc(&best_f64, enc_out);
        return best_tbl;
    }

    for &(mode, m, sh) in &[(1u8, 16u32, 2u8), (2u8, 32u32, 1u8), (3u8, NIB_SCALE_TOTAL, 0u8)] {
        if (mode == 1 && total > 200) || (mode == 3 && total < 24) {
            continue;
        }
        let mut fm = [0u16; 16];
        normalize_active_16_m(counts, &syms, nnz, m, inv64 >> sh, &mut fm);
        let mut f64 = [0u16; 16];
        for &sym in syms.iter().take(nnz) {
            let s = usize::from(sym);
            f64[s] = fm[s] << sh;
        }
        let cost = nib_table_freq_bits(&fm, mode, &syms, nnz, false) as f32
            + eval_freqs64_bits(counts, &f64, &syms, nnz, log2_64);
        if cost < best_cost {
            best_cost = cost;
            best_tbl = NibTable::from_freqs(&fm, mode);
            best_f64 = f64;
        }
    }
    fill_nib_enc(&best_f64, enc_out);
    best_tbl
}

fn write_nib6_table(bw: &mut RawBitWriter<'_>, tbl: &NibTable, act: &[u8], n_act: usize) {
    if n_act <= 1 {
        return;
    }
    let idx_bits = usize::from(nib_idx_bits((n_act - 1) as u32));
    let mut syms = [0u8; 16];
    let mut idx_list = [0u32; 16];
    let mut nnz = 0usize;
    for (ai, &sym) in act.iter().take(n_act).enumerate() {
        if tbl.freq(usize::from(sym)) > 0 {
            syms[nnz] = sym;
            idx_list[nnz] = ai as u32;
            nnz += 1;
        }
    }
    if nnz <= 1 {
        bw.write(0, 2);
        write_bounded_u32(bw, idx_list[0], (n_act - 1) as u32);
        return;
    }
    if nnz == 2 && (2 + 2 * idx_bits) < (1 + n_act) {
        bw.write(0b10, 2);
        write_bounded_u32(bw, idx_list[0], (n_act - 1) as u32);
        write_bounded_u32(bw, idx_list[1] - idx_list[0] - 1, (n_act as u32) - idx_list[0] - 2);
        if tbl.mode() == 0 {
            bw.write(0, 1);
        } else {
            bw.write(1, 1);
            let f0 = tbl.freq(usize::from(syms[0]));
            write_bounded_u32(bw, u32::from(f0) - 1, NIB_SCALE_TOTAL - 2);
        }
        return;
    }
    bw.write(1, 1);
    for &sym in act.iter().take(n_act) {
        bw.write(u32::from(tbl.freq(usize::from(sym)) > 0), 1);
    }
    bw.write(u32::from(tbl.mode()), 2);
    let m = tbl.target_m();
    if m == 0 {
        return;
    }
    let (mut sum, mut left) = (0u32, (nnz - 1) as u32);
    for &sym in syms.iter().take(nnz - 1) {
        let f = tbl.freq(usize::from(sym));
        let max_v = m - sum - left - 1;
        write_nib_rice_freq(bw, f, max_v, left);
        sum += u32::from(f);
        left -= 1;
    }
}

fn read_nib6_table(br: &mut RawBitReader<'_>, act: &[u8], n_act: usize) -> Result<[u16; 16]> {
    let mut freqs = [0u16; 16];
    if n_act == 1 {
        freqs[usize::from(act[0])] = NIB_SCALE_TOTAL as u16;
        return Ok(freqs);
    }
    let mut syms = [0u8; 16];
    let count = if br.read(1)? == 0 {
        if br.read(1)? == 0 {
            let i0 = read_bounded_u32(br, (n_act - 1) as u32)? as usize;
            freqs[usize::from(act[i0])] = NIB_SCALE_TOTAL as u16;
            return Ok(freqs);
        }
        let i0 = read_bounded_u32(br, (n_act - 1) as u32)? as usize;
        if i0 + 1 >= n_act {
            return Err(Error::CorruptProbabilityTable);
        }
        let gap = read_bounded_u32(br, (n_act - i0 - 2) as u32)? as usize;
        let i1 = i0 + 1 + gap;
        if br.read(1)? == 0 {
            freqs[usize::from(act[i0])] = (NIB_SCALE_TOTAL / 2) as u16;
            freqs[usize::from(act[i1])] = (NIB_SCALE_TOTAL / 2) as u16;
        } else {
            let f0 = (read_bounded_u32(br, NIB_SCALE_TOTAL - 2)? as u16) + 1;
            freqs[usize::from(act[i0])] = f0;
            freqs[usize::from(act[i1])] = (NIB_SCALE_TOTAL as u16) - f0;
        }
        return Ok(freqs);
    } else {
        let mut cnt = 0usize;
        for &sym in act.iter().take(n_act) {
            if br.read(1)? != 0 {
                syms[cnt] = sym;
                cnt += 1;
            }
        }
        cnt
    };
    if count == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    if count == 1 {
        freqs[usize::from(syms[0])] = NIB_SCALE_TOTAL as u16;
        return Ok(freqs);
    }
    let mode = br.read(2)? as u8;
    if mode == 0 {
        let base = (NIB_SCALE_TOTAL as usize / count) as u16;
        let mut rem = NIB_SCALE_TOTAL as usize % count;
        for &sym in syms.iter().take(count) {
            freqs[usize::from(sym)] = base + u16::from(rem > 0);
            rem = rem.saturating_sub(1);
        }
        return Ok(freqs);
    }
    let (m, sh) = match mode {
        1 => (16u32, 2u8),
        2 => (32u32, 1u8),
        _ => (NIB_SCALE_TOTAL, 0u8),
    };
    let mut sum = 0u32;
    for (idx, &sym) in syms[..count - 1].iter().enumerate() {
        let left = (count - 1 - idx) as u32;
        let rem = m
            .checked_sub(sum)
            .and_then(|r| r.checked_sub(left))
            .ok_or(Error::CorruptProbabilityTable)?;
        if rem == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let f = read_nib_rice_freq(br, rem - 1, left)?;
        freqs[usize::from(sym)] = f << sh;
        sum += u32::from(f);
    }
    let last = m.checked_sub(sum).ok_or(Error::CorruptProbabilityTable)?;
    if last == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    freqs[usize::from(syms[count - 1])] = (last as u16) << sh;
    Ok(freqs)
}

#[repr(C, align(64))]
#[derive(Default)]
struct NibSymMaps {
    hi_syms: [u8; 16],
    hi_rev: [u8; 16],
    pm_mhi_syms: [u8; 16],
    pm_mhi_rev: [u8; 16],
    pm_rhi_syms: [u8; 16],
    pm_rhi_rev: [u8; 16],
    lo_syms: [u8; 16],
    lo_rev: [u8; 16],
}

#[repr(C, align(64))]
struct NibPrevInfo([u16; 256]);

#[repr(C, align(64))]
struct NibLoMap([u8; 1024]);

#[repr(C, align(64))]
struct NibEncScratch {
    prev_freq: [u32; 256],
    prev_info: NibPrevInfo,
    hi_totals: [u32; 16],
    lo_base: [usize; 16],
    pcls_map: [usize; 7],
    lo_masks: [u16; 16],
    raw_prev: [u8; 256],
    lo_map: NibLoMap,
    pm_lut: [u8; 128],
    top_bytes: [u8; NIB_MAX_TOP],
    cands: [u8; 256],
    syms: NibSymMaps,
    order: [u8; 16],
    n_lo_per_hi: [u8; 16],
    lo_b2c_all: [[u8; NIB_MAX_RAW]; 16],
}

#[repr(C, align(64))]
struct NibDecScratch {
    lo_map: NibLoMap,
    prev_info: NibPrevInfo,
    pm_lut: [u8; 128],
    hi_b2c: [u8; NIB_MAX_RAW],
    pm_b2c: [u8; NIB_MAX_RAW],
    lo_b2c: [u8; NIB_MAX_RAW],
    top_bytes: [u8; NIB_MAX_TOP],
    syms: NibSymMaps,
}

/// Write `top_bytes[..n_top]` (sorted ascending) using raw or `[min_b, max_b, bitmap]` mode.
fn write_top_bytes_compact(out: &mut Vec<u8>, top_bytes: &[u8], n_top: usize) {
    if n_top == 0 {
        out.push(0);
        return;
    }
    let (min_b, max_b) = (top_bytes[0], top_bytes[n_top - 1]);
    let bmp_len = (usize::from(max_b - min_b) >> 3) + 1;
    if 1 + n_top <= 3 + bmp_len {
        out.push(n_top as u8);
        out.extend_from_slice(&top_bytes[..n_top]);
    } else {
        out.push(0x80);
        out.push(min_b);
        out.push(max_b);
        let start = out.len();
        out.resize(start + bmp_len, 0u8);
        for &b in &top_bytes[..n_top] {
            let d = usize::from(b - min_b);
            out[start + (d >> 3)] |= 1u8 << (d & 7);
        }
    }
}

/// Read `top_bytes` written by `write_top_bytes_compact` into `dst`, returning `n_top`.
fn read_top_bytes_compact(reader: &mut Reader<'_>, dst: &mut [u8; NIB_MAX_TOP]) -> Result<usize> {
    let tag = reader.read_u8()?;
    if (tag & 0x80) == 0 {
        let n_top = usize::from(tag);
        if n_top > NIB_MAX_TOP {
            return Err(Error::CorruptProbabilityTable);
        }
        let raw = reader.read_bytes(n_top)?;
        dst[..n_top].copy_from_slice(raw);
        return Ok(n_top);
    }
    if tag != 0x80 {
        return Err(Error::CorruptProbabilityTable);
    }
    let (min_b, max_b) = (reader.read_u8()?, reader.read_u8()?);
    if min_b > max_b {
        return Err(Error::CorruptProbabilityTable);
    }
    let span = usize::from(max_b - min_b) + 1;
    let bmp_len = (span + 7) >> 3;
    let bmp = reader.read_bytes(bmp_len)?;
    let rem_bits = span & 7;
    if rem_bits != 0 && (bmp[bmp_len - 1] >> rem_bits) != 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    let mut n_top = 0usize;
    for d in 0..span {
        if (bmp[d >> 3] & (1u8 << (d & 7))) != 0 {
            if n_top >= NIB_MAX_TOP {
                return Err(Error::CorruptProbabilityTable);
            }
            dst[n_top] = min_b + (d as u8);
            n_top += 1;
        }
    }
    if n_top == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    Ok(n_top)
}

/// Branchless rANS encode step for one literal when `has_pm == false`.
#[inline(always)]
fn nib_enc_one_raw(
    prev: usize,
    b: u8,
    sc: &NibEncScratch,
    encs: &[[EncSym; 16]],
    s_hi: &mut u32,
    s_lo: &mut u32,
    stage: &mut [u16; MAX_STAGE_WORDS],
    lp: &mut usize,
) {
    let pi = sc.prev_info.0[prev];
    let hi = usize::from(b >> 4);
    let lo = usize::from(b & 0x0F);
    let l_cid = usize::from(sc.lo_map.0[usize::from(pi >> 6) | hi]);
    let h_cid = usize::from(pi & 0x3F);
    *s_lo = rans_enc_step_scalar(*s_lo, &encs[l_cid][lo], NIB_SCALE_BITS, stage, lp);
    *s_hi = rans_enc_step_scalar(*s_hi, &encs[h_cid][hi], NIB_SCALE_BITS, stage, lp);
}

/// Branchless rANS encode step for one literal when `has_pm == true` (`cmov` on `pm`).
#[inline(always)]
fn nib_enc_one_pm(
    prev: usize,
    b: u8,
    mb: u8,
    pm: bool,
    sc: &NibEncScratch,
    encs: &[[EncSym; 16]],
    s_hi: &mut u32,
    s_lo: &mut u32,
    stage: &mut [u16; MAX_STAGE_WORDS],
    lp: &mut usize,
) {
    let pi = sc.prev_info.0[prev];
    let hi = usize::from(b >> 4);
    let lo = usize::from(b & 0x0F);
    let l_cid = usize::from(sc.lo_map.0[usize::from(pi >> 6) | hi]);
    let pc = usize::from(PCLS7_LUT[prev]);
    let pm_cid = usize::from(sc.pm_lut[(usize::from(mb >> 4) << 3) | pc]);
    let pm_sym = usize::from((b ^ mb) >> 4);
    let h_cid = if pm { pm_cid } else { usize::from(pi & 0x3F) };
    let h_sym = if pm { pm_sym } else { hi };
    *s_lo = rans_enc_step_scalar(*s_lo, &encs[l_cid][lo], NIB_SCALE_BITS, stage, lp);
    *s_hi = rans_enc_step_scalar(*s_hi, &encs[h_cid][h_sym], NIB_SCALE_BITS, stage, lp);
}

/// Static V3 per-`hi` + Stage-1 `pm_hi` 2-stage nibble 4-way rANS encoder (`16 KiB` L1D/2 LUT).
fn encode_o1_nib4_into(
    lits: &[u8],
    prevs: &[u8],
    match_bytes: &[u8],
    is_pm: &[bool],
    o1: &mut O1RansArena,
    rans_words: &mut Vec<u16>,
    out: &mut Vec<u8>,
) -> Result<bool> {
    let n = lits.len();
    let mut sc = NibEncScratch {
        prev_freq: [0u32; 256],
        prev_info: NibPrevInfo([0u16; 256]),
        hi_totals: [0u32; 16],
        lo_base: [0usize; 16],
        pcls_map: [0usize; 7],
        lo_masks: [0u16; 16],
        raw_prev: [0u8; 256],
        lo_map: NibLoMap([0u8; 1024]),
        pm_lut: [0u8; 128],
        top_bytes: [0u8; NIB_MAX_TOP],
        cands: [0u8; 256],
        syms: NibSymMaps::default(),
        order: [0u8; 16],
        n_lo_per_hi: [1u8; 16],
        lo_b2c_all: [[0u8; NIB_MAX_RAW]; 16],
    };
    let (mut g_hi_mask, mut pm_mhi_mask, mut pm_rhi_mask, mut n_pm_lits) = (0u16, 0u16, 0u16, 0usize);
    for i in 0..n {
        sc.prev_freq[usize::from(prevs[i])] += 1;
        let b = lits[i];
        let hi = usize::from(b >> 4);
        g_hi_mask |= 1u16 << hi;
        sc.lo_masks[hi] |= 1u16 << (b & 0x0F);
        sc.hi_totals[hi] += 1;
        if is_pm[i] {
            n_pm_lits += 1;
            let mb = match_bytes[i];
            pm_mhi_mask |= 1u16 << (mb >> 4);
            pm_rhi_mask |= 1u16 << ((b ^ mb) >> 4);
        }
    }
    let n_act_hi = unpack_nib_mask(g_hi_mask, &mut sc.syms.hi_syms, &mut sc.syms.hi_rev);
    if n_act_hi == 0 {
        return Ok(false);
    }
    let n_mhi = unpack_nib_mask(pm_mhi_mask, &mut sc.syms.pm_mhi_syms, &mut sc.syms.pm_mhi_rev);
    let n_act_rhi = unpack_nib_mask(
        pm_rhi_mask,
        &mut sc.syms.pm_rhi_syms,
        &mut sc.syms.pm_rhi_rev,
    );
    let has_pm = n_pm_lits >= 32 && n_mhi > 0 && n_act_rhi > 0 && n_pm_lits < n;

    // Collect candidate top previous bytes (`freq >= 12`), select top `NIB_MAX_TOP`, sort ascending.
    let mut n_cand = 0usize;
    for b in 0..256usize {
        if sc.prev_freq[b] >= 12 {
            sc.cands[n_cand] = b as u8;
            n_cand += 1;
        }
    }
    let n_top = n_cand.min(NIB_MAX_TOP);
    for i in 0..n_top {
        let mut best_j = i;
        let mut best_f = sc.prev_freq[usize::from(sc.cands[i])];
        for j in (i + 1)..n_cand {
            let f = sc.prev_freq[usize::from(sc.cands[j])];
            if f > best_f {
                best_f = f;
                best_j = j;
            }
        }
        sc.cands.swap(i, best_j);
        sc.top_bytes[i] = sc.cands[i];
    }
    for i in 1..n_top {
        let key = sc.top_bytes[i];
        let mut j = i;
        while j > 0 && sc.top_bytes[j - 1] > key {
            sc.top_bytes[j] = sc.top_bytes[j - 1];
            j -= 1;
        }
        sc.top_bytes[j] = key;
    }

    for b in 0..256usize {
        sc.raw_prev[b] = (n_top + usize::from(PCLS7_LUT[b])) as u8;
    }
    for i in 0..n_top {
        sc.raw_prev[usize::from(sc.top_bytes[i])] = i as u8;
    }
    let nb = n_top + NIB_FB;
    let n_pcls = if has_pm {
        (NIB_MAX_RAW / n_mhi).min(7).max(1)
    } else {
        1
    };
    let pm_nb = if has_pm { n_mhi * n_pcls } else { 0 };
    for hi_i in 0..n_act_hi {
        sc.lo_base[usize::from(sc.syms.hi_syms[hi_i])] = (1 + hi_i) * nb;
    }
    let pm_base = (1 + n_act_hi) * nb;
    let total_rows = pm_base + pm_nb;

    o1.ensure_nib_enc();
    let cnts = &mut o1.nib_cnt32[..total_rows];
    cnts.fill([0u32; 16]);
    if has_pm {
        for (c7, dst) in sc.pcls_map.iter_mut().enumerate() {
            *dst = pm_pcls_from_c7(c7, n_pcls);
        }
        for i in 0..n {
            let prev = usize::from(prevs[i]);
            let pid = usize::from(sc.raw_prev[prev]);
            let b = lits[i];
            let hi = usize::from(b >> 4);
            let lo = usize::from(b & 0x0F);
            cnts[sc.lo_base[hi] + pid][lo] += 1;
            if is_pm[i] {
                let mb = match_bytes[i];
                let mhi = usize::from(mb >> 4);
                let rhi = usize::from((b ^ mb) >> 4);
                let pc = sc.pcls_map[usize::from(PCLS7_LUT[prev])];
                let ppid = usize::from(sc.syms.pm_mhi_rev[mhi]) * n_pcls + pc;
                cnts[pm_base + ppid][rhi] += 1;
            } else {
                cnts[pid][hi] += 1;
            }
        }
    } else {
        for i in 0..n {
            let pid = usize::from(sc.raw_prev[usize::from(prevs[i])]);
            let b = lits[i];
            let hi = usize::from(b >> 4);
            let lo = usize::from(b & 0x0F);
            cnts[sc.lo_base[hi] + pid][lo] += 1;
            cnts[pid][hi] += 1;
        }
    }

    let Some(cl_sc) = o1.nib_cl_sc.first_mut() else {
        return Ok(false);
    };
    let (n_hi, hi_b2c) = cluster_mdl_16(
        cl_sc,
        &mut o1.nib_cnt32[..nb],
        &mut o1.nib_gains,
        &o1.nib_clog2,
        Cluster16Cfg {
            tiny_thresh: 8,
            nb: nb as u16,
            max_clusters: NIB_MAX_HI_CL as u16,
            n_act: n_act_hi as u16,
            max_init: NIB_MAX_RAW as u16,
        },
    );
    let mut all_tbls = [NibTable::zero(); NIB_MAX_CLUSTERS];
    for c in 0..n_hi {
        all_tbls[c] = choose_nib_table(
            &o1.nib_cnt32[c],
            &sc.syms.hi_syms,
            n_act_hi,
            &o1.nib_log2_64,
            &mut o1.nib_enc[c],
        );
    }

    let (n_pm, pm_b2c) = if has_pm {
        let max_pm = (NIB_MAX_CLUSTERS - n_hi)
            .saturating_sub(n_act_hi)
            .min(NIB_MAX_PM_CL)
            .max(1);
        if n_act_rhi <= 1 {
            let mut single_cnt = [0u32; 16];
            single_cnt[usize::from(sc.syms.pm_rhi_syms[0])] = 1;
            all_tbls[n_hi] = choose_nib_table(
                &single_cnt,
                &sc.syms.pm_rhi_syms,
                1,
                &o1.nib_log2_64,
                &mut o1.nib_enc[n_hi],
            );
            (1usize, [0u8; NIB_MAX_RAW])
        } else {
            let (nc, b2c) = cluster_mdl_16(
                cl_sc,
                &mut o1.nib_cnt32[pm_base..pm_base + pm_nb],
                &mut o1.nib_gains,
                &o1.nib_clog2,
                Cluster16Cfg {
                    tiny_thresh: 8,
                    nb: pm_nb as u16,
                    max_clusters: max_pm as u16,
                    n_act: n_act_rhi as u16,
                    max_init: NIB_MAX_RAW as u16,
                },
            );
            for c in 0..nc {
                all_tbls[n_hi + c] = choose_nib_table(
                    &o1.nib_cnt32[pm_base + c],
                    &sc.syms.pm_rhi_syms,
                    n_act_rhi,
                    &o1.nib_log2_64,
                    &mut o1.nib_enc[n_hi + c],
                );
            }
            (nc, b2c)
        }
    } else {
        (0usize, [0u8; NIB_MAX_RAW])
    };

    if has_pm {
        sc.pm_lut.fill(n_hi as u8);
        for mhi_i in 0..n_mhi {
            let mhi = usize::from(sc.syms.pm_mhi_syms[mhi_i]);
            for c7 in 0..7usize {
                let pc = pm_pcls_from_c7(c7, n_pcls);
                let cid = n_hi + usize::from(pm_b2c[mhi_i * n_pcls + pc]);
                sc.pm_lut[(mhi << 3) | c7] = cid as u8;
            }
        }
    }

    for hi_i in 0..n_act_hi {
        sc.order[hi_i] = hi_i as u8;
    }
    for i in 1..n_act_hi {
        let key = sc.order[i];
        let kt = sc.hi_totals[usize::from(sc.syms.hi_syms[usize::from(key)])];
        let mut j = i;
        while j > 0
            && sc.hi_totals[usize::from(sc.syms.hi_syms[usize::from(sc.order[j - 1])])] < kt
        {
            sc.order[j] = sc.order[j - 1];
            j -= 1;
        }
        sc.order[j] = key;
    }

    let mut rem_lo = NIB_MAX_CLUSTERS - n_hi - n_pm;
    for (ord_idx, &hi_u8) in sc.order.iter().take(n_act_hi).enumerate() {
        let hi_i = usize::from(hi_u8);
        let hi = usize::from(sc.syms.hi_syms[hi_i]);
        let rem_his = n_act_hi - 1 - ord_idx;
        let cap = rem_lo.saturating_sub(rem_his).min(32).max(1);
        let n_act_lo = unpack_nib_mask(sc.lo_masks[hi], &mut sc.syms.lo_syms, &mut sc.syms.lo_rev);
        if n_act_lo <= 1 {
            sc.n_lo_per_hi[hi_i] = 1;
        } else if sc.hi_totals[hi] <= 24 || cap == 1 {
            let base = sc.lo_base[hi];
            for pid in 1..nb {
                for s in 0..16usize {
                    o1.nib_cnt32[base][s] += o1.nib_cnt32[base + pid][s];
                }
            }
            sc.n_lo_per_hi[hi_i] = 1;
            sc.lo_b2c_all[hi_i] = [0u8; NIB_MAX_RAW];
        } else {
            let base = sc.lo_base[hi];
            let (n_cl, b2c) = cluster_mdl_16(
                cl_sc,
                &mut o1.nib_cnt32[base..base + nb],
                &mut o1.nib_gains,
                &o1.nib_clog2,
                Cluster16Cfg {
                    tiny_thresh: 12,
                    nb: nb as u16,
                    max_clusters: cap as u16,
                    n_act: n_act_lo as u16,
                    max_init: 24,
                },
            );
            sc.n_lo_per_hi[hi_i] = n_cl as u8;
            sc.lo_b2c_all[hi_i] = b2c;
        }
        rem_lo -= usize::from(sc.n_lo_per_hi[hi_i]);
    }

    for b in 0..256usize {
        let pid = u16::from(sc.raw_prev[b]);
        let hc = u16::from(hi_b2c[usize::from(pid)]);
        sc.prev_info.0[b] = hc | (pid << 10);
    }
    let mut lo_slot = n_hi + n_pm;
    for hi_i in 0..n_act_hi {
        let hi = usize::from(sc.syms.hi_syms[hi_i]);
        let n_act_lo = unpack_nib_mask(sc.lo_masks[hi], &mut sc.syms.lo_syms, &mut sc.syms.lo_rev);
        let n_cl = usize::from(sc.n_lo_per_hi[hi_i]);
        if n_act_lo <= 1 {
            let mut single_cnt = [0u32; 16];
            single_cnt[usize::from(sc.syms.lo_syms[0])] = 1;
            all_tbls[lo_slot] = choose_nib_table(
                &single_cnt,
                &sc.syms.lo_syms,
                1,
                &o1.nib_log2_64,
                &mut o1.nib_enc[lo_slot],
            );
        } else {
            let base = sc.lo_base[hi];
            for c in 0..n_cl {
                all_tbls[lo_slot + c] = choose_nib_table(
                    &o1.nib_cnt32[base + c],
                    &sc.syms.lo_syms,
                    n_act_lo,
                    &o1.nib_log2_64,
                    &mut o1.nib_enc[lo_slot + c],
                );
            }
        }
        for pid in 0..nb {
            sc.lo_map.0[(pid << 4) | hi] = (lo_slot + usize::from(sc.lo_b2c_all[hi_i][pid])) as u8;
        }
        lo_slot += n_cl;
    }

    out.clear();
    cold_reserve(out, n + 256);
    let pm_flag = if has_pm { FLAG_NIB_PM } else { 0 };
    out.push(FLAG_NIB_2STAGE | pm_flag | ((n_hi - 1) as u8));
    write_top_bytes_compact(out, &sc.top_bytes, n_top);
    out.extend_from_slice(&g_hi_mask.to_le_bytes());

    let mut bw = RawBitWriter {
        buf: out,
        acc: 0,
        bits: 0,
    };
    write_b2c_compact(&mut bw, &hi_b2c, nb, n_hi);
    for tbl in all_tbls.iter().take(n_hi) {
        write_nib6_table(&mut bw, tbl, &sc.syms.hi_syms, n_act_hi);
    }
    if has_pm {
        bw.write(u32::from(pm_mhi_mask), 16);
        bw.write(u32::from(pm_rhi_mask), 16);
        let max_pm = (NIB_MAX_CLUSTERS - n_hi)
            .saturating_sub(n_act_hi)
            .min(NIB_MAX_PM_CL);
        if n_act_rhi > 1 {
            write_bounded_u32(&mut bw, (n_pm - 1) as u32, (max_pm - 1) as u32);
            write_b2c_compact(&mut bw, &pm_b2c, pm_nb, n_pm);
            for c in 0..n_pm {
                write_nib6_table(&mut bw, &all_tbls[n_hi + c], &sc.syms.pm_rhi_syms, n_act_rhi);
            }
        }
    }
    let mut rem_wr = NIB_MAX_CLUSTERS - n_hi - n_pm;
    let mut wr_slot = n_hi + n_pm;
    for hi_i in 0..n_act_hi {
        let hi = usize::from(sc.syms.hi_syms[hi_i]);
        let lm = sc.lo_masks[hi];
        bw.write(u32::from(lm), 16);
        let n_act_lo = unpack_nib_mask(lm, &mut sc.syms.lo_syms, &mut sc.syms.lo_rev);
        let n_cl = usize::from(sc.n_lo_per_hi[hi_i]);
        let rem_his = n_act_hi - 1 - hi_i;
        let max_cl = (rem_wr - rem_his).min(32);
        if n_act_lo > 1 {
            write_bounded_u32(&mut bw, (n_cl - 1) as u32, (max_cl - 1) as u32);
            write_b2c_compact(&mut bw, &sc.lo_b2c_all[hi_i], nb, n_cl);
            for c in 0..n_cl {
                write_nib6_table(&mut bw, &all_tbls[wr_slot + c], &sc.syms.lo_syms, n_act_lo);
            }
        }
        wr_slot += n_cl;
        rem_wr -= n_cl;
    }
    bw.finish();

    rans_words.clear();
    cold_reserve(rans_words, n / 2 + 64);
    let encs = &o1.nib_enc[..NIB_MAX_CLUSTERS];
    let (mut s0, mut s1, mut s2, mut s3) = (RANS_L, RANS_L, RANS_L, RANS_L);
    let (mut stage, mut idx) = ([0u16; MAX_STAGE_WORDS], n);
    if (idx & 1) != 0 {
        idx -= 1;
        let mut lp = 0usize;
        if has_pm {
            nib_enc_one_pm(
                usize::from(prevs[idx]),
                lits[idx],
                match_bytes[idx],
                is_pm[idx],
                &sc,
                encs,
                &mut s0,
                &mut s1,
                &mut stage,
                &mut lp,
            );
        } else {
            nib_enc_one_raw(
                usize::from(prevs[idx]),
                lits[idx],
                &sc,
                encs,
                &mut s0,
                &mut s1,
                &mut stage,
                &mut lp,
            );
        }
        rans_words.extend_from_slice(&stage[..lp]);
    }
    if has_pm {
        while idx > 0 {
            let start = idx.saturating_sub(64);
            let mut lp = 0usize;
            let mut i = idx;
            while i > start {
                let i1 = i - 1;
                nib_enc_one_pm(
                    usize::from(prevs[i1]),
                    lits[i1],
                    match_bytes[i1],
                    is_pm[i1],
                    &sc,
                    encs,
                    &mut s2,
                    &mut s3,
                    &mut stage,
                    &mut lp,
                );
                let i0 = i - 2;
                nib_enc_one_pm(
                    usize::from(prevs[i0]),
                    lits[i0],
                    match_bytes[i0],
                    is_pm[i0],
                    &sc,
                    encs,
                    &mut s0,
                    &mut s1,
                    &mut stage,
                    &mut lp,
                );
                i = i0;
            }
            rans_words.extend_from_slice(&stage[..lp]);
            idx = start;
        }
    } else {
        while idx > 0 {
            let start = idx.saturating_sub(64);
            let mut lp = 0usize;
            let mut i = idx;
            while i > start {
                let i1 = i - 1;
                nib_enc_one_raw(
                    usize::from(prevs[i1]),
                    lits[i1],
                    &sc,
                    encs,
                    &mut s2,
                    &mut s3,
                    &mut stage,
                    &mut lp,
                );
                let i0 = i - 2;
                nib_enc_one_raw(
                    usize::from(prevs[i0]),
                    lits[i0],
                    &sc,
                    encs,
                    &mut s0,
                    &mut s1,
                    &mut stage,
                    &mut lp,
                );
                i = i0;
            }
            rans_words.extend_from_slice(&stage[..lp]);
            idx = start;
        }
    }
    finish_shared_stream::<4>(out, &[s0, s1, s2, s3], rans_words)?;
    Ok(true)
}

#[inline(always)]
fn nib_dec_step_bits(
    lut: &[u16; NIB_LUT_LEN],
    state: &mut u32,
    bits: &mut u64,
    spos: &mut usize,
) -> u8 {
    let st = *state;
    let (sym, f, b) = decode_nib6_slot(lut[(st & 63) as usize]);
    let (nst, adv) = rans_refill_branchless(f * (st >> 6) + b, *bits as u16);
    *state = nst;
    *bits >>= adv << 3;
    *spos += adv;
    sym
}

#[inline(always)]
fn nib_dec_step_fast(
    lut: &[u16; NIB_LUT_LEN],
    state: u32,
    stream: &[u8],
    spos: &mut usize,
) -> (u8, u32) {
    let p = *spos;
    let mut bits = u64::from(u16::from_le_bytes([stream[p], stream[p + 1]]));
    let mut st = state;
    let sym = nib_dec_step_bits(lut, &mut st, &mut bits, spos);
    (sym, st)
}

#[inline(always)]
fn nib_dec_step_checked(
    lut: &[u16; NIB_LUT_LEN],
    state: u32,
    stream: &[u8],
    spos: &mut usize,
) -> Result<(u8, u32)> {
    let (sym, f, b) = decode_nib6_slot(lut[(state & 63) as usize]);
    let nst = refill_checked_u16(f * (state >> 6) + b, stream, spos)?;
    Ok((sym, nst))
}

/// Static V3 per-`hi` + Stage-1 `pm_hi` 2-stage nibble 4-way rANS decoder + fused LZ replay.
fn decode_lz2d_o1_nib4_into(
    tag0: u8,
    reader: &mut Reader<'_>,
    inp: &O1DecodeInput<'_>,
    o1: &mut O1RansArena,
    out: &mut Vec<u8>,
) -> Result<()> {
    let has_pm = (tag0 & FLAG_NIB_PM) != 0;
    let n_hi = usize::from(tag0 & 0x3F) + 1;
    if n_hi > NIB_MAX_HI_CL {
        return Err(Error::CorruptProbabilityTable);
    }
    let mut sc = NibDecScratch {
        lo_map: NibLoMap([0u8; 1024]),
        prev_info: NibPrevInfo([0u16; 256]),
        pm_lut: [0u8; 128],
        hi_b2c: [0u8; NIB_MAX_RAW],
        pm_b2c: [0u8; NIB_MAX_RAW],
        lo_b2c: [0u8; NIB_MAX_RAW],
        top_bytes: [0u8; NIB_MAX_TOP],
        syms: NibSymMaps::default(),
    };
    let n_top = read_top_bytes_compact(reader, &mut sc.top_bytes)?;
    let gm = reader.read_bytes(2)?;
    let g_hi_mask = u16::from_le_bytes([gm[0], gm[1]]);
    let n_act_hi = unpack_nib_mask(g_hi_mask, &mut sc.syms.hi_syms, &mut sc.syms.hi_rev);
    if n_act_hi == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    let nb = n_top + NIB_FB;

    let rest = reader.read_rest();
    let mut br = RawBitReader::new(rest);
    read_b2c_compact(&mut br, nb, n_hi, &mut sc.hi_b2c)?;

    let luts = o1.nib_luts_mut();
    for lut in luts.0.iter_mut().take(n_hi) {
        let freqs = read_nib6_table(&mut br, &sc.syms.hi_syms, n_act_hi)?;
        fill_nib6_lut(&freqs, lut);
    }

    let n_pm = if has_pm {
        let pm_mhi_mask = br.read(16)? as u16;
        let pm_rhi_mask = br.read(16)? as u16;
        let n_mhi = unpack_nib_mask(pm_mhi_mask, &mut sc.syms.pm_mhi_syms, &mut sc.syms.pm_mhi_rev);
        let n_act_rhi = unpack_nib_mask(
            pm_rhi_mask,
            &mut sc.syms.pm_rhi_syms,
            &mut sc.syms.pm_rhi_rev,
        );
        if n_mhi == 0 || n_act_rhi == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let max_pm = (NIB_MAX_CLUSTERS - n_hi)
            .saturating_sub(n_act_hi)
            .min(NIB_MAX_PM_CL);
        if max_pm == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let n_pcls = (NIB_MAX_RAW / n_mhi).min(7).max(1);
        let pm_nb = n_mhi * n_pcls;
        let nc = if n_act_rhi == 1 {
            sc.pm_b2c[..pm_nb].fill(0);
            let mut freqs = [0u16; 16];
            freqs[usize::from(sc.syms.pm_rhi_syms[0])] = NIB_SCALE_TOTAL as u16;
            fill_nib6_lut(&freqs, &mut luts.0[n_hi]);
            1usize
        } else {
            let nc = (read_bounded_u32(&mut br, (max_pm - 1) as u32)? as usize) + 1;
            if n_hi + nc > NIB_MAX_CLUSTERS {
                return Err(Error::CorruptProbabilityTable);
            }
            read_b2c_compact(&mut br, pm_nb, nc, &mut sc.pm_b2c)?;
            for c in 0..nc {
                let freqs = read_nib6_table(&mut br, &sc.syms.pm_rhi_syms, n_act_rhi)?;
                fill_nib6_lut(&freqs, &mut luts.0[n_hi + c]);
            }
            nc
        };
        sc.pm_lut.fill(n_hi as u8);
        for mhi_i in 0..n_mhi {
            let mhi = usize::from(sc.syms.pm_mhi_syms[mhi_i]);
            for c7 in 0..7usize {
                let pc = pm_pcls_from_c7(c7, n_pcls);
                sc.pm_lut[(mhi << 3) | c7] = (n_hi + usize::from(sc.pm_b2c[mhi_i * n_pcls + pc])) as u8;
            }
        }
        nc
    } else {
        0usize
    };

    let mut rem_lo = NIB_MAX_CLUSTERS - n_hi - n_pm;
    let mut lo_slot = n_hi + n_pm;
    for hi_i in 0..n_act_hi {
        let hi = usize::from(sc.syms.hi_syms[hi_i]);
        let lm = br.read(16)? as u16;
        let n_act_lo = unpack_nib_mask(lm, &mut sc.syms.lo_syms, &mut sc.syms.lo_rev);
        if n_act_lo == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let rem_his = n_act_hi - 1 - hi_i;
        if rem_lo <= rem_his {
            return Err(Error::CorruptProbabilityTable);
        }
        let max_cl = (rem_lo - rem_his).min(32);
        let n_cl = if n_act_lo == 1 {
            sc.lo_b2c[..nb].fill(0);
            let mut freqs = [0u16; 16];
            freqs[usize::from(sc.syms.lo_syms[0])] = NIB_SCALE_TOTAL as u16;
            fill_nib6_lut(&freqs, &mut luts.0[lo_slot]);
            1usize
        } else {
            let nc = (read_bounded_u32(&mut br, (max_cl - 1) as u32)? as usize) + 1;
            if nc > max_cl || lo_slot + nc > NIB_MAX_CLUSTERS {
                return Err(Error::CorruptProbabilityTable);
            }
            read_b2c_compact(&mut br, nb, nc, &mut sc.lo_b2c)?;
            for c in 0..nc {
                let freqs = read_nib6_table(&mut br, &sc.syms.lo_syms, n_act_lo)?;
                fill_nib6_lut(&freqs, &mut luts.0[lo_slot + c]);
            }
            nc
        };
        for pid in 0..nb {
            sc.lo_map.0[(pid << 4) | hi] = (lo_slot + usize::from(sc.lo_b2c[pid])) as u8;
        }
        lo_slot += n_cl;
        rem_lo -= n_cl;
    }
    let used = br.finish_stream()?;
    let mut stream_reader = Reader::new(&rest[used..]);
    let (states, stream) = parse_shared_stream::<4>(&mut stream_reader)?;
    let (mut s0, mut s1, mut s2, mut s3) = (states[0], states[1], states[2], states[3]);

    for b in 0..256usize {
        let pid = (n_top + usize::from(PCLS7_LUT[b])) as u16;
        let hc = u16::from(sc.hi_b2c[usize::from(pid)]);
        sc.prev_info.0[b] = hc | (pid << 10);
    }
    for i in 0..n_top {
        let hc = u16::from(sc.hi_b2c[i]);
        sc.prev_info.0[usize::from(sc.top_bytes[i])] = hc | ((i as u16) << 10);
    }

    let raw_1d = inp.xform == LIT_XFORM_RAW && inp.enc_stride == 0;
    let stream_len = stream.len();
    cold_resize(out, inp.orig_len, 0u8);
    let dst = out.as_mut_slice();
    let (mut reps, mut off_idx, mut pos, mut lit_idx, mut spos, mut prev_b) =
        (initial_reps(inp.enc_stride), 0usize, 0usize, 0usize, 0usize, 0u8);
    let mut after_match = false;

    for (&lit_len, &match_len) in inp.pkt_ll.iter().zip(inp.pkt_ml.iter()) {
        let mut rem = lit_len;
        if pos + rem > dst.len() {
            return Err(Error::CorruptLzStream);
        }
        if raw_1d {
            if rem > 0 && has_pm && after_match {
                let odd = (lit_idx & 1) != 0;
                let use_pm = pos >= reps[0] && reps[0] > 0;
                after_match = false;
                let pi = sc.prev_info.0[usize::from(prev_b)];
                let fast_refill = spos + 4 <= stream_len;
                let (mut sh, mut sl) = if odd { (s2, s3) } else { (s0, s1) };
                let hi = if use_pm {
                    let mb = dst[pos - reps[0]];
                    let pc = usize::from(PCLS7_LUT[usize::from(prev_b)]);
                    let p_cid = usize::from(sc.pm_lut[(usize::from(mb >> 4) << 3) | pc]);
                    let (rhi, nsh) = if fast_refill {
                        nib_dec_step_fast(&luts.0[p_cid], sh, stream, &mut spos)
                    } else {
                        nib_dec_step_checked(&luts.0[p_cid], sh, stream, &mut spos)?
                    };
                    sh = nsh;
                    rhi ^ (mb >> 4)
                } else {
                    let hc = usize::from(pi & 0x3F);
                    let (h, nsh) = if fast_refill {
                        nib_dec_step_fast(&luts.0[hc], sh, stream, &mut spos)
                    } else {
                        nib_dec_step_checked(&luts.0[hc], sh, stream, &mut spos)?
                    };
                    sh = nsh;
                    h
                };
                let lc = usize::from(sc.lo_map.0[usize::from(pi >> 6) | usize::from(hi)] & 0x7F);
                let (lo, nsl) = if fast_refill {
                    nib_dec_step_fast(&luts.0[lc], sl, stream, &mut spos)
                } else {
                    nib_dec_step_checked(&luts.0[lc], sl, stream, &mut spos)?
                };
                sl = nsl;
                if odd {
                    s2 = sh;
                    s3 = sl;
                } else {
                    s0 = sh;
                    s1 = sl;
                }
                let sym = (hi << 4) | lo;
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem -= 1;
            }
            if rem > 0 && (lit_idx & 1) != 0 {
                let pi = sc.prev_info.0[usize::from(prev_b)];
                let hc = usize::from(pi & 0x3F);
                let fast_refill = spos + 4 <= stream_len;
                let (hi, ns2) = if fast_refill {
                    nib_dec_step_fast(&luts.0[hc], s2, stream, &mut spos)
                } else {
                    nib_dec_step_checked(&luts.0[hc], s2, stream, &mut spos)?
                };
                s2 = ns2;
                let lc = usize::from(sc.lo_map.0[usize::from(pi >> 6) | usize::from(hi)] & 0x7F);
                let (lo, ns3) = if fast_refill {
                    nib_dec_step_fast(&luts.0[lc], s3, stream, &mut spos)
                } else {
                    nib_dec_step_checked(&luts.0[lc], s3, stream, &mut spos)?
                };
                s3 = ns3;
                let sym = (hi << 4) | lo;
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem -= 1;
            }
            while rem >= 2 && spos + 8 <= stream_len {
                let sp = &stream[spos..spos + 8];
                let mut bits =
                    u64::from_le_bytes([sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6], sp[7]]);
                let pi0 = sc.prev_info.0[usize::from(prev_b)];
                let hi0 = nib_dec_step_bits(
                    &luts.0[usize::from(pi0 & 0x3F)],
                    &mut s0,
                    &mut bits,
                    &mut spos,
                );
                let lc0 = usize::from(sc.lo_map.0[usize::from(pi0 >> 6) | usize::from(hi0)] & 0x7F);
                let lo0 = nib_dec_step_bits(&luts.0[lc0], &mut s1, &mut bits, &mut spos);
                let sym0 = (hi0 << 4) | lo0;
                dst[pos] = sym0;

                let pi1 = sc.prev_info.0[usize::from(sym0)];
                let hi1 = nib_dec_step_bits(
                    &luts.0[usize::from(pi1 & 0x3F)],
                    &mut s2,
                    &mut bits,
                    &mut spos,
                );
                let lc1 = usize::from(sc.lo_map.0[usize::from(pi1 >> 6) | usize::from(hi1)] & 0x7F);
                let lo1 = nib_dec_step_bits(&luts.0[lc1], &mut s3, &mut bits, &mut spos);
                let sym1 = (hi1 << 4) | lo1;
                dst[pos + 1] = sym1;
                prev_b = sym1;
                pos += 2;
                lit_idx += 2;
                rem -= 2;
            }
            if rem == 1 && spos + 4 <= stream_len {
                let pi = sc.prev_info.0[usize::from(prev_b)];
                let (hi, ns0) =
                    nib_dec_step_fast(&luts.0[usize::from(pi & 0x3F)], s0, stream, &mut spos);
                s0 = ns0;
                let lc = usize::from(sc.lo_map.0[usize::from(pi >> 6) | usize::from(hi)] & 0x7F);
                let (lo, ns1) = nib_dec_step_fast(&luts.0[lc], s1, stream, &mut spos);
                s1 = ns1;
                let sym = (hi << 4) | lo;
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem = 0;
            }
            while rem > 0 {
                let odd = (lit_idx & 1) != 0;
                let (sh, sl) = if odd { (s2, s3) } else { (s0, s1) };
                let pi = sc.prev_info.0[usize::from(prev_b)];
                let (hi, nsh) =
                    nib_dec_step_checked(&luts.0[usize::from(pi & 0x3F)], sh, stream, &mut spos)?;
                let lc = usize::from(sc.lo_map.0[usize::from(pi >> 6) | usize::from(hi)] & 0x7F);
                let (lo, nsl) = nib_dec_step_checked(&luts.0[lc], sl, stream, &mut spos)?;
                if odd {
                    s2 = nsh;
                    s3 = nsl;
                } else {
                    s0 = nsh;
                    s1 = nsl;
                }
                let sym = (hi << 4) | lo;
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
                rem -= 1;
            }
        } else {
            for _ in 0..rem {
                let odd = (lit_idx & 1) != 0;
                let (sh, sl) = if odd { (s2, s3) } else { (s0, s1) };
                let use_pm = has_pm && after_match && pos >= reps[0] && reps[0] > 0;
                after_match = false;
                let pi = sc.prev_info.0[usize::from(prev_b)];
                let (hi, nsh) = if use_pm {
                    let mb = dst[pos - reps[0]];
                    let pc = usize::from(PCLS7_LUT[usize::from(prev_b)]);
                    let p_cid = usize::from(sc.pm_lut[(usize::from(mb >> 4) << 3) | pc]);
                    let (rhi, st) =
                        nib_dec_step_checked(&luts.0[p_cid], sh, stream, &mut spos)?;
                    (rhi ^ (mb >> 4), st)
                } else {
                    nib_dec_step_checked(&luts.0[usize::from(pi & 0x3F)], sh, stream, &mut spos)?
                };
                let lc = usize::from(sc.lo_map.0[usize::from(pi >> 6) | usize::from(hi)] & 0x7F);
                let (lo, nsl) = nib_dec_step_checked(&luts.0[lc], sl, stream, &mut spos)?;
                if odd {
                    s2 = nsh;
                    s3 = nsl;
                } else {
                    s0 = nsh;
                    s1 = nsl;
                }
                let pred = predict_literal(&dst[..pos], pos, reps[0], inp.enc_stride, inp.xform);
                let sym = ((hi << 4) | lo).wrapping_add(pred);
                dst[pos] = sym;
                prev_b = sym;
                pos += 1;
                lit_idx += 1;
            }
        }
        if match_len > 0 {
            let offset = inp.pkt_off[off_idx];
            off_idx += 1;
            copy_lz_match_slice(dst, pos, offset, match_len)?;
            pos += match_len;
            prev_b = dst[pos - 1];
            mtf_update(&mut reps, offset);
            after_match = true;
        }
    }
    if lit_idx != inp.total_lits || pos != inp.orig_len || off_idx != inp.pkt_off.len() {
        return Err(Error::CorruptLzStream);
    }
    verify_terminal_shared(&[s0, s1, s2, s3], stream.len(), spos)
}
