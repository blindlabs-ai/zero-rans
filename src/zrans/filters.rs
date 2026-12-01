#![forbid(unsafe_code)]
//! Incompressible packet bypass, stride-entropy probing, reversible 2D/column filters, and perm16.

use alloc::vec::Vec;

use super::rans8::shannon_h0_q16;

/// Identity filter tag (no pre-filtering).
pub const FILTER_NONE: u8 = 0;
/// Adjacent 1-byte delta filter tag.
pub const FILTER_DELTA1: u8 = 1;
/// Columnar transpose plus 1-byte delta filter tag.
pub const FILTER_TRANSPOSE_D1: u8 = 2;
/// 2D Paeth predictor filter tag.
pub const FILTER_PAETH: u8 = 3;
/// Stride-`s` delta filter tag.
pub const FILTER_DELTA_S: u8 = 4;

const HASH_MUL: u64 = 0x9e37_79b9_7f4a_7c15;

const fn build_tabs() -> ([u64; 256], [u64; 17], [u64; 17]) {
    let (mut mh, mut f, mut r, mut i) = ([0u64; 256], [1u64; 17], [0u64; 17], 0usize);
    while i < 256 {
        let mut x = ((i as u64) + 1).wrapping_mul(0x1001).wrapping_add(HASH_MUL);
        x = ((x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mh[i] = x ^ (x >> 31);
        if i > 0 && i < 17 { f[i] = f[i - 1] * (i as u64); r[i] = (1u64 << 48).div_ceil(i as u64); }
        i += 1;
    }
    (mh, f, r)
}

pub(crate) static TABS: ([u64; 256], [u64; 17], [u64; 17]) = build_tabs();

#[inline(always)]
pub(crate) fn load32(d: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]])
}

#[inline(always)]
pub(crate) fn load64(d: &[u8], p: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[p..p + 8]);
    u64::from_le_bytes(b)
}

#[inline(always)]
pub(crate) fn msum16(w: &[u8]) -> u64 {
    w[..16].iter().fold(0u64, |a, &b| a.wrapping_add(TABS.0[b as usize]))
}

#[inline(always)]
pub(crate) fn mhash(c: u64, sh: u32) -> (usize, u32) {
    let m = c.wrapping_mul(HASH_MUL);
    ((m >> sh) as usize, ((m >> 16) as u32) | 1)
}

#[inline(always)]
fn paeth_u8(l: u8, u: u8, ul: u8) -> u8 {
    let (pa, pb, pc) = (
        (u as i32 - ul as i32).abs(),
        (l as i32 - ul as i32).abs(),
        (l as i32 + u as i32 - 2 * ul as i32).abs(),
    );
    if pa <= pb && pa <= pc { l } else if pb <= pc { u } else { ul }
}

#[inline(always)]
fn diff_abs_sum_slice(cur: &[u8], prev: &[u8]) -> u64 {
    let mut acc = 0u64;
    for (&a, &b) in cur.iter().zip(prev.iter()) {
        let d = a.wrapping_sub(b) as i8;
        acc += d.unsigned_abs() as u64;
    }
    acc
}

/// Ultra-fast (`< 1 us`) detector for encrypted/compressed VPN packets (`256 B..64 KiB`).
pub fn is_incompressible_fast(src: &[u8]) -> bool {
    let n = src.len();
    if n < 256 { return false; }
    let (pairs, step, td, tsd, tsame) = if n >= 512 {
        (256usize, (((n - 2) >> 8).saturating_sub(1) | 1).max(1), 200u32, 34usize, 12usize)
    } else {
        (128usize, (n >> 7).max(1), 145u32, 18usize, 8usize)
    };
    let (mut seen, mut sd, mut same_d, mut prev_d, mut p) = ([0u64; 4], 0usize, 0usize, 0u8, 0usize);
    for _ in 0..pairs {
        let (a, b) = (src[p], src[p + 1]);
        let d = b.wrapping_sub(a);
        seen[(a >> 6) as usize] |= 1u64 << (a & 63);
        seen[(b >> 6) as usize] |= 1u64 << (b & 63);
        sd += usize::from(d <= 8 || d >= 248);
        same_d += usize::from(d == prev_d);
        prev_d = d;
        p += step;
    }
    seen.iter().map(|w| w.count_ones()).sum::<u32>() >= td && sd <= tsd && same_d <= tsame
}

/// Fast stride-entropy probe returning `(filter_tag, stride, best_h0_q16)` with zero `/` or `%`.
pub fn probe_stride_entropy(src: &[u8]) -> (u8, u16, u32) {
    let (n, raw_h0) = (src.len(), shannon_h0_q16(src));
    if n < 16 || raw_h0 < 4096 { return (FILTER_NONE, 0, raw_h0); }
    const CANDS: [usize; 14] = [1, 2, 3, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512, 1024];
    let n3 = (((n as u64) * 0x5555_5556) >> 32) as usize;
    let (a4, b4) = if n >= 4096 { (n3.max(1024), (n3 << 1).min(n - 1024)) } else { (0, 0) };
    let wl = if n >= 4096 { 1024 } else if n >= 512 { 1usize << (n.ilog2() - 2) } else { n >> 1 };
    let (w1_a, w1_b) = if n >= 4096 { ((a4, a4 + 1024), (b4, b4 + 1024)) } else { ((n - wl, n), (n, n)) };
    let (mut l1, mut min_l1) = ([u64::MAX; 14], u64::MAX);
    for (ci, &s) in CANDS.iter().enumerate() {
        if s >= n || (n < 4096 && s > n - wl) { continue; }
        let mut sum = diff_abs_sum_slice(&src[w1_a.0..w1_a.1], &src[w1_a.0 - s..w1_a.1 - s]);
        l1[ci] = if w1_b.0 < w1_b.1 {
            sum += diff_abs_sum_slice(&src[w1_b.0..w1_b.1], &src[w1_b.0 - s..w1_b.1 - s]);
            sum >> 3
        } else if wl.is_power_of_two() && wl >= 256 {
            sum >> (wl.trailing_zeros() - 8)
        } else {
            (sum << 8) >> 7
        };
        min_l1 = min_l1.min(l1[ci]);
    }
    if raw_h0 > 514_457 && min_l1 > 10_240 { return (FILTER_NONE, 0, raw_h0); }
    let (mut b1, mut b2, mut b_row) = (1usize, 1usize, 5usize);
    for i in 1..14 {
        if l1[i] < l1[b1] { b2 = b1; b1 = i; } else if b1 == b2 || l1[i] < l1[b2] { b2 = i; }
        if i >= 5 && l1[i] < l1[b_row] { b_row = i; }
    }
    let s2 = if n >= 4096 { [(a4.max(1025), a4.max(1025) + 1024), (b4, b4 + 1024)] } else { [(0, n.min(1024)), (n, n)] };
    let (mut b_tag, mut b_s, mut b_h0) = (FILTER_NONE, 0u16, raw_h0);
    let mut b_score = (((raw_h0 as u64) * if raw_h0 < 100_000 { 62259 } else { 58982 }) >> 16) as u32;
    let (mut buf, cand_s) = ([0u8; 2048], [1usize, CANDS[b1], CANDS[b2], CANDS[b_row], 1024]);
    for (idx_c, &s) in cand_s.iter().enumerate() {
        if s >= n || (s != 1 && l1[b1] == u64::MAX) || (idx_c >= 3 && cand_s[..idx_c].contains(&s)) { continue; }
        let (mut cnt, mut col_eq, mut pairs) = (0usize, 0u64, 0u64);
        for &(st, en) in &s2 {
            let ls = st.max(s);
            for i in ls..en {
                let d = src[i].wrapping_sub(src[i - s]);
                buf[cnt] = d;
                cnt += 1;
                if s >= 2 && i >= ls + s {
                    col_eq += u64::from(d == src[i - s].wrapping_sub(src[i - 2 * s]));
                    pairs += 1;
                }
            }
        }
        if cnt > 0 {
            let hd = shannon_h0_q16(&buf[..cnt]);
            let trans = matches!(s, 2 | 3 | 4 | 8 | 16 | 32 | 64) && pairs > 0 && (col_eq << 2) >= pairs;
            let (tag, bonus) = if trans { (FILTER_TRANSPOSE_D1, (col_eq as u32) << 3) }
                else { (if s == 1 { FILTER_DELTA1 } else { FILTER_DELTA_S }, 0) };
            let sc = hd.saturating_add((s as u32) << 2).saturating_sub(bonus);
            if sc < b_score && hd < 280_000 { (b_score, b_tag, b_s, b_h0) = (sc, tag, s as u16, hd); }
        }
        if matches!(s, 16 | 32 | 64 | 128 | 256 | 512 | 1024) {
            let mut cp = 0usize;
            for &(st, en) in &s2 {
                for i in st.max(s + 1)..en {
                    buf[cp] = src[i].wrapping_sub(paeth_u8(src[i - 1], src[i - s], src[i - s - 1]));
                    cp += 1;
                }
            }
            if cp > 0 {
                let hp = shannon_h0_q16(&buf[..cp]);
                let sc = hp.saturating_add((s >> 2) as u32);
                if sc < b_score && hp < 260_000 { (b_score, b_tag, b_s, b_h0) = (sc, FILTER_PAETH, s as u16, hp); }
            }
        }
    }
    (b_tag, b_s, b_h0)
}

pub(crate) fn run_filter_into(src: &[u8], tag: u8, s: usize, inv: bool, out: &mut Vec<u8>) {
    let (n, base, s) = (src.len(), out.len(), if tag == FILTER_DELTA1 { 1 } else { s });
    if n == 0 { return; }
    out.resize(base + n, 0);
    let dst = &mut out[base..base + n];
    if tag == FILTER_NONE || s == 0 || (tag >= 2 && s >= n) { dst.copy_from_slice(src); return; }
    if tag == FILTER_TRANSPOSE_D1 && s >= 2 {
        let (q, rem) = if s.is_power_of_two() { (n >> s.trailing_zeros(), n & (s - 1)) }
            else if s == 3 { let q = (((n as u64) * 0x5555_5556) >> 32) as usize; (q, n - q * 3) }
            else { (n / s, n % s) };
        let mut cs = 0usize;
        for c in 0..s {
            let (clen, mut acc, mut idx) = (q + usize::from(c < rem), 0u8, c);
            for r in 0..clen {
                if inv { acc = acc.wrapping_add(src[cs + r]); dst[idx] = acc; }
                else { dst[cs + r] = src[idx].wrapping_sub(acc); acc = src[idx]; }
                idx += s;
            }
            cs += clen;
        }
    } else if tag == FILTER_PAETH && s >= 2 {
        let r0 = s.min(n);
        dst[0] = src[0];
        if !inv {
            for i in 1..r0 { dst[i] = src[i].wrapping_sub(src[i - 1]); }
            for rs in (s..n).step_by(s) {
                let re = (rs + s).min(n);
                dst[rs] = src[rs].wrapping_sub(src[rs - s]);
                for i in (rs + 1)..re {
                    dst[i] = src[i].wrapping_sub(paeth_u8(src[i - 1], src[i - s], src[i - s - 1]));
                }
            }
        } else {
            for i in 1..r0 { dst[i] = src[i].wrapping_add(dst[i - 1]); }
            for rs in (s..n).step_by(s) {
                let re = (rs + s).min(n);
                dst[rs] = src[rs].wrapping_add(dst[rs - s]);
                for i in (rs + 1)..re {
                    dst[i] = src[i].wrapping_add(paeth_u8(dst[i - 1], dst[i - s], dst[i - s - 1]));
                }
            }
        }
    } else {
        let s0 = s.min(n);
        dst[..s0].copy_from_slice(&src[..s0]);
        if !inv {
            for i in s0..n { dst[i] = src[i].wrapping_sub(src[i - s0]); }
        } else {
            for i in s0..n { dst[i] = src[i].wrapping_add(dst[i - s0]); }
        }
    }
}

pub(crate) struct BitIo<'a> { inp: &'a [u8], pos: usize, acc: u64, bits: u32, out: Vec<u8> }
impl<'a> BitIo<'a> {
    pub(crate) fn with_buf(inp: &'a [u8], mut out: Vec<u8>) -> Self {
        out.clear();
        Self { inp, pos: 0, acc: 0, bits: 0, out }
    }
    #[inline(always)]
    pub(crate) fn write_bits(&mut self, mut val: u64, mut nbits: u32) {
        while nbits > 0 {
            let t = nbits.min(32);
            self.acc |= (val & (u64::MAX >> (64 - t))) << self.bits;
            self.bits += t;
            val >>= t;
            nbits -= t;
            while self.bits >= 32 {
                self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
                self.acc >>= 32;
                self.bits -= 32;
            }
        }
    }
    pub(crate) fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.out
    }
    #[inline(always)]
    pub(crate) fn read_bits(&mut self, nbits: u32) -> Option<u64> {
        if nbits == 0 { return Some(0); }
        if self.bits < nbits {
            self.acc &= (1u64 << self.bits) - 1;
            if self.pos + 8 <= self.inp.len() {
                self.acc |= load64(self.inp, self.pos) << self.bits;
                let take = (63 - self.bits) >> 3;
                self.pos += take as usize;
                self.bits += take * 8;
            } else {
                while self.bits < nbits {
                    self.acc |= (*self.inp.get(self.pos)? as u64) << self.bits;
                    self.pos += 1;
                    self.bits += 8;
                }
            }
        }
        let v = self.acc & ((1u64 << nbits) - 1);
        self.acc >>= nbits;
        self.bits -= nbits;
        Some(v)
    }
}

pub(crate) fn encode_perm16(
    bw: Option<&mut BitIo<'_>>, br: Option<&mut BitIo<'_>>, ref_s: &[u8], buf: &mut [u8],
) -> Option<()> {
    let (mut syms, mut cnts, mut k) = ([0u8; 16], [0u8; 16], 0usize);
    for &b in ref_s {
        if let Some(i) = syms[..k].iter().position(|&x| x == b) { cnts[i] += 1; } else { syms[k] = b; cnts[k] = 1; k += 1; }
    }
    let mut m = TABS.1[ref_s.len()];
    for &c in &cnts[..k] { if c > 1 { m /= TABS.1[c as usize]; } }
    let (nb, enc, mut code, mut rem) = (if m <= 1 { 0 } else { (m - 1).ilog2() + 1 }, bw.is_some(), 0u64, buf.len());
    if let Some(r) = br { code = r.read_bits(nb)?; if code >= m { return None; } }
    for slot in buf.iter_mut() {
        if rem == 1 { if !enc { *slot = syms[cnts[..k].iter().position(|&c| c > 0)?]; } break; }
        let (mut cum, mut ok) = (0u64, false);
        for j in 0..k {
            if cnts[j] == 0 { continue; }
            let w = (((m * (cnts[j] as u64)) as u128 * (TABS.2[rem] as u128)) >> 48) as u64;
            if if enc { syms[j] == *slot } else { cum + w > code } {
                if enc { code += cum; } else { *slot = syms[j]; code -= cum; }
                m = w; cnts[j] -= 1; ok = true; break;
            }
            cum += w;
        }
        if !ok { return None; }
        rem -= 1;
    }
    if let Some(w) = bw { w.write_bits(code, nb); }
    Some(())
}

pub(crate) fn multiset_eq16(a: &[u8], b: &[u8]) -> bool {
    let mut cnt = [0i8; 256];
    for i in 0..16 { cnt[a[i] as usize] += 1; cnt[b[i] as usize] -= 1; }
    a.iter().all(|&x| cnt[x as usize] == 0)
}

pub(crate) fn perm16_fast_gate(src: &[u8]) -> bool {
    let m = src.len().min(2048);
    if m < 48 { return false; }
    let (mut tbl, mut hits, mut last_hit, mut c) = ([(0u32, 0u32); 1024], 0usize, 0usize, msum16(src));
    for p in 0..=m - 16 {
        let (bk, tg) = mhash(c, 54);
        let (cp, old_tg) = (tbl[bk].0 as usize, tbl[bk].1);
        if old_tg == tg && p >= cp + 16 && p - cp <= 64 && p >= last_hit + 16
            && src[cp..cp + 16] != src[p..p + 16] && multiset_eq16(&src[cp..cp + 16], &src[p..p + 16])
        {
            let mut mask = [0u64; 4];
            for &b in &src[p..p + 16] { mask[(b >> 6) as usize] |= 1u64 << (b & 63); }
            if mask.iter().map(|w| w.count_ones()).sum::<u32>() >= 8 {
                hits += 1;
                last_hit = p;
                if hits >= 40 { return true; }
            }
        }
        if old_tg != tg || p.saturating_sub(cp) >= 16 { tbl[bk] = (p as u32, tg); }
        if p + 16 < m { c = c.wrapping_sub(TABS.0[src[p] as usize]).wrapping_add(TABS.0[src[p + 16] as usize]); }
    }
    false
}
