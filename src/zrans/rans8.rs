#![forbid(unsafe_code)]
//! Shared 8-way 12-bit rANS entropy engine (`#![no_std]` + `alloc`, `0` floats, 7-bit ASCII).

use alloc::vec;
use alloc::vec::Vec;

const RANS_BITS: u32 = 12;
const RANS_M: u32 = 1 << RANS_BITS;
const RANS_MASK: u32 = RANS_M - 1;
const RANS_L: u32 = 1 << 15;
const RANS_UPPER: u32 = 1 << 31;
const WIN_BYTES: usize = 72;
const MAX_GROUPS: usize = 6;
const O1_CTX_MAX: usize = 16;
const TAG_RLE: u8 = 0xF0;
const TAG_RAW: u8 = 0xF1;
const TAG_DENSE: u8 = 0xE0;
const TAG_GRP_BASE: u8 = 0xE8;
const TAG_O1_T15: u8 = 0xEF;

// round(65536 * log2(1 + i / 64)) for i = 0..=64
const LOG2_MANT_Q16: [u16; 65] = [
    0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248, 17484, 18704,
    19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109, 31178, 32234, 33279,
    34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196, 43137, 44068, 44990, 45904,
    46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911, 53751, 54584, 55410, 56229, 57040,
    57845, 58643, 59434, 60219, 60997, 61769, 62534, 63294, 64047, 64794, 65535,
];

/// Reusable heap-backed scratch workspace for 8-way rANS encoding and decoding.
pub struct RansScratch {
    luts: Vec<u32>,
    sel: Vec<u8>,
    enc: Vec<u16>,
}

impl Default for RansScratch {
    fn default() -> Self { Self::new() }
}

impl RansScratch {
    /// Allocates a new reusable `RansScratch` with L1-friendly decode tables.
    pub fn new() -> Self {
        Self { luts: vec![0u32; 4096 * O1_CTX_MAX], sel: Vec::new(), enc: Vec::new() }
    }
}

/// Encodes `v` as an unsigned LEB128 varint into `out`.
pub fn encode_varint(mut v: usize, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decodes an unsigned LEB128 varint from `wire`, returning `(value, bytes_consumed)`.
pub fn decode_varint(wire: &[u8]) -> Option<(usize, usize)> {
    let (mut val, mut shift) = (0usize, 0u32);
    for (i, &b) in wire.iter().take((usize::BITS / 7 + 1) as usize).enumerate() {
        let low = (b & 0x7F) as usize;
        if shift >= usize::BITS || (low.checked_shl(shift)? >> shift) != low { return None; }
        val |= low << shift;
        if (b & 0x80) == 0 { return Some((val, i + 1)); }
        shift += 7;
    }
    None
}

#[inline]
fn read_varint_at(wire: &[u8], pos: &mut usize) -> Option<usize> {
    let (v, n) = decode_varint(wire.get(*pos..)?)?;
    *pos += n;
    Some(v)
}

#[inline(always)]
fn log2_q16(x: u32) -> u32 {
    if x <= 1 { return 0; }
    let e = 31 - x.leading_zeros();
    let norm = x << (31 - e);
    let idx = ((norm >> 25) & 63) as usize;
    let (b, nx) = (LOG2_MANT_Q16[idx] as u32, LOG2_MANT_Q16[idx + 1] as u32);
    (e << 16) + b + (((nx - b) * ((norm >> 17) & 255) + 128) >> 8)
}

/// Computes order-0 Shannon entropy in Q16 bits/byte (`65536 = 1 bit/byte`), pure integer.
pub fn shannon_h0_q16(src: &[u8]) -> u32 {
    if src.is_empty() { return 0; }
    let (mut counts, q) = ([0u32; 256], src.len() >> 2);
    let n = if src.len() <= 4096 {
        for &b in src { counts[b as usize] += 1; }
        src.len()
    } else {
        for off in [0, q, q << 1, q * 3] {
            for &b in &src[off..off + 1024] { counts[b as usize] += 1; }
        }
        4096
    };
    let ln = log2_q16(n as u32);
    let acc: u64 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| (c as u64) * ((ln - log2_q16(c)) as u64))
        .sum();
    (acc / (n.max(1) as u64)) as u32
}

struct BitIo<'a> { out: Option<&'a mut Vec<u8>>, src: &'a [u8], pos: usize, acc: u64, bits: u32 }
impl<'a> BitIo<'a> {
    #[inline]
    fn put(&mut self, val: u32, w: u32) {
        self.acc |= (val as u64) << self.bits;
        self.bits += w;
        if let Some(o) = self.out.as_deref_mut() {
            while self.bits >= 8 { o.push(self.acc as u8); self.acc >>= 8; self.bits -= 8; }
        }
    }
    fn finish(self) { if self.bits > 0 { if let Some(o) = self.out { o.push(self.acc as u8); } } }
    #[inline]
    fn get(&mut self, w: u32) -> Option<u32> {
        while self.bits < w {
            self.acc |= (*self.src.get(self.pos)? as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        let v = (self.acc & ((1u64 << w) - 1)) as u32;
        self.acc >>= w;
        self.bits -= w;
        Some(v)
    }
}

#[derive(Clone, Copy, Default)]
struct EncSym { freq: u32, cum: u32, x_max: u32, rcp: u64, rcp_shift: u32 }

fn count_bytes_4way(src: &[u8]) -> [u32; 256] {
    let (mut c0, mut c1, mut c2, mut c3) = ([0u32; 256], [0u32; 256], [0u32; 256], [0u32; 256]);
    let mut chunks = src.chunks_exact(4);
    for ch in &mut chunks {
        c0[ch[0] as usize] += 1; c1[ch[1] as usize] += 1;
        c2[ch[2] as usize] += 1; c3[ch[3] as usize] += 1;
    }
    for &b in chunks.remainder() { c0[b as usize] += 1; }
    for i in 0..256 { c0[i] += c1[i] + c2[i] + c3[i]; }
    c0
}

fn build_enc_table(freqs: &[u16; 256]) -> [EncSym; 256] {
    let (mut enc, mut cum) = ([EncSym::default(); 256], 0u32);
    for (s, &fv) in freqs.iter().enumerate() {
        let f = fv as u32;
        if f == 0 { continue; }
        let rs = 31 + if f == 1 { 0 } else { (f - 1).ilog2() + 1 };
        enc[s] = EncSym {
            freq: f, cum, x_max: ((RANS_L >> RANS_BITS) << 16).wrapping_mul(f),
            rcp: (1u64 << rs).div_ceil(f as u64), rcp_shift: rs,
        };
        cum += f;
    }
    enc
}

fn normalize_counts(counts: &[u32; 256]) -> Option<[u16; 256]> {
    let tot: u64 = counts.iter().map(|&c| c as u64).sum();
    if tot == 0 { return None; }
    let shift = 70 + tot.ilog2();
    let rcp = ((1u128 << shift) + (tot as u128) - 1) / (tot as u128);
    let (half, mut freqs, mut sum, mut max_s) = ((tot >> 1) as u128, [0u16; 256], 0u32, 0usize);
    for s in 0..256usize {
        if counts[s] == 0 { continue; }
        if counts[s] > counts[max_s] { max_s = s; }
        let f = ((((counts[s] as u128) * (RANS_M as u128) + half) * rcp) >> shift).max(1) as u16;
        freqs[s] = f;
        sum += f as u32;
    }
    while sum > RANS_M {
        let best = (0..256).filter(|&s| freqs[s] > 1).max_by_key(|&s| freqs[s])?;
        let step = ((sum - RANS_M) as u16).min(freqs[best] - 1);
        freqs[best] -= step;
        sum -= step as u32;
    }
    if sum < RANS_M { freqs[max_s] += (RANS_M - sum) as u16; }
    Some(freqs)
}

fn est_table_bits_q8(counts: &[u32; 256], f: &[u16; 256]) -> u64 {
    let (mut nz, mut sym_q8) = (0usize, 0u64);
    for (&c, &fv) in counts.iter().zip(f.iter()).filter(|(_, &fv)| fv > 0) {
        nz += 1;
        sym_q8 += (c as u64) * ((((12u32 << 16).saturating_sub(log2_q16(fv as u32)) + 128) >> 8) as u64);
    }
    sym_q8 + ((((if nz <= 32 { nz + 2 } else { 33 }) * 8 + nz * 10) as u64) << 8)
}

fn fill_decode_lut(lut: &mut [u32], freqs: &[u16; 256]) -> bool {
    let mut cum = 0usize;
    for (s, &fv) in freqs.iter().enumerate() {
        let f = fv as usize;
        if f == 0 { continue; }
        if cum + f > RANS_M as usize { return false; }
        let base = (s as u32) | (((f as u32) - 1) << 20);
        for off in 0..f { lut[cum + off] = base | ((off as u32) << 8); }
        cum += f;
    }
    cum == RANS_M as usize
}

fn write_freq_table(freqs: &[u16; 256], out: &mut Vec<u8>) {
    let (mut syms, mut u_cnt, mut max_f) = ([0u8; 256], 0usize, 0u16);
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 { syms[u_cnt] = s as u8; u_cnt += 1; max_f = max_f.max(f); }
    }
    if u_cnt <= 32 {
        let (c, w) = match max_f { 0..=64 => (0u8, 6), 65..=256 => (1, 8), 257..=1024 => (2, 10), _ => (3, 12) };
        out.push((c << 5) | ((u_cnt as u8) - 1));
        out.extend_from_slice(&syms[..u_cnt]);
        let mut bw = BitIo { out: Some(out), src: &[], pos: 0, acc: 0, bits: 0 };
        for &s in &syms[..u_cnt - 1] { bw.put((freqs[s as usize] - 1) as u32, w); }
        bw.finish();
    } else {
        out.push(TAG_DENSE);
        let mut bm = [0u8; 32];
        for &s in &syms[..u_cnt] { bm[(s >> 3) as usize] |= 1u8 << (s & 7); }
        out.extend_from_slice(&bm);
        for &s in &syms[..u_cnt - 1] { encode_varint((freqs[s as usize] - 1) as usize, out); }
    }
}

fn read_freq_table(wire: &[u8], pos: &mut usize) -> Option<[u16; 256]> {
    let tag = *wire.get(*pos)?;
    *pos += 1;
    let (mut freqs, mode, mut sum, mut syms_buf, mut u_cnt) = ([0u16; 256], tag >> 5, 0u32, [0u8; 256], 0usize);
    let width = if mode < 4 { [6u32, 8, 10, 12][mode as usize] } else { 0 };
    if mode < 4 {
        u_cnt = ((tag & 31) as usize) + 1;
        let syms = wire.get(*pos..pos.checked_add(u_cnt)?)?;
        *pos += u_cnt;
        for i in 1..u_cnt { if syms[i] <= syms[i - 1] { return None; } }
        syms_buf[..u_cnt].copy_from_slice(syms);
    } else if tag == TAG_DENSE {
        let bm = wire.get(*pos..pos.checked_add(32)?)?;
        *pos += 32;
        for i in 0..256 { if (bm[i >> 3] & (1u8 << (i & 7))) != 0 { syms_buf[u_cnt] = i as u8; u_cnt += 1; } }
        if u_cnt < 2 { return None; }
    } else { return None; }
    let mut br = BitIo { out: None, src: wire, pos: *pos, acc: 0, bits: 0 };
    for &s in &syms_buf[..u_cnt - 1] {
        let f = if width > 0 { br.get(width)? + 1 } else { read_varint_at(wire, pos)?.checked_add(1)? as u32 };
        sum = sum.checked_add(f)?;
        if sum >= RANS_M { return None; }
        freqs[s as usize] = f as u16;
    }
    if width > 0 { *pos = br.pos; }
    freqs[syms_buf[u_cnt - 1] as usize] = (RANS_M - sum) as u16;
    Some(freqs)
}

#[inline(always)]
fn rans_enc_step(state: u32, enc: &EncSym, stage: &mut [u16; 64], lp: &mut usize) -> u32 {
    let need = usize::from(state >= enc.x_max);
    stage[*lp & 63] = state as u16;
    *lp += need;
    let x = if need != 0 { state >> 16 } else { state };
    let q = ((x as u64).wrapping_mul(enc.rcp) >> (enc.rcp_shift & 63)) as u32;
    q.wrapping_shl(RANS_BITS).wrapping_add(x.wrapping_sub(q.wrapping_mul(enc.freq))).wrapping_add(enc.cum)
}

#[inline(always)]
fn finish_words(states: [u32; 8], words: &[u16], out: &mut Vec<u8>) {
    out.push((0..8u8).fold(0u8, |m, k| m | (u8::from(states[k as usize] >= (1 << 24)) << k)));
    for &st in &states {
        out.extend_from_slice(&[st as u8, (st >> 8) as u8, (st >> 16) as u8]);
        if st >= (1 << 24) { out.push((st >> 24) as u8); }
    }
    encode_varint(words.len(), out);
    let base = out.len();
    out.resize(base + words.len() * 2, 0);
    for (dst, &w) in out[base..].chunks_exact_mut(2).zip(words.iter()) {
        let b = w.to_le_bytes();
        dst[0] = b[0];
        dst[1] = b[1];
    }
}

fn encode_8way_core<'a, F: FnMut(usize, usize) -> &'a EncSym>(
    sc: &mut RansScratch, s: usize, r: usize, src0: Option<(&[u8], &[EncSym; 256])>,
    mut sym_at: F, out: &mut Vec<u8>,
) {
    let need = s * 8 + r + 64;
    if sc.enc.len() < need { sc.enc.resize(need, 0); }
    let (mut wp, mut states, mut stage) = (sc.enc.len(), [RANS_L; 8], [0u16; 64]);
    if r > 0 {
        let mut lp = 0usize;
        for k in (0..r).rev() {
            let sym = if let Some((b, t)) = src0 { &t[b[(s << 3) + k] as usize] } else { sym_at(s, k) };
            states[k] = rans_enc_step(states[k], sym, &mut stage, &mut lp);
        }
        wp -= lp;
        for (d, &w) in sc.enc[wp..wp + lp].iter_mut().zip(stage[..lp].iter().rev()) { *d = w; }
    }
    let mut g_end = s;
    while g_end > 0 {
        let (g_start, mut lp) = (g_end.saturating_sub(8), 0usize);
        if let Some((b, t)) = src0 {
            for ch in b[g_start << 3..g_end << 3].rchunks_exact(8) {
                let syms = [
                    t[ch[0] as usize], t[ch[1] as usize], t[ch[2] as usize], t[ch[3] as usize],
                    t[ch[4] as usize], t[ch[5] as usize], t[ch[6] as usize], t[ch[7] as usize],
                ];
                let old = states;
                for k in (0..8usize).rev() {
                    stage[lp & 63] = old[k] as u16;
                    lp += usize::from(old[k] >= syms[k].x_max);
                }
                for k in 0..8usize {
                    let (st, sym) = (old[k], &syms[k]);
                    let x = if st >= sym.x_max { st >> 16 } else { st };
                    let q = ((x as u64).wrapping_mul(sym.rcp) >> (sym.rcp_shift & 63)) as u32;
                    let base = q.wrapping_shl(RANS_BITS).wrapping_add(x.wrapping_sub(q.wrapping_mul(sym.freq)));
                    states[k] = base.wrapping_add(sym.cum);
                }
            }
        } else {
            for g in (g_start..g_end).rev() {
                for k in (0..8usize).rev() { states[k] = rans_enc_step(states[k], sym_at(g, k), &mut stage, &mut lp); }
            }
        }
        wp -= lp;
        for (d, &w) in sc.enc[wp..wp + lp].iter_mut().zip(stage[..lp].iter().rev()) { *d = w; }
        g_end = g_start;
    }
    finish_words(states, &sc.enc[wp..], out);
}

fn unpack_states_and_stream<'a>(wire: &'a [u8], pos: &mut usize) -> Option<([u32; 8], &'a [u8])> {
    let hi_mask = *wire.get(*pos)?;
    *pos += 1;
    let mut states = [0u32; 8];
    for (k, st) in states.iter_mut().enumerate() {
        let s3 = wire.get(*pos..*pos + 3)?;
        *pos += 3;
        let b3 = if (hi_mask & (1u8 << k)) != 0 { let v = *wire.get(*pos)? as u32; *pos += 1; v } else { 0 };
        let s = (s3[0] as u32) | ((s3[1] as u32) << 8) | ((s3[2] as u32) << 16) | (b3 << 24);
        if s < RANS_L || s >= RANS_UPPER { return None; }
        *st = s;
    }
    let blen = read_varint_at(wire, pos)?.checked_mul(2)?;
    let end = pos.checked_add(blen)?;
    let stream = wire.get(*pos..end)?;
    *pos = end;
    Some((states, stream))
}

#[inline(always)]
fn refill_8_u16(states: &mut [u32; 8], win: &[u8; WIN_BYTES], lp: &mut usize) {
    for st in states {
        let p = *lp & 63;
        let w16 = u16::from_le_bytes([win[p], win[p + 1]]) as u32;
        if *st < RANS_L { *st = (*st << 16) | w16; *lp += 2; }
    }
}

#[inline]
fn step_checked(e: u32, state: &mut u32, stream: &[u8], spos: &mut usize) -> Option<u8> {
    let next = ((e >> 20) + 1).wrapping_mul(*state >> RANS_BITS).wrapping_add((e >> 8) & RANS_MASK);
    *state = if next < RANS_L {
        let end = spos.checked_add(2)?;
        let b = stream.get(*spos..end)?;
        *spos = end;
        (next << 16) | (u16::from_le_bytes([b[0], b[1]]) as u32)
    } else { next };
    Some(e as u8)
}

#[inline(always)]
fn pick_ctx<const MODE: u8>(
    sel: &[u8], gs: usize, gi: &mut usize, rem_g: &mut usize, ctxs: &[usize; 8], k: usize, n_ctx: usize,
) -> Option<usize> {
    if MODE == 0 { Some(0) } else if MODE == 1 {
        let t = sel[*gi] as usize;
        *rem_g -= 1;
        if *rem_g == 0 { *gi += 1; *rem_g = gs; }
        Some(t)
    } else if ctxs[k] < n_ctx { Some(ctxs[k]) } else { None }
}

fn decode_8way_core<const MODE: u8>(
    stream: &[u8], mut states: [u32; 8], luts: &[u32], sel: &[u8], gs: usize,
    ctx_map: &[u8; 256], n_ctx: usize, dst: &mut [u8],
) -> bool {
    let (len, q, mut spos, mut step, mut gi, mut rem_g) = (dst.len(), dst.len() >> 3, 0, 0, 0, gs);
    if MODE == 0 && luts.len() < 4096 { return false; }
    let mut ctxs = [if MODE == 2 { ctx_map[0] as usize } else { 0 }; 8];
    while step + 4 <= q && stream.len() - spos >= WIN_BYTES {
        let Ok(win) = <&[u8; WIN_BYTES]>::try_from(&stream[spos..spos + WIN_BYTES]) else { break; };
        let mut lp = 0usize;
        for s_off in 0..4usize {
            let (mut sy, mut w_out) = ([0u8; 8], 0u64);
            for k in 0..8usize {
                let Some(ti) = pick_ctx::<MODE>(sel, gs, &mut gi, &mut rem_g, &ctxs, k, n_ctx) else { return false; };
                let idx = (states[k] & RANS_MASK) as usize;
                let e = if MODE == 0 { luts[idx] } else { luts[(ti << 12) | idx] };
                let sym = e as u8;
                if MODE == 0 { w_out |= (sym as u64) << (k << 3); } else { sy[k] = sym; }
                if MODE == 2 { ctxs[k] = ctx_map[sym as usize] as usize; }
                states[k] = ((e >> 20) + 1).wrapping_mul(states[k] >> RANS_BITS).wrapping_add((e >> 8) & RANS_MASK);
            }
            if MODE == 0 { let off = (step + s_off) << 3; dst[off..off + 8].copy_from_slice(&w_out.to_le_bytes()); }
            else if MODE == 2 { for k in 0..8usize { dst[k * q + step + s_off] = sy[k]; } }
            else { let off = (step + s_off) << 3; dst[off..off + 8].copy_from_slice(&sy); }
            refill_8_u16(&mut states, win, &mut lp);
        }
        spos += lp;
        step += 4;
    }
    let mut idx = step << 3;
    while (MODE == 2 && step < q) || (MODE != 2 && idx < len) {
        for k in 0..if MODE == 2 { 8 } else { (len - idx).min(8) } {
            let Some(ti) = pick_ctx::<MODE>(sel, gs, &mut gi, &mut rem_g, &ctxs, k, n_ctx) else { return false; };
            let li = (states[k] & RANS_MASK) as usize;
            let lut_e = if MODE == 0 { luts[li] } else { luts[(ti << 12) | li] };
            let Some(sym) = step_checked(lut_e, &mut states[k], stream, &mut spos) else { return false; };
            if MODE == 2 { ctxs[k] = ctx_map[sym as usize] as usize; dst[k * q + step] = sym; }
            else { dst[idx + k] = sym; }
        }
        step += 1;
        idx += 8;
    }
    spos == stream.len() && states == [RANS_L; 8]
}

#[inline]
fn with_rollback(out: &mut Vec<u8>, f: impl FnOnce(&mut Vec<u8>, usize) -> Option<usize>) -> Option<usize> {
    let saved = out.len();
    let res = f(out, saved);
    if res.is_none() { out.truncate(saved); }
    res
}

/// Encodes `src` with 0-order 8-way 12-bit rANS (RLE, raw fallback, sparse/dense header).
pub fn encode_rans8_0d(sc: &mut RansScratch, src: &[u8], out: &mut Vec<u8>) {
    if src.is_empty() { return; }
    let first = src[0];
    if src.iter().all(|&b| b == first) { out.extend_from_slice(&[TAG_RLE, first]); return; }
    let counts = count_bytes_4way(src);
    let Some(freqs) = (if src.len() >= 32 { normalize_counts(&counts) } else { None }) else {
        out.push(TAG_RAW); out.extend_from_slice(src); return;
    };
    let (start, enc_tbl) = (out.len(), build_enc_table(&freqs));
    write_freq_table(&freqs, out);
    encode_8way_core(sc, src.len() >> 3, src.len() & 7, Some((src, &enc_tbl)), |_, _| &enc_tbl[0], out);
    if out.len() - start >= 1 + src.len() { out.truncate(start); out.push(TAG_RAW); out.extend_from_slice(src); }
}

/// Decodes `expected_len` bytes produced by [`encode_rans8_0d`], returning bytes consumed.
pub fn decode_rans8_0d(sc: &mut RansScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Option<usize> {
    if expected_len == 0 { return Some(0); }
    with_rollback(out, |out, saved| {
        let tag = *wire.first()?;
        if tag == TAG_RLE {
            out.try_reserve(expected_len).ok()?;
            out.resize(saved + expected_len, *wire.get(1)?);
            return Some(2);
        }
        if tag == TAG_RAW {
            out.extend_from_slice(wire.get(1..1usize.checked_add(expected_len)?)?);
            return Some(1 + expected_len);
        }
        let mut pos = 0usize;
        let freqs = read_freq_table(wire, &mut pos)?;
        let (states, stream) = unpack_states_and_stream(wire, &mut pos)?;
        out.try_reserve(expected_len).ok()?;
        out.resize(saved + expected_len, 0);
        (fill_decode_lut(&mut sc.luts[..4096], &freqs)
            && decode_8way_core::<0>(stream, states, &sc.luts[..4096], &[], 1, &[0; 256], 1, &mut out[saved..]))
            .then_some(pos)
    })
}

fn mtf_pos(mtf: &mut [u8; MAX_GROUPS], s: u8) -> usize {
    let p = mtf.iter().position(|&x| x == s).unwrap_or(0);
    mtf[..=p].rotate_right(1);
    p
}

fn cluster_groups(src: &[u8], gs: usize, k_target: usize) -> Option<(usize, Vec<[u16; 256]>, Vec<u8>, u64)> {
    let (ng, mut sigs) = (src.len().div_ceil(gs), vec![[0u16; 16]; src.len().div_ceil(gs)]);
    let l1 = |a: &[u16; 16], b: &[u16; 16]| (0..16).map(|i| a[i].abs_diff(b[i]) as u32).sum::<u32>();
    for (gi, ch) in src.chunks(gs).enumerate() { for &b in ch { sigs[gi][(b as usize) & 15] += 1; } }
    let (mut seeds, mut min_d) = (vec![0usize], vec![u32::MAX; ng]);
    for _ in 1..k_target {
        let (last, mut best_g, mut best_d) = (*seeds.last()?, 0usize, 0u32);
        for gi in 0..ng {
            min_d[gi] = min_d[gi].min(l1(&sigs[gi], &sigs[last]));
            if min_d[gi] > best_d { best_d = min_d[gi]; best_g = gi; }
        }
        if best_d == 0 { break; }
        seeds.push(best_g);
    }
    let k_init = seeds.len();
    if k_init < 2 { return None; }
    let mut sel: Vec<u8> = (0..ng)
        .map(|gi| seeds.iter().enumerate().min_by_key(|&(_, &sg)| l1(&sigs[gi], &sigs[sg])).map_or(0, |(t, _)| t as u8))
        .collect();
    let (mut counts, mut costs_t) = ([[0u32; 256]; MAX_GROUPS], [[0u16; MAX_GROUPS]; 256]);
    let tally = |sel: &[u8], counts: &mut [[u32; 256]; MAX_GROUPS], kn: usize| {
        for c in &mut counts[..kn] { c.fill(0); }
        for (gi, ch) in src.chunks(gs).enumerate() { for &s in ch { counts[sel[gi] as usize][s as usize] += 1; } }
    };
    tally(&sel, &mut counts, k_init);
    for (t, cnt) in counts[..k_init].iter().enumerate() {
        let lt = log2_q16(cnt.iter().sum::<u32>().saturating_mul(20) + 256);
        for (si, row) in costs_t.iter_mut().enumerate() {
            row[t] = ((lt.saturating_sub(log2_q16(cnt[si].saturating_mul(20) + 1)) + 128) >> 8) as u16;
        }
    }
    for (gi, ch) in src.chunks(gs).enumerate() {
        let mut acc = [0u32; MAX_GROUPS];
        for &s in ch { for t in 0..k_init { acc[t] += costs_t[s as usize][t] as u32; } }
        sel[gi] = (0..k_init).min_by_key(|&t| acc[t]).unwrap_or(0) as u8;
    }
    let (mut used, mut remap, mut k_eff) = (0u8, [0u8; MAX_GROUPS], 0usize);
    for &t in &sel { used |= 1u8 << t; }
    for t in 0..k_init { if (used & (1u8 << t)) != 0 { remap[t] = k_eff as u8; k_eff += 1; } }
    if k_eff < 2 { return None; }
    for s in &mut sel { *s = remap[*s as usize]; }
    tally(&sel, &mut counts, k_eff);
    let (mut fvec, mut bits_q8, mut mtf, mut sbits) = (Vec::with_capacity(k_eff), 16u64 << 8, [0, 1, 2, 3, 4, 5], 0);
    for cnt in &counts[..k_eff] { let f = normalize_counts(cnt)?; bits_q8 += est_table_bits_q8(cnt, &f); fvec.push(f); }
    for &s in &sel { let p = mtf_pos(&mut mtf, s); sbits += if p + 1 == k_eff { p } else { p + 1 }; }
    Some((k_eff, fvec, sel, ((bits_q8 + 128) >> 8) + sbits as u64))
}

/// Encodes `src` with multi-group 8-way rANS + greedy MDL table clustering (`<= 6` tables).
pub fn encode_rans8_groups(
    sc: &mut RansScratch, src: &[u8], group_size: usize, max_groups: usize, out: &mut Vec<u8>,
) {
    let (gs, mk, start) = (if group_size == 0 { 50 } else { group_size }, max_groups.min(MAX_GROUPS), out.len());
    encode_rans8_0d(sc, src, out);
    if mk <= 1 || src.len() < gs * 2 || src.len() < 128 || out.len() - start <= 2 { return; }
    let (ng, mut best, mut prev_k) = (src.len().div_ceil(gs), None::<(usize, Vec<[u16; 256]>, Vec<u8>, u64)>, 0usize);
    for kt in [2usize, 4, 6] {
        let k = kt.min(mk).min(ng);
        if k < 2 || k == prev_k { continue; }
        prev_k = k;
        if let Some(c) = cluster_groups(src, gs, k) {
            if best.as_ref().map_or(true, |b| c.3 < b.3) { best = Some(c); }
        }
    }
    let Some((k_eff, freqs_vec, sel, _)) = best else { return; };
    let mut cand = Vec::with_capacity(out.len() - start);
    cand.push(TAG_GRP_BASE + (k_eff as u8 - 2));
    encode_varint(gs, &mut cand);
    for f in &freqs_vec { write_freq_table(f, &mut cand); }
    let (mut bw, mut mtf) = (BitIo { out: Some(&mut cand), src: &[], pos: 0, acc: 0, bits: 0 }, [0u8, 1, 2, 3, 4, 5]);
    for &s in &sel { let p = mtf_pos(&mut mtf, s); for _ in 0..p { bw.put(1, 1); } if p + 1 < k_eff { bw.put(0, 1); } }
    bw.finish();
    let enc_tbls: Vec<[EncSym; 256]> = freqs_vec.iter().map(build_enc_table).collect();
    let (gs_nz, mut gi, mut rem) = (gs.max(1), (src.len() - 1) / gs.max(1), (src.len() - 1) % gs.max(1));
    encode_8way_core(sc, src.len() >> 3, src.len() & 7, None, |g, k| {
        let tbl = sel[gi] as usize;
        if rem == 0 { gi = gi.saturating_sub(1); rem = gs_nz - 1; } else { rem -= 1; }
        &enc_tbls[tbl][src[(g << 3) + k] as usize]
    }, &mut cand);
    if cand.len() < out.len() - start { out.truncate(start); out.extend_from_slice(&cand); }
}

/// Decodes `expected_len` bytes produced by [`encode_rans8_groups`], returning bytes consumed.
pub fn decode_rans8_groups(
    sc: &mut RansScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>,
) -> Option<usize> {
    if expected_len == 0 { return Some(0); }
    let tag = *wire.first()?;
    if tag < TAG_GRP_BASE || tag > TAG_GRP_BASE + 4 { return decode_rans8_0d(sc, wire, expected_len, out); }
    with_rollback(out, |out, saved| {
        let (k_eff, mut pos) = ((tag - TAG_GRP_BASE) as usize + 2, 1usize);
        let gs = read_varint_at(wire, &mut pos)?;
        if gs == 0 { return None; }
        let mut freqs_buf = [[0u16; 256]; MAX_GROUPS];
        for f in &mut freqs_buf[..k_eff] { *f = read_freq_table(wire, &mut pos)?; }
        let ng = expected_len.div_ceil(gs);
        if ng.div_ceil(8) > wire.len().saturating_sub(pos) { return None; }
        out.try_reserve(expected_len).ok()?;
        out.resize(saved + expected_len, 0);
        sc.sel.clear();
        sc.sel.resize(ng, 0);
        let (mut br, mut mtf) = (BitIo { out: None, src: wire, pos, acc: 0, bits: 0 }, [0u8, 1, 2, 3, 4, 5]);
        for gi in 0..ng {
            let mut p = 0usize;
            while p + 1 < k_eff && br.get(1)? != 0 { p += 1; }
            sc.sel[gi] = mtf[p];
            mtf[..=p].rotate_right(1);
        }
        pos = br.pos;
        let (states, stream) = unpack_states_and_stream(wire, &mut pos)?;
        for (t, f) in freqs_buf[..k_eff].iter().enumerate() {
            if !fill_decode_lut(&mut sc.luts[t << 12..(t + 1) << 12], f) { return None; }
        }
        let RansScratch { luts, sel, .. } = &*sc;
        decode_8way_core::<1>(stream, states, &luts[..k_eff << 12], sel, gs, &[0; 256], k_eff, &mut out[saved..])
            .then_some(pos)
    })
}

/// Encodes `src` using adaptive 16-context Order-1 8-way rANS (with 0-order fallback).
pub fn encode_rans8_o1(sc: &mut RansScratch, src: &[u8], out: &mut Vec<u8>) {
    let start = out.len();
    encode_rans8_0d(sc, src, out);
    if src.len() < 128 || out.len() - start <= 2 { return; }
    let (q, mut hist0) = (src.len() >> 3, [0u32; 256]);
    for &b in &src[..q * 8] { hist0[b as usize] += 1; }
    let (mut top15, mut used, mut map_t15) = ([0u8; 15], [false; 256], [15u8; 256]);
    for (i, slot) in top15.iter_mut().enumerate() {
        let b = (0..256).filter(|&j| !used[j]).max_by_key(|&j| hist0[j]).unwrap_or(0);
        used[b] = true;
        *slot = b as u8;
        map_t15[b] = i as u8;
    }
    let mut raw_t15 = vec![[0u32; 256]; O1_CTX_MAX];
    for k in 0..8usize {
        let mut p = 0u8;
        for &b in &src[k * q..(k + 1) * q] { raw_t15[map_t15[p as usize] as usize][b as usize] += 1; p = b; }
    }
    let (mut mask, mut freqs, mut est_bits_q8) = (0u16, vec![[0u16; 256]; O1_CTX_MAX], (54u64 * 8) << 8);
    for c in 0..O1_CTX_MAX {
        if let Some(f) = normalize_counts(&raw_t15[c]) {
            mask |= 1u16 << c;
            est_bits_q8 += est_table_bits_q8(&raw_t15[c], &f);
            freqs[c] = f;
        }
    }
    if ((est_bits_q8 + 128) >> 11) >= (out.len() - start + 32) as u64 { return; }
    let mut cand = Vec::with_capacity(out.len() - start);
    cand.push(TAG_O1_T15);
    cand.extend_from_slice(&top15);
    cand.extend_from_slice(&mask.to_le_bytes());
    let mut enc_tbls = vec![[EncSym::default(); 256]; O1_CTX_MAX];
    for c in 0..O1_CTX_MAX {
        if (mask & (1u16 << c)) != 0 {
            write_freq_table(&freqs[c], &mut cand);
            enc_tbls[c] = build_enc_table(&freqs[c]);
        }
    }
    encode_8way_core(sc, q, 0, None, |step, k| {
        let prev = if step == 0 { 0u8 } else { src[k * q + step - 1] };
        &enc_tbls[map_t15[prev as usize] as usize][src[k * q + step] as usize]
    }, &mut cand);
    cand.extend_from_slice(&src[q * 8..]);
    if cand.len() < out.len() - start { out.truncate(start); out.extend_from_slice(&cand); }
}

/// Decodes `expected_len` bytes produced by [`encode_rans8_o1`], returning bytes consumed.
pub fn decode_rans8_o1(
    sc: &mut RansScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>,
) -> Option<usize> {
    if expected_len == 0 { return Some(0); }
    if *wire.first()? != TAG_O1_T15 { return decode_rans8_0d(sc, wire, expected_len, out); }
    if expected_len < 128 { return None; }
    with_rollback(out, |out, saved| {
        let mut ctx_map = [15u8; 256];
        for (i, &b) in wire.get(1..16)?.iter().enumerate().rev() { ctx_map[b as usize] = i as u8; }
        let mask_b = wire.get(16..18)?;
        let (mask, mut pos) = (u16::from_le_bytes([mask_b[0], mask_b[1]]), 18usize);
        if mask == 0 { return None; }
        let (mut freqs_list, mut dense) = (Vec::with_capacity(O1_CTX_MAX), [0u8; O1_CTX_MAX]);
        for c in 0..O1_CTX_MAX {
            if (mask & (1u16 << c)) != 0 {
                dense[c] = freqs_list.len() as u8;
                freqs_list.push(read_freq_table(wire, &mut pos)?);
            }
        }
        for e in &mut ctx_map { let c = *e as usize; *e = if (mask & (1u16 << c)) != 0 { dense[c] } else { 0xFF }; }
        let (states, stream) = unpack_states_and_stream(wire, &mut pos)?;
        let (q, tail_len) = (expected_len >> 3, expected_len & 7);
        let tail = wire.get(pos..pos.checked_add(tail_len)?)?;
        pos += tail_len;
        out.try_reserve(expected_len).ok()?;
        out.resize(saved + expected_len, 0);
        for (i, f) in freqs_list.iter().enumerate() {
            if !fill_decode_lut(&mut sc.luts[i << 12..(i + 1) << 12], f) { return None; }
        }
        let (body, tail_out) = out[saved..].split_at_mut(q * 8);
        tail_out.copy_from_slice(tail);
        let n_ctx = freqs_list.len();
        decode_8way_core::<2>(stream, states, &sc.luts[..n_ctx << 12], &[], 1, &ctx_map, n_ctx, body)
            .then_some(pos)
    })
}
