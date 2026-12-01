#![forbid(unsafe_code)]
//! Persistent 4 MiB LZ77, L1-hot VPN packet LZ77, and 2D/stride filter block codec.

use alloc::vec;
use alloc::vec::Vec;
use core::mem::{swap, take};

use super::filters::{
    encode_perm16, is_incompressible_fast, load32, load64, mhash, msum16, multiset_eq16,
    perm16_fast_gate, probe_stride_entropy, run_filter_into, FILTER_DELTA1, FILTER_DELTA_S,
    FILTER_NONE,
};
use super::rans8::{
    decode_rans8_0d, decode_rans8_groups, decode_rans8_o1, decode_varint, encode_rans8_0d,
    encode_rans8_groups, encode_rans8_o1, encode_varint, RansScratch,
};

const FLAG_RAW: u8 = 0x07;
const FLAG_PURE: u8 = 0x08;
const FLAG_ALT: u8 = 0x10;
const FLAG_OFF_EX: u8 = 0x20;
const FLAG_EXT_LEN: u8 = 0x40;
const FLAG_PERM16: u8 = 0x80;
const MAX_DICT: usize = 4 * 1024 * 1024;
const MAX_MATCH: usize = 262_144;
const HASH_MUL: u64 = 0x9e37_79b9_7f4a_7c15;
const CHAIN_MASK: usize = (1 << 19) - 1;
const INIT_REPS: [u32; 4] = [1, 16, 32, 64];

/// Persistent sliding-window LZ77 state with an L1-hot packet hash table (`0` memset per packet).
pub struct StreamLzState {
    pkt_h4: Vec<u32>,
    pkt_gen: u32,
    fast_h4: Vec<u64>,
    fast_h6: Vec<u64>,
    chain_head: Vec<u32>,
    chain_prev: Vec<u32>,
    base_pos: u32,
    min_valid: u32,
    max_pos_used: u32,
    expected_stream_base: usize,
    has_stream: bool,
}

impl Default for StreamLzState {
    fn default() -> Self { Self::new() }
}

impl StreamLzState {
    /// Creates an initialized LZ77 state with L1-resident packet table and lazy stream tables.
    pub fn new() -> Self {
        Self {
            pkt_h4: vec![0u32; 2048],
            pkt_gen: 1,
            fast_h4: Vec::new(),
            fast_h6: Vec::new(),
            chain_head: Vec::new(),
            chain_prev: Vec::new(),
            base_pos: 1,
            min_valid: 1,
            max_pos_used: 1,
            expected_stream_base: 0,
            has_stream: false,
        }
    }
    /// Resets stream hash tables and cursor state.
    pub fn reset(&mut self) {
        self.fast_h4.fill(0);
        self.fast_h6.fill(0);
        self.chain_head.fill(0);
        self.chain_prev.fill(0);
        self.base_pos = 1;
        self.min_valid = 1;
        self.max_pos_used = 1;
        self.expected_stream_base = 0;
        self.has_stream = false;
    }
    fn ensure_fast(&mut self) {
        if self.fast_h4.len() != (1 << 14) { self.fast_h4.resize(1 << 14, 0); }
        if self.fast_h6.len() != (1 << 15) { self.fast_h6.resize(1 << 15, 0); }
    }
    fn ensure_chains(&mut self) {
        if self.chain_head.len() != (1 << 16) { self.chain_head.resize(1 << 16, 0); }
        if self.chain_prev.len() != CHAIN_MASK + 1 { self.chain_prev.resize(CHAIN_MASK + 1, 0); }
    }
    #[inline(always)]
    fn next_pkt_gen(&mut self) -> u32 {
        self.pkt_gen = self.pkt_gen.wrapping_add(1);
        if self.pkt_gen >= 0xFFFF {
            self.pkt_h4.fill(0);
            self.pkt_gen = 1;
        }
        self.pkt_gen << 16
    }
}

/// Reusable scratch buffers for `stride_lz` encoding and decoding.
#[derive(Default)]
pub struct LzScratch {
    pub(crate) rans: RansScratch,
    mset: Vec<[(u32, u32); 2]>,
    fvec: Vec<u8>,
    st: [Vec<u8>; 4],
    off_b: Vec<u8>,
    op_b: Vec<u8>,
    lit_enc: Vec<u8>,
    tmp: Vec<u8>,
    dec: [Vec<u8>; 6],
    dec_res: Vec<u8>,
}

impl LzScratch {
    /// Creates an empty reusable `LzScratch`.
    pub fn new() -> Self { Self::default() }
}

#[inline(always)] fn r_var(b: &[u8], p: &mut usize) -> Option<usize> {
    let (v, u) = decode_varint(b.get(*p..)?)?;
    *p += u;
    Some(v)
}
#[inline(always)] fn h4(v: u32, b: u32) -> usize { ((v as u64).wrapping_mul(HASH_MUL) >> (64 - b)) as usize }
#[inline(always)] fn h6(v: u64, b: u32) -> usize { (((v & 0xFFFF_FFFF_FFFF).wrapping_mul(HASH_MUL)) >> (64 - b)) as usize }

#[inline(always)]
fn lcp(a: &[u8], ao: usize, b: &[u8], bo: usize, lim: usize) -> usize {
    let mut k = 0usize;
    while k + 8 <= lim {
        let d = load64(a, ao + k) ^ load64(b, bo + k);
        if d != 0 { return k + (d.trailing_zeros() >> 3) as usize; }
        k += 8;
    }
    while k < lim && a[ao + k] == b[bo + k] { k += 1; }
    k
}

#[inline(always)]
fn lcp_dict(dict: &[u8], idx: usize, work: &[u8], p: usize, ml: usize) -> usize {
    let (avail, l1) = (dict.len() - idx, lcp(dict, idx, work, p, ml.min(dict.len() - idx)));
    if l1 == avail && l1 < ml { l1 + lcp(work, 0, work, p + l1, ml - l1) } else { l1 }
}

#[inline(always)]
fn match_at_dist(work: &[u8], dict: &[u8], p: usize, d: usize, v32: u32, max_len: usize, rep: bool) -> usize {
    let dlen = dict.len();
    if d == 0 || d > p + dlen || d > MAX_DICT { return 0; }
    if d <= p {
        let ok = if rep { ((load32(work, p - d) ^ v32) & 0xff_ffff) == 0 } else { load32(work, p - d) == v32 };
        if !ok { 0 } else if rep { 3 + lcp(work, p - d + 3, work, p + 3, max_len - 3) }
        else { 4 + lcp(work, p - d + 4, work, p + 4, max_len - 4) }
    } else {
        let (idx, min_k) = (dlen - (d - p), if rep { 3 } else { 4 });
        if idx + min_k > dlen || work[p..p + min_k] != dict[idx..idx + min_k] { return 0; }
        let l = lcp_dict(dict, idx, work, p, max_len);
        if l >= min_k { l } else { 0 }
    }
}

#[inline(always)]
fn extend_back(work: &[u8], dict: &[u8], mut q: usize, anc: usize, dist: usize, mut ml: usize) -> (usize, usize) {
    let (src, mut cp) = if dist <= q { (work, q - dist) }
        else if dist <= q + dict.len() { (dict, dict.len() - (dist - q)) } else { return (ml, 0); };
    let mut bk = 0usize;
    while q > anc && cp > 0 && work[q - 1] == src[cp - 1] && ml < MAX_MATCH { q -= 1; cp -= 1; ml += 1; bk += 1; }
    (ml, bk)
}

#[inline(always)]
fn encode_offset(dist: u32, reps: &mut [u32; 4], bw: &mut super::filters::BitIo<'_>) -> u8 {
    for i in 0..4 { if dist == reps[i] { if i > 0 { reps[..=i].rotate_right(1); } return i as u8; } }
    reps.rotate_right(1);
    reps[0] = dist;
    let dm1 = dist - 1;
    if dm1 < 4 { 4 + dm1 as u8 } else {
        let (msb, eb) = (dm1.ilog2(), dm1.ilog2() - 1);
        bw.write_bits((dm1 & ((1u32 << eb) - 1)) as u64, eb);
        8 + (((msb - 2) << 1) | ((dm1 >> eb) & 1)) as u8
    }
}

#[inline(always)]
fn decode_new_offset(oc: u8, br: &mut super::filters::BitIo<'_>) -> Option<usize> {
    if oc < 8 { return Some((oc - 4) as usize + 1); }
    let (slot, msb) = ((oc - 8) as u32, ((oc - 8) as u32 >> 1) + 2);
    if msb > 24 { return None; }
    Some((((2 + (slot & 1)) << (msb - 1)) + (br.read_bits(msb - 1)? as u32) + 1) as usize)
}

#[inline(always)]
fn put_fast(st: &mut StreamLzState, w: &[u8], p: usize, base: u32) {
    let (v64, vp) = (load64(w, p), (base + p as u32) as u64);
    let ent = ((v64 as u32 as u64) << 32) | vp;
    st.fast_h4[h4(v64 as u32, 14)] = ent;
    st.fast_h6[h6(v64, 15)] = ent;
}

#[inline(always)]
fn insert_chain(lz: &mut StreamLzState, work: &[u8], p: usize) {
    let (vp, h) = (lz.base_pos + p as u32, h4(load32(work, p), 16));
    lz.chain_prev[vp as usize & CHAIN_MASK] = lz.chain_head[h];
    lz.chain_head[h] = vp;
}

fn seed_window(st: &mut StreamLzState, buf: &[u8], max_mode: bool) {
    for i in 0..buf.len().saturating_sub(3) {
        if max_mode { insert_chain(st, buf, i); } else {
            let (vp, v32) = (st.base_pos + i as u32, load32(buf, i));
            let ent = ((v32 as u64) << 32) | (vp as u64);
            st.fast_h4[h4(v32, 14)] = ent;
            if i + 8 <= buf.len() { st.fast_h6[h6(load64(buf, i), 15)] = ent; }
        }
    }
    st.base_pos += buf.len() as u32;
}

fn sync_stream_state(st: &mut StreamLzState, dict: &[u8], base: usize, n: usize, max_mode: bool, sparse: bool) {
    if max_mode { st.ensure_chains(); } else { st.ensure_fast(); }
    if sparse {
        if max_mode { st.chain_head.fill(0); } else { st.fast_h4.fill(0); st.fast_h6.fill(0); }
        st.base_pos = 1; st.min_valid = 1; st.has_stream = false;
        return;
    }
    let dlen = dict.len();
    if st.has_stream && base >= st.expected_stream_base && (base - st.expected_stream_base) <= dlen {
        let gap = base - st.expected_stream_base;
        if (st.max_pos_used as usize) + gap + n < 0x7000_0000 {
            st.base_pos = st.max_pos_used;
            if gap > 0 && dlen >= gap { seed_window(st, &dict[dlen - gap..], max_mode); }
            st.max_pos_used = st.base_pos + n as u32;
            st.expected_stream_base = base + n;
            return;
        }
    }
    if (st.max_pos_used as usize) + dlen + n + 4 >= 0x7000_0000 { st.reset(); }
    st.min_valid = st.max_pos_used + 1;
    st.base_pos = st.min_valid;
    if dlen >= 4 { seed_window(st, dict, max_mode); } else { st.base_pos += dlen as u32; }
    st.max_pos_used = st.base_pos + n as u32;
    st.expected_stream_base = base + n;
    st.has_stream = true;
}

#[inline(always)]
fn emit_seq(
    work: &[u8], anc: usize, q_eff: usize, len: usize, dist: u32, p16_kind: u8,
    reps: &mut [u32; 4], st: &mut [Vec<u8>; 4],
    obw: &mut super::filters::BitIo<'_>, opw: &mut super::filters::BitIo<'_>,
) {
    let ll = q_eff - anc;
    st[3].extend_from_slice(&work[anc..q_eff]);
    let ll4 = if ll < 15 { ll as u8 } else { encode_varint(ll - 15, &mut st[2]); 15 };
    let ml4 = if p16_kind == 1 { 14 } else if p16_kind == 2 {
        let mut cur = [0u8; 16];
        cur.copy_from_slice(&work[q_eff..q_eff + 16]);
        let r = &work[q_eff - dist as usize..q_eff - dist as usize + 16];
        let _ = encode_perm16(Some(opw), None, r, &mut cur);
        15
    } else if len < 16 { (len - 3) as u8 } else { encode_varint(len - 16, &mut st[2]); 13 };
    st[0].push((ll4 << 4) | ml4);
    st[1].push(encode_offset(dist, reps, obw));
}

/// Ultra-fast L1-hot single-pass LZ77 for VPN packets `<= 4096 B` (`0` table memset).
fn lz_fast_pkt(
    lz: &mut StreamLzState, work: &[u8], st: &mut [Vec<u8>; 4],
    obw: &mut super::filters::BitIo<'_>, opw: &mut super::filters::BitIo<'_>,
) {
    let (n, limit, gen) = (work.len(), work.len().saturating_sub(7), lz.next_pkt_gen());
    let (mut reps, mut anc, mut p, mut miss) = (INIT_REPS, 0usize, 0usize, 0usize);
    while p < limit {
        let v32 = load32(work, p);
        let idx = h4(v32, 11);
        let prev = lz.pkt_h4[idx];
        lz.pkt_h4[idx] = gen | (p as u32);
        let max_len = n - p;
        let (mut ml, mut dist) = (0usize, 0u32);
        let r0 = reps[0] as usize;
        if r0 <= p && ((load32(work, p - r0) ^ v32) & 0xff_ffff) == 0 {
            ml = 3 + lcp(work, p - r0 + 3, work, p + 3, max_len - 3);
            dist = reps[0];
        }
        if ml < 12 && (prev & 0xFFFF_0000) == gen {
            let cp = (prev & 0xFFFF) as usize;
            if cp < p && load32(work, cp) == v32 {
                let l = 4 + lcp(work, cp + 4, work, p + 4, max_len - 4);
                if l > ml + usize::from(ml > 0) {
                    ml = l;
                    dist = (p - cp) as u32;
                }
            }
        }
        if ml == 0 {
            p += 1 + (miss >> 5);
            miss += 1;
            continue;
        }
        let mut q = p;
        let mut cp = p - dist as usize;
        while q > anc && cp > 0 && work[q - 1] == work[cp - 1] { q -= 1; cp -= 1; ml += 1; }
        miss = 0;
        emit_seq(work, anc, q, ml, dist, 0, &mut reps, st, obw, opw);
        anc = q + ml;
        if p + 2 < anc.min(limit) {
            let r = anc.saturating_sub(2);
            if r > p && r < limit { lz.pkt_h4[h4(load32(work, r), 11)] = gen | (r as u32); }
        }
        p = anc;
    }
    if anc < n { st[3].extend_from_slice(&work[anc..]); }
}

#[inline(always)]
fn eval_cand(w: &[u8], d: &[u8], p: usize, ent: u64, cvp: u32, mv: u32, v32: u32, max_l: usize) -> (usize, u32) {
    let vp = ent as u32;
    if (ent >> 32) as u32 != v32 || vp < mv || vp >= cvp { return (0, 0); }
    let dist = (cvp - vp) as usize;
    let l = match_at_dist(w, d, p, dist, v32, max_l, false);
    if l >= if dist < 65_536 { 4 } else if dist < 524_288 { 5 } else { 6 } { (l, dist as u32) } else { (0, 0) }
}

#[inline(always)]
fn beats_fast(ml: usize, dist: u32, is_rep: bool, nl: usize, nd: u32, ex: i32) -> bool {
    ml == 0 || ((nl as i32) - (ml as i32)) * 6 > ex + if is_rep { 11 + nd.max(1).ilog2() as i32 }
        else { nd.max(1).ilog2() as i32 - dist.max(1).ilog2() as i32 }
}

fn lz_fast_stream(
    lz: &mut StreamLzState, work: &[u8], dict: &[u8], st: &mut [Vec<u8>; 4],
    obw: &mut super::filters::BitIo<'_>, opw: &mut super::filters::BitIo<'_>, h0_q16: u32,
) -> bool {
    let (n, limit, base_pos, min_v) = (work.len(), work.len() - 7, lz.base_pos, lz.min_valid);
    let (mut reps, mut anc, mut p, mut checked, mut miss) = (INIT_REPS, 0usize, 0usize, false, 0usize);
    let (chk_at, chk_lits) = if n <= 65_536 { (4096, 3200) } else { (16_384, 14_000) };
    while p < limit {
        if !checked && p >= chk_at && h0_q16 < 260_000 {
            checked = true;
            if st[3].len() + (p - anc) >= chk_lits
                || (n <= 65_536 && st[0].len() * 2 + st[3].len() + (p - anc) >= 3400)
            { return true; }
        }
        let (v64, cur_vp, max_len) = (load64(work, p), base_pos + p as u32, (n - p).min(MAX_MATCH));
        let (v32, cur_ent) = (v64 as u32, ((v64 as u32 as u64) << 32) | (cur_vp as u64));
        let (i4, i6) = (h4(v32, 14), h6(v64, 15));
        let (e4, e6) = (lz.fast_h4[i4], lz.fast_h6[i6]);
        lz.fast_h4[i4] = cur_ent;
        lz.fast_h6[i6] = cur_ent;
        let (mut ml, mut dist, mut is_rep) = (0usize, 0u32, false);
        let l0 = match_at_dist(work, dict, p, reps[0] as usize, v32, max_len, true);
        if l0 >= 3 { (ml, dist, is_rep) = (l0, reps[0], true); }
        let r1 = reps[1] as usize;
        if ml < 8 && r1 <= p && ((load32(work, p - r1) ^ v32) & 0xff_ffff) == 0 {
            let l1 = 3 + lcp(work, p - r1 + 3, work, p + 3, max_len - 3);
            if l1 > ml { (ml, dist, is_rep) = (l1, reps[1], true); }
        }
        if ml < 16 {
            let (l6, d6) = eval_cand(work, dict, p, e6, cur_vp, min_v, v32, max_len);
            if l6 > 0 && beats_fast(ml, dist, is_rep, l6, d6, 0) { (ml, dist, is_rep) = (l6, d6, false); }
        }
        if ml < 12 {
            let (l4, d4) = eval_cand(work, dict, p, e4, cur_vp, min_v, v32, max_len);
            if (l4 >= 5 || (l4 > 0 && d4 < 16_384)) && beats_fast(ml, dist, is_rep, l4, d4, 0) {
                (ml, dist, is_rep) = (l4, d4, false);
            }
        }
        if ml == 0 { p += 1 + (miss >> 6); miss += 1; continue; }
        let mut q = p;
        if ml < 12 && q + 1 < limit {
            let nv64 = load64(work, q + 1);
            let (nl, nd) = eval_cand(work, dict, q + 1, lz.fast_h6[h6(nv64, 15)], cur_vp + 1, min_v, nv64 as u32, max_len - 1);
            if nl > ml && beats_fast(ml, dist, is_rep, nl, nd, 6) { (ml, dist, q) = (nl, nd, q + 1); }
        }
        let (ml_ex, bk) = extend_back(work, dict, q, anc, dist as usize, ml);
        q -= bk; ml = ml_ex; miss = 0;
        emit_seq(work, anc, q, ml, dist, 0, &mut reps, st, obw, opw);
        anc = q + ml;
        if p + 2 < anc.min(limit) {
            for r in [p + 2, (p + anc) >> 1, anc.saturating_sub(2)] {
                if r > p && r < limit { put_fast(lz, work, r, base_pos); }
            }
        }
        p = anc;
    }
    if anc < n { st[3].extend_from_slice(&work[anc..]); }
    false
}

#[derive(Clone, Copy)]
struct MatchCand { score: i32, dist: u32, len: usize, back: usize, p16_kind: u8 }
impl MatchCand {
    const NONE: Self = Self { score: 0, dist: 0, len: 0, back: 0, p16_kind: 0 };
    #[inline(always)] fn set(&mut self, score: i32, dist: u32, len: usize, back: usize, p16_kind: u8) {
        if score > self.score || (score == self.score && len > self.len) {
            *self = Self { score, dist, len, back, p16_kind };
        }
    }
}

#[inline(always)]
fn score_exact(len: usize, dist: u32, is_rep: bool, sparse: bool) -> i32 {
    (len as i32) * 6 - if is_rep { 4 } else { (if sparse { 10 } else { 15 }) + dist.max(1).ilog2() as i32 }
}

fn find_best_max(
    lz: &StreamLzState, mset: &[[(u32, u32); 2]], work: &[u8], dict: &[u8], p: usize, anc: usize,
    reps: &[u32; 4], sparse: bool, stride: usize, p16_lim: usize,
) -> MatchCand {
    let max_len = (work.len() - p).min(MAX_MATCH);
    if max_len < 4 { return MatchCand::NONE; }
    let (v32, dlen, mut best) = (load32(work, p), dict.len(), MatchCand::NONE);
    let cands = [reps[0], reps[1], reps[2], reps[3], stride as u32, (stride * 2) as u32, (stride * 16) as u32, (stride * 32) as u32];
    for (ci, &rd) in cands[..if sparse && stride >= 2 { 8 } else { 4 }].iter().enumerate() {
        let l = match_at_dist(work, dict, p, rd as usize, v32, max_len, true);
        if l >= 3 { best.set(score_exact(l, rd, ci < 4, sparse), rd, l, 0, 0); }
    }
    let (cur_vp, mut vp, mut steps) = (lz.base_pos + p as u32, lz.chain_head[h4(v32, 16)], 0usize);
    while vp >= lz.min_valid && vp < cur_vp && steps < 16 {
        let dist = (cur_vp - vp) as usize;
        if dist > p + dlen || dist > MAX_DICT { break; }
        let (l, back) = if dist <= p {
            let cp = p - dist;
            if load32(work, cp) == v32 && (best.len < 4 || best.len >= max_len || work[cp + best.len] == work[p + best.len]) {
                (4 + lcp(work, cp + 4, work, p + 4, max_len - 4), 0usize)
            } else { (0, 0) }
        } else if !sparse {
            let l0 = match_at_dist(work, dict, p, dist, v32, max_len, false);
            if l0 >= 4 { extend_back(work, dict, p, anc, dist, l0) } else { (0, 0) }
        } else { (0, 0) };
        if l >= if dist < 65_536 { 4 } else if dist < 262_144 { 5 } else { 6 } {
            best.set(score_exact(l, dist as u32, false, sparse) + (back as i32) * 6, dist as u32, l, back, 0);
            if best.len >= 64 { break; }
        }
        let prev = lz.chain_prev[vp as usize & CHAIN_MASK];
        if prev >= vp { break; }
        vp = prev;
        steps += 1;
    }
    if p < p16_lim && best.len < 16 {
        let (bk, tg) = mhash(msum16(&work[p..]), 51);
        for &(cp_u32, old_tg) in &mset[bk] {
            let cp = cp_u32 as usize;
            if old_tg != tg || cp + 16 > p || p - cp > (1 << 20) { continue; }
            let (r, c) = (&work[cp..cp + 16], &work[p..p + 16]);
            if r != c && multiset_eq16(r, c) {
                let sw = load64(r, 0) == load64(c, 8) && load64(r, 8) == load64(c, 0);
                best.set(if sw { 68 } else { 32 }, (p - cp) as u32, 16, 0, if sw { 1 } else { 2 });
                break;
            }
        }
    }
    best
}

fn write_pure(sc: &mut RansScratch, work: &[u8], tag: u8, stride: usize, out: &mut Vec<u8>) {
    out.push(tag | FLAG_PURE);
    if tag >= 2 { encode_varint(stride, out); }
    encode_rans8_0d(sc, work, out);
}

/// Encodes `src` using Stride Filter + Persistent 4 MiB LZ77 / L1-hot Packet LZ + Perm16.
pub fn encode_stride_lz_block(
    state: &mut StreamLzState, sc: &mut LzScratch, src: &[u8], dict: &[u8], stream_base: usize,
    fast_mode: bool, enable_perm16: bool, pre_probe: Option<(u8, u16, u32)>, out: &mut Vec<u8>,
) {
    let (start_len, n) = (out.len(), src.len());
    let (tag, stride_u16, h0) = if let Some(p) = pre_probe {
        p
    } else if n == 0 || is_incompressible_fast(src) {
        (0, 0, u32::MAX)
    } else if fast_mode && n <= 4096 && dict.is_empty() {
        (FILTER_NONE, 0, 300_000)
    } else {
        probe_stride_entropy(src)
    };
    if n == 0 || (tag == FILTER_NONE && h0 > 514_457) {
        out.push(FLAG_RAW);
        out.extend_from_slice(src);
        return;
    }
    let (stride, sparse) = (stride_u16 as usize, tag != FILTER_NONE);
    let active_dict = if !sparse { &dict[dict.len().saturating_sub(MAX_DICT)..] } else { &[] };
    sc.fvec.clear();
    for v in &mut sc.st { v.clear(); }
    let LzScratch { rans, mset, fvec, st, off_b, op_b, lit_enc, tmp, .. } = sc;
    let work: &[u8] = if sparse { run_filter_into(src, tag, stride, false, fvec); fvec } else { src };
    let use_p16 = enable_perm16 && !sparse && !(fast_mode && n <= 4096) && perm16_fast_gate(work);
    let (mut obw, mut opw) = (
        super::filters::BitIo::with_buf(&[], take(off_b)),
        super::filters::BitIo::with_buf(&[], take(op_b)),
    );
    let mut aborted_iid = false;
    if n < 16 {
        st[3].extend_from_slice(work);
    } else if fast_mode && !sparse && n <= 4096 && active_dict.is_empty() && !use_p16 {
        lz_fast_pkt(state, work, st, &mut obw, &mut opw);
    } else if fast_mode && !use_p16 && (!sparse || tag == FILTER_DELTA1 || tag == FILTER_DELTA_S) {
        sync_stream_state(state, active_dict, stream_base, n, false, sparse);
        aborted_iid = lz_fast_stream(state, work, active_dict, st, &mut obw, &mut opw, h0);
    } else {
        sync_stream_state(state, active_dict, stream_base, n, true, sparse);
        if use_p16 { if mset.len() != 8192 { mset.resize(8192, [(0, 0); 2]); } else { mset.fill([(0, 0); 2]); } }
        let (limit, p16_lim) = (n - 7, if use_p16 { n - 15 } else { 0 });
        let (chk_at, chk_lits) = if n <= 65_536 { (4096, 3200) } else { (16_384, 14_000) };
        let (mut reps, mut anc, mut p, mut checked) = (INIT_REPS, 0usize, 0usize, false);
        while p < limit {
            if !sparse && !checked && p >= chk_at && h0 < 260_000 {
                checked = true;
                if st[3].len() + (p - anc) >= chk_lits { aborted_iid = true; break; }
            }
            let mut best = find_best_max(state, mset, work, active_dict, p, anc, &reps, sparse, stride, p16_lim);
            insert_chain(state, work, p);
            if p < p16_lim {
                let (bk, tg) = mhash(msum16(&work[p..]), 51);
                let bkt = &mut mset[bk];
                if bkt[0].1 == tg && (p as u32).wrapping_sub(bkt[0].0) < 16 { bkt[1] = (p as u32, tg); }
                else { bkt[1] = bkt[0]; bkt[0] = (p as u32, tg); }
            }
            if best.score <= 0 { p += 1; continue; }
            let mut q = p;
            if best.p16_kind == 0 && best.back == 0 && best.len < 48 && q + 1 < limit {
                let nxt = find_best_max(state, mset, work, active_dict, q + 1, anc, &reps, sparse, stride, p16_lim);
                if nxt.score > best.score + 6 { best = nxt; q += 1; }
            }
            let end = q - best.back + best.len;
            emit_seq(work, anc, q - best.back, best.len, best.dist, best.p16_kind, &mut reps, st, &mut obw, &mut opw);
            for r in (p + 1..end.min(limit)).step_by(if best.len > 24 { 2 } else { 1 }) { insert_chain(state, work, r); }
            anc = end;
            p = end;
        }
        if !aborted_iid && anc < n { st[3].extend_from_slice(&work[anc..]); }
        if sparse { state.has_stream = false; }
    }
    *off_b = obw.finish();
    *op_b = opw.finish();
    let ([toks, ocs, ex, lits], off_ex, op_slice) = (st, off_b.as_slice(), op_b.as_slice());
    if aborted_iid || toks.is_empty() {
        write_pure(rans, work, tag, stride, out);
    } else {
        let mut flags = tag | if !off_ex.is_empty() { FLAG_OFF_EX } else { 0 }
            | if !ex.is_empty() { FLAG_EXT_LEN } else { 0 } | if !op_slice.is_empty() { FLAG_PERM16 } else { 0 };
        let packed = toks.len() < 2048 && lits.len() < 4096;
        lit_enc.clear();
        if packed {
            flags |= FLAG_ALT;
        } else if !lits.is_empty() {
            encode_rans8_0d(rans, lits, lit_enc);
            if !fast_mode && lits.len() >= 1024 {
                tmp.clear();
                encode_rans8_o1(rans, lits, tmp);
                if tmp.len() < lit_enc.len() { flags |= FLAG_ALT; swap(lit_enc, tmp); }
            }
        }
        out.push(flags);
        if tag >= 2 { encode_varint(stride, out); }
        encode_varint(toks.len(), out);
        encode_varint(lits.len(), out);
        if packed {
            tmp.clear();
            for s in [off_ex, ex, op_slice] { if !s.is_empty() { encode_varint(s.len(), out); } }
            for s in [toks.as_slice(), ocs.as_slice(), off_ex, ex, op_slice, lits.as_slice()] {
                tmp.extend_from_slice(s);
            }
            if fast_mode { encode_rans8_0d(rans, tmp, out); } else { encode_rans8_groups(rans, tmp, 56, 6, out); }
        } else {
            encode_rans8_0d(rans, toks, out);
            encode_rans8_0d(rans, ocs, out);
            for (i, s) in [off_ex, ex, op_slice].into_iter().enumerate() {
                if !s.is_empty() {
                    encode_varint(s.len(), out);
                    if fast_mode && i == 0 { out.push(0xF1); out.extend_from_slice(s); }
                    else { encode_rans8_0d(rans, s, out); }
                }
            }
            out.extend_from_slice(lit_enc);
        }
        if !fast_mode && lits.len() * 8 >= n * 7 {
            tmp.clear();
            write_pure(rans, work, tag, stride, tmp);
            if tmp.len() < out.len() - start_len { out.truncate(start_len); out.extend_from_slice(tmp); }
        }
    }
    if out.len() - start_len > n + 1 { out.truncate(start_len); out.push(FLAG_RAW); out.extend_from_slice(src); }
}

#[inline(always)]
fn copy_match(out: &mut [u8], mut pos: usize, dist: usize, mut len: usize, dict: &[u8]) -> Option<()> {
    if dist == 0 || pos.checked_add(len).map_or(true, |e| e > out.len()) { return None; }
    if dist > pos {
        let back = dist - pos;
        if back > dict.len() { return None; }
        let (ds, first) = (dict.len() - back, len.min(back));
        out[pos..pos + first].copy_from_slice(&dict[ds..ds + first]);
        pos += first;
        len -= first;
        if len == 0 { return Some(()); }
    }
    if dist >= 8 && len <= out.len().saturating_sub(pos + 8) {
        if len <= 8 {
            let w = load64(out, pos - dist).to_le_bytes();
            out[pos..pos + 8].copy_from_slice(&w);
            return Some(());
        }
        if dist >= len { out.copy_within(pos - dist..pos - dist + len, pos); return Some(()); }
        for off in (0..len).step_by(8) {
            let w = load64(out, pos - dist + off).to_le_bytes();
            out[pos + off..pos + off + 8].copy_from_slice(&w);
        }
        return Some(());
    }
    if dist >= len { out.copy_within(pos - dist..pos - dist + len, pos); }
    else if dist == 1 { let b = out[pos - 1]; out[pos..pos + len].fill(b); }
    else if dist >= 8 {
        while len > 0 { let c = dist.min(len); out.copy_within(pos - dist..pos - dist + c, pos); pos += c; len -= c; }
    } else { for i in 0..len { out[pos + i] = out[pos - dist + i]; } }
    Some(())
}

/// Decodes a `stride_lz` block frame, appending `expected_len` bytes to `out`.
pub fn decode_stride_lz_block(
    sc: &mut LzScratch, wire: &[u8], dict: &[u8], expected_len: usize, out: &mut Vec<u8>,
) -> Option<usize> {
    let (flags, mut pos) = (*wire.first()?, 1usize);
    if flags == FLAG_RAW {
        let end = pos.checked_add(expected_len)?;
        out.extend_from_slice(wire.get(pos..end)?);
        return Some(end);
    }
    let tag = flags & 0x07;
    if tag > FILTER_DELTA_S { return None; }
    let stride = if tag >= 2 { r_var(wire, &mut pos)? } else { usize::from(tag == FILTER_DELTA1) };
    if (flags & FLAG_PURE) != 0 {
        let u = if tag == FILTER_NONE {
            if (flags & FLAG_ALT) != 0 { decode_rans8_groups(&mut sc.rans, wire.get(pos..)?, expected_len, out)? }
            else { decode_rans8_0d(&mut sc.rans, wire.get(pos..)?, expected_len, out)? }
        } else {
            sc.dec_res.clear();
            let u = if (flags & FLAG_ALT) != 0 {
                decode_rans8_groups(&mut sc.rans, wire.get(pos..)?, expected_len, &mut sc.dec_res)?
            } else {
                decode_rans8_0d(&mut sc.rans, wire.get(pos..)?, expected_len, &mut sc.dec_res)?
            };
            out.try_reserve(expected_len).ok()?;
            run_filter_into(&sc.dec_res, tag, stride, true, out);
            u
        };
        return Some(pos + u);
    }
    let (n_seq, n_lits) = (r_var(wire, &mut pos)?, r_var(wire, &mut pos)?);
    if n_lits > expected_len || n_seq > expected_len { return None; }
    let sub_cap = expected_len.saturating_mul(2).saturating_add(64);
    for v in &mut sc.dec { v.clear(); }
    let mut off_ex_slice: &[u8] = &[];
    if (flags & FLAG_ALT) != 0 && n_seq < 2048 && n_lits < 4096 {
        let mut lens = [n_seq, n_seq, 0, 0, 0, n_lits];
        for (i, bit) in [FLAG_OFF_EX, FLAG_EXT_LEN, FLAG_PERM16].into_iter().enumerate() {
            if (flags & bit) != 0 {
                let l = r_var(wire, &mut pos)?;
                if l > sub_cap { return None; }
                lens[2 + i] = l;
            }
        }
        let tot = lens.iter().try_fold(0usize, |a, &x| a.checked_add(x))?;
        sc.dec_res.clear();
        pos += decode_rans8_groups(&mut sc.rans, wire.get(pos..)?, tot, &mut sc.dec_res)?;
        let mut off = 0usize;
        for (dst, l) in sc.dec.iter_mut().zip(lens) { dst.extend_from_slice(&sc.dec_res[off..off + l]); off += l; }
    } else {
        if n_seq > 0 {
            for i in 0..2 { pos += decode_rans8_0d(&mut sc.rans, wire.get(pos..)?, n_seq, &mut sc.dec[i])?; }
            for (bit, idx) in [(FLAG_OFF_EX, 2), (FLAG_EXT_LEN, 3), (FLAG_PERM16, 4)] {
                if (flags & bit) != 0 {
                    let l = r_var(wire, &mut pos)?;
                    if l > sub_cap { return None; }
                    if idx == 2 && wire.get(pos) == Some(&0xF1) {
                        let end = (pos + 1).checked_add(l)?;
                        off_ex_slice = wire.get(pos + 1..end)?;
                        pos = end;
                    } else {
                        pos += decode_rans8_0d(&mut sc.rans, wire.get(pos..)?, l, &mut sc.dec[idx])?;
                    }
                }
            }
        }
        if n_lits > 0 {
            pos += if (flags & FLAG_ALT) != 0 {
                decode_rans8_o1(&mut sc.rans, wire.get(pos..)?, n_lits, &mut sc.dec[5])?
            } else {
                decode_rans8_0d(&mut sc.rans, wire.get(pos..)?, n_lits, &mut sc.dec[5])?
            };
        }
    }
    let [tokens, off_codes, off_dec, ext_lens, perm_bytes, literals] = &sc.dec;
    let (off_extra, active_dict, out_base) = (
        if !off_ex_slice.is_empty() { off_ex_slice } else { off_dec.as_slice() },
        if tag == FILTER_NONE { dict } else { &[] },
        out.len(),
    );
    let buf: &mut [u8] = if tag == FILTER_NONE {
        out.try_reserve(expected_len).ok()?;
        out.resize(out_base + expected_len, 0);
        &mut out[out_base..out_base + expected_len]
    } else {
        sc.dec_res.try_reserve(expected_len).ok()?;
        sc.dec_res.resize(expected_len, 0);
        &mut sc.dec_res[..expected_len]
    };
    let ok: Option<()> = (|| {
        let (mut br_off, mut br_op) = (
            super::filters::BitIo::with_buf(off_extra, Vec::new()),
            super::filters::BitIo::with_buf(perm_bytes, Vec::new()),
        );
        let (mut ext_pos, mut lit_pos, mut cur, mut reps) = (0usize, 0usize, 0usize, [1usize, 16, 32, 64]);
        for (&tok, &oc) in tokens.iter().zip(off_codes.iter()) {
            let (ll4, ml4) = ((tok >> 4) as usize, tok & 0x0f);
            let ll = if ll4 < 15 { ll4 } else { 15usize.checked_add(r_var(ext_lens, &mut ext_pos)?)? };
            let (lit_end, cur_lit) = (lit_pos.checked_add(ll)?, cur.checked_add(ll)?);
            if lit_end > n_lits || cur_lit > expected_len { return None; }
            if ll > 0 {
                if ll <= 16 && lit_pos + 16 <= n_lits && cur + 16 <= expected_len {
                    buf[cur..cur + 16].copy_from_slice(&literals[lit_pos..lit_pos + 16]);
                } else { buf[cur..cur_lit].copy_from_slice(&literals[lit_pos..lit_end]); }
            }
            lit_pos = lit_end;
            cur = cur_lit;
            let dist = if oc < 4 { let d = reps[oc as usize]; reps[..=oc as usize].rotate_right(1); d }
                else { let d = decode_new_offset(oc, &mut br_off)?; reps.rotate_right(1); reps[0] = d; d };
            if ml4 >= 14 {
                if expected_len - cur < 16 || dist < 16 || dist > cur { return None; }
                let mut rb = [0u8; 16];
                rb.copy_from_slice(&buf[cur - dist..cur - dist + 16]);
                if ml4 == 14 {
                    buf[cur..cur + 8].copy_from_slice(&rb[8..]);
                    buf[cur + 8..cur + 16].copy_from_slice(&rb[..8]);
                } else { encode_perm16(None, Some(&mut br_op), &rb, &mut buf[cur..cur + 16])?; }
                cur += 16;
            } else {
                let ml = if ml4 < 13 { (ml4 as usize) + 3 } else { 16usize.checked_add(r_var(ext_lens, &mut ext_pos)?)? };
                copy_match(buf, cur, dist, ml, active_dict)?;
                cur += ml;
            }
        }
        if n_lits - lit_pos != expected_len - cur || ext_pos != ext_lens.len() { return None; }
        buf[cur..expected_len].copy_from_slice(&literals[lit_pos..n_lits]);
        Some(())
    })();
    if ok.is_none() { if tag == FILTER_NONE { out.truncate(out_base); } return None; }
    if tag != FILTER_NONE {
        out.try_reserve(expected_len).ok()?;
        run_filter_into(&sc.dec_res[..expected_len], tag, stride, true, out);
    }
    Some(pos)
}
