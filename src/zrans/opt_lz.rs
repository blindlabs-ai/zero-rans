#![forbid(unsafe_code)]
//! Optimal-parse 4-rep context-range LZ codec (`MODE_OPT_LZ`, `#![no_std]` + `alloc`, `0` floats).
//! Pairs a 12-state match/rep/match-byte adaptive range coder with forward DP parsing
//! and automatic exact-bijection x86_64 and ARM64 branch pre-filtering.

use alloc::vec;
use alloc::vec::Vec;

use super::bwt_block::{arm64_branch_transform, should_apply_arm64, should_apply_x86, x86_branch_transform};
use super::filters::{load32, load64};
use super::range_rc::{RangeDec, RangeEnc, PROB_INIT_11 as PROB_INIT, PROB_SCALE_11 as PROB_SCALE};
use super::rans8::{decode_varint, encode_varint};

const OPT_FLAG_X86: u8 = 0x01;
const OPT_FLAG_ARM64: u8 = 0x02;
const MAX_MATCH: usize = 273;
const NUM_STATES: usize = 12;
const POS_MASK: usize = 3;
const LC_BITS: u32 = 3;
const LIT_SIZE: usize = (1usize << LC_BITS) * 0x300;
const OPT_WIN: usize = 1024;
const INF_PRICE: u32 = 1 << 29;
const H2_BITS: u32 = 14;
const H3_BITS: u32 = 16;
const H4_BITS: u32 = 19;
const CHAIN_LEN: usize = 1 << 22;
const HASH_MUL: u64 = 0x9e37_79b9_7f4a_7c15;

// -16 * log2((i * 16 + 8) / 2048) rounded to nearest integer for i in 0..128
const PROB_PRICES: [u16; 128] = [
    128, 103, 91, 84, 78, 73, 69, 66, 63, 61, 58, 56, 54, 52, 51, 49,
    48, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 34, 33,
    32, 31, 31, 30, 29, 29, 28, 28, 27, 26, 26, 25, 25, 24, 24, 23,
    23, 22, 22, 21, 21, 20, 20, 19, 19, 19, 18, 18, 17, 17, 17, 16,
    16, 16, 15, 15, 14, 14, 14, 13, 13, 13, 12, 12, 12, 12, 11, 11,
    11, 10, 10, 10, 10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7,
    7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 3,
    3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0,
];

#[inline(always)] fn price0(p: u16) -> u32 { PROB_PRICES[(p >> 4) as usize] as u32 }
#[inline(always)] fn price1(p: u16) -> u32 { PROB_PRICES[((PROB_SCALE - p) >> 4) as usize] as u32 }
#[inline(always)] fn price_bit(p: u16, b: bool) -> u32 { if b { price1(p) } else { price0(p) } }

#[inline(always)] fn next_lit(s: usize) -> usize { if s < 4 { 0 } else if s < 10 { s - 3 } else { s - 6 } }
#[inline(always)] fn next_match(s: usize) -> usize { if s < 7 { 7 } else { 10 } }
#[inline(always)] fn next_rep(s: usize) -> usize { if s < 7 { 8 } else { 11 } }
#[inline(always)] fn next_srep(s: usize) -> usize { if s < 7 { 9 } else { 11 } }

#[inline(always)]
fn dist_slot(dist: u32) -> usize {
    if dist < 4 { return dist as usize; }
    let e = 31 - dist.leading_zeros();
    ((e << 1) + ((dist >> (e - 1)) & 1)) as usize
}

struct LenModel { choice: u16, choice2: u16, low: [[u16; 8]; 4], mid: [[u16; 8]; 4], high: [u16; 256] }
impl LenModel {
    const INIT: Self = Self {
        choice: PROB_INIT, choice2: PROB_INIT,
        low: [[PROB_INIT; 8]; 4], mid: [[PROB_INIT; 8]; 4], high: [PROB_INIT; 256],
    };
    fn reset(&mut self) { *self = Self::INIT; }
    fn encode(&mut self, rc: &mut RangeEnc, len_m2: usize, ps: usize, out: &mut Vec<u8>) {
        if len_m2 < 8 {
            rc.encode_bit_11(&mut self.choice, false, out);
            encode_tree::<false>(rc, &mut self.low[ps], 3, len_m2, out);
        } else if len_m2 < 16 {
            rc.encode_bit_11(&mut self.choice, true, out);
            rc.encode_bit_11(&mut self.choice2, false, out);
            encode_tree::<false>(rc, &mut self.mid[ps], 3, len_m2 - 8, out);
        } else {
            rc.encode_bit_11(&mut self.choice, true, out);
            rc.encode_bit_11(&mut self.choice2, true, out);
            encode_tree::<false>(rc, &mut self.high, 8, len_m2 - 16, out);
        }
    }
    fn decode(&mut self, rc: &mut RangeDec<'_>, ps: usize) -> Option<usize> {
        if !rc.decode_bit_11(&mut self.choice)? {
            decode_tree::<false>(rc, &mut self.low[ps], 3)
        } else if !rc.decode_bit_11(&mut self.choice2)? {
            Some(8 + decode_tree::<false>(rc, &mut self.mid[ps], 3)?)
        } else {
            Some(16 + decode_tree::<false>(rc, &mut self.high, 8)?)
        }
    }
}

#[inline(always)]
fn encode_tree<const REV: bool>(rc: &mut RangeEnc, probs: &mut [u16], bits: u32, mut sym: usize, out: &mut Vec<u8>) {
    let mut m = 1usize;
    for step in 0..bits {
        let b = if REV { let bit = (sym & 1) != 0; sym >>= 1; bit } else { ((sym >> (bits - 1 - step)) & 1) != 0 };
        rc.encode_bit_11(&mut probs[m], b, out);
        m = (m << 1) | usize::from(b);
    }
}

#[inline(always)]
fn decode_tree<const REV: bool>(rc: &mut RangeDec<'_>, probs: &mut [u16], bits: u32) -> Option<usize> {
    let (mut m, mut sym) = (1usize, 0usize);
    for i in 0..bits {
        let b = usize::from(rc.decode_bit_11(&mut probs[m])?);
        m = (m << 1) | b;
        if REV { sym |= b << i; }
    }
    Some(if REV { sym } else { m - (1usize << bits) })
}

#[inline(always)]
fn price_tree<const REV: bool>(probs: &[u16], bits: u32, mut sym: usize) -> u32 {
    let (mut m, mut pr) = (1usize, 0u32);
    for step in 0..bits {
        let b = if REV { let bit = (sym & 1) != 0; sym >>= 1; bit } else { ((sym >> (bits - 1 - step)) & 1) != 0 };
        pr += price_bit(probs[m], b);
        m = (m << 1) | usize::from(b);
    }
    pr
}

struct OptModel {
    is_match: [u16; NUM_STATES * 4],
    is_rep: [u16; NUM_STATES],
    is_rep0: [u16; NUM_STATES],
    is_rep1: [u16; NUM_STATES],
    is_rep2: [u16; NUM_STATES],
    is_rep0_long: [u16; NUM_STATES * 4],
    pos_slot: [[u16; 64]; 4],
    spec_pos: [u16; 115],
    align: [u16; 16],
    len_m: LenModel,
    rep_len_m: LenModel,
    lit: Vec<u16>,
    len_prices: [[u16; MAX_MATCH]; 4],
    rep_len_prices: [[u16; MAX_MATCH]; 4],
    pos_slot_prices: [[u16; 64]; 4],
    dist_prices: [[u16; 128]; 4],
    align_prices: [u16; 16],
    price_cnt: u32,
}

impl OptModel {
    fn new() -> Self {
        let mut m = Self {
            is_match: [PROB_INIT; NUM_STATES * 4],
            is_rep: [PROB_INIT; NUM_STATES],
            is_rep0: [PROB_INIT; NUM_STATES],
            is_rep1: [PROB_INIT; NUM_STATES],
            is_rep2: [PROB_INIT; NUM_STATES],
            is_rep0_long: [PROB_INIT; NUM_STATES * 4],
            pos_slot: [[PROB_INIT; 64]; 4],
            spec_pos: [PROB_INIT; 115],
            align: [PROB_INIT; 16],
            len_m: LenModel::INIT,
            rep_len_m: LenModel::INIT,
            lit: vec![PROB_INIT; LIT_SIZE],
            len_prices: [[0u16; MAX_MATCH]; 4],
            rep_len_prices: [[0u16; MAX_MATCH]; 4],
            pos_slot_prices: [[0u16; 64]; 4],
            dist_prices: [[0u16; 128]; 4],
            align_prices: [0u16; 16],
            price_cnt: 0,
        };
        m.refresh_price_tables();
        m
    }
    fn reset(&mut self) {
        self.is_match.fill(PROB_INIT);
        self.is_rep.fill(PROB_INIT);
        self.is_rep0.fill(PROB_INIT);
        self.is_rep1.fill(PROB_INIT);
        self.is_rep2.fill(PROB_INIT);
        self.is_rep0_long.fill(PROB_INIT);
        self.pos_slot = [[PROB_INIT; 64]; 4];
        self.spec_pos.fill(PROB_INIT);
        self.align.fill(PROB_INIT);
        self.len_m.reset();
        self.rep_len_m.reset();
        self.lit.fill(PROB_INIT);
        self.refresh_price_tables();
    }
    fn fill_len_prices(lm: &LenModel, ps: usize, out: &mut [u16; MAX_MATCH]) {
        let (p0, p1) = (price0(lm.choice), price1(lm.choice));
        let (p10, p11) = (p1 + price0(lm.choice2), p1 + price1(lm.choice2));
        for l in 0..8usize { out[l] = (p0 + price_tree::<false>(&lm.low[ps], 3, l)) as u16; }
        for l in 8..16usize { out[l] = (p10 + price_tree::<false>(&lm.mid[ps], 3, l - 8)) as u16; }
        for l in 16..=(MAX_MATCH - 2) { out[l] = (p11 + price_tree::<false>(&lm.high, 8, l - 16)) as u16; }
    }
    fn refresh_price_tables(&mut self) {
        self.price_cnt = 0;
        for ps in 0..4usize {
            Self::fill_len_prices(&self.len_m, ps, &mut self.len_prices[ps]);
            Self::fill_len_prices(&self.rep_len_m, ps, &mut self.rep_len_prices[ps]);
        }
        for i in 0..16usize {
            self.align_prices[i] = price_tree::<true>(&self.align, 4, i) as u16;
        }
        for lc in 0..4usize {
            for slot in 0..64usize {
                let mut pr = price_tree::<false>(&self.pos_slot[lc], 6, slot);
                if slot >= 14 { pr += (((slot >> 1) - 5) as u32) << 4; }
                self.pos_slot_prices[lc][slot] = pr as u16;
            }
            for d in 0..128u32 {
                let slot = dist_slot(d);
                let mut pr = self.pos_slot_prices[lc][slot] as u32;
                if slot >= 4 {
                    let fb = (slot >> 1) - 1;
                    let base = (2u32 | ((slot as u32) & 1)) << fb;
                    let rem = d - base;
                    let off = (base as usize) - slot;
                    pr += price_tree::<true>(&self.spec_pos[off..], fb as u32, rem as usize);
                }
                self.dist_prices[lc][d as usize] = pr as u16;
            }
        }
    }
    #[inline(always)]
    fn price_dist_fast(&self, dist_m1: u32, lc: usize) -> u32 {
        if dist_m1 < 128 {
            return self.dist_prices[lc][dist_m1 as usize] as u32;
        }
        let slot = dist_slot(dist_m1);
        (self.pos_slot_prices[lc][slot] as u32) + (self.align_prices[(dist_m1 & 15) as usize] as u32)
    }
    #[inline(always)]
    fn lit_base(prev: u8) -> usize { ((prev >> (8 - LC_BITS)) as usize) * 0x300 }
    fn encode_lit(&mut self, rc: &mut RangeEnc, prev: u8, sym: u8, match_b: u8, is_matched: bool, out: &mut Vec<u8>) {
        let p = &mut self.lit[Self::lit_base(prev)..Self::lit_base(prev) + 0x300];
        let mut ctx = 1usize;
        if is_matched {
            let mut mb = match_b as usize;
            let mut s = sym as usize;
            for _ in 0..8 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = ((s >> 7) & 1) != 0;
                s <<= 1;
                rc.encode_bit_11(&mut p[((1 + mbit) << 8) + ctx], bit, out);
                ctx = (ctx << 1) | usize::from(bit);
                if mbit != usize::from(bit) {
                    while ctx < 0x100 {
                        let b = ((s >> 7) & 1) != 0;
                        s <<= 1;
                        rc.encode_bit_11(&mut p[ctx], b, out);
                        ctx = (ctx << 1) | usize::from(b);
                    }
                    return;
                }
            }
        } else {
            let mut s = sym as usize;
            for _ in 0..8 {
                let b = ((s >> 7) & 1) != 0;
                s <<= 1;
                rc.encode_bit_11(&mut p[ctx], b, out);
                ctx = (ctx << 1) | usize::from(b);
            }
        }
    }
    fn decode_lit(&mut self, rc: &mut RangeDec<'_>, prev: u8, match_b: u8, is_matched: bool) -> Option<u8> {
        let p = &mut self.lit[Self::lit_base(prev)..Self::lit_base(prev) + 0x300];
        let mut ctx = 1usize;
        if is_matched {
            let mut mb = match_b as usize;
            while ctx < 0x100 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let bit = usize::from(rc.decode_bit_11(&mut p[((1 + mbit) << 8) + ctx])?);
                ctx = (ctx << 1) | bit;
                if mbit != bit { break; }
            }
        }
        while ctx < 0x100 { ctx = (ctx << 1) | usize::from(rc.decode_bit_11(&mut p[ctx])?); }
        Some((ctx - 0x100) as u8)
    }
    fn price_lit(&self, prev: u8, sym: u8, match_b: u8, is_matched: bool) -> u32 {
        let p = &self.lit[Self::lit_base(prev)..Self::lit_base(prev) + 0x300];
        let (mut ctx, mut pr, mut s) = (1usize, 0u32, sym as usize);
        if is_matched {
            let mut mb = match_b as usize;
            while ctx < 0x100 {
                let mbit = (mb >> 7) & 1;
                mb <<= 1;
                let b = ((s >> 7) & 1) != 0;
                s <<= 1;
                pr += price_bit(p[((1 + mbit) << 8) + ctx], b);
                ctx = (ctx << 1) | usize::from(b);
                if mbit != usize::from(b) { break; }
            }
        }
        while ctx < 0x100 {
            let b = ((s >> 7) & 1) != 0;
            s <<= 1;
            pr += price_bit(p[ctx], b);
            ctx = (ctx << 1) | usize::from(b);
        }
        pr
    }
    fn encode_dist(&mut self, rc: &mut RangeEnc, dist_m1: u32, len_m2: usize, out: &mut Vec<u8>) {
        let lc = len_m2.min(3);
        let slot = dist_slot(dist_m1);
        encode_tree::<false>(rc, &mut self.pos_slot[lc], 6, slot, out);
        if slot >= 4 {
            let fb = (slot >> 1) - 1;
            let base = (2u32 | ((slot as u32) & 1)) << fb;
            let rem = dist_m1 - base;
            if slot < 14 {
                let off = (base as usize) - slot;
                encode_tree::<true>(rc, &mut self.spec_pos[off..], fb as u32, rem as usize, out);
            } else {
                rc.encode_direct(rem >> 4, (fb - 4) as u32, out);
                encode_tree::<true>(rc, &mut self.align, 4, (rem & 15) as usize, out);
            }
        }
    }
    fn decode_dist(&mut self, rc: &mut RangeDec<'_>, len_m2: usize) -> Option<usize> {
        let lc = len_m2.min(3);
        let slot = decode_tree::<false>(rc, &mut self.pos_slot[lc], 6)?;
        if slot < 4 { return Some(slot + 1); }
        let fb = (slot >> 1) - 1;
        if fb > 24 { return None; }
        let base = (2usize | (slot & 1)) << fb;
        let rem = if slot < 14 {
            let off = base - slot;
            decode_tree::<true>(rc, &mut self.spec_pos[off..], fb as u32)?
        } else {
            let hi = (rc.decode_direct((fb - 4) as u32)? as usize) << 4;
            hi | decode_tree::<true>(rc, &mut self.align, 4)?
        };
        Some(base + rem + 1)
    }
    #[inline(always)]
    fn price_rep(&self, rep_idx: usize, st: usize, ps: usize) -> u32 {
        let mut pr = price1(self.is_match[(st << 2) + ps]) + price1(self.is_rep[st]);
        if rep_idx == 0 {
            pr += price0(self.is_rep0[st]) + price1(self.is_rep0_long[(st << 2) + ps]);
        } else {
            pr += price1(self.is_rep0[st]);
            if rep_idx == 1 { pr += price0(self.is_rep1[st]); }
            else {
                pr += price1(self.is_rep1[st]);
                pr += if rep_idx == 2 { price0(self.is_rep2[st]) } else { price1(self.is_rep2[st]) };
            }
        }
        pr
    }
}

#[derive(Clone, Copy)]
struct OptNode { price: u32, prev: u16, dist: u32, prev2: u16, dist2: u32, state: u8, reps: [u32; 4] }
impl OptNode {
    const EMPTY: Self = Self { price: INF_PRICE, prev: 0, dist: 0, prev2: u16::MAX, dist2: 0, state: 0, reps: [1; 4] };
}

/// Reusable scratch workspace for [`encode_opt_lz_block`] and [`decode_opt_lz_block`].
pub struct OptLzScratch {
    model: OptModel,
    work: Vec<u8>,
    rc_buf: Vec<u8>,
    h2: Vec<u32>,
    h3: Vec<u32>,
    h4_head: Vec<u32>,
    son: Vec<u32>,
    opt: Vec<OptNode>,
    matches: Vec<(u16, u32)>,
}

impl Default for OptLzScratch { fn default() -> Self { Self::new() } }
impl OptLzScratch {
    /// Allocates a new reusable `OptLzScratch` with lazy binary-tree match-finder allocation.
    pub fn new() -> Self {
        Self {
            model: OptModel::new(), work: Vec::new(), rc_buf: Vec::new(),
            h2: Vec::new(), h3: Vec::new(), h4_head: Vec::new(), son: Vec::new(),
            opt: vec![OptNode::EMPTY; OPT_WIN + MAX_MATCH + 8], matches: Vec::with_capacity(MAX_MATCH),
        }
    }
    fn prepare_mf(&mut self, n: usize) -> usize {
        let chain_len = n.next_power_of_two().max(1024).min(CHAIN_LEN);
        if self.h2.len() != (1 << H2_BITS) { self.h2.resize(1 << H2_BITS, u32::MAX); } else { self.h2.fill(u32::MAX); }
        if self.h3.len() != (1 << H3_BITS) { self.h3.resize(1 << H3_BITS, u32::MAX); } else { self.h3.fill(u32::MAX); }
        if self.h4_head.len() != (1 << H4_BITS) { self.h4_head.resize(1 << H4_BITS, u32::MAX); }
        else { self.h4_head.fill(u32::MAX); }
        if self.son.len() < chain_len * 2 { self.son.resize(chain_len * 2, u32::MAX); }
        chain_len
    }
}

#[inline(always)]
fn match_len(src: &[u8], a: usize, b: usize, lim: usize) -> usize {
    let mut k = 0usize;
    while k + 8 <= lim {
        let d = load64(src, a + k) ^ load64(src, b + k);
        if d != 0 { return k + (d.trailing_zeros() >> 3) as usize; }
        k += 8;
    }
    while k < lim && src[a + k] == src[b + k] { k += 1; }
    k
}

#[inline(always)] fn hash2(a: u8, b: u8) -> usize {
    ((((a as u32) | ((b as u32) << 8)) as u64).wrapping_mul(HASH_MUL) >> (64 - H2_BITS)) as usize
}
#[inline(always)] fn hash3(v: u32) -> usize {
    ((((v & 0xFF_FFFF) as u64).wrapping_mul(HASH_MUL)) >> (64 - H3_BITS)) as usize
}
#[inline(always)] fn hash4(v: u32) -> usize { (((v as u64).wrapping_mul(HASH_MUL)) >> (64 - H4_BITS)) as usize }

#[inline(always)]
fn bt4_link(
    src: &[u8], p: usize, v32: u32, h4_head: &mut [u32], son: &mut [u32], chain_len: usize,
    mut best_l: usize, mut out: Option<&mut Vec<(u16, u32)>>,
) -> usize {
    let max_l = (src.len() - p).min(MAX_MATCH);
    let chain_mask = chain_len - 1;
    let k4 = hash4(v32);
    let mut cur = h4_head[k4];
    h4_head[k4] = p as u32;
    let (mut ptr0, mut ptr1) = ((p & chain_mask) << 1, ((p & chain_mask) << 1) + 1);
    let (mut len0, mut len1) = (0usize, 0usize);
    let mut cut = if src.len() <= 262_144 { 64usize } else { 20usize };
    loop {
        if cur == u32::MAX || cut == 0 || (cur as usize) >= p || p - (cur as usize) >= chain_len {
            son[ptr0] = u32::MAX;
            son[ptr1] = u32::MAX;
            break;
        }
        cut -= 1;
        let cp = cur as usize;
        let mut len = len0.min(len1);
        let cnode = (cp & chain_mask) << 1;
        if len < max_l && src[cp + len] == src[p + len] {
            len += 1;
            if len < max_l { len += match_len(src, cp + len, p + len, max_l - len); }
            if let Some(ref mut matches) = out {
                if len > best_l {
                    let dist = (p - cp) as u32;
                    while let Some(&(pl, pd)) = matches.last() {
                        if pd >= dist && (pl as usize) <= len { matches.pop(); } else { break; }
                    }
                    best_l = len;
                    matches.push((len as u16, dist));
                }
            }
            if len == max_l {
                son[ptr1] = son[cnode + 1];
                son[ptr0] = son[cnode];
                break;
            }
        }
        if len < max_l && src[cp + len] < src[p + len] {
            son[ptr0] = cur;
            ptr0 = cnode + 1;
            cur = son[ptr0];
            len0 = len;
        } else {
            son[ptr1] = cur;
            ptr1 = cnode;
            cur = son[ptr1];
            len1 = len;
        }
    }
    best_l
}

fn bt4_find_matches(
    src: &[u8], p: usize, h2: &mut [u32], h3: &mut [u32], h4_head: &mut [u32], son: &mut [u32],
    chain_len: usize, out: &mut Vec<(u16, u32)>,
) {
    out.clear();
    let max_l = (src.len() - p).min(MAX_MATCH);
    if max_l < 2 { return; }
    let (mut d2, mut d3) = (u32::MAX, u32::MAX);
    let k2 = hash2(src[p], src[p + 1]);
    let p2 = h2[k2];
    h2[k2] = p as u32;
    if p2 != u32::MAX && (p2 as usize) < p && p - (p2 as usize) <= 4096 {
        let cp = p2 as usize;
        if src[cp] == src[p] && src[cp + 1] == src[p + 1] {
            d2 = (p - cp) as u32;
            if max_l >= 3 && src[cp + 2] == src[p + 2] { d3 = d2; }
        }
    }
    if max_l < 4 {
        if max_l == 3 {
            let v3 = (src[p] as u32) | ((src[p + 1] as u32) << 8) | ((src[p + 2] as u32) << 16);
            let k3 = hash3(v3);
            let p3 = h3[k3];
            h3[k3] = p as u32;
            if p3 != u32::MAX && (p3 as usize) < p && p - (p3 as usize) <= 65_536 {
                let cp = p3 as usize;
                let dist = (p - cp) as u32;
                if dist < d3 && src[cp..cp + 3] == src[p..p + 3] { d3 = dist; }
            }
        }
        if d2 < d3 { out.push((2, d2)); }
        if d3 != u32::MAX { out.push((3, d3)); }
        return;
    }
    let v32 = load32(src, p);
    let k3 = hash3(v32);
    let p3 = h3[k3];
    h3[k3] = p as u32;
    let mut d4_from_h3 = u32::MAX;
    if p3 != u32::MAX && (p3 as usize) < p && p - (p3 as usize) <= 65_536 {
        let cp = p3 as usize;
        let dist = (p - cp) as u32;
        if ((load32(src, cp) ^ v32) & 0xFF_FFFF) == 0 {
            if dist < d3 { d3 = dist; }
            if src[cp + 3] == src[p + 3] { d4_from_h3 = dist; }
        }
    }
    if d2 < d3 { out.push((2, d2)); }
    if d3 != u32::MAX { out.push((3, d3)); }
    let best_l = bt4_link(src, p, v32, h4_head, son, chain_len, 3, Some(out));
    if best_l == 3 && d4_from_h3 != u32::MAX {
        let cp = p - d4_from_h3 as usize;
        let l = 4 + match_len(src, cp + 4, p + 4, max_l - 4);
        out.push((l as u16, d4_from_h3));
    }
}

#[inline(always)]
fn bt4_insert_match(
    src: &[u8], p: usize, h2: &mut [u32], h3: &mut [u32], h4_head: &mut [u32], son: &mut [u32], chain_len: usize,
) {
    if p + 4 > src.len() { return; }
    let v32 = load32(src, p);
    h2[hash2(src[p], src[p + 1])] = p as u32;
    h3[hash3(v32)] = p as u32;
    let _ = bt4_link(src, p, v32, h4_head, son, chain_len, 3, None);
}

#[inline(always)]
fn argmin_opt_end(opt: &[OptNode], cur: usize, len_end: usize) -> usize {
    let mut best_b = cur;
    let mut best_p = opt[cur].price;
    for (k, node) in opt.iter().enumerate().take(len_end + 1).skip(cur + 1) {
        if node.price < best_p {
            best_p = node.price;
            best_b = k;
        }
    }
    best_b
}

#[inline(always)]
fn try_lit_rep0(
    model: &OptModel, opt: &mut [OptNode], data: &[u8], len_end: &mut usize,
    cur: usize, p: usize, first_len: usize, first_state: usize, first_pr: u32,
    rep_d: usize, prev2: u16, dist2: u32, reps: [u32; 4],
) {
    let n = data.len();
    let p_lit = p + first_len;
    let p2 = p_lit + 1;
    if rep_d <= p2 && p2 + 2 <= n && cur + first_len + 3 <= OPT_WIN + MAX_MATCH
        && data[p2 - rep_d] == data[p2] && data[p2 + 1 - rep_d] == data[p2 + 1]
    {
        let lim2 = (n - p2).min(MAX_MATCH).min(OPT_WIN + MAX_MATCH - (cur + first_len + 1));
        let l2 = 2 + match_len(data, p2 + 2 - rep_d, p2 + 2, lim2 - 2);
        let (ps1, ps2, st1) = (p_lit & POS_MASK, p2 & POS_MASK, next_lit(first_state));
        let mb = if rep_d <= p_lit { data[p_lit - rep_d] } else { 0 };
        let pr2 = first_pr + price0(model.is_match[(first_state << 2) + ps1])
            + model.price_lit(data[p_lit - 1], data[p_lit], mb, first_state >= 7)
            + model.price_rep(0, st1, ps2)
            + model.rep_len_prices[ps2][l2 - 2] as u32;
        let end2 = cur + first_len + 1 + l2;
        while *len_end < end2 { *len_end += 1; opt[*len_end] = OptNode::EMPTY; }
        if pr2 < opt[end2].price {
            opt[end2] = OptNode {
                price: pr2, prev: (cur + first_len + 1) as u16, dist: 0,
                prev2, dist2, state: next_rep(st1) as u8, reps,
            };
        }
    }
}

/// Encodes `src` using optional x86/ARM64 branch filter and optimal-parse context-range LZ.
pub fn encode_opt_lz_block(sc: &mut OptLzScratch, src: &[u8], out: &mut Vec<u8>) {
    let n = src.len();
    if n == 0 { return; }
    let use_x86 = should_apply_x86(src);
    let use_arm64 = !use_x86 && should_apply_arm64(src);
    sc.model.reset();
    let chain_len = sc.prepare_mf(n);
    sc.rc_buf.clear();
    if use_x86 || use_arm64 {
        sc.work.clear();
        sc.work.extend_from_slice(src);
        if use_x86 { x86_branch_transform(&mut sc.work, false); }
        else { arm64_branch_transform(&mut sc.work, false); }
    }
    let mut rc = RangeEnc::new();
    let OptLzScratch { model, work, rc_buf, h2, h3, h4_head, son, opt, matches } = sc;
    let data: &[u8] = if use_x86 || use_arm64 { work.as_slice() } else { src };
    let (mut pos, mut state, mut reps) = (0usize, 0usize, [1u32; 4]);
    let mut ops: Vec<(u16, u32)> = Vec::with_capacity(OPT_WIN + 4);
    while pos < n {
        bt4_find_matches(data, pos, h2, h3, h4_head, son, chain_len, matches);
        let max_l = (n - pos).min(MAX_MATCH);
        let mut rep_lens = [0usize; 4];
        let mut best_rep = 0usize;
        for i in 0..4 {
            let d = reps[i] as usize;
            if d <= pos { rep_lens[i] = match_len(data, pos - d, pos, max_l); }
            if rep_lens[i] > rep_lens[best_rep] { best_rep = i; }
        }
        // Fast emit on long match >= 64
        let long_m = matches.last().copied().unwrap_or((0, 0));
        if rep_lens[best_rep] >= 64 || (long_m.0 as usize) >= 64 {
            let (elen, edist) = if rep_lens[best_rep] >= long_m.0 as usize {
                (rep_lens[best_rep], best_rep as u32)
            } else {
                (long_m.0 as usize, 4 + long_m.1)
            };
            emit_op(model, &mut rc, data, pos, &mut state, &mut reps, elen, edist, rc_buf);
            model.price_cnt += 1;
            if model.price_cnt >= 64 { model.refresh_price_tables(); }
            for r in (pos + 1)..(pos + elen) {
                bt4_insert_match(data, r, h2, h3, h4_head, son, chain_len);
            }
            pos += elen;
            continue;
        }
        // Forward optimal DP over up to OPT_WIN bytes
        opt[0] = OptNode { price: 0, prev: 0, dist: 0, prev2: u16::MAX, dist2: 0, state: state as u8, reps };
        let mut len_end = 1usize;
        opt[1] = OptNode::EMPTY;
        let mut cur = 0usize;
        let mut cur_mf_pos = pos;
        loop {
            let p = pos + cur;
            if cur > 0 {
                while cur_mf_pos < p {
                    cur_mf_pos += 1;
                    if cur_mf_pos == p {
                        bt4_find_matches(data, p, h2, h3, h4_head, son, chain_len, matches);
                    } else {
                        bt4_insert_match(data, cur_mf_pos, h2, h3, h4_head, son, chain_len);
                    }
                }
            }
            let node = opt[cur];
            let (st, ps, rps) = (node.state as usize, p & POS_MASK, node.reps);
            let prev_b = if p > 0 { data[p - 1] } else { 0 };
            let m_b = if rps[0] as usize <= p { data[p - rps[0] as usize] } else { 0 };
            let base_p = node.price;
            // 1. Literal (+ optional 1 lit + rep0 lookahead preserving rps)
            let lit_pr = base_p + price0(model.is_match[(st << 2) + ps])
                + model.price_lit(prev_b, data[p], m_b, st >= 7);
            if cur + 1 > len_end { opt[cur + 1] = OptNode::EMPTY; len_end = cur + 1; }
            if lit_pr < opt[cur + 1].price {
                opt[cur + 1] = OptNode {
                    price: lit_pr, prev: cur as u16, dist: u32::MAX, prev2: u16::MAX, dist2: 0,
                    state: next_lit(st) as u8, reps: rps,
                };
            }
            let r0_d = rps[0] as usize;
            if r0_d <= p + 1 && p + 3 <= n && cur + 3 <= OPT_WIN + MAX_MATCH
                && data[p + 1 - r0_d] == data[p + 1] && data[p + 2 - r0_d] == data[p + 2]
            {
                let lim_lr = (n - (p + 1)).min(MAX_MATCH).min(OPT_WIN + MAX_MATCH - (cur + 1));
                let l_lr = 2 + match_len(data, p + 3 - r0_d, p + 3, lim_lr - 2);
                let (st1, ps1) = (next_lit(st), (p + 1) & POS_MASK);
                let pr_lr = lit_pr + model.price_rep(0, st1, ps1) + model.rep_len_prices[ps1][l_lr - 2] as u32;
                let end_lr = cur + 1 + l_lr;
                while len_end < end_lr { len_end += 1; opt[len_end] = OptNode::EMPTY; }
                if pr_lr < opt[end_lr].price {
                    opt[end_lr] = OptNode {
                        price: pr_lr, prev: (cur + 1) as u16, dist: 0, prev2: cur as u16, dist2: u32::MAX,
                        state: next_rep(st1) as u8, reps: rps,
                    };
                }
            }
            let match_base = base_p + price1(model.is_match[(st << 2) + ps]);
            let lim = (n - p).min(MAX_MATCH).min(OPT_WIN + MAX_MATCH - cur);
            // 2. ShortRep0
            if (rps[0] as usize) <= p && data[p] == m_b {
                let sp = match_base + price1(model.is_rep[st]) + price0(model.is_rep0[st])
                    + price0(model.is_rep0_long[(st << 2) + ps]);
                if sp < opt[cur + 1].price {
                    opt[cur + 1] = OptNode {
                        price: sp, prev: cur as u16, dist: 0, prev2: u16::MAX, dist2: 0,
                        state: next_srep(st) as u8, reps: rps,
                    };
                }
            }
            // 3. Long Reps (0..4) + optional (rep + 1 lit + rep0)
            for ri in 0..4usize {
                let d = rps[ri] as usize;
                if d > p || lim < 2 || data[p - d] != data[p] || data[p + 1 - d] != data[p + 1] { continue; }
                let rl = 2 + match_len(data, p + 2 - d, p + 2, lim - 2);
                let rp = base_p + model.price_rep(ri, st, ps);
                let mut nr = rps;
                if ri > 0 { nr[..=ri].rotate_right(1); }
                let ns = next_rep(st);
                while len_end < cur + rl { len_end += 1; opt[len_end] = OptNode::EMPTY; }
                let rep_lp = &model.rep_len_prices[ps];
                let mut l = rl;
                while l >= 2 {
                    let pr = rp + rep_lp[l - 2] as u32;
                    if pr < opt[cur + l].price {
                        opt[cur + l] = OptNode {
                            price: pr, prev: cur as u16, dist: ri as u32, prev2: u16::MAX, dist2: 0,
                            state: ns as u8, reps: nr,
                        };
                    }
                    l -= 1;
                }
                try_lit_rep0(model, opt, data, &mut len_end, cur, p, rl, ns, rp + rep_lp[rl - 2] as u32,
                    d, cur as u16, ri as u32, nr);
            }
            // 4. Normal matches + optional (match + 1 lit + rep0)
            if !matches.is_empty() && lim >= 2 {
                let norm_base = match_base + price0(model.is_rep[st]);
                let ns = next_match(st);
                let max_ml = (matches.last().map_or(0, |x| x.0 as usize)).min(lim);
                while len_end < cur + max_ml { len_end += 1; opt[len_end] = OptNode::EMPTY; }
                let len_p = &model.len_prices[ps];
                let mut l = 2usize;
                for &(ml_u16, d) in matches.iter() {
                    let seg_end = (ml_u16 as usize).min(max_ml);
                    if l > seg_end { continue; }
                    let dm1 = d - 1;
                    let nr = [d, rps[0], rps[1], rps[2]];
                    let mut last_m_pr = 0u32;
                    while l < 5 && l <= seg_end {
                        let m_pr = norm_base + len_p[l - 2] as u32 + model.price_dist_fast(dm1, l - 2);
                        last_m_pr = m_pr;
                        if m_pr < opt[cur + l].price {
                            opt[cur + l] = OptNode {
                                price: m_pr, prev: cur as u16, dist: 4 + d, prev2: u16::MAX, dist2: 0,
                                state: ns as u8, reps: nr,
                            };
                        }
                        l += 1;
                    }
                    if l <= seg_end {
                        let dist_p3 = norm_base + model.price_dist_fast(dm1, 3);
                        while l <= seg_end {
                            let m_pr = dist_p3 + len_p[l - 2] as u32;
                            last_m_pr = m_pr;
                            if m_pr < opt[cur + l].price {
                                opt[cur + l] = OptNode {
                                    price: m_pr, prev: cur as u16, dist: 4 + d, prev2: u16::MAX, dist2: 0,
                                    state: ns as u8, reps: nr,
                                };
                            }
                            l += 1;
                        }
                    }
                    try_lit_rep0(model, opt, data, &mut len_end, cur, p, seg_end, ns, last_m_pr,
                        d as usize, cur as u16, 4 + d, nr);
                    if l > max_ml { break; }
                }
            }
            cur += 1;
            if cur >= len_end || cur >= OPT_WIN || pos + cur >= n { break; }
        }
        // Backtrack optimal path from best reachable end node to `0`
        ops.clear();
        let mut b = if cur < len_end { argmin_opt_end(opt, cur, len_end) } else { cur };
        while b > 0 {
            let nd = opt[b];
            let p_idx = nd.prev as usize;
            ops.push(((b - p_idx) as u16, nd.dist));
            if nd.prev2 != u16::MAX {
                let p0 = nd.prev2 as usize;
                if nd.dist2 == u32::MAX {
                    ops.push((1, u32::MAX));
                } else {
                    ops.push((1, u32::MAX));
                    ops.push(((p_idx - 1 - p0) as u16, nd.dist2));
                }
                b = p0;
            } else {
                b = p_idx;
            }
        }
        for &(elen, edist) in ops.iter().rev() {
            emit_op(model, &mut rc, data, pos, &mut state, &mut reps, elen as usize, edist, rc_buf);
            model.price_cnt += 1;
            if model.price_cnt >= 64 { model.refresh_price_tables(); }
            pos += elen as usize;
        }
        while cur_mf_pos + 1 < pos {
            cur_mf_pos += 1;
            bt4_insert_match(data, cur_mf_pos, h2, h3, h4_head, son, chain_len);
        }
    }
    rc.finish(rc_buf);
    let flags = if use_x86 { OPT_FLAG_X86 } else if use_arm64 { OPT_FLAG_ARM64 } else { 0 };
    out.push(flags);
    encode_varint(rc_buf.len(), out);
    out.extend_from_slice(rc_buf);
}

fn emit_op(
    m: &mut OptModel, rc: &mut RangeEnc, data: &[u8], pos: usize,
    state: &mut usize, reps: &mut [u32; 4], len: usize, dist_code: u32, out: &mut Vec<u8>,
) {
    let ps = pos & POS_MASK;
    if dist_code == u32::MAX {
        rc.encode_bit_11(&mut m.is_match[(*state << 2) + ps], false, out);
        let prev = if pos > 0 { data[pos - 1] } else { 0 };
        let mb = if (reps[0] as usize) <= pos { data[pos - reps[0] as usize] } else { 0 };
        m.encode_lit(rc, prev, data[pos], mb, *state >= 7, out);
        *state = next_lit(*state);
    } else if dist_code < 4 {
        let ri = dist_code as usize;
        rc.encode_bit_11(&mut m.is_match[(*state << 2) + ps], true, out);
        rc.encode_bit_11(&mut m.is_rep[*state], true, out);
        if ri == 0 {
            rc.encode_bit_11(&mut m.is_rep0[*state], false, out);
            if len == 1 {
                rc.encode_bit_11(&mut m.is_rep0_long[(*state << 2) + ps], false, out);
                *state = next_srep(*state);
                return;
            }
            rc.encode_bit_11(&mut m.is_rep0_long[(*state << 2) + ps], true, out);
        } else {
            rc.encode_bit_11(&mut m.is_rep0[*state], true, out);
            if ri == 1 { rc.encode_bit_11(&mut m.is_rep1[*state], false, out); }
            else {
                rc.encode_bit_11(&mut m.is_rep1[*state], true, out);
                rc.encode_bit_11(&mut m.is_rep2[*state], ri == 3, out);
            }
            reps[..=ri].rotate_right(1);
        }
        m.rep_len_m.encode(rc, len - 2, ps, out);
        *state = next_rep(*state);
    } else {
        let dist = dist_code - 4;
        rc.encode_bit_11(&mut m.is_match[(*state << 2) + ps], true, out);
        rc.encode_bit_11(&mut m.is_rep[*state], false, out);
        m.len_m.encode(rc, len - 2, ps, out);
        m.encode_dist(rc, dist - 1, len - 2, out);
        reps.rotate_right(1);
        reps[0] = dist;
        *state = next_match(*state);
    }
}

/// Decodes a `MODE_OPT_LZ` block into `out`, returning wire bytes consumed.
pub fn decode_opt_lz_block(
    sc: &mut OptLzScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>,
) -> Option<usize> {
    if expected_len == 0 { return Some(0); }
    let flags = *wire.first()?;
    let allowed = OPT_FLAG_X86 | OPT_FLAG_ARM64;
    if (flags & !allowed) != 0 || (flags & allowed) == allowed { return None; }
    let use_x86 = (flags & OPT_FLAG_X86) != 0;
    let use_arm64 = (flags & OPT_FLAG_ARM64) != 0;
    let (rc_len, u) = decode_varint(wire.get(1..)?)?;
    let rc_start = 1usize.checked_add(u)?;
    let rc_end = rc_start.checked_add(rc_len)?;
    let rc_bytes = wire.get(rc_start..rc_end)?;
    sc.model.reset();
    let mut rc = RangeDec::new(rc_bytes)?;
    let saved = out.len();
    out.try_reserve(expected_len).ok()?;
    out.resize(saved + expected_len, 0);
    let dst = &mut out[saved..saved + expected_len];
    let m = &mut sc.model;
    let (mut pos, mut state, mut reps) = (0usize, 0usize, [1usize; 4]);
    while pos < expected_len {
        let ps = pos & POS_MASK;
        if !rc.decode_bit_11(&mut m.is_match[(state << 2) + ps])? {
            let prev = if pos > 0 { dst[pos - 1] } else { 0 };
            let mb = if reps[0] <= pos { dst[pos - reps[0]] } else { 0 };
            dst[pos] = m.decode_lit(&mut rc, prev, mb, state >= 7)?;
            pos += 1;
            state = next_lit(state);
        } else {
            let (dist, len) = if rc.decode_bit_11(&mut m.is_rep[state])? {
                if !rc.decode_bit_11(&mut m.is_rep0[state])? {
                    if !rc.decode_bit_11(&mut m.is_rep0_long[(state << 2) + ps])? {
                        if reps[0] > pos { out.truncate(saved); return None; }
                        dst[pos] = dst[pos - reps[0]];
                        pos += 1;
                        state = next_srep(state);
                        continue;
                    }
                    let l = 2 + m.rep_len_m.decode(&mut rc, ps)?;
                    state = next_rep(state);
                    (reps[0], l)
                } else {
                    let ri = if !rc.decode_bit_11(&mut m.is_rep1[state])? { 1 }
                        else if !rc.decode_bit_11(&mut m.is_rep2[state])? { 2 } else { 3 };
                    let d = reps[ri];
                    reps[..=ri].rotate_right(1);
                    let l = 2 + m.rep_len_m.decode(&mut rc, ps)?;
                    state = next_rep(state);
                    (d, l)
                }
            } else {
                let l = 2 + m.len_m.decode(&mut rc, ps)?;
                let d = m.decode_dist(&mut rc, l - 2)?;
                reps.rotate_right(1);
                reps[0] = d;
                state = next_match(state);
                (d, l)
            };
            if dist == 0 || dist > pos || len > expected_len - pos { out.truncate(saved); return None; }
            for i in 0..len { dst[pos + i] = dst[pos + i - dist]; }
            pos += len;
        }
    }
    if !rc.is_eof_ok() { out.truncate(saved); return None; }
    if use_x86 { x86_branch_transform(dst, true); }
    else if use_arm64 { arm64_branch_transform(dst, true); }
    Some(rc_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_lz_edge_sizes_and_above_chain_len_roundtrip() {
        let mut sc = OptLzScratch::new();
        let mut wire = Vec::new();
        let mut out = Vec::new();
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut sizes: Vec<usize> = (0..=32).collect();
        sizes.extend_from_slice(&[1023, 1024, 1025, 1026]);
        for &n in &sizes {
            let mut src = Vec::with_capacity(n);
            for i in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let b = if (i & 3) == 0 { (state >> 56) as u8 & 7 } else { (i & 3) as u8 };
                src.push(b);
            }
            wire.clear();
            encode_opt_lz_block(&mut sc, &src, &mut wire);
            out.clear();
            assert_eq!(decode_opt_lz_block(&mut sc, &wire, n, &mut out), Some(wire.len()));
            assert_eq!(out, src, "edge size {n} mismatch");
        }
        // Large input > CHAIN_LEN (4_194_304) exercising bt4 window wrap and zero-cycle termination.
        let big_n = CHAIN_LEN + 8_192;
        let mut big = Vec::with_capacity(big_n);
        for i in 0..big_n {
            big.push(if (i & 31) == 31 { (i >> 5) as u8 } else { (i & 7) as u8 });
        }
        wire.clear();
        encode_opt_lz_block(&mut sc, &big, &mut wire);
        out.clear();
        assert_eq!(decode_opt_lz_block(&mut sc, &wire, big_n, &mut out), Some(wire.len()));
        assert_eq!(out, big);

        let mut arm = Vec::with_capacity(8192);
        for i in 0..2048u32 {
            let w = if (i & 7) == 0 { 0x9400_0000 | ((0x0001_0000u32.wrapping_sub(i)) & 0x03FF_FFFF) }
                else if (i & 7) == 4 { 0x1400_0000 | ((0x0000_0400u32.wrapping_sub(i)) & 0x03FF_FFFF) }
                else { 0xAA00_03E0u32 ^ (i & 31) };
            arm.extend_from_slice(&w.to_le_bytes());
        }
        wire.clear();
        encode_opt_lz_block(&mut sc, &arm, &mut wire);
        assert_eq!(wire[0], OPT_FLAG_ARM64);
        out.clear();
        assert_eq!(decode_opt_lz_block(&mut sc, &wire, arm.len(), &mut out), Some(wire.len()));
        assert_eq!(out, arm);
        wire[0] = OPT_FLAG_X86 | OPT_FLAG_ARM64;
        assert!(decode_opt_lz_block(&mut sc, &wire, arm.len(), &mut out).is_none());
    }
}
