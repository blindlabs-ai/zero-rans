#![forbid(unsafe_code)]
//! Multi-megabyte Burrows-Wheeler block transform with exact-bijection x86 and ARM64 branch
//! filters, dual-rate context-modeled adaptive binary range coding, and 8-way LF-inverse.

use alloc::vec;
use alloc::vec::Vec;

use super::filters::load32;
use super::range_rc::{DualProb, RangeDec, RangeEnc};
use super::rans8::{decode_varint, encode_varint};

const MAX_U16_BLOCK: usize = 65_536;
const MAX_BWT_BLOCK: usize = 1 << 24;
const EMPTY: u32 = u32::MAX;
const BWT_FLAG_X86: u8 = 0x01;
const BWT_FLAG_ARM64: u8 = 0x02;

trait SaisSym: Copy + Eq { fn idx(self) -> usize; }
impl SaisSym for u8 { #[inline(always)] fn idx(self) -> usize { self as usize } }
impl SaisSym for u32 { #[inline(always)] fn idx(self) -> usize { self as usize } }

fn prefix_sum(bkt: &[u32], ptrs: &mut [u32], ends: bool) {
    let mut sum = 0u32;
    for (p, &c) in ptrs.iter_mut().zip(bkt) {
        if ends { sum += c; *p = sum; } else { *p = sum; sum += c; }
    }
}

fn lms_eq<T: SaisSym>(s: &[T], typ: &[u8], a: usize, b: usize, n: usize) -> bool {
    if s[a] != s[b] { return false; }
    let (mut i, mut j) = (a + 1, b + 1);
    while i < n && j < n && s[i] == s[j] && (typ[i] & 1) == (typ[j] & 1) {
        let (li, lj) = (typ[i] & 2, typ[j] & 2);
        if (li | lj) != 0 { return li == lj; }
        i += 1;
        j += 1;
    }
    false
}

fn sais_induce<T: SaisSym>(s: &[T], sa: &mut [u32], typ: &[u8], bkt: &[u32], ptrs: &mut [u32]) {
    let (n, lim) = (s.len(), s.len() as u32);
    prefix_sum(bkt, ptrs, false);
    let last_c = s[n - 1].idx();
    sa[ptrs[last_c] as usize] = (n - 1) as u32;
    ptrs[last_c] += 1;
    for r in 0..n {
        let cur = sa[r];
        if cur.wrapping_sub(1) < lim {
            let prev = (cur as usize) - 1;
            if (typ[prev] & 1) == 0 {
                let c = s[prev].idx();
                sa[ptrs[c] as usize] = prev as u32;
                ptrs[c] += 1;
            }
        }
    }
    prefix_sum(bkt, ptrs, true);
    for r in (0..n).rev() {
        let cur = sa[r];
        if cur.wrapping_sub(1) < lim {
            let prev = (cur as usize) - 1;
            if (typ[prev] & 1) != 0 {
                let c = s[prev].idx();
                ptrs[c] -= 1;
                sa[ptrs[c] as usize] = prev as u32;
            }
        }
    }
}

fn sais_build<T: SaisSym>(s: &[T], alpha: usize, sa: &mut [u32]) {
    let n = s.len();
    if n == 0 { return; }
    if n == 1 { sa[0] = 0; return; }
    if n == 2 {
        let ord = s[0].idx() < s[1].idx();
        sa[0] = u32::from(!ord);
        sa[1] = u32::from(ord);
        return;
    }
    let mut bkt = vec![0u32; alpha];
    for x in s { bkt[x.idx()] += 1; }
    if bkt[s[0].idx()] as usize == n {
        for r in 0..n { sa[r] = (n - 1 - r) as u32; }
        return;
    }
    let mut typ = vec![0u8; n];
    let mut prev_s = 0u8;
    for i in (0..n - 1).rev() {
        let (a, b) = (s[i].idx(), s[i + 1].idx());
        let cur_s = if a < b { 1 } else if a > b { 0 } else { prev_s };
        typ[i] = cur_s;
        prev_s = cur_s;
    }
    let mut ptrs = vec![0u32; alpha];
    prefix_sum(&bkt, &mut ptrs, true);
    sa[..n].fill(EMPTY);
    let mut num_lms = 0usize;
    for i in 1..n {
        if (typ[i] & 1) != 0 && (typ[i - 1] & 1) == 0 {
            typ[i] |= 2;
            let c = s[i].idx();
            ptrs[c] -= 1;
            sa[ptrs[c] as usize] = i as u32;
            num_lms += 1;
        }
    }
    if num_lms > 0 {
        sais_induce(s, &mut sa[..n], &typ, &bkt, &mut ptrs);
        let mut m = 0usize;
        for r in 0..n {
            let p = sa[r] as usize;
            if (typ[p] & 2) != 0 { sa[m] = p as u32; m += 1; }
        }
        sa[num_lms..n].fill(EMPTY);
        let (mut name, mut prev_p) = (0u32, sa[0] as usize);
        sa[num_lms + (prev_p >> 1)] = 0;
        for r in 1..num_lms {
            let cur_p = sa[r] as usize;
            if !lms_eq(s, &typ, prev_p, cur_p, n) { name += 1; }
            sa[num_lms + (cur_p >> 1)] = name;
            prev_p = cur_p;
        }
        let next_alpha = (name as usize) + 1;
        let (mut s1, mut lms_pos) = (Vec::with_capacity(num_lms), Vec::with_capacity(num_lms));
        for i in 1..n {
            if (typ[i] & 2) != 0 { s1.push(sa[num_lms + (i >> 1)]); lms_pos.push(i as u32); }
        }
        let mut sa1 = vec![0u32; num_lms];
        if next_alpha == num_lms {
            for (idx, &nm) in s1.iter().enumerate() { sa1[nm as usize] = idx as u32; }
        } else { sais_build(&s1, next_alpha, &mut sa1); }
        sa[..n].fill(EMPTY);
        prefix_sum(&bkt, &mut ptrs, true);
        for r in (0..num_lms).rev() {
            let p = lms_pos[sa1[r] as usize];
            let c = s[p as usize].idx();
            ptrs[c] -= 1;
            sa[ptrs[c] as usize] = p;
        }
    }
    sais_induce(s, &mut sa[..n], &typ, &bkt, &mut ptrs);
}

#[inline(always)]
fn is_rip_op(op: u8) -> bool {
    matches!(op, 0x01 | 0x03 | 0x29 | 0x2B | 0x39 | 0x3B | 0x85 | 0x89 | 0x8B | 0x8D | 0xFF)
}

#[inline(always)]
fn x86_match_disp(buf: &[u8], i: usize) -> Option<(usize, usize)> {
    let n = buf.len();
    if buf[i] == 0xE8 || buf[i] == 0xE9 {
        Some((i + 1, 5))
    } else if i + 6 <= n && buf[i] == 0x0F && (buf[i + 1] & 0xF0) == 0x80 {
        Some((i + 2, 6))
    } else if i + 7 <= n
        && (buf[i] & 0xF0) == 0x40
        && is_rip_op(buf[i + 1])
        && (buf[i + 2] & 0xC7) == 0x05
    {
        Some((i + 3, 7))
    } else {
        None
    }
}

/// Exact-bijection x86_64 relative branch and REX RIP-relative displacement filter.
/// Operates on the closed 25-bit signed displacement subgroup (`high byte in {0x00, 0xFF}`).
pub fn x86_branch_transform(buf: &mut [u8], inv: bool) -> usize {
    let (n, mut i, mut hits) = (buf.len(), 0usize, 0usize);
    while i + 5 <= n {
        let Some((disp_off, step)) = x86_match_disp(buf, i) else {
            i += 1;
            continue;
        };
        let v = load32(buf, disp_off);
        let u = v.wrapping_add(0x0100_0000);
        if u < 0x0200_0000 {
            let pc = (i + step) as u32;
            let u2 = if inv { u.wrapping_sub(pc) } else { u.wrapping_add(pc) } & 0x01FF_FFFF;
            let v2 = u2.wrapping_sub(0x0100_0000).to_le_bytes();
            buf[disp_off..disp_off + 4].copy_from_slice(&v2);
            hits += 1;
        }
        i += step;
    }
    hits
}

/// Returns `true` when `src` has x86_64 branch/RIP-relative displacement density warranting filtering.
pub fn should_apply_x86(src: &[u8]) -> bool {
    let n = src.len();
    if n < 4096 { return false; }
    let (mut i, mut hits) = (0usize, 0usize);
    while i + 5 <= n {
        let Some((disp_off, step)) = x86_match_disp(src, i) else {
            i += 1;
            continue;
        };
        let hi = src[disp_off + 3];
        if hi == 0x00 || hi == 0xFF { hits += 1; }
        i += step;
    }
    hits >= 32 && hits.saturating_mul(256) >= n
}

/// Exact-bijection ARM64 `B` and `BL` 26-bit PC-relative instruction-word offset filter.
/// Operates on 4-byte-aligned words while preserving top 6 opcode bits `[31:26]`.
pub fn arm64_branch_transform(buf: &mut [u8], inv: bool) -> usize {
    let (n, mut i, mut hits) = (buf.len(), 0usize, 0usize);
    while i + 4 <= n {
        let w = load32(buf, i);
        if (w & 0x7C00_0000) == 0x1400_0000 {
            let idx = (i >> 2) as u32;
            let imm = w & 0x03FF_FFFF;
            let imm2 = if inv { imm.wrapping_sub(idx) } else { imm.wrapping_add(idx) } & 0x03FF_FFFF;
            buf[i..i + 4].copy_from_slice(&((w & 0xFC00_0000) | imm2).to_le_bytes());
            hits += 1;
        }
        i += 4;
    }
    hits
}

/// Returns `true` when `src` has ARM64 `B`/`BL` branch and `LDR`/`STR`/`ADD`/`MOV`/`RET` ISA density.
pub fn should_apply_arm64(src: &[u8]) -> bool {
    let n = src.len();
    if n < 4096 { return false; }
    let (mut i, mut hits, mut isa_ops) = (0usize, 0usize, 0usize);
    while i + 4 <= n {
        let w = load32(src, i);
        if (w & 0x7C00_0000) == 0x1400_0000 {
            let top = w & 0x0380_0000;
            if top == 0 || top == 0x0380_0000 { hits += 1; }
        }
        if (w & 0xFFC0_0000) == 0xF940_0000
            || (w & 0xFFC0_0000) == 0xF900_0000
            || (w & 0xFF80_0000) == 0x9100_0000
            || (w & 0xFFE0_FFE0) == 0xAA00_03E0
            || w == 0xD65F_03C0
        {
            isa_ops += 1;
        }
        i += 4;
    }
    hits >= 32 && hits.saturating_mul(256) >= n && isa_ops.saturating_mul(64) >= (n >> 2)
}

#[inline(always)]
fn front_class(b: u8) -> usize {
    match b {
        0 => 0,
        1..=31 => 1,
        32..=47 | 58..=64 | 91..=96 | 123..=126 => 2,
        48..=57 => 3,
        65..=90 => 4,
        97..=122 => 5,
        127..=254 => 6,
        255 => 7,
    }
}

#[inline(always)]
fn zrun_class(z: usize) -> usize {
    match z { 0 => 0, 1 => 1, 2..=3 => 2, 4..=15 => 3, _ => 4 }
}

/// L1-resident (`~19 KiB`) adaptive dual-rate probability model for BWT+MTF streams.
struct BwtModel {
    z_nz: Vec<DualProb>,      // [8 front * 8 prev_exp * 5 prev_zc] = 320
    z_exp: Vec<DualProb>,     // [8 front * 4 prev_exp_c * 24 zk] = 768
    z_mant: Vec<DualProb>,    // [24 zk * 4] = 96
    r_is1: Vec<DualProb>,     // [8 front * 5 zc * 8 prev_exp * 4 streak1] = 1280
    r_exp: Vec<DualProb>,     // [8 front * 5 zc * 8 prev_exp * 6] = 1920
    r_mant: Vec<DualProb>,    // [256 * 2] = 512
}

impl BwtModel {
    fn new() -> Self {
        Self {
            z_nz: vec![DualProb::INIT; 320],
            z_exp: vec![DualProb::INIT; 768],
            z_mant: vec![DualProb::INIT; 96],
            r_is1: vec![DualProb::INIT; 1280],
            r_exp: vec![DualProb::INIT; 1920],
            r_mant: vec![DualProb::INIT; 512],
        }
    }
    fn reset(&mut self) {
        self.z_nz.fill(DualProb::INIT);
        self.z_exp.fill(DualProb::INIT);
        self.z_mant.fill(DualProb::INIT);
        self.r_is1.fill(DualProb::INIT);
        self.r_exp.fill(DualProb::INIT);
        self.r_mant.fill(DualProb::INIT);
    }
    #[inline(always)]
    fn encode_zrun(&mut self, rc: &mut RangeEnc, zrun: usize, fc: usize, pexp: usize, pzc: usize, out: &mut Vec<u8>) {
        let nz = zrun > 0;
        let idx0 = ((fc << 3) | pexp) * 5 + pzc;
        rc.encode_bit_12(&mut self.z_nz[idx0], nz, out);
        if !nz { return; }
        let k = (31 - (zrun as u32).leading_zeros()) as usize;
        let eb = ((fc << 2) | (pexp >> 1)) * 24;
        for step in 0..k {
            rc.encode_bit_12(&mut self.z_exp[eb + step], true, out);
        }
        if k < 23 { rc.encode_bit_12(&mut self.z_exp[eb + k], false, out); }
        let mant = zrun - (1usize << k);
        let top = k.min(2);
        let mut pref = 1usize;
        for bi in (0..top).rev() {
            let bit = ((mant >> (k - top + bi)) & 1) != 0;
            rc.encode_bit_12(&mut self.z_mant[k * 4 + pref], bit, out);
            pref = (pref << 1) | usize::from(bit);
        }
        for bi in (0..k.saturating_sub(2)).rev() {
            rc.encode_direct_bit(((mant >> bi) & 1) != 0, out);
        }
    }
    #[inline(always)]
    fn decode_zrun(&mut self, rc: &mut RangeDec<'_>, fc: usize, pexp: usize, pzc: usize) -> Option<usize> {
        let idx0 = ((fc << 3) | pexp) * 5 + pzc;
        if !rc.decode_bit_12(&mut self.z_nz[idx0])? { return Some(0); }
        let eb = ((fc << 2) | (pexp >> 1)) * 24;
        let mut k = 0usize;
        while k < 23 && rc.decode_bit_12(&mut self.z_exp[eb + k])? { k += 1; }
        let mut mant = 0usize;
        let top = k.min(2);
        let mut pref = 1usize;
        for _ in 0..top {
            let bit = rc.decode_bit_12(&mut self.z_mant[k * 4 + pref])?;
            mant = (mant << 1) | usize::from(bit);
            pref = (pref << 1) | usize::from(bit);
        }
        for _ in 0..k.saturating_sub(2) {
            let bit = rc.decode_direct_bit()?;
            mant = (mant << 1) | usize::from(bit);
        }
        Some((1usize << k) + mant)
    }
    #[inline(always)]
    fn encode_rank(
        &mut self, rc: &mut RangeEnc, rank: usize, fc: usize, zc: usize, pexp: usize, s1: usize, out: &mut Vec<u8>,
    ) -> usize {
        let i1 = (((fc * 5 + zc) << 3) | pexp) * 4 + s1;
        let gt1 = rank > 1;
        rc.encode_bit_12(&mut self.r_is1[i1], gt1, out);
        if !gt1 { return 0; }
        let exp = (31 - (rank as u32).leading_zeros()) as usize; // 1..=7
        let eb = (((fc * 5 + zc) << 3) | pexp) * 6;
        for s in 1..exp { rc.encode_bit_12(&mut self.r_exp[eb + s - 1], true, out); }
        if exp < 7 { rc.encode_bit_12(&mut self.r_exp[eb + exp - 1], false, out); }
        let mb = if pexp <= 1 { 0 } else { 256 };
        let base = 1usize << exp;
        let mut node = 1usize;
        for bi in (0..exp).rev() {
            let bit = ((rank >> bi) & 1) != 0;
            rc.encode_bit_12(&mut self.r_mant[mb + base + node - 1], bit, out);
            node = (node << 1) | usize::from(bit);
        }
        exp
    }
    #[inline(always)]
    fn decode_rank(
        &mut self, rc: &mut RangeDec<'_>, fc: usize, zc: usize, pexp: usize, s1: usize,
    ) -> Option<(usize, usize)> {
        let i1 = (((fc * 5 + zc) << 3) | pexp) * 4 + s1;
        if !rc.decode_bit_12(&mut self.r_is1[i1])? { return Some((1, 0)); }
        let eb = (((fc * 5 + zc) << 3) | pexp) * 6;
        let mut exp = 1usize;
        while exp < 7 && rc.decode_bit_12(&mut self.r_exp[eb + exp - 1])? { exp += 1; }
        let mb = if pexp <= 1 { 0 } else { 256 };
        let base = 1usize << exp;
        let mut node = 1usize;
        let mut mant = 0usize;
        for _ in 0..exp {
            let bit = rc.decode_bit_12(&mut self.r_mant[mb + base + node - 1])?;
            mant = (mant << 1) | usize::from(bit);
            node = (node << 1) | usize::from(bit);
        }
        Some((base + mant, exp))
    }
}

#[inline(always)]
fn shift_u64_rank(w: u64, rank: usize, ins: u8) -> u64 {
    let sh = (rank as u32) << 3;
    let (lo, hi) = ((1u64 << sh) - 1, (!0u64 << 8) << sh);
    (w & hi) | ((w & lo) << 8) | (ins as u64)
}

#[inline(always)]
fn mtf_push_cold(hot: &mut [u64; 2], cold: &mut [u8; 240], cidx: usize, b: u8) {
    let ev1 = (hot[1] >> 56) as u8;
    cold.copy_within(0..cidx, 1);
    cold[0] = ev1;
    hot[1] = (hot[1] << 8) | (hot[0] >> 56);
    hot[0] = (hot[0] << 8) | (b as u64);
}

#[inline(always)]
fn init_mtf() -> ([u64; 2], [u8; 240]) {
    let mut cold = [0u8; 240];
    for i in 0..240usize { cold[i] = (i + 16) as u8; }
    ([0x0706_0504_0302_0100u64, 0x0F0E_0D0C_0B0A_0908u64], cold)
}

fn mtf_range_encode(bwt: &[u8], model: &mut BwtModel, rc_buf: &mut Vec<u8>) {
    model.reset();
    rc_buf.clear();
    let mut rc = RangeEnc::new();
    let (mut hot, mut cold) = init_mtf();
    let (ones, highs, n, small) = (0x0101_0101_0101_0101u64, 0x8080_8080_8080_8080u64, bwt.len(), bwt.len() <= 131_072);
    let (mut i, mut zrun, mut pexp, mut pzc, mut s1) = (0usize, 0usize, 0usize, 0usize, 0usize);
    while i < n {
        let (front, b) = (hot[0] as u8, bwt[i]);
        if b == front {
            let start = i;
            i += 1;
            if i < n && bwt[i] == front {
                i += 1;
                while i + 8 <= n && bwt[i..i + 8] == [front; 8] { i += 8; }
                while i < n && bwt[i] == front { i += 1; }
            }
            zrun += i - start;
            continue;
        }
        let fc = if small { front_class(front) >> 1 } else { front_class(front) };
        let pe = if small { pexp >> 1 } else { pexp };
        model.encode_zrun(&mut rc, zrun, fc, pe, pzc, rc_buf);
        let zc = zrun_class(zrun);
        zrun = 0;
        let bpat = (b as u64).wrapping_mul(ones);
        let eq0 = hot[0] ^ bpat;
        let hz0 = eq0.wrapping_sub(ones) & !eq0 & highs;
        let rank = if hz0 != 0 {
            let r = (hz0.trailing_zeros() >> 3) as usize;
            hot[0] = shift_u64_rank(hot[0], r, b);
            r
        } else {
            let eq1 = hot[1] ^ bpat;
            let hz1 = eq1.wrapping_sub(ones) & !eq1 & highs;
            if hz1 != 0 {
                let r1 = (hz1.trailing_zeros() >> 3) as usize;
                hot[1] = shift_u64_rank(hot[1], r1, (hot[0] >> 56) as u8);
                hot[0] = (hot[0] << 8) | (b as u64);
                r1 + 8
            } else {
                let mut cidx = 0usize;
                while cold[cidx] != b { cidx += 1; }
                mtf_push_cold(&mut hot, &mut cold, cidx, b);
                cidx + 16
            }
        };
        let exp = model.encode_rank(&mut rc, rank, fc, zc, pe, s1, rc_buf);
        s1 = if rank == 1 { (s1 + 1).min(3) } else { 0 };
        pexp = exp;
        pzc = zc;
        i += 1;
    }
    let fc = if small { front_class(hot[0] as u8) >> 1 } else { front_class(hot[0] as u8) };
    let pe = if small { pexp >> 1 } else { pexp };
    model.encode_zrun(&mut rc, zrun, fc, pe, pzc, rc_buf);
    rc.finish(rc_buf);
}

fn mtf_range_decode(rc_bytes: &[u8], model: &mut BwtModel, out: &mut [u8]) -> bool {
    model.reset();
    let Some(mut rc) = RangeDec::new(rc_bytes) else { return false; };
    let (mut hot, mut cold) = init_mtf();
    let orig_len = out.len();
    let (small, mut pos, mut pexp, mut pzc, mut s1) = (orig_len <= 131_072, 0usize, 0usize, 0usize, 0usize);
    while pos < orig_len {
        let front = hot[0] as u8;
        let fc = if small { front_class(front) >> 1 } else { front_class(front) };
        let pe = if small { pexp >> 1 } else { pexp };
        let Some(z) = model.decode_zrun(&mut rc, fc, pe, pzc) else { return false; };
        if z > orig_len - pos { return false; }
        if z <= 8 && pos + 8 <= orig_len {
            let fill64 = (front as u64).wrapping_mul(0x0101_0101_0101_0101);
            out[pos..pos + 8].copy_from_slice(&fill64.to_le_bytes());
        } else if z > 0 {
            out[pos..pos + z].fill(front);
        }
        pos += z;
        if pos == orig_len { break; }
        let zc = zrun_class(z);
        let Some((rank, exp)) = model.decode_rank(&mut rc, fc, zc, pe, s1) else { return false; };
        let sym = if rank < 16 {
            let sh = ((rank & 7) as u32) << 3;
            let m_hi = 0u64.wrapping_sub((rank >= 8) as u64);
            let tw = (hot[0] & !m_hi) | (hot[1] & m_hi);
            let ob = ((tw >> sh) & 0xFF) as u8;
            let (lo, hi) = ((1u64 << sh) - 1, (!0u64 << 8) << sh);
            let c_in = ((ob as u64) & !m_hi) | ((hot[0] >> 56) & m_hi);
            let part = (tw & hi) | ((tw & lo) << 8) | c_in;
            hot[0] = (part & !m_hi) | (((hot[0] << 8) | (ob as u64)) & m_hi);
            hot[1] = (hot[1] & !m_hi) | (part & m_hi);
            ob
        } else {
            let cidx = rank - 16;
            if cidx >= 240 { return false; }
            let ob = cold[cidx];
            mtf_push_cold(&mut hot, &mut cold, cidx, ob);
            ob
        };
        out[pos] = sym;
        pos += 1;
        s1 = if rank == 1 { (s1 + 1).min(3) } else { 0 };
        pexp = exp;
        pzc = zc;
    }
    rc.is_eof_ok()
}

fn build_lf_bwt(bwt: &[u8], pid_0: usize, lf_bwt: &mut [u32]) {
    let q = bwt.len() >> 2;
    let (s0, r0) = bwt.split_at(q);
    let (s1, r1) = r0.split_at(q);
    let (s2, s3) = r1.split_at(q);
    let mut cnt = [[0u32; 256]; 4];
    for i in 0..q {
        cnt[0][s0[i] as usize] += 1; cnt[1][s1[i] as usize] += 1;
        cnt[2][s2[i] as usize] += 1; cnt[3][s3[i] as usize] += 1;
    }
    for &b in &s3[q..] { cnt[3][b as usize] += 1; }
    let (mut off, mut sum) = ([[0u32; 256]; 4], 0u32);
    for b in 0..256usize {
        off[0][b] = sum; off[1][b] = sum + cnt[0][b];
        off[2][b] = off[1][b] + cnt[1][b]; off[3][b] = off[2][b] + cnt[2][b];
        sum += cnt[0][b] + cnt[1][b] + cnt[2][b] + cnt[3][b];
    }
    let (l0, lr0) = lf_bwt.split_at_mut(q);
    let (l1, lr1) = lr0.split_at_mut(q);
    let (l2, l3) = lr1.split_at_mut(q);
    let mut push_lf = |lane: usize, slot: &mut u32, b: u8| {
        let d = off[lane][b as usize] as usize;
        off[lane][b as usize] = (d + 1) as u32;
        *slot = ((d + usize::from(d < pid_0)) as u32) | ((b as u32) << 24);
    };
    for i in 0..q {
        push_lf(0, &mut l0[i], s0[i]); push_lf(1, &mut l1[i], s1[i]);
        push_lf(2, &mut l2[i], s2[i]); push_lf(3, &mut l3[i], s3[i]);
    }
    for i in q..s3.len() { push_lf(3, &mut l3[i], s3[i]); }
}

fn bwt_inverse_1way(bwt: &[u8], primary0: usize, lf: &mut [u32], out: &mut [u8]) {
    build_lf_bwt(bwt, primary0, lf);
    let mut p = 0usize;
    for slot in out.iter_mut().rev() {
        let v = lf[p];
        p = (v & 0x00FF_FFFF) as usize;
        *slot = (v >> 24) as u8;
    }
}

fn bwt_inverse_8way(bwt: &[u8], primaries: [usize; 8], lf: &mut [u32], out: &mut [u8]) {
    let n = bwt.len();
    if n < 64 { bwt_inverse_1way(bwt, primaries[0], lf, out); return; }
    build_lf_bwt(bwt, primaries[0], lf);
    let seg_len = (n + 7) >> 3;
    let s7_len = n - 7 * seg_len;
    let (s0, r0) = out.split_at_mut(seg_len); let (s1, r1) = r0.split_at_mut(seg_len);
    let (s2, r2) = r1.split_at_mut(seg_len); let (s3, r3) = r2.split_at_mut(seg_len);
    let (s4, r4) = r3.split_at_mut(seg_len); let (s5, r5) = r4.split_at_mut(seg_len);
    let (s6, s7) = r5.split_at_mut(seg_len);
    let mut p = [
        primaries[1], primaries[2], primaries[3], primaries[4], primaries[5], primaries[6], primaries[7], 0,
    ];
    let mut step = seg_len;
    while step > s7_len {
        step -= 1;
        let (v0, v1, v2, v3) = (lf[p[0]], lf[p[1]], lf[p[2]], lf[p[3]]);
        let (v4, v5, v6) = (lf[p[4]], lf[p[5]], lf[p[6]]);
        p[0] = (v0 & 0x00FF_FFFF) as usize; p[1] = (v1 & 0x00FF_FFFF) as usize;
        p[2] = (v2 & 0x00FF_FFFF) as usize; p[3] = (v3 & 0x00FF_FFFF) as usize;
        p[4] = (v4 & 0x00FF_FFFF) as usize; p[5] = (v5 & 0x00FF_FFFF) as usize;
        p[6] = (v6 & 0x00FF_FFFF) as usize;
        s0[step] = (v0 >> 24) as u8; s1[step] = (v1 >> 24) as u8; s2[step] = (v2 >> 24) as u8;
        s3[step] = (v3 >> 24) as u8; s4[step] = (v4 >> 24) as u8; s5[step] = (v5 >> 24) as u8;
        s6[step] = (v6 >> 24) as u8;
    }
    while step > 0 {
        step -= 1;
        let (v0, v1, v2, v3) = (lf[p[0]], lf[p[1]], lf[p[2]], lf[p[3]]);
        let (v4, v5, v6, v7) = (lf[p[4]], lf[p[5]], lf[p[6]], lf[p[7]]);
        p[0] = (v0 & 0x00FF_FFFF) as usize; p[1] = (v1 & 0x00FF_FFFF) as usize;
        p[2] = (v2 & 0x00FF_FFFF) as usize; p[3] = (v3 & 0x00FF_FFFF) as usize;
        p[4] = (v4 & 0x00FF_FFFF) as usize; p[5] = (v5 & 0x00FF_FFFF) as usize;
        p[6] = (v6 & 0x00FF_FFFF) as usize; p[7] = (v7 & 0x00FF_FFFF) as usize;
        s0[step] = (v0 >> 24) as u8; s1[step] = (v1 >> 24) as u8; s2[step] = (v2 >> 24) as u8;
        s3[step] = (v3 >> 24) as u8; s4[step] = (v4 >> 24) as u8; s5[step] = (v5 >> 24) as u8;
        s6[step] = (v6 >> 24) as u8; s7[step] = (v7 >> 24) as u8;
    }
}

/// Reusable scratch workspace for BWT forward/inverse transforms and range coding.
pub struct BwtScratch {
    sa: Vec<u32>,
    work: Vec<u8>,
    bwt: Vec<u8>,
    rc_buf: Vec<u8>,
    lf: Vec<u32>,
    model: BwtModel,
}

impl Default for BwtScratch {
    fn default() -> Self { Self::new() }
}

impl BwtScratch {
    /// Allocates a new reusable `BwtScratch`.
    pub fn new() -> Self {
        Self {
            sa: Vec::new(), work: Vec::new(), bwt: Vec::new(),
            rc_buf: Vec::new(), lf: Vec::new(), model: BwtModel::new(),
        }
    }
}

/// Encodes `src` (up to `16 MiB`) using optional x86/ARM64 branch transform + SA-IS BWT + range coding.
pub fn encode_bwt_block(sc: &mut BwtScratch, src: &[u8], out: &mut Vec<u8>) {
    let n = src.len();
    if n == 0 { return; }
    if n == 1 { out.push(src[0]); return; }
    assert!(n <= MAX_BWT_BLOCK, "bwt_block exceeds 16 MiB");
    let use_x86 = should_apply_x86(src);
    let use_arm64 = !use_x86 && should_apply_arm64(src);
    let data: &[u8] = if use_x86 || use_arm64 {
        sc.work.clear();
        sc.work.extend_from_slice(src);
        if use_x86 { x86_branch_transform(&mut sc.work, false); }
        else { arm64_branch_transform(&mut sc.work, false); }
        &sc.work
    } else {
        src
    };
    if sc.sa.len() < n { sc.sa.resize(n, 0); }
    if sc.bwt.len() < n { sc.bwt.resize(n, 0); }
    let BwtScratch { sa, bwt, rc_buf, model, .. } = sc;
    let sa_n = &mut sa[..n];
    sais_build(data, 256, sa_n);
    let pid_0 = sa_n.iter().position(|&x| x == 0).unwrap_or(0);
    let mut primaries = [0usize; 8];
    primaries[0] = pid_0;
    let bwt_n = &mut bwt[..n];
    bwt_n[0] = data[n - 1];
    let seg_len = (n + 7) >> 3;
    let recip = if n >= 64 && (n & (n - 1)) != 0 { (1u64 << 40).div_ceil(seg_len as u64) } else { 0 };
    let (mask, sh) = (seg_len.saturating_sub(1), seg_len.trailing_zeros());
    let mut record = |r: usize, bwt_idx: usize| {
        let p = sa_n[r] as usize;
        bwt_n[bwt_idx] = data[p - 1];
        if n >= 64 {
            if recip == 0 {
                if (p & mask) == 0 { primaries[p >> sh] = bwt_idx; }
            } else {
                let q = (((p as u64) * recip) >> 40) as usize;
                if q * seg_len == p && q < 8 { primaries[q] = bwt_idx; }
            }
        }
    };
    for r in 0..pid_0 { record(r, r + 1); }
    for r in (pid_0 + 1)..n { record(r, r); }
    let flags = if use_x86 { BWT_FLAG_X86 } else if use_arm64 { BWT_FLAG_ARM64 } else { 0 };
    out.push(flags);
    for &p in &primaries {
        if n <= MAX_U16_BLOCK { out.extend_from_slice(&(p as u16).to_le_bytes()); }
        else { out.extend_from_slice(&(p as u32).to_le_bytes()); }
    }
    mtf_range_encode(bwt_n, model, rc_buf);
    encode_varint(rc_buf.len(), out);
    out.extend_from_slice(rc_buf);
}

fn decode_bwt_inner(
    sc: &mut BwtScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>, use_8way: bool,
) -> Option<usize> {
    if expected_len == 0 { return Some(0); }
    if expected_len == 1 { out.push(*wire.first()?); return Some(1); }
    if expected_len > MAX_BWT_BLOCK { return None; }
    let flags = *wire.first()?;
    let allowed = BWT_FLAG_X86 | BWT_FLAG_ARM64;
    if (flags & !allowed) != 0 || (flags & allowed) == allowed { return None; }
    let use_x86 = (flags & BWT_FLAG_X86) != 0;
    let use_arm64 = (flags & BWT_FLAG_ARM64) != 0;
    let w = if expected_len <= MAX_U16_BLOCK { 2 } else { 4 };
    let mut primaries = [0usize; 8];
    for (k, ch) in wire.get(1..1 + 8 * w)?.chunks_exact(w).enumerate() {
        let p = if w == 2 { u16::from_le_bytes([ch[0], ch[1]]) as usize }
            else { u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize };
        if p >= expected_len { return None; }
        primaries[k] = p;
    }
    let mut pos = 1 + 8 * w;
    let (rc_len, used_l) = decode_varint(wire.get(pos..)?)?;
    pos += used_l;
    let rc_end = pos.checked_add(rc_len)?;
    let rc_bytes = wire.get(pos..rc_end)?;
    pos = rc_end;
    if sc.bwt.len() < expected_len { sc.bwt.resize(expected_len, 0); }
    if sc.lf.len() < expected_len { sc.lf.resize(expected_len, 0); }
    let BwtScratch { bwt, lf, model, .. } = sc;
    let bwt_n = &mut bwt[..expected_len];
    if !mtf_range_decode(rc_bytes, model, bwt_n) { return None; }
    let saved = out.len();
    out.try_reserve(expected_len).ok()?;
    out.resize(saved + expected_len, 0);
    if use_8way { bwt_inverse_8way(bwt_n, primaries, &mut lf[..expected_len], &mut out[saved..]); }
    else { bwt_inverse_1way(bwt_n, primaries[0], &mut lf[..expected_len], &mut out[saved..]); }
    if use_x86 { x86_branch_transform(&mut out[saved..], true); }
    else if use_arm64 { arm64_branch_transform(&mut out[saved..], true); }
    Some(pos)
}

/// Decodes a BWT block using 8-way parallel LF-inverse, returning consumed wire bytes.
pub fn decode_bwt_block(sc: &mut BwtScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Option<usize> {
    decode_bwt_inner(sc, wire, expected_len, out, true)
}

/// Reference 1-way LF-inverse decoder for differential parity verification.
pub fn decode_bwt_block_1way_ref(
    sc: &mut BwtScratch, wire: &[u8], expected_len: usize, out: &mut Vec<u8>,
) -> Option<usize> {
    decode_bwt_inner(sc, wire, expected_len, out, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm64_branch_transform_exact_bijection_and_bwt_roundtrip() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for len in [0usize, 1, 3, 4, 7, 15, 256, 8195] {
            let mut raw: Vec<u8> = (0..len).map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 56) as u8
            }).collect();
            for i in (0..len & !3).step_by(12) {
                let op = if (i & 16) == 0 { 0x9400_0000u32 } else { 0x1400_0000u32 };
                let w = op | (0x0010_0000u32.wrapping_sub((i >> 2) as u32) & 0x03FF_FFFF);
                raw[i..i + 4].copy_from_slice(&w.to_le_bytes());
            }
            let orig = raw.clone();
            let hits = arm64_branch_transform(&mut raw, false);
            assert!(len < 4 || hits > 0);
            assert_eq!(arm64_branch_transform(&mut raw, true), hits);
            assert_eq!(raw, orig);
        }
        let code: Vec<u8> = (0..2048u32).flat_map(|i| {
            let w = match i & 7 {
                0 => 0x9400_0000 | (0x0001_0000u32.wrapping_sub(i) & 0x03FF_FFFF),
                1 => 0xF940_0000 | ((i & 0x3FF) << 10),
                2 => 0x9100_0000 | ((i & 0x3FF) << 10),
                3 => 0xD65F_03C0,
                _ => 0xD503_201Fu32 ^ (i & 15),
            };
            w.to_le_bytes()
        }).collect();
        let mut base: Vec<u8> = (0..16u8).map(|i| i.wrapping_mul(13).wrapping_add(5)).collect();
        let mut perm16_fixture = Vec::with_capacity(65_536);
        while perm16_fixture.len() < 65_536 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = (s >> 40) as usize & 15;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = (s >> 40) as usize & 15;
            base.swap(a, b);
            perm16_fixture.extend_from_slice(&base);
        }
        assert!(
            should_apply_arm64(&code)
                && !should_apply_x86(&code)
                && !should_apply_arm64(&[b'A'; 8192])
                && !should_apply_arm64(&perm16_fixture)
        );
        let (mut sc, mut wire, mut dec) = (BwtScratch::new(), Vec::new(), Vec::new());
        encode_bwt_block(&mut sc, &code, &mut wire);
        assert_eq!(wire[0], BWT_FLAG_ARM64);
        assert_eq!(decode_bwt_block(&mut sc, &wire, code.len(), &mut dec), Some(wire.len()));
        assert_eq!(dec, code);
        wire[0] = BWT_FLAG_X86 | BWT_FLAG_ARM64;
        assert!(decode_bwt_block(&mut sc, &wire, code.len(), &mut dec).is_none());
    }
}
