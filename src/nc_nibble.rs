//! Fast 2-step 4-bit nibble adaptive non-commutative rANS codec and spec-driven
//! multi-core `BRP2` parallel block framing (`#![forbid(unsafe_code)]`, `0` external crates).

use alloc::{boxed::Box, vec, vec::Vec};
use crate::rans8::{
    rans_refill_branchless, refill_checked_u16, verify_terminal_shared, RANS_L, RANS_UPPER,
};
use crate::wire::{
    crc32_ieee, crc32_update, read_varint_u64, write_varint_u32, write_varint_u64, Error, Reader,
    Result, DEFAULT_MAX_DECODE_BYTES,
};

/// Magic header for deterministic multi-core L2-pinned parallel block framing (`BRP2`).
pub const MAGIC_PARALLEL_BLOCKS: [u8; 4] = *b"BRP2";

const BRP2_VERSION_FLAGS: u8 = 0; const DEFAULT_PARALLEL_BLOCK_BYTES: usize = 128 * 1024;
const O2_LOG2_MIN: u8 = 6; const O2_LOG2_MAX: u8 = 12;
const O3_LOG2_MIN: u8 = 6; const O3_LOG2_MAX: u8 = 11;
const TILE_LOG2_MIN: u8 = 10; const TILE_LOG2_MAX: u8 = 20;
const DEFAULT_TILE_LOG2: u8 = 14; const NIBBLE_TILE_SYMS: usize = 16_384;
const NC_TAG_EMPTY: u32 = u32::MAX; const LO_HI_EMPTY: u8 = 0xFF;
const CDF16_INIT: [u16; 16] = [
    256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096,
];

/// Closed-form Q12 uniform initial CDF cell for `lim in 0..=15`, `k in 0..=15`.
/// @domain lim: 0..=15, q: 1..=4096, rem: 0..=15, k: 0..=15
const fn cdf16_init_cell(lim: u32, q: u32, rem: u32, k: u32) -> u16 {
    let n = lim + 1;
    if k < n {
        let kp = k + 1;
        let extra = if kp < rem { kp } else { rem };
        (kp * q + extra) as u16
    } else {
        (4081 + k) as u16
    }
}
/// Closed-form Q12 adaptive CDF target cell for observed symbol `sym in 0..=15`.
/// @domain sym: 0..=15, k: 0..=15
const fn cdf16_target_cell(sym: u32, k: u32) -> i16 {
    if k == 15 { 4096 } else if k < sym { (k + 1) as i16 } else { (4081 + k) as i16 }
}
/// Exact Q4 base-2 logarithm LUT entry for `i in 0..=255` using 3-step binary search.
/// @domain i: 0..=255
const fn log2_q4_cell(i: u32) -> u8 {
    if i == 0 {
        24
    } else {
        let mut q = (i << 4) + 8;
        let mut msb = 4u32;
        if q >= 256 { msb += 4; q >>= 4; }
        if q >= 64 { msb += 2; q >>= 2; }
        if q >= 32 { msb += 1; q >>= 1; }
        ((msb << 4) + (q & 15)) as u8
    }
}
macro_rules! tab16 {
    ($k:ident => $e:expr) => {[
        { let $k = 0u32; $e }, { let $k = 1u32; $e }, { let $k = 2u32; $e }, { let $k = 3u32; $e },
        { let $k = 4u32; $e }, { let $k = 5u32; $e }, { let $k = 6u32; $e }, { let $k = 7u32; $e },
        { let $k = 8u32; $e }, { let $k = 9u32; $e }, { let $k = 10u32; $e }, { let $k = 11u32; $e },
        { let $k = 12u32; $e }, { let $k = 13u32; $e }, { let $k = 14u32; $e }, { let $k = 15u32; $e },
    ]};
}
const fn cdf16_init_row(lim: u32) -> [u16; 16] {
    let (n, total) = (lim + 1, 4081 + lim);
    let (q, rem) = (total / n, total % n);
    tab16!(k => cdf16_init_cell(lim, q, rem, k))
}
const fn cdf16_target_row(sym: u32) -> [i16; 16] { tab16!(k => cdf16_target_cell(sym, k)) }
const fn log2_q4_row(hi: u32) -> [u8; 16] { tab16!(lo => log2_q4_cell((hi << 4) | lo)) }
const fn build_delim_lut() -> [u8; 256] {
    let mut t = [0u8; 256];
    t[123] = 1; t[40] = 2; t[91] = 3; t[125] = 5; t[41] = 6; t[93] = 7; t
}
/// @domain f: 1..=4095
const fn recip12_entry(f: u32) -> u32 {
    if f <= 1 { return 0x8000_0000; }
    let mut x = f - 1;
    let mut pow2 = 1u64 << 32;
    if x >= 64 { pow2 <<= 6; x >>= 6; }
    if x >= 8 { pow2 <<= 3; x >>= 3; }
    if x >= 4 { pow2 <<= 2; x >>= 2; }
    if x >= 2 { pow2 <<= 1; }
    ((pow2 + (f as u64) - 1) / (f as u64)) as u32
}
macro_rules! recip_arr {
    (@4 [$($e:expr),*]) => { [$(recip12_entry($e)),*] };
    (@3 [$($e:expr),*]) => {
        recip_arr!(@4 [$($e),*, $($e + 1024),*, $($e + 2048),*, $($e + 3072),*])
    };
    (@2 [$($e:expr),*]) => {
        recip_arr!(@3 [$($e),*, $($e + 256),*, $($e + 512),*, $($e + 768),*])
    };
    (@1 [$($e:expr),*]) => {
        recip_arr!(@2 [$($e),*, $($e + 64),*, $($e + 128),*, $($e + 192),*])
    };
    (@0 [$($e:expr),*]) => {
        recip_arr!(@1 [$($e),*, $($e + 16),*, $($e + 32),*, $($e + 48),*])
    };
    () => { recip_arr!(@0 [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]) };
}
static CDF16_INIT_BY_COUNT: [[u16; 16]; 16] = tab16!(lim => cdf16_init_row(lim));
static CDF16_TARGET: [[i16; 16]; 16] = tab16!(sym => cdf16_target_row(sym));
static LOG2_Q4_LUT: [[u8; 16]; 16] = tab16!(hi => log2_q4_row(hi));
static DELIM_LUT: [u8; 256] = build_delim_lut();
/// Half-L1D (`16 KiB`) Granlund-Montgomery reciprocal table (`[u32; 4096]`, `.rodata`).
static RECIP12_U32: [u32; 4096] = recip_arr!();
fn recip12_u32_table() -> &'static [u32; 4096] { &RECIP12_U32 }

#[inline(always)] const fn bound_u8(v: u8, lo: u8, hi: u8) -> u8 {
    if v < lo { lo } else if v > hi { hi } else { v }
}
#[inline(always)] const fn bound_i16(v: i32, lo: i32, hi: i32) -> i16 {
    if v < lo { lo as i16 } else if v > hi { hi as i16 } else { v as i16 }
}
fn boxed_array<T: Copy, const N: usize>(val: T) -> Box<[T; N]> {
    vec![val; N].into_boxed_slice().try_into().unwrap_or_else(|_| Box::new([val; N]))
}
/// Pure reciprocal Q12 divide-mod kernel (`sf = [state, freq, shift]` -> `[quot, rem]`).
#[inline(always)]
fn div_mod_prob12_core(sf: &[u32; 3], tbl: &[u32; 4096], out: &mut [u32; 2]) {
    let state = sf[0];
    let f = sf[1];
    let rcp = tbl[(f as usize) & 0x0FFF] as u64;
    let shift = sf[2] & 63;
    let q = ((state as u64).wrapping_mul(rcp) >> shift) as u32;
    out[0] = q;
    out[1] = state.wrapping_sub(q.wrapping_mul(f));
}

#[inline(always)] fn div_mod_prob12(state: u32, freq: u32, tbl: &[u32; 4096]) -> (u32, u32) {
    let f = if freq == 0 { 1 } else { freq };
    let shift = (63u32 - (f - 1).leading_zeros()) & 63;
    let mut out = [0u32; 2];
    div_mod_prob12_core(&[state, f, shift], tbl, &mut out);
    (out[0], out[1])
}
#[inline(always)] fn log2_q4_fast(p: u32) -> i32 {
    let idx = ((p.saturating_sub(1) >> 4) as usize) & 255;
    i32::from(LOG2_Q4_LUT[idx >> 4][idx & 15])
}
#[inline(always)] const fn cdf16_prob(cdf: &[u16; 16], sym: usize) -> u32 {
    cdf16_cum_freq(cdf, sym).1 as u32
}

const ADAPT_SB_3: [i16; 2] = [4, 7];
const ADAPT_SB_4: [i16; 2] = [2, 15];
const ADAPT_SB_5: [i16; 2] = [1, 31];

/// Branchless zero-dead-zone 16-wide Q12 CDF update kernel (`scale_bias = [1<<(5-rate), (1<<rate)-1]`).
#[inline(always)]
fn adapt_cdf16_core(cdf: &mut [u16; 16], tgt: &[i16; 16], scale_bias: &[i16; 2]) {
    let scale = scale_bias[0];
    let bias = scale_bias[1];
    for k in 0..16 {
        let cur = (cdf[k] & 0x1FFF) as i16;
        let diff = tgt[k].wrapping_sub(cur);
        let adj = diff.wrapping_add(bias & !(diff >> 15));
        let step = adj.wrapping_mul(scale) >> 5;
        cdf[k] = cur.wrapping_add(step) as u16;
    }
}
#[inline(always)] fn blend_half16(a: &[u16; 16], b: &[u16; 16], out: &mut [u16; 16]) {
    for k in 0..16 { out[k] = ((a[k] & 0x1FFF) + (b[k] & 0x1FFF)) >> 1; }
}
#[inline(always)] fn blend_3_1_16(a: &[u16; 16], b: &[u16; 16], out: &mut [u16; 16]) {
    for k in 0..16 {
        let (av, bv) = ((a[k] & 0x1FFF) as u32, (b[k] & 0x1FFF) as u32);
        out[k] = (((av << 1) + av + bv) >> 2) as u16;
    }
}

/// 4-lane branchless CDF exclusion rescaling kernel (`params = [s_rel, f_old, f_new, scale_q12]`).
/// @domain src: 0..=4096, params: 0..=65535
#[inline(always)]
fn exclude_cdf16_qtr4_core(src: &[u16; 4], params: &[u32; 4], out: &mut [u16; 4]) {
    for k in 0..4usize {
        let ck = (src[k] & 0x1FFF) as u32;
        let ge = (k as u32) >= params[0];
        let c_no = if ge {
            if ck > params[1] { ck.wrapping_sub(params[1]) } else { 0 }
        } else { ck };
        let sc = c_no.wrapping_add(c_no.wrapping_mul(params[3]) >> 12);
        let v = if ge { sc.wrapping_add(params[2]) } else { sc };
        out[k] = if v > 4095 { 4095 } else { v as u16 };
    }
}

#[inline(always)]
fn exclude_cdf16_sym(src: &[u16; 16], sym: usize, keep_shift: u32, rcp: &[u32; 4096], out: &mut [u16; 16]) {
    let (s, sh) = (sym & 15, keep_shift & 7);
    if sh == 0 { *out = *src; return; }
    let lo_c = if s == 0 { 0u32 } else { u32::from(src[(s - 1) & 15] & 0x1FFF) };
    let f_old = u32::from(src[s & 15] & 0x1FFF).saturating_sub(lo_c);
    let f_new = (f_old >> sh).max(1);
    let (delta, rem_mass) = (f_old.saturating_sub(f_new), 4096u32.saturating_sub(f_old));
    if delta == 0 || rem_mass == 0 || rem_mass >= 4096 { *out = *src; return; }
    let (scale_q12, _) = div_mod_prob12(delta << 12, rem_mass, rcp);
    let (mut q_in, mut q_out) = ([0u16; 4], [0u16; 4]);
    q_in.copy_from_slice(&src[0..4]);
    exclude_cdf16_qtr4_core(&q_in, &[s as u32, f_old, f_new, scale_q12], &mut q_out);
    out[0..4].copy_from_slice(&q_out);
    q_in.copy_from_slice(&src[4..8]);
    exclude_cdf16_qtr4_core(&q_in, &[s.saturating_sub(4) as u32, f_old, f_new, scale_q12], &mut q_out);
    out[4..8].copy_from_slice(&q_out);
    q_in.copy_from_slice(&src[8..12]);
    exclude_cdf16_qtr4_core(&q_in, &[s.saturating_sub(8) as u32, f_old, f_new, scale_q12], &mut q_out);
    out[8..12].copy_from_slice(&q_out);
    q_in.copy_from_slice(&src[12..16]);
    exclude_cdf16_qtr4_core(&q_in, &[s.saturating_sub(12) as u32, f_old, f_new, scale_q12], &mut q_out);
    out[12..16].copy_from_slice(&q_out);
    out[15] = 4096;
}

/// Split 8 bytes into 8 high nibbles and 8 low nibbles (`0..=15`).
/// @domain bytes: 0..=255
#[inline(always)]
fn split_nibbles8_core(bytes: &[u8; 8], hi_out: &mut [u8; 8], lo_out: &mut [u8; 8]) {
    for k in 0..8usize {
        let b = bytes[k];
        hi_out[k] = b >> 4;
        lo_out[k] = b & 15;
    }
}

/// Pack 8 high nibbles and 8 low nibbles (`0..=15`) into 8 bytes.
/// @domain hi: 0..=15, lo: 0..=15
#[inline(always)]
fn pack_nibbles8_core(hi: &[u8; 8], lo: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        out[k] = ((hi[k] & 15) << 4) | (lo[k] & 15);
    }
}

/// Bound 8 socket context indices to `0..=max_ctx`.
/// @domain socks: 0..=255, max_ctx: 0..=15
#[inline(always)]
fn clamp_ctx8_core(socks: &[u8; 8], max_ctx: u8, out: &mut [u8; 8]) {
    for k in 0..8usize {
        let s = socks[k];
        out[k] = if s > max_ctx { max_ctx } else { s };
    }
}

/// Verify all 8 socket indices are strictly below `n_ctx` (`ok[0] == 1` iff valid).
/// @domain socks: 0..=255, n_ctx: 1..=16
#[inline(always)]
fn validate_ctx8_core(socks: &[u8; 8], n_ctx: u8, ok: &mut [u32; 1]) {
    let mut valid = 1u32;
    for k in 0..8usize {
        if socks[k] >= n_ctx { valid = 0u32; } else { valid = valid; }
    }
    ok[0] = valid;
}

/// Encode 8 `u16` rANS words in reverse order into 16 little-endian bytes.
/// @domain words: 0..=65535
#[inline(always)]
fn rev_u16_le8_core(words: &[u16; 8], out: &mut [u8; 16]) {
    for k in 0..8usize {
        let w = words[7 - k];
        out[2 * k] = (w & 255) as u8;
        out[2 * k + 1] = (w >> 8) as u8;
    }
}

/// Mask 8 dirty `u16` table indices into `0..=mask`.
/// @domain src: 0..=65535, mask: 0..=4095
#[inline(always)]
fn mask_idx8_u16_core(src: &[u16; 8], mask: u16, out: &mut [u16; 8]) {
    for k in 0..8usize {
        out[k] = src[k] & mask;
    }
}

/// Bounds-check 8 dirty associative slot indices against `lim` (`ok[k] == 1` iff `< lim`).
/// @domain idxs: 0..=65535, lim: 0..=65535
#[inline(always)]
fn filter_slots8_core(idxs: &[u16; 8], lim: u16, ok: &mut [u8; 8]) {
    for k in 0..8usize {
        ok[k] = if idxs[k] < lim { 1u8 } else { 0u8 };
    }
}

/// Decode 4 little-endian bytes into one `u32` using constant shifts.
/// @domain bytes: 0..=255
#[inline(always)]
fn u32_from_le4_core(bytes: &[u8; 4], out: &mut [u32; 1]) {
    let mut acc = 0u32;
    for k in 0..4usize {
        acc = (acc >> 8) | ((bytes[k] as u32) << 24);
    }
    out[0] = acc;
}

/// Encode one `u32` into 4 little-endian bytes using constant shifts.
/// @domain val: 0..=4294967295
#[inline(always)]
fn u32_to_le4_core(val: u32, out: &mut [u8; 4]) {
    let mut x = val;
    for k in 0..4usize {
        out[k] = (x & 255) as u8;
        x >>= 8;
    }
}

/// Prefix-sum 4 block byte lengths from `base[0]` (`out[k] = end_k`, `base[0] = end_3`).
/// @domain base: 0..=1073741824, lens: 0..=1073741824
#[inline(always)]
fn prefix_sum4_u64_core(base: &mut [u64; 1], lens: &[u64; 4], out: &mut [u64; 4]) {
    let mut cur = base[0];
    for k in 0..4usize {
        cur = cur.wrapping_add(lens[k]);
        out[k] = cur;
    }
    base[0] = cur;
}

/// Partition remaining count `rem[0]` into up to 4 tile lengths capped by `tile`.
/// @domain rem: 0..=1073741824, tile: 1..=1048576
#[inline(always)]
fn tile_spans4_core(rem: &mut [u64; 1], tile: u64, out: &mut [u64; 4]) {
    let mut r = rem[0];
    for k in 0..4usize {
        let take = if r > tile { tile } else { r };
        out[k] = take;
        r = r.wrapping_sub(take);
    }
    rem[0] = r;
}

/// Parallel branchless 16-wide Q12 CDF slot search kernel (`sym_out[0] in 0..=15`).
#[inline(always)]
fn search_cdf16_slot(cdf: &[u16; 16], slot_in: &[u32; 1], sym_out: &mut [u32; 1]) {
    let s = (slot_in[0] & 0x0FFF) as i16;
    let mut sum = 16i32;
    for k in 0..16 {
        let diff = s.wrapping_sub((cdf[k] & 0x1FFF) as i16);
        sum = sum.wrapping_add((diff >> 15) as i32);
    }
    sym_out[0] = (sum as u32) & 15;
}

#[inline(always)] const fn cdf16_cum_freq(cdf: &[u16; 16], sym: usize) -> (u16, u16) {
    let s = sym & 15;
    let (cum, hi) = (if s == 0 { 0u16 } else { cdf[(s - 1) & 15] }, cdf[s & 15]);
    (cum, if hi > cum { hi - cum } else { 1u16 })
}

/// Advance delimiter nesting stack `st = [bits, depth]` for a decoded `DELIM_LUT` tag (`0..=7`).
#[inline(always)]
fn delim_stack_advance_core(tag_in: &[u8; 1], st: &mut [u64; 2]) {
    let tag = tag_in[0] as u64;
    let bits = st[0];
    let depth = st[1];
    let is_open = tag > 0 && tag < 4;
    let is_close = tag >= 4 && depth > 0 && (bits & 3) == (tag & 3);
    st[0] = if is_open { (bits << 2) | tag } else if is_close { bits >> 2 } else { bits };
    let inc = if depth < 32 { depth.wrapping_add(1) } else { depth };
    st[1] = if is_open { inc } else if is_close { depth.wrapping_sub(1) } else { depth };
}

/// Compute 3-bit delimiter stack context from `(bits, depth, prev_tag)`.
/// @domain bits: 0..=4611686018427387903, depth: 0..=32, tag: 0..=7
#[inline(always)]
const fn delim_ctx_from_tag(bits: u64, depth: u8, tag: u8) -> usize {
    if depth == 0 || (tag > 0 && tag < 4) {
        0
    } else {
        let top = (bits & 3) as usize;
        if tag >= 5 { top | 4 } else { top }
    }
}

#[inline(always)] fn delim_stack_step(bits: &mut u64, depth: &mut u8, b: u8) {
    let tag = DELIM_LUT[usize::from(b) & 255];
    let mut st = [*bits, u64::from(*depth)];
    delim_stack_advance_core(&[tag], &mut st);
    *bits = st[0];
    *depth = st[1] as u8;
}
#[inline(always)] fn delim_stack_ctx(bits: u64, depth: u8, prev1: u8) -> usize {
    let tag = DELIM_LUT[usize::from(prev1) & 255];
    delim_ctx_from_tag(bits, depth, tag)
}
/// Utility score for L2-pinned 2-way slots: profitable contexts (`gain > 0`) stay pinned.
/// @domain seen: 0..=31, gain: -32768..=32767
#[inline(always)] const fn nc_slot_utility(seen: u16, gain: i16) -> u32 {
    if gain > 0 { 64 + (seen as u32) } else { (seen as u32) >> 2 }
}
/// Full-avalanche Fibonacci-Knuth non-commutative context hash.
/// @domain x: 0..=4294967295, shift: 0..=31
#[inline(always)] const fn mix_knuth(x: u32, shift: u32) -> usize {
    let h = x.wrapping_mul(0x9E37_79B1); ((h ^ (h >> (shift & 31))) >> 16) as usize
}

/// Exact `32 B` (`align(32)`) 16-entry CDF container: zero cache-line splits, 16-wide SSE2.
#[derive(Clone, Copy)] #[repr(C, align(32))] struct AlignedCdf16([u16; 16]);
impl AlignedCdf16 { const fn init() -> Self { Self(CDF16_INIT) } }
/// Exact `128 B` (`align(64)`) 2-way associative context slot (`2` contiguous cache lines).
#[derive(Clone, Copy)] #[repr(C, align(64))] struct NcCtxSlot {
    tag: u32, seen: u16, gain_hi: i16, gain_lo: i16, lo_hi: [u8; 2], lo_seen: [u8; 2],
    hi_cdf: AlignedCdf16, lo_cdf: [AlignedCdf16; 2],
}
const _: () = assert!(core::mem::size_of::<AlignedCdf16>() == 32);
const _: () = assert!(core::mem::align_of::<AlignedCdf16>() == 32);
const _: () = assert!(core::mem::size_of::<NcCtxSlot>() == 128);
const _: () = assert!(core::mem::align_of::<NcCtxSlot>() == 64);

impl NcCtxSlot {
    const fn empty() -> Self {
        Self {
            tag: NC_TAG_EMPTY, seen: 0, gain_hi: 0, gain_lo: 0, lo_hi: [LO_HI_EMPTY; 2],
            lo_seen: [0; 2], hi_cdf: AlignedCdf16::init(), lo_cdf: [AlignedCdf16::init(); 2],
        }
    }
    #[inline(always)] fn resolve_lo_lane(&mut self, hi: u8, fallback: &[u16; 16]) -> usize {
        if self.lo_hi[0] == hi { return 0; }
        if self.lo_hi[1] == hi { return 1; }
        let target = if self.lo_hi[0] == LO_HI_EMPTY { Some(0) }
            else if self.lo_hi[1] == LO_HI_EMPTY { Some(1) }
            else {
                let v = usize::from(self.lo_seen[1] < self.lo_seen[0]);
                if self.lo_seen[v & 1] <= 1 { Some(v) }
                else { self.lo_seen[v & 1] = self.lo_seen[v & 1].saturating_sub(1); None }
            };
        if let Some(l) = target {
            self.lo_hi[l & 1] = hi; self.lo_seen[l & 1] = 0; self.lo_cdf[l & 1].0 = *fallback; l
        } else { 2 }
    }
}

struct NcAssocTable { slots: Vec<NcCtxSlot>, dirty: Vec<u16>, set_mask: usize, slot_mask: usize }
impl NcAssocTable {
    fn new(slot_count: usize) -> Self {
        let safe = slot_count.max(2);
        Self {
            slots: vec![NcCtxSlot::empty(); safe], dirty: Vec::with_capacity(safe),
            set_mask: (safe >> 1) - 1, slot_mask: safe - 1,
        }
    }
    fn reset(&mut self, slot_count: usize) {
        let safe = slot_count.max(2);
        let need_full = self.slots.len() != safe || self.dirty.len().saturating_mul(4) >= safe;
        if self.slots.len() != safe {
            if self.slots.capacity() < safe { self.slots.reserve(safe - self.slots.len()); }
            self.slots.resize(safe, NcCtxSlot::empty());
            if self.dirty.capacity() < safe { self.dirty.reserve(safe - self.dirty.len()); }
            (self.set_mask, self.slot_mask) = ((safe >> 1) - 1, safe - 1);
        }
        if need_full { self.slots.fill(NcCtxSlot::empty()); } else {
            let lim = self.slots.len().min(u16::MAX as usize) as u16;
            let (mut raw, mut ok) = ([0u16; 8], [0u8; 8]);
            for ch in self.dirty.chunks(8) {
                raw[..ch.len()].copy_from_slice(ch);
                filter_slots8_core(&raw, lim, &mut ok);
                if ch.len() > 0 && ok[0] != 0 { self.slots[usize::from(raw[0])] = NcCtxSlot::empty(); }
                if ch.len() > 1 && ok[1] != 0 { self.slots[usize::from(raw[1])] = NcCtxSlot::empty(); }
                if ch.len() > 2 && ok[2] != 0 { self.slots[usize::from(raw[2])] = NcCtxSlot::empty(); }
                if ch.len() > 3 && ok[3] != 0 { self.slots[usize::from(raw[3])] = NcCtxSlot::empty(); }
                if ch.len() > 4 && ok[4] != 0 { self.slots[usize::from(raw[4])] = NcCtxSlot::empty(); }
                if ch.len() > 5 && ok[5] != 0 { self.slots[usize::from(raw[5])] = NcCtxSlot::empty(); }
                if ch.len() > 6 && ok[6] != 0 { self.slots[usize::from(raw[6])] = NcCtxSlot::empty(); }
                if ch.len() > 7 && ok[7] != 0 { self.slots[usize::from(raw[7])] = NcCtxSlot::empty(); }
            }
        }
        self.dirty.clear();
    }
    #[cfg(test)] fn reset_current(&mut self) { let n = self.slots.len(); self.reset(n); }
    #[inline(always)] fn resolve(&mut self, hash: usize, exact_tag: u32, hi_fb: &[u16; 16]) -> (usize, bool) {
        let (w0, w1) = ((hash & self.set_mask) << 1, ((hash & self.set_mask) << 1) | 1);
        if w1 >= self.slots.len() { return (0, false); }
        if self.slots[w0].tag == exact_tag { return (w0, true); }
        if self.slots[w1].tag == exact_tag { return (w1, true); }
        let u0 = nc_slot_utility(self.slots[w0].seen, self.slots[w0].gain_hi.max(self.slots[w0].gain_lo));
        let u1 = nc_slot_utility(self.slots[w1].seen, self.slots[w1].gain_hi.max(self.slots[w1].gain_lo));
        let (v, e) = (if u0 <= u1 { w0 } else { w1 }, &mut self.slots[if u0 <= u1 { w0 } else { w1 }]);
        if e.seen <= 1 {
            let was_empty = e.tag == NC_TAG_EMPTY;
            *e = NcCtxSlot::empty(); e.tag = exact_tag; e.hi_cdf.0 = *hi_fb;
            if was_empty && self.dirty.len() < self.dirty.capacity() { self.dirty.push(v as u16); }
            return (v, true);
        }
        e.seen = e.seen.saturating_sub(if e.gain_hi.max(e.gain_lo) <= 0 { 2 } else { 1 });
        (v, false)
    }
    #[inline(always)]
    fn get_cdf(&self, slot: usize, hit: bool, lane: Option<usize>) -> Option<(&[u16; 16], u16, i16)> {
        if !hit || slot >= self.slots.len() { return None; }
        let e = &self.slots[slot & self.slot_mask];
        match lane {
            None => Some((&e.hi_cdf.0, e.seen, e.gain_hi)),
            Some(l) if l < 2 => Some((&e.lo_cdf[l & 1].0, u16::from(e.lo_seen[l & 1]), e.gain_lo)),
            Some(_) => None,
        }
    }
    #[inline(always)] fn update_slot(
        &mut self, slot: usize, hit: bool, lane: Option<usize>, l_ref: i32, sym: usize,
    ) -> (i32, bool) {
        if !hit || slot >= self.slots.len() { return (l_ref, false); }
        let e = &mut self.slots[slot & self.slot_mask];
        let (cdf, gain, seen, lo_seen, inc_e) = match lane {
            None => (&mut e.hi_cdf.0, &mut e.gain_hi, e.seen, None, false),
            Some(l) if l < 2 => {
                let i = l & 1;
                let s = u16::from(e.lo_seen[i]);
                (&mut e.lo_cdf[i].0, &mut e.gain_lo, s, Some(&mut e.lo_seen[i]), true)
            }
            Some(_) => { if e.seen < 31 { e.seen += 1; } return (l_ref, false); }
        };
        let (l, mut pos) = (log2_q4_fast(cdf16_prob(cdf, sym)), false);
        if seen >= 1 {
            *gain = nc_gain_ema_update(*gain, l, l_ref);
            pos = *gain > 0;
        }
        adapt_cdf16_core(cdf, &CDF16_TARGET[sym & 15], &ADAPT_SB_3);
        if let Some(ls) = lo_seen { if *ls < 31 { *ls += 1; } }
        if inc_e && e.seen < 31 { e.seen += 1; }
        (l, pos)
    }
}

#[inline(always)]
fn select_o1_base<'a>(o0: &'a [u16; 16], o1: &'a [u16; 16], seen: u8, b: &'a mut [u16; 16]) -> &'a [u16; 16] {
    if seen >= 8 { o1 } else if seen == 0 { o0 } else { blend_half16(o1, o0, b); b }
}
#[inline(always)] fn adapt_capped_u8(cdf: &mut [u16; 16], seen: &mut u8, fast: u8, cap: u8, sym: usize) {
    let sb = if *seen < fast { &ADAPT_SB_4 } else { &ADAPT_SB_5 };
    adapt_cdf16_core(cdf, &CDF16_TARGET[sym & 15], sb);
    if *seen < cap { *seen += 1; }
}
/// Shared zero-copy CDF selector for both high-nibble and low-nibble stages.
#[inline(always)] fn select_nibble_cdf<'a>(
    o0: &'a [u16; 16], o1: &'a [u16; 16], o1_seen: u8, o2: Option<(&'a [u16; 16], u16, i16)>,
    o3: Option<(&'a [u16; 16], u16, i16)>, stk: Option<(&'a [u16; 16], u16, bool)>, scr: &'a mut [u16; 16],
) -> &'a [u16; 16] {
    let o2a = o2.filter(|&(_, s, g)| s >= 2 && g > 0);
    let o3a = o3.filter(|&(_, s, g)| s >= 2 && g > 0 && (o2a.is_none() || s >= 4));
    if let Some((sc, ss, _)) = stk.filter(|&(_, s, ok)| ok && s >= 4) {
        if ss >= 10 && o2a.is_none() && o3a.is_none() { return sc; }
        let base = if let Some((c, _, _)) = o3a { c } else if let Some((c, _, _)) = o2a { c }
            else if o1_seen > 0 { o1 } else { o0 };
        blend_half16(sc, base, scr); return scr;
    }
    if let Some((c3, s3, _)) = o3a {
        if s3 >= 8 { return c3; }
        blend_half16(c3, o2a.map_or(o1, |(c2, _, _)| c2), scr); return scr;
    }
    if let Some((c2, s2, _)) = o2a {
        if s2 >= 8 { return c2; }
        blend_half16(c2, o1, scr); return scr;
    }
    select_o1_base(o0, o1, o1_seen, scr)
}
/// Exponential moving average update for associative context gain (`[-16384, 16384]`).
/// @domain gain: -16384..=16384, l: 0..=255, l_ref: 0..=255
#[inline(always)]
const fn nc_gain_ema_update(gain: i16, l: i32, l_ref: i32) -> i16 {
    let g = gain as i32;
    let next = g.wrapping_sub(g >> 4).wrapping_add(l.wrapping_sub(l_ref) << 2);
    bound_i16(next, -16_384, 16_384)
}

/// Exponential moving average update for delimiter stack prediction error.
/// @domain err: 0..=65535, log_p: 0..=255
#[inline(always)]
const fn stk_err_ema_update(err: u32, log_p: i32) -> u32 {
    let diff = 192i32.wrapping_sub(log_p);
    let pen = if diff > 0 { diff as u32 } else { 0u32 };
    err.wrapping_sub(err >> 5).wrapping_add(pen << 2)
}

#[inline(always)]
fn update_stk_only(sym: usize, l_o1: i32, stk: Option<(&mut [u16; 16], &mut u16, &mut u32, &mut u32)>) {
    if let Some((sc, ss, eo1, estk)) = stk {
        if *ss >= 4 {
            let l_stk = log2_q4_fast(cdf16_prob(sc, sym));
            *eo1 = stk_err_ema_update(*eo1, l_o1);
            *estk = stk_err_ema_update(*estk, l_stk);
        }
        let sb = if *ss < 16 { &ADAPT_SB_4 } else { &ADAPT_SB_5 };
        adapt_cdf16_core(sc, &CDF16_TARGET[sym & 15], sb);
        if *ss < 28 { *ss += 1; }
    }
}

/// Shared Order-0/Order-1 nibble CDF tables with zero-duplicate dirty-index reset (`<= 128 KiB`/field).
struct O1NibbleTables {
    o0_hi: [u16; 16], o0_lo: [[u16; 16]; 16],
    o1_hi_cdf: Box<[AlignedCdf16; 256]>, o1_hi_seen: [u8; 256],
    o1_lo_cdf: Box<[AlignedCdf16; 4096]>, o1_lo_seen: Box<[u8; 4096]>,
    dirty_hi: [u8; 256], dirty_hi_len: usize, dirty_lo: Option<Box<[u16; 4096]>>, dirty_lo_len: usize,
}
impl O1NibbleTables {
    fn new_oneshot() -> Self {
        Self {
            o0_hi: CDF16_INIT, o0_lo: [CDF16_INIT; 16],
            o1_hi_cdf: boxed_array(AlignedCdf16::init()), o1_hi_seen: [0u8; 256],
            o1_lo_cdf: boxed_array(AlignedCdf16::init()), o1_lo_seen: boxed_array(0u8),
            dirty_hi: [0u8; 256], dirty_hi_len: 0, dirty_lo: None, dirty_lo_len: 0,
        }
    }
    fn new_reusable() -> Self {
        let mut t = Self::new_oneshot();
        t.dirty_lo = Some(boxed_array(0u16));
        t
    }
    #[inline(always)] fn clear_hi_slot(&mut self, i: u16) {
        let idx = usize::from(i) & 255;
        self.o1_hi_cdf[idx] = AlignedCdf16::init();
        self.o1_hi_seen[idx] = 0;
    }
    #[inline(always)] fn clear_lo_slot(&mut self, i: u16) {
        let idx = usize::from(i) & 4095;
        self.o1_lo_cdf[idx] = AlignedCdf16::init();
        self.o1_lo_seen[idx] = 0;
    }
    fn reset(&mut self) {
        (self.o0_hi, self.o0_lo) = (CDF16_INIT, [CDF16_INIT; 16]);
        let (mut raw, mut idx8) = ([0u16; 8], [0u16; 8]);
        if self.dirty_hi_len < 128 {
            let dlen = self.dirty_hi_len.min(256);
            let mut k = 0usize;
            while k < dlen {
                let n = (dlen - k).min(8);
                raw = [0u16; 8];
                if n > 0 { raw[0] = u16::from(self.dirty_hi[k]); }
                if n > 1 { raw[1] = u16::from(self.dirty_hi[k + 1]); }
                if n > 2 { raw[2] = u16::from(self.dirty_hi[k + 2]); }
                if n > 3 { raw[3] = u16::from(self.dirty_hi[k + 3]); }
                if n > 4 { raw[4] = u16::from(self.dirty_hi[k + 4]); }
                if n > 5 { raw[5] = u16::from(self.dirty_hi[k + 5]); }
                if n > 6 { raw[6] = u16::from(self.dirty_hi[k + 6]); }
                if n > 7 { raw[7] = u16::from(self.dirty_hi[k + 7]); }
                mask_idx8_u16_core(&raw, 255, &mut idx8);
                if n > 0 { self.clear_hi_slot(idx8[0]); }
                if n > 1 { self.clear_hi_slot(idx8[1]); }
                if n > 2 { self.clear_hi_slot(idx8[2]); }
                if n > 3 { self.clear_hi_slot(idx8[3]); }
                if n > 4 { self.clear_hi_slot(idx8[4]); }
                if n > 5 { self.clear_hi_slot(idx8[5]); }
                if n > 6 { self.clear_hi_slot(idx8[6]); }
                if n > 7 { self.clear_hi_slot(idx8[7]); }
                k += n;
            }
        } else { self.o1_hi_cdf.fill(AlignedCdf16::init()); self.o1_hi_seen.fill(0); }
        self.dirty_hi_len = 0;
        let dl_len = self.dirty_lo_len.min(4096);
        if self.dirty_lo.is_some() && dl_len < 1024 {
            let mut k = 0usize;
            while k < dl_len {
                let n = (dl_len - k).min(8);
                if let Some(dl) = &self.dirty_lo { raw[..n].copy_from_slice(&dl[k..k + n]); }
                mask_idx8_u16_core(&raw, 4095, &mut idx8);
                if n > 0 { self.clear_lo_slot(idx8[0]); }
                if n > 1 { self.clear_lo_slot(idx8[1]); }
                if n > 2 { self.clear_lo_slot(idx8[2]); }
                if n > 3 { self.clear_lo_slot(idx8[3]); }
                if n > 4 { self.clear_lo_slot(idx8[4]); }
                if n > 5 { self.clear_lo_slot(idx8[5]); }
                if n > 6 { self.clear_lo_slot(idx8[6]); }
                if n > 7 { self.clear_lo_slot(idx8[7]); }
                k += n;
            }
        } else { self.o1_lo_cdf.fill(AlignedCdf16::init()); self.o1_lo_seen.fill(0); }
        self.dirty_lo_len = 0;
    }
    #[inline(always)] fn update_stage(&mut self, is_lo: bool, idx: usize, hi: usize, sym: usize) {
        let (o0, o1, seen) = if !is_lo {
            let i = idx & 255;
            let d = self.dirty_hi_len;
            if self.o1_hi_seen[i] == 0 && d < 256 {
                self.dirty_hi[d] = i as u8;
                self.dirty_hi_len = d + 1;
            }
            (&mut self.o0_hi, &mut self.o1_hi_cdf[i].0, &mut self.o1_hi_seen[i])
        } else {
            let i = idx & 4095;
            let d = self.dirty_lo_len;
            if self.o1_lo_seen[i] == 0 && d < 4096 {
                if let Some(dl) = &mut self.dirty_lo { dl[d] = i as u16; self.dirty_lo_len = d + 1; }
            }
            (&mut self.o0_lo[hi & 15], &mut self.o1_lo_cdf[i].0, &mut self.o1_lo_seen[i])
        };
        if *seen == 0 { *o1 = *o0; }
        let tgt = &CDF16_TARGET[sym & 15];
        if *seen < 24 {
            adapt_cdf16_core(o0, tgt, &ADAPT_SB_5);
            adapt_cdf16_core(o1, tgt, &ADAPT_SB_4);
            *seen += 1;
        } else {
            adapt_cdf16_core(o1, tgt, &ADAPT_SB_5);
        }
    }
}

struct AdaptiveNcTail {
    o2: NcAssocTable, o3: NcAssocTable, o3_admit: Box<[u8; 2048]>,
    stk_hi: [[u16; 16]; 8], stk_lo: Box<[[[u16; 16]; 16]; 8]>,
    seen_stk_hi: [u16; 8], seen_stk_lo: [[u16; 16]; 8],
    err_o1_stk_hi: u32, err_stk_hi: u32, err_o1_stk_lo: u32, err_stk_lo: u32,
    stk_touched: bool, o3_admit_touched: bool,
}
impl AdaptiveNcTail {
    fn new(o2_log2: u8, o3_log2: u8) -> Self {
        let n_o2 = 1usize << u32::from(bound_u8(o2_log2, O2_LOG2_MIN, O2_LOG2_MAX));
        let n_o3 = 1usize << u32::from(bound_u8(o3_log2, O3_LOG2_MIN, O3_LOG2_MAX));
        Self {
            o2: NcAssocTable::new(n_o2), o3: NcAssocTable::new(n_o3), o3_admit: boxed_array(0u8),
            stk_hi: [CDF16_INIT; 8], stk_lo: Box::new([[CDF16_INIT; 16]; 8]),
            seen_stk_hi: [0u16; 8], seen_stk_lo: [[0u16; 16]; 8],
            err_o1_stk_hi: 4096, err_stk_hi: 4096, err_o1_stk_lo: 4096, err_stk_lo: 4096,
            stk_touched: false, o3_admit_touched: false,
        }
    }
    fn reset_aux(&mut self) {
        if self.o3_admit_touched { self.o3_admit.fill(0); self.o3_admit_touched = false; }
        if self.stk_touched {
            self.stk_hi = [CDF16_INIT; 8]; self.stk_lo.fill([CDF16_INIT; 16]);
            self.seen_stk_hi = [0u16; 8]; self.seen_stk_lo = [[0u16; 16]; 8];
            (self.err_o1_stk_hi, self.err_stk_hi) = (4096, 4096);
            (self.err_o1_stk_lo, self.err_stk_lo, self.stk_touched) = (4096, 4096, false);
        }
    }
    fn reset(&mut self, o2_log2: u8, o3_log2: u8) {
        self.o2.reset(1usize << u32::from(bound_u8(o2_log2, O2_LOG2_MIN, O2_LOG2_MAX)));
        self.o3.reset(1usize << u32::from(bound_u8(o3_log2, O3_LOG2_MIN, O3_LOG2_MAX)));
        self.reset_aux();
    }
    #[cfg(test)]
    fn reset_current(&mut self) { self.o2.reset_current(); self.o3.reset_current(); self.reset_aux(); }
    #[inline(always)] fn admit_o3(&mut self, h3: usize) -> bool {
        let (bi, sh) = ((h3 >> 2) & 2047, ((h3 & 3) << 1) as u32);
        let (cur, cnt) = (self.o3_admit[bi & 2047], (self.o3_admit[bi & 2047] >> sh) & 3);
        if cnt >= 2 { return true; }
        self.o3_admit[bi & 2047] = (cur & !(3u8 << sh)) | ((cnt + 1) << sh);
        self.o3_admit_touched = true; false
    }
    #[inline(always)] fn resolve_byte_slots(
        &mut self, o1: &O1NibbleTables, p3: u8, p2: u8, p1: u8, stk_ctx: usize,
    ) -> (usize, bool, usize, bool) {
        let (o1_hi, o2_tag) = (o1.o1_hi_cdf[usize::from(p1) & 255].0, (u32::from(p2) << 8) | u32::from(p1));
        let (o2s, o2h) = self.o2.resolve(mix_knuth(o2_tag, 13), o2_tag, &o1_hi);
        if !o2h || o2s >= self.o2.slots.len() { return (o2s, false, 0, false); }
        let e = &self.o2.slots[o2s & self.o2.slot_mask];
        if (e.seen >= 10 && e.gain_lo > 400) || (stk_ctx != 0 && self.err_stk_hi < self.err_o1_stk_hi) {
            return (o2s, true, 0, false);
        }
        let (fb, o3_tag) = (e.hi_cdf.0, (u32::from(p3) << 16) | o2_tag);
        let h3 = mix_knuth(o3_tag, 15);
        if !self.admit_o3(h3) { return (o2s, true, 0, false); }
        let (o3s, o3h) = self.o3.resolve(h3, o3_tag, &fb);
        (o2s, true, o3s, o3h)
    }
    #[inline(always)] fn resolve_lo_lanes(
        &mut self, o1: &O1NibbleTables, p1: u8, hi: usize, o2s: usize, o2h: bool, o3s: usize, o3h: bool,
    ) -> (usize, usize) {
        let (hi_i, o1_cdf) = (hi & 15, o1.o1_lo_cdf[((usize::from(p1) << 4) | (hi & 15)) & 4095].0);
        let o2l = if o2h && o2s < self.o2.slots.len() {
            self.o2.slots[o2s & self.o2.slot_mask].resolve_lo_lane(hi_i as u8, &o1_cdf)
        } else { 2 };
        let o3l = if o3h && o3s < self.o3.slots.len() {
            let fb = if o2l < 2 && o2s < self.o2.slots.len() {
                self.o2.slots[o2s & self.o2.slot_mask].lo_cdf[o2l & 1].0
            } else { o1_cdf };
            self.o3.slots[o3s & self.o3.slot_mask].resolve_lo_lane(hi_i as u8, &fb)
        } else { 2 };
        (o2l, o3l)
    }
    #[inline(always)] fn select_cdf<'a>(
        &'a self, o1: &'a O1NibbleTables, p1: u8, hi_opt: Option<usize>, stk_ctx: usize,
        o2s: usize, o2_arg: usize, o3s: usize, o3_arg: usize, scr: &'a mut [u16; 16],
    ) -> &'a [u16; 16] {
        let si = stk_ctx & 7;
        match hi_opt {
            None => {
                let i = usize::from(p1) & 255;
                let o2 = self.o2.get_cdf(o2s, o2_arg != 0, None);
                let o3 = self.o3.get_cdf(o3s, o3_arg != 0, None);
                let stk = (si != 0).then(|| (
                    &self.stk_hi[si & 7], self.seen_stk_hi[si & 7], self.err_stk_hi < self.err_o1_stk_hi,
                ));
                select_nibble_cdf(
                    &o1.o0_hi, &o1.o1_hi_cdf[i & 255].0, o1.o1_hi_seen[i & 255], o2, o3, stk, scr,
                )
            }
            Some(hi) => {
                let (h, i) = (hi & 15, ((usize::from(p1) << 4) | (hi & 15)) & 4095);
                let o2 = self.o2.get_cdf(o2s, true, Some(o2_arg));
                let o3 = self.o3.get_cdf(o3s, true, Some(o3_arg));
                let stk = (si != 0).then(|| (
                    &self.stk_lo[si & 7][h & 15], self.seen_stk_lo[si & 7][h & 15],
                    self.err_stk_lo < self.err_o1_stk_lo,
                ));
                select_nibble_cdf(
                    &o1.o0_lo[h & 15], &o1.o1_lo_cdf[i & 4095].0, o1.o1_lo_seen[i & 4095], o2, o3, stk, scr,
                )
            }
        }
    }
    #[inline(always)] fn update_byte(
        &mut self, o1: &mut O1NibbleTables, p1: u8, stk_ctx: usize,
        o2s: usize, o2h: bool, o2l: usize, o3s: usize, o3h: bool, o3l: usize, hi: usize, lo: usize,
    ) {
        let (p1_i, hi_i, lo_i, si) = (usize::from(p1) & 255, hi & 15, lo & 15, stk_ctx & 7);
        if si != 0 { self.stk_touched = true; }
        let l1_hi = log2_q4_fast(cdf16_prob(&o1.o1_hi_cdf[p1_i & 255].0, hi_i));
        let (l2_hi, w2_hi) = self.o2.update_slot(o2s, o2h, None, l1_hi, hi_i);
        let _ = self.o3.update_slot(o3s, o3h, None, if w2_hi { l2_hi } else { l1_hi }, hi_i);
        let stk_hi = (si != 0).then(|| (
            &mut self.stk_hi[si & 7], &mut self.seen_stk_hi[si & 7],
            &mut self.err_o1_stk_hi, &mut self.err_stk_hi,
        ));
        update_stk_only(hi_i, l1_hi, stk_hi); o1.update_stage(false, p1_i, 0, hi_i);
        let idx = ((p1_i << 4) | hi_i) & 4095;
        let l1_lo = log2_q4_fast(cdf16_prob(&o1.o1_lo_cdf[idx & 4095].0, lo_i));
        let (l2_lo, w2_lo) = self.o2.update_slot(o2s, o2h, Some(o2l), l1_lo, lo_i);
        let _ = self.o3.update_slot(o3s, o3h, Some(o3l), if w2_lo { l2_lo } else { l1_lo }, lo_i);
        let stk_lo = (si != 0).then(|| (
            &mut self.stk_lo[si & 7][hi_i & 15], &mut self.seen_stk_lo[si & 7][hi_i & 15],
            &mut self.err_o1_stk_lo, &mut self.err_stk_lo,
        ));
        update_stk_only(lo_i, l1_lo, stk_lo); o1.update_stage(true, idx, hi_i, lo_i);
    }
}

struct NibbleO1MatchTail {
    mb_hi_cdf: [AlignedCdf16; 16], mb_hi_seen: [u8; 16],
    mb_lo_cdf: [AlignedCdf16; 16], mb_lo_seen: [u8; 16], pm_eq_q12: u16,
}
impl NibbleO1MatchTail {
    fn new() -> Self {
        Self {
            mb_hi_cdf: [AlignedCdf16::init(); 16], mb_hi_seen: [0u8; 16],
            mb_lo_cdf: [AlignedCdf16::init(); 16], mb_lo_seen: [0u8; 16], pm_eq_q12: 256,
        }
    }
    fn reset(&mut self) {
        self.mb_hi_cdf = [AlignedCdf16::init(); 16]; self.mb_hi_seen = [0u8; 16];
        self.mb_lo_cdf = [AlignedCdf16::init(); 16]; self.mb_lo_seen = [0u8; 16]; self.pm_eq_q12 = 256;
    }
    #[inline(always)] fn select_hi<'a>(
        &'a self, o1: &'a O1NibbleTables, prev: u8, mhi: usize, is_pm: bool,
        scr: &'a mut [u16; 16], aux: &mut [u16; 16],
    ) -> &'a [u16; 16] {
        let (p, m) = (usize::from(prev) & 255, mhi & 15);
        let (seen, o1_cdf) = (o1.o1_hi_seen[p & 255], &o1.o1_hi_cdf[p & 255].0);
        if !(is_pm && self.mb_hi_seen[m & 15] >= 2) { return select_o1_base(&o1.o0_hi, o1_cdf, seen, scr); }
        let base = select_o1_base(&o1.o0_hi, o1_cdf, seen, aux);
        if seen >= 12 { blend_3_1_16(base, &self.mb_hi_cdf[m & 15].0, scr); }
        else { blend_half16(base, &self.mb_hi_cdf[m & 15].0, scr); }
        scr
    }
    #[inline(always)] fn select_lo<'a>(
        &'a self, o1: &'a O1NibbleTables, prev: u8, hi: usize, mhi: usize, mlo: usize, is_pm: bool,
        rcp: &[u32; 4096], scr: &'a mut [u16; 16], aux: &mut [u16; 16],
    ) -> &'a [u16; 16] {
        let (h, idx) = (hi & 15, ((usize::from(prev) << 4) | (hi & 15)) & 4095);
        let (seen, o1_cdf) = (o1.o1_lo_seen[idx & 4095], &o1.o1_lo_cdf[idx & 4095].0);
        if !(is_pm && h == (mhi & 15)) { return select_o1_base(&o1.o0_lo[h & 15], o1_cdf, seen, scr); }
        let base = select_o1_base(&o1.o0_lo[h & 15], o1_cdf, seen, aux);
        let sh = match self.pm_eq_q12 { 0..=127 => 4u32, 128..=383 => 3, 384..=767 => 2, _ => 0 };
        let (ml, use_mb) = (mlo & 15, self.mb_lo_seen[mlo & 15] >= 4);
        if sh > 0 {
            exclude_cdf16_sym(base, ml, sh, rcp, scr);
            if use_mb { *aux = *scr; blend_3_1_16(aux, &self.mb_lo_cdf[ml & 15].0, scr); }
        } else if use_mb { blend_3_1_16(base, &self.mb_lo_cdf[ml & 15].0, scr); } else { *scr = *base; }
        scr
    }
    #[inline(always)] fn update_byte(
        &mut self, o1: &mut O1NibbleTables, prev: u8, mhi: usize, mlo: usize,
        is_pm: bool, hi: usize, lo: usize,
    ) {
        let (p, h, l) = (usize::from(prev) & 255, hi & 15, lo & 15);
        o1.update_stage(false, p, 0, h);
        if is_pm {
            let m = mhi & 15;
            let sh = &mut self.mb_hi_seen[m & 15];
            if *sh == 0 { self.mb_hi_cdf[m & 15].0 = o1.o0_hi; }
            let sb = if *sh < 16 { *sh += 1; &ADAPT_SB_4 } else { &ADAPT_SB_5 };
            adapt_cdf16_core(&mut self.mb_hi_cdf[m & 15].0, &CDF16_TARGET[h], sb);
        }
        o1.update_stage(true, ((p << 4) | h) & 4095, h, l);
        if is_pm && h == (mhi & 15) {
            let ml = mlo & 15;
            let sl = &mut self.mb_lo_seen[ml & 15];
            let sb = if *sl < 16 { *sl += 1; &ADAPT_SB_4 } else { &ADAPT_SB_5 };
            adapt_cdf16_core(&mut self.mb_lo_cdf[ml & 15].0, &CDF16_TARGET[l], sb);
            let eq = u32::from(self.pm_eq_q12);
            let next = if l == ml { eq + (4096u32.saturating_sub(eq) >> 4) } else { eq - (eq >> 4) };
            self.pm_eq_q12 = if next < 1 { 1 } else if next > 4095 { 4095 } else { next as u16 };
        }
    }
}

struct NibbleSeqState {
    hi_limit: usize, n_ctx: usize, base_hi: AlignedCdf16, ctx_hi: [AlignedCdf16; 16],
    base_hi_seen: u8, ctx_hi_seen: [u8; 16], base_lo: [AlignedCdf16; 16],
    ctx_lo: Box<[AlignedCdf16; 256]>, base_lo_seen: [u8; 16], ctx_lo_seen: [u8; 256],
}
impl NibbleSeqState {
    fn new(hi_limit: usize, n_ctx: usize) -> Self {
        let mut st = Self {
            hi_limit: 0, n_ctx: 1, base_hi: AlignedCdf16::init(), ctx_hi: [AlignedCdf16::init(); 16],
            base_hi_seen: 0, ctx_hi_seen: [0u8; 16], base_lo: [AlignedCdf16::init(); 16],
            ctx_lo: boxed_array(AlignedCdf16::init()), base_lo_seen: [0u8; 16], ctx_lo_seen: [0u8; 256],
        };
        st.reset(hi_limit, n_ctx); st
    }
    fn reset(&mut self, hi_limit: usize, n_ctx: usize) {
        let (hl, nc) = (hi_limit & 15, n_ctx.max(1).min(16));
        let (hc, hi_init) = (hl + 1, AlignedCdf16(CDF16_INIT_BY_COUNT[hl & 15]));
        (self.hi_limit, self.n_ctx, self.base_hi, self.base_hi_seen) = (hl, nc, hi_init, 0);
        self.base_lo[..hc].fill(AlignedCdf16::init()); self.base_lo_seen[..hc].fill(0);
        if nc > 1 {
            self.ctx_hi[..nc].fill(hi_init); self.ctx_hi_seen[..nc].fill(0);
            let n_lo = nc * hc;
            self.ctx_lo[..n_lo].fill(AlignedCdf16::init()); self.ctx_lo_seen[..n_lo].fill(0);
        }
    }
    #[inline(always)]
    fn select<'a>(&'a self, c: usize, hi_opt: Option<usize>, scr: &'a mut [u16; 16]) -> &'a [u16; 16] {
        let use_ctx = self.n_ctx > 1 && c < self.n_ctx;
        let (base, ctx_opt) = match hi_opt {
            None => (
                &self.base_hi.0,
                use_ctx.then(|| (&self.ctx_hi[c & 15].0, self.ctx_hi_seen[c & 15])),
            ),
            Some(hi) => {
                let h = hi.min(self.hi_limit);
                let i = (c * (self.hi_limit + 1) + h) & 255;
                (
                    &self.base_lo[h & 15].0,
                    use_ctx.then(|| (&self.ctx_lo[i & 255].0, self.ctx_lo_seen[i & 255])),
                )
            }
        };
        match ctx_opt {
            Some((cdf, seen)) if seen >= 8 => cdf,
            Some((cdf, seen)) if seen > 0 => { blend_half16(cdf, base, scr); scr }
            _ => base,
        }
    }
    #[inline(always)] fn update(&mut self, c: usize, hi_opt: Option<usize>, sym: usize) {
        let s = sym & 15;
        let (base_cdf, base_seen) = match hi_opt {
            None => {
                if self.n_ctx > 1 && c < self.n_ctx {
                    let ci = c & 15;
                    if self.ctx_hi_seen[ci] == 0 { self.ctx_hi[ci].0 = self.base_hi.0; }
                    adapt_capped_u8(&mut self.ctx_hi[ci].0, &mut self.ctx_hi_seen[ci], 16, 28, s);
                }
                (&mut self.base_hi.0, &mut self.base_hi_seen)
            }
            Some(hi) => {
                let h = hi.min(self.hi_limit);
                let i = (c * (self.hi_limit + 1) + h) & 255;
                if self.n_ctx > 1 && c < self.n_ctx {
                    if self.ctx_lo_seen[i & 255] == 0 { self.ctx_lo[i & 255].0 = self.base_lo[h & 15].0; }
                    adapt_capped_u8(&mut self.ctx_lo[i & 255].0, &mut self.ctx_lo_seen[i & 255], 16, 28, s);
                }
                (&mut self.base_lo[h & 15].0, &mut self.base_lo_seen[h & 15])
            }
        };
        let sb = if *base_seen < 24 { *base_seen += 1; &ADAPT_SB_4 } else { &ADAPT_SB_5 };
        adapt_cdf16_core(base_cdf, &CDF16_TARGET[s], sb);
    }
}

/// Reusable zero-allocation scratch arena for nibble adaptive codecs and 12-bit rANS decode.
pub(crate) struct NcScratchArena {
    o1: O1NibbleTables, nc: AdaptiveNcTail, o1m: NibbleO1MatchTail, seq: NibbleSeqState,
    pub(crate) trace: Vec<(u16, u16)>, pub(crate) words: Vec<u16>,
}
impl NcScratchArena {
    pub(crate) fn new() -> Self {
        Self {
            o1: O1NibbleTables::new_reusable(), nc: AdaptiveNcTail::new(10, 9),
            o1m: NibbleO1MatchTail::new(), seq: NibbleSeqState::new(15, 16),
            trace: Vec::with_capacity(NIBBLE_TILE_SYMS * 2), words: Vec::with_capacity(65_536),
        }
    }
    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        self.o1.reset(); self.nc.reset_current(); self.o1m.reset();
        let (hl, nc) = (self.seq.hi_limit, self.seq.n_ctx);
        self.seq.reset(hl, nc); self.trace.clear(); self.words.clear();
    }
    pub(crate) fn reset_nc(&mut self, o2: u8, o3: u8) { self.o1.reset(); self.nc.reset(o2, o3); }
    pub(crate) fn reset_o1m(&mut self) { self.o1.reset(); self.o1m.reset(); }
}

/// Pure Q12 rANS tile encode step (`st_cf = [state, cum, freq, shift]` -> `[next, word, need]`).
#[inline(always)]
fn rans_tile_enc_step(st_cf: &[u32; 4], tbl: &[u32; 4096], out: &mut [u32; 3]) {
    let (state, cum, freq, shift) = (st_cf[0], st_cf[1], st_cf[2], st_cf[3] & 63);
    let x_max = (8u32 << 16).wrapping_mul(freq);
    let need = if state >= x_max { 1u32 } else { 0u32 };
    let emit = state & 0xFFFF;
    let x = if need != 0 { state >> 16 } else { state };
    let rcp = tbl[(freq as usize) & 0x0FFF] as u64;
    let q = ((x as u64).wrapping_mul(rcp) >> shift) as u32;
    let r = x.wrapping_sub(q.wrapping_mul(freq));
    out[0] = (q << 12).wrapping_add(r).wrapping_add(cum);
    out[1] = emit;
    out[2] = need;
}

/// Pure 4-step Q12 rANS tile encode kernel (`packed[k] = cum | (freq << 12) | (shift << 25)`).
/// @domain packed: 0..=2147483647, state: 0..=4294967295
#[inline(always)]
fn rans_tile_enc4_core(
    packed: &[u32; 4], tbl: &[u32; 4096], state: &mut [u32; 1], emits: &mut [u32; 4],
) {
    let mut st = state[0];
    for k in 0..4usize {
        let p = packed[k];
        let cum = p & 0x0FFF;
        let freq = (p >> 12) & 0x1FFF;
        let shift = (p >> 25) & 63;
        let x_max = (8u32 << 16).wrapping_mul(freq);
        let need = if st >= x_max { 1u32 } else { 0u32 };
        let emit = st & 0xFFFF;
        let x = if need != 0 { st >> 16 } else { st };
        let rcp = tbl[(freq as usize) & 0x0FFF] as u64;
        let q = ((x as u64).wrapping_mul(rcp) >> shift) as u32;
        let r = x.wrapping_sub(q.wrapping_mul(freq));
        st = (q << 12).wrapping_add(r).wrapping_add(cum);
        emits[k] = emit | (need << 16);
    }
    state[0] = st;
}

#[inline(always)]
fn pack_rans_trace_entry(entry: (u16, u16)) -> u32 {
    let freq = u32::from(entry.1).max(1);
    let shift = (63u32 - (freq - 1).leading_zeros()) & 63;
    (u32::from(entry.0) & 0x0FFF) | ((freq & 0x1FFF) << 12) | (shift << 25)
}

#[inline(always)]
fn stage_emit_word(val: u32, stage: &mut [u16; 64], sp: &mut usize, words: &mut Vec<u16>) {
    stage[*sp & 63] = (val & 0xFFFF) as u16;
    *sp += ((val >> 16) & 1) as usize;
    if *sp >= 63 { words.extend_from_slice(&stage[..*sp]); *sp = 0; }
}

#[inline(always)]
fn flush_rans_tail_step(
    entry: (u16, u16), rcp_tbl: &[u32; 4096], st: &mut u32,
    stage: &mut [u16; 64], sp: &mut usize, words: &mut Vec<u16>,
) {
    let freq = u32::from(entry.1).max(1);
    let shift = (63u32 - (freq - 1).leading_zeros()) & 63;
    let mut step_out = [0u32; 3];
    rans_tile_enc_step(&[*st, u32::from(entry.0), freq, shift], rcp_tbl, &mut step_out);
    stage[*sp & 63] = step_out[1] as u16;
    *sp += step_out[2] as usize;
    if *sp >= 63 { words.extend_from_slice(&stage[..*sp]); *sp = 0; }
    *st = step_out[0];
}

#[inline]
fn flush_rans_tile(trace: &[(u16, u16)], rcp_tbl: &[u32; 4096], words: &mut Vec<u16>, out: &mut Vec<u8>) {
    words.clear();
    let need_w = trace.len() / 2 + 64;
    if words.capacity() < need_w { words.reserve(need_w - words.len()); }
    let (mut st, mut stage, mut sp) = ([RANS_L], [0u16; 64], 0usize);
    let mut emits = [0u32; 4];
    let mut idx = trace.len();
    while idx >= 4 {
        let p = [
            pack_rans_trace_entry(trace[idx - 1]), pack_rans_trace_entry(trace[idx - 2]),
            pack_rans_trace_entry(trace[idx - 3]), pack_rans_trace_entry(trace[idx - 4]),
        ];
        rans_tile_enc4_core(&p, rcp_tbl, &mut st, &mut emits);
        stage_emit_word(emits[0], &mut stage, &mut sp, words);
        stage_emit_word(emits[1], &mut stage, &mut sp, words);
        stage_emit_word(emits[2], &mut stage, &mut sp, words);
        stage_emit_word(emits[3], &mut stage, &mut sp, words);
        idx -= 4;
    }
    if idx == 3 { flush_rans_tail_step(trace[2], rcp_tbl, &mut st[0], &mut stage, &mut sp, words); }
    if idx >= 2 { flush_rans_tail_step(trace[1], rcp_tbl, &mut st[0], &mut stage, &mut sp, words); }
    if idx >= 1 { flush_rans_tail_step(trace[0], rcp_tbl, &mut st[0], &mut stage, &mut sp, words); }
    if sp > 0 && sp <= stage.len() { words.extend_from_slice(&stage[..sp]); }
    let mut st_le = [0u8; 4];
    u32_to_le4_core(st[0], &mut st_le);
    out.extend_from_slice(&st_le);
    write_varint_u32(out, words.len().min(u32::MAX as usize) as u32);
    let need_out = out.len().saturating_add(words.len().saturating_mul(2));
    if out.capacity() < need_out { out.reserve(need_out - out.len()); }
    let mut wend = words.len();
    let (mut w8, mut rev16) = ([0u16; 8], [0u8; 16]);
    while wend >= 8 {
        wend -= 8;
        w8.copy_from_slice(&words[wend..wend + 8]);
        rev_u16_le8_core(&w8, &mut rev16);
        out.extend_from_slice(&rev16);
    }
    if wend > 0 {
        w8[..wend].copy_from_slice(&words[..wend]);
        rev_u16_le8_core(&w8, &mut rev16);
        out.extend_from_slice(&rev16[(8 - wend) << 1..16]);
    }
}
#[inline(always)] fn read_rans_tile<'a>(reader: &mut Reader<'a>) -> Result<(u32, &'a [u8])> {
    let init_state = reader.read_u32_le()?;
    if !(RANS_L..RANS_UPPER).contains(&init_state) { return Err(Error::CorruptState); }
    let nbytes = (reader.read_varint_u32()? as usize).checked_mul(2).ok_or(Error::TruncatedStream)?;
    Ok((init_state, reader.read_bytes(nbytes)?))
}
#[inline(always)] fn rans_dec_step_nibble(
    cdf: &[u16; 16], state: &mut u32, stream: &[u8], pos: &mut usize, fast_limit: usize,
) -> Result<usize> {
    let slot = *state & 0x0FFF;
    let mut sym_out = [0u32; 1];
    search_cdf16_slot(cdf, &[slot], &mut sym_out);
    let sym = (sym_out[0] as usize) & 15;
    let cum = if sym == 0 { 0u32 } else { u32::from(cdf[(sym - 1) & 15]) };
    let hi = u32::from(cdf[sym & 15]);
    let freq = if hi > cum { hi - cum } else { 1 };
    let next = freq.wrapping_mul(*state >> 12).wrapping_add(slot.wrapping_sub(cum));
    *state = if *pos <= fast_limit && *pos + 1 < stream.len() {
        let (s_new, adv) = rans_refill_branchless(next, u16::from_le_bytes([stream[*pos], stream[*pos + 1]]));
        *pos += adv; s_new
    } else { refill_checked_u16(next, stream, pos)? };
    Ok(sym)
}

struct NcHistCtx { p3: u8, p2: u8, p1: u8, sb: u64, sd: u8 }
impl NcHistCtx {
    const fn new() -> Self { Self { p3: 0, p2: 0, p1: 0, sb: 0, sd: 0 } }
    #[inline(always)] fn advance(&mut self, byte: u8) {
        delim_stack_step(&mut self.sb, &mut self.sd, byte);
        (self.p3, self.p2, self.p1) = (self.p2, self.p1, byte);
    }
}

#[inline(always)]
fn encode_nc_byte(
    byte: u8, hi: usize, lo: usize, o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    trace: &mut Vec<(u16, u16)>, scr: &mut [u16; 16], h: &mut NcHistCtx,
) {
    let sc = delim_stack_ctx(h.sb, h.sd, h.p1);
    let (o2s, o2h, o3s, o3h) = nc.resolve_byte_slots(o1, h.p3, h.p2, h.p1, sc);
    let hc = nc.select_cdf(o1, h.p1, None, sc, o2s, usize::from(o2h), o3s, usize::from(o3h), scr);
    trace.push(cdf16_cum_freq(hc, hi));
    let (o2l, o3l) = nc.resolve_lo_lanes(o1, h.p1, hi, o2s, o2h, o3s, o3h);
    let lc = nc.select_cdf(o1, h.p1, Some(hi), sc, o2s, o2l, o3s, o3l, scr);
    trace.push(cdf16_cum_freq(lc, lo));
    nc.update_byte(o1, h.p1, sc, o2s, o2h, o2l, o3s, o3h, o3l, hi, lo);
    h.advance(byte);
}

#[inline(always)]
fn encode_nc_chunk8(
    n: usize, b: &[u8; 8], hi: &[u8; 8], lo: &[u8; 8], o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    trace: &mut Vec<(u16, u16)>, scr: &mut [u16; 16], h: &mut NcHistCtx,
) {
    if n > 0 { encode_nc_byte(b[0], usize::from(hi[0]), usize::from(lo[0]), o1, nc, trace, scr, h); }
    if n > 1 { encode_nc_byte(b[1], usize::from(hi[1]), usize::from(lo[1]), o1, nc, trace, scr, h); }
    if n > 2 { encode_nc_byte(b[2], usize::from(hi[2]), usize::from(lo[2]), o1, nc, trace, scr, h); }
    if n > 3 { encode_nc_byte(b[3], usize::from(hi[3]), usize::from(lo[3]), o1, nc, trace, scr, h); }
    if n > 4 { encode_nc_byte(b[4], usize::from(hi[4]), usize::from(lo[4]), o1, nc, trace, scr, h); }
    if n > 5 { encode_nc_byte(b[5], usize::from(hi[5]), usize::from(lo[5]), o1, nc, trace, scr, h); }
    if n > 6 { encode_nc_byte(b[6], usize::from(hi[6]), usize::from(lo[6]), o1, nc, trace, scr, h); }
    if n > 7 { encode_nc_byte(b[7], usize::from(hi[7]), usize::from(lo[7]), o1, nc, trace, scr, h); }
}

#[inline]
fn encode_nc_tile(
    tile: &[u8], o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    trace: &mut Vec<(u16, u16)>, scr: &mut [u16; 16], h: &mut NcHistCtx,
) {
    let (mut b, mut hi, mut lo) = ([0u8; 8], [0u8; 8], [0u8; 8]);
    for c in tile.chunks(8) {
        b[..c.len()].copy_from_slice(c);
        split_nibbles8_core(&b, &mut hi, &mut lo);
        encode_nc_chunk8(c.len(), &b, &hi, &lo, o1, nc, trace, scr, h);
    }
}

#[inline(always)]
fn encode_nc_span(
    chunk_len: usize, offset: &mut usize, data: &[u8], o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    rcp: &[u32; 4096], trace: &mut Vec<(u16, u16)>, words: &mut Vec<u16>,
    scr: &mut [u16; 16], hist: &mut NcHistCtx, out: &mut Vec<u8>,
) {
    if chunk_len == 0 { return; }
    let (off, end) = (*offset, *offset + chunk_len);
    trace.clear();
    encode_nc_tile(&data[off..end], o1, nc, trace, scr, hist);
    flush_rans_tile(trace, rcp, words, out);
    *offset = end;
}

fn encode_nc_core(
    data: &[u8], o2_b: u8, o3_b: u8, o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    trace: &mut Vec<(u16, u16)>, words: &mut Vec<u16>, out: &mut Vec<u8>,
) {
    let tile_bytes = 1usize << u32::from(DEFAULT_TILE_LOG2);
    out.clear();
    let need = 3usize.saturating_add(data.len() / 2).saturating_add(32);
    if out.capacity() < need { out.reserve(need - out.len()); }
    out.extend_from_slice(&[o2_b, o3_b, DEFAULT_TILE_LOG2]);
    if data.is_empty() { return; }
    let need_t = data.len().min(tile_bytes).saturating_mul(2);
    if trace.capacity() < need_t { trace.reserve(need_t - trace.len()); }
    let (rcp, mut scr, mut hist, mut offset) = (recip12_u32_table(), CDF16_INIT, NcHistCtx::new(), 0usize);
    let (mut rem, mut spans) = ([data.len() as u64], [0u64; 4]);
    while rem[0] > 0 {
        tile_spans4_core(&mut rem, tile_bytes as u64, &mut spans);
        encode_nc_span(
            spans[0] as usize, &mut offset, data, o1, nc, rcp, trace, words, &mut scr, &mut hist, out,
        );
        encode_nc_span(
            spans[1] as usize, &mut offset, data, o1, nc, rcp, trace, words, &mut scr, &mut hist, out,
        );
        encode_nc_span(
            spans[2] as usize, &mut offset, data, o1, nc, rcp, trace, words, &mut scr, &mut hist, out,
        );
        encode_nc_span(
            spans[3] as usize, &mut offset, data, o1, nc, rcp, trace, words, &mut scr, &mut hist, out,
        );
    }
}

#[inline(always)]
fn decode_nc_byte(
    o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail, state: &mut u32, stream: &[u8],
    pos: &mut usize, fl: usize, scr: &mut [u16; 16], h: &mut NcHistCtx,
) -> Result<(u8, u8)> {
    let sc = delim_stack_ctx(h.sb, h.sd, h.p1);
    let (o2s, o2h, o3s, o3h) = nc.resolve_byte_slots(o1, h.p3, h.p2, h.p1, sc);
    let hc = nc.select_cdf(o1, h.p1, None, sc, o2s, usize::from(o2h), o3s, usize::from(o3h), scr);
    let hi = rans_dec_step_nibble(hc, state, stream, pos, fl)?;
    let (o2l, o3l) = nc.resolve_lo_lanes(o1, h.p1, hi, o2s, o2h, o3s, o3h);
    let lc = nc.select_cdf(o1, h.p1, Some(hi), sc, o2s, o2l, o3s, o3l, scr);
    let lo = rans_dec_step_nibble(lc, state, stream, pos, fl)?;
    let byte = (((hi & 15) as u8) << 4) | ((lo & 15) as u8);
    nc.update_byte(o1, h.p1, sc, o2s, o2h, o2l, o3s, o3h, o3l, hi, lo);
    h.advance(byte);
    Ok(((hi & 15) as u8, (lo & 15) as u8))
}

#[inline]
fn decode_nc_tile(
    chunk_len: usize, stream: &[u8], state: &mut u32, o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    scr: &mut [u16; 16], h: &mut NcHistCtx, out: &mut Vec<u8>,
) -> Result<usize> {
    let (mut pos, fl, mut rem) = (0usize, stream.len().saturating_sub(4), chunk_len);
    let (mut hi, mut lo, mut bytes) = ([0u8; 8], [0u8; 8], [0u8; 8]);
    while rem > 0 {
        let take = rem.min(8);
        if take > 0 { (hi[0], lo[0]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 1 { (hi[1], lo[1]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 2 { (hi[2], lo[2]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 3 { (hi[3], lo[3]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 4 { (hi[4], lo[4]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 5 { (hi[5], lo[5]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 6 { (hi[6], lo[6]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        if take > 7 { (hi[7], lo[7]) = decode_nc_byte(o1, nc, state, stream, &mut pos, fl, scr, h)?; }
        pack_nibbles8_core(&hi, &lo, &mut bytes);
        out.extend_from_slice(&bytes[..take]);
        rem -= take;
    }
    Ok(pos)
}

#[inline(always)]
fn decode_nc_span(
    chunk_len: usize, reader: &mut Reader<'_>, o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail,
    scr: &mut [u16; 16], hist: &mut NcHistCtx, out: &mut Vec<u8>,
) -> Result<()> {
    if chunk_len == 0 { return Ok(()); }
    let (mut state, stream) = read_rans_tile(reader)?;
    let pos = decode_nc_tile(chunk_len, stream, &mut state, o1, nc, scr, hist, out)?;
    verify_terminal_shared(&[state], stream.len(), pos)
}

fn decode_nc_core(
    src: &[u8], len: usize, o1: &mut O1NibbleTables, nc: &mut AdaptiveNcTail, out: &mut Vec<u8>,
    reset_fn: impl FnOnce(&mut O1NibbleTables, &mut AdaptiveNcTail, u8, u8),
) -> Result<()> {
    if len > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
    let mut reader = Reader::new(src);
    let (o2_l, o3_l, tile_l) = (reader.read_u8()?, reader.read_u8()?, reader.read_u8()?);
    if !(O2_LOG2_MIN..=O2_LOG2_MAX).contains(&o2_l) || !(O3_LOG2_MIN..=O3_LOG2_MAX).contains(&o3_l)
        || !(TILE_LOG2_MIN..=TILE_LOG2_MAX).contains(&tile_l)
    { return Err(Error::UnsupportedFormat); }
    out.clear();
    if len == 0 { reader.finish()?; return Ok(()); }
    if out.capacity() < len { out.reserve(len - out.len()); }
    reset_fn(o1, nc, o2_l, o3_l);
    let tile = (1usize << u32::from(tile_l)) as u64;
    let (mut scr, mut hist) = (CDF16_INIT, NcHistCtx::new());
    let (mut rem, mut spans) = ([len as u64], [0u64; 4]);
    while rem[0] > 0 {
        tile_spans4_core(&mut rem, tile, &mut spans);
        decode_nc_span(spans[0] as usize, &mut reader, o1, nc, &mut scr, &mut hist, out)?;
        decode_nc_span(spans[1] as usize, &mut reader, o1, nc, &mut scr, &mut hist, out)?;
        decode_nc_span(spans[2] as usize, &mut reader, o1, nc, &mut scr, &mut hist, out)?;
        decode_nc_span(spans[3] as usize, &mut reader, o1, nc, &mut scr, &mut hist, out)?;
    }
    reader.finish()
}
/// Zero-alloc adaptive non-commutative nibble encoder reusing `scratch` and `out`.
pub(crate) fn encode_adaptive_nc_nibble_into(
    data: &[u8], o2_log2: u8, o3_log2: u8, s: &mut NcScratchArena, out: &mut Vec<u8>,
) {
    let o2 = bound_u8(o2_log2, O2_LOG2_MIN, O2_LOG2_MAX);
    let o3 = bound_u8(o3_log2, O3_LOG2_MIN, O3_LOG2_MAX);
    s.reset_nc(o2, o3);
    encode_nc_core(data, o2, o3, &mut s.o1, &mut s.nc, &mut s.trace, &mut s.words, out);
}
/// Zero-alloc adaptive non-commutative nibble decoder reusing `scratch` and `out`.
pub(crate) fn decode_adaptive_nc_nibble_into(
    src: &[u8], len: usize, s: &mut NcScratchArena, out: &mut Vec<u8>,
) -> Result<()> {
    decode_nc_core(src, len, &mut s.o1, &mut s.nc, out, |o1, nc, o2, o3| { o1.reset(); nc.reset(o2, o3); })
}
/// Encode `data` with the 2-step 4-bit nibble adaptive non-commutative rANS codec.
pub fn encode_adaptive_nc_nibble(data: &[u8], o2_log2: u8, o3_log2: u8) -> Vec<u8> {
    let o2 = bound_u8(o2_log2, O2_LOG2_MIN, O2_LOG2_MAX);
    let o3 = bound_u8(o3_log2, O3_LOG2_MIN, O3_LOG2_MAX);
    let mut out = Vec::with_capacity(3 + (data.len() / 2) + 32);
    if data.is_empty() { out.extend_from_slice(&[o2, o3, DEFAULT_TILE_LOG2]); return out; }
    let tn = data.len().min(1usize << u32::from(DEFAULT_TILE_LOG2));
    let (mut o1, mut nc) = (O1NibbleTables::new_oneshot(), AdaptiveNcTail::new(o2, o3));
    let (mut tr, mut w) = (Vec::with_capacity(tn * 2), Vec::with_capacity(tn / 2 + 16));
    encode_nc_core(data, o2, o3, &mut o1, &mut nc, &mut tr, &mut w, &mut out); out
}
/// Decode a 2-step 4-bit nibble adaptive non-commutative rANS payload of exact length `len`.
pub fn decode_adaptive_nc_nibble(src: &[u8], len: usize) -> Result<Vec<u8>> {
    if len > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
    let mut r = Reader::new(src);
    let (o2, o3, tl) = (r.read_u8()?, r.read_u8()?, r.read_u8()?);
    if !(O2_LOG2_MIN..=O2_LOG2_MAX).contains(&o2) || !(O3_LOG2_MIN..=O3_LOG2_MAX).contains(&o3)
        || !(TILE_LOG2_MIN..=TILE_LOG2_MAX).contains(&tl)
    { return Err(Error::UnsupportedFormat); }
    if len == 0 { r.finish()?; return Ok(Vec::new()); }
    let (mut o1, mut nc) = (O1NibbleTables::new_oneshot(), AdaptiveNcTail::new(o2, o3));
    let mut out = Vec::with_capacity(len);
    decode_nc_core(src, len, &mut o1, &mut nc, &mut out, |_, _, _, _| {})?; Ok(out)
}

#[inline(always)]
fn encode_seq_sym(
    hi_lim: usize, hi_raw: u8, lo_raw: u8, c_raw: u8,
    st: &mut NibbleSeqState, trace: &mut Vec<(u16, u16)>, scr: &mut [u16; 16],
) {
    let hi = if hi_lim == 0 { 0 } else { usize::from(hi_raw) };
    let (lo, c) = (usize::from(lo_raw), usize::from(c_raw));
    if hi_lim > 0 { trace.push(cdf16_cum_freq(st.select(c, None, scr), hi)); }
    trace.push(cdf16_cum_freq(st.select(c, Some(hi), scr), lo));
    if hi_lim > 0 { st.update(c, None, hi); }
    st.update(c, Some(hi), lo);
}

#[inline]
fn encode_nibble_seq_tile(
    tile_syms: &[u8], tile_socks: Option<&[u8]>, hi_lim: usize, max_ctx: u8,
    st: &mut NibbleSeqState, trace: &mut Vec<(u16, u16)>, scr: &mut [u16; 16],
) {
    let (mut sb, mut hi, mut lo, mut raw_c, mut cx) = ([0u8; 8], [0u8; 8], [0u8; 8], [0u8; 8], [0u8; 8]);
    let mut pos = 0usize;
    while pos < tile_syms.len() {
        let take = (tile_syms.len() - pos).min(8);
        sb[..take].copy_from_slice(&tile_syms[pos..pos + take]);
        split_nibbles8_core(&sb, &mut hi, &mut lo);
        if let Some(socks) = tile_socks {
            raw_c[..take].copy_from_slice(&socks[pos..pos + take]);
            clamp_ctx8_core(&raw_c, max_ctx, &mut cx);
        } else {
            cx = [0u8; 8];
        }
        if take > 0 { encode_seq_sym(hi_lim, hi[0], lo[0], cx[0], st, trace, scr); }
        if take > 1 { encode_seq_sym(hi_lim, hi[1], lo[1], cx[1], st, trace, scr); }
        if take > 2 { encode_seq_sym(hi_lim, hi[2], lo[2], cx[2], st, trace, scr); }
        if take > 3 { encode_seq_sym(hi_lim, hi[3], lo[3], cx[3], st, trace, scr); }
        if take > 4 { encode_seq_sym(hi_lim, hi[4], lo[4], cx[4], st, trace, scr); }
        if take > 5 { encode_seq_sym(hi_lim, hi[5], lo[5], cx[5], st, trace, scr); }
        if take > 6 { encode_seq_sym(hi_lim, hi[6], lo[6], cx[6], st, trace, scr); }
        if take > 7 { encode_seq_sym(hi_lim, hi[7], lo[7], cx[7], st, trace, scr); }
        pos += take;
    }
}

#[inline(always)]
fn encode_seq_span(
    chunk_len: usize, offset: &mut usize, syms: &[u8], sockets: Option<&[u8]>, hi_lim: usize,
    max_ctx: u8, st: &mut NibbleSeqState, rcp_tbl: &[u32; 4096], trace: &mut Vec<(u16, u16)>,
    words: &mut Vec<u16>, scr: &mut [u16; 16], out: &mut Vec<u8>,
) {
    if chunk_len == 0 { return; }
    let off = *offset;
    trace.clear();
    let ts = sockets.map(|s| &s[off..off + chunk_len]);
    encode_nibble_seq_tile(&syms[off..off + chunk_len], ts, hi_lim, max_ctx, st, trace, scr);
    flush_rans_tile(trace, rcp_tbl, words, out);
    *offset = off + chunk_len;
}

fn encode_nibble_seq_core(
    syms: &[u8], sockets: Option<&[u8]>, n_sockets: usize, st: &mut NibbleSeqState,
    trace: &mut Vec<(u16, u16)>, words: &mut Vec<u16>, out: &mut Vec<u8>,
) -> Result<()> {
    let n_ctx = match sockets {
        Some(socks) if socks.len() == syms.len() && (1..=16).contains(&n_sockets) => n_sockets,
        Some(_) => return Err(Error::InvalidParameter),
        None => 1,
    };
    let hi_lim = usize::from(syms.iter().copied().max().unwrap_or(0) >> 4) & 15;
    out.clear();
    let need = 1usize.saturating_add(syms.len() / 2).saturating_add(16);
    if out.capacity() < need { out.reserve(need - out.len()); }
    out.push(((hi_lim as u8) << 4) | (((n_ctx - 1) as u8) & 0x0F));
    if syms.is_empty() { return Ok(()); }
    st.reset(hi_lim, n_ctx);
    let (rcp_tbl, mut scr, mut offset) = (recip12_u32_table(), CDF16_INIT, 0usize);
    let need_t = syms.len().min(NIBBLE_TILE_SYMS).saturating_mul(if hi_lim == 0 { 1 } else { 2 });
    if trace.capacity() < need_t { trace.reserve(need_t - trace.len()); }
    let max_ctx = (n_ctx - 1) as u8;
    let (mut rem, mut spans) = ([syms.len() as u64], [0u64; 4]);
    while rem[0] > 0 {
        tile_spans4_core(&mut rem, NIBBLE_TILE_SYMS as u64, &mut spans);
        encode_seq_span(
            spans[0] as usize, &mut offset, syms, sockets, hi_lim, max_ctx, st, rcp_tbl,
            trace, words, &mut scr, out,
        );
        encode_seq_span(
            spans[1] as usize, &mut offset, syms, sockets, hi_lim, max_ctx, st, rcp_tbl,
            trace, words, &mut scr, out,
        );
        encode_seq_span(
            spans[2] as usize, &mut offset, syms, sockets, hi_lim, max_ctx, st, rcp_tbl,
            trace, words, &mut scr, out,
        );
        encode_seq_span(
            spans[3] as usize, &mut offset, syms, sockets, hi_lim, max_ctx, st, rcp_tbl,
            trace, words, &mut scr, out,
        );
    }
    Ok(())
}

#[inline(always)]
fn decode_seq_sym(
    hi_lim: usize, c: usize, st: &mut NibbleSeqState, state: &mut u32,
    stream: &[u8], pos: &mut usize, fl: usize, scr: &mut [u16; 16],
) -> Result<(u8, u8)> {
    let hi = if hi_lim == 0 { 0 } else {
        let hc = st.select(c, None, scr);
        let h = rans_dec_step_nibble(hc, state, stream, pos, fl)?;
        if h > hi_lim { return Err(Error::CorruptLzStream); }
        h
    };
    let lc = st.select(c, Some(hi), scr);
    let lo = rans_dec_step_nibble(lc, state, stream, pos, fl)?;
    if hi_lim > 0 { st.update(c, None, hi); }
    st.update(c, Some(hi), lo);
    Ok(((hi & 15) as u8, (lo & 15) as u8))
}

#[inline]
fn decode_nibble_seq_tile(
    chunk_len: usize, tile_socks: Option<&[u8]>, hi_lim: usize, n_ctx: usize,
    st: &mut NibbleSeqState, state: &mut u32, stream: &[u8], scr: &mut [u16; 16], out: &mut Vec<u8>,
) -> Result<usize> {
    let (mut pos, fl, mut idx) = (0usize, stream.len().saturating_sub(4), 0usize);
    let (mut hi, mut lo, mut bytes, mut ok) = ([0u8; 8], [0u8; 8], [0u8; 8], [1u32; 1]);
    while idx < chunk_len {
        let take = (chunk_len - idx).min(8);
        let mut cx = [0u8; 8];
        if n_ctx > 1 {
            let socks = tile_socks.ok_or(Error::InvalidParameter)?;
            cx[..take].copy_from_slice(&socks[idx..idx + take]);
            validate_ctx8_core(&cx, n_ctx as u8, &mut ok);
            if ok[0] == 0 { return Err(Error::CorruptLzStream); }
        }
        if take > 0 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[0]), st, state, stream, &mut pos, fl, scr)?;
            hi[0] = h; lo[0] = l;
        }
        if take > 1 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[1]), st, state, stream, &mut pos, fl, scr)?;
            hi[1] = h; lo[1] = l;
        }
        if take > 2 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[2]), st, state, stream, &mut pos, fl, scr)?;
            hi[2] = h; lo[2] = l;
        }
        if take > 3 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[3]), st, state, stream, &mut pos, fl, scr)?;
            hi[3] = h; lo[3] = l;
        }
        if take > 4 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[4]), st, state, stream, &mut pos, fl, scr)?;
            hi[4] = h; lo[4] = l;
        }
        if take > 5 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[5]), st, state, stream, &mut pos, fl, scr)?;
            hi[5] = h; lo[5] = l;
        }
        if take > 6 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[6]), st, state, stream, &mut pos, fl, scr)?;
            hi[6] = h; lo[6] = l;
        }
        if take > 7 {
            let (h, l) = decode_seq_sym(hi_lim, usize::from(cx[7]), st, state, stream, &mut pos, fl, scr)?;
            hi[7] = h; lo[7] = l;
        }
        pack_nibbles8_core(&hi, &lo, &mut bytes);
        out.extend_from_slice(&bytes[..take]);
        idx += take;
    }
    Ok(pos)
}

#[inline(always)]
fn decode_seq_span(
    chunk_len: usize, offset: &mut usize, sockets: Option<&[u8]>, hi_lim: usize, n_ctx: usize,
    reader: &mut Reader<'_>, st: &mut NibbleSeqState, scr: &mut [u16; 16], out: &mut Vec<u8>,
) -> Result<()> {
    if chunk_len == 0 { return Ok(()); }
    let off = *offset;
    let (mut state, stream) = read_rans_tile(reader)?;
    let ts = sockets.map(|s| &s[off..off + chunk_len]);
    let pos = decode_nibble_seq_tile(chunk_len, ts, hi_lim, n_ctx, st, &mut state, stream, scr, out)?;
    verify_terminal_shared(&[state], stream.len(), pos)?;
    *offset = off + chunk_len;
    Ok(())
}

fn decode_nibble_seq_core(
    wire: &[u8], len: usize, sockets: Option<&[u8]>, st: &mut NibbleSeqState, out: &mut Vec<u8>,
) -> Result<()> {
    if len > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
    let mut reader = Reader::new(wire);
    let meta_b = reader.read_u8()?;
    let (hi_lim, n_ctx) = (usize::from(meta_b >> 4), usize::from(meta_b & 0x0F) + 1);
    if n_ctx > 1 && sockets.ok_or(Error::InvalidParameter)?.len() != len {
        return Err(Error::CorruptLzStream);
    }
    out.clear();
    if len == 0 { reader.finish()?; return Ok(()); }
    if out.capacity() < len { out.reserve(len - out.len()); }
    st.reset(hi_lim, n_ctx);
    let (mut scr, mut offset) = (CDF16_INIT, 0usize);
    let (mut rem, mut spans) = ([len as u64], [0u64; 4]);
    while rem[0] > 0 {
        tile_spans4_core(&mut rem, NIBBLE_TILE_SYMS as u64, &mut spans);
        decode_seq_span(
            spans[0] as usize, &mut offset, sockets, hi_lim, n_ctx, &mut reader, st, &mut scr, out,
        )?;
        decode_seq_span(
            spans[1] as usize, &mut offset, sockets, hi_lim, n_ctx, &mut reader, st, &mut scr, out,
        )?;
        decode_seq_span(
            spans[2] as usize, &mut offset, sockets, hi_lim, n_ctx, &mut reader, st, &mut scr, out,
        )?;
        decode_seq_span(
            spans[3] as usize, &mut offset, sockets, hi_lim, n_ctx, &mut reader, st, &mut scr, out,
        )?;
    }
    reader.finish()
}
/// Zero-alloc universal 4-bit nibble sequence encoder reusing `scratch` and `out`.
pub(crate) fn encode_nibble_seq_into(
    syms: &[u8], socks: Option<&[u8]>, n_socks: usize, s: &mut NcScratchArena, out: &mut Vec<u8>,
) -> Result<()> {
    encode_nibble_seq_core(syms, socks, n_socks, &mut s.seq, &mut s.trace, &mut s.words, out)
}
/// Zero-alloc universal 4-bit nibble sequence decoder reusing `scratch` and `out`.
pub(crate) fn decode_nibble_seq_into(
    wire: &[u8], len: usize, socks: Option<&[u8]>, s: &mut NcScratchArena, out: &mut Vec<u8>,
) -> Result<()> { decode_nibble_seq_core(wire, len, socks, &mut s.seq, out) }
/// Encode a compact LZ sequence stream using universal 4-bit nibble adaptive coding.
pub fn encode_nibble_seq(syms: &[u8], sockets: Option<&[u8]>, n_sockets: usize) -> Result<Vec<u8>> {
    let (mut st, tn) = (NibbleSeqState::new(0, 1), syms.len().min(NIBBLE_TILE_SYMS));
    let (mut tr, mut w) = (Vec::with_capacity(tn.saturating_mul(2)), Vec::with_capacity(tn / 2 + 16));
    let mut out = Vec::with_capacity(1 + syms.len() / 2 + 16);
    encode_nibble_seq_core(syms, sockets, n_sockets, &mut st, &mut tr, &mut w, &mut out)?; Ok(out)
}
/// Decode a universal 4-bit nibble sequence stream produced by [`encode_nibble_seq`].
pub fn decode_nibble_seq(wire: &[u8], len: usize, sockets: Option<&[u8]>) -> Result<Vec<u8>> {
    let mut st = NibbleSeqState::new(0, 1);
    let mut out = Vec::with_capacity(len.min(DEFAULT_MAX_DECODE_BYTES));
    decode_nibble_seq_core(wire, len, sockets, &mut st, &mut out)?; Ok(out)
}

#[inline(always)]
fn encode_o1m_lit(
    hi: u8, lo: u8, prev: u8, mhi: u8, mlo: u8, pm: bool, o1: &mut O1NibbleTables,
    o1m: &mut NibbleO1MatchTail, rcp: &[u32; 4096], trace: &mut Vec<(u16, u16)>,
    scr: &mut [u16; 16], aux: &mut [u16; 16],
) {
    let (h, l, mh, ml) = (usize::from(hi), usize::from(lo), usize::from(mhi), usize::from(mlo));
    trace.push(cdf16_cum_freq(o1m.select_hi(o1, prev, mh, pm, scr, aux), h));
    let lc = o1m.select_lo(o1, prev, h, mh, ml, pm, rcp, scr, aux);
    trace.push(cdf16_cum_freq(lc, l));
    o1m.update_byte(o1, prev, mh, ml, pm, h, l);
}

#[inline]
fn encode_o1m_tile(
    lits: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool], o1: &mut O1NibbleTables,
    o1m: &mut NibbleO1MatchTail, rcp: &[u32; 4096], trace: &mut Vec<(u16, u16)>,
    scr: &mut [u16; 16], aux: &mut [u16; 16],
) {
    let (mut lb, mut mb) = ([0u8; 8], [0u8; 8]);
    let (mut hi, mut lo, mut mhi, mut mlo) = ([0u8; 8], [0u8; 8], [0u8; 8], [0u8; 8]);
    let mut i = 0usize;
    while i < lits.len() {
        let t = (lits.len() - i).min(8);
        lb[..t].copy_from_slice(&lits[i..i + t]);
        mb[..t].copy_from_slice(&mbs[i..i + t]);
        split_nibbles8_core(&lb, &mut hi, &mut lo);
        split_nibbles8_core(&mb, &mut mhi, &mut mlo);
        if t > 0 {
            encode_o1m_lit(hi[0], lo[0], prevs[i], mhi[0], mlo[0], pms[i], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 1 {
            let j = i + 1;
            encode_o1m_lit(hi[1], lo[1], prevs[j], mhi[1], mlo[1], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 2 {
            let j = i + 2;
            encode_o1m_lit(hi[2], lo[2], prevs[j], mhi[2], mlo[2], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 3 {
            let j = i + 3;
            encode_o1m_lit(hi[3], lo[3], prevs[j], mhi[3], mlo[3], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 4 {
            let j = i + 4;
            encode_o1m_lit(hi[4], lo[4], prevs[j], mhi[4], mlo[4], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 5 {
            let j = i + 5;
            encode_o1m_lit(hi[5], lo[5], prevs[j], mhi[5], mlo[5], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 6 {
            let j = i + 6;
            encode_o1m_lit(hi[6], lo[6], prevs[j], mhi[6], mlo[6], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        if t > 7 {
            let j = i + 7;
            encode_o1m_lit(hi[7], lo[7], prevs[j], mhi[7], mlo[7], pms[j], o1, o1m, rcp, trace, scr, aux);
        }
        i += t;
    }
}

#[inline(always)]
fn encode_o1m_span(
    chunk_len: usize, offset: &mut usize, lits: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool],
    o1: &mut O1NibbleTables, o1m: &mut NibbleO1MatchTail, rcp: &[u32; 4096],
    trace: &mut Vec<(u16, u16)>, words: &mut Vec<u16>, scr: &mut [u16; 16], aux: &mut [u16; 16],
    out: &mut Vec<u8>,
) {
    if chunk_len == 0 { return; }
    let (off, end) = (*offset, *offset + chunk_len);
    trace.clear();
    encode_o1m_tile(
        &lits[off..end], &prevs[off..end], &mbs[off..end], &pms[off..end],
        o1, o1m, rcp, trace, scr, aux,
    );
    flush_rans_tile(trace, rcp, words, out);
    *offset = end;
}

fn encode_o1m_core(
    literals: &[u8], prev_bytes: &[u8], match_bytes: &[u8], is_post_match: &[bool],
    o1: &mut O1NibbleTables, o1m: &mut NibbleO1MatchTail,
    trace: &mut Vec<(u16, u16)>, words: &mut Vec<u16>, out: &mut Vec<u8>,
) -> Result<()> {
    let n = literals.len();
    if prev_bytes.len() != n || match_bytes.len() != n || is_post_match.len() != n {
        return Err(Error::InvalidParameter);
    }
    out.clear();
    if n == 0 { return Ok(()); }
    let (need, need_t) = (n / 2 + 32, n.min(NIBBLE_TILE_SYMS).saturating_mul(2));
    if out.capacity() < need { out.reserve(need - out.len()); }
    if trace.capacity() < need_t { trace.reserve(need_t - trace.len()); }
    let (rcp, mut scr, mut aux, mut offset) = (recip12_u32_table(), CDF16_INIT, CDF16_INIT, 0usize);
    let (mut rem, mut spans) = ([n as u64], [0u64; 4]);
    while rem[0] > 0 {
        tile_spans4_core(&mut rem, NIBBLE_TILE_SYMS as u64, &mut spans);
        encode_o1m_span(
            spans[0] as usize, &mut offset, literals, prev_bytes, match_bytes, is_post_match,
            o1, o1m, rcp, trace, words, &mut scr, &mut aux, out,
        );
        encode_o1m_span(
            spans[1] as usize, &mut offset, literals, prev_bytes, match_bytes, is_post_match,
            o1, o1m, rcp, trace, words, &mut scr, &mut aux, out,
        );
        encode_o1m_span(
            spans[2] as usize, &mut offset, literals, prev_bytes, match_bytes, is_post_match,
            o1, o1m, rcp, trace, words, &mut scr, &mut aux, out,
        );
        encode_o1m_span(
            spans[3] as usize, &mut offset, literals, prev_bytes, match_bytes, is_post_match,
            o1, o1m, rcp, trace, words, &mut scr, &mut aux, out,
        );
    }
    Ok(())
}
/// Zero-alloc Order-0/Order-1 + post-match literal encoder reusing `scratch` and `out`.
pub(crate) fn encode_nibble_o1_match_into(
    lits: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool], s: &mut NcScratchArena, out: &mut Vec<u8>,
) -> Result<()> {
    s.reset_o1m();
    encode_o1m_core(lits, prevs, mbs, pms, &mut s.o1, &mut s.o1m, &mut s.trace, &mut s.words, out)
}
/// Encode a literal stream using universal 2-step 4-bit nibble Order-0 + Order-1 + post-match coding.
pub fn encode_nibble_o1_match(
    lits: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool],
) -> Result<Vec<u8>> {
    let n = lits.len();
    if prevs.len() != n || mbs.len() != n || pms.len() != n { return Err(Error::InvalidParameter); }
    if n == 0 { return Ok(Vec::new()); }
    let (mut o1, mut o1m) = (O1NibbleTables::new_oneshot(), NibbleO1MatchTail::new());
    let tn = n.min(NIBBLE_TILE_SYMS);
    let (mut tr, mut w) = (Vec::with_capacity(tn.saturating_mul(2)), Vec::with_capacity(tn / 2 + 16));
    let mut out = Vec::with_capacity(n / 2 + 32);
    encode_o1m_core(lits, prevs, mbs, pms, &mut o1, &mut o1m, &mut tr, &mut w, &mut out)?; Ok(out)
}

struct O1MatchStream<'a> {
    reader: Reader<'a>, rcp_tbl: &'static [u32; 4096], state: u32, stream: &'a [u8], pos: usize,
    fast_limit: usize, tile_remaining: usize, total_remaining: usize, has_active_tile: bool,
    scratch: [u16; 16], aux: [u16; 16],
}
impl<'a> O1MatchStream<'a> {
    fn new(wire: &'a [u8], total_lits: usize) -> Result<Self> {
        if total_lits > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
        let mut s = Self {
            reader: Reader::new(wire), rcp_tbl: recip12_u32_table(), state: RANS_L, stream: &[], pos: 0,
            fast_limit: 0, tile_remaining: 0, total_remaining: total_lits, has_active_tile: false,
            scratch: CDF16_INIT, aux: CDF16_INIT,
        };
        if total_lits > 0 { s.open_next_tile()?; }
        Ok(s)
    }
    fn open_next_tile(&mut self) -> Result<()> {
        if self.has_active_tile { verify_terminal_shared(&[self.state], self.stream.len(), self.pos)?; }
        let (init_state, stream) = read_rans_tile(&mut self.reader)?;
        (self.state, self.stream, self.pos) = (init_state, stream, 0);
        self.fast_limit = stream.len().saturating_sub(4);
        self.tile_remaining = self.total_remaining.min(NIBBLE_TILE_SYMS);
        self.has_active_tile = true; Ok(())
    }
    #[inline(always)] fn decode_nibbles(
        &mut self, o1: &mut O1NibbleTables, o1m: &mut NibbleO1MatchTail,
        prev_byte: u8, mhi: usize, mlo: usize, is_pm: bool,
    ) -> Result<(u8, u8)> {
        if self.total_remaining == 0 { return Err(Error::CorruptLzStream); }
        if self.tile_remaining == 0 { self.open_next_tile()?; }
        let hc = o1m.select_hi(o1, prev_byte, mhi, is_pm, &mut self.scratch, &mut self.aux);
        let hi = rans_dec_step_nibble(hc, &mut self.state, self.stream, &mut self.pos, self.fast_limit)?;
        let rcp = self.rcp_tbl;
        let lc = o1m.select_lo(o1, prev_byte, hi, mhi, mlo, is_pm, rcp, &mut self.scratch, &mut self.aux);
        let lo = rans_dec_step_nibble(lc, &mut self.state, self.stream, &mut self.pos, self.fast_limit)?;
        o1m.update_byte(o1, prev_byte, mhi, mlo, is_pm, hi, lo);
        self.tile_remaining -= 1; self.total_remaining -= 1;
        Ok(((hi & 15) as u8, (lo & 15) as u8))
    }
    #[inline] fn decode_byte(
        &mut self, o1: &mut O1NibbleTables, o1m: &mut NibbleO1MatchTail,
        prev_byte: u8, match_byte: u8, is_pm: bool,
    ) -> Result<u8> {
        let (mhi, mlo) = (usize::from(match_byte >> 4) & 15, usize::from(match_byte & 0x0F));
        let (hi, lo) = self.decode_nibbles(o1, o1m, prev_byte, mhi, mlo, is_pm)?;
        Ok((hi << 4) | lo)
    }
    fn finish(self) -> Result<()> {
        if self.total_remaining != 0 || self.tile_remaining != 0 { return Err(Error::CorruptLzStream); }
        if self.has_active_tile { verify_terminal_shared(&[self.state], self.stream.len(), self.pos)?; }
        self.reader.finish()
    }
    fn decode_bulk(
        wire: &'a [u8], prevs: &[u8], mbs: &[u8], pms: &[bool],
        o1: &mut O1NibbleTables, o1m: &mut NibbleO1MatchTail, out: &mut Vec<u8>,
    ) -> Result<()> {
        let n = prevs.len();
        if mbs.len() != n || pms.len() != n { return Err(Error::InvalidParameter); }
        if n > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
        out.clear();
        if out.capacity() < n { out.reserve(n - out.len()); }
        let mut core = Self::new(wire, n)?;
        let (mut mb8, mut mhi, mut mlo) = ([0u8; 8], [0u8; 8], [0u8; 8]);
        let (mut hi, mut lo, mut bytes) = ([0u8; 8], [0u8; 8], [0u8; 8]);
        let mut i = 0usize;
        while i < n {
            let t = (n - i).min(8);
            mb8[..t].copy_from_slice(&mbs[i..i + t]);
            split_nibbles8_core(&mb8, &mut mhi, &mut mlo);
            if t > 0 {
                (hi[0], lo[0]) = core.decode_nibbles(
                    o1, o1m, prevs[i], usize::from(mhi[0]), usize::from(mlo[0]), pms[i],
                )?;
            }
            if t > 1 {
                (hi[1], lo[1]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 1], usize::from(mhi[1]), usize::from(mlo[1]), pms[i + 1],
                )?;
            }
            if t > 2 {
                (hi[2], lo[2]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 2], usize::from(mhi[2]), usize::from(mlo[2]), pms[i + 2],
                )?;
            }
            if t > 3 {
                (hi[3], lo[3]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 3], usize::from(mhi[3]), usize::from(mlo[3]), pms[i + 3],
                )?;
            }
            if t > 4 {
                (hi[4], lo[4]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 4], usize::from(mhi[4]), usize::from(mlo[4]), pms[i + 4],
                )?;
            }
            if t > 5 {
                (hi[5], lo[5]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 5], usize::from(mhi[5]), usize::from(mlo[5]), pms[i + 5],
                )?;
            }
            if t > 6 {
                (hi[6], lo[6]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 6], usize::from(mhi[6]), usize::from(mlo[6]), pms[i + 6],
                )?;
            }
            if t > 7 {
                (hi[7], lo[7]) = core.decode_nibbles(
                    o1, o1m, prevs[i + 7], usize::from(mhi[7]), usize::from(mlo[7]), pms[i + 7],
                )?;
            }
            pack_nibbles8_core(&hi, &lo, &mut bytes);
            out.extend_from_slice(&bytes[..t]);
            i += t;
        }
        core.finish()
    }
}

/// Zero-alloc arena-borrowing streaming decoder for [`encode_nibble_o1_match_into`].
pub(crate) struct NibbleO1MatchDecoderRef<'a, 's> { core: O1MatchStream<'a>, scratch: &'s mut NcScratchArena }
impl<'a, 's> NibbleO1MatchDecoderRef<'a, 's> {
    pub(crate) fn new(wire: &'a [u8], total_lits: usize, scratch: &'s mut NcScratchArena) -> Result<Self> {
        scratch.reset_o1m(); Ok(Self { core: O1MatchStream::new(wire, total_lits)?, scratch })
    }
    #[inline] pub(crate) fn decode_byte(&mut self, prev: u8, mb: u8, pm: bool) -> Result<u8> {
        self.core.decode_byte(&mut self.scratch.o1, &mut self.scratch.o1m, prev, mb, pm)
    }
    pub(crate) fn finish(self) -> Result<()> { self.core.finish() }
}
/// Zero-alloc bulk decoder for [`encode_nibble_o1_match_into`] reusing `scratch` and `out`.
#[cfg(test)]
pub(crate) fn decode_nibble_o1_match_into(
    wire: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool], s: &mut NcScratchArena, out: &mut Vec<u8>,
) -> Result<()> {
    s.reset_o1m(); O1MatchStream::decode_bulk(wire, prevs, mbs, pms, &mut s.o1, &mut s.o1m, out)
}

/// Streaming byte-by-byte decoder for [`encode_nibble_o1_match`].
pub struct NibbleO1MatchDecoder<'a> { core: O1MatchStream<'a>, o1: O1NibbleTables, o1m: NibbleO1MatchTail }
impl<'a> NibbleO1MatchDecoder<'a> {
    /// Initialize a streaming 4-bit nibble Order-1 + post-match decoder for `total_lits` literals.
    pub fn new(wire: &'a [u8], total_lits: usize) -> Result<Self> {
        Ok(Self {
            core: O1MatchStream::new(wire, total_lits)?,
            o1: O1NibbleTables::new_oneshot(), o1m: NibbleO1MatchTail::new(),
        })
    }
    /// Decode the next literal byte given causal `prev_byte` and optional post-match `match_byte`.
    #[inline] pub fn decode_byte(&mut self, prev_byte: u8, match_byte: u8, is_pm: bool) -> Result<u8> {
        self.core.decode_byte(&mut self.o1, &mut self.o1m, prev_byte, match_byte, is_pm)
    }
    /// Verify terminal `state == RANS_L`, exact stream consumption, and zero trailing bytes.
    pub fn finish(self) -> Result<()> { self.core.finish() }
}
/// Bulk convenience decoder for [`encode_nibble_o1_match`] given pre-aligned context slices.
pub fn decode_nibble_o1_match(
    wire: &[u8], prevs: &[u8], mbs: &[u8], pms: &[bool],
) -> Result<Vec<u8>> {
    let n = prevs.len();
    if mbs.len() != n || pms.len() != n { return Err(Error::InvalidParameter); }
    if n > DEFAULT_MAX_DECODE_BYTES { return Err(Error::OutputTooLarge); }
    let (mut o1, mut o1m) = (O1NibbleTables::new_oneshot(), NibbleO1MatchTail::new());
    let mut out = Vec::with_capacity(n);
    O1MatchStream::decode_bulk(wire, prevs, mbs, pms, &mut o1, &mut o1m, &mut out)?; Ok(out)
}

#[inline] fn brp2_header_crc(flags: u8, table_bytes: &[u8]) -> u32 {
    !crc32_update(crc32_update(crc32_update(0xFFFF_FFFFu32, &MAGIC_PARALLEL_BLOCKS), &[flags]), table_bytes)
}
fn finish_brp2_frame(raw_len: usize, block_lens: &[usize], enc: &[(Vec<u8>, u32)]) -> Vec<u8> {
    let mut table = Vec::with_capacity(16 + block_lens.len().saturating_mul(12));
    let (mut total_payload, mut crc_le) = (0usize, [0u8; 4]);
    write_varint_u64(&mut table, raw_len as u64);
    write_varint_u64(&mut table, block_lens.len() as u64);
    for (&blen, (comp, crc)) in block_lens.iter().zip(enc.iter()) {
        write_varint_u64(&mut table, blen as u64); write_varint_u64(&mut table, comp.len() as u64);
        u32_to_le4_core(*crc, &mut crc_le);
        table.extend_from_slice(&crc_le);
        total_payload = total_payload.saturating_add(comp.len());
    }
    let hcrc = brp2_header_crc(BRP2_VERSION_FLAGS, &table);
    u32_to_le4_core(hcrc, &mut crc_le);
    let mut out = Vec::with_capacity(9 + table.len() + total_payload);
    out.extend_from_slice(&MAGIC_PARALLEL_BLOCKS); out.push(BRP2_VERSION_FLAGS);
    out.extend_from_slice(&crc_le); out.extend_from_slice(&table);
    for (comp, _) in enc { out.extend_from_slice(comp); }
    out
}
fn parse_brp2_header(
    framed: &[u8], max_decode_bytes: usize,
) -> Result<(usize, Vec<(usize, usize, usize, u32)>)> {
    if framed.len() < 9 { return Err(Error::TruncatedStream); }
    if framed[0..4] != MAGIC_PARALLEL_BLOCKS { return Err(Error::InvalidMagic); }
    let flags = framed[4];
    if flags != BRP2_VERSION_FLAGS { return Err(Error::UnsupportedFormat); }
    let mut hcrc_out = [0u32; 1];
    u32_from_le4_core(&[framed[5], framed[6], framed[7], framed[8]], &mut hcrc_out);
    let (expected_hcrc, mut pos) = (hcrc_out[0], 9usize);
    let raw_len = usize::try_from(read_varint_u64(framed, &mut pos)?).map_err(|_| Error::OutputTooLarge)?;
    if raw_len > max_decode_bytes { return Err(Error::OutputTooLarge); }
    let n_blocks = usize::try_from(read_varint_u64(framed, &mut pos)?).map_err(|_| Error::CorruptState)?;
    if raw_len == 0 {
        if n_blocks != 0 { return Err(Error::CorruptState); }
        let table = framed.get(9..pos).ok_or(Error::TruncatedStream)?;
        if brp2_header_crc(flags, table) != expected_hcrc { return Err(Error::ChecksumMismatch); }
        return if pos == framed.len() { Ok((0, Vec::new())) } else { Err(Error::TrailingBytes) };
    }
    if n_blocks == 0 || n_blocks > raw_len { return Err(Error::CorruptState); }
    let (mut descs, mut sum_raw, mut sum_comp) = (Vec::with_capacity(n_blocks), 0usize, 0usize);
    let mut bcrc = [0u32; 1];
    for _ in 0..n_blocks {
        let br = usize::try_from(read_varint_u64(framed, &mut pos)?).map_err(|_| Error::OutputTooLarge)?;
        if br == 0 { return Err(Error::CorruptState); }
        let bc = usize::try_from(read_varint_u64(framed, &mut pos)?).map_err(|_| Error::TruncatedStream)?;
        let crc_end = pos.checked_add(4).ok_or(Error::TruncatedStream)?;
        let cb = framed.get(pos..crc_end).ok_or(Error::TruncatedStream)?;
        pos = crc_end;
        u32_from_le4_core(&[cb[0], cb[1], cb[2], cb[3]], &mut bcrc);
        sum_raw = sum_raw.checked_add(br).ok_or(Error::OutputTooLarge)?;
        if sum_raw > raw_len { return Err(Error::CorruptState); }
        sum_comp = sum_comp.checked_add(bc).ok_or(Error::TruncatedStream)?;
        descs.push((br, bc, bcrc[0]));
    }
    let table_end = pos;
    if brp2_header_crc(flags, framed.get(9..table_end).ok_or(Error::TruncatedStream)?) != expected_hcrc {
        return Err(Error::ChecksumMismatch);
    }
    if sum_raw != raw_len { return Err(Error::CorruptState); }
    let total_end = table_end.checked_add(sum_comp).ok_or(Error::TruncatedStream)?;
    if total_end > framed.len() { return Err(Error::TruncatedStream); }
    if total_end < framed.len() { return Err(Error::TrailingBytes); }
    let (mut spans, mut base) = (Vec::with_capacity(n_blocks), [table_end as u64]);
    let (mut lens4, mut ends4) = ([0u64; 4], [0u64; 4]);
    for ch in descs.chunks(4) {
        let start = base[0] as usize;
        lens4 = [0u64; 4];
        if ch.len() > 0 { lens4[0] = ch[0].1 as u64; }
        if ch.len() > 1 { lens4[1] = ch[1].1 as u64; }
        if ch.len() > 2 { lens4[2] = ch[2].1 as u64; }
        if ch.len() > 3 { lens4[3] = ch[3].1 as u64; }
        prefix_sum4_u64_core(&mut base, &lens4, &mut ends4);
        if ch.len() > 0 { spans.push((start, ends4[0] as usize, ch[0].0, ch[0].2)); }
        if ch.len() > 1 { spans.push((ends4[0] as usize, ends4[1] as usize, ch[1].0, ch[1].2)); }
        if ch.len() > 2 { spans.push((ends4[1] as usize, ends4[2] as usize, ch[2].0, ch[2].2)); }
        if ch.len() > 3 { spans.push((ends4[2] as usize, ends4[3] as usize, ch[3].0, ch[3].2)); }
    }
    Ok((raw_len, spans))
}
fn assemble_brp2_decoded(raw_len: usize, decoded: Vec<Result<Vec<u8>>>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(raw_len);
    for res in decoded { out.extend_from_slice(&res?); }
    if out.len() != raw_len { Err(Error::CorruptState) } else { Ok(out) }
}
/// Compress `data` into a deterministic `BRP2` framed stream using caller-provided executor `exec`.
pub fn compress_blocks_with_exec<F, E>(data: &[u8], block_bytes: usize, encode_block: F, exec: E) -> Vec<u8>
where
    F: Fn(&[u8]) -> Vec<u8> + Sync,
    E: for<'a> FnOnce(usize, &'a (dyn Fn(usize) -> (Vec<u8>, u32) + Sync + 'a)) -> Vec<(Vec<u8>, u32)>,
{
    let eff = if block_bytes == 0 { DEFAULT_PARALLEL_BLOCK_BYTES } else { block_bytes };
    let blocks: Vec<&[u8]> = if data.is_empty() { Vec::new() } else { data.chunks(eff).collect() };
    let lens: Vec<usize> = blocks.iter().map(|b| b.len()).collect();
    let work = |i: usize| (encode_block(blocks[i]), crc32_ieee(blocks[i]));
    finish_brp2_frame(data.len(), &lens, &exec(blocks.len(), &work))
}
/// Decompress and verify a `BRP2` framed stream using caller-provided executor `exec`.
pub fn decompress_blocks_with_exec<F, E>(
    framed: &[u8], max_decode_bytes: usize, decode_block: F, exec: E,
) -> Result<Vec<u8>>
where
    F: Fn(&[u8], usize) -> Result<Vec<u8>> + Sync,
    E: for<'a> FnOnce(usize, &'a (dyn Fn(usize) -> Result<Vec<u8>> + Sync + 'a)) -> Vec<Result<Vec<u8>>>,
{
    let (raw_len, spans) = parse_brp2_header(framed, max_decode_bytes)?;
    if raw_len == 0 { return Ok(Vec::new()); }
    let work = |i: usize| {
        let (s, e, blk_raw, blk_crc) = spans[i];
        let dec = decode_block(&framed[s..e], blk_raw)?;
        if dec.len() != blk_raw { return Err(Error::CorruptState); }
        if crc32_ieee(&dec) != blk_crc { return Err(Error::ChecksumMismatch); }
        Ok(dec)
    };
    let decoded = exec(spans.len(), &work);
    if decoded.len() != spans.len() { return Err(Error::CorruptState); }
    assemble_brp2_decoded(raw_len, decoded)
}
/// Compress `data` into a deterministic `BRP2` framed stream (`no_std` sequential blocks).
pub fn compress_parallel_blocks<F: Fn(&[u8]) -> Vec<u8> + Sync>(
    data: &[u8], block_bytes: usize, _max_threads: usize, encode_block: F,
) -> Vec<u8> {
    compress_blocks_with_exec(data, block_bytes, encode_block, |n, w| (0..n).map(w).collect())
}
/// Compress `data` into a deterministic `BRP2` framed stream (`no_std`).
pub fn compress_blocks_pooled<F: Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static>(
    data: &[u8], block_bytes: usize, max_threads: usize, encode_block: F,
) -> Vec<u8> { compress_parallel_blocks(data, block_bytes, max_threads, encode_block) }
/// Decompress and verify a `BRP2` framed stream (`no_std` sequential blocks).
pub fn decompress_parallel_blocks<F: Fn(&[u8], usize) -> Result<Vec<u8>> + Sync>(
    framed: &[u8], max_decode_bytes: usize, _max_threads: usize, decode_block: F,
) -> Result<Vec<u8>> {
    decompress_blocks_with_exec(framed, max_decode_bytes, decode_block, |n, w| (0..n).map(w).collect())
}
/// Decompress and verify a `BRP2` stream (`no_std`).
pub fn decompress_blocks_pooled<F: Fn(&[u8], usize) -> Result<Vec<u8>> + Send + Sync + 'static>(
    framed: &[u8], max_decode_bytes: usize, max_threads: usize, decode_block: F,
) -> Result<Vec<u8>> { decompress_parallel_blocks(framed, max_decode_bytes, max_threads, decode_block) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recip12_tile_header_and_cdf_invariants() {
        let tbl = recip12_u32_table();
        assert_eq!(core::mem::size_of_val(tbl), 16_384);
        for f in 1..=4095u32 {
            let xm = ((RANS_L >> 12) << 16).wrapping_mul(f);
            for s in [0, 1, f - 1, f, f + 1, RANS_L, xm - 1, 0x7FFF_FFFFu32] {
                assert_eq!(div_mod_prob12(s, f, tbl), (s / f, s % f));
            }
        }
        let enc = encode_adaptive_nc_nibble(b"hello_tile_test", 9, 8);
        assert_eq!(enc[2], DEFAULT_TILE_LOG2);
        for bt in [TILE_LOG2_MIN - 1, TILE_LOG2_MAX + 1] {
            let mut bad = enc.clone(); bad[2] = bt;
            assert_eq!(decode_adaptive_nc_nibble(&bad, 15), Err(Error::UnsupportedFormat));
        }
        let mono = |cdf: &[u16; 16]| {
            assert_eq!(cdf[15], 4096); let mut p = 0u16;
            for &c in cdf { assert!(c > p); p = c; }
        };
        for lim in 0..16usize { mono(&CDF16_INIT_BY_COUNT[lim]); }
        let (mut cdf, mut out) = (CDF16_INIT, CDF16_INIT);
        for step in 0..128usize {
            adapt_cdf16_core(&mut cdf, &CDF16_TARGET[(step * 7 + 3) & 15], &ADAPT_SB_3);
            for sym in 0..16usize {
                for sh in 1..=5u32 { exclude_cdf16_sym(&cdf, sym, sh, tbl, &mut out); mono(&out); }
            }
        }
    }
    #[test]
    fn nibble_seq_and_o1_match_multitile_knockouts() {
        let s1: Vec<u8> = (0..20_000usize).map(|i| ((i * 5 + (i >> 4)) & 15) as u8).collect();
        let w1 = encode_nibble_seq(&s1, None, 1).expect("e1");
        assert!(w1[0] >> 4 == 0 && decode_nibble_seq(&w1, s1.len(), None).expect("d1") == s1);
        let socks: Vec<u8> = (0..20_000usize).map(|i| (i & 3) as u8).collect();
        let s2: Vec<u8> = socks.iter().enumerate()
            .map(|(i, &c)| (c * 16 + ((i * 3) % 12) as u8).min(75)).collect();
        let w2 = encode_nibble_seq(&s2, Some(&socks), 4).expect("e2");
        let w2n = encode_nibble_seq(&s2, None, 1).expect("e2n");
        assert_eq!(decode_nibble_seq(&w2, s2.len(), Some(&socks)).expect("d2"), s2);
        assert!(w2.len() != w2n.len() && w2.len() < w2n.len());
        let mut tr = w1.clone(); tr.push(0xFF);
        assert_eq!(decode_nibble_seq(&tr, s1.len(), None), Err(Error::TrailingBytes));
        let n = 20_000usize;
        let (mut lits, mut prevs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut mbs, mut is_pm) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let pm = (i & 1) == 0;
            prevs.push(b'a' + (i % 8) as u8); mbs.push(b'a' + ((i + 3) % 16) as u8); is_pm.push(pm);
            lits.push(b'a' + (if pm { (i + 4) % 16 } else { (i + 1) % 8 }) as u8);
        }
        let wl = encode_nibble_o1_match(&lits, &prevs, &mbs, &is_pm).expect("el");
        assert_eq!(decode_nibble_o1_match(&wl, &prevs, &mbs, &is_pm).expect("dl"), lits);
        let wn = encode_nibble_o1_match(&lits, &prevs, &mbs, &vec![false; n]).expect("en");
        assert!(wl.len() != wn.len() && wl.len() < wn.len());
        let mut t2 = wl.clone(); t2.push(0x42);
        assert_eq!(decode_nibble_o1_match(&t2, &prevs, &mbs, &is_pm), Err(Error::TrailingBytes));
    }
    #[test]
    fn arena_dirty_reset_and_counterfactual_isolation() {
        let (mut dirty, mut fresh) = (NcScratchArena::new(), NcScratchArena::new());
        let (mut wd, mut wf, mut wnr, mut dec) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let sp: Vec<u8> = (0..1024usize).map(|i| b"{[(SECRET_TENANT_A_TOKEN)]}"[i % 26]).collect();
        let dn: Vec<u8> = (0..24_000usize)
            .map(|i| (((i * 131) ^ (i >> 3) ^ (i >> 7)) & 0xFF) as u8).collect();
        let pr: Vec<u8> = (0..1536usize).map(|i| b"fn tenant_b(x: [u8; 4]) { x[0] + 1 }\n"[i % 37]).collect();
        encode_adaptive_nc_nibble_into(&sp, 9, 8, &mut dirty, &mut wd);
        encode_adaptive_nc_nibble_into(&pr, 9, 8, &mut dirty, &mut wd);
        encode_adaptive_nc_nibble_into(&pr, 9, 8, &mut fresh, &mut wf);
        assert_eq!(wd, wf);
        decode_adaptive_nc_nibble_into(&wd, pr.len(), &mut dirty, &mut dec).expect("dec sp");
        assert_eq!(dec, pr);
        encode_adaptive_nc_nibble_into(&dn, 10, 9, &mut dirty, &mut wd);
        encode_nc_core(&pr, 9, 8, &mut dirty.o1, &mut dirty.nc, &mut dirty.trace, &mut dirty.words, &mut wnr);
        assert_ne!(wnr, wf);
        dirty.reset();
        encode_adaptive_nc_nibble_into(&pr, 9, 8, &mut dirty, &mut wd);
        assert_eq!(wd, wf);
        let (prevs, mbs, pms): (Vec<u8>, Vec<u8>, Vec<bool>) = (
            (0..pr.len()).map(|i| if i == 0 { 0 } else { pr[i - 1] }).collect(),
            (0..pr.len()).map(|i| pr[(i + 5) % pr.len()]).collect(),
            (0..pr.len()).map(|i| (i & 1) == 0).collect(),
        );
        encode_nibble_o1_match_into(&pr, &prevs, &mbs, &pms, &mut fresh, &mut wf).expect("o1f");
        encode_adaptive_nc_nibble_into(&sp, 9, 8, &mut dirty, &mut wd);
        encode_o1m_core(
            &pr, &prevs, &mbs, &pms, &mut dirty.o1, &mut dirty.o1m,
            &mut dirty.trace, &mut dirty.words, &mut wnr,
        ).expect("o1nr");
        assert_ne!(wnr, wf);
        encode_nibble_o1_match_into(&pr, &prevs, &mbs, &pms, &mut dirty, &mut wd).expect("o1d");
        assert_eq!(wd, wf);
        decode_nibble_o1_match_into(&wd, &prevs, &mbs, &pms, &mut dirty, &mut dec).expect("do1");
        assert_eq!(dec, pr);
        let socks: Vec<u8> = (0..pr.len()).map(|i| (i & 3) as u8).collect();
        let syms: Vec<u8> = (0..pr.len()).map(|i| ((i * 7 + (i >> 2)) % 64) as u8).collect();
        let alt: Vec<u8> = (0..pr.len()).map(|i| (63 - (i % 64)) as u8).collect();
        encode_nibble_seq_into(&alt, Some(&socks), 4, &mut dirty, &mut wd).expect("sqa");
        encode_nibble_seq_into(&syms, Some(&socks), 4, &mut dirty, &mut wd).expect("sqd");
        encode_nibble_seq_into(&syms, Some(&socks), 4, &mut fresh, &mut wf).expect("sqf");
        assert_eq!(wd, wf);
        decode_nibble_seq_into(&wd, syms.len(), Some(&socks), &mut dirty, &mut dec).expect("dsq");
        assert_eq!(dec, syms);
    }
    #[test]
    fn exec_hooks_match_parallel_blocks_brp2() {
        let data: Vec<u8> = (0..9000usize).map(|i| ((i * 19 + (i >> 3)) & 0x7F) as u8).collect();
        let seq_frame = compress_parallel_blocks(&data, 2048, 4, |b| encode_adaptive_nc_nibble(b, 9, 8));
        let rev_frame = compress_blocks_with_exec(
            &data, 2048, |b| encode_adaptive_nc_nibble(b, 9, 8),
            |n, w| {
                let mut out: Vec<Option<(Vec<u8>, u32)>> = (0..n).map(|_| None).collect();
                for i in (0..n).rev() { out[i] = Some(w(i)); }
                out.into_iter().map(|v| v.expect("slot")).collect()
            },
        );
        assert_eq!(rev_frame, seq_frame);
        let dec = decompress_blocks_with_exec(&rev_frame, data.len(), decode_adaptive_nc_nibble, |n, w| {
            let mut out: Vec<Option<Result<Vec<u8>>>> = (0..n).map(|_| None).collect();
            for i in (0..n).rev() { out[i] = Some(w(i)); }
            out.into_iter().map(|v| v.expect("slot")).collect()
        }).expect("dec_exec");
        assert_eq!(dec, data);
        let bad = decompress_blocks_with_exec(
            &rev_frame, data.len(), decode_adaptive_nc_nibble, |_, _| Vec::new(),
        );
        assert_eq!(bad, Err(Error::CorruptState));
    }
}
