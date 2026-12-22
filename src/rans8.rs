//! 4-way and 8-way interleaved SIMD-friendly rANS entropy coding (`BRN1`),
//! backed by the shared Rattle (`.rt`) `ZRANS` entropy kernel (`crate::zrans::zrans_core`).

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::wire::{
    balanced_chunks, expect_magic, framed_header_crc, write_framed_header, write_varint_u32,
    Error, Reader, Result, DEFAULT_MAX_DECODE_BYTES,
};
pub use crate::zrans::zrans_core::RANS_L;
pub(crate) use crate::zrans::zrans_core::{
    context_bucket_high_nibble, context_bucket_low15, rans_enc_4lanes_core,
    rans_enc_step_core, rans_refill_branchless, EncSym, RANS_UPPER,
};

/// Framed rANS stream magic header (`BRN1`).
pub const MAGIC_RANS: [u8; 4] = *b"BRN1";
pub(crate) const BATCH_STEPS: usize = 64;
pub(crate) const MAX_STAGE_WORDS: usize = BATCH_STEPS * 8;
pub(crate) const MAX_WIN_BYTES: usize = MAX_STAGE_WORDS * 2;

const FLAG_ORDER1: u8 = 0x10;
const FLAG_CTX_LOW15: u8 = 0x20;
const FLAG_EXTERNAL_MODEL: u8 = 0x40;
const NUM_CONTEXTS: usize = 16;

/// Probability normalization precision for rANS frequency tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleBits {
    #[doc = "12-bit precision (M = 4096): compact 16 KiB L1D-resident decode LUT."] Bits12 = 12,
    #[doc = "14-bit precision (M = 16384): higher modeling precision, 128 KiB LUT."] Bits14 = 14,
}

impl ScaleBits {
    /// Return the bit shift count (`12` or `14`).
    #[inline] #[must_use] pub const fn bits(self) -> u32 { self as u32 }
    /// Return the total normalized probability mass `1 << bits`.
    #[inline] #[must_use] pub const fn total(self) -> u32 { 1u32 << (self as u32) }
    #[inline]
    pub(crate) fn from_u8(raw: u8) -> Result<Self> {
        match raw { 12 => Ok(Self::Bits12), 14 => Ok(Self::Bits14), _ => Err(Error::UnsupportedFormat) }
    }
}

/// Previous-byte quantization map for order-1 context-modeled 8-way rANS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextMap {
    #[doc = "Bucket by upper 4 bits (prev >> 4): effective for general bytes and pixels."] HighNibble,
    #[doc = "Bucket 0..=14 verbatim and >= 15 into bucket 15: effective for runs/levels."] Low15,
}

impl ContextMap {
    #[inline]
    const fn bucket(self, prev: u8) -> usize {
        match self {
            Self::HighNibble => context_bucket_high_nibble(prev),
            Self::Low15 => context_bucket_low15(prev),
        }
    }
}

#[derive(Debug, Clone)]
enum DecodeLut { Lut12(Box<[u32; 4096]>), Lut14(Box<[u64; 16384]>) }

/// Word width abstraction for packed LUT entries (`u32` for 12-bit, `u64` for 14-bit).
pub(crate) trait LutWord: Copy { fn as_u64(self) -> u64; }
impl LutWord for u32 { #[inline(always)] fn as_u64(self) -> u64 { u64::from(self) } }
impl LutWord for u64 { #[inline(always)] fn as_u64(self) -> u64 { self } }

/// Unpack 4 packed LUT entries for `bits` (`10..=14`) and advance 4 rANS states in-place.
/// @domain entries: 0..=68719476735, states: 32768..=2147483647, bits: 10..=14
#[inline(always)]
fn rans_unpack_4lanes_core(
    entries: &[u64; 4], bits: u32, states: &mut [u32; 4], syms: &mut [u8; 4],
) {
    let sh = bits & 15;
    let mask = (1u32 << sh).wrapping_sub(1);
    for k in 0..4usize {
        let e = entries[k];
        let s = states[k];
        syms[k] = (e & 0xFF) as u8;
        let t = e >> 8;
        let bias = (t as u32) & mask;
        let freq = (((t >> sh) as u32) & mask).wrapping_add(1);
        states[k] = freq.wrapping_mul(s >> sh).wrapping_add(bias);
    }
}

/// Branchless 4-lane 16-bit rANS refill over 4 lookahead words (`adv_bytes[0] in {0,2,4,6,8}`).
/// @domain states: 0..=2147483647, words: 0..=65535
#[inline(always)]
fn rans_refill_4lanes_core(
    states: &[u32; 4], words: &[u16; 4], next_states: &mut [u32; 4], adv_bytes: &mut [u32; 1],
) {
    let mut used = 0u32;
    for k in 0..4usize {
        let w = words[(used & 3) as usize];
        let s = states[k];
        let need = if s < 32_768 { 1u32 } else { 0u32 };
        let mask = 0u32.wrapping_sub(need);
        let refilled = (s << 16) | (w as u32);
        next_states[k] = s ^ ((refilled ^ s) & mask);
        used += need;
    }
    adv_bytes[0] = used << 1;
}

/// Zero-bounds-check O(1) packed LUT slot decoder shared across 12-bit and 14-bit tables.
#[inline(always)]
pub(crate) fn decode_packed_slot<W: LutWord, const N: usize, const BITS: u32>(
    lut: &[W; N], slot: u32,
) -> (u8, u32, u32) {
    let mask = (1u32 << BITS) - 1;
    let entry = lut[(slot & mask) as usize].as_u64();
    let sym = (entry & 0xFF) as u8;
    let bias = ((entry >> 8) & u64::from(mask)) as u32;
    let freq = (((entry >> (8 + BITS)) as u32) & mask) + 1;
    (sym, freq, bias)
}

/// Checked single-word 16-bit rANS refill for tail/slow paths.
#[inline(never)]
pub(crate) fn refill_checked_u16(next: u32, stream: &[u8], pos: &mut usize) -> Result<u32> {
    if next < RANS_L {
        let end = pos.checked_add(2).ok_or(Error::CorruptState)?;
        let Some(&[b0, b1]) = stream.get(*pos..end) else { return Err(Error::CorruptState); };
        *pos = end;
        Ok((next << 16) | u32::from(u16::from_le_bytes([b0, b1])))
    } else {
        Ok(next)
    }
}

/// Read one `(freq - 1)` LEB128 frequency entry and accumulate validated sum `<= total`.
#[inline]
pub(crate) fn read_checked_freq(reader: &mut Reader<'_>, total: u32, sum: &mut u32) -> Result<u16> {
    let f = reader.read_varint_u32()?.checked_add(1).ok_or(Error::CorruptProbabilityTable)?;
    *sum = sum.checked_add(f).ok_or(Error::CorruptProbabilityTable)?;
    if f > total || *sum > total { return Err(Error::CorruptProbabilityTable); }
    Ok(f as u16)
}

/// Normalized static rANS probability model with reciprocal encoder and optional O(1) LUT decoder.
#[derive(Debug, Clone)]
pub struct RansModel {
    scale: ScaleBits,
    freqs: [u16; 256],
    enc: [EncSym; 256],
    lut: Option<DecodeLut>,
    single_symbol: Option<u8>,
}

impl RansModel {
    /// Normalize raw symbol counts into an encoder-ready `ScaleBits` probability model (`0` LUT alloc).
    pub fn from_counts(counts: &[u64; 256], scale: ScaleBits) -> Result<Self> {
        Self::from_normalized_enc(&normalize_counts(counts, scale)?, scale)
    }

    /// Build an encoder-ready model directly from a slice of bytes (`0` LUT alloc).
    pub fn from_bytes(data: &[u8], scale: ScaleBits) -> Result<Self> {
        let mut counts = [0u64; 256];
        for &b in data { counts[(b as usize) & 255] += 1; }
        Self::from_counts(&counts, scale)
    }

    /// Construct a validated encoder-only model without allocating a `DecodeLut` (`0` heap allocs).
    pub(crate) fn from_normalized_enc(freqs: &[u16; 256], scale: ScaleBits) -> Result<Self> {
        let total = scale.total();
        let mut acc = [0u32; 3];
        for blk in 0..64usize {
            let b = blk * 4;
            let ch = [freqs[b], freqs[b + 1], freqs[b + 2], freqs[b + 3]];
            validate_freqs_4_core(&ch, b as u32, &mut acc);
        }
        if acc[0] != total || acc[1] == 0 { return Err(Error::CorruptProbabilityTable); }
        let (mut enc, mut sum, sbits) = ([EncSym::default(); 256], 0u32, scale.bits());
        for blk in 0..64usize {
            let b = blk * 4;
            let ch = [freqs[b], freqs[b + 1], freqs[b + 2], freqs[b + 3]];
            let mut xm4 = [0u32; 4];
            enc_xmax_4_core(&ch, sbits, &mut xm4);
            let mut set_sym = |k: usize| {
                let f = u32::from(ch[k]);
                if f > 0 {
                    let l = if f == 1 { 0u32 } else { (f - 1).ilog2() + 1 };
                    let rcp_shift = 31 + l;
                    let rcp = (1u64 << rcp_shift).div_ceil(u64::from(f));
                    enc[b + k] = EncSym { freq: f, cum: sum, x_max: xm4[k], rcp, rcp_shift };
                    sum += f;
                }
            };
            set_sym(0); set_sym(1); set_sym(2); set_sym(3);
        }
        let single_symbol = (acc[1] == 1).then_some(acc[2] as u8);
        Ok(Self { scale, freqs: *freqs, enc, lut: None, single_symbol })
    }

    fn with_decode_lut(mut self) -> Self {
        self.lut = build_decode_lut(&self.freqs, &self.enc, self.scale);
        self
    }

    /// Construct a validated model with O(1) decode LUT from pre-normalized frequencies.
    pub fn from_normalized(freqs: &[u16; 256], scale: ScaleBits) -> Result<Self> {
        Self::from_normalized_enc(freqs, scale).map(Self::with_decode_lut)
    }

    /// Return the normalized frequency array (sums to `scale.total()`).
    #[inline] #[must_use] pub fn freqs(&self) -> &[u16; 256] { &self.freqs }
    /// Return the probability scale precision.
    #[inline] #[must_use] pub const fn scale(&self) -> ScaleBits { self.scale }
    #[inline] pub(crate) fn enc_table(&self) -> &[EncSym; 256] { &self.enc }
    #[inline] pub(crate) fn single_symbol(&self) -> Option<u8> { self.single_symbol }
    #[inline] pub(crate) fn lut_12(&self) -> Option<&[u32; 4096]> {
        match &self.lut { Some(DecodeLut::Lut12(t)) => Some(t), _ => None }
    }
    #[inline] pub(crate) fn lut_14(&self) -> Option<&[u64; 16384]> {
        match &self.lut { Some(DecodeLut::Lut14(t)) => Some(t), _ => None }
    }
    /// Populate a caller-owned `12-bit` decode LUT in-place (`0` heap allocations).
    pub(crate) fn fill_lut_12(&self, dst: &mut [u32; 4096]) {
        fill_lut_into(&self.freqs, &self.enc, dst, 0, |w| w as u32);
    }

    pub(crate) fn write_bitmap(&self, out: &mut Vec<u8>) {
        let mut bitmap = [0u8; 32];
        for blk in 0..4usize {
            let mut f64 = [0u16; 64];
            f64.copy_from_slice(&self.freqs[blk * 64..(blk + 1) * 64]);
            let mut bm8 = [0u8; 8];
            pack_presence_bitmap8(&f64, &mut bm8);
            bitmap[blk * 8..(blk + 1) * 8].copy_from_slice(&bm8);
        }
        out.extend_from_slice(&bitmap);
        for &f in &self.freqs { if f > 0 { write_varint_u32(out, u32::from(f - 1)); } }
    }

    pub(crate) fn read_bitmap_enc(reader: &mut Reader<'_>, scale: ScaleBits) -> Result<Self> {
        let bitmap = reader.read_bytes(32)?;
        let (total, mut sum, mut freqs) = (scale.total(), 0u32, [0u16; 256]);
        for (blk, &byte) in bitmap.iter().enumerate() {
            let mut bits = [0u8; 8];
            unpack_bitmap_bits8_core(byte, &mut bits);
            let base = blk * 8;
            let mut rd = |k: usize| -> Result<()> {
                if bits[k] != 0 {
                    freqs[base + k] = read_checked_freq(reader, total, &mut sum)?;
                }
                Ok(())
            };
            rd(0)?; rd(1)?; rd(2)?; rd(3)?; rd(4)?; rd(5)?; rd(6)?; rd(7)?;
        }
        if sum != total { return Err(Error::CorruptProbabilityTable); }
        Self::from_normalized_enc(&freqs, scale)
    }

    pub(crate) fn read_bitmap(reader: &mut Reader<'_>, scale: ScaleBits) -> Result<Self> {
        Self::read_bitmap_enc(reader, scale).map(Self::with_decode_lut)
    }
}

/// Unpack 1 presence-bitmap byte into 8 `{0, 1}` lane flags.
/// @domain byte: 0..=255
#[inline(always)]
fn unpack_bitmap_bits8_core(byte: u8, bits: &mut [u8; 8]) {
    for k in 0..8usize {
        bits[k] = (byte >> (k as u32)) & 1;
    }
}

/// Reverse 4 `u16` rANS stream words into 8 little-endian bytes.
/// @domain words: 0..=65535
#[inline(always)]
fn rev_pack_u16_le4_core(words: &[u16; 4], out: &mut [u8; 8]) {
    for k in 0..4usize {
        let w = words[3 - k];
        out[k * 2] = (w & 0xFF) as u8;
        out[k * 2 + 1] = (w >> 8) as u8;
    }
}

/// Check that 4 rANS lane states all lie in `[RANS_L, RANS_UPPER)` (`1` = all valid, `0` = invalid).
/// @domain states: 0..=4294967295
#[inline(always)]
fn check_rans_states4_core(states: &[u32; 4]) -> u32 {
    let mut ok = 1u32;
    for k in 0..4usize {
        let v = states[k];
        if v < 32_768 || (v >> 31) != 0 { ok = 0; }
    }
    ok
}

/// Compute 4 `EncSym::x_max` thresholds for `sbits` (`10..=14`).
/// @domain freqs: 0..=16384, sbits: 10..=14
#[inline(always)]
fn enc_xmax_4_core(freqs: &[u16; 4], sbits: u32, out: &mut [u32; 4]) {
    let unit = (32_768u32 >> (sbits & 15)) << 16;
    for k in 0..4usize {
        out[k] = unit.wrapping_mul(freqs[k] as u32);
    }
}

/// Pack 4 `u32` rANS lane states into 16 little-endian bytes.
/// @domain vals: 0..=4294967295
#[inline(always)]
fn pack_u32_le4_core(vals: &[u32; 4], out: &mut [u8; 16]) {
    for k in 0..4usize {
        let v = vals[k];
        out[k * 4] = (v & 0xFF) as u8;
        out[k * 4 + 1] = ((v >> 8) & 0xFF) as u8;
        out[k * 4 + 2] = ((v >> 16) & 0xFF) as u8;
        out[k * 4 + 3] = (v >> 24) as u8;
    }
}

/// Add `base_add + (k < extra_left)` across 4 normalized frequency lanes.
/// @domain cur: 0..=65535, base_add: 0..=16384, extra_left: 0..=4
#[inline(always)]
fn add_rem_delta4_core(cur: &[u32; 4], base_add: u32, extra_left: u32, out: &mut [u32; 4]) {
    for k in 0..4usize {
        let bonus = if (k as u32) < extra_left { 1u32 } else { 0u32 };
        out[k] = cur[k].wrapping_add(base_add).wrapping_add(bonus);
    }
}

/// Flag non-zero entries across 4 `u64` histogram counts.
#[inline(always)]
fn flag_nz_u64_4_core(chunk: &[u64; 4], flags: &mut [u8; 4]) {
    for k in 0..4usize {
        flags[k] = if chunk[k] != 0 { 1 } else { 0 };
    }
}

/// Accumulate `[sum, present, last_sym]` across 4 frequency entries.
/// @domain chunk: 0..=16384, base: 0..=252, acc: 0..=4194304
#[inline(always)]
fn validate_freqs_4_core(chunk: &[u16; 4], base: u32, acc: &mut [u32; 3]) {
    let (mut sum, mut present, mut last) = (acc[0], acc[1], acc[2]);
    for k in 0..4usize {
        let f = chunk[k] as u32;
        if f > 0 {
            sum = sum.wrapping_add(f);
            present = present.wrapping_add(1);
            last = base.wrapping_add(k as u32);
        }
    }
    acc[0] = sum;
    acc[1] = present;
    acc[2] = last;
}

/// 8-lane exact 128-bit sum (`acc = [lo, hi]`) of `u64` histogram counts.
#[inline(always)]
fn sum_u64_8_core(chunk: &[u64; 8], acc: &mut [u64; 2]) {
    let (mut lo, mut hi) = (acc[0], acc[1]);
    for k in 0..8usize {
        let nlo = lo.wrapping_add(chunk[k]);
        if nlo < lo { hi = hi.wrapping_add(1); }
        lo = nlo;
    }
    acc[0] = lo;
    acc[1] = hi;
}

/// 4-lane division-free reciprocal quotient estimate (`chunk < 2^30`, `recip <= 2^30`, `sh: 16..=46`).
/// @domain chunk: 0..=1073741823, recip: 0..=1073741824, sh: 16..=46
#[inline(always)]
fn norm_mul_shr4_core(chunk: &[u64; 4], recip: u64, sh: u32, q_out: &mut [u32; 4]) {
    let s = sh & 63;
    for k in 0..4usize {
        q_out[k] = (chunk[k].wrapping_mul(recip) >> s) as u32;
    }
}

/// 8-lane argmax frequency finder (`best = [best_sym, best_freq]`).
/// @domain chunk: 0..=65536, base: 0..=248, best: 0..=65536
#[inline(always)]
fn argmax_u32_8_core(chunk: &[u32; 8], base: u32, best: &mut [u32; 2]) {
    let (mut bs, mut bf) = (best[0], best[1]);
    for k in 0..8usize {
        let f = chunk[k];
        if f > bf {
            bf = f;
            bs = base + (k as u32);
        }
    }
    best[0] = bs;
    best[1] = bf;
}

/// Narrow 8 `u32` frequencies (`<= 16384`) to `u16`.
/// @domain src: 0..=65535
#[inline(always)]
fn narrow_u32_to_u16_8_core(src: &[u32; 8], dst: &mut [u16; 8]) {
    for k in 0..8usize { dst[k] = src[k] as u16; }
}

/// Pack 8 consecutive LUT words for `(sym, freq, off0..off0+8)` (`is14 == 0` -> 12-bit, `1` -> 14-bit).
/// @domain sym: 0..=255, freq: 1..=16384, off0: 0..=16376, is14: 0..=1
#[inline(always)]
fn pack_lut_run8_core(sym: u64, freq: u64, off0: u64, is14: u32, out: &mut [u64; 8]) {
    let f_bits = if is14 != 0 { (freq - 1) << 22 } else { (freq - 1) << 20 };
    let base = sym | f_bits;
    for k in 0..8usize {
        out[k] = base | ((off0 + (k as u64)) << 8);
    }
}

/// Compute 8 sequential order-1 context buckets for `chunk[0..8]` starting from `prev0`.
/// @domain chunk: 0..=255, prev0: 0..=255, low15: 0..=1
#[inline(always)]
fn order1_ctx_buckets8_core(chunk: &[u8; 8], prev0: u8, low15: u32, ctx_out: &mut [u8; 8]) {
    let mut prev = prev0;
    for k in 0..8usize {
        ctx_out[k] = if low15 != 0 {
            if prev < 15 { prev } else { 15 }
        } else {
            prev >> 4
        };
        prev = chunk[k];
    }
}

/// Map 8 parallel lane `prev[0..8]` bytes to order-1 context buckets (`0..=15`).
/// @domain prev: 0..=255, low15: 0..=1
#[inline(always)]
fn map_ctx_buckets8_core(prev: &[u8; 8], low15: u32, ctx_out: &mut [u8; 8]) {
    for k in 0..8usize {
        let p = prev[k];
        ctx_out[k] = if low15 != 0 {
            if p < 15 { p } else { 15 }
        } else {
            p >> 4
        };
    }
}

/// Pack 64 symbol frequencies into an 8-byte presence bitmap (`bit = freq > 0`).
#[inline]
fn pack_presence_bitmap8(freqs: &[u16; 64], bitmap: &mut [u8; 8]) {
    for b in 0..8 {
        let base = b * 8;
        let m0 = if freqs[base] > 0 { 1u8 } else { 0u8 };
        let m1 = if freqs[base + 1] > 0 { 2u8 } else { 0u8 };
        let m2 = if freqs[base + 2] > 0 { 4u8 } else { 0u8 };
        let m3 = if freqs[base + 3] > 0 { 8u8 } else { 0u8 };
        let m4 = if freqs[base + 4] > 0 { 16u8 } else { 0u8 };
        let m5 = if freqs[base + 5] > 0 { 32u8 } else { 0u8 };
        let m6 = if freqs[base + 6] > 0 { 64u8 } else { 0u8 };
        let m7 = if freqs[base + 7] > 0 { 128u8 } else { 0u8 };
        bitmap[b] = m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7;
    }
}

fn norm_counts_u128_slow(
    counts: &[u64; 256], total_count: u128, t128: u128,
    freqs: &mut [u32; 256], rems: &mut [(u128, usize); 256],
) -> (usize, u32) {
    let top_bit = 127u32 - total_count.leading_zeros();
    let sr = top_bit.saturating_sub(30);
    let d_hi = (total_count >> sr).max(1);
    let recip = (1u128 << 62) / d_hi;
    let (mut rem_len, mut sum) = (0usize, 0u32);
    for blk in 0..64usize {
        let b = blk * 4;
        let ch = [counts[b], counts[b + 1], counts[b + 2], counts[b + 3]];
        let mut nz = [0u8; 4];
        flag_nz_u64_4_core(&ch, &mut nz);
        let mut step = |k: usize| {
            if nz[k] != 0 {
                let sym = b + k;
                let numer = u128::from(ch[k]) * t128;
                let mut q = (((numer >> sr) * recip) >> 62) as u32;
                if u128::from(q) * total_count > numer { q -= 1; }
                if u128::from(q + 1) * total_count <= numer { q += 1; }
                if q == 0 {
                    freqs[sym] = 1;
                    sum += 1;
                } else {
                    freqs[sym] = q;
                    sum += q;
                    rems[rem_len] = (numer - u128::from(q) * total_count, sym);
                    rem_len += 1;
                }
            }
        };
        step(0); step(1); step(2); step(3);
    }
    (rem_len, sum)
}

fn find_max_freq_sym(freqs: &[u32; 256]) -> (usize, u32) {
    let mut best = [0u32, 1u32];
    for blk in 0..32usize {
        let mut ch = [0u32; 8];
        ch.copy_from_slice(&freqs[blk * 8..(blk + 1) * 8]);
        argmax_u32_8_core(&ch, (blk * 8) as u32, &mut best);
    }
    (best[0] as usize, best[1])
}

fn normalize_counts(counts: &[u64; 256], scale: ScaleBits) -> Result<[u16; 256]> {
    let mut tot = [0u64; 2];
    for blk in 0..32usize {
        let mut ch = [0u64; 8];
        ch.copy_from_slice(&counts[blk * 8..(blk + 1) * 8]);
        sum_u64_8_core(&ch, &mut tot);
    }
    let total_count = u128::from(tot[0]) | (u128::from(tot[1]) << 64);
    if total_count == 0 { return Err(Error::CorruptProbabilityTable); }
    let (target, t128) = (scale.total(), u128::from(scale.total()));
    let (mut freqs, mut rems) = ([0u32; 256], [(0u128, 0usize); 256]);
    let (rem_len, sum) = if total_count < (1u128 << 30) {
        let (tot64, tgt64, mut rl, mut sm) = (total_count as u64, u64::from(target), 0usize, 0u32);
        let sh = 16u32 + (63u32 - tot64.leading_zeros());
        let recip = ((u128::from(target) << sh) / u128::from(tot64)) as u64;
        for blk in 0..64usize {
            let base = blk * 4;
            let ch = [counts[base], counts[base + 1], counts[base + 2], counts[base + 3]];
            let mut q4 = [0u32; 4];
            norm_mul_shr4_core(&ch, recip, sh, &mut q4);
            let mut apply = |k: usize| {
                if ch[k] > 0 {
                    let sym = base + k;
                    let numer = ch[k] * tgt64;
                    let mut q = q4[k];
                    let mut r = numer - u64::from(q) * tot64;
                    if r >= tot64 {
                        q += 1;
                        r -= tot64;
                    }
                    if q == 0 {
                        freqs[sym] = 1;
                        sm += 1;
                    } else {
                        freqs[sym] = q;
                        sm += q;
                        rems[rl] = (u128::from(r), sym);
                        rl += 1;
                    }
                }
            };
            apply(0); apply(1); apply(2); apply(3);
        }
        (rl, sm)
    } else {
        norm_counts_u128_slow(counts, total_count, t128, &mut freqs, &mut rems)
    };
    if sum < target {
        rems[..rem_len].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let rem = (target - sum) as usize;
        if rem_len == 0 {
            if let Some((sym, _)) = counts.iter().enumerate().find(|(_, &c)| c > 0) {
                freqs[sym] += rem as u32;
            }
        } else {
            let (base_add, extra) = ((rem / rem_len) as u32, rem % rem_len);
            let mut idx = 0usize;
            while idx < rem_len {
                let n = (rem_len - idx).min(4);
                let mut cur = [0u32; 4];
                let mut sy = [0usize; 4];
                let mut load = |k: usize| {
                    if k < n {
                        let s = rems[idx + k].1;
                        sy[k] = s;
                        cur[k] = freqs[s];
                    }
                };
                load(0); load(1); load(2); load(3);
                let ex_left = extra.saturating_sub(idx).min(4) as u32;
                let mut nxt = [0u32; 4];
                add_rem_delta4_core(&cur, base_add, ex_left, &mut nxt);
                let mut store = |k: usize| { if k < n { freqs[sy[k]] = nxt[k]; } };
                store(0); store(1); store(2); store(3);
                idx += n;
            }
        }
    } else if sum > target {
        for _ in 0..(sum - target) {
            let (best_s, best_f) = find_max_freq_sym(&freqs);
            if best_f <= 1 { return Err(Error::CorruptProbabilityTable); }
            freqs[best_s] -= 1;
        }
    }
    let mut out = [0u16; 256];
    for blk in 0..32usize {
        let mut s8 = [0u32; 8];
        s8.copy_from_slice(&freqs[blk * 8..(blk + 1) * 8]);
        let mut d8 = [0u16; 8];
        narrow_u32_to_u16_8_core(&s8, &mut d8);
        out[blk * 8..(blk + 1) * 8].copy_from_slice(&d8);
    }
    Ok(out)
}

fn fill_lut_run<W: Copy, const N: usize>(
    dst: &mut [W; N], sym: usize, start: usize, f: usize,
    is14: u32, from_u64: impl Fn(u64) -> W,
) {
    let (mask, mut off) = (N - 1, 0usize);
    while off + 8 <= f {
        let mut w8 = [0u64; 8];
        pack_lut_run8_core(sym as u64, f as u64, off as u64, is14, &mut w8);
        let base = start + off;
        dst[base & mask] = from_u64(w8[0]);
        dst[(base + 1) & mask] = from_u64(w8[1]);
        dst[(base + 2) & mask] = from_u64(w8[2]);
        dst[(base + 3) & mask] = from_u64(w8[3]);
        dst[(base + 4) & mask] = from_u64(w8[4]);
        dst[(base + 5) & mask] = from_u64(w8[5]);
        dst[(base + 6) & mask] = from_u64(w8[6]);
        dst[(base + 7) & mask] = from_u64(w8[7]);
        off += 8;
    }
    let rem = f - off;
    if rem > 0 {
        let mut w8 = [0u64; 8];
        pack_lut_run8_core(sym as u64, f as u64, off as u64, is14, &mut w8);
        let base = start + off;
        let mut put = |k: usize| { if k < rem { dst[(base + k) & mask] = from_u64(w8[k]); } };
        put(0); put(1); put(2); put(3); put(4); put(5); put(6); put(7);
    }
}

fn fill_lut_into<W: Copy, const N: usize>(
    freqs: &[u16; 256], enc: &[EncSym; 256], dst: &mut [W; N],
    is14: u32, from_u64: impl Fn(u64) -> W,
) {
    for blk in 0..64usize {
        let b = blk * 4;
        let ch = [freqs[b], freqs[b + 1], freqs[b + 2], freqs[b + 3]];
        let mut acc = [0u32; 3];
        validate_freqs_4_core(&ch, b as u32, &mut acc);
        if acc[1] > 0 {
            let mut run = |k: usize| {
                let f = usize::from(ch[k]);
                if f > 0 { fill_lut_run(dst, b + k, enc[b + k].cum as usize, f, is14, &from_u64); }
            };
            run(0); run(1); run(2); run(3);
        }
    }
}

fn alloc_lut_box<W: Copy + Default, const N: usize>(
    freqs: &[u16; 256], enc: &[EncSym; 256], is14: u32,
    from_u64: impl Fn(u64) -> W,
) -> Option<Box<[W; N]>> {
    let mut v = Vec::new();
    if v.capacity() < N { v.reserve(N); }
    v.resize(N, W::default());
    let mut boxed: Box<[W; N]> = v.into_boxed_slice().try_into().ok()?;
    fill_lut_into(freqs, enc, &mut boxed, is14, from_u64);
    Some(boxed)
}

fn build_decode_lut(freqs: &[u16; 256], enc: &[EncSym; 256], scale: ScaleBits) -> Option<DecodeLut> {
    match scale {
        ScaleBits::Bits12 => alloc_lut_box(freqs, enc, 0, |w| w as u32).map(DecodeLut::Lut12),
        ScaleBits::Bits14 => alloc_lut_box(freqs, enc, 1, |w| w).map(DecodeLut::Lut14),
    }
}

/// Perform one branchless division-free rANS encode step into the shared staging buffer.
#[inline(always)]
pub(crate) fn rans_enc_step_scalar(
    state: u32, enc: &EncSym, scale_bits: u32, stage: &mut [u16; MAX_STAGE_WORDS], lp: &mut usize,
) -> u32 {
    if enc.freq == 0 || scale_bits == 0 || scale_bits > 16 || enc.rcp_shift >= 64 { return state; }
    stage[*lp & (MAX_STAGE_WORDS - 1)] = (state & 0xFFFF) as u16;
    let mut out = [0u32; 2];
    rans_enc_step_core(
        &[state, enc.x_max, enc.freq, enc.cum],
        &[enc.rcp, u64::from(enc.rcp_shift), u64::from(scale_bits)],
        &mut out,
    );
    *lp = lp.wrapping_add(out[1] as usize);
    out[0]
}

/// Emit terminal lane states, shared `u16` word count, and reversed `u16` bitstream.
pub(crate) fn finish_shared_stream<const LANES: usize>(
    out: &mut Vec<u8>, states: &[u32; LANES], words: &[u16],
) -> Result<()> {
    let mut si = 0usize;
    while si < LANES {
        let n = (LANES - si).min(4);
        let mut blk = [0u32; 4];
        blk[..n].copy_from_slice(&states[si..si + n]);
        let mut sb = [0u8; 16];
        pack_u32_le4_core(&blk, &mut sb);
        out.extend_from_slice(&sb[..n * 4]);
        si += n;
    }
    write_varint_u32(out, u32::try_from(words.len()).map_err(|_| Error::InvalidParameter)?);
    let need = out.len().saturating_add(words.len().saturating_mul(2));
    if out.capacity() < need { out.reserve(need - out.len()); }
    let mut rem = words.len();
    while rem >= 4 {
        let base = rem - 4;
        let ch = [words[base], words[base + 1], words[base + 2], words[base + 3]];
        let mut buf = [0u8; 8];
        rev_pack_u16_le4_core(&ch, &mut buf);
        out.extend_from_slice(&buf);
        rem = base;
    }
    if rem > 0 {
        let mut ch = [0u16; 4];
        ch[..rem].copy_from_slice(&words[..rem]);
        let mut buf = [0u8; 8];
        rev_pack_u16_le4_core(&ch, &mut buf);
        out.extend_from_slice(&buf[(4 - rem) * 2..]);
    }
    Ok(())
}

/// Parse lane states and the single shared contiguous byte stream from `reader`.
pub(crate) fn parse_shared_stream<'a, const LANES: usize>(
    reader: &mut Reader<'a>,
) -> Result<([u32; LANES], &'a [u8])> {
    let mut states = [0u32; LANES];
    let mut i = 0usize;
    while i < LANES {
        let n = (LANES - i).min(4);
        let mut blk = [RANS_L; 4];
        let mut rd = |k: usize| -> Result<()> {
            if k < n {
                let v = reader.read_u32_le()?;
                blk[k] = v;
                states[i + k] = v;
            }
            Ok(())
        };
        rd(0)?; rd(1)?; rd(2)?; rd(3)?;
        if check_rans_states4_core(&blk) == 0 { return Err(Error::CorruptState); }
        i += n;
    }
    let nbytes = (reader.read_varint_u32()? as usize).checked_mul(2).ok_or(Error::TruncatedStream)?;
    let stream = reader.read_bytes(nbytes)?;
    reader.finish()?;
    Ok((states, stream))
}

/// Verify that all `LANES` states returned to `RANS_L` and every shared stream byte was consumed.
#[inline]
pub(crate) fn verify_terminal_shared<const LANES: usize>(
    states: &[u32; LANES], stream_len: usize, pos: usize,
) -> Result<()> {
    if pos != stream_len || states.iter().any(|&s| s != RANS_L) { Err(Error::CorruptState) } else { Ok(()) }
}

#[inline(always)]
fn pack_enc_quad_meta(e: [&EncSym; 4]) -> ([u32; 16], [u64; 4]) {
    (
        [
            e[0].x_max, e[0].freq, e[0].cum, e[0].rcp_shift,
            e[1].x_max, e[1].freq, e[1].cum, e[1].rcp_shift,
            e[2].x_max, e[2].freq, e[2].cum, e[2].rcp_shift,
            e[3].x_max, e[3].freq, e[3].cum, e[3].rcp_shift,
        ],
        [e[0].rcp, e[1].rcp, e[2].rcp, e[3].rcp],
    )
}

#[inline(always)]
fn flush_quad_emit(ew: &[u16; 5], stage: &mut [u16; MAX_STAGE_WORDS], lp: &mut usize) {
    let m = ew[4];
    stage[*lp & (MAX_STAGE_WORDS - 1)] = ew[0]; *lp = lp.wrapping_add(usize::from((m & 1) != 0));
    stage[*lp & (MAX_STAGE_WORDS - 1)] = ew[1]; *lp = lp.wrapping_add(usize::from((m & 2) != 0));
    stage[*lp & (MAX_STAGE_WORDS - 1)] = ew[2]; *lp = lp.wrapping_add(usize::from((m & 4) != 0));
    stage[*lp & (MAX_STAGE_WORDS - 1)] = ew[3]; *lp = lp.wrapping_add(usize::from((m & 8) != 0));
}

fn encode_lanes_group_generic<'a, const LANES: usize, F: FnMut(usize) -> &'a EncSym>(
    base: usize, scale_bits: u32, states: &mut [u32; LANES],
    stage: &mut [u16; MAX_STAGE_WORDS], lp: &mut usize, sym_enc: &mut F,
) -> Result<()> {
    for k in (0..LANES).rev() {
        let enc = sym_enc(base + k);
        if enc.freq == 0 { return Err(Error::InvalidParameter); }
        states[k] = rans_enc_step_scalar(states[k], enc, scale_bits, stage, lp);
    }
    Ok(())
}

fn encode_lanes_batch<'a, const LANES: usize, F: FnMut(usize) -> &'a EncSym>(
    g_start: usize, g_end: usize, scale_bits: u32, states: &mut [u32; LANES],
    stage: &mut [u16; MAX_STAGE_WORDS], sym_enc: &mut F,
) -> Result<usize> {
    let fast = (LANES == 4 || LANES == 8)
        && (scale_bits == 10 || scale_bits == 12 || scale_bits == 14);
    let mut lp = 0usize;
    for g in (g_start..g_end).rev() {
        let base = g * LANES;
        if !fast {
            encode_lanes_group_generic::<LANES, _>(base, scale_bits, states, stage, &mut lp, sym_enc)?;
            continue;
        }
        if LANES == 8 {
            let eh = [sym_enc(base + 7), sym_enc(base + 6), sym_enc(base + 5), sym_enc(base + 4)];
            if eh[0].freq == 0 || eh[1].freq == 0 || eh[2].freq == 0 || eh[3].freq == 0 {
                return Err(Error::InvalidParameter);
            }
            let (meta, rcp) = pack_enc_quad_meta(eh);
            let (mut ns, mut ew) = ([0u32; 4], [0u16; 5]);
            rans_enc_4lanes_core(
                &[states[7], states[6], states[5], states[4]], &meta, &rcp, scale_bits, &mut ns, &mut ew,
            );
            (states[7], states[6], states[5], states[4]) = (ns[0], ns[1], ns[2], ns[3]);
            flush_quad_emit(&ew, stage, &mut lp);
        }
        let el = [sym_enc(base + 3), sym_enc(base + 2), sym_enc(base + 1), sym_enc(base)];
        if el[0].freq == 0 || el[1].freq == 0 || el[2].freq == 0 || el[3].freq == 0 {
            return Err(Error::InvalidParameter);
        }
        let (meta, rcp) = pack_enc_quad_meta(el);
        let (mut ns, mut ew) = ([0u32; 4], [0u16; 5]);
        rans_enc_4lanes_core(
            &[states[3], states[2], states[1], states[0]], &meta, &rcp, scale_bits, &mut ns, &mut ew,
        );
        (states[3], states[2], states[1], states[0]) = (ns[0], ns[1], ns[2], ns[3]);
        flush_quad_emit(&ew, stage, &mut lp);
    }
    Ok(lp)
}

/// Zero-alloc core `LANES`-way LIFO rANS encoder reusing caller `words` and `out`.
pub(crate) fn encode_lanes_by_into<'a, const LANES: usize, F: FnMut(usize) -> &'a EncSym>(
    out: &mut Vec<u8>, words: &mut Vec<u16>, len: usize, scale_bits: u32, mut sym_enc: F,
) -> Result<()> {
    words.clear();
    let need_w = len / 2 + 64;
    if words.capacity() < need_w { words.reserve(need_w - words.len()); }
    let (mut states, mut stage) = ([RANS_L; LANES], [0u16; MAX_STAGE_WORDS]);
    let (full_groups, rem) = (len / LANES, len % LANES);
    if rem > 0 {
        let (base, mut lp) = (full_groups * LANES, 0usize);
        for k in (0..rem).rev() {
            let enc = sym_enc(base + k);
            if enc.freq == 0 { return Err(Error::InvalidParameter); }
            states[k] = rans_enc_step_scalar(states[k], enc, scale_bits, &mut stage, &mut lp);
        }
        words.extend_from_slice(&stage[..lp]);
    }
    let mut g_end = full_groups;
    while g_end > 0 {
        let g_start = g_end.saturating_sub(BATCH_STEPS);
        let lp = encode_lanes_batch::<LANES, _>(
            g_start, g_end, scale_bits, &mut states, &mut stage, &mut sym_enc,
        )?;
        words.extend_from_slice(&stage[..lp]);
        g_end = g_start;
    }
    finish_shared_stream(out, &states, words)
}

/// Core `LANES`-way LIFO rANS encoder parameterized by per-position encoder lookup `sym_enc`.
pub(crate) fn encode_lanes_by<'a, const LANES: usize, F: FnMut(usize) -> &'a EncSym>(
    out: &mut Vec<u8>, len: usize, scale_bits: u32, sym_enc: F,
) -> Result<()> {
    let mut words = Vec::new();
    encode_lanes_by_into::<LANES, _>(out, &mut words, len, scale_bits, sym_enc)
}

/// Zero-alloc `LANES`-way static-model rANS encoder reusing caller `words` and `out`.
pub(crate) fn encode_lanes_into<const LANES: usize>(
    data: &[u8], model: &RansModel, words: &mut Vec<u16>, out: &mut Vec<u8>,
) -> Result<()> {
    if model.single_symbol().is_some() {
        finish_shared_stream(out, &[RANS_L; LANES], &[])
    } else {
        encode_lanes_by_into::<LANES, _>(out, words, data.len(), model.scale.bits(), |i| {
            &model.enc[usize::from(data[i]) & 255]
        })
    }
}

/// Zero-alloc `LANES`-way 12-bit static-model rANS decoder reusing caller `lut12` and `out`.
pub(crate) fn decode_lanes_into<const LANES: usize>(
    reader: &mut Reader<'_>, model: &RansModel, lut12: &mut [u32; 4096],
    len: usize, out: &mut Vec<u8>,
) -> Result<()> {
    if model.scale != ScaleBits::Bits12 { return Err(Error::UnsupportedFormat); }
    let (states, stream) = parse_shared_stream::<LANES>(reader)?;
    out.clear();
    if out.capacity() < len { out.reserve(len - out.len()); }
    if let Some(only_sym) = model.single_symbol() {
        verify_terminal_shared(&states, stream.len(), 0)?;
        out.resize(len, only_sym);
        return Ok(());
    }
    model.fill_lut_12(lut12);
    out.resize(len, 0u8);
    decode_lanes_by::<LANES, u32, 4096, 12, _>(|_| &*lut12, states, stream, out)
}

/// Read 4 consecutive little-endian `u16` words from the wrapped batch window at `lp`.
/// @domain lp: 0..=1024
#[inline(always)]
fn win_words4(win: &[u8; MAX_WIN_BYTES], lp: usize) -> [u16; 4] {
    let m = MAX_WIN_BYTES - 2;
    let o0 = lp & m;
    let o1 = lp.wrapping_add(2) & m;
    let o2 = lp.wrapping_add(4) & m;
    let o3 = lp.wrapping_add(6) & m;
    [
        u16::from_le_bytes([win[o0], win[o0 + 1]]),
        u16::from_le_bytes([win[o1], win[o1 + 1]]),
        u16::from_le_bytes([win[o2], win[o2 + 1]]),
        u16::from_le_bytes([win[o3], win[o3 + 1]]),
    ]
}

fn decode_step_generic<'a, const LANES: usize, W, const N: usize, const BITS: u32, F>(
    lut_at: &mut F, base: usize, states: &mut [u32; LANES],
    win: &[u8; MAX_WIN_BYTES], lp: &mut usize, out: &mut [u8],
) where
    W: LutWord + 'a,
    F: FnMut(usize) -> &'a [W; N],
{
    let (mask, mut k) = ((1u32 << BITS) - 1, 0usize);
    while k < LANES {
        let n = (LANES - k).min(4);
        let (mut st, mut ent, mut sy) = ([RANS_L; 4], [0u64; 4], [0u8; 4]);
        let mut load = |i: usize| {
            if i < n {
                st[i] = states[k + i];
                ent[i] = lut_at(base + k + i)[(st[i] & mask) as usize].as_u64();
            }
        };
        load(0); load(1); load(2); load(3);
        rans_unpack_4lanes_core(&ent, BITS, &mut st, &mut sy);
        let mut store = |i: usize| {
            if i < n {
                out[base + k + i] = sy[i];
                let off = *lp & (MAX_WIN_BYTES - 2);
                let w = u16::from_le_bytes([win[off], win[off + 1]]);
                let (updated, adv) = rans_refill_branchless(st[i], w);
                states[k + i] = updated;
                *lp += adv;
            }
        };
        store(0); store(1); store(2); store(3);
        k += n;
    }
}

fn decode_batch_win<'a, const LANES: usize, W, const N: usize, const BITS: u32, F>(
    lut_at: &mut F, g: usize, states: &mut [u32; LANES],
    win: &[u8; MAX_WIN_BYTES], out: &mut [u8],
) -> usize
where
    W: LutWord + 'a,
    F: FnMut(usize) -> &'a [W; N],
{
    let mask = (1u32 << BITS) - 1;
    let fast = (LANES == 4 || LANES == 8) && (BITS == 10 || BITS == 12 || BITS == 14);
    let mut lp = 0usize;
    for step in 0..BATCH_STEPS {
        let base = (g + step) * LANES;
        if fast {
            let mut st0 = [states[0], states[1], states[2], states[3]];
            let e0 = [
                lut_at(base)[(st0[0] & mask) as usize].as_u64(),
                lut_at(base + 1)[(st0[1] & mask) as usize].as_u64(),
                lut_at(base + 2)[(st0[2] & mask) as usize].as_u64(),
                lut_at(base + 3)[(st0[3] & mask) as usize].as_u64(),
            ];
            let (mut ns, mut sy, mut adv) = ([0u32; 4], [0u8; 4], [0u32; 1]);
            rans_unpack_4lanes_core(&e0, BITS, &mut st0, &mut sy);
            rans_refill_4lanes_core(&st0, &win_words4(win, lp), &mut ns, &mut adv);
            lp += adv[0] as usize;
            (states[0], states[1], states[2], states[3]) = (ns[0], ns[1], ns[2], ns[3]);
            out[base..base + 4].copy_from_slice(&sy);
            if LANES == 8 {
                let mut st1 = [states[4], states[5], states[6], states[7]];
                let e1 = [
                    lut_at(base + 4)[(st1[0] & mask) as usize].as_u64(),
                    lut_at(base + 5)[(st1[1] & mask) as usize].as_u64(),
                    lut_at(base + 6)[(st1[2] & mask) as usize].as_u64(),
                    lut_at(base + 7)[(st1[3] & mask) as usize].as_u64(),
                ];
                rans_unpack_4lanes_core(&e1, BITS, &mut st1, &mut sy);
                rans_refill_4lanes_core(&st1, &win_words4(win, lp), &mut ns, &mut adv);
                lp += adv[0] as usize;
                (states[4], states[5], states[6], states[7]) = (ns[0], ns[1], ns[2], ns[3]);
                out[base + 4..base + 8].copy_from_slice(&sy);
            }
        } else {
            decode_step_generic::<LANES, W, N, BITS, _>(lut_at, base, states, win, &mut lp, out);
        }
    }
    lp
}

fn decode_tail_group<'a, const LANES: usize, W, const N: usize, const BITS: u32, F>(
    lut_at: &mut F, base: usize, count: usize, states: &mut [u32; LANES],
    stream: &[u8], pos: &mut usize, out: &mut [u8],
) -> Result<()>
where
    W: LutWord + 'a,
    F: FnMut(usize) -> &'a [W; N],
{
    let (mask, mut k) = ((1u32 << BITS) - 1, 0usize);
    while k < count {
        let n = (count - k).min(4);
        let (mut st, mut ent, mut sy) = ([RANS_L; 4], [0u64; 4], [0u8; 4]);
        let mut load = |i: usize| {
            if i < n {
                st[i] = states[k + i];
                ent[i] = lut_at(base + k + i)[(st[i] & mask) as usize].as_u64();
            }
        };
        load(0); load(1); load(2); load(3);
        rans_unpack_4lanes_core(&ent, BITS, &mut st, &mut sy);
        let mut store = |i: usize| -> Result<()> {
            if i < n {
                states[k + i] = refill_checked_u16(st[i], stream, pos)?;
                out[base + k + i] = sy[i];
            }
            Ok(())
        };
        store(0)?; store(1)?; store(2)?; store(3)?;
        k += n;
    }
    Ok(())
}

/// Monomorphized branchless `LANES`-way rANS decoder over one shared stream with per-index LUT.
#[inline(never)]
pub(crate) fn decode_lanes_by<'a, const LANES: usize, W, const N: usize, const BITS: u32, F>(
    mut lut_at: F, mut states: [u32; LANES], stream: &[u8], out: &mut [u8],
) -> Result<()>
where
    W: LutWord + 'a,
    F: FnMut(usize) -> &'a [W; N],
{
    let (mut pos, full_groups, mut g) = (0usize, out.len() / LANES, 0usize);
    while g + BATCH_STEPS <= full_groups && stream.len() - pos >= MAX_WIN_BYTES {
        let Some(win) = stream.get(pos..pos + MAX_WIN_BYTES)
            .and_then(|s| <&[u8; MAX_WIN_BYTES]>::try_from(s).ok())
        else { break; };
        pos += decode_batch_win::<LANES, W, N, BITS, _>(&mut lut_at, g, &mut states, win, out);
        g += BATCH_STEPS;
    }
    let mut base = g * LANES;
    while base < out.len() {
        let cnt = (out.len() - base).min(LANES);
        decode_tail_group::<LANES, W, N, BITS, _>(
            &mut lut_at, base, cnt, &mut states, stream, &mut pos, out,
        )?;
        base += LANES;
    }
    verify_terminal_shared(&states, stream.len(), pos)
}

pub(crate) fn encode_framed_lanes_into<const LANES: usize>(
    data: &[u8], scale: ScaleBits, external: Option<&RansModel>,
    words: &mut Vec<u16>, out: &mut Vec<u8>,
) -> Result<()> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    let meta = [(LANES as u8) | if external.is_some() { FLAG_EXTERNAL_MODEL } else { 0 }, scale as u8];
    out.clear();
    let need = data.len() / 2 + if external.is_some() { 64 } else { 256 };
    if out.capacity() < need { out.reserve(need - out.len()); }
    write_framed_header(out, &MAGIC_RANS, &meta, orig_len, data);
    if data.is_empty() { return Ok(()); }
    let owned;
    let model = match external {
        Some(ext) => ext,
        None => { owned = RansModel::from_bytes(data, scale)?; owned.write_bitmap(out); &owned }
    };
    encode_lanes_into::<LANES>(data, model, words, out)
}

fn encode_framed_lanes<const LANES: usize>(
    data: &[u8], scale: ScaleBits, external: Option<&RansModel>,
) -> Result<Vec<u8>> {
    let (mut out, mut words) = (Vec::new(), Vec::new());
    encode_framed_lanes_into::<LANES>(data, scale, external, &mut words, &mut out)?;
    Ok(out)
}

fn decode_lanes_with_model<const LANES: usize>(
    reader: &mut Reader<'_>, meta: [u8; 2], model: &RansModel, orig_len: u32,
    expected_crc: u32, out: &mut Vec<u8>,
) -> Result<()> {
    let (states, stream) = parse_shared_stream::<LANES>(reader)?;
    out.clear();
    let need = orig_len as usize;
    if out.capacity() < need { out.reserve(need - out.len()); }
    if let Some(only_sym) = model.single_symbol {
        verify_terminal_shared(&states, stream.len(), 0)?;
        out.resize(need, only_sym);
    } else {
        out.resize(need, 0u8);
        if let Some(t) = model.lut_12() {
            decode_lanes_by::<LANES, u32, 4096, 12, _>(|_| t, states, stream, out)?;
        } else if let Some(t) = model.lut_14() {
            decode_lanes_by::<LANES, u64, 16384, 14, _>(|_| t, states, stream, out)?;
        } else if model.scale == ScaleBits::Bits12 {
            let mut lut12 = [0u32; 4096];
            model.fill_lut_12(&mut lut12);
            decode_lanes_by::<LANES, u32, 4096, 12, _>(|_| &lut12, states, stream, out)?;
        } else {
            let built = build_decode_lut(&model.freqs, &model.enc, model.scale);
            let Some(DecodeLut::Lut14(arr)) = &built else { return Err(Error::UnsupportedFormat); };
            decode_lanes_by::<LANES, u64, 16384, 14, _>(|_| arr, states, stream, out)?;
        }
    }
    if framed_header_crc(&MAGIC_RANS, &meta, orig_len, out) != expected_crc {
        out.clear();
        return Err(Error::ChecksumMismatch);
    }
    Ok(())
}

/// Encode `data` using 8-way interleaved rANS and a pre-agreed external [`RansModel`].
pub fn encode_8way_with_model(data: &[u8], model: &RansModel) -> Result<Vec<u8>> {
    encode_framed_lanes::<8>(data, model.scale, Some(model))
}
/// Encode `data` using 8-way interleaved SIMD-friendly rANS with 12-bit scale.
pub fn encode_8way(data: &[u8]) -> Result<Vec<u8>> { encode_framed_lanes::<8>(data, ScaleBits::Bits12, None) }
/// Encode `data` using 8-way interleaved rANS with caller-selected probability scale.
pub fn encode_8way_with_scale(data: &[u8], scale: ScaleBits) -> Result<Vec<u8>> {
    encode_framed_lanes::<8>(data, scale, None)
}
/// Encode `data` using 4-way interleaved SIMD-friendly rANS with 12-bit scale.
pub fn encode_4way(data: &[u8]) -> Result<Vec<u8>> { encode_framed_lanes::<4>(data, ScaleBits::Bits12, None) }
/// Encode `data` using 4-way interleaved rANS with caller-selected probability scale.
pub fn encode_4way_with_scale(data: &[u8], scale: ScaleBits) -> Result<Vec<u8>> {
    encode_framed_lanes::<4>(data, scale, None)
}
/// Decode an 8-way (or 4-way / order-1) `BRN1` stream into a new `Vec<u8>`.
pub fn decode_8way(input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    decode_with_limit_into(input, DEFAULT_MAX_DECODE_BYTES, &mut out)?;
    Ok(out)
}
/// Decode a 4-way (or any valid `BRN1`) stream into a new `Vec<u8>`.
pub fn decode_4way(input: &[u8]) -> Result<Vec<u8>> { decode_8way(input) }

fn decode_brn1_inner(
    input: &[u8], external: Option<&RansModel>, max_out: usize, out: &mut Vec<u8>,
) -> Result<()> {
    let mut reader = Reader::new(input);
    expect_magic(&mut reader, &MAGIC_RANS)?;
    let (flags, scale) = (reader.read_u8()?, ScaleBits::from_u8(reader.read_u8()?)?);
    let (orig_u32, expected_crc) = (reader.read_u32_le()?, reader.read_u32_le()?);
    let orig_len = orig_u32 as usize;
    if orig_len > max_out { return Err(Error::OutputTooLarge); }
    let meta = [flags, scale as u8];

    if (flags & FLAG_EXTERNAL_MODEL) != 0 {
        let Some(model) = external else { return Err(Error::UnsupportedFormat); };
        if flags != (8u8 | FLAG_EXTERNAL_MODEL) || scale != model.scale {
            return Err(Error::UnsupportedFormat);
        }
        if orig_len == 0 {
            reader.finish()?;
            if framed_header_crc(&MAGIC_RANS, &meta, orig_u32, &[]) != expected_crc {
                return Err(Error::ChecksumMismatch);
            }
            out.clear();
            return Ok(());
        }
        return decode_lanes_with_model::<8>(&mut reader, meta, model, orig_u32, expected_crc, out);
    }

    let (lanes, is_o1, low15) = (flags & 0x0F, (flags & FLAG_ORDER1) != 0, (flags & FLAG_CTX_LOW15) != 0);
    let valid = (flags & !(0x0F | FLAG_ORDER1 | FLAG_CTX_LOW15)) == 0
        && (is_o1 || !low15)
        && if is_o1 { lanes == 8 && scale == ScaleBits::Bits12 } else { lanes == 4 || lanes == 8 };
    if !valid { return Err(Error::UnsupportedFormat); }
    if orig_len == 0 {
        reader.finish()?;
        if framed_header_crc(&MAGIC_RANS, &meta, orig_u32, &[]) != expected_crc {
            return Err(Error::ChecksumMismatch);
        }
        out.clear();
        return Ok(());
    }
    if is_o1 {
        let cmap = if low15 { ContextMap::Low15 } else { ContextMap::HighNibble };
        return decode_order1_8way_body(&mut reader, meta, cmap, orig_u32, expected_crc, out);
    }
    let model = RansModel::read_bitmap_enc(&mut reader, scale)?;
    match lanes {
        4 => decode_lanes_with_model::<4>(&mut reader, meta, &model, orig_u32, expected_crc, out),
        8 => decode_lanes_with_model::<8>(&mut reader, meta, &model, orig_u32, expected_crc, out),
        _ => Err(Error::UnsupportedFormat),
    }
}

/// Decode a `BRN1` stream encoded with [`encode_8way_with_model`] (or inline `BRN1`).
pub fn decode_with_model_and_limit_into(
    input: &[u8], model: &RansModel, max_output_bytes: usize, out: &mut Vec<u8>,
) -> Result<()> {
    decode_brn1_inner(input, Some(model), max_output_bytes, out)
}

/// Decode a `BRN1` stream into a reusable `Vec<u8>` enforcing `max_output_bytes`.
pub fn decode_with_limit_into(input: &[u8], max_output_bytes: usize, out: &mut Vec<u8>) -> Result<()> {
    decode_brn1_inner(input, None, max_output_bytes, out)
}

fn accum_o1_chunk(
    chunk: &[u8], low15: u32, counts: &mut [[u64; 256]; NUM_CONTEXTS],
) -> u16 {
    let (mut prev, mut i, mut mask) = (0u8, 0usize, 0u16);
    while i + 8 <= chunk.len() {
        let mut blk = [0u8; 8];
        blk.copy_from_slice(&chunk[i..i + 8]);
        let mut ctxs = [0u8; 8];
        order1_ctx_buckets8_core(&blk, prev, low15, &mut ctxs);
        let mut inc = |k: usize| {
            let c = usize::from(ctxs[k]) & 15;
            counts[c][usize::from(blk[k]) & 255] += 1;
            mask |= 1u16 << c;
        };
        inc(0); inc(1); inc(2); inc(3); inc(4); inc(5); inc(6); inc(7);
        prev = blk[7];
        i += 8;
    }
    let rem = chunk.len() - i;
    if rem > 0 {
        let mut blk = [0u8; 8];
        blk[..rem].copy_from_slice(&chunk[i..]);
        let mut ctxs = [0u8; 8];
        order1_ctx_buckets8_core(&blk, prev, low15, &mut ctxs);
        let mut inc = |k: usize| {
            if k < rem {
                let c = usize::from(ctxs[k]) & 15;
                counts[c][usize::from(blk[k]) & 255] += 1;
                mask |= 1u16 << c;
            }
        };
        inc(0); inc(1); inc(2); inc(3); inc(4); inc(5); inc(6); inc(7);
    }
    mask
}

#[inline(always)]
fn o1_enc_at<'a>(
    data: &[u8], bounds: &[(usize, usize); 8], models: &'a [Option<RansModel>; NUM_CONTEXTS],
    ctx_map: ContextMap, k: usize, j: usize,
) -> Result<&'a EncSym> {
    let base = bounds[k].0;
    let prev = if j == 0 { 0u8 } else { data[base + j - 1] };
    let m = models[ctx_map.bucket(prev)].as_ref().ok_or(Error::InvalidParameter)?;
    Ok(&m.enc[usize::from(data[base + j]) & 255])
}

fn encode_o1_batch(
    data: &[u8], bounds: &[(usize, usize); 8], models: &[Option<RansModel>; NUM_CONTEXTS],
    ctx_map: ContextMap, j_start: usize, j_end: usize,
    states: &mut [u32; 8], stage: &mut [u16; MAX_STAGE_WORDS],
) -> Result<usize> {
    let mut lp = 0usize;
    for j in (j_start..j_end).rev() {
        let eh = [
            o1_enc_at(data, bounds, models, ctx_map, 7, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 6, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 5, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 4, j)?,
        ];
        let (meta_h, rcp_h) = pack_enc_quad_meta(eh);
        let (mut ns, mut ew) = ([0u32; 4], [0u16; 5]);
        rans_enc_4lanes_core(
            &[states[7], states[6], states[5], states[4]], &meta_h, &rcp_h, 12, &mut ns, &mut ew,
        );
        (states[7], states[6], states[5], states[4]) = (ns[0], ns[1], ns[2], ns[3]);
        flush_quad_emit(&ew, stage, &mut lp);
        let el = [
            o1_enc_at(data, bounds, models, ctx_map, 3, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 2, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 1, j)?,
            o1_enc_at(data, bounds, models, ctx_map, 0, j)?,
        ];
        let (meta_l, rcp_l) = pack_enc_quad_meta(el);
        rans_enc_4lanes_core(
            &[states[3], states[2], states[1], states[0]], &meta_l, &rcp_l, 12, &mut ns, &mut ew,
        );
        (states[3], states[2], states[1], states[0]) = (ns[0], ns[1], ns[2], ns[3]);
        flush_quad_emit(&ew, stage, &mut lp);
    }
    Ok(lp)
}

/// Reusable-scratch 8-way lane-parallel order-1 context-modeled rANS encoder (16 contexts, 12-bit).
pub(crate) fn encode_order1_8way_into(
    data: &[u8], ctx_map: ContextMap, words: &mut Vec<u16>, out: &mut Vec<u8>,
) -> Result<()> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    let low15 = u32::from(ctx_map == ContextMap::Low15);
    let flags = 8u8 | FLAG_ORDER1 | if low15 != 0 { FLAG_CTX_LOW15 } else { 0 };
    let meta = [flags, ScaleBits::Bits12 as u8];
    out.clear();
    let need = data.len() / 2 + 1024;
    if out.capacity() < need { out.reserve(need - out.len()); }
    write_framed_header(out, &MAGIC_RANS, &meta, orig_len, data);
    if data.is_empty() { return Ok(()); }

    let bounds = balanced_chunks::<8>(data.len());
    let mut counts = [[0u64; 256]; NUM_CONTEXTS];
    let mut ctx_mask = 0u16;
    for &(start, len) in &bounds {
        ctx_mask |= accum_o1_chunk(&data[start..start + len], low15, &mut counts);
    }
    let mut models: [Option<RansModel>; NUM_CONTEXTS] = core::array::from_fn(|_| None);
    let mask_bytes = [ctx_mask as u8, (ctx_mask >> 8) as u8];
    for (hi, &mb_byte) in mask_bytes.iter().enumerate() {
        let mut bits = [0u8; 8];
        unpack_bitmap_bits8_core(mb_byte, &mut bits);
        let base = hi * 8;
        let mut build = |k: usize| -> Result<()> {
            if bits[k] != 0 {
                models[base + k] = Some(RansModel::from_counts(&counts[base + k], ScaleBits::Bits12)?);
            }
            Ok(())
        };
        build(0)?; build(1)?; build(2)?; build(3)?;
        build(4)?; build(5)?; build(6)?; build(7)?;
    }
    out.extend_from_slice(&ctx_mask.to_le_bytes());
    for model in models.iter().flatten() { model.write_bitmap(out); }

    let mut states = [RANS_L; 8];
    words.clear();
    let need_w = data.len() / 2 + 32;
    if words.capacity() < need_w { words.reserve(need_w - words.len()); }
    let mut stage = [0u16; MAX_STAGE_WORDS];
    let (min_len, rem) = (data.len() / 8, data.len() % 8);
    if rem > 0 {
        let mut lp = 0usize;
        for k in (0..rem).rev() {
            let enc = o1_enc_at(data, &bounds, &models, ctx_map, k, min_len)?;
            states[k] = rans_enc_step_scalar(states[k], enc, 12, &mut stage, &mut lp);
        }
        words.extend_from_slice(&stage[..lp]);
    }
    let mut j_end = min_len;
    while j_end > 0 {
        let j_start = j_end.saturating_sub(BATCH_STEPS);
        let lp = encode_o1_batch(
            data, &bounds, &models, ctx_map, j_start, j_end, &mut states, &mut stage,
        )?;
        words.extend_from_slice(&stage[..lp]);
        j_end = j_start;
    }
    finish_shared_stream(out, &states, words)
}

/// Encode `data` using 8-way lane-parallel order-1 context-modeled rANS (16 contexts, 12-bit).
pub fn encode_order1_8way(data: &[u8], ctx_map: ContextMap) -> Result<Vec<u8>> {
    let (mut out, mut words) = (Vec::new(), Vec::new());
    encode_order1_8way_into(data, ctx_map, &mut words, &mut out)?;
    Ok(out)
}

fn decode_o1_rows(
    luts: &[[u32; 4096]], lut_idx: &[u8; NUM_CONTEXTS], bounds: &[(usize, usize); 8],
    low15: u32, min_len: usize, rem: usize,
    states: &mut [u32; 8], stream: &[u8], pos: &mut usize, out: &mut [u8],
) -> Result<()> {
    let mut prev = [0u8; 8];
    for j in 0..min_len {
        let mut ctxs = [0u8; 8];
        map_ctx_buckets8_core(&prev, low15, &mut ctxs);
        let t0 = luts.get(usize::from(lut_idx[usize::from(ctxs[0]) & 15])).ok_or(Error::CorruptState)?;
        let t1 = luts.get(usize::from(lut_idx[usize::from(ctxs[1]) & 15])).ok_or(Error::CorruptState)?;
        let t2 = luts.get(usize::from(lut_idx[usize::from(ctxs[2]) & 15])).ok_or(Error::CorruptState)?;
        let t3 = luts.get(usize::from(lut_idx[usize::from(ctxs[3]) & 15])).ok_or(Error::CorruptState)?;
        let mut st0 = [states[0], states[1], states[2], states[3]];
        let e0 = [
            u64::from(t0[(st0[0] & 0xFFF) as usize]),
            u64::from(t1[(st0[1] & 0xFFF) as usize]),
            u64::from(t2[(st0[2] & 0xFFF) as usize]),
            u64::from(t3[(st0[3] & 0xFFF) as usize]),
        ];
        let mut sy = [0u8; 4];
        rans_unpack_4lanes_core(&e0, 12, &mut st0, &mut sy);
        states[0] = refill_checked_u16(st0[0], stream, pos)?;
        states[1] = refill_checked_u16(st0[1], stream, pos)?;
        states[2] = refill_checked_u16(st0[2], stream, pos)?;
        states[3] = refill_checked_u16(st0[3], stream, pos)?;
        out[bounds[0].0 + j] = sy[0]; prev[0] = sy[0];
        out[bounds[1].0 + j] = sy[1]; prev[1] = sy[1];
        out[bounds[2].0 + j] = sy[2]; prev[2] = sy[2];
        out[bounds[3].0 + j] = sy[3]; prev[3] = sy[3];

        let t4 = luts.get(usize::from(lut_idx[usize::from(ctxs[4]) & 15])).ok_or(Error::CorruptState)?;
        let t5 = luts.get(usize::from(lut_idx[usize::from(ctxs[5]) & 15])).ok_or(Error::CorruptState)?;
        let t6 = luts.get(usize::from(lut_idx[usize::from(ctxs[6]) & 15])).ok_or(Error::CorruptState)?;
        let t7 = luts.get(usize::from(lut_idx[usize::from(ctxs[7]) & 15])).ok_or(Error::CorruptState)?;
        let mut st1 = [states[4], states[5], states[6], states[7]];
        let e1 = [
            u64::from(t4[(st1[0] & 0xFFF) as usize]),
            u64::from(t5[(st1[1] & 0xFFF) as usize]),
            u64::from(t6[(st1[2] & 0xFFF) as usize]),
            u64::from(t7[(st1[3] & 0xFFF) as usize]),
        ];
        rans_unpack_4lanes_core(&e1, 12, &mut st1, &mut sy);
        states[4] = refill_checked_u16(st1[0], stream, pos)?;
        states[5] = refill_checked_u16(st1[1], stream, pos)?;
        states[6] = refill_checked_u16(st1[2], stream, pos)?;
        states[7] = refill_checked_u16(st1[3], stream, pos)?;
        out[bounds[4].0 + j] = sy[0]; prev[4] = sy[0];
        out[bounds[5].0 + j] = sy[1]; prev[5] = sy[1];
        out[bounds[6].0 + j] = sy[2]; prev[6] = sy[2];
        out[bounds[7].0 + j] = sy[3]; prev[7] = sy[3];
    }
    if rem > 0 {
        let mut ctxs = [0u8; 8];
        map_ctx_buckets8_core(&prev, low15, &mut ctxs);
        let mut k = 0usize;
        while k < rem {
            let n = (rem - k).min(4);
            let (mut st, mut ent, mut sy) = ([RANS_L; 4], [0u64; 4], [0u8; 4]);
            let mut load = |i: usize| -> Result<()> {
                if i < n {
                    let c = usize::from(ctxs[k + i]) & 15;
                    let table = luts.get(usize::from(lut_idx[c])).ok_or(Error::CorruptState)?;
                    st[i] = states[k + i];
                    ent[i] = u64::from(table[(st[i] & 0xFFF) as usize]);
                }
                Ok(())
            };
            load(0)?; load(1)?; load(2)?; load(3)?;
            rans_unpack_4lanes_core(&ent, 12, &mut st, &mut sy);
            let mut store = |i: usize| -> Result<()> {
                if i < n {
                    states[k + i] = refill_checked_u16(st[i], stream, pos)?;
                    out[bounds[k + i].0 + min_len] = sy[i];
                }
                Ok(())
            };
            store(0)?; store(1)?; store(2)?; store(3)?;
            k += n;
        }
    }
    Ok(())
}

fn decode_order1_8way_body_into(
    reader: &mut Reader<'_>, meta: [u8; 2], ctx_map: ContextMap, orig_u32: u32,
    expected_crc: u32, luts: &mut Vec<[u32; 4096]>, out: &mut Vec<u8>,
) -> Result<()> {
    let orig_len = orig_u32 as usize;
    let mb = reader.read_bytes(2)?;
    let ctx_mask = u16::from_le_bytes([mb[0], mb[1]]);
    if ctx_mask == 0 { return Err(Error::CorruptProbabilityTable); }
    let n_ctx = ctx_mask.count_ones() as usize;
    luts.clear();
    if luts.capacity() < n_ctx { luts.reserve(n_ctx); }
    luts.resize(n_ctx, [0u32; 4096]);
    let mut lut_idx = [u8::MAX; NUM_CONTEXTS];
    let mut next_lut = 0usize;
    let mask_bytes = [ctx_mask as u8, (ctx_mask >> 8) as u8];
    for (hi, &mb_byte) in mask_bytes.iter().enumerate() {
        let mut bits = [0u8; 8];
        unpack_bitmap_bits8_core(mb_byte, &mut bits);
        let base = hi * 8;
        let mut load_ctx = |k: usize| -> Result<()> {
            if bits[k] != 0 {
                let model = RansModel::read_bitmap_enc(reader, ScaleBits::Bits12)?;
                if let Some(dst) = luts.get_mut(next_lut) { model.fill_lut_12(dst); }
                lut_idx[base + k] = next_lut as u8;
                next_lut += 1;
            }
            Ok(())
        };
        load_ctx(0)?; load_ctx(1)?; load_ctx(2)?; load_ctx(3)?;
        load_ctx(4)?; load_ctx(5)?; load_ctx(6)?; load_ctx(7)?;
    }
    let (mut states, stream) = parse_shared_stream::<8>(reader)?;
    let bounds = balanced_chunks::<8>(orig_len);
    let (mut pos, min_len, rem) = (0usize, orig_len / 8, orig_len % 8);
    out.clear();
    if out.capacity() < orig_len { out.reserve(orig_len - out.len()); }
    out.resize(orig_len, 0u8);
    decode_o1_rows(
        luts, &lut_idx, &bounds, u32::from(ctx_map == ContextMap::Low15),
        min_len, rem, &mut states, stream, &mut pos, out,
    )?;
    verify_terminal_shared(&states, stream.len(), pos)?;
    if framed_header_crc(&MAGIC_RANS, &meta, orig_u32, out) != expected_crc {
        out.clear();
        return Err(Error::ChecksumMismatch);
    }
    Ok(())
}

fn decode_order1_8way_body(
    reader: &mut Reader<'_>, meta: [u8; 2], ctx_map: ContextMap, orig_u32: u32,
    expected_crc: u32, out: &mut Vec<u8>,
) -> Result<()> {
    let mut luts = Vec::new();
    decode_order1_8way_body_into(reader, meta, ctx_map, orig_u32, expected_crc, &mut luts, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn reciprocal_and_roundtrips() {
        for freq in [1u32, 2, 3, 5, 7, 17, 255, 256, 1023, 4095, 4096, 16383, 16384] {
            let enc = EncSym::from_freq_cum(freq, 0, 14);
            let probes = [0, 1, freq - 1, freq, freq + 1, RANS_L, RANS_L + freq, RANS_UPPER - 1];
            for x in probes { assert_eq!(((u64::from(x) * enc.rcp) >> enc.rcp_shift) as u32, x / freq); }
        }
        for &len in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 511, 512, 513, 4099] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + (i >> 3)) & 0x0F) as u8).collect();
            for sc in [ScaleBits::Bits12, ScaleBits::Bits14] {
                assert_eq!(decode_8way(&encode_8way_with_scale(&data, sc).expect("e8")).expect("d8"), data);
                assert_eq!(decode_4way(&encode_4way_with_scale(&data, sc).expect("e4")).expect("d4"), data);
            }
            for m in [ContextMap::HighNibble, ContextMap::Low15] {
                assert_eq!(decode_8way(&encode_order1_8way(&data, m).expect("o1")).expect("do1"), data);
            }
        }
        let cst = vec![0x42u8; 4096];
        let c8 = encode_8way(&cst).expect("enc const");
        assert!(c8.len() < 128 && decode_8way(&c8).expect("dec const") == cst);

        let sample: Vec<u8> = (0..1024usize).map(|i| ((i * 29 + (i >> 2)) & 63) as u8).collect();
        let m14 = RansModel::from_bytes(&sample, ScaleBits::Bits14).expect("m14");
        assert!(m14.lut_14().is_none() && m14.lut_12().is_none());
        let ext_wire = encode_8way_with_model(&sample, &m14).expect("ext14");
        let mut ext_out = Vec::new();
        decode_with_model_and_limit_into(&ext_wire, &m14, sample.len(), &mut ext_out).expect("dext14");
        assert_eq!(ext_out, sample);

        let m12 = RansModel::from_bytes(&sample, ScaleBits::Bits12).expect("m12");
        assert!(m12.lut_12().is_none());
        let (mut words, mut wire, mut lut12, mut dec) = (Vec::new(), Vec::new(), [0u32; 4096], Vec::new());
        encode_lanes_into::<4>(&sample, &m12, &mut words, &mut wire).expect("e4i");
        decode_lanes_into::<4>(&mut Reader::new(&wire), &m12, &mut lut12, sample.len(), &mut dec)
            .expect("d4i");
        assert_eq!(dec, sample);
    }
}
