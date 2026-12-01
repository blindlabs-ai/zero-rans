#![forbid(unsafe_code)]
//! Shared adaptive binary range encoder and decoder (`#![no_std]` + `alloc`, `0` floats).

use alloc::vec::Vec;

const RC_TOP: u32 = 1 << 24;
/// Probability precision in bits (`11`) for single-state adaptive binary contexts.
pub const PROB_BITS_11: u32 = 11;
/// Probability scale (`2048`) corresponding to [`PROB_BITS_11`].
pub const PROB_SCALE_11: u16 = 1 << PROB_BITS_11;
/// Balanced initial `11`-bit probability (`0.5`).
pub const PROB_INIT_11: u16 = PROB_SCALE_11 >> 1;
const MOVE_BITS_11: u32 = 5;

/// Dual-rate (`fast` + `slow` EMA) `12`-bit adaptive binary probability context.
#[derive(Clone, Copy)]
pub struct DualProb {
    fast: u16,
    slow: u16,
}

impl DualProb {
    /// Balanced initial dual-rate probability (`0.5`).
    pub const INIT: Self = Self { fast: 16_384, slow: 16_384 };

    /// Returns the blended `12`-bit `0`-symbol probability in `[0, 4096]`.
    #[inline(always)]
    pub fn prob12(self) -> u32 { ((self.fast as u32) * 3 + (self.slow as u32) * 5) >> 6 }

    /// Updates both EMA accumulators with observed `bit`.
    #[inline(always)]
    pub fn update(&mut self, bit: bool) {
        if !bit {
            self.fast += (32_768 - self.fast) >> 4;
            self.slow += (32_768 - self.slow) >> 6;
        } else {
            self.fast -= self.fast >> 4;
            self.slow -= self.slow >> 6;
        }
    }
}

/// Adaptive carry-propagating binary range encoder (`#![no_std]`, `0` floats).
pub struct RangeEnc {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u32,
}

impl Default for RangeEnc {
    fn default() -> Self { Self::new() }
}

impl RangeEnc {
    /// Creates a fresh [`RangeEnc`].
    pub fn new() -> Self { Self { low: 0, range: u32::MAX, cache: 0, cache_size: 1 } }

    #[inline(always)]
    fn shift_low(&mut self, out: &mut Vec<u8>) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 { break; }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low << 8) & 0xFFFF_FFFF;
    }

    #[inline(always)]
    fn encode_prob<const PROB_BITS: u32>(&mut self, prob: u32, bit: bool, out: &mut Vec<u8>) {
        let bound = (self.range >> PROB_BITS) * prob;
        if !bit { self.range = bound; } else { self.low += bound as u64; self.range -= bound; }
        if self.range < RC_TOP { self.range <<= 8; self.shift_low(out); }
    }

    /// Encodes one bit under a single-rate `11`-bit adaptive probability `p`.
    #[inline(always)]
    pub fn encode_bit_11(&mut self, p: &mut u16, bit: bool, out: &mut Vec<u8>) {
        self.encode_prob::<PROB_BITS_11>(*p as u32, bit, out);
        if !bit { *p += (PROB_SCALE_11 - *p) >> MOVE_BITS_11; } else { *p -= *p >> MOVE_BITS_11; }
    }

    /// Encodes one bit under a dual-rate `12`-bit adaptive probability `p`.
    #[inline(always)]
    pub fn encode_bit_12(&mut self, p: &mut DualProb, bit: bool, out: &mut Vec<u8>) {
        self.encode_prob::<12>(p.prob12(), bit, out);
        p.update(bit);
    }

    /// Encodes one equiprobable bit using exact half-range partitioning.
    #[inline(always)]
    pub fn encode_direct_bit(&mut self, bit: bool, out: &mut Vec<u8>) { self.encode_prob::<1>(1, bit, out); }

    /// Encodes `bits` equiprobable MSBs of `val` using unconditional half-shift steps.
    #[inline(always)]
    pub fn encode_direct(&mut self, val: u32, mut bits: u32, out: &mut Vec<u8>) {
        while bits > 0 {
            bits -= 1;
            self.range >>= 1;
            if ((val >> bits) & 1) != 0 { self.low += self.range as u64; }
            if self.range < RC_TOP { self.range <<= 8; self.shift_low(out); }
        }
    }

    /// Flushes all pending carry bytes and terminates the range stream (`5` bytes).
    pub fn finish(mut self, out: &mut Vec<u8>) {
        for _ in 0..5 { self.shift_low(out); }
    }
}

/// Adaptive binary range decoder matching [`RangeEnc`] (`#![no_std]`, `0` floats).
pub struct RangeDec<'a> {
    src: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDec<'a> {
    /// Initializes a [`RangeDec`] from `src`, returning `None` on invalid or truncated header.
    pub fn new(src: &'a [u8]) -> Option<Self> {
        if src.len() < 5 || src[0] != 0 { return None; }
        let code = u32::from_be_bytes([src[1], src[2], src[3], src[4]]);
        Some(Self { src, pos: 5, range: u32::MAX, code })
    }

    /// Returns `true` when the decoder cursor has not overrun `src`.
    #[inline(always)]
    pub fn is_eof_ok(&self) -> bool { self.pos <= self.src.len() }

    #[inline(always)]
    fn decode_prob<const PROB_BITS: u32>(&mut self, prob: u32) -> Option<bool> {
        let bound = (self.range >> PROB_BITS) * prob;
        let bit = if self.code < bound { self.range = bound; false }
            else { self.range -= bound; self.code -= bound; true };
        if self.range < RC_TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | (*self.src.get(self.pos)? as u32);
            self.pos += 1;
        }
        Some(bit)
    }

    /// Decodes one bit under a single-rate `11`-bit adaptive probability `p`.
    #[inline(always)]
    pub fn decode_bit_11(&mut self, p: &mut u16) -> Option<bool> {
        let bit = self.decode_prob::<PROB_BITS_11>(*p as u32)?;
        if !bit { *p += (PROB_SCALE_11 - *p) >> MOVE_BITS_11; } else { *p -= *p >> MOVE_BITS_11; }
        Some(bit)
    }

    /// Decodes one bit under a dual-rate `12`-bit adaptive probability `p`.
    #[inline(always)]
    pub fn decode_bit_12(&mut self, p: &mut DualProb) -> Option<bool> {
        let bit = self.decode_prob::<12>(p.prob12())?;
        p.update(bit);
        Some(bit)
    }

    /// Decodes one equiprobable bit using exact half-range partitioning.
    #[inline(always)]
    pub fn decode_direct_bit(&mut self) -> Option<bool> { self.decode_prob::<1>(1) }

    /// Decodes `bits` equiprobable MSBs using unconditional half-shift steps.
    #[inline(always)]
    pub fn decode_direct(&mut self, mut bits: u32) -> Option<u32> {
        let mut res = 0u32;
        while bits > 0 {
            bits -= 1;
            self.range >>= 1;
            let t = self.code.wrapping_sub(self.range) >> 31;
            self.code = self.code.wrapping_sub(self.range & t.wrapping_sub(1));
            res = (res << 1) | (1 - t);
            if self.range < RC_TOP {
                self.range <<= 8;
                self.code = (self.code << 8) | (*self.src.get(self.pos)? as u32);
                self.pos += 1;
            }
        }
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_rc_11_12_direct_roundtrip_and_truncation() {
        let mut wire = Vec::new();
        let (mut enc, mut p11_e, mut dp_e) = (RangeEnc::new(), PROB_INIT_11, DualProb::INIT);
        for i in 0..256u32 {
            let b = ((i.wrapping_mul(73) ^ (i >> 2)) & 1) != 0;
            enc.encode_bit_11(&mut p11_e, b, &mut wire);
            enc.encode_bit_12(&mut dp_e, !b, &mut wire);
            enc.encode_direct_bit((i & 2) != 0, &mut wire);
            enc.encode_direct(i & 0x3F, 6, &mut wire);
        }
        enc.finish(&mut wire);
        let (mut dec, mut p11_d, mut dp_d) = (RangeDec::new(&wire).unwrap(), PROB_INIT_11, DualProb::INIT);
        for i in 0..256u32 {
            let b = ((i.wrapping_mul(73) ^ (i >> 2)) & 1) != 0;
            assert_eq!(dec.decode_bit_11(&mut p11_d), Some(b));
            assert_eq!(dec.decode_bit_12(&mut dp_d), Some(!b));
            assert_eq!(dec.decode_direct_bit(), Some((i & 2) != 0));
            assert_eq!(dec.decode_direct(6), Some(i & 0x3F));
        }
        assert!(dec.is_eof_ok());
        assert!(RangeDec::new(&[]).is_none() && RangeDec::new(&[1, 0, 0, 0, 0]).is_none());
    }
}
