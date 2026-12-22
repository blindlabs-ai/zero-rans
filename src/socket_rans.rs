//! Socket-plugged MDL-clustered 8-way interleaved rANS (`BRS1`), exact base-`S`
//! mixed-radix span packing (`RadixSpan`), hybrid unsigned integer coding (`BRH1`),
//! and block-agnostic sparse run-level coding (`BRR1`).

use alloc::vec;
use alloc::vec::Vec;

use crate::rans8::{
    decode_lanes_by, decode_with_limit_into, encode_8way_with_scale, encode_lanes_by,
    encode_order1_8way, parse_shared_stream, read_checked_freq, ContextMap, RansModel, ScaleBits,
};
use crate::residual::zigzag_encode_i16;
use crate::wire::{
    crc32_update, expect_magic, framed_header_crc, write_framed_header, write_substream,
    write_varint_u32, Error, Reader, Result, DEFAULT_MAX_DECODE_BYTES,
};

/// Framed socket-plugged rANS magic header (`BRS1`).
pub const MAGIC_SOCKET_RANS: [u8; 4] = *b"BRS1";
/// Framed socket-plugged hybrid unsigned integer magic header (`BRH1`).
pub const MAGIC_HYBRID_UINT: [u8; 4] = *b"BRH1";
/// Framed block-agnostic sparse run-level magic header (`BRR1`).
pub const MAGIC_SPARSE_RUNS: [u8; 4] = *b"BRR1";
/// Maximum active rANS probability clusters emitted in a single `BRS1` frame.
pub const MAX_SOCKET_CLUSTERS: usize = 32;

const BRS1_MODE_RAW: u8 = 0;
const BRS1_MODE_CONST: u8 = 1;
const BRS1_MODE_RADIX_SPAN: u8 = 2;
const BRS1_MODE_RANS8_SINGLE: u8 = 3;
const BRS1_MODE_RANS8_ORDER1_HI: u8 = 4;
const BRS1_MODE_RANS8_ORDER1_LOW15: u8 = 5;
const BRS1_MODE_SOCKET_CLUSTERED: u8 = 6;
const MODEL_TAG_SINGLE: u8 = 0;
const MODEL_TAG_SPARSE: u8 = 1;
const MODEL_TAG_BITMAP: u8 = 2;
const MAX_SPARSE_MODEL_SYMS: usize = 32;
const PRE_CAP: usize = 64;
const ORD_F64_INF: i64 = 0x7FF0_0000_0000_0000u64 as i64;

/// Summary of MDL socket clustering produced by [`ClusteredSocketRans::fit`].
#[derive(Debug, Clone)]
pub struct ClusteredSocketRans {
    #[doc = "Number of caller-declared input sockets (1..=256)."] pub n_sockets: usize,
    #[doc = "Number of merged active clusters (1..=32)."] pub n_clusters: usize,
    #[doc = "Probability precision used for all cluster tables."] pub scale: ScaleBits,
    #[doc = "Mapping from socket index 0..256 to cluster index."] pub socket_to_cluster: [u8; 256],
    #[doc = "Normalized rANS models for each active cluster."] pub models: Vec<RansModel>,
}

/// Bijective signed-to-unsigned 32-bit zigzag mapping (`0 -> 0, -1 -> 1, 1 -> 2, ...`).
/// @domain v: -2147483648..=2147483647
#[inline] #[must_use]
pub const fn zigzag_encode_i32(v: i32) -> u32 { ((v << 1) ^ (v >> 31)) as u32 }

/// Inverse of [`zigzag_encode_i32`], exact across all `2^32` `u32` values.
/// @domain z: 0..=4294967295
#[inline] #[must_use]
pub const fn zigzag_decode_u32(z: u32) -> i32 { ((z >> 1) as i32) ^ -((z & 1) as i32) }

/// 8-lane byte min/max reduction kernel (`out = [min, max]`).
/// @domain chunk: 0..=255, cur: 0..=255
#[inline]
fn minmax_u8_8_core(chunk: &[u8; 8], cur: &[u8; 2], out: &mut [u8; 2]) {
    let mut mn = cur[0];
    let mut mx = cur[1];
    for k in 0..8usize {
        let b = chunk[k];
        if b < mn { mn = b; }
        if b > mx { mx = b; }
    }
    out[0] = mn;
    out[1] = mx;
}

/// 8-lane base-`s` radix limb packer (`s in 2..=128`, exact `< s^8 <= 2^56`).
/// @domain chunk: 0..=255, s: 2..=128, min_v: 0..=254
#[inline]
fn pack_radix_limb8_core(chunk: &[u8; 8], s: u64, min_v: u8, out: &mut [u64; 1]) {
    let mut limb = 0u64;
    for k in 0..8usize {
        let b = chunk[7 - k];
        let d = if b >= min_v { (b - min_v) as u64 } else { 0 };
        let dc = if d < s { d } else { s - 1 };
        limb = limb * s + dc;
    }
    out[0] = limb;
}

/// Drain low bytes from `x` while `x >= lim` (`keep_one=1 => lim=256`, `keep_one=0 => lim=1`).
/// @domain keep_one: 0..=1
#[inline]
fn drain_u64_bytes_core(x: u64, keep_one: u32, out: &mut [u8; 8], st: &mut [u64; 2]) {
    let lim: u64 = if keep_one != 0 { 256 } else { 1 };
    let mut v = x;
    let mut cnt = 0u64;
    for k in 0..8usize {
        out[k] = (v & 0xFF) as u8;
        if v >= lim {
            v >>= 8;
            cnt += 1;
        }
    }
    st[0] = v;
    st[1] = cnt;
}

/// Refill up to `avail <= 4` big-endian payload bytes into `x` until `x >= b_radix`.
/// @domain x: 0..=72057594037927935, b_radix: 256..=72057594037927936, buf: 0..=255, avail: 0..=4
#[inline]
fn refill_u64_step4_core(x: u64, b_radix: u64, buf: &[u8; 4], avail: u32, out: &mut [u64; 2]) {
    let mut v = x;
    let mut used = 0u64;
    for k in 0..4usize {
        if v < b_radix && (k as u32) < avail {
            v = (v << 8) | (buf[k] as u64);
            used += 1;
        }
    }
    out[0] = v;
    out[1] = used;
}

/// 4-lane radix-`s` digit unpacker (`limb4 < s^4 <= 2^28`) via exact `>> 32` reciprocal multiply.
/// @domain limb4: 0..=268435455, s: 2..=128, recip_s: 33554432..=2147483648, min_v: 0..=254
#[inline]
fn unpack_radix_digits4_core(limb4: u64, s: u64, recip_s: u64, min_v: u8, out: &mut [u8; 4]) {
    let mut v = limb4;
    for k in 0..4usize {
        let q0 = (v * recip_s) >> 32;
        let q = if (q0 + 1) * s <= v { q0 + 1 } else { q0 };
        let prod = q * s;
        let r = if v >= prod { v - prod } else { 0 };
        out[k] = min_v.wrapping_add((r & 127) as u8);
        v = q;
    }
}

/// 8-lane nonzero frequency counter and last-symbol tracker (`freqs[base..base+8]`).
/// @domain chunk: 0..=65535, base: 0..=248, acc: 0..=256
#[inline]
fn count_nz_u16_8_core(chunk: &[u16; 8], base: u32, acc: &mut [u32; 2]) {
    let mut nnz = acc[0];
    let mut last = acc[1];
    for k in 0..8usize {
        if chunk[k] > 0 {
            nnz += 1;
            last = base + (k as u32);
        }
    }
    acc[0] = nnz;
    acc[1] = last;
}

/// 8-lane histogram addition (`out[k] = a[k] + b[k]`) with nonzero bitmask (`nz_mask[0]`).
/// @domain a: 0..=4611686018427387903, b: 0..=4611686018427387903
#[inline]
fn add_u64_8_core(a: &[u64; 8], b: &[u64; 8], out: &mut [u64; 8], nz_mask: &mut [u32; 1]) {
    let mut mask = 0u32;
    for k in 0..8usize {
        let s = a[k] + b[k];
        out[k] = s;
        if s > 0 { mask |= 1u32 << k; }
    }
    nz_mask[0] = mask;
}

/// 4-lane signed-order `i64` argmin starting at `base` (`best = [min_val, min_idx]`).
/// @domain base: 0..=64
#[inline]
fn argmin_i64_4_core(vals: &[i64; 4], base: u32, best: &mut [i64; 2]) {
    let mut bv = best[0];
    let mut bi = best[1];
    for k in 0..4usize {
        if vals[k] < bv {
            bv = vals[k];
            bi = (base + (k as u32)) as i64;
        }
    }
    best[0] = bv;
    best[1] = bi;
}

/// 8-lane nibble packer: packs 16 cluster ids (`0..=15`) into 8 bytes.
/// @domain src: 0..=15
#[inline]
fn pack_nibbles8_core(src: &[u8; 16], out: &mut [u8; 8]) {
    for k in 0..8usize {
        out[k] = (src[k * 2] & 0x0F) | ((src[k * 2 + 1] & 0x0F) << 4);
    }
}

/// 4-lane nibble unpacker and upper-bound validator (`2 B -> 4` cluster ids `< max_cl`).
/// @domain packed: 0..=255, max_cl: 1..=16
#[inline]
fn unpack_nibbles4_core(packed: &[u8; 2], max_cl: u8, out: &mut [u8; 4], bad: &mut [u32; 1]) {
    let mut err = bad[0];
    for k in 0..4usize {
        let b = packed[k >> 1];
        let c = if (k & 1) == 0 { b & 0x0F } else { b >> 4 };
        out[k] = c;
        if c >= max_cl { err = 1; }
    }
    bad[0] = err;
}

/// 8-lane upper-bound validator (`src[k] < limit` for `k < n_valid`).
/// @domain src: 0..=255, limit: 1..=255, n_valid: 0..=8
#[inline]
fn check_u8_lt8_core(src: &[u8; 8], limit: u8, n_valid: u32, bad: &mut [u32; 1]) {
    let mut err = bad[0];
    for k in 0..8usize {
        if (k as u32) < n_valid && src[k] >= limit { err = 1; }
    }
    bad[0] = err;
}

/// 4-byte bit-buffer drainer (`bit_cnt <= 36`, drains `0..=4` bytes while `bit_cnt >= 8`).
/// @domain bit_cnt: 0..=36
#[inline]
fn drain_bits4_core(bit_buf: u64, bit_cnt: u32, out: &mut [u8; 4], st: &mut [u64; 2]) {
    let mut b = bit_buf;
    let mut c = bit_cnt;
    let mut n = 0u64;
    for k in 0..4usize {
        out[k] = (b & 0xFF) as u8;
        if c >= 8 {
            b >>= 8;
            c -= 8;
            n += 1;
        }
    }
    st[0] = b;
    st[1] = (c as u64) | (n << 32);
}

/// 8-lane `u16` escape splitter (`lo[k] = min(vals[k], 255)`, `esc_cnt[0] = count >= 255`).
/// @domain vals: 0..=65535
#[inline]
fn split_u16_esc8_core(vals: &[u16; 8], lo: &mut [u8; 8], esc_cnt: &mut [u32; 1]) {
    let mut cnt = 0u32;
    for k in 0..8usize {
        let u = vals[k];
        if u < 255 {
            lo[k] = u as u8;
        } else {
            lo[k] = 255;
            cnt += 1;
        }
    }
    esc_cnt[0] = cnt;
}

/// 8-lane signed `i16` zigzag + escape splitter (`lo[k] = min(zz(vals[k]), 255)`).
/// @domain vals: -32768..=32767
#[inline]
fn split_i16_zz_esc8_core(vals: &[i16; 8], lo: &mut [u8; 8], esc_cnt: &mut [u32; 1]) {
    let mut cnt = 0u32;
    for k in 0..8usize {
        let v = vals[k];
        let u = ((v << 1) ^ (v >> 15)) as u16;
        if u < 255 {
            lo[k] = u as u8;
        } else {
            lo[k] = 255;
            cnt += 1;
        }
    }
    esc_cnt[0] = cnt;
}

/// 8-lane `u8 -> u16` fast joiner (`has_esc[0] = 1` if any `lo[k] == 255`).
/// @domain lo: 0..=255
#[inline]
fn join_u16_fast8_core(lo: &[u8; 8], out: &mut [u16; 8], has_esc: &mut [u32; 1]) {
    let mut esc = 0u32;
    for k in 0..8usize {
        let b = lo[k];
        out[k] = b as u16;
        if b == 255 { esc = 1; }
    }
    has_esc[0] = esc;
}

/// 8-lane `u16` widening accumulator (`acc[0] += sum(vals)`).
/// @domain vals: 0..=65535, acc: 0..=1000000000000
#[inline]
fn sum_u16_8_core(vals: &[u16; 8], acc: &mut [u64; 1]) {
    let mut s = acc[0];
    for k in 0..8usize {
        s += vals[k] as u64;
    }
    acc[0] = s;
}

/// 8-lane zigzag decode kernel (`u16 -> i16`).
/// @domain src: 0..=65535
#[inline]
fn zigzag_decode_u16_8_core(src: &[u16; 8], out: &mut [i16; 8]) {
    for k in 0..8usize {
        let z = src[k];
        out[k] = ((z >> 1) as i16) ^ -((z & 1) as i16);
    }
}

/// Compute 8 strided matrix row offsets `out[k] = (base + k) * stride`.
/// @domain base: 0..=64, stride: 1..=64
#[inline]
fn strided_offsets8_core(base: u64, stride: u64, out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (base + (k as u64)) * stride;
    }
}

/// 4-lane IEEE-754 `f64` raw bits to order-preserving signed `i64` key kernel.
#[inline]
fn f64_bits_to_ord_i64_4_core(bits: &[u64; 4], out: &mut [i64; 4]) {
    for k in 0..4usize {
        let raw = bits[k];
        let b = if (raw & 0x7FFF_FFFF_FFFF_FFFF) == 0 { 0i64 } else { raw as i64 };
        let m = ((b >> 63) as u64) >> 1;
        out[k] = b ^ (m as i64);
    }
}

/// Assemble 4 little-endian bytes into one `u64` word (`out[0]`).
/// @domain buf: 0..=255
#[inline]
fn pack_le_bytes4_core(buf: &[u8; 4], out: &mut [u64; 1]) {
    let mut acc = 0u64;
    for k in 0..4usize {
        acc |= (buf[k] as u64) << (k * 8);
    }
    out[0] = acc;
}

/// Pack 4 `u32` words into 16 little-endian bytes for batched CRC32 updates.
/// @domain vals: 0..=4294967295
#[inline]
fn pack_u32_le_4_core(vals: &[u32; 4], out: &mut [u8; 16]) {
    for k in 0..4usize {
        let v = vals[k];
        out[k * 4] = (v & 0xFF) as u8;
        out[k * 4 + 1] = ((v >> 8) & 0xFF) as u8;
        out[k * 4 + 2] = ((v >> 16) & 0xFF) as u8;
        out[k * 4 + 3] = ((v >> 24) & 0xFF) as u8;
    }
}

/// Pack 8 `u16` words into 16 little-endian bytes for batched CRC32 updates.
/// @domain vals: 0..=65535
#[inline]
fn pack_u16_le_8_core(vals: &[u16; 8], out: &mut [u8; 16]) {
    for k in 0..8usize {
        let v = vals[k];
        out[k * 2] = (v & 0xFF) as u8;
        out[k * 2 + 1] = ((v >> 8) & 0xFF) as u8;
    }
}

#[inline]
fn divmod_u64_recip128(x: u64, d: u64, recip: u128) -> (u64, u64) {
    let mut q = (((x as u128) * recip) >> 64) as u64;
    let mut rem = x - q * d;
    if rem >= d {
        q += 1;
        rem -= d;
    }
    (q, rem)
}

/// Pack a bounded-span byte slice (`span = max - min + 1 <= 128`) using exact base-`S` limbs.
#[must_use]
pub fn pack_radix_span(syms: &[u8]) -> Option<Vec<u8>> {
    let orig_len = u32::try_from(syms.len()).ok()?;
    if syms.is_empty() { return Some(vec![0u8; 3]); }
    let mut mm = [255u8, 0u8];
    let mut pos = 0usize;
    while pos + 8 <= syms.len() {
        let mut blk = [0u8; 8];
        blk.copy_from_slice(&syms[pos..pos + 8]);
        let cur = mm;
        minmax_u8_8_core(&blk, &cur, &mut mm);
        pos += 8;
    }
    if pos < syms.len() {
        let mut blk = [syms[0]; 8];
        blk[..syms.len() - pos].copy_from_slice(&syms[pos..]);
        let cur = mm;
        minmax_u8_8_core(&blk, &cur, &mut mm);
    }
    let (min_v, max_v) = (mm[0], mm[1]);
    let span = usize::from(max_v - min_v) + 1;
    if span > 128 { return None; }
    let mut out = Vec::with_capacity(syms.len() + 8);
    out.extend_from_slice(&[min_v, (span - 1) as u8]);
    write_varint_u32(&mut out, orig_len);
    if span == 1 { return Some(out); }

    let (s, full_limbs, rem) = (span as u64, syms.len() / 8, syms.len() % 8);
    let b_radix = s.pow(8);
    let mut tail_limb = [0u64; 1];
    if rem > 0 {
        let mut tbuf = [min_v; 8];
        tbuf[..rem].copy_from_slice(&syms[full_limbs * 8..]);
        pack_radix_limb8_core(&tbuf, s, min_v, &mut tail_limb);
    }
    let (mut x, mut rev) = (b_radix + tail_limb[0], Vec::with_capacity(syms.len() + 8));
    let (mut blk, mut limb_out, mut dbuf, mut st) = ([0u8; 8], [0u64; 1], [0u8; 8], [0u64; 2]);
    for chunk in (0..full_limbs).rev() {
        blk.copy_from_slice(&syms[chunk * 8..chunk * 8 + 8]);
        pack_radix_limb8_core(&blk, s, min_v, &mut limb_out);
        drain_u64_bytes_core(x, 1, &mut dbuf, &mut st);
        x = st[0];
        rev.extend_from_slice(&dbuf[..st[1] as usize]);
        x = x * b_radix + limb_out[0];
    }
    drain_u64_bytes_core(x, 0, &mut dbuf, &mut st);
    rev.extend_from_slice(&dbuf[..st[1] as usize]);
    out.extend(rev.iter().rev().copied());
    Some(out)
}

#[inline]
fn refill_radix_state(x: &mut u64, pos: &mut usize, b_radix: u64, payload: &[u8]) -> Result<()> {
    for _ in 0..2 {
        if *x >= b_radix { return Ok(()); }
        let avail = (payload.len() - *pos).min(4);
        if avail == 0 { return Err(Error::TruncatedStream); }
        let (mut buf, mut out) = ([0u8; 4], [0u64; 2]);
        buf[..avail].copy_from_slice(&payload[*pos..*pos + avail]);
        refill_u64_step4_core(*x, b_radix, &buf, avail as u32, &mut out);
        *x = out[0];
        *pos += out[1] as usize;
    }
    if *x < b_radix { Err(Error::TruncatedStream) } else { Ok(()) }
}

/// Unpack a [`pack_radix_span`] wire buffer with fail-closed validation and `max_out` limit.
pub fn unpack_radix_span(wire: &[u8], max_out: usize) -> Result<Vec<u8>> {
    let mut r = Reader::new(wire);
    let (min_v, span_m1, orig_len) = (r.read_u8()?, r.read_u8()?, r.read_varint_u32()? as usize);
    if orig_len > max_out { return Err(Error::OutputTooLarge); }
    if span_m1 >= 128 || u16::from(min_v) + u16::from(span_m1) > 255 { return Err(Error::CorruptState); }
    let span = usize::from(span_m1) + 1;
    if orig_len == 0 || span == 1 {
        r.finish()?;
        return Ok(if orig_len == 0 { Vec::new() } else { vec![min_v; orig_len] });
    }
    let payload = r.read_rest();
    if payload.is_empty() || payload[0] == 0 { return Err(Error::CorruptState); }
    let (s, full_limbs, rem) = (span as u64, orig_len / 8, orig_len % 8);
    let s4 = s * s * s * s;
    let b_radix = s4 * s4;
    let recip_b = (1u128 << 64) / (b_radix as u128);
    let recip_s4 = (1u128 << 64) / (s4 as u128);
    let recip_s = (1u64 << 32) / s;
    let (mut pos, mut x) = (0usize, 0u64);
    refill_radix_state(&mut x, &mut pos, b_radix, payload)?;
    let mut out = Vec::with_capacity(orig_len);
    let (mut d_lo, mut d_hi) = ([0u8; 4], [0u8; 4]);
    for _ in 0..full_limbs {
        let (nx, limb) = divmod_u64_recip128(x, b_radix, recip_b);
        x = nx;
        let (hi4, lo4) = divmod_u64_recip128(limb, s4, recip_s4);
        unpack_radix_digits4_core(lo4, s, recip_s, min_v, &mut d_lo);
        unpack_radix_digits4_core(hi4, s, recip_s, min_v, &mut d_hi);
        out.extend_from_slice(&d_lo);
        out.extend_from_slice(&d_hi);
        refill_radix_state(&mut x, &mut pos, b_radix, payload)?;
    }
    if pos != payload.len() || x < b_radix { return Err(Error::CorruptState); }
    let tail = x - b_radix;
    if tail >= s.pow(rem as u32) { return Err(Error::CorruptState); }
    if rem > 0 {
        let (hi4, lo4) = divmod_u64_recip128(tail, s4, recip_s4);
        unpack_radix_digits4_core(lo4, s, recip_s, min_v, &mut d_lo);
        unpack_radix_digits4_core(hi4, s, recip_s, min_v, &mut d_hi);
        let mut t8 = [0u8; 8];
        t8[..4].copy_from_slice(&d_lo);
        t8[4..].copy_from_slice(&d_hi);
        out.extend_from_slice(&t8[..rem]);
    }
    Ok(out)
}

#[inline]
fn emit_sparse_lane(sym: u8, f: u16, out: &mut Vec<u8>) {
    if f > 0 { out.push(sym); write_varint_u32(out, u32::from(f - 1)); }
}

/// Compactly serialize a normalized [`RansModel`] (single-symbol, sparse, or 32 B bitmap).
pub(crate) fn write_compact_model(model: &RansModel, out: &mut Vec<u8>) {
    let freqs = model.freqs();
    let (mut acc, mut blk, mut base) = ([0u32; 2], [0u16; 8], 0usize);
    while base < 256 {
        blk.copy_from_slice(&freqs[base..base + 8]);
        count_nz_u16_8_core(&blk, base as u32, &mut acc);
        base += 8;
    }
    let (nnz, last_sym) = (acc[0] as usize, acc[1] as u8);
    if nnz == 1 {
        out.extend_from_slice(&[MODEL_TAG_SINGLE, last_sym]);
    } else if nnz <= MAX_SPARSE_MODEL_SYMS {
        out.extend_from_slice(&[MODEL_TAG_SPARSE, (nnz - 1) as u8]);
        let mut sbase = 0usize;
        while sbase < 256 {
            let mut probe = [0u32; 2];
            blk.copy_from_slice(&freqs[sbase..sbase + 8]);
            count_nz_u16_8_core(&blk, sbase as u32, &mut probe);
            if probe[0] > 0 {
                let b0 = sbase as u8;
                emit_sparse_lane(b0, blk[0], out); emit_sparse_lane(b0 + 1, blk[1], out);
                emit_sparse_lane(b0 + 2, blk[2], out); emit_sparse_lane(b0 + 3, blk[3], out);
                emit_sparse_lane(b0 + 4, blk[4], out); emit_sparse_lane(b0 + 5, blk[5], out);
                emit_sparse_lane(b0 + 6, blk[6], out); emit_sparse_lane(b0 + 7, blk[7], out);
            }
            sbase += 8;
        }
    } else {
        out.push(MODEL_TAG_BITMAP);
        model.write_bitmap(out);
    }
}

/// Deserialize and validate a compact [`RansModel`] emitted by [`write_compact_model`].
pub(crate) fn read_compact_model(reader: &mut Reader<'_>, scale: ScaleBits) -> Result<RansModel> {
    let (tag, total, mut freqs) = (reader.read_u8()?, scale.total(), [0u16; 256]);
    match tag {
        MODEL_TAG_SINGLE => {
            freqs[usize::from(reader.read_u8()?)] = total as u16;
            RansModel::from_normalized(&freqs, scale)
        }
        MODEL_TAG_SPARSE => {
            let count = usize::from(reader.read_u8()?) + 1;
            if count > MAX_SPARSE_MODEL_SYMS { return Err(Error::CorruptProbabilityTable); }
            let (mut sum, mut prev) = (0u32, None::<u8>);
            for _ in 0..count {
                let sym = reader.read_u8()?;
                if prev.map_or(false, |p| sym <= p) { return Err(Error::CorruptProbabilityTable); }
                prev = Some(sym);
                freqs[usize::from(sym)] = read_checked_freq(reader, total, &mut sum)?;
            }
            if sum != total { return Err(Error::CorruptProbabilityTable); }
            RansModel::from_normalized(&freqs, scale)
        }
        MODEL_TAG_BITMAP => RansModel::read_bitmap(reader, scale),
        _ => Err(Error::CorruptProbabilityTable),
    }
}

#[repr(C, align(64))]
struct HistCluster {
    counts: [u64; 256],
    nnz: usize,
    total: u64,
    entropy_bits: f64,
    members: [u8; 256],
    mem_len: usize,
    _pad: [u64; 4],
}

#[inline]
fn x_log2_x(x: u64) -> f64 { if x <= 1 { 0.0 } else { let f = x as f64; f * crate::wire::log2_f64(f) } }

#[inline]
fn est_table_header_bits(nnz: usize) -> f64 {
    if nnz <= 1 { 16.0 }
    else if nnz <= MAX_SPARSE_MODEL_SYMS { (2.0 + 2.35 * (nnz as f64)) * 8.0 }
    else { (33.0 + 1.45 * (nnz as f64)) * 8.0 }
}

#[inline]
fn sum_xlog2x_8(vals: &[u64; 8], mask: u32) -> f64 {
    let mut s = 0.0f64;
    if (mask & 1) != 0 { s += x_log2_x(vals[0]); }
    if (mask & 2) != 0 { s += x_log2_x(vals[1]); }
    if (mask & 4) != 0 { s += x_log2_x(vals[2]); }
    if (mask & 8) != 0 { s += x_log2_x(vals[3]); }
    if (mask & 16) != 0 { s += x_log2_x(vals[4]); }
    if (mask & 32) != 0 { s += x_log2_x(vals[5]); }
    if (mask & 64) != 0 { s += x_log2_x(vals[6]); }
    if (mask & 128) != 0 { s += x_log2_x(vals[7]); }
    s
}

#[inline]
fn calc_hist_stats(counts: &[u64; 256]) -> (u64, usize, f64) {
    let (zeros, mut sum_cl, mut total, mut nnz) = ([0u64; 8], 0.0f64, 0u64, 0usize);
    let (mut blk, mut out, mut nz_mask) = ([0u64; 8], [0u64; 8], [0u32; 1]);
    let mut base = 0usize;
    while base < 256 {
        blk.copy_from_slice(&counts[base..base + 8]);
        add_u64_8_core(&blk, &zeros, &mut out, &mut nz_mask);
        let m = nz_mask[0];
        if m != 0 {
            nnz += m.count_ones() as usize;
            total += out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7];
            sum_cl += sum_xlog2x_8(&out, m);
        }
        base += 8;
    }
    let ent = if total <= 1 { 0.0 } else { (x_log2_x(total) - sum_cl).max(0.0) };
    (total, nnz, ent)
}

impl HistCluster {
    fn from_counts(counts: [u64; 256], member: usize) -> Self {
        let (total, nnz, entropy_bits) = calc_hist_stats(&counts);
        let mut members = [0u8; 256];
        members[0] = member as u8;
        Self { counts, nnz, total, entropy_bits, members, mem_len: 1, _pad: [0u64; 4] }
    }

    fn merge_from(&mut self, other: &Self) {
        let (mut a8, mut b8, mut out8, mut nz_mask) = ([0u64; 8], [0u64; 8], [0u64; 8], [0u32; 1]);
        let (mut nnz, mut sum_cl) = (0usize, 0.0f64);
        let mut base = 0usize;
        while base < 256 {
            a8.copy_from_slice(&self.counts[base..base + 8]);
            b8.copy_from_slice(&other.counts[base..base + 8]);
            add_u64_8_core(&a8, &b8, &mut out8, &mut nz_mask);
            self.counts[base..base + 8].copy_from_slice(&out8);
            let m = nz_mask[0];
            if m != 0 {
                nnz += m.count_ones() as usize;
                sum_cl += sum_xlog2x_8(&out8, m);
            }
            base += 8;
        }
        self.total += other.total;
        self.nnz = nnz;
        self.entropy_bits = if self.total <= 1 { 0.0 } else { (x_log2_x(self.total) - sum_cl).max(0.0) };
        let end = self.mem_len + other.mem_len;
        self.members[self.mem_len..end].copy_from_slice(&other.members[..other.mem_len]);
        self.mem_len = end;
    }
}

fn pair_mdl_delta(a: &HistCluster, b: &HistCluster) -> f64 {
    let (mut a8, mut b8, mut out8, mut nz_mask) = ([0u64; 8], [0u64; 8], [0u64; 8], [0u32; 1]);
    let (mut sum_cl, mut nnz_u) = (0.0f64, 0usize);
    let mut base = 0usize;
    while base < 256 {
        a8.copy_from_slice(&a.counts[base..base + 8]);
        b8.copy_from_slice(&b.counts[base..base + 8]);
        add_u64_8_core(&a8, &b8, &mut out8, &mut nz_mask);
        let m = nz_mask[0];
        if m != 0 {
            nnz_u += m.count_ones() as usize;
            sum_cl += sum_xlog2x_8(&out8, m);
        }
        base += 8;
    }
    let merged_h = (x_log2_x(a.total + b.total) - sum_cl).max(0.0);
    let jsd = (merged_h - a.entropy_bits - b.entropy_bits).max(0.0);
    let saved = est_table_header_bits(a.nnz) + est_table_header_bits(b.nnz) - est_table_header_bits(nnz_u);
    jsd - saved
}

#[inline]
fn find_min_row_ord(row: &[i64], start: usize, m: usize) -> (i64, usize) {
    let (mut best, mut blk) = ([ORD_F64_INF, start as i64], [ORD_F64_INF; 4]);
    let mut j = start;
    while j < m {
        let len = (m - j).min(4);
        blk = [ORD_F64_INF; 4];
        blk[..len].copy_from_slice(&row[j..j + len]);
        argmin_i64_4_core(&blk, j as u32, &mut best);
        j += 4;
    }
    (best[0], best[1] as usize)
}

#[inline]
fn find_min_dist_pair(dist: &[i64], stride: usize, m: usize) -> (i64, usize, usize) {
    let (mut best, mut bj_row) = ([ORD_F64_INF, 0i64], [1usize; 64]);
    let mut i = 0usize;
    while i + 1 < m {
        let mut rvals = [ORD_F64_INF; 4];
        let lim = (m - 1 - i).min(4);
        if lim > 0 {
            let (v, j) = find_min_row_ord(&dist[i * stride..i * stride + m], i + 1, m);
            rvals[0] = v;
            bj_row[i] = j;
        }
        if lim > 1 {
            let r1 = i + 1;
            let (v, j) = find_min_row_ord(&dist[r1 * stride..r1 * stride + m], r1 + 1, m);
            rvals[1] = v;
            bj_row[r1] = j;
        }
        if lim > 2 {
            let r2 = i + 2;
            let (v, j) = find_min_row_ord(&dist[r2 * stride..r2 * stride + m], r2 + 1, m);
            rvals[2] = v;
            bj_row[r2] = j;
        }
        if lim > 3 {
            let r3 = i + 3;
            let (v, j) = find_min_row_ord(&dist[r3 * stride..r3 * stride + m], r3 + 1, m);
            rvals[3] = v;
            bj_row[r3] = j;
        }
        argmin_i64_4_core(&rvals, i as u32, &mut best);
        i += 4;
    }
    let bi = best[1] as usize;
    (best[0], bi, bj_row[bi])
}

#[inline]
fn pair_mdl_bits(active: &[HistCluster], i: usize, j: usize) -> u64 {
    if j == i { 0u64 } else { pair_mdl_delta(&active[i], &active[j]).to_bits() }
}

#[inline]
fn store_dist_sym(dist: &mut [i64], stride: usize, i: usize, j: usize, d: i64) {
    if j == i { return; }
    let a = i.saturating_mul(stride).saturating_add(j);
    let b = j.saturating_mul(stride).saturating_add(i);
    if a < dist.len() && b < dist.len() {
        dist[a] = d;
        dist[b] = d;
    }
}

#[inline]
fn fill_dist_row(active: &[HistCluster], dist: &mut [i64], stride: usize, i: usize, start: usize) {
    let (m, mut bits, mut ords, mut j) = (active.len(), [0u64; 4], [0i64; 4], start);
    while j < m {
        let len = (m - j).min(4);
        bits = [0u64; 4];
        if len > 0 { bits[0] = pair_mdl_bits(active, i, j); }
        if len > 1 { bits[1] = pair_mdl_bits(active, i, j + 1); }
        if len > 2 { bits[2] = pair_mdl_bits(active, i, j + 2); }
        if len > 3 { bits[3] = pair_mdl_bits(active, i, j + 3); }
        f64_bits_to_ord_i64_4_core(&bits, &mut ords);
        if len > 0 { store_dist_sym(dist, stride, i, j, ords[0]); }
        if len > 1 { store_dist_sym(dist, stride, i, j + 1, ords[1]); }
        if len > 2 { store_dist_sym(dist, stride, i, j + 2, ords[2]); }
        if len > 3 { store_dist_sym(dist, stride, i, j + 3, ords[3]); }
        j += 4;
    }
}

#[inline]
fn copy_col_one(dist: &mut [i64], off: usize, bj: usize, last: usize) {
    let src = off.saturating_add(last);
    let dst = off.saturating_add(bj);
    if src < dist.len() && dst < dist.len() {
        dist[dst] = dist[src];
    }
}

#[inline]
fn copy_col_chunk8(dist: &mut [i64], offs: &[u64; 8], len: usize, bj: usize, last: usize) {
    if len > 0 { copy_col_one(dist, offs[0] as usize, bj, last); }
    if len > 1 { copy_col_one(dist, offs[1] as usize, bj, last); }
    if len > 2 { copy_col_one(dist, offs[2] as usize, bj, last); }
    if len > 3 { copy_col_one(dist, offs[3] as usize, bj, last); }
    if len > 4 { copy_col_one(dist, offs[4] as usize, bj, last); }
    if len > 5 { copy_col_one(dist, offs[5] as usize, bj, last); }
    if len > 6 { copy_col_one(dist, offs[6] as usize, bj, last); }
    if len > 7 { copy_col_one(dist, offs[7] as usize, bj, last); }
}

#[inline]
fn swap_dist_index(dist: &mut [i64], stride: usize, bj: usize, last: usize) {
    dist.copy_within(last * stride..last * stride + last, bj * stride);
    let (mut offs, mut row) = ([0u64; 8], 0usize);
    while row < last {
        let len = (last - row).min(8);
        strided_offsets8_core(row as u64, stride as u64, &mut offs);
        copy_col_chunk8(dist, &offs, len, bj, last);
        row += 8;
    }
}

#[inline]
fn nearest_seed_idx(seeds: &[HistCluster], item: &HistCluster) -> usize {
    let inf_bits = f64::INFINITY.to_bits();
    let (mut best, mut bits, mut ords, mut k) = ([ORD_F64_INF, 0i64], [inf_bits; 4], [0i64; 4], 0usize);
    while k < seeds.len() {
        let len = (seeds.len() - k).min(4);
        bits = [inf_bits; 4];
        if len > 0 { bits[0] = pair_mdl_delta(&seeds[k], item).to_bits(); }
        if len > 1 { bits[1] = pair_mdl_delta(&seeds[k + 1], item).to_bits(); }
        if len > 2 { bits[2] = pair_mdl_delta(&seeds[k + 2], item).to_bits(); }
        if len > 3 { bits[3] = pair_mdl_delta(&seeds[k + 3], item).to_bits(); }
        f64_bits_to_ord_i64_4_core(&bits, &mut ords);
        argmin_i64_4_core(&ords, k as u32, &mut best);
        k += 4;
    }
    best[1] as usize
}

#[inline]
fn assign_cluster_members(members: &[u8], cid: u8, map: &mut [u8; 256]) {
    for &s in members {
        map[usize::from(s)] = cid;
    }
}

impl ClusteredSocketRans {
    /// Fit an MDL-contracted `M* <= 32` cluster model set from `(syms, sockets)` (`n_sockets <= 256`).
    pub fn fit(syms: &[u8], sockets: &[u8], n_sockets: usize, scale: ScaleBits) -> Result<Self> {
        if syms.is_empty() || syms.len() != sockets.len() || !(1..=256).contains(&n_sockets) {
            return Err(Error::InvalidParameter);
        }
        if n_sockets < 256 {
            let (mut blk, mut bad, mut pos) = ([0u8; 8], [0u32; 1], 0usize);
            while pos < sockets.len() {
                let len = (sockets.len() - pos).min(8);
                blk = [0u8; 8];
                blk[..len].copy_from_slice(&sockets[pos..pos + len]);
                check_u8_lt8_core(&blk, n_sockets as u8, len as u32, &mut bad);
                pos += 8;
            }
            if bad[0] != 0 { return Err(Error::InvalidParameter); }
        }
        let (mut hists, mut totals) = (vec![[0u64; 256]; n_sockets], [0u64; 256]);
        for (&sym, &sock) in syms.iter().zip(sockets.iter()) {
            let s = usize::from(sock);
            hists[s][usize::from(sym)] += 1;
            totals[s] += 1;
        }
        let mut active: Vec<HistCluster> = Vec::with_capacity(n_sockets.min(PRE_CAP));
        let (zeros, mut t8, mut o8) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let (mut nz_mask, mut sb) = ([0u32; 1], 0usize);
        while sb < n_sockets {
            let take = (n_sockets - sb).min(8);
            t8 = [0u64; 8];
            t8[..take].copy_from_slice(&totals[sb..sb + take]);
            add_u64_8_core(&t8, &zeros, &mut o8, &mut nz_mask);
            let m = nz_mask[0];
            if m != 0 {
                if (m & 1) != 0 { active.push(HistCluster::from_counts(hists[sb], sb)); }
                if (m & 2) != 0 { active.push(HistCluster::from_counts(hists[sb + 1], sb + 1)); }
                if (m & 4) != 0 { active.push(HistCluster::from_counts(hists[sb + 2], sb + 2)); }
                if (m & 8) != 0 { active.push(HistCluster::from_counts(hists[sb + 3], sb + 3)); }
                if (m & 16) != 0 { active.push(HistCluster::from_counts(hists[sb + 4], sb + 4)); }
                if (m & 32) != 0 { active.push(HistCluster::from_counts(hists[sb + 5], sb + 5)); }
                if (m & 64) != 0 { active.push(HistCluster::from_counts(hists[sb + 6], sb + 6)); }
                if (m & 128) != 0 { active.push(HistCluster::from_counts(hists[sb + 7], sb + 7)); }
            }
            sb += 8;
        }
        if active.len() > PRE_CAP {
            active.sort_unstable_by(|a, b| b.total.cmp(&a.total));
            for item in active.split_off(PRE_CAP) {
                let bk = nearest_seed_idx(&active, &item);
                active[bk].merge_from(&item);
            }
        }
        let k_init = active.len();
        let mut dist = vec![ORD_F64_INF; k_init * k_init];
        for i in 0..k_init {
            fill_dist_row(&active, &mut dist, k_init, i, i + 1);
        }
        while active.len() > 1 {
            let m = active.len();
            let (bnet, bi, bj) = find_min_dist_pair(&dist, k_init, m);
            if m <= MAX_SOCKET_CLUSTERS && bnet >= 0 { break; }
            let merged = active.swap_remove(bj);
            let last = active.len();
            active[bi].merge_from(&merged);
            if bj < last { swap_dist_index(&mut dist, k_init, bj, last); }
            fill_dist_row(&active, &mut dist, k_init, bi, 0);
        }
        let (mut map, mut models) = ([0u8; 256], Vec::with_capacity(active.len()));
        for (cid, cluster) in active.iter().enumerate() {
            assign_cluster_members(&cluster.members[..cluster.mem_len], cid as u8, &mut map);
            models.push(RansModel::from_counts(&cluster.counts, scale)?);
        }
        Ok(Self { n_sockets, n_clusters: active.len(), scale, socket_to_cluster: map, models })
    }
}

/// Serialize `socket_to_cluster[0..n_sockets]` compactly.
pub(crate) fn write_socket_map(out: &mut Vec<u8>, n_sock: usize, n_cl: usize, map: &[u8; 256]) {
    out.extend_from_slice(&[(n_sock - 1) as u8, (n_cl - 1) as u8]);
    if n_cl == 1 { return; }
    if n_cl <= 16 {
        let (mut s16, mut p8, mut pos) = ([0u8; 16], [0u8; 8], 0usize);
        while pos < n_sock {
            let take = (n_sock - pos).min(16);
            s16 = [0u8; 16];
            s16[..take].copy_from_slice(&map[pos..pos + take]);
            pack_nibbles8_core(&s16, &mut p8);
            out.extend_from_slice(&p8[..take.div_ceil(2)]);
            pos += 16;
        }
    } else {
        out.extend_from_slice(&map[..n_sock]);
    }
}

/// Deserialize and validate `socket_to_cluster[0..n_sockets]`.
pub(crate) fn read_socket_map(reader: &mut Reader<'_>) -> Result<(usize, usize, [u8; 256])> {
    let (n_sock, n_cl) = (usize::from(reader.read_u8()?) + 1, usize::from(reader.read_u8()?) + 1);
    if n_cl > MAX_SOCKET_CLUSTERS { return Err(Error::CorruptProbabilityTable); }
    let mut map = [0u8; 256];
    if n_cl == 1 { return Ok((n_sock, n_cl, map)); }
    if n_cl <= 16 {
        let packed_len = n_sock.div_ceil(2);
        let packed = reader.read_bytes(packed_len)?;
        let (mut p2, mut u4_out, mut bad, mut pos) = ([0u8; 2], [0u8; 4], [0u32; 1], 0usize);
        while pos < n_sock {
            let take = (n_sock - pos).min(4);
            let b_off = pos >> 1;
            let b_len = take.div_ceil(2);
            p2 = [0u8; 2];
            p2[..b_len].copy_from_slice(&packed[b_off..b_off + b_len]);
            unpack_nibbles4_core(&p2, n_cl as u8, &mut u4_out, &mut bad);
            map[pos..pos + take].copy_from_slice(&u4_out[..take]);
            pos += 4;
        }
        if bad[0] != 0 { return Err(Error::CorruptProbabilityTable); }
        if (n_sock & 1) == 1 && (packed[packed_len - 1] >> 4) != 0 {
            return Err(Error::CorruptProbabilityTable);
        }
    } else {
        let raw = reader.read_bytes(n_sock)?;
        let (mut blk, mut bad, mut pos) = ([0u8; 8], [0u32; 1], 0usize);
        while pos < n_sock {
            let take = (n_sock - pos).min(8);
            blk = [0u8; 8];
            blk[..take].copy_from_slice(&raw[pos..pos + take]);
            check_u8_lt8_core(&blk, n_cl as u8, take as u32, &mut bad);
            map[pos..pos + take].copy_from_slice(&blk[..take]);
            pos += 8;
        }
        if bad[0] != 0 { return Err(Error::CorruptProbabilityTable); }
    }
    Ok((n_sock, n_cl, map))
}

/// Encode `syms` under caller-supplied causal `sockets` (`n_sockets <= 256`) into `BRS1`.
pub fn encode_socket_8way(
    syms: &[u8], sockets: &[u8], n_sockets: usize, scale: ScaleBits,
) -> Result<Vec<u8>> {
    let orig_len = u32::try_from(syms.len()).map_err(|_| Error::InvalidParameter)?;
    if syms.len() != sockets.len() || !(1..=256).contains(&n_sockets) {
        return Err(Error::InvalidParameter);
    }
    if syms.is_empty() {
        let mut out = Vec::with_capacity(14);
        write_framed_header(&mut out, &MAGIC_SOCKET_RANS, &[BRS1_MODE_RAW, 0], 0, &[]);
        return Ok(out);
    }
    let cl = ClusteredSocketRans::fit(syms, sockets, n_sockets, scale)?;
    let mut out = Vec::with_capacity(syms.len() / 2 + 256);
    let meta = [BRS1_MODE_SOCKET_CLUSTERED, scale as u8];
    write_framed_header(&mut out, &MAGIC_SOCKET_RANS, &meta, orig_len, syms);
    write_socket_map(&mut out, cl.n_sockets, cl.n_clusters, &cl.socket_to_cluster);
    for model in &cl.models { write_compact_model(model, &mut out); }
    encode_lanes_by::<8, _>(&mut out, syms.len(), cl.scale.bits(), |idx| {
        let cid = usize::from(cl.socket_to_cluster[usize::from(sockets[idx])]);
        &cl.models[cid % cl.models.len()].enc_table()[usize::from(syms[idx])]
    })?;
    Ok(out)
}

/// Decode a `BRS1` framed stream with caller-supplied `sockets` and explicit output limit.
pub fn decode_socket_8way_with_limit(wire: &[u8], sockets: &[u8], max_out: usize) -> Result<Vec<u8>> {
    decode_substream_socket_auto(wire, Some(sockets), max_out)
}

/// Decode a `BRS1` framed stream using [`DEFAULT_MAX_DECODE_BYTES`].
pub fn decode_socket_8way(wire: &[u8], sockets: &[u8]) -> Result<Vec<u8>> {
    decode_socket_8way_with_limit(wire, sockets, DEFAULT_MAX_DECODE_BYTES)
}

fn try_brs1(best: &mut Vec<u8>, meta: [u8; 2], orig_len: u32, syms: &[u8], payload: &[u8]) {
    if best.len() > 14 + payload.len() {
        let mut cand = Vec::with_capacity(14 + payload.len());
        write_framed_header(&mut cand, &MAGIC_SOCKET_RANS, &meta, orig_len, syms);
        cand.extend_from_slice(payload);
        *best = cand;
    }
}

fn encode_substream_socket_auto_into(
    syms: &[u8], sockets: Option<&[u8]>, n_sockets: usize, scale: ScaleBits, out: &mut Vec<u8>,
) -> Result<()> {
    let orig_len = u32::try_from(syms.len()).map_err(|_| Error::InvalidParameter)?;
    out.clear();
    if syms.is_empty() || syms.iter().all(|&b| b == syms[0]) {
        out.reserve(14);
        let meta = if syms.is_empty() { [BRS1_MODE_RAW, 0] } else { [BRS1_MODE_CONST, syms[0]] };
        write_framed_header(out, &MAGIC_SOCKET_RANS, &meta, orig_len, syms);
        return Ok(());
    }
    out.reserve(14 + syms.len());
    write_framed_header(out, &MAGIC_SOCKET_RANS, &[BRS1_MODE_RAW, 0], orig_len, syms);
    out.extend_from_slice(syms);

    if let Some(radix) = pack_radix_span(syms) {
        try_brs1(out, [BRS1_MODE_RADIX_SPAN, 0], orig_len, syms, &radix);
    }
    if syms.len() >= 16 {
        let r8 = encode_8way_with_scale(syms, scale)?;
        try_brs1(out, [BRS1_MODE_RANS8_SINGLE, scale as u8], orig_len, syms, &r8);
    }
    if syms.len() >= 128 {
        let b12 = ScaleBits::Bits12 as u8;
        let hi = encode_order1_8way(syms, ContextMap::HighNibble)?;
        try_brs1(out, [BRS1_MODE_RANS8_ORDER1_HI, b12], orig_len, syms, &hi);
        let lo = encode_order1_8way(syms, ContextMap::Low15)?;
        try_brs1(out, [BRS1_MODE_RANS8_ORDER1_LOW15, b12], orig_len, syms, &lo);
    }
    if let Some(sock) = sockets {
        if !(1..=256).contains(&n_sockets) || sock.len() != syms.len() {
            return Err(Error::InvalidParameter);
        }
        let cs = encode_socket_8way(syms, sock, n_sockets, scale)?;
        if out.len() > cs.len() { *out = cs; }
    }
    Ok(())
}

/// Auto-compete `Const`, `Raw`, `RadixSpan`, `Rans8`, `Order1`, and `ClusteredSocket8Way` into `BRS1`.
pub fn encode_substream_socket_auto(
    syms: &[u8], sockets: Option<&[u8]>, n_sockets: usize, scale: ScaleBits,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    encode_substream_socket_auto_into(syms, sockets, n_sockets, scale, &mut out)?;
    Ok(out)
}

/// Decode any `BRS1` frame produced by [`encode_substream_socket_auto`] or [`encode_socket_8way`].
pub fn decode_substream_socket_auto(wire: &[u8], sockets: Option<&[u8]>, max_out: usize) -> Result<Vec<u8>> {
    let mut reader = Reader::new(wire);
    expect_magic(&mut reader, &MAGIC_SOCKET_RANS)?;
    let (mode, aux) = (reader.read_u8()?, reader.read_u8()?);
    let (orig_u32, expected_crc) = (reader.read_u32_le()?, reader.read_u32_le()?);
    let orig_len = orig_u32 as usize;
    if orig_len > max_out { return Err(Error::OutputTooLarge); }
    let meta = [mode, aux];
    if orig_len == 0 {
        if mode != BRS1_MODE_RAW || aux != 0 { return Err(Error::UnsupportedFormat); }
        reader.finish()?;
        if framed_header_crc(&MAGIC_SOCKET_RANS, &meta, orig_u32, &[]) != expected_crc {
            return Err(Error::ChecksumMismatch);
        }
        return Ok(Vec::new());
    }
    let out = match mode {
        BRS1_MODE_RAW => {
            if aux != 0 { return Err(Error::UnsupportedFormat); }
            let raw = reader.read_bytes(orig_len)?;
            reader.finish()?;
            raw.to_vec()
        }
        BRS1_MODE_CONST => { reader.finish()?; vec![aux; orig_len] }
        BRS1_MODE_RADIX_SPAN => {
            if aux != 0 { return Err(Error::UnsupportedFormat); }
            let dec = unpack_radix_span(reader.read_rest(), orig_len)?;
            if dec.len() != orig_len { return Err(Error::CorruptState); }
            dec
        }
        BRS1_MODE_RANS8_SINGLE | BRS1_MODE_RANS8_ORDER1_HI | BRS1_MODE_RANS8_ORDER1_LOW15 => {
            let scale = ScaleBits::from_u8(aux)?;
            if mode != BRS1_MODE_RANS8_SINGLE && scale != ScaleBits::Bits12 {
                return Err(Error::UnsupportedFormat);
            }
            let payload = reader.read_rest();
            if payload.len() < 6 || payload[5] != scale as u8 { return Err(Error::UnsupportedFormat); }
            let mut dec = Vec::new();
            decode_with_limit_into(payload, orig_len, &mut dec)?;
            if dec.len() != orig_len { return Err(Error::CorruptState); }
            dec
        }
        BRS1_MODE_SOCKET_CLUSTERED => {
            let scale = ScaleBits::from_u8(aux)?;
            let sock = sockets.ok_or(Error::InvalidParameter)?;
            if sock.len() != orig_len { return Err(Error::InvalidParameter); }
            let (n_sock, n_cl, map) = read_socket_map(&mut reader)?;
            if n_sock < 256 {
                let (mut blk, mut bad, mut pos) = ([0u8; 8], [0u32; 1], 0usize);
                while pos < sock.len() {
                    let take = (sock.len() - pos).min(8);
                    blk = [0u8; 8];
                    blk[..take].copy_from_slice(&sock[pos..pos + take]);
                    check_u8_lt8_core(&blk, n_sock as u8, take as u32, &mut bad);
                    pos += 8;
                }
                if bad[0] != 0 { return Err(Error::InvalidParameter); }
            }
            let mut models = Vec::with_capacity(n_cl);
            for _ in 0..n_cl { models.push(read_compact_model(&mut reader, scale)?); }
            let (states, stream) = parse_shared_stream::<8>(&mut reader)?;
            let mut dec = vec![0u8; orig_len];
            match scale {
                ScaleBits::Bits12 => {
                    let mut luts = Vec::with_capacity(n_cl);
                    for m in &models { luts.push(m.lut_12().ok_or(Error::CorruptProbabilityTable)?); }
                    let n_l = luts.len();
                    decode_lanes_by::<8, u32, 4096, 12, _>(
                        |i| luts[usize::from(map[usize::from(sock[i])]) % n_l],
                        states, stream, &mut dec,
                    )?;
                }
                ScaleBits::Bits14 => {
                    let mut luts = Vec::with_capacity(n_cl);
                    for m in &models { luts.push(m.lut_14().ok_or(Error::CorruptProbabilityTable)?); }
                    let n_l = luts.len();
                    decode_lanes_by::<8, u64, 16384, 14, _>(
                        |i| luts[usize::from(map[usize::from(sock[i])]) % n_l],
                        states, stream, &mut dec,
                    )?;
                }
            }
            dec
        }
        _ => return Err(Error::UnsupportedFormat),
    };
    if framed_header_crc(&MAGIC_SOCKET_RANS, &meta, orig_u32, &out) != expected_crc {
        return Err(Error::ChecksumMismatch);
    }
    Ok(out)
}

/// Split `v` into `(token, extra_bits, nbits)` under `split_exp = 4` hybrid unsigned coding.
/// @domain v: 0..=4294967295
#[inline]
const fn hybrid_uint_split(v: u32) -> (u8, u32, u32) {
    let lz = v.leading_zeros();
    if v < 16 || lz > 27 { return (v as u8, 0, 0); }
    let msb = 31 - lz;
    let nbits = msb - 3;
    let mask = u32::MAX >> (32 - nbits);
    ((16 + ((msb - 4) << 3) + ((v >> nbits) & 7)) as u8, v & mask, nbits)
}

/// Reconstruct one `u32` from hybrid token `tok in 16..=239` and extra bit-window `bit_buf`.
/// @domain tok: 16..=239
#[inline]
const fn hybrid_uint_reconstruct_core(tok: u8, bit_buf: u64) -> (u32, u32) {
    let rel = (tok - 16) as u32;
    let nbits = (rel >> 3) + 1;
    let mant = rel & 7;
    let shift = 64 - nbits;
    let ex = (bit_buf & (u64::MAX >> shift)) as u32;
    (((8 | mant) << nbits) | ex, nbits)
}

fn crc_hybrid_u32(orig_len: u32, vals: &[u32]) -> u32 {
    let mut s = crc32_update(crc32_update(0xFFFF_FFFFu32, &MAGIC_HYBRID_UINT), &[4u8, 0u8]);
    s = crc32_update(s, &orig_len.to_le_bytes());
    let (mut blk, mut buf, mut pos) = ([0u32; 4], [0u8; 16], 0usize);
    while pos < vals.len() {
        let take = (vals.len() - pos).min(4);
        blk = [0u32; 4];
        blk[..take].copy_from_slice(&vals[pos..pos + take]);
        pack_u32_le_4_core(&blk, &mut buf);
        s = crc32_update(s, &buf[..take * 4]);
        pos += 4;
    }
    !s
}

/// Encode `vals: &[u32]` using `split_exp = 4` hybrid unsigned integer coding (`BRH1`).
pub fn encode_hybrid_uint_socket(vals: &[u32], sockets: &[u8], n_sockets: usize) -> Result<Vec<u8>> {
    let orig_len = u32::try_from(vals.len()).map_err(|_| Error::InvalidParameter)?;
    if vals.len() != sockets.len() || !(1..=256).contains(&n_sockets) {
        return Err(Error::InvalidParameter);
    }
    let (mut tokens, mut extra_bytes) = (Vec::with_capacity(vals.len()), Vec::with_capacity(vals.len()));
    let (mut bit_buf, mut bit_cnt, mut total_bits) = (0u64, 0u32, 0u64);
    let (mut dbuf, mut st) = ([0u8; 4], [0u64; 2]);
    for &v in vals {
        let (tok, extra, nbits) = hybrid_uint_split(v);
        tokens.push(tok);
        if nbits > 0 {
            bit_buf |= u64::from(extra) << bit_cnt;
            bit_cnt += nbits;
            total_bits += u64::from(nbits);
            if bit_cnt >= 8 {
                drain_bits4_core(bit_buf, bit_cnt, &mut dbuf, &mut st);
                bit_buf = st[0];
                bit_cnt = (st[1] & 0xFFFF_FFFF) as u32;
                let emitted = (st[1] >> 32) as usize;
                extra_bytes.extend_from_slice(&dbuf[..emitted]);
            }
        }
    }
    if bit_cnt > 0 { extra_bytes.push((bit_buf & 0xFF) as u8); }
    let tok_wire = encode_substream_socket_auto(&tokens, Some(sockets), n_sockets, ScaleBits::Bits14)?;
    let extra_bits_u32 = u32::try_from(total_bits).map_err(|_| Error::InvalidParameter)?;
    let crc = crc_hybrid_u32(orig_len, vals);
    let mut out = Vec::with_capacity(24 + tok_wire.len() + extra_bytes.len());
    out.extend_from_slice(&MAGIC_HYBRID_UINT);
    out.extend_from_slice(&[4u8, 0u8]);
    out.extend_from_slice(&orig_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    write_varint_u32(&mut out, extra_bits_u32);
    write_substream(&mut out, &tok_wire)?;
    write_substream(&mut out, &extra_bytes)?;
    Ok(out)
}

/// Decode a `BRH1` hybrid unsigned integer frame with caller-supplied causal `sockets`.
pub fn decode_hybrid_uint_socket(wire: &[u8], sockets: &[u8], max_out: usize) -> Result<Vec<u32>> {
    let mut r = Reader::new(wire);
    expect_magic(&mut r, &MAGIC_HYBRID_UINT)?;
    if r.read_u8()? != 4 || r.read_u8()? != 0 { return Err(Error::UnsupportedFormat); }
    let (orig_u32, expected_crc) = (r.read_u32_le()?, r.read_u32_le()?);
    let orig_len = orig_u32 as usize;
    if orig_len > max_out { return Err(Error::OutputTooLarge); }
    if sockets.len() != orig_len { return Err(Error::InvalidParameter); }
    let declared_bits = u64::from(r.read_varint_u32()?);
    let (tok_wire, extra) = (r.read_substream()?, r.read_substream()?);
    r.finish()?;
    let tokens = decode_substream_socket_auto(tok_wire, Some(sockets), orig_len)?;
    if tokens.len() != orig_len || extra.len() != declared_bits.div_ceil(8) as usize {
        return Err(Error::CorruptState);
    }
    let mut out = Vec::with_capacity(orig_len);
    let (mut bpos, mut bit_buf, mut bit_cnt, mut consumed) = (0usize, 0u64, 0u32, 0u64);
    let (mut rbuf, mut word) = ([0u8; 4], [0u64; 1]);
    for &tok in &tokens {
        let val = if tok < 16 {
            u32::from(tok)
        } else if tok <= 239 {
            let need = (u32::from(tok - 16) >> 3) + 1;
            if bit_cnt < need {
                let nb = (need - bit_cnt).div_ceil(8) as usize;
                if bpos + nb > extra.len() { return Err(Error::TruncatedStream); }
                rbuf = [0u8; 4];
                rbuf[..nb].copy_from_slice(&extra[bpos..bpos + nb]);
                pack_le_bytes4_core(&rbuf, &mut word);
                bit_buf |= word[0] << bit_cnt;
                bit_cnt += (nb as u32) * 8;
                bpos += nb;
            }
            let (v, nbits) = hybrid_uint_reconstruct_core(tok, bit_buf);
            bit_buf >>= nbits;
            bit_cnt -= nbits;
            consumed += u64::from(nbits);
            v
        } else {
            return Err(Error::CorruptState);
        };
        out.push(val);
    }
    if consumed != declared_bits || bpos != extra.len() || bit_buf != 0 { return Err(Error::CorruptState); }
    if crc_hybrid_u32(orig_u32, &out) != expected_crc { return Err(Error::ChecksumMismatch); }
    Ok(out)
}

#[inline]
fn push_u16_esc_if(u: u16, esc: &mut Vec<u8>) {
    if u >= 255 { esc.extend_from_slice(&u.to_le_bytes()); }
}

fn split_u16_esc_into(vals: &[u16], lo: &mut Vec<u8>, esc: &mut Vec<u8>) {
    lo.clear();
    esc.clear();
    lo.reserve(vals.len());
    let (mut blk, mut lo8, mut cnt, mut pos) = ([0u16; 8], [0u8; 8], [0u32; 1], 0usize);
    while pos < vals.len() {
        let take = (vals.len() - pos).min(8);
        blk = [0u16; 8];
        blk[..take].copy_from_slice(&vals[pos..pos + take]);
        split_u16_esc8_core(&blk, &mut lo8, &mut cnt);
        lo.extend_from_slice(&lo8[..take]);
        if cnt[0] > 0 {
            push_u16_esc_if(blk[0], esc); push_u16_esc_if(blk[1], esc);
            push_u16_esc_if(blk[2], esc); push_u16_esc_if(blk[3], esc);
            push_u16_esc_if(blk[4], esc); push_u16_esc_if(blk[5], esc);
            push_u16_esc_if(blk[6], esc); push_u16_esc_if(blk[7], esc);
        }
        pos += 8;
    }
}

fn split_i16_zz_esc_into(vals: &[i16], lo: &mut Vec<u8>, esc: &mut Vec<u8>) {
    lo.clear();
    esc.clear();
    lo.reserve(vals.len());
    let (mut blk, mut lo8, mut cnt, mut pos) = ([0i16; 8], [0u8; 8], [0u32; 1], 0usize);
    while pos < vals.len() {
        let take = (vals.len() - pos).min(8);
        blk = [0i16; 8];
        blk[..take].copy_from_slice(&vals[pos..pos + take]);
        split_i16_zz_esc8_core(&blk, &mut lo8, &mut cnt);
        lo.extend_from_slice(&lo8[..take]);
        if cnt[0] > 0 {
            push_u16_esc_if(zigzag_encode_i16(blk[0]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[1]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[2]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[3]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[4]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[5]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[6]), esc);
            push_u16_esc_if(zigzag_encode_i16(blk[7]), esc);
        }
        pos += 8;
    }
}

#[inline]
fn read_esc_u16(esc: &[u8], pos: &mut usize) -> Result<u16> {
    let Some(&[b0, b1]) = esc.get(*pos..*pos + 2) else { return Err(Error::CorruptResidualBlock); };
    *pos += 2;
    let val = u16::from_le_bytes([b0, b1]);
    if val < 255 { Err(Error::CorruptResidualBlock) } else { Ok(val) }
}

#[inline]
fn patch_esc_lane(b: u8, slot: &mut u16, esc: &[u8], pos: &mut usize) -> Result<()> {
    if b == 255 { *slot = read_esc_u16(esc, pos)?; }
    Ok(())
}

fn join_u16_esc(lo: &[u8], esc: &[u8]) -> Result<Vec<u16>> {
    let (mut out, mut pos, mut idx) = (Vec::with_capacity(lo.len()), 0usize, 0usize);
    let (mut b8, mut o8, mut has_esc) = ([0u8; 8], [0u16; 8], [0u32; 1]);
    while idx < lo.len() {
        let take = (lo.len() - idx).min(8);
        b8 = [0u8; 8];
        b8[..take].copy_from_slice(&lo[idx..idx + take]);
        join_u16_fast8_core(&b8, &mut o8, &mut has_esc);
        if has_esc[0] != 0 {
            patch_esc_lane(b8[0], &mut o8[0], esc, &mut pos)?;
            patch_esc_lane(b8[1], &mut o8[1], esc, &mut pos)?;
            patch_esc_lane(b8[2], &mut o8[2], esc, &mut pos)?;
            patch_esc_lane(b8[3], &mut o8[3], esc, &mut pos)?;
            patch_esc_lane(b8[4], &mut o8[4], esc, &mut pos)?;
            patch_esc_lane(b8[5], &mut o8[5], esc, &mut pos)?;
            patch_esc_lane(b8[6], &mut o8[6], esc, &mut pos)?;
            patch_esc_lane(b8[7], &mut o8[7], esc, &mut pos)?;
        }
        out.extend_from_slice(&o8[..take]);
        idx += 8;
    }
    if pos != esc.len() { Err(Error::CorruptResidualBlock) } else { Ok(out) }
}

fn sum_u16_checked(vals: &[u16]) -> u64 {
    let (mut blk, mut acc, mut pos) = ([0u16; 8], [0u64; 1], 0usize);
    while pos < vals.len() {
        let take = (vals.len() - pos).min(8);
        blk = [0u16; 8];
        blk[..take].copy_from_slice(&vals[pos..pos + take]);
        sum_u16_8_core(&blk, &mut acc);
        pos += 8;
    }
    acc[0]
}

fn decode_zigzag_levels(raw: &[u16]) -> Vec<i16> {
    let mut out = Vec::with_capacity(raw.len());
    let (mut s8, mut d8, mut pos) = ([0u16; 8], [0i16; 8], 0usize);
    while pos < raw.len() {
        let take = (raw.len() - pos).min(8);
        s8 = [0u16; 8];
        s8[..take].copy_from_slice(&raw[pos..pos + take]);
        zigzag_decode_u16_8_core(&s8, &mut d8);
        out.extend_from_slice(&d8[..take]);
        pos += 8;
    }
    out
}

fn crc_u16_slice(mut s: u32, vals: &[u16]) -> u32 {
    let (mut blk, mut buf, mut pos) = ([0u16; 8], [0u8; 16], 0usize);
    while pos < vals.len() {
        let take = (vals.len() - pos).min(8);
        blk = [0u16; 8];
        blk[..take].copy_from_slice(&vals[pos..pos + take]);
        pack_u16_le_8_core(&blk, &mut buf);
        s = crc32_update(s, &buf[..take * 2]);
        pos += 8;
    }
    s
}

#[inline]
fn i16_chunk_to_u16_8(s: &[i16; 8]) -> [u16; 8] {
    [
        s[0] as u16, s[1] as u16, s[2] as u16, s[3] as u16,
        s[4] as u16, s[5] as u16, s[6] as u16, s[7] as u16,
    ]
}

fn crc_sparse_runs(meta: &[u8; 4], num_blocks: u32, nnz: &[u16], gaps: &[u16], levels: &[i16]) -> u32 {
    let mut s = crc32_update(crc32_update(0xFFFF_FFFFu32, &MAGIC_SPARSE_RUNS), meta);
    s = crc32_update(s, &num_blocks.to_le_bytes());
    s = crc_u16_slice(s, nnz);
    s = crc_u16_slice(s, gaps);
    let (mut s8, mut buf, mut pos) = ([0i16; 8], [0u8; 16], 0usize);
    while pos < levels.len() {
        let take = (levels.len() - pos).min(8);
        s8 = [0i16; 8];
        s8[..take].copy_from_slice(&levels[pos..pos + take]);
        let u8_blk = i16_chunk_to_u16_8(&s8);
        pack_u16_le_8_core(&u8_blk, &mut buf);
        s = crc32_update(s, &buf[..take * 2]);
        pos += 8;
    }
    !s
}

/// Encode block-agnostic sparse run-level triples `(block_nnz, gaps, levels)` into `BRR1`.
pub fn encode_sparse_runs_8way(block_nnz: &[u16], gaps: &[u16], levels: &[i16]) -> Result<Vec<u8>> {
    if gaps.len() != levels.len() { return Err(Error::InvalidParameter); }
    if sum_u16_checked(block_nnz) != gaps.len() as u64 { return Err(Error::InvalidParameter); }
    let num_b = u32::try_from(block_nnz.len()).map_err(|_| Error::InvalidParameter)?;
    let tot_n = u32::try_from(gaps.len()).map_err(|_| Error::InvalidParameter)?;
    let (mut nnz_lo, mut nnz_esc, mut gap_lo, mut gap_esc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut lvl_lo, mut lvl_esc) = (Vec::new(), Vec::new());
    split_u16_esc_into(block_nnz, &mut nnz_lo, &mut nnz_esc);
    split_u16_esc_into(gaps, &mut gap_lo, &mut gap_esc);
    split_i16_zz_esc_into(levels, &mut lvl_lo, &mut lvl_esc);

    let (mut w0, mut w1, mut w2) = (Vec::new(), Vec::new(), Vec::new());
    let (mut w3, mut w4, mut w5) = (Vec::new(), Vec::new(), Vec::new());
    encode_substream_socket_auto_into(&nnz_lo, None, 1, ScaleBits::Bits12, &mut w0)?;
    encode_substream_socket_auto_into(&nnz_esc, None, 1, ScaleBits::Bits12, &mut w1)?;
    encode_substream_socket_auto_into(&gap_lo, None, 1, ScaleBits::Bits12, &mut w2)?;
    encode_substream_socket_auto_into(&gap_esc, None, 1, ScaleBits::Bits12, &mut w3)?;
    encode_substream_socket_auto_into(&lvl_lo, None, 1, ScaleBits::Bits12, &mut w4)?;
    encode_substream_socket_auto_into(&lvl_esc, None, 1, ScaleBits::Bits12, &mut w5)?;
    let cap = 32 + w0.len() + w1.len() + w2.len() + w3.len() + w4.len() + w5.len();
    let meta = tot_n.to_le_bytes();
    let crc = crc_sparse_runs(&meta, num_b, block_nnz, gaps, levels);
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&MAGIC_SPARSE_RUNS);
    out.extend_from_slice(&meta);
    out.extend_from_slice(&num_b.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    write_substream(&mut out, &w0)?;
    write_substream(&mut out, &w1)?;
    write_substream(&mut out, &w2)?;
    write_substream(&mut out, &w3)?;
    write_substream(&mut out, &w4)?;
    write_substream(&mut out, &w5)?;
    Ok(out)
}

/// Decode a `BRR1` sparse run-level frame, enforcing `max_blocks` and `max_nnz` ceilings.
pub fn decode_sparse_runs_8way(
    wire: &[u8], max_blocks: usize, max_nnz: usize,
) -> Result<(Vec<u16>, Vec<u16>, Vec<i16>)> {
    let mut r = Reader::new(wire);
    expect_magic(&mut r, &MAGIC_SPARSE_RUNS)?;
    let mb = r.read_bytes(4)?;
    let meta = [mb[0], mb[1], mb[2], mb[3]];
    let total_nnz = u32::from_le_bytes(meta) as usize;
    let (num_b_u32, expected_crc) = (r.read_u32_le()?, r.read_u32_le()?);
    let num_b = num_b_u32 as usize;
    if num_b > max_blocks || total_nnz > max_nnz { return Err(Error::OutputTooLarge); }
    let (nb2, tn2) = (num_b.saturating_mul(2), total_nnz.saturating_mul(2));
    let d0 = decode_substream_socket_auto(r.read_substream()?, None, num_b)?;
    let d1 = decode_substream_socket_auto(r.read_substream()?, None, nb2)?;
    let d2 = decode_substream_socket_auto(r.read_substream()?, None, total_nnz)?;
    let d3 = decode_substream_socket_auto(r.read_substream()?, None, tn2)?;
    let d4 = decode_substream_socket_auto(r.read_substream()?, None, total_nnz)?;
    let d5 = decode_substream_socket_auto(r.read_substream()?, None, tn2)?;
    r.finish()?;
    if d0.len() != num_b || d2.len() != total_nnz || d4.len() != total_nnz {
        return Err(Error::CorruptResidualBlock);
    }
    let block_nnz = join_u16_esc(&d0, &d1)?;
    if sum_u16_checked(&block_nnz) != total_nnz as u64 { return Err(Error::CorruptResidualBlock); }
    let gaps = join_u16_esc(&d2, &d3)?;
    let levels_u16 = join_u16_esc(&d4, &d5)?;
    let levels = decode_zigzag_levels(&levels_u16);
    if crc_sparse_runs(&meta, num_b_u32, &block_nnz, &gaps, &levels) != expected_crc {
        return Err(Error::ChecksumMismatch);
    }
    Ok((block_nnz, gaps, levels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brs1_rejects_mismatched_outer_aux_scale_even_with_valid_crc() {
        let data: Vec<u8> = (0..256).map(|i| ((i * 7) & 31) as u8).collect();
        let e14 = encode_8way_with_scale(&data, ScaleBits::Bits14).expect("e14");
        let o1 = encode_order1_8way(&data, ContextMap::HighNibble).expect("o1");
        for (meta, inner) in [
            ([BRS1_MODE_RANS8_SINGLE, ScaleBits::Bits12 as u8], e14),
            ([BRS1_MODE_RANS8_ORDER1_HI, ScaleBits::Bits14 as u8], o1),
        ] {
            let mut forged = Vec::new();
            write_framed_header(&mut forged, &MAGIC_SOCKET_RANS, &meta, data.len() as u32, &data);
            forged.extend_from_slice(&inner);
            let res = decode_substream_socket_auto(&forged, None, data.len());
            assert_eq!(res, Err(Error::UnsupportedFormat));
        }
    }
}
