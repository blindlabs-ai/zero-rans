//! Shared wire framing, varint encoding, error types, and IEEE 802.3 CRC-32.

use alloc::vec::Vec;
use core::fmt;

/// Pure-`core` `log2(x)` for positive finite `f64` (`< 1e-12` error via `atanh` series).
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    if !(x > 0.0) || !x.is_finite() { return 0.0; }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let poly = 1.0 + z2 * (1.0 / 3.0 + z2 * (1.0 / 5.0 + z2 * (1.0 / 7.0
        + z2 * (1.0 / 9.0 + z2 * (1.0 / 11.0)))));
    (exp as f64) + (2.0 * z * poly) * core::f64::consts::LOG2_E
}

/// Pure-`core` `log10(x)` for positive finite `f64`.
#[inline]
pub(crate) fn log10_f64(x: f64) -> f64 { log2_f64(x) * core::f64::consts::LOG10_2 }

/// Pure-`core` round-to-nearest for bounded `f64` values.
#[inline]
pub(crate) fn round_f64(x: f64) -> f64 {
    if x >= 0.0 { (x + 0.5) as i64 as f64 } else { (x - 0.5) as i64 as f64 }
}

/// Default upper bound (256 MiB) on decoded output size to prevent allocation bombs.
pub const DEFAULT_MAX_DECODE_BYTES: usize = 256 * 1024 * 1024;

/// Single bit-step of IEEE 802.3 reversed CRC-32 polynomial division.
/// @domain crc: 0..=4294967295
#[inline]
const fn crc32_bit_step(crc: u32) -> u32 {
    if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 }
}

/// Compute 8 bit-steps of IEEE 802.3 reversed CRC-32 polynomial division for one byte.
/// @domain byte: 0..=255
#[inline]
const fn crc32_byte_bits(byte: u32) -> u32 {
    let c0 = crc32_bit_step(byte);
    let c1 = crc32_bit_step(c0);
    let c2 = crc32_bit_step(c1);
    let c3 = crc32_bit_step(c2);
    let c4 = crc32_bit_step(c3);
    let c5 = crc32_bit_step(c4);
    let c6 = crc32_bit_step(c5);
    crc32_bit_step(c6)
}

/// One table-chaining step for slice-by-8 CRC-32 LUT construction.
/// @domain prev: 0..=4294967295, t0: 0..=4294967295
#[inline]
const fn crc32_table_chain(prev: u32, t0: u32) -> u32 { (prev >> 8) ^ t0 }

const fn build_crc32_tables() -> [u32; 2048] {
    let mut t = [0u32; 2048];
    let mut i = 0usize;
    while i < 256 {
        t[i] = crc32_byte_bits(i as u32);
        i += 1;
    }
    let mut idx = 0usize;
    while idx < 1792 {
        let prev = t[idx];
        t[idx + 256] = crc32_table_chain(prev, t[(prev & 0xFF) as usize]);
        idx += 1;
    }
    t
}

static CRC32_TABLES: [u32; 2048] = build_crc32_tables();

/// Advance inverted IEEE 802.3 CRC-32 accumulator by 64 bytes (4x 16-byte unrolled slice-by-8).
#[inline(always)]
fn crc32_slice8_x8_step(chunk: &[u8; 64], lut: &[u32; 2048], state: &mut [u32; 1]) {
    let mut crc = state[0];
    for k in 0..4usize {
        let b0 = k * 16;
        let w0 = (chunk[b0] as u32)
            | ((chunk[b0 + 1] as u32) << 8)
            | ((chunk[b0 + 2] as u32) << 16)
            | ((chunk[b0 + 3] as u32) << 24);
        let w1 = (chunk[b0 + 4] as u32)
            | ((chunk[b0 + 5] as u32) << 8)
            | ((chunk[b0 + 6] as u32) << 16)
            | ((chunk[b0 + 7] as u32) << 24);
        let lo0 = crc ^ w0;
        crc = lut[1792 + ((lo0 & 255) as usize)]
            ^ lut[1536 + (((lo0 >> 8) & 255) as usize)]
            ^ lut[1280 + (((lo0 >> 16) & 255) as usize)]
            ^ lut[1024 + (((lo0 >> 24) & 255) as usize)]
            ^ lut[768 + ((w1 & 255) as usize)]
            ^ lut[512 + (((w1 >> 8) & 255) as usize)]
            ^ lut[256 + (((w1 >> 16) & 255) as usize)]
            ^ lut[((w1 >> 24) & 255) as usize];
        let b1 = b0 + 8;
        let w2 = (chunk[b1] as u32)
            | ((chunk[b1 + 1] as u32) << 8)
            | ((chunk[b1 + 2] as u32) << 16)
            | ((chunk[b1 + 3] as u32) << 24);
        let w3 = (chunk[b1 + 4] as u32)
            | ((chunk[b1 + 5] as u32) << 8)
            | ((chunk[b1 + 6] as u32) << 16)
            | ((chunk[b1 + 7] as u32) << 24);
        let lo1 = crc ^ w2;
        crc = lut[1792 + ((lo1 & 255) as usize)]
            ^ lut[1536 + (((lo1 >> 8) & 255) as usize)]
            ^ lut[1280 + (((lo1 >> 16) & 255) as usize)]
            ^ lut[1024 + (((lo1 >> 24) & 255) as usize)]
            ^ lut[768 + ((w3 & 255) as usize)]
            ^ lut[512 + (((w3 >> 8) & 255) as usize)]
            ^ lut[256 + (((w3 >> 16) & 255) as usize)]
            ^ lut[((w3 >> 24) & 255) as usize];
    }
    state[0] = crc;
}

/// Advance inverted IEEE 802.3 CRC-32 accumulator by 8 bytes using flat slice-by-8 LUT.
#[inline(always)]
fn crc32_slice8_step(chunk: &[u8; 8], lut: &[u32; 2048], state: &mut [u32; 1]) {
    let w0 = (chunk[0] as u32)
        | ((chunk[1] as u32) << 8)
        | ((chunk[2] as u32) << 16)
        | ((chunk[3] as u32) << 24);
    let w1 = (chunk[4] as u32)
        | ((chunk[5] as u32) << 8)
        | ((chunk[6] as u32) << 16)
        | ((chunk[7] as u32) << 24);
    let lo = state[0] ^ w0;
    let hi = w1;
    state[0] = lut[1792 + ((lo & 255) as usize)]
        ^ lut[1536 + (((lo >> 8) & 255) as usize)]
        ^ lut[1280 + (((lo >> 16) & 255) as usize)]
        ^ lut[1024 + (((lo >> 24) & 255) as usize)]
        ^ lut[768 + ((hi & 255) as usize)]
        ^ lut[512 + (((hi >> 8) & 255) as usize)]
        ^ lut[256 + (((hi >> 16) & 255) as usize)]
        ^ lut[((hi >> 24) & 255) as usize];
}

/// Advance inverted IEEE 802.3 CRC-32 accumulator by `len` tail bytes (`0..=8`).
/// @domain len: 0..=8
#[inline(always)]
fn crc32_tail8_step(bytes: &[u8; 8], len: u32, lut: &[u32; 2048], state: &mut [u32; 1]) {
    let mut crc = state[0];
    for k in 0..8usize {
        if (k as u32) < len {
            let b = bytes[k] as u32;
            crc = (crc >> 8) ^ lut[((crc ^ b) & 255) as usize];
        } else {
            crc = crc;
        }
    }
    state[0] = crc;
}

/// Update a running inverted IEEE 802.3 CRC-32 accumulator (slice-by-8, zero unsafe).
#[inline]
pub(crate) fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut chunks64 = data.chunks_exact(64);
    let mut st = [crc];
    for c in chunks64.by_ref() {
        let mut blk = [0u8; 64];
        blk.copy_from_slice(c);
        crc32_slice8_x8_step(&blk, &CRC32_TABLES, &mut st);
    }
    let mut chunks8 = chunks64.remainder().chunks_exact(8);
    for c in chunks8.by_ref() {
        let mut blk = [0u8; 8];
        blk.copy_from_slice(c);
        crc32_slice8_step(&blk, &CRC32_TABLES, &mut st);
    }
    let rem = chunks8.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        crc32_tail8_step(&tail, rem.len() as u32, &CRC32_TABLES, &mut st);
    }
    st[0]
}

/// Compute standard IEEE 802.3 CRC-32 (slice-by-8, zero unsafe).
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 { !crc32_update(0xFFFF_FFFFu32, data) }

/// Compute IEEE 802.3 CRC-32 over `[magic(4), meta..., orig_len_le(4)] || data`.
#[inline] #[must_use]
pub(crate) fn framed_header_crc(magic: &[u8; 4], meta: &[u8], orig_len: u32, data: &[u8]) -> u32 {
    let s = crc32_update(crc32_update(0xFFFF_FFFFu32, magic), meta);
    !crc32_update(crc32_update(s, &orig_len.to_le_bytes()), data)
}

/// Write `[magic(4), meta..., orig_len_le(4), crc32_le(4)]` with header-chained CRC-32.
#[inline]
pub(crate) fn write_framed_header(
    out: &mut Vec<u8>, magic: &[u8; 4], meta: &[u8], orig_len: u32, data: &[u8],
) {
    let crc = framed_header_crc(magic, meta, orig_len, data);
    out.extend_from_slice(magic);
    out.extend_from_slice(meta);
    out.extend_from_slice(&orig_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
}

/// Errors returned by `zero-rans` encoders and decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    #[doc = "Stream magic header bytes did not match expected format."] InvalidMagic,
    #[doc = "Stream version or mode flag is unsupported."] UnsupportedFormat,
    #[doc = "Input ended unexpectedly before all required fields were read."] TruncatedStream,
    #[doc = "Trailing unconsumed bytes remained at the end of a framed stream."] TrailingBytes,
    #[doc = "Probability table counts or normalized sums failed validation."] CorruptProbabilityTable,
    #[doc = "rANS state failed range or terminal-state normalization verification."] CorruptState,
    #[doc = "Caller supplied an invalid configuration parameter or buffer length."] InvalidParameter,
    #[doc = "Decoded payload failed IEEE CRC-32 integrity verification."] ChecksumMismatch,
    #[doc = "Declared or decoded output exceeds the configured safety limit."] OutputTooLarge,
    #[doc = "LZ back-reference offset or match length was out of bounds."] CorruptLzStream,
    #[doc = "Video residual run/level stream violated block bounds or coding."] CorruptResidualBlock,
    #[doc = "Video frame dimensions failed even-4:2:0 or maximum safety validation."] InvalidDimensions,
    #[doc = "Inter-frame reference CRC-32 did not match decoder state."] ReferenceMismatch,
    #[doc = "Framed video packet (BVF1) failed syntax, header, or substream validation."] CorruptVideoFrame,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidMagic => "invalid stream magic header",
            Self::UnsupportedFormat => "unsupported format version or flags",
            Self::TruncatedStream => "unexpected end of compressed stream",
            Self::TrailingBytes => "unexpected trailing bytes in compressed stream",
            Self::CorruptProbabilityTable => "corrupt rANS probability table",
            Self::CorruptState => "corrupt rANS state refill or terminal state",
            Self::InvalidParameter => "invalid encoder or decoder parameter",
            Self::ChecksumMismatch => "decoded payload CRC-32 checksum mismatch",
            Self::OutputTooLarge => "declared output length exceeds decode limit",
            Self::CorruptLzStream => "corrupt split-stream LZ packet or offset",
            Self::CorruptResidualBlock => "corrupt transform residual block stream",
            Self::InvalidDimensions => "invalid or unsupported YUV420 frame dimensions",
            Self::ReferenceMismatch => "inter-frame reference digest mismatch",
            Self::CorruptVideoFrame => "corrupt BVF1 framed video packet",
        })
    }
}

impl core::error::Error for Error {}

/// Result alias for `zero-rans` fallible operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Unpack 4 LEB128 payload lanes shifted by `(step0 + k) * 7` (`out[k] = (chunk[k] & 0x7F) << sh`).
/// @domain step0: 0..=8
#[inline]
fn unpack_varint_lanes4_core(chunk: &[u8; 4], step0: u32, out: &mut [u64; 4]) {
    for k in 0..4usize {
        let sh = ((step0 + (k as u32)) * 7) & 63;
        out[k] = ((chunk[k] & 0x7F) as u64) << sh;
    }
}

/// Classify a single LEB128 byte at index `cur` (`0`: continue, `1`: finish, `2`: corrupt).
/// @domain b: 0..=255, cur: 0..=11, max_b: 5..=10, top: 0..=255
#[inline]
const fn varint_byte_status(b: u32, cur: u32, max_b: u32, top: u32) -> u32 {
    if cur >= max_b {
        2
    } else if (cur + 1 == max_b && (b & top) != 0) || (cur > 0 && b == 0) {
        2
    } else if (b & 0x80) == 0 {
        1
    } else {
        0
    }
}

/// Reduce 4 per-lane LEB128 status codes into `[consumed, status]` (`0` cont, `1` done, `2` corrupt).
/// @domain take: 1..=4
#[inline]
fn reduce_varint_status4_core(st: &[u32; 4], take: u32, out: &mut [u32; 2]) {
    let mut consumed = 0u32;
    let mut status = 0u32;
    for k in 0..4usize {
        let active = (status == 0) & ((k as u32) < take);
        let s = st[k];
        if active {
            consumed += if s == 2 { 0u32 } else { 1u32 };
            status = s;
        }
    }
    out[0] = consumed;
    out[1] = status;
}

/// Accumulate `count` (`0..=4`) pre-shifted LEB128 lanes into `acc[0]`.
/// @domain count: 0..=4
#[inline]
fn fold_varint_lanes4_core(lanes: &[u64; 4], count: u32, acc: &mut [u64; 1]) {
    let mut v = acc[0];
    for k in 0..4usize {
        if (k as u32) < count {
            v |= lanes[k];
        }
    }
    acc[0] = v;
}

#[inline]
fn read_varint_step4<const MAX_B: usize, const TOP: u8>(
    data: &[u8], pos: &mut usize, step: usize, acc: &mut [u64; 1],
) -> Result<bool> {
    if step >= MAX_B { return Err(Error::CorruptState); }
    let take = data.len().saturating_sub(*pos).min(4);
    if take == 0 { return Err(Error::TruncatedStream); }
    let mut chunk = [0u8; 4];
    chunk[..take].copy_from_slice(&data[*pos..*pos + take]);
    let mut lanes = [0u64; 4];
    unpack_varint_lanes4_core(&chunk, step as u32, &mut lanes);
    let (su, mb, tp) = (step as u32, MAX_B as u32, u32::from(TOP));
    let st4 = [
        varint_byte_status(u32::from(chunk[0]), su, mb, tp),
        varint_byte_status(u32::from(chunk[1]), su + 1, mb, tp),
        varint_byte_status(u32::from(chunk[2]), su + 2, mb, tp),
        varint_byte_status(u32::from(chunk[3]), su + 3, mb, tp),
    ];
    let mut st = [0u32; 2];
    reduce_varint_status4_core(&st4, take as u32, &mut st);
    if st[1] == 2 { return Err(Error::CorruptState); }
    *pos = pos.checked_add(st[0] as usize).ok_or(Error::TruncatedStream)?;
    fold_varint_lanes4_core(&lanes, st[0], acc);
    Ok(st[1] == 1)
}

#[inline]
fn read_varint_bounded<const MAX_B: usize, const TOP: u8>(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut acc = [0u64; 1];
    if read_varint_step4::<MAX_B, TOP>(data, pos, 0, &mut acc)? { return Ok(acc[0]); }
    if read_varint_step4::<MAX_B, TOP>(data, pos, 4, &mut acc)? { return Ok(acc[0]); }
    if read_varint_step4::<MAX_B, TOP>(data, pos, 8, &mut acc)? { return Ok(acc[0]); }
    Err(Error::CorruptState)
}

/// Read canonical unsigned LEB128 `u64` (rejecting overlong or overflowing encodings).
#[inline]
pub(crate) fn read_varint_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
    read_varint_bounded::<10, 0xFE>(data, pos)
}
/// Encode up to 4 bytes of unsigned LEB128 into a fixed stack chunk (`meta = [next_val, len]`).
#[inline]
fn encode_varint_chunk4(val: &[u64; 1], out: &mut [u8; 4], meta: &mut [u64; 2]) {
    let mut v = val[0];
    let mut count = 0u64;
    let mut active = 1u64;
    for i in 0..4 {
        let lo = (v & 0x7F) as u8;
        let next = v >> 7;
        let cont = if next != 0 { 0x80u8 } else { 0u8 };
        out[i] = lo | cont;
        count = count.wrapping_add(active);
        active = if next != 0 { active } else { 0 };
        v = next;
    }
    meta[0] = v;
    meta[1] = count;
}

/// Append canonical unsigned LEB128 `u64` to `out`.
#[inline]
pub(crate) fn write_varint_u64(out: &mut Vec<u8>, value: u64) {
    let mut buf = [0u8; 4];
    let mut meta = [0u64; 2];
    encode_varint_chunk4(&[value], &mut buf, &mut meta);
    out.extend_from_slice(&buf[..meta[1] as usize]);
    if meta[0] != 0 {
        encode_varint_chunk4(&[meta[0]], &mut buf, &mut meta);
        out.extend_from_slice(&buf[..meta[1] as usize]);
    }
    if meta[0] != 0 {
        encode_varint_chunk4(&[meta[0]], &mut buf, &mut meta);
        out.extend_from_slice(&buf[..meta[1] as usize]);
    }
}
/// Append canonical unsigned LEB128 `u32` to `out`.
#[inline]
pub(crate) fn write_varint_u32(out: &mut Vec<u8>, value: u32) { write_varint_u64(out, u64::from(value)); }
/// Append a length-prefixed substream slice to `out`.
#[inline]
pub(crate) fn write_substream(out: &mut Vec<u8>, payload: &[u8]) -> Result<()> {
    write_varint_u32(out, u32::try_from(payload.len()).map_err(|_| Error::InvalidParameter)?);
    out.extend_from_slice(payload);
    Ok(())
}

/// Compute `(start, chunk_len)` for partition `k` given `(base, rem)`.
/// @domain base: 0..=16777216, rem: 0..=15, k: 0..=15
#[inline]
const fn balanced_chunk_bounds(base: usize, rem: usize, k: usize) -> (usize, usize) {
    let extra = if k < rem { k } else { rem };
    let start = k.wrapping_mul(base).wrapping_add(extra);
    let take = base.wrapping_add(if k < rem { 1 } else { 0 });
    (start, take)
}

/// Partition `0..len` into `N` balanced contiguous `(start, chunk_len)` slices.
#[inline]
pub(crate) fn balanced_chunks<const N: usize>(len: usize) -> [(usize, usize); N] {
    let (base, rem) = (len / N, len % N);
    core::array::from_fn(|k| balanced_chunk_bounds(base, rem, k))
}

/// Cursor helper for fail-closed reading of framed binary streams.
pub(crate) struct Reader<'a> { data: &'a [u8], pos: usize }
impl<'a> Reader<'a> {
    #[inline] pub(crate) fn new(data: &'a [u8]) -> Self { Self { data, pos: 0 } }
    #[inline] pub(crate) fn read_u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).ok_or(Error::TruncatedStream)?;
        self.pos += 1;
        Ok(b)
    }
    #[inline] pub(crate) fn read_u32_le(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    #[inline] pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(Error::TruncatedStream)?;
        let slice = self.data.get(self.pos..end).ok_or(Error::TruncatedStream)?;
        self.pos = end;
        Ok(slice)
    }
    #[inline] pub(crate) fn read_varint_u32(&mut self) -> Result<u32> {
        read_varint_bounded::<5, 0xF0>(self.data, &mut self.pos).map(|v| v as u32)
    }
    #[inline] pub(crate) fn read_substream(&mut self) -> Result<&'a [u8]> {
        let len = self.read_varint_u32()? as usize;
        self.read_bytes(len)
    }
    #[inline] pub(crate) fn finish(&self) -> Result<()> {
        if self.pos == self.data.len() { Ok(()) } else { Err(Error::TrailingBytes) }
    }
    #[inline] pub(crate) fn read_rest(&mut self) -> &'a [u8] {
        let slice = &self.data[self.pos..];
        self.pos = self.data.len();
        slice
    }
}

/// Validate a 4-byte magic prefix at the start of `reader`.
#[inline]
pub(crate) fn expect_magic(reader: &mut Reader<'_>, expected: &[u8; 4]) -> Result<()> {
    if reader.read_bytes(4)? == expected { Ok(()) } else { Err(Error::InvalidMagic) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc32_and_varint_roundtrips() {
        assert_eq!((crc32_ieee(b"123456789"), crc32_ieee(b"")), (0xCBF4_3926, 0));
        for &v in &[0u32, 1, 127, 128, 16_383, 16_384, 1 << 21, u32::MAX] {
            let mut b = Vec::new();
            write_varint_u32(&mut b, v);
            let mut r = Reader::new(&b);
            assert_eq!((r.read_varint_u32(), r.finish()), (Ok(v), Ok(())));
        }
        for &v in &[0u64, 127, 128, u32::MAX as u64, u64::MAX] {
            let (mut b, mut p) = (Vec::new(), 0usize);
            write_varint_u64(&mut b, v);
            assert_eq!((read_varint_u64(&b, &mut p), p), (Ok(v), b.len()));
        }
        assert_eq!(balanced_chunks::<3>(10), [(0, 4), (4, 3), (7, 3)]);
    }
}
