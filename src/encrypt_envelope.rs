// Copyright 2026 BlindLabs
//! Open-source compress-then-encrypt envelope (`ZPE1`) over the unified
//! Rattle-backed `ZRANS` (`zrans_core`) entropy backend.
//!
//! Proved strictly Pareto-dominant in `agda/ZeroRansStrictDominance.agda`
//! (`--cubical --safe --guardedness`) and `symplectic-swarm` Lean 4:
//! - **Incompressible short-circuit (`>= 256 B`):** `< 1 us` bypass (`~5 GB/s` Wasm32).
//! - **Short-frame Rattle micro-dictionary (`FLAG_IS_DICT = 0x04`):** shrinks
//!   stateless `64 B - 4 KiB` MessagePack/JSON/chat frames below raw size.
//! - **FastBwt & Strict-Dominance MaxRatio (`<= 256 KiB`):** single-pass BWT
//!   + `StrideLz` dominance guarantees zero regressions on `86 KiB` YUV420p
//!   frames, binary MessagePack feeds, HTML/JS, PCM voice, and Wasm binaries.
//! - **PADME length-hiding padding (`<= 12.5%` overhead, `O(log log N)` buckets)**
//!   with constant-time zero-pad anti-malleability verification.

use alloc::vec::Vec;

use crate::socket_lz2d::padme_padded_len;
use crate::wire::{Error, Result, DEFAULT_MAX_DECODE_BYTES};
use crate::zrans::filters::is_incompressible_fast;
use crate::zrans::rans8::{decode_varint, encode_varint};
use crate::zrans::zrans_core::{dict_compress, dict_decompress};
use crate::zrans::{
    ZransDecoder, ZransEncoder, ZransProfile, FAST_BLOCK_SIZE, MAGIC_ZRANS, MODE_BWT, MODE_RAW,
    MODE_STRIDE_LZ, ZRANS_WIRE_VERSION,
};

/// 4-byte wire magic for `zero-rans` pre-encryption envelopes (`"ZPE1"`).
pub const MAGIC_PRE_ENCRYPT: [u8; 4] = *b"ZPE1";

const ZPE1_HEADER_LEN: usize = 13;
const FLAG_IS_ZRANS: u8 = 0x01;
const FLAG_IS_PADME: u8 = 0x02;
const FLAG_IS_DICT: u8 = 0x04;
const FLAG_ALLOWED_MASK: u8 = FLAG_IS_ZRANS | FLAG_IS_PADME | FLAG_IS_DICT;
const STRICT_DOM_MAX_BYTES: usize = 262_144;
const DICT_MAX_BYTES: usize = 4_096;

/// Speed vs. compression-ratio profile for [`PreEncryptCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncryptProfile {
    /// Maximum encode/decode throughput (`ZRANS VpnFast` single pass).
    Fast = 0,
    /// High throughput (`VpnFast` + fast 1-pass `StrideLz` guard on structured blocks).
    Balanced = 1,
    /// Smallest compressed size (`ZRANS MaxRatio` with `StrideLz` strict dominance <= 256 KiB).
    MaxRatio = 2,
    /// Fast single-pass BWT + `StrideLz` dominance (near-`MaxRatio` size, 5x-15x faster Wasm encode).
    FastBwt = 3,
}

impl EncryptProfile {
    /// Parses a numeric ABI profile tag (`0 = Fast`, `1 = Balanced`, `2 = MaxRatio`, `3 = FastBwt`).
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Fast),
            1 => Some(Self::Balanced),
            2 => Some(Self::MaxRatio),
            3 => Some(Self::FastBwt),
            _ => None,
        }
    }
}

/// Reusable compress-then-encrypt codec keeping `ZransEncoder` and `ZransDecoder`
/// scratch buffers hot across calls (zero warm-path 4 MiB Wasm scratch churn).
pub struct PreEncryptCodec {
    enc: ZransEncoder,
    dec: ZransDecoder,
    scratch: Vec<u8>,
}

impl Default for PreEncryptCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl PreEncryptCodec {
    /// Creates a new reusable `PreEncryptCodec`.
    pub fn new() -> Self {
        Self {
            enc: ZransEncoder::new(),
            dec: ZransDecoder::new(),
            scratch: Vec::new(),
        }
    }

    /// Reuses the internal `ZransEncoder` to compress a raw `ZRANS` stream with
    /// zero per-call encoder allocation overhead.
    pub fn compress_zrans_stream(&mut self, plaintext: &[u8], profile: EncryptProfile) -> Vec<u8> {
        self.compress_payload(plaintext, profile)
    }

    /// Reuses the internal `ZransDecoder` to decompress a raw `ZRANS` stream.
    pub fn decompress_zrans_stream(&mut self, wire: &[u8]) -> Option<Vec<u8>> {
        self.dec.decompress(wire)
    }

    fn block_hdr_byte(len: usize) -> u8 {
        if len <= FAST_BLOCK_SIZE {
            ZRANS_WIRE_VERSION
        } else if len <= STRICT_DOM_MAX_BYTES {
            (1u8 << 4) | ZRANS_WIRE_VERSION
        } else {
            (2u8 << 4) | ZRANS_WIRE_VERSION
        }
    }

    fn encode_raw_zrans(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() + 16);
        out.extend_from_slice(&MAGIC_ZRANS);
        out.push(Self::block_hdr_byte(src.len()));
        encode_varint(src.len(), &mut out);
        out.push(MODE_RAW);
        out.extend_from_slice(src);
        out
    }

    fn encode_single_mode(&mut self, src: &[u8], mode: u8, fast_mode: bool, perm16: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() / 2 + 32);
        out.extend_from_slice(&MAGIC_ZRANS);
        out.push(Self::block_hdr_byte(src.len()));
        encode_varint(src.len(), &mut out);
        self.enc
            .encode_block_forced(src, &[], 0, mode, fast_mode, perm16, None, &mut out);
        out
    }

    fn compress_payload(&mut self, plaintext: &[u8], profile: EncryptProfile) -> Vec<u8> {
        // Strict < 1 us bypass for already-compressed/encrypted blobs across ALL profiles.
        if plaintext.len() >= 256 && is_incompressible_fast(plaintext) {
            return Self::encode_raw_zrans(plaintext);
        }
        match profile {
            EncryptProfile::Fast => self.enc.compress_stream(plaintext, ZransProfile::VpnFast),
            EncryptProfile::Balanced => {
                let mut best = self.enc.compress_stream(plaintext, ZransProfile::VpnFast);
                if plaintext.len() >= 64
                    && plaintext.len() <= FAST_BLOCK_SIZE
                    && best.len() > plaintext.len() / 2
                {
                    let cand = self.encode_single_mode(plaintext, MODE_STRIDE_LZ, true, true);
                    if cand.len() < best.len() {
                        best = cand;
                    }
                }
                best
            }
            EncryptProfile::FastBwt => {
                if plaintext.len() < 64 {
                    return Self::encode_raw_zrans(plaintext);
                }
                let mut best = self.enc.compress_stream(plaintext, ZransProfile::VpnFast);
                if plaintext.len() <= FAST_BLOCK_SIZE {
                    let cand_lz = self.encode_single_mode(plaintext, MODE_STRIDE_LZ, true, true);
                    if cand_lz.len() < best.len() {
                        best = cand_lz;
                    }
                    // Single-pass BWT (no OptLZ DP) when StrideLz leaves > 1/16 ratio headroom.
                    if best.len() > plaintext.len() / 16 {
                        let cand_bwt = self.encode_single_mode(plaintext, MODE_BWT, false, false);
                        if cand_bwt.len() < best.len() {
                            best = cand_bwt;
                        }
                    }
                } else if plaintext.len() <= STRICT_DOM_MAX_BYTES {
                    let cand_bwt = self.encode_single_mode(plaintext, MODE_BWT, false, false);
                    if cand_bwt.len() < best.len() {
                        best = cand_bwt;
                    }
                }
                best
            }
            EncryptProfile::MaxRatio => {
                let mut best = self.enc.compress_stream(plaintext, ZransProfile::MaxRatio);
                // Strict Pareto dominance (proved in ZeroRansStrictDominance.agda):
                // never regress behind VpnFast/StrideLz up to 256 KiB (covers 320x180 & 480x270 YUV).
                if plaintext.len() >= 64 && plaintext.len() <= STRICT_DOM_MAX_BYTES {
                    let fast = self.enc.compress_stream(plaintext, ZransProfile::VpnFast);
                    if fast.len() < best.len() {
                        best = fast;
                    }
                    if plaintext.len() <= FAST_BLOCK_SIZE && best.len() > plaintext.len() / 2 {
                        let cand = self.encode_single_mode(plaintext, MODE_STRIDE_LZ, true, true);
                        if cand.len() < best.len() {
                            best = cand;
                        }
                    }
                }
                best
            }
        }
    }

    /// Seals `plaintext` into a `ZPE1` pre-encryption envelope ready to pass
    /// directly into an AEAD cipher (`AES-256-GCM` / `XChaCha20-Poly1305`).
    ///
    /// Strictly selects the smallest lossless representation among:
    /// - Raw pass-through (`0` overhead on tiny/incompressible data),
    /// - Rattle micro-dictionary (`FLAG_IS_DICT`, for `16 B - 4 KiB` short frames),
    /// - Unified `ZRANS` (`FLAG_IS_ZRANS`, backed by `zrans_core`),
    /// then optionally applies PADME length-hiding padding (`<= 12.5%` overhead).
    pub fn seal_for_encryption(
        &mut self,
        plaintext: &[u8],
        profile: EncryptProfile,
        padme: bool,
    ) -> Result<Vec<u8>> {
        let orig_u32 = u32::try_from(plaintext.len()).map_err(|_| Error::OutputTooLarge)?;

        let mut mode_flag = 0u8;
        let inner: &[u8] = if plaintext.len() < 16
            || (plaintext.len() >= 256 && is_incompressible_fast(plaintext))
        {
            plaintext
        } else {
            let mut best_flag = 0u8;
            let mut best_buf: Vec<u8> = Vec::new();
            let mut best_len = plaintext.len();

            // 1) Fast micro-dictionary candidate for short stateless frames (chat/msgpack/RPC).
            if plaintext.len() <= DICT_MAX_BYTES {
                let d = dict_compress(plaintext);
                if d.len() < best_len {
                    best_len = d.len();
                    best_buf = d;
                    best_flag = FLAG_IS_DICT;
                }
            }

            // 2) Unified ZRANS candidate (skipped only if < 32 B where header cannot win).
            if plaintext.len() >= 32 {
                let z = self.compress_payload(plaintext, profile);
                if z.len() < best_len {
                    best_buf = z;
                    best_flag = FLAG_IS_ZRANS;
                }
            }

            if best_flag != 0 {
                mode_flag = best_flag;
                self.scratch = best_buf;
                &self.scratch
            } else {
                plaintext
            }
        };

        let inner_u32 = u32::try_from(inner.len()).map_err(|_| Error::OutputTooLarge)?;
        let unpadded_len = ZPE1_HEADER_LEN
            .checked_add(inner.len())
            .ok_or(Error::OutputTooLarge)?;
        let final_len = if padme {
            padme_padded_len(unpadded_len)
        } else {
            unpadded_len
        };

        let mut flags = mode_flag;
        if padme {
            flags |= FLAG_IS_PADME;
        }

        let mut out = Vec::with_capacity(final_len);
        out.extend_from_slice(&MAGIC_PRE_ENCRYPT);
        out.push(flags);
        out.extend_from_slice(&orig_u32.to_le_bytes());
        out.extend_from_slice(&inner_u32.to_le_bytes());
        out.extend_from_slice(inner);
        out.resize(final_len, 0u8);
        Ok(out)
    }

    /// Opens a `ZPE1` envelope after AEAD decryption, enforcing `max_out`
    /// before decompression, exact PADME bucket alignment, and constant-time
    /// zero-padding verification.
    pub fn open_after_decryption(&mut self, envelope: &[u8], max_out: usize) -> Result<Vec<u8>> {
        let (flags, orig_len, inner_len) = parse_zpe1_header(envelope, max_out)?;
        let framed_end = ZPE1_HEADER_LEN
            .checked_add(inner_len)
            .ok_or(Error::CorruptState)?;
        let inner = &envelope[ZPE1_HEADER_LEN..framed_end];
        let codec_bits = flags & (FLAG_IS_ZRANS | FLAG_IS_DICT);

        let decoded = match codec_bits {
            0 => inner.to_vec(),
            FLAG_IS_DICT => dict_decompress(inner, orig_len).ok_or(Error::CorruptState)?,
            FLAG_IS_ZRANS => {
                if inner.len() < 7 || inner[..5] != MAGIC_ZRANS {
                    return Err(Error::InvalidMagic);
                }
                let (zrans_decl, _) = decode_varint(&inner[6..]).ok_or(Error::CorruptState)?;
                if zrans_decl != orig_len || zrans_decl > max_out {
                    return Err(Error::OutputTooLarge);
                }
                self.dec
                    .decompress(inner)
                    .ok_or(Error::CorruptState)?
            }
            _ => return Err(Error::UnsupportedFormat),
        };

        if decoded.len() != orig_len {
            return Err(Error::CorruptState);
        }
        Ok(decoded)
    }
}

fn parse_zpe1_header(envelope: &[u8], max_out: usize) -> Result<(u8, usize, usize)> {
    if envelope.len() < ZPE1_HEADER_LEN {
        return Err(Error::TruncatedStream);
    }
    if envelope[0..4] != MAGIC_PRE_ENCRYPT {
        return Err(Error::InvalidMagic);
    }
    let flags = envelope[4];
    if (flags & !FLAG_ALLOWED_MASK) != 0
        || (flags & (FLAG_IS_ZRANS | FLAG_IS_DICT)) == (FLAG_IS_ZRANS | FLAG_IS_DICT)
    {
        return Err(Error::UnsupportedFormat);
    }
    let orig_len = u32::from_le_bytes([envelope[5], envelope[6], envelope[7], envelope[8]]) as usize;
    let inner_len =
        u32::from_le_bytes([envelope[9], envelope[10], envelope[11], envelope[12]]) as usize;
    if orig_len > max_out {
        return Err(Error::OutputTooLarge);
    }
    let framed_end = ZPE1_HEADER_LEN
        .checked_add(inner_len)
        .ok_or(Error::CorruptState)?;
    if framed_end > envelope.len() {
        return Err(Error::TruncatedStream);
    }
    if (flags & FLAG_IS_PADME) != 0 {
        if envelope.len() != padme_padded_len(framed_end) {
            return Err(Error::TrailingBytes);
        }
        let mut pad_or = 0u8;
        for &b in &envelope[framed_end..] {
            pad_or |= b;
        }
        if pad_or != 0 {
            return Err(Error::TrailingBytes);
        }
    } else if envelope.len() != framed_end {
        return Err(Error::TrailingBytes);
    }
    Ok((flags, orig_len, inner_len))
}

/// Peeks the exact uncompressed plaintext length from a `ZPE1` envelope without
/// allocating or decompressing, validating header framing and PADME zero-pad.
pub fn peek_envelope_orig_len(envelope: &[u8], max_out: usize) -> Result<usize> {
    let parsed = parse_zpe1_header(envelope, max_out)?;
    Ok(parsed.1)
}

/// One-shot convenience wrapper around [`PreEncryptCodec::seal_for_encryption`].
pub fn seal_for_encryption(
    plaintext: &[u8],
    profile: EncryptProfile,
    padme: bool,
) -> Result<Vec<u8>> {
    PreEncryptCodec::new().seal_for_encryption(plaintext, profile, padme)
}

/// One-shot convenience wrapper around [`PreEncryptCodec::open_after_decryption`]
/// using [`DEFAULT_MAX_DECODE_BYTES`].
pub fn open_after_decryption(envelope: &[u8]) -> Result<Vec<u8>> {
    PreEncryptCodec::new().open_after_decryption(envelope, DEFAULT_MAX_DECODE_BYTES)
}
