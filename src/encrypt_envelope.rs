// Copyright 2026 BlindLabs
//! Open-source compress-then-encrypt envelope (`ZPE1`) over the unified
//! Rattle-backed `ZRANS` (`zrans_core`) entropy backend.
//!
//! Designed for browser/Wasm, mobile, and server callers compressing untrusted
//! or user-owned payloads BEFORE AEAD encryption (`AES-256-GCM`,
//! `XChaCha20-Poly1305`):
//! - **PADME length-hiding padding** (`<= 12.5%` overhead, `O(log log N)`
//!   length buckets) mitigates CRIME/BREACH ciphertext-length leakage.
//! - **Per-message isolation & `< 1 us` incompressible bypass:** never expands
//!   encrypted/random payloads past header + PADME bucket.
//! - **Reusable `PreEncryptCodec` scratch:** holds one `ZransEncoder` and one
//!   `ZransDecoder` across calls for zero warm-path 4 MiB scratch churn in Wasm32.
//! - **Fail-closed decoding:** enforces `max_out` before decompression, verifies
//!   exact PADME bucket alignment, and rejects any non-zero padding byte
//!   (anti-malleability) in constant time.

use alloc::vec::Vec;

use crate::socket_lz2d::padme_padded_len;
use crate::wire::{Error, Result, DEFAULT_MAX_DECODE_BYTES};
use crate::zrans::filters::is_incompressible_fast;
use crate::zrans::rans8::{decode_varint, encode_varint};
use crate::zrans::{
    ZransDecoder, ZransEncoder, ZransProfile, FAST_BLOCK_SIZE, MAGIC_ZRANS, MODE_STRIDE_LZ,
    ZRANS_WIRE_VERSION,
};

/// 4-byte wire magic for `zero-rans` pre-encryption envelopes (`"ZPE1"`).
pub const MAGIC_PRE_ENCRYPT: [u8; 4] = *b"ZPE1";

const ZPE1_HEADER_LEN: usize = 13;
const FLAG_IS_ZRANS: u8 = 0x01;
const FLAG_IS_PADME: u8 = 0x02;
const FLAG_ALLOWED_MASK: u8 = FLAG_IS_ZRANS | FLAG_IS_PADME;

/// Speed vs. compression-ratio profile for [`PreEncryptCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncryptProfile {
    /// Maximum encode/decode throughput (`ZRANS VpnFast` single pass).
    Fast = 0,
    /// High throughput with fast 1-pass `StrideLz` guard on structured blocks `<= 64 KiB`.
    Balanced = 1,
    /// Smallest compressed size (`ZRANS MaxRatio`: BWT + OptLZ + StrideLz + dual-rate RC).
    MaxRatio = 2,
}

impl EncryptProfile {
    /// Parses a numeric ABI profile tag (`0 = Fast`, `1 = Balanced`, `2 = MaxRatio`).
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Fast),
            1 => Some(Self::Balanced),
            2 => Some(Self::MaxRatio),
            _ => None,
        }
    }
}

/// Reusable compress-then-encrypt codec keeping `ZransEncoder` and `ZransDecoder`
/// scratch buffers hot across calls (critical for Wasm32 linear memory throughput).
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

    fn encode_single_stride_lz(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() / 2 + 32);
        out.extend_from_slice(&MAGIC_ZRANS);
        out.push(ZRANS_WIRE_VERSION);
        encode_varint(src.len(), &mut out);
        self.enc
            .encode_block_forced(src, &[], 0, MODE_STRIDE_LZ, true, true, None, &mut out);
        out
    }

    fn compress_payload(&mut self, plaintext: &[u8], profile: EncryptProfile) -> Vec<u8> {
        match profile {
            EncryptProfile::Fast => self.enc.compress_stream(plaintext, ZransProfile::VpnFast),
            EncryptProfile::Balanced => {
                let mut best = self.enc.compress_stream(plaintext, ZransProfile::VpnFast);
                if plaintext.len() >= 64
                    && plaintext.len() <= FAST_BLOCK_SIZE
                    && best.len() > plaintext.len() / 2
                    && !is_incompressible_fast(plaintext)
                {
                    let cand = self.encode_single_stride_lz(plaintext);
                    if cand.len() < best.len() {
                        best = cand;
                    }
                }
                best
            }
            EncryptProfile::MaxRatio => {
                let mut best = self.enc.compress_stream(plaintext, ZransProfile::MaxRatio);
                if plaintext.len() >= 64
                    && plaintext.len() <= FAST_BLOCK_SIZE
                    && best.len() > plaintext.len() / 2
                    && !is_incompressible_fast(plaintext)
                {
                    let cand = self.encode_single_stride_lz(plaintext);
                    if cand.len() < best.len() {
                        best = cand;
                    }
                }
                best
            }
        }
    }

    /// Seals `plaintext` into a `ZPE1` pre-encryption envelope ready to pass
    /// directly into an AEAD cipher (`AES-256-GCM` / `XChaCha20-Poly1305`).
    ///
    /// - When `padme` is `true`, zero-pads the envelope to `padme_padded_len`
    ///   (`<= 12.5%` overhead, `O(log log N)` length buckets).
    /// - Automatically falls back to uncompressed `Raw` mode on tiny (`< 32 B`),
    ///   incompressible, or non-shrinking payloads.
    pub fn seal_for_encryption(
        &mut self,
        plaintext: &[u8],
        profile: EncryptProfile,
        padme: bool,
    ) -> Result<Vec<u8>> {
        let orig_u32 = u32::try_from(plaintext.len()).map_err(|_| Error::OutputTooLarge)?;

        let (use_zrans, inner): (bool, &[u8]) = if plaintext.len() < 32
            || (plaintext.len() >= 256 && is_incompressible_fast(plaintext))
        {
            (false, plaintext)
        } else {
            self.scratch = self.compress_payload(plaintext, profile);
            if self.scratch.len() < plaintext.len() {
                (true, &self.scratch)
            } else {
                (false, plaintext)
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

        let mut flags = 0u8;
        if use_zrans {
            flags |= FLAG_IS_ZRANS;
        }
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

        let decoded = if (flags & FLAG_IS_ZRANS) != 0 {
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
        } else {
            inner.to_vec()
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
    if (flags & !FLAG_ALLOWED_MASK) != 0 {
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
