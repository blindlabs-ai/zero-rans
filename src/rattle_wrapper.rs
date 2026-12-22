// Copyright 2026 BlindLabs
//! Unified Rust wrapper over the 6 vendored Rattle (`.rt`) codec crates
//! (`rans8_rt`, `lz_wire_rt`, `o1_rans_rt`, `bwt_stride_rt`, `socket_lz2d_rt`,
//! and `video_res_rt`), compiled natively through `zero`.
//!
//! Single Round-Trip Law:
//! - `rattle_decompress(&rattle_compress(x, mode)?) == Ok(x)` for all `x` and `mode`.
//! - `rattle_decode_video_residual(&rattle_encode_video_residual(f, prev, w, h, p)?, prev, w, h, p) == Ok(f)`.

use alloc::vec::Vec;

use crate::wire::{crc32_ieee, Error, Result, DEFAULT_MAX_DECODE_BYTES};
use crate::zrans::{compress_packet as zrans_compress_packet, decompress_packet as zrans_decompress_packet, ZransProfile};

pub use bwt_stride_rt;
pub use lz_wire_rt;
pub use o1_rans_rt;
pub use rans8_rt;
pub use socket_lz2d_rt;
pub use video_res_rt;
pub use zrans_core;

/// Magic header for self-framing `zero-rans` Rattle wrapper packets (`"ZRW1"`).
pub const MAGIC_RATTLE_WRAPPER: [u8; 4] = *b"ZRW1";

const HEADER_LEN: usize = 17;
const TRAILER_LEN: usize = 4;
const MIN_FRAME_LEN: usize = HEADER_LEN + TRAILER_LEN;

const TAG_RAW: u8 = 0;
const TAG_RANS8: u8 = 1;
const TAG_LZ_WIRE: u8 = 2;
const TAG_O1_RANS: u8 = 3;
const TAG_NC_NIBBLE: u8 = 4;
const TAG_BWT_MTF_RANS: u8 = 5;
const TAG_STRIDE_LZ: u8 = 6;
const TAG_LZ2D: u8 = 7;
const TAG_ADAPTIVE_STREAM: u8 = 8;
const TAG_ZRANS: u8 = 9;

/// Codec selection for the unified Rattle (`.rt`) wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RattleCodecMode {
    /// Uncompressed framed pass-through protected by IEEE CRC-32.
    Raw,
    /// 8-way interleaved 12-bit rANS (`rans8_rt`).
    Rans8,
    /// Byte-filtered LZ77 + `ZR01` container (`lz_wire_rt`).
    LzWire,
    /// Order-1 context 12-bit rANS (`o1_rans_rt::o1_rans_encode`).
    O1Rans,
    /// Non-commutative Order-2 adaptive nibble context coder (`o1_rans_rt::nc_nibble_encode`).
    NcNibble,
    /// SA-IS BWT + Move-To-Front + 8-way rANS (`bwt_stride_rt` + `rans8_rt`).
    BwtMtfRans,
    /// Columnar Stride-LZ77 + RLE (`bwt_stride_rt::stride_lz_encode`).
    StrideLz {
        /// Column stride in bytes (must be `>= 1`).
        stride: u32,
    },
    /// 2D Socket LZ (`socket_lz2d_rt::lz2d_encode`).
    Lz2d {
        /// Row stride in bytes (must be `>= 1`).
        stride: u32,
    },
    /// Adaptive chunked streaming LZ2D (`socket_lz2d_rt::adaptive_stream_encode`).
    AdaptiveStream {
        /// Chunk block size in bytes (must be `>= 1`).
        block_size: u32,
        /// Row stride in bytes (must be `>= 1`).
        stride: u32,
    },
    /// Standard default `ZRANS` engine backed by the Rattle `zrans_core` entropy kernel.
    Zrans {
        /// Speed/ratio profile (`VpnFast` or `MaxRatio`).
        profile: ZransProfile,
    },
    /// Evaluates core Rattle codecs (including `ZRANS`) and selects the strictly smallest lossless frame.
    AutoBest,
}

fn pack_zrw1(tag: u8, orig_len: usize, aux: u32, payload: &[u8]) -> Result<Vec<u8>> {
    let orig_u32 = u32::try_from(orig_len).map_err(|_| Error::OutputTooLarge)?;
    let pay_u32 = u32::try_from(payload.len()).map_err(|_| Error::OutputTooLarge)?;
    let mut out = Vec::with_capacity(MIN_FRAME_LEN + payload.len());
    out.extend_from_slice(&MAGIC_RATTLE_WRAPPER);
    out.push(tag);
    out.extend_from_slice(&orig_u32.to_le_bytes());
    out.extend_from_slice(&aux.to_le_bytes());
    out.extend_from_slice(&pay_u32.to_le_bytes());
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

fn encode_single_mode(input: &[u8], mode: RattleCodecMode) -> Result<Vec<u8>> {
    match mode {
        RattleCodecMode::Raw => pack_zrw1(TAG_RAW, input.len(), 0, input),
        RattleCodecMode::Rans8 => {
            let enc = rans8_rt::rans8_encode(input).map_err(|_| Error::CorruptState)?;
            pack_zrw1(TAG_RANS8, input.len(), 0, &enc)
        }
        RattleCodecMode::LzWire => {
            let lz = lz_wire_rt::lz_compress(input);
            let orig_u32 = u32::try_from(input.len()).map_err(|_| Error::OutputTooLarge)?;
            let wf = lz_wire_rt::WireFrame {
                filter: lz_wire_rt::FilterKind::Raw,
                uses_lz: true,
                uses_rans: false,
                orig_len: orig_u32,
                checksum: u64::from(crc32_ieee(input)),
                payload: lz,
            };
            let packed = lz_wire_rt::pack_frame(&wf);
            pack_zrw1(TAG_LZ_WIRE, input.len(), 0, &packed)
        }
        RattleCodecMode::O1Rans => {
            let enc = o1_rans_rt::o1_rans_encode(input).map_err(|_| Error::CorruptState)?;
            pack_zrw1(TAG_O1_RANS, input.len(), 0, &enc)
        }
        RattleCodecMode::NcNibble => {
            let enc = o1_rans_rt::nc_nibble_encode(input).map_err(|_| Error::CorruptState)?;
            pack_zrw1(TAG_NC_NIBBLE, input.len(), 0, &enc)
        }
        RattleCodecMode::BwtMtfRans => {
            if input.is_empty() {
                return pack_zrw1(TAG_RAW, 0, 0, &[]);
            }
            let blk = bwt_stride_rt::bwt_forward(input);
            let mtf = bwt_stride_rt::mtf_encode(&blk.data);
            let enc = rans8_rt::rans8_encode(&mtf).map_err(|_| Error::CorruptState)?;
            pack_zrw1(TAG_BWT_MTF_RANS, input.len(), blk.primary_idx, &enc)
        }
        RattleCodecMode::StrideLz { stride } => {
            if stride == 0 {
                return Err(Error::InvalidParameter);
            }
            let enc = bwt_stride_rt::stride_lz_encode(input, stride as usize)
                .map_err(|_| Error::CorruptLzStream)?;
            pack_zrw1(TAG_STRIDE_LZ, input.len(), stride, &enc)
        }
        RattleCodecMode::Lz2d { stride } => {
            if stride == 0 {
                return Err(Error::InvalidParameter);
            }
            let enc = socket_lz2d_rt::lz2d_encode(input, stride as usize)
                .map_err(|_| Error::CorruptLzStream)?;
            pack_zrw1(TAG_LZ2D, input.len(), stride, &enc)
        }
        RattleCodecMode::AdaptiveStream { block_size, stride } => {
            if block_size == 0 || stride == 0 {
                return Err(Error::InvalidParameter);
            }
            let cfg = socket_lz2d_rt::StreamConfig {
                block_size: block_size as usize,
                row_stride: stride as usize,
            };
            let enc = socket_lz2d_rt::adaptive_stream_encode(input, &cfg)
                .map_err(|_| Error::CorruptLzStream)?;
            pack_zrw1(TAG_ADAPTIVE_STREAM, input.len(), stride, &enc)
        }
        RattleCodecMode::Zrans { profile } => {
            let enc = zrans_compress_packet(input, profile);
            pack_zrw1(TAG_ZRANS, input.len(), 0, &enc)
        }
        RattleCodecMode::AutoBest => {
            let mut best = encode_single_mode(input, RattleCodecMode::Raw)?;
            let candidates = [
                RattleCodecMode::Zrans {
                    profile: ZransProfile::VpnFast,
                },
                RattleCodecMode::Rans8,
                RattleCodecMode::LzWire,
                RattleCodecMode::O1Rans,
                RattleCodecMode::NcNibble,
                RattleCodecMode::BwtMtfRans,
                RattleCodecMode::Lz2d { stride: 64 },
            ];
            for cand in candidates {
                if let Ok(frame) = encode_single_mode(input, cand) {
                    if frame.len() < best.len() {
                        best = frame;
                    }
                }
            }
            Ok(best)
        }
    }
}

/// Compresses `input` using the selected Rattle (`.rt`) codec inside a
/// CRC-32-protected `ZRW1` wrapper frame.
pub fn rattle_compress(input: &[u8], mode: RattleCodecMode) -> Result<Vec<u8>> {
    encode_single_mode(input, mode)
}

/// Decompresses a `ZRW1` frame produced by [`rattle_compress`] with the default
/// [`DEFAULT_MAX_DECODE_BYTES`] safety limit.
pub fn rattle_decompress(frame: &[u8]) -> Result<Vec<u8>> {
    rattle_decompress_with_limit(frame, DEFAULT_MAX_DECODE_BYTES)
}

/// Decompresses a `ZRW1` frame produced by [`rattle_compress`], enforcing
/// `max_output_bytes` and full IEEE CRC-32 integrity before decoding.
pub fn rattle_decompress_with_limit(frame: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    if frame.len() < MIN_FRAME_LEN {
        return Err(Error::TruncatedStream);
    }
    if frame[0..4] != MAGIC_RATTLE_WRAPPER {
        return Err(Error::InvalidMagic);
    }
    let body_end = frame.len() - TRAILER_LEN;
    let stored_crc = u32::from_le_bytes([
        frame[body_end],
        frame[body_end + 1],
        frame[body_end + 2],
        frame[body_end + 3],
    ]);
    if crc32_ieee(&frame[..body_end]) != stored_crc {
        return Err(Error::ChecksumMismatch);
    }

    let tag = frame[4];
    let orig_len = u32::from_le_bytes([frame[5], frame[6], frame[7], frame[8]]) as usize;
    let aux = u32::from_le_bytes([frame[9], frame[10], frame[11], frame[12]]);
    let pay_len = u32::from_le_bytes([frame[13], frame[14], frame[15], frame[16]]) as usize;

    if orig_len > max_output_bytes {
        return Err(Error::OutputTooLarge);
    }
    let payload = &frame[HEADER_LEN..body_end];
    if payload.len() < pay_len {
        return Err(Error::TruncatedStream);
    }
    if payload.len() > pay_len {
        return Err(Error::TrailingBytes);
    }

    let decoded = match tag {
        TAG_RAW => payload.to_vec(),
        TAG_RANS8 => rans8_rt::rans8_decode(payload).map_err(|_| Error::CorruptState)?,
        TAG_LZ_WIRE => {
            let wf = lz_wire_rt::unpack_frame(payload).map_err(|_| Error::CorruptLzStream)?;
            if wf.orig_len as usize != orig_len {
                return Err(Error::CorruptLzStream);
            }
            let raw = lz_wire_rt::lz_decompress(&wf.payload, orig_len)
                .map_err(|_| Error::CorruptLzStream)?;
            if u64::from(crc32_ieee(&raw)) != wf.checksum {
                return Err(Error::ChecksumMismatch);
            }
            raw
        }
        TAG_O1_RANS => o1_rans_rt::o1_rans_decode(payload).map_err(|_| Error::CorruptState)?,
        TAG_NC_NIBBLE => o1_rans_rt::nc_nibble_decode(payload).map_err(|_| Error::CorruptState)?,
        TAG_BWT_MTF_RANS => {
            let mtf = rans8_rt::rans8_decode(payload).map_err(|_| Error::CorruptState)?;
            let bwt_data = bwt_stride_rt::mtf_decode(&mtf);
            let blk = bwt_stride_rt::BwtBlock {
                data: bwt_data,
                primary_idx: aux,
            };
            bwt_stride_rt::bwt_inverse(&blk).map_err(|_| Error::CorruptState)?
        }
        TAG_STRIDE_LZ => {
            bwt_stride_rt::stride_lz_decode(payload).map_err(|_| Error::CorruptLzStream)?
        }
        TAG_LZ2D => socket_lz2d_rt::lz2d_decode(payload).map_err(|_| Error::CorruptLzStream)?,
        TAG_ADAPTIVE_STREAM => {
            socket_lz2d_rt::adaptive_stream_decode(payload).map_err(|_| Error::CorruptLzStream)?
        }
        TAG_ZRANS => zrans_decompress_packet(payload).ok_or(Error::CorruptState)?,
        _ => return Err(Error::UnsupportedFormat),
    };

    if decoded.len() != orig_len {
        return Err(Error::CorruptState);
    }
    Ok(decoded)
}

/// Encodes an 8-bit `width x height` frame into lossless residuals using the
/// Rattle-verified `video_res_rt` crate.
pub fn rattle_encode_video_residual(
    frame: &[u8],
    prev: Option<&[u8]>,
    width: usize,
    height: usize,
    pred: video_res_rt::Predictor,
) -> Result<Vec<u8>> {
    video_res_rt::encode_frame_residual(frame, prev, width, height, pred)
        .map_err(|_| Error::InvalidDimensions)
}

/// Exact inverse of [`rattle_encode_video_residual`] via `video_res_rt`.
pub fn rattle_decode_video_residual(
    residual: &[u8],
    prev: Option<&[u8]>,
    width: usize,
    height: usize,
    pred: video_res_rt::Predictor,
) -> Result<Vec<u8>> {
    video_res_rt::decode_frame_residual(residual, prev, width, height, pred)
        .map_err(|_| Error::InvalidDimensions)
}
