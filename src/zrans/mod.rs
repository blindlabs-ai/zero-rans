#![cfg_attr(not(feature = "zero-cc-native"), forbid(unsafe_code))]
//! `ZRANS`: lossless VPN packet and stream compression engine (`#![no_std]` + `alloc`, `0` floats).

/// Canonical Rattle (`.rt`) 16-bit word-renorm `ZRANS` entropy backend shared across `zero-rans`.
pub use zrans_core;
/// Multi-megabyte BWT block codec with x86 branch filter and dual-rate range coding.
pub mod bwt_block;
/// Fast `O(n)` (`<= 16 KiB` strided sample) structural classifier for `MaxRatio` mode.
pub mod dispatch;
/// Incompressible bypass, stride-entropy probing, reversible 2D/column filters, and perm16.
pub mod filters;
/// Pure-integer `#![no_std]` 8-lane kernels for 2D prediction, byte residuals, rANS, and BWT LF.
pub mod kernels;
/// Optimal-parse 4-rep context-range LZ codec with automatic x86 and ARM64 branch filtering.
pub mod opt_lz;
/// Shared adaptive binary range encoder and decoder.
pub mod range_rc;
/// Shared 8-way 12-bit rANS entropy engine and varint codec.
pub mod rans8;
/// Persistent 4 MiB LZ77 and L1-hot VPN packet LZ77 block codec.
pub mod stride_lz;
/// Stateful cross-packet VPN tunnel codec with non-evicting encrypted bypass.
pub mod tunnel;
pub mod zcc_ffi;

use alloc::vec::Vec;

use bwt_block::{decode_bwt_block, encode_bwt_block, BwtScratch};
use dispatch::{classify_max_ratio, l1_iid_probe, MaxRoute};
use filters::{is_incompressible_fast, probe_stride_entropy, FILTER_NONE};
use opt_lz::{decode_opt_lz_block, encode_opt_lz_block, OptLzScratch};
use rans8::{decode_rans8_0d, decode_varint, encode_rans8_0d, encode_varint, shannon_h0_q16};
use stride_lz::{decode_stride_lz_block, encode_stride_lz_block, LzScratch, StreamLzState};
pub use tunnel::{TunnelDecoder, TunnelEncoder, TunnelError, TUNNEL_WINDOW};

/// 5-byte ASCII container magic for `ZRANS` frames.
pub const MAGIC_ZRANS: [u8; 5] = *b"ZRANS";
/// Alpha wire-format version stored in the low nibble of the header flags byte.
pub const ZRANS_WIRE_VERSION: u8 = 0;

/// Raw pass-through block mode (`0`).
pub const MODE_RAW: u8 = 0;
/// 0-order 8-way rANS block mode (`1`).
pub const MODE_RANS0: u8 = 1;
/// Stride-filtered LZ77 + perm16 block mode (`2`).
pub const MODE_STRIDE_LZ: u8 = 2;
/// BWT + adaptive context range coder block mode (`3`).
pub const MODE_BWT: u8 = 3;
/// Optimal-parse 4-rep context-range LZ block mode (`4`).
pub const MODE_OPT_LZ: u8 = 4;

/// Default `VpnFast` block cap (`64 KiB`).
pub const FAST_BLOCK_SIZE: usize = 65_536;
/// Medium `MaxRatio` block cap (`256 KiB`).
pub const MED_BLOCK_SIZE: usize = 262_144;
/// Large `MaxRatio` block cap (`4 MiB`).
pub const LARGE_BLOCK_SIZE: usize = 4 * 1024 * 1024;
/// Cross-block sliding dictionary window (`4 MiB`).
pub const DICT_WINDOW: usize = 4 * 1024 * 1024;
const H0_RAW_THRESHOLD_Q16: u32 = 514_457;

/// Speed/ratio profile for `ZRANS` packet and stream encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZransProfile {
    /// Low-latency VPN packet and stream mode (`< 1 us` encrypted bypass, `300+ MB/s` tunnel).
    VpnFast,
    /// Maximum-ratio archive mode (`4 MiB` BWT + x86 filter + dual-rate range coding + 2D LZ).
    MaxRatio,
}

/// Optional lossy pre-processing hook for screen-share and video residual tiles outside lossless `ZRANS`.
pub trait ResidualFrontend {
    /// Quantizes raw residual bytes before lossless compression.
    fn quantize(&self, raw: &[u8]) -> Vec<u8>;
    /// Reconstructs approximate residual bytes after lossless decompression.
    fn dequantize(&self, quantized: &[u8]) -> Vec<u8>;
}

/// Uniform deadzone quantizer implementing [`ResidualFrontend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeadzoneQuantizer {
    /// Quantization step size (`>= 1`).
    pub step: u8,
}

impl ResidualFrontend for DeadzoneQuantizer {
    fn quantize(&self, raw: &[u8]) -> Vec<u8> {
        let s = self.step.max(1) as u16;
        raw.iter().map(|&b| ((b as u16) / s) as u8).collect()
    }
    fn dequantize(&self, quantized: &[u8]) -> Vec<u8> {
        let s = self.step.max(1) as u16;
        let mid = s >> 1;
        quantized.iter().map(|&b| ((b as u16).saturating_mul(s).saturating_add(mid)).min(255) as u8).collect()
    }
}

/// Reusable, `#![no_std]`-compatible `ZRANS` encoder owning all LZ77, rANS, BWT, and OptLZ workspaces.
pub struct ZransEncoder {
    lz_state: StreamLzState,
    lz_sc: LzScratch,
    bwt_sc: BwtScratch,
    opt_sc: OptLzScratch,
    trial_buf: Vec<u8>,
}

impl Default for ZransEncoder {
    fn default() -> Self { Self::new() }
}

impl ZransEncoder {
    /// Allocates a new reusable `ZransEncoder`.
    pub fn new() -> Self {
        Self {
            lz_state: StreamLzState::new(),
            lz_sc: LzScratch::new(),
            bwt_sc: BwtScratch::new(),
            opt_sc: OptLzScratch::new(),
            trial_buf: Vec::new(),
        }
    }

    /// Resets stream dictionary hash state without freeing allocated scratch buffers.
    pub fn reset(&mut self) { self.lz_state.reset(); }

    /// Compresses one VPN packet into `out`, reusing all internal scratch buffers (`0` table memset).
    pub fn compress_packet_into(&mut self, src: &[u8], profile: ZransProfile, out: &mut Vec<u8>) {
        out.clear();
        if src.is_empty() {
            out.extend_from_slice(&MAGIC_ZRANS);
            out.extend_from_slice(&[ZRANS_WIRE_VERSION, 0]);
            return;
        }
        if is_incompressible_fast(src) {
            out.reserve(10 + src.len());
            out.extend_from_slice(&MAGIC_ZRANS);
            out.push(ZRANS_WIRE_VERSION);
            encode_varint(src.len(), out);
            out.push(MODE_RAW);
            out.extend_from_slice(src);
            return;
        }
        if src.len() > FAST_BLOCK_SIZE {
            self.compress_stream_into(src, profile, out);
            return;
        }
        out.reserve(src.len() / 2 + 32);
        out.extend_from_slice(&MAGIC_ZRANS);
        out.push(ZRANS_WIRE_VERSION);
        encode_varint(src.len(), out);
        if matches!(profile, ZransProfile::VpnFast) && src.len() <= 4096 {
            let start = out.len();
            out.push(MODE_STRIDE_LZ);
            encode_stride_lz_block(
                &mut self.lz_state, &mut self.lz_sc, src, &[], 0, true, false,
                Some((FILTER_NONE, 0, 300_000)), out,
            );
            if out.len() - start >= 1 + src.len() {
                out.truncate(start);
                out.push(MODE_RAW);
                out.extend_from_slice(src);
            }
            return;
        }
        self.encode_block(src, &[], 0, profile, out);
    }

    /// Compresses a single packet and returns the framed `ZRANS` bytes.
    pub fn compress_packet(&mut self, src: &[u8], profile: ZransProfile) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() + 16);
        self.compress_packet_into(src, profile, &mut out);
        out
    }

    /// Compresses an arbitrary-length byte stream into `out`.
    pub fn compress_stream_into(&mut self, src: &[u8], profile: ZransProfile, out: &mut Vec<u8>) {
        self.lz_state.reset();
        out.clear();
        let (blk_code, block_size) = match profile {
            ZransProfile::VpnFast => (0u8, FAST_BLOCK_SIZE),
            ZransProfile::MaxRatio if src.len() > MED_BLOCK_SIZE => (2u8, LARGE_BLOCK_SIZE),
            ZransProfile::MaxRatio if src.len() > FAST_BLOCK_SIZE => (1u8, MED_BLOCK_SIZE),
            ZransProfile::MaxRatio => (0u8, FAST_BLOCK_SIZE),
        };
        out.reserve(src.len() / 2 + 64);
        out.extend_from_slice(&MAGIC_ZRANS);
        out.push(ZRANS_WIRE_VERSION | (blk_code << 4));
        encode_varint(src.len(), out);
        let mut pos = 0usize;
        while pos < src.len() {
            let end = (pos + block_size).min(src.len());
            let ds = pos.saturating_sub(DICT_WINDOW);
            self.encode_block(&src[pos..end], &src[ds..pos], pos, profile, out);
            pos = end;
        }
    }

    /// Compresses an arbitrary-length byte stream and returns the framed `ZRANS` bytes.
    pub fn compress_stream(&mut self, src: &[u8], profile: ZransProfile) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() / 2 + 64);
        self.compress_stream_into(src, profile, &mut out);
        out
    }

    /// Encodes one block with an explicit mode and `N + 1` raw safety brake.
    pub fn encode_block_forced(
        &mut self, src: &[u8], dict: &[u8], stream_base: usize,
        mode: u8, fast_mode: bool, enable_perm16: bool, pre_probe: Option<(u8, u16, u32)>, out: &mut Vec<u8>,
    ) -> u8 {
        let (start, m) = (out.len(), mode & 7);
        out.push(m);
        if src.is_empty() || m == MODE_RAW { out.extend_from_slice(src); return MODE_RAW; }
        match m {
            MODE_RANS0 => encode_rans8_0d(&mut self.lz_sc.rans, src, out),
            MODE_STRIDE_LZ => encode_stride_lz_block(
                &mut self.lz_state, &mut self.lz_sc, src, dict, stream_base,
                fast_mode, enable_perm16, pre_probe, out,
            ),
            MODE_BWT => encode_bwt_block(&mut self.bwt_sc, src, out),
            _ => encode_opt_lz_block(&mut self.opt_sc, src, out),
        }
        if out.len() - start >= 1 + src.len() {
            out.truncate(start);
            out.push(MODE_RAW);
            out.extend_from_slice(src);
            return MODE_RAW;
        }
        m
    }

    fn try_candidates(
        &mut self, src: &[u8], dict: &[u8], stream_base: usize,
        start: usize, mut best_m: u8, cands: &[u8], out: &mut Vec<u8>,
    ) -> u8 {
        let mut best_len = out.len() - start;
        let mut trial = core::mem::take(&mut self.trial_buf);
        for &cand_m in cands {
            trial.clear();
            let m_c = self.encode_block_forced(src, dict, stream_base, cand_m, false, false, None, &mut trial);
            if trial.len() < best_len {
                out.truncate(start);
                out.extend_from_slice(&trial);
                best_len = trial.len();
                best_m = m_c;
            }
        }
        self.trial_buf = trial;
        best_m
    }

    fn encode_block(
        &mut self, src: &[u8], dict: &[u8], stream_base: usize, profile: ZransProfile, out: &mut Vec<u8>,
    ) -> u8 {
        if matches!(profile, ZransProfile::VpnFast) {
            let (choice, probe) = fast_mode_choice(src);
            let m = choice.unwrap_or(MODE_STRIDE_LZ);
            return self.encode_block_forced(src, dict, stream_base, m, true, m == MODE_STRIDE_LZ, probe, out);
        }
        let d = classify_max_ratio(src);
        let start = out.len();
        match d.route {
            MaxRoute::Raw => self.encode_block_forced(src, dict, stream_base, MODE_RAW, false, false, None, out),
            MaxRoute::Rans0 => {
                self.encode_block_forced(src, dict, stream_base, MODE_RANS0, false, false, d.stride_probe, out)
            }
            MaxRoute::StrideLz => {
                self.encode_block_forced(src, dict, stream_base, MODE_STRIDE_LZ, false, true, d.stride_probe, out)
            }
            MaxRoute::Bwt => self.encode_block_forced(src, dict, stream_base, MODE_BWT, false, false, None, out),
            MaxRoute::OptLz => self.encode_block_forced(src, dict, stream_base, MODE_OPT_LZ, false, false, None, out),
            MaxRoute::TrialBwtOpt => {
                let m0 = self.encode_block_forced(src, dict, stream_base, MODE_BWT, false, false, None, out);
                self.try_candidates(src, dict, stream_base, start, m0, &[MODE_OPT_LZ], out)
            }
            MaxRoute::TrialAll => {
                let m0 = self.encode_block_forced(
                    src, dict, stream_base, MODE_STRIDE_LZ, false, true, d.stride_probe, out,
                );
                if !dict.is_empty() && out.len() - start <= (src.len() >> 4) {
                    return m0;
                }
                self.try_candidates(src, dict, stream_base, start, m0, &[MODE_BWT, MODE_OPT_LZ], out)
            }
        }
    }
}

/// Reusable, `#![no_std]`-compatible `ZRANS` decoder owning all scratch workspaces.
pub struct ZransDecoder {
    lz_sc: LzScratch,
    bwt_sc: BwtScratch,
    opt_sc: OptLzScratch,
    blk: Vec<u8>,
}

impl Default for ZransDecoder {
    fn default() -> Self { Self::new() }
}

impl ZransDecoder {
    /// Allocates a new reusable `ZransDecoder`.
    pub fn new() -> Self {
        Self { lz_sc: LzScratch::new(), bwt_sc: BwtScratch::new(), opt_sc: OptLzScratch::new(), blk: Vec::new() }
    }

    /// Decodes one `ZRANS` block, returning `(mode, wire_bytes_consumed)` with strict rollback.
    pub fn decode_block(
        &mut self, wire: &[u8], dict: &[u8], expected_len: usize, out: &mut Vec<u8>,
    ) -> Option<(u8, usize)> {
        let flags = *wire.first()?;
        if flags > MODE_OPT_LZ { return None; }
        let (mode, body, saved) = (flags, wire.get(1..)?, out.len());
        let used = match mode {
            MODE_RAW => { out.extend_from_slice(body.get(..expected_len)?); expected_len }
            MODE_RANS0 => decode_rans8_0d(&mut self.lz_sc.rans, body, expected_len, out)?,
            MODE_STRIDE_LZ => decode_stride_lz_block(&mut self.lz_sc, body, dict, expected_len, out)?,
            MODE_BWT => decode_bwt_block(&mut self.bwt_sc, body, expected_len, out)?,
            _ => decode_opt_lz_block(&mut self.opt_sc, body, expected_len, out)?,
        };
        if out.len() != saved + expected_len { out.truncate(saved); return None; }
        Some((mode, 1 + used))
    }

    /// Decompresses a `ZRANS` packet or stream into `out`.
    pub fn decompress_into(&mut self, wire: &[u8], out: &mut Vec<u8>) -> Option<()> {
        out.clear();
        if wire.get(..5)? != MAGIC_ZRANS { return None; }
        let hdr = *wire.get(5)?;
        if (hdr & 0x0F) != ZRANS_WIRE_VERSION || (hdr >> 6) != 0 { return None; }
        let block_cap = match (hdr >> 4) & 3 {
            0 => FAST_BLOCK_SIZE,
            1 => MED_BLOCK_SIZE,
            2 => LARGE_BLOCK_SIZE,
            _ => return None,
        };
        let (total_len, hdr_used) = decode_varint(wire.get(6..)?)?;
        let mut pos = 6usize.checked_add(hdr_used)?;
        if total_len > wire.len().saturating_sub(pos).saturating_mul(block_cap) { return None; }
        out.try_reserve_exact(total_len).ok()?;
        let mut blk = core::mem::take(&mut self.blk);
        while out.len() < total_len {
            let exp = (total_len - out.len()).min(block_cap);
            let ds = out.len().saturating_sub(DICT_WINDOW);
            blk.clear();
            let Some((_, used)) = self.decode_block(wire.get(pos..)?, &out[ds..], exp, &mut blk) else {
                self.blk = blk;
                out.clear();
                return None;
            };
            out.extend_from_slice(&blk);
            pos = pos.checked_add(used)?;
        }
        self.blk = blk;
        if pos == wire.len() && out.len() == total_len { Some(()) } else { out.clear(); None }
    }

    /// Decompresses a `ZRANS` packet or stream into a newly allocated `Vec<u8>`.
    pub fn decompress(&mut self, wire: &[u8]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.decompress_into(wire, &mut out)?;
        Some(out)
    }
}

fn fast_mode_choice(src: &[u8]) -> (Option<u8>, Option<(u8, u16, u32)>) {
    if src.is_empty() || is_incompressible_fast(src) { return (Some(MODE_RAW), None); }
    let raw_h0 = shannon_h0_q16(src);
    let (flat_lag, is_iid) = l1_iid_probe(src);
    if raw_h0 > H0_RAW_THRESHOLD_Q16 && flat_lag { return (Some(MODE_RAW), None); }
    let probe = probe_stride_entropy(src);
    let (ftag, _stride, best_h0) = probe;
    if ftag != 0 && best_h0.saturating_mul(10) <= raw_h0.saturating_mul(9) {
        return (Some(MODE_STRIDE_LZ), Some(probe));
    }
    let m = (is_iid && ftag == FILTER_NONE && src.len() <= FAST_BLOCK_SIZE && raw_h0 <= 300_000)
        .then_some(MODE_RANS0);
    (m, Some(probe))
}

/// Zero-hint block mode selector returning `0..=4`.
pub fn select_block_mode(src: &[u8], profile: ZransProfile) -> u8 {
    if matches!(profile, ZransProfile::VpnFast) {
        return fast_mode_choice(src).0.unwrap_or(MODE_STRIDE_LZ);
    }
    match classify_max_ratio(src).route {
        MaxRoute::Raw => MODE_RAW,
        MaxRoute::Rans0 => MODE_RANS0,
        MaxRoute::StrideLz => MODE_STRIDE_LZ,
        MaxRoute::OptLz => MODE_OPT_LZ,
        MaxRoute::Bwt | MaxRoute::TrialBwtOpt | MaxRoute::TrialAll => MODE_BWT,
    }
}

/// One-shot `ZRANS` packet compression convenience helper.
pub fn compress_packet(src: &[u8], profile: ZransProfile) -> Vec<u8> {
    ZransEncoder::new().compress_packet(src, profile)
}

/// One-shot `ZRANS` packet decompression convenience helper.
pub fn decompress_packet(wire: &[u8]) -> Option<Vec<u8>> {
    ZransDecoder::new().decompress(wire)
}

/// One-shot `ZRANS` stream compression convenience helper.
pub fn compress_stream(src: &[u8], profile: ZransProfile) -> Vec<u8> {
    ZransEncoder::new().compress_stream(src, profile)
}

/// One-shot `ZRANS` stream decompression convenience helper.
pub fn decompress_stream(wire: &[u8]) -> Option<Vec<u8>> {
    ZransDecoder::new().decompress(wire)
}
