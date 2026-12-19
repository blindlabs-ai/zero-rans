//! Cost-guided 1D/2D arrival-parsed split-stream LZ (`BRL2`/`BRP2`) backed by MDL-clustered
//! socket-plugged 4/8-way interleaved rANS (`BRS1`), `1 MiB` dual-hash (`hash3`/`hash4`/`hash6`)
//! matchfinding, half-log2 offset coding, 4-way quarter-split Order-1 + post-match rANS, and
//! adaptive 4-bit nibble coding.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::cpu_spec::{detect_host_profile, host_tuning_plan, CpuProfile, ZenTuningPlan};
use crate::lz_fused_seq::{
    decode_log2_fused_seqs, encode_log2_fused_seqs, offset_to_log2, FusedSeqArena,
    FusedSeqDecodeCtx, FusedSeqDecodeOut, FusedSeqLayout, NUM_LOG2_OFF_CODES,
};
use crate::lz_o1_rans::{
    cluster_mdl, decode_lz2d_o1_rans4_into, encode_o1_rans4_into, o1_class7, o1_hdr_bits,
    O1DecodeInput, O1RansArena,
};
use crate::lz_split::{copy_lz_match_slice, match_len_at};
use crate::nc_nibble::{
    compress_blocks_pooled, compress_blocks_with_exec, decode_adaptive_nc_nibble_into,
    decode_nibble_seq_into, decompress_blocks_pooled, decompress_blocks_with_exec,
    encode_adaptive_nc_nibble_into, encode_nibble_o1_match_into, encode_nibble_seq_into,
    NcScratchArena, NibbleO1MatchDecoderRef,
};
use crate::rans8::{
    decode_lanes_by, decode_lanes_into, decode_packed_slot, encode_lanes_by_into,
    encode_lanes_into, finish_shared_stream, parse_shared_stream, rans_enc_step_scalar,
    read_checked_freq, refill_checked_u16, verify_terminal_shared, EncSym, RansModel, ScaleBits,
    MAX_STAGE_WORDS, RANS_L,
};
use crate::socket_kernels::{
    grad_socket_u8, paeth_pred_u8, run_add_mod256_8, run_grad_socket8, run_grad_socket8_batch,
    run_paeth_pred8, run_paeth_pred8_batch, run_probe_tag8_ballot, run_sub_mod256_8_batch,
};
#[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
use crate::socket_kernels::run_match_eq32_len;
use crate::socket_rans::{
    decode_substream_socket_auto, encode_substream_socket_auto, read_compact_model,
    read_socket_map, write_compact_model, write_socket_map, ClusteredSocketRans,
};
use crate::wire::{
    expect_magic, framed_header_crc, write_framed_header, write_substream, write_varint_u32, Error,
    Reader, Result, DEFAULT_MAX_DECODE_BYTES,
};

/// Framed 1D/2D arrival-parsed socket LZ magic header (`BRL2`).
pub const MAGIC_SOCKET_LZ2D: [u8; 4] = *b"BRL2";
/// Framed deterministic multi-core L2-pinned parallel block magic header (`BRP2`).
pub const MAGIC_PARALLEL_BLOCKS: [u8; 4] = crate::nc_nibble::MAGIC_PARALLEL_BLOCKS;

const BRL2_MODE_STORED: u8 = 0;
const BRL2_MODE_LITERAL_ONLY: u8 = 1;
const BRL2_MODE_CAUSAL_2D_GRAD: u8 = 2;
const BRL2_MODE_LZ2D: u8 = 3;
const BRL2_MODE_LZ2D_FUSED: u8 = 4;

pub(crate) const LIT_XFORM_RAW: u8 = 0;
const LIT_XFORM_SUB_REP0: u8 = 1;
const LIT_XFORM_SUB_STRIDE: u8 = 2;
const LIT_XFORM_SUB_PAETH2D: u8 = 3;

const SOCK_MODE_NONE: u8 = 0;
const SOCK_MODE_EXTERNAL: u8 = 1;
const SOCK_MODE_STRIDE_PHASE: u8 = 2;
const SOCK_MODE_ADAPTIVE_O1: u8 = 4;
const SOCK_MODE_ADAPTIVE_NC: u8 = 5;
const SOCK_MODE_RANS8_COMPACT: u8 = 6;
const SOCK_MODE_O1_RANS4: u8 = 7;
const SOCK_MODE_SMALL_LZ: u8 = 8;

const WINDOW_RING: usize = 1 << 20;
pub(crate) const MAX_OFFSET: usize = WINDOW_RING - 1;
const HASH3_SIZE: usize = 1 << 10;
const HASH3_MASK: usize = HASH3_SIZE - 1;
const HASH4_SIZE: usize = 1 << 12;
const HASH4_MASK: usize = HASH4_SIZE - 1;
const HASH6_BUCKETS: usize = 1 << 12;
const HASH6_MASK: usize = HASH6_BUCKETS - 1;
const EPOCH_MASK: u32 = 0x007F_FFFF;
const TAG_MASK: u32 = 0xFF80_0000;
const EPOCH_LIMIT: u32 = 1u32 << 22;
const DEFAULT_FAST_CHAIN: usize = 24;
const DEFAULT_MAX_CHAIN: usize = 64;

const OFF_CODE_2D_BASE: u8 = 36;
pub(crate) const OFF_CODE_1D_BASE: u8 = 4;
const HALF_LOG2_SLOTS: usize = 40;
const NUM_OFF_CODES: usize = (OFF_CODE_2D_BASE as usize) + HALF_LOG2_SLOTS;
pub(crate) const LL_EXACT_MAX: usize = 16;
pub(crate) const NUM_LL_CODES: usize = 44;
pub(crate) const ML_EXACT_MAX: usize = 32;
pub(crate) const ML_CODE_NONE: u8 = 60;
pub(crate) const NUM_ML_CODES: usize = 61;

const SEQ_SCALE_BITS: u32 = 10;
const SEQ_SCALE_TOTAL: u32 = 1 << SEQ_SCALE_BITS;
const SEQ_LUT_LEN: usize = 1 << SEQ_SCALE_BITS;
const O1_DP_TOP: usize = 36;
const O1_DP_BKTS: usize = O1_DP_TOP + 7;

#[inline]
fn bound_f64(v: f64, lo: f64, hi: f64) -> f64 { if v < lo { lo } else if v > hi { hi } else { v } }

#[inline]
fn bound_usize(v: usize, lo: usize, hi: usize) -> usize {
    if v < lo { lo } else if v > hi { hi } else { v }
}

#[inline]
pub(crate) fn cold_reserve<T>(buf: &mut Vec<T>, need: usize) {
    if buf.capacity() < need { buf.reserve(need - buf.len()); }
}

#[inline]
pub(crate) fn cold_resize<T: Copy>(buf: &mut Vec<T>, need: usize, val: T) {
    if buf.capacity() < need { buf.reserve(need - buf.len()); }
    buf.resize(need, val);
}

fn boxed_array<T: Copy, const N: usize>(val: T) -> Box<[T; N]> {
    vec![val; N].into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

const SHELL_2D_DELTAS: [(i32, i32); 32] = [
    (0, 2), (0, 3), (0, 4), (0, 8), (0, 16), (1, -8), (1, -4), (1, -3),
    (1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 8),
    (2, -4), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2), (2, 4), (3, -1),
    (3, 0), (3, 1), (4, -4), (4, 0), (4, 4), (6, 0), (8, 0), (16, 0),
];

const SHELL_1D_SHORT: [usize; 32] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24,
    28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 384, 512,
];

/// Configuration for the `BRL2` 1D/2D arrival-parsed socket-plugged LZ compressor.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketLz2dConfig {
    /// Row or record stride in bytes (`0` disables 2D stride offsets and 2D predictors).
    pub stride: usize,
    /// Minimum match length for general 1D hash-chain matches (`2..=8`, default `3`).
    pub min_match: usize,
    /// Number of forward arrival DP passes (`1` = empirical prior, `2..=3` = multi-pass Q4 DP).
    pub arrival_passes: u8,
}

impl Default for SocketLz2dConfig {
    #[inline]
    fn default() -> Self { Self { stride: 0, min_match: 3, arrival_passes: 1 } }
}

/// Knuth multiplicative 3-byte hash mapped into `(10-bit bucket, 9-bit tag)`.
/// @domain v: 0..=16777215
#[inline(always)]
const fn hash3_bkt_tag(v: u32) -> (usize, u32) {
    let h = v.wrapping_mul(0x9E37_79B1);
    (((h >> 22) as usize) & HASH3_MASK, (h << 10) & TAG_MASK)
}

/// Knuth multiplicative 4-byte hash mapped into `(12-bit bucket, 9-bit tag)`.
/// @domain v: 0..=4294967295
#[inline(always)]
const fn hash4_bkt_tag(v: u32) -> (usize, u32) {
    let h = v.wrapping_mul(0x9E37_79B1);
    (((h >> 20) as usize) & HASH4_MASK, (h << 12) & TAG_MASK)
}

/// Knuth multiplicative 6-byte hash mapped into `(12-bit bucket, 9-bit tag)`.
/// @domain v: 0..=281474976710655
#[inline(always)]
const fn hash6_bkt_tag(v: u64) -> (usize, u32) {
    let h = v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (((h >> 52) as usize) & HASH6_MASK, ((h >> 20) as u32) & TAG_MASK)
}

#[inline]
pub(crate) fn offset_to_half_log2(off: usize) -> (u8, u32, u8) {
    let d = (off.saturating_sub(1)) as u32;
    if d < 4 { return (d as u8, 0, 0); }
    let msb = 31 - d.leading_zeros();
    let slot = ((msb << 1) | ((d >> (msb - 1)) & 1)) as u8;
    (slot, d & ((1u32 << (msb - 1)) - 1), (msb - 1) as u8)
}

#[inline]
pub(crate) fn len_to_code(val: usize, exact_max: usize) -> (u8, u32, u8) {
    if val < exact_max { return (val as u8, 0, 0); }
    let r = (val - (exact_max - 1)) as u32;
    let msb = 31 - r.leading_zeros();
    let mask = if msb == 0 { 0 } else { (1u32 << msb) - 1 };
    ((exact_max as u32 + msb) as u8, r & mask, msb as u8)
}

pub(crate) struct RawBitWriter<'a> {
    pub(crate) buf: &'a mut Vec<u8>,
    pub(crate) acc: u64,
    pub(crate) bits: u32,
}

impl<'a> RawBitWriter<'a> {
    #[cfg(test)]
    pub(crate) fn new(buf: &'a mut Vec<u8>) -> Self { buf.clear(); Self { buf, acc: 0, bits: 0 } }
    #[inline]
    pub(crate) fn write(&mut self, val: u32, nbits: u8) {
        if nbits == 0 { return; }
        self.acc |= u64::from(val) << self.bits;
        self.bits += u32::from(nbits);
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }
    pub(crate) fn finish(self) {
        if self.bits > 0 { self.buf.push((self.acc & 0xFF) as u8); }
    }
}

pub(crate) struct RawBitReader<'a> { data: &'a [u8], pos: usize, acc: u64, bits: u32 }

impl<'a> RawBitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self { Self { data, pos: 0, acc: 0, bits: 0 } }
    #[inline]
    pub(crate) fn read(&mut self, nbits: u8) -> Result<u32> {
        if nbits == 0 { return Ok(0); }
        let need = u32::from(nbits);
        while self.bits < need {
            let b = *self.data.get(self.pos).ok_or(Error::CorruptLzStream)?;
            self.pos += 1;
            self.acc |= u64::from(b) << self.bits;
            self.bits += 8;
        }
        let v = (self.acc & ((1u64 << need) - 1)) as u32;
        self.acc >>= need;
        self.bits -= need;
        Ok(v)
    }
    pub(crate) fn finish(&self) -> Result<()> {
        if self.pos != self.data.len() || self.acc != 0 { return Err(Error::CorruptLzStream); }
        Ok(())
    }
    #[inline]
    pub(crate) fn finish_stream(&self) -> Result<usize> {
        if self.acc != 0 { return Err(Error::CorruptProbabilityTable); }
        Ok(self.pos)
    }
}

#[inline]
pub(crate) fn initial_reps(stride: usize) -> [usize; 4] {
    let r1 = if stride >= 2 { stride.min(MAX_OFFSET) } else { 2 };
    let r2 = if stride >= 2 { stride.saturating_mul(2).min(MAX_OFFSET) } else { 3 };
    [1, r1, r2, 4]
}

#[inline]
fn build_shell_table(stride: usize) -> [usize; 32] {
    if stride < 4 { return SHELL_1D_SHORT; }
    let (mut tbl, s) = ([1usize; 32], stride as i64);
    for (idx, &(dy, dx)) in SHELL_2D_DELTAS.iter().enumerate() {
        let disp = i64::from(dy) * s + i64::from(dx);
        tbl[idx] = if disp >= 1 && disp <= MAX_OFFSET as i64 { disp as usize } else { idx + 1 };
    }
    tbl
}

#[inline]
pub(crate) fn mtf_update(reps: &mut [usize; 4], used_off: usize) {
    let r = mtf_update_u32(
        [reps[0] as u32, reps[1] as u32, reps[2] as u32, reps[3] as u32],
        used_off as u32,
    );
    *reps = [r[0] as usize, r[1] as usize, r[2] as usize, r[3] as usize];
}

#[inline]
fn stride_phase_n_sockets(stride: usize) -> usize {
    if stride < 2 { 1 } else if stride <= 256 { stride } else { 64 }
}

#[inline]
fn stride_phase_socket(pos: usize, stride: usize) -> u8 {
    let d = if stride < 2 { 1 } else { stride };
    if stride < 2 { 0 } else if stride <= 256 { (pos % d) as u8 } else { ((pos % d) & 63) as u8 }
}

#[inline]
fn paeth_at(buf: &[u8], pos: usize, stride: usize) -> u8 {
    let w = if pos >= 1 && (pos % stride) != 0 { buf[pos - 1] }
        else if pos >= stride { buf[pos - stride] } else { 0 };
    let n = if pos >= stride { buf[pos - stride] } else { w };
    let nw = if pos > stride && (pos % stride) != 0 { buf[pos - stride - 1] } else { n };
    paeth_pred_u8(w, n, nw)
}

#[inline]
pub(crate) fn predict_literal(buf: &[u8], pos: usize, rep0: usize, stride: usize, xform: u8) -> u8 {
    match xform {
        LIT_XFORM_SUB_REP0 => if pos >= rep0 { buf[pos - rep0] } else { 0 },
        LIT_XFORM_SUB_STRIDE => if stride > 0 && pos >= stride { buf[pos - stride] } else { 0 },
        LIT_XFORM_SUB_PAETH2D => if stride >= 4 { paeth_at(buf, pos, stride) } else { 0 },
        _ => 0,
    }
}

fn apply_full_buffer_xform_into(
    src: &[u8], stride: usize, xform: u8, inverse: bool, out: &mut Vec<u8>,
) {
    out.clear();
    cold_reserve(out, src.len());
    if xform == LIT_XFORM_RAW { out.extend_from_slice(src); return; }
    for (pos, &b) in src.iter().enumerate() {
        let pred = if inverse {
            predict_literal(out, pos, 1, stride, xform)
        } else {
            predict_literal(src, pos, 1, stride, xform)
        };
        out.push(if inverse { b.wrapping_add(pred) } else { b.wrapping_sub(pred) });
    }
}

#[inline(always)]
fn mtf_update_u32(mut r: [u32; 4], used: u32) -> [u32; 4] {
    if r[0] == used { return r; }
    if r[1] == used {
        r.swap(0, 1);
    } else if r[2] == used {
        r[2] = r[1]; r[1] = r[0]; r[0] = used;
    } else {
        r[3] = r[2]; r[2] = r[1]; r[1] = r[0]; r[0] = used;
    }
    r
}

fn counts_to_q4_n<const N: usize>(counts: &[u64; N], total: u64) -> [u16; N] {
    let mut out = [96u16; N];
    let log_tot = fast_log2_f64(total as f64);
    for i in 0..N {
        let bits = bound_f64(log_tot - fast_log2_f64(counts[i].max(1) as f64), 0.25, 14.0);
        out[i] = crate::wire::round_f64(bits * 16.0) as u16;
    }
    out
}

fn slice_to_q4_weighted<const N: usize>(data: &[u8], active_cap: usize) -> [u16; N] {
    let (mut counts, mut total) = ([1u64; N], active_cap.max(1) as u64);
    for &c in data {
        let idx = usize::from(c);
        if idx < N { counts[idx] += 8; total += 8; }
    }
    counts_to_q4_n(&counts, total)
}

fn build_ml_base_lut(ml_code_cost: &[[u16; NUM_ML_CODES]; 2]) -> [[u16; 65]; 2] {
    let mut lut = [[0u16; 65]; 2];
    for ctx in 0..2usize {
        for len in 2..=64usize {
            let (ml_code, _, ml_ebits) = len_to_code(len - 2, ML_EXACT_MAX);
            let idx = usize::from(ml_code).min(NUM_ML_CODES - 1);
            lut[ctx][len] = ml_code_cost[ctx][idx].saturating_add(u16::from(ml_ebits) * 16);
        }
    }
    lut
}

struct CostModelQ4 {
    lit_cost: [u16; 256],
    hi_delta: [[i16; 16]; 16],
    lit_o1_map: Option<[u8; 256]>,
    lit_o1_costs: Option<Vec<[u16; 256]>>,
    ll_code_cost: [u16; NUM_LL_CODES],
    ml_code_cost: [[u16; NUM_ML_CODES]; 2],
    ml_base_lut: [[u16; 65]; 2],
    off_code_cost: [[u16; NUM_OFF_CODES]; 4],
    off_base: u8,
    pure_log2: bool,
    o0_est_bytes: usize,
}

impl CostModelQ4 {
    fn analytical(data: &[u8], stride: usize, lit_xform: u8, pure_log2: bool) -> Self {
        let (mut byte_counts, mut hi_trans) = ([0u32; 256], [[0u32; 16]; 16]);
        let (mut hi_row, mut hi_col, mut prev_hi) = ([0u32; 16], [0u32; 16], 0usize);
        if stride == 0 && lit_xform == LIT_XFORM_RAW {
            for &b in data { byte_counts[usize::from(b)] += 1; }
            for &b in &data[..data.len().min(4096)] {
                let (ch, ph) = (usize::from(b >> 4) & 15, prev_hi);
                hi_trans[ph][ch] += 1; hi_row[ph] += 1; hi_col[ch] += 1;
                prev_hi = ch;
            }
        } else {
            for (pos, &b) in data.iter().enumerate() {
                let sym = if lit_xform == LIT_XFORM_RAW { b }
                    else { b.wrapping_sub(predict_literal(data, pos, 1, stride, lit_xform)) };
                let (ch, ph) = (usize::from(sym >> 4) & 15, prev_hi & 15);
                byte_counts[usize::from(sym) & 0xFF] += 1;
                hi_trans[ph][ch] += 1; hi_row[ph] += 1; hi_col[ch] += 1;
                prev_hi = usize::from(b >> 4) & 15;
            }
        }
        let mut counts64 = [1u64; 256];
        for (dst, &c) in counts64.iter_mut().zip(byte_counts.iter()) { *dst = u64::from(c) + 1; }
        let total = (data.len() as u64) + 256;
        let lit_cost = counts_to_q4_n(&counts64, total);
        let mut o0_q4 = 0u64;
        for (sym, &c) in byte_counts.iter().enumerate() { o0_q4 += u64::from(c) * u64::from(lit_cost[sym]); }
        let o0_est_bytes = (o0_q4 as usize) / 128 + 32;

        let mut hi_delta = [[0i16; 16]; 16];
        if data.len() >= 64 {
            let hi_tot = if stride == 0 && lit_xform == LIT_XFORM_RAW {
                (data.len().min(4096) as u64) + 256
            } else {
                total
            };
            let (log_tot, mut log_marg) = (fast_log2_u64(hi_tot), [0.0f64; 16]);
            for (dst, &hc) in log_marg.iter_mut().zip(hi_col.iter()) {
                *dst = fast_log2_u64(u64::from(hc) + 16) - log_tot;
            }
            for (ph, row) in hi_delta.iter_mut().enumerate() {
                let log_r = fast_log2_u64(u64::from(hi_row[ph]) + 16);
                for (ch, slot) in row.iter_mut().enumerate() {
                    let lc = fast_log2_u64(u64::from(hi_trans[ph][ch]) + 1) - log_r;
                    *slot = crate::wire::round_f64(bound_f64((log_marg[ch] - lc) * 16.0, -96.0, 96.0)) as i16;
                }
            }
        }
        let off_base = if stride >= 4 { OFF_CODE_2D_BASE } else { OFF_CODE_1D_BASE };
        let mut oc_row = [88u16; NUM_OFF_CODES];
        oc_row[0..4].copy_from_slice(&[24, 42, 54, 64]);
        if stride >= 4 { oc_row[4..36].fill(72); }
        let log2_slots = NUM_LOG2_OFF_CODES - usize::from(OFF_CODE_1D_BASE);
        let n_slots = if pure_log2 { log2_slots } else { HALF_LOG2_SLOTS };
        for s in 0..n_slots {
            oc_row[usize::from(off_base) + s] = if pure_log2 {
                60 + (s as u16) * 2
            } else {
                76 + ((s as u16) >> 2) * 2
            };
        }
        let mut ll_code_cost = [72u16; NUM_LL_CODES];
        ll_code_cost[0..5].copy_from_slice(&[18, 36, 48, 56, 64]);
        let mut ml_row = [92u16; NUM_ML_CODES];
        for i in 0..24usize { ml_row[i] = 44 + (i as u16) * 2; }
        ml_row[0] = 76; ml_row[1] = 52; ml_row[2] = 42;
        let ml_code_cost = [ml_row; 2];
        let ml_base_lut = build_ml_base_lut(&ml_code_cost);
        let mut oc_rows = [oc_row; 4];
        if stride == 0 {
            for s in 0..n_slots {
                let idx = usize::from(off_base) + s;
                oc_rows[1][idx] = oc_row[idx].saturating_add(16);
                oc_rows[3][idx] = oc_row[idx].saturating_sub(4);
            }
        }
        Self {
            lit_cost, hi_delta, lit_o1_map: None, lit_o1_costs: None, ll_code_cost,
            ml_code_cost, ml_base_lut, off_code_cost: oc_rows, off_base,
            pure_log2, o0_est_bytes,
        }
    }

    fn from_streams_arena(streams: &Lz2dStreams, lit_bytes: &[u8], pure_log2: bool) -> Self {
        let lit_cost = if lit_bytes.is_empty() {
            [128u16; 256]
        } else {
            slice_to_q4_weighted::<256>(lit_bytes, 128)
        };
        let ll_code_cost = slice_to_q4_weighted::<NUM_LL_CODES>(&streams.ll_codes, 20);
        let mut ml_cnt = [[1u64; NUM_ML_CODES]; 2];
        let mut ml_tot = [40u64; 2];
        for (&ll, &ml) in streams.ll_codes.iter().zip(streams.ml_codes.iter()) {
            let (b, idx) = (usize::from(ll == 0), usize::from(ml));
            if idx < NUM_ML_CODES { ml_cnt[b][idx] += 8; ml_tot[b] += 8; }
        }
        let mut ml_code_cost =
            [counts_to_q4_n(&ml_cnt[0], ml_tot[0]), counts_to_q4_n(&ml_cnt[1], ml_tot[1])];
        for b in 0..2usize {
            for idx in 0..NUM_ML_CODES {
                if ml_cnt[b][idx] == 1 && ml_code_cost[b][idx] > 120 {
                    ml_code_cost[b][idx] = 120;
                }
            }
        }
        let ml_base_lut = build_ml_base_lut(&ml_code_cost);
        let log2_slots = NUM_LOG2_OFF_CODES - usize::from(OFF_CODE_1D_BASE);
        let (oc_cap, oc_slots, oc_lim): (usize, usize, usize) = if pure_log2 {
            (24, log2_slots, NUM_LOG2_OFF_CODES)
        } else {
            (44, HALF_LOG2_SLOTS, NUM_OFF_CODES)
        };
        let mut oc_cnt = [[1u64; NUM_OFF_CODES]; 4];
        let mut oc_tot = [oc_cap as u64; 4];
        let mut oi = 0usize;
        for &ml in &streams.ml_codes {
            if ml != ML_CODE_NONE && oi < streams.off_codes.len() {
                let (b, idx) = (usize::from(ml.min(3)), usize::from(streams.off_codes[oi]));
                if idx < oc_lim { oc_cnt[b][idx] += 8; oc_tot[b] += 8; }
                oi += 1;
            }
        }
        let mut oc_global = slice_to_q4_weighted::<NUM_OFF_CODES>(&streams.off_codes, oc_cap);
        let mut oc_seen = [false; NUM_OFF_CODES];
        for &c in &streams.off_codes {
            let idx = usize::from(c);
            if idx < oc_lim { oc_seen[idx] = true; }
        }
        for s in 0..oc_slots {
            let idx = usize::from(OFF_CODE_1D_BASE) + s;
            if !oc_seen[idx] {
                oc_global[idx] = if pure_log2 {
                    (60 + (s as u16) * 2).min(96)
                } else {
                    (80 + ((s as u16) >> 2) * 2).min(100)
                };
            }
        }
        let mut off_code_cost = [oc_global; 4];
        for b in 0..4usize {
            if oc_tot[b] >= (oc_cap as u64) + 16 * 8 {
                let mut row = counts_to_q4_n(&oc_cnt[b], oc_tot[b]);
                for s in 0..oc_slots {
                    let idx = usize::from(OFF_CODE_1D_BASE) + s;
                    if oc_cnt[b][idx] == 1 { row[idx] = oc_global[idx]; }
                }
                off_code_cost[b] = row;
            }
        }
        Self {
            lit_cost, hi_delta: [[0i16; 16]; 16], lit_o1_map: None, lit_o1_costs: None,
            ll_code_cost, ml_code_cost, ml_base_lut, off_code_cost,
            off_base: OFF_CODE_1D_BASE, pure_log2, o0_est_bytes: 0,
        }
    }

    fn from_streams(
        streams: &Lz2dStreams, stride: usize, lit_bytes: &[u8], o1_cl: Option<&ClusteredSocketRans>,
    ) -> Self {
        let mut base = Self::from_streams_arena(streams, lit_bytes, false);
        base.off_base = if stride >= 4 { OFF_CODE_2D_BASE } else { OFF_CODE_1D_BASE };
        base.pure_log2 = false;
        if let Some(cl) = o1_cl {
            let mut map = [0u8; 256];
            let n = cl.socket_to_cluster.len().min(256);
            map[..n].copy_from_slice(&cl.socket_to_cluster[..n]);
            let mut tables = Vec::with_capacity(cl.models.len());
            for m in &cl.models {
                let (mut counts, mut total) = ([1u64; 256], 256u64);
                for (sym, &f) in m.freqs().iter().enumerate() {
                    let add = u64::from(f); counts[sym] += add; total += add;
                }
                tables.push(counts_to_q4_n(&counts, total));
            }
            base.lit_o1_map = Some(map);
            base.lit_o1_costs = Some(tables);
        }
        base
    }

    #[inline]
    fn literal_cost(&self, lit_sym: u8, prev_byte: u8) -> u32 {
        if let (Some(ref map), Some(ref costs)) = (&self.lit_o1_map, &self.lit_o1_costs) {
            if let Some(tbl) = costs.get(usize::from(map[usize::from(prev_byte)])) {
                return u32::from(tbl[usize::from(lit_sym)]);
            }
        }
        let base = i32::from(self.lit_cost[usize::from(lit_sym)]);
        let delta = i32::from(self.hi_delta[usize::from(prev_byte >> 4)][usize::from(lit_sym >> 4)]);
        (base + delta).max(4).min(224) as u32
    }

    #[inline]
    fn ll_base_cost(&self, lit_run: u16) -> (u32, usize) {
        let (ll_code, _, ll_ebits) = len_to_code(usize::from(lit_run), LL_EXACT_MAX);
        let ll_idx = usize::from(ll_code).min(NUM_LL_CODES - 1);
        (u32::from(self.ll_code_cost[ll_idx]) + u32::from(ll_ebits) * 16, usize::from(lit_run == 0))
    }

    #[inline]
    fn off_extra_cost(&self, off_code: u8) -> (u32, usize) {
        let oc_idx = usize::from(off_code).min(NUM_OFF_CODES - 1);
        let mut extra = 0u32;
        if off_code >= self.off_base {
            let slot = off_code - self.off_base;
            if self.pure_log2 {
                extra = u32::from(slot) * 16;
            } else if slot >= 4 {
                extra = u32::from((slot >> 1) - 1) * 16;
            }
        }
        (extra, oc_idx)
    }

    #[inline(always)]
    fn match_len_total_fixed3(&self, fixed3: u32, ml_ctx: usize, mlen: usize) -> u32 {
        if mlen <= 64 {
            fixed3.saturating_add(u32::from(self.ml_base_lut[ml_ctx][mlen]))
        } else {
            let (ml_code, _, ml_ebits) = len_to_code(mlen - 2, ML_EXACT_MAX);
            let ml_idx = usize::from(ml_code).min(NUM_ML_CODES - 1);
            fixed3
                .saturating_add(u32::from(self.ml_code_cost[ml_ctx][ml_idx]))
                .saturating_add(u32::from(ml_ebits) * 16)
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct DpStateNode {
    prev: u32,
    offset: u32,
    lit_run: u16,
    off_code: u8,
    is_match: u8,
    reps: [u32; 4],
    _pad: u32,
}
const _: () = assert!(core::mem::size_of::<DpStateNode>() == 32);

impl Default for DpStateNode {
    #[inline]
    fn default() -> Self {
        Self {
            prev: 0, offset: 0, lit_run: 0, off_code: 0, is_match: 0,
            reps: [1, 2, 3, 4], _pad: 0,
        }
    }
}

#[derive(Default)]
struct Lz2dStreams {
    ll_codes: Vec<u8>,
    ml_codes: Vec<u8>,
    off_codes: Vec<u8>,
    lit_positions: Vec<usize>,
    lit_rep0: Vec<usize>,
}

impl Lz2dStreams {
    fn clear(&mut self) {
        self.ll_codes.clear(); self.ml_codes.clear(); self.off_codes.clear();
        self.lit_positions.clear(); self.lit_rep0.clear();
    }

    fn push_packet(
        &mut self, bw: &mut RawBitWriter<'_>, off_base: u8, pure_log2: bool,
        lit_start: usize, lit_len: usize,
        rep0_during_lits: usize, match_spec: Option<(usize, u8, usize)>,
    ) {
        let (ll_code, ll_ex, ll_eb) = len_to_code(lit_len, LL_EXACT_MAX);
        self.ll_codes.push(ll_code);
        bw.write(ll_ex, ll_eb);
        for i in 0..lit_len {
            self.lit_positions.push(lit_start + i);
            self.lit_rep0.push(rep0_during_lits);
        }
        if let Some((mlen, off_code, offset)) = match_spec {
            let (ml_code, ml_ex, ml_eb) = len_to_code(mlen.saturating_sub(2), ML_EXACT_MAX);
            self.ml_codes.push(ml_code);
            bw.write(ml_ex, ml_eb);
            self.off_codes.push(off_code);
            if off_code >= off_base {
                if pure_log2 {
                    let (_, extra, ebits) = offset_to_log2(offset);
                    bw.write(extra as u32, ebits);
                } else {
                    let (_, extra, ebits) = offset_to_half_log2(offset);
                    bw.write(extra, ebits);
                }
            }
        } else {
            self.ml_codes.push(ML_CODE_NONE);
        }
    }
}

#[inline]
pub(crate) fn active_rep_offsets(reps: &[usize; 4], zero_lits: bool) -> [usize; 4] {
    if zero_lits { [reps[1], reps[2], reps[3], reps[0].saturating_sub(1).max(1)] } else { *reps }
}

const DP_RING_SIZE: usize = 512;
const DP_RING_MASK: usize = DP_RING_SIZE - 1;
const DP_MAX_SPAN: usize = 128;
const DP_SOFT_COMMIT: usize = 256;
const DP_HARD_COMMIT: usize = 380;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TagBucket8([u32; 8]);
const _: () = assert!(core::mem::size_of::<TagBucket8>() == 32);

#[repr(C, align(64))]
struct DpStateRing([DpStateNode; DP_RING_SIZE]);

#[repr(C, align(64))]
struct DpState {
    cost: [u32; DP_RING_SIZE],
    state: DpStateRing,
}

impl DpState {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            cost: [u32::MAX; DP_RING_SIZE],
            state: DpStateRing([DpStateNode::default(); DP_RING_SIZE]),
        })
    }

    #[inline(always)]
    fn relax_len(
        &mut self, dst: usize, c: u32, prev: u32, offset: u32, off_code: u8, next_reps: [u32; 4],
    ) {
        let slot = dst & DP_RING_MASK;
        if c < self.cost[slot] {
            self.cost[slot] = c;
            self.state.0[slot] = DpStateNode {
                prev, offset, lit_run: 0, off_code, is_match: 1, reps: next_reps, _pad: 0,
            };
        }
    }

    #[inline]
    fn relax_match_pre(
        &mut self, pos: usize, base_plus_ll: u32, ml_ctx: usize, reps_u32: [u32; 4], code: u8,
        off: usize, mlen: usize, min_relax: usize, relax_limit: usize,
        fj_thresh: usize, costs: &CostModelQ4,
        fast_jump: &mut Option<(usize, usize, u8)>, max_written: &mut usize,
    ) -> u32 {
        let eff_fj = fj_thresh.min(DP_MAX_SPAN + 1);
        if mlen >= eff_fj && fast_jump.map_or(true, |b| mlen > b.0) {
            *fast_jump = Some((mlen, off, code));
        }
        if mlen > DP_MAX_SPAN { return u32::MAX; }
        let (off_extra, oc_idx) = costs.off_extra_cost(code);
        let fixed = base_plus_ll.saturating_add(off_extra);
        let fixed3 = fixed.saturating_add(u32::from(costs.off_code_cost[3][oc_idx]));
        let (prev_u32, off_u32) = (pos as u32, off as u32);
        let next_reps = mtf_update_u32(reps_u32, off_u32);
        let relax_cap = mlen.min(relax_limit).min(64);
        let ml_lut = &costs.ml_base_lut[ml_ctx];
        let mut lo = min_relax;
        if lo < 5 {
            let hi4 = relax_cap.min(4);
            for len in lo..=hi4 {
                let oc_b = (len - 2).min(3);
                let c = fixed
                    .saturating_add(u32::from(costs.off_code_cost[oc_b][oc_idx]))
                    .saturating_add(u32::from(ml_lut[len]));
                self.relax_len(pos + len, c, prev_u32, off_u32, code, next_reps);
            }
            lo = 5;
        }
        for len in lo..=relax_cap {
            let c = fixed3.saturating_add(u32::from(ml_lut[len]));
            self.relax_len(pos + len, c, prev_u32, off_u32, code, next_reps);
        }
        if mlen > relax_cap {
            if mlen > relax_cap + 1 && mlen - 1 >= min_relax {
                let l1 = mlen - 1;
                let c1 = costs.match_len_total_fixed3(fixed3, ml_ctx, l1);
                self.relax_len(pos + l1, c1, prev_u32, off_u32, code, next_reps);
            }
            let c = costs.match_len_total_fixed3(fixed3, ml_ctx, mlen);
            self.relax_len(pos + mlen, c, prev_u32, off_u32, code, next_reps);
        }
        let end = pos + mlen;
        if end > *max_written { *max_written = end; }
        self.cost[end & DP_RING_MASK]
    }

    #[inline]
    fn relax_match(
        &mut self, pos: usize, base_cost: u32, lit_run: u16, reps: [usize; 4], code: u8,
        off: usize, mlen: usize, min_relax: usize, relax_limit: usize,
        fj_thresh: usize, costs: &CostModelQ4,
        fast_jump: &mut Option<(usize, usize, u8)>, max_written: &mut usize,
    ) {
        let (ll_base, ml_ctx) = costs.ll_base_cost(lit_run);
        let reps_u32 = [reps[0] as u32, reps[1] as u32, reps[2] as u32, reps[3] as u32];
        let _ = self.relax_match_pre(
            pos, base_cost.saturating_add(ll_base), ml_ctx, reps_u32, code, off, mlen,
            min_relax, relax_limit, fj_thresh, costs, fast_jump, max_written,
        );
    }
}

#[repr(C, align(64))]
struct RingCommitState {
    committed_pos: usize,
    max_written: usize,
    lit_start: usize,
    lit_len: usize,
    bw_acc: u64,
    bw_bits: u32,
    reps: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<RingCommitState>() == 64);

impl RingCommitState {
    #[inline]
    fn new(init_r: [usize; 4]) -> Self {
        Self {
            committed_pos: 0,
            max_written: 0,
            lit_start: 0,
            lit_len: 0,
            bw_acc: 0,
            bw_bits: 0,
            reps: [init_r[0] as u32, init_r[1] as u32, init_r[2] as u32, init_r[3] as u32],
        }
    }

    #[inline(always)]
    fn mtf(&mut self, off: usize) {
        self.reps = mtf_update_u32(self.reps, off as u32);
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Probe6Ctx {
    pos: usize,
    max_len: usize,
    cur_v4: u32,
    epoch_base: u32,
    early_stop: u16,
    best_rep: u16,
    off_base: u8,
    pure_log2: bool,
    _pad: [u8; 2],
}
const _: () = assert!(core::mem::size_of::<Probe6Ctx>() == 32);

#[repr(C, align(32))]
struct Pareto4 {
    off: [u32; 4],
    len: [u16; 4],
    code: [u8; 4],
    n: u8,
    _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<Pareto4>() == 32);

#[inline(always)]
fn update_cov_horizon(end: usize, ec: u32, cov_end: &mut usize, cov_cost: &mut u32) -> bool {
    if ec < u32::MAX {
        if ec < *cov_cost
            || (end > *cov_end
                && ec.saturating_sub(*cov_cost) <= ((end - *cov_end) as u32).saturating_mul(16))
        {
            *cov_end = end;
            *cov_cost = ec;
            return true;
        }
    }
    false
}

impl Pareto4 {
    #[inline(always)]
    fn new() -> Self {
        Self { off: [0; 4], len: [0; 4], code: [0; 4], n: 0, _pad: [0; 3] }
    }

    #[inline(always)]
    fn push(&mut self, mlen: usize, off: usize, code: u8) {
        let ml = mlen.min(u16::MAX as usize) as u16;
        let of = off as u32;
        let cnt = usize::from(self.n);
        for i in 0..cnt {
            if self.len[i] >= ml && self.code[i] <= code {
                return;
            }
        }
        let (mut nl, mut no, mut nc) = ([0u16; 4], [0u32; 4], [0u8; 4]);
        let (mut k, mut inserted) = (0usize, false);
        for i in 0..cnt {
            let (el, eo, ec) = (self.len[i], self.off[i], self.code[i]);
            if el <= ml && ec >= code { continue; }
            if !inserted && ml < el {
                if k < 4 {
                    nl[k] = ml; no[k] = of; nc[k] = code; k += 1;
                }
                inserted = true;
            }
            if k < 4 {
                nl[k] = el; no[k] = eo; nc[k] = ec; k += 1;
            } else {
                nl[3] = el; no[3] = eo; nc[3] = ec;
            }
        }
        if !inserted {
            if k < 4 {
                nl[k] = ml; no[k] = of; nc[k] = code; k += 1;
            } else {
                nl[3] = ml; no[3] = of; nc[3] = code;
            }
        }
        self.len = nl; self.off = no; self.code = nc; self.n = k as u8;
    }

    #[inline(always)]
    fn relax_all(
        &self, dp: &mut DpState, pos: usize, base_plus_ll: u32, ml_ctx: usize,
        reps_u32: [u32; 4], min_len: usize, eff_relax: usize, fj_thresh: usize,
        costs: &CostModelQ4, fast_jump: &mut Option<(usize, usize, u8)>,
        max_written: &mut usize, cov_end: &mut usize, cov_cost: &mut u32,
    ) -> bool {
        let mut min_r = min_len;
        let mut updated = false;
        let cnt = usize::from(self.n);
        for i in 0..cnt {
            let (mlen, off, code) = (usize::from(self.len[i]), self.off[i] as usize, self.code[i]);
            if mlen < min_r { continue; }
            let ec = dp.relax_match_pre(
                pos, base_plus_ll, ml_ctx, reps_u32, code, off, mlen,
                min_r, eff_relax, fj_thresh, costs, fast_jump, max_written,
            );
            if mlen >= 5 && update_cov_horizon(pos + mlen, ec, cov_end, cov_cost) {
                updated = true;
            }
            min_r = mlen + 1;
            if fast_jump.is_some() { break; }
        }
        updated
    }
}

#[inline(always)]
fn offset_code_for(off_base: u8, pure_log2: bool, off: usize) -> u8 {
    off_base + if pure_log2 { offset_to_log2(off).0 } else { offset_to_half_log2(off).0 }
}

/// Probe one 8-way tagged 6-byte lane in recency order into `Pareto4`.
#[inline(always)]
fn probe_tag6_lane(
    lane: &[u32; 8], rot_base: usize, mask: u8,
    data: &[u8], ctx: &Probe6Ctx, cur_b45: u16,
    best6: &mut usize, min_off6: &mut usize, found: &mut bool, pareto: &mut Pareto4,
) {
    let pos = ctx.pos;
    let mut cur_best = *best6;
    if cur_best >= ctx.max_len { return; }
    let mut cur_end_b = data[pos + cur_best];
    let mut rot = mask.rotate_right(rot_base as u32);
    for _ in 0..8 {
        if rot == 0 { break; }
        let rank = 7usize - (rot.leading_zeros() as usize);
        rot &= !(1u8 << rank);
        let entry = lane[(rot_base + rank) & 7];
        let cpos = (entry & EPOCH_MASK).wrapping_sub(ctx.epoch_base) as usize;
        if cpos >= pos || pos - cpos > MAX_OFFSET { continue; }
        if data[cpos + cur_best] != cur_end_b { continue; }
        let c45 = u16::from_le_bytes([data[cpos + 4], data[cpos + 5]]);
        if c45 != cur_b45 { continue; }
        let cv4 = u32::from_le_bytes([
            data[cpos], data[cpos + 1], data[cpos + 2], data[cpos + 3],
        ]);
        if cv4 != ctx.cur_v4 { continue; }
        let mlen = fast_match_len_from(data, cpos, pos, 6, ctx.max_len);
        if mlen <= cur_best { continue; }
        cur_best = mlen;
        *found = true;
        let off = pos - cpos;
        if off < *min_off6 { *min_off6 = off; }
        pareto.push(mlen, off, offset_code_for(ctx.off_base, ctx.pure_log2, off));
        if mlen >= ctx.max_len || mlen >= usize::from(ctx.early_stop) { break; }
        cur_end_b = data[pos + cur_best];
    }
    *best6 = cur_best;
}

/// Probe 2-way 8 B tagged 4-byte bucket into `Pareto4` without relaxing dominated candidates.
#[inline(always)]
fn probe_head4_pareto(
    old4: &[u32; 2], t4: u32, cur_v4: u32, epoch_base: u32, data: &[u8], pos: usize,
    max_len: usize, init_best: usize, best6: usize, min_off6: usize,
    off_base: u8, pure_log2: bool, pareto: &mut Pareto4,
) -> (usize, bool, usize) {
    let mut best4 = init_best;
    let mut found4 = false;
    let mut min_off4 = usize::MAX;
    for &entry in old4 {
        let cpos = (entry & EPOCH_MASK).wrapping_sub(epoch_base) as usize;
        if cpos >= pos || best4 >= max_len { break; }
        if (entry & TAG_MASK) != t4 { continue; }
        let off = pos - cpos;
        if off > MAX_OFFSET { continue; }
        let need = if off < min_off6 { best4 } else { best4.max(best6) };
        if need >= max_len || data[cpos + need] != data[pos + need] { continue; }
        let cv4 = u32::from_le_bytes([
            data[cpos], data[cpos + 1], data[cpos + 2], data[cpos + 3],
        ]);
        if cv4 != cur_v4 { continue; }
        let mlen = fast_match_len_from(data, cpos, pos, 4, max_len);
        if mlen > need {
            if mlen > best4 { best4 = mlen; }
            found4 = true;
            if off < min_off4 { min_off4 = off; }
            pareto.push(mlen, off, offset_code_for(off_base, pure_log2, off));
        }
    }
    (best4, found4, min_off4)
}

/// Probe near 2-way 3-byte bucket (`off < 4096`) into `Pareto4`.
#[inline(always)]
fn probe_head3_pareto(
    old3: &[u32; 2], t3: u32, cur_v3: u32, epoch_base: u32, data: &[u8], pos: usize,
    max_len: usize, min_match: usize, off_base: u8, pure_log2: bool, pareto: &mut Pareto4,
) {
    for &entry in old3 {
        let cpos = (entry & EPOCH_MASK).wrapping_sub(epoch_base) as usize;
        if cpos >= pos { break; }
        if (entry & TAG_MASK) != t3 { continue; }
        let off = pos - cpos;
        if off >= 4096 { continue; }
        let cv3 = u32::from(data[cpos]) | (u32::from(data[cpos + 1]) << 8)
            | (u32::from(data[cpos + 2]) << 16);
        if cv3 == cur_v3 {
            let mlen = fast_match_len_from(data, cpos, pos, 3, max_len);
            if mlen >= min_match {
                pareto.push(mlen, off, offset_code_for(off_base, pure_log2, off));
                break;
            }
        }
    }
}

struct DpScratch {
    dp: Box<DpState>,
    head3: Box<[[u32; 2]; HASH3_SIZE]>,
    head4: Box<[[u32; 2]; HASH4_SIZE]>,
    head6: Box<[TagBucket8; HASH6_BUCKETS]>,
    hand6: Box<[u8; HASH6_BUCKETS]>,
    streams: Lz2dStreams,
    raw_bits: Vec<u8>,
    path: Vec<(usize, usize, bool, u8, usize)>,
    epoch_base: u32,
    last_len: u32,
}

impl DpScratch {
    fn empty() -> Self {
        Self {
            dp: DpState::new_boxed(),
            head3: boxed_array([0u32; 2]),
            head4: boxed_array([0u32; 2]),
            head6: boxed_array(TagBucket8([0u32; 8])),
            hand6: boxed_array(0u8),
            streams: Lz2dStreams::default(),
            raw_bits: Vec::new(),
            path: Vec::new(),
            epoch_base: 1,
            last_len: 0,
        }
    }

    fn prepare(&mut self, n: usize) {
        cold_reserve(&mut self.path, DP_RING_SIZE);
        cold_reserve(&mut self.raw_bits, n + n / 2 + 64);
        cold_reserve(&mut self.streams.ll_codes, n / 2 + 16);
        cold_reserve(&mut self.streams.ml_codes, n / 2 + 16);
        cold_reserve(&mut self.streams.off_codes, n / 2 + 16);
        cold_reserve(&mut self.streams.lit_positions, n + 16);
        cold_reserve(&mut self.streams.lit_rep0, n + 16);
    }

    fn reset_epoch_only(&mut self, n: usize) {
        let next = self.epoch_base.saturating_add(self.last_len.saturating_add(1));
        if next >= EPOCH_LIMIT || next.saturating_add(n as u32) >= EPOCH_MASK {
            self.head3.fill([0; 2]);
            self.head4.fill([0; 2]);
            self.head6.fill(TagBucket8([0; 8]));
            self.epoch_base = 1;
        } else {
            self.epoch_base = next;
        }
        self.hand6.fill(0);
        self.last_len = n as u32;
    }

    fn reset_costs(&mut self, init_r: [usize; 4]) {
        self.dp.cost.fill(u32::MAX);
        self.dp.cost[0] = 0;
        self.dp.state.0[0] = DpStateNode {
            prev: 0, offset: 0, lit_run: 0, off_code: 0, is_match: 0,
            reps: [init_r[0] as u32, init_r[1] as u32, init_r[2] as u32, init_r[3] as u32],
            _pad: 0,
        };
    }

    fn reset_epoch(&mut self, n: usize, init_r: [usize; 4]) {
        self.reset_costs(init_r);
        self.reset_epoch_only(n);
    }

    /// Probe `head6` BEFORE committing `bkt.0[s0] = t6 | epos` to eliminate Zen 2 STLF stalls.
    #[inline]
    fn probe_and_insert_h6(
        &mut self, data: &[u8], ctx: &Probe6Ctx, init_best: usize, pareto: &mut Pareto4,
    ) -> (usize, bool, usize) {
        let pos = ctx.pos;
        let (b4, b5) = (data[pos + 4], data[pos + 5]);
        let v6 = u64::from(ctx.cur_v4) | (u64::from(b4) << 32) | (u64::from(b5) << 40);
        let (b6, t6) = hash6_bkt_tag(v6);
        let hand = self.hand6[b6];
        let s0 = usize::from(hand & 7);
        let bkt = &mut self.head6[b6];
        let mut best6 = init_best;
        let mut min_off6 = usize::MAX;
        let mut found = false;
        if hand != 0 {
            let cur_b45 = u16::from_le_bytes([b4, b5]);
            let raw_m0 = run_probe_tag8_ballot(&bkt.0, TAG_MASK, t6) as u8;
            let m0 = if hand < 8 { raw_m0 & ((1u8 << s0) - 1) } else { raw_m0 };
            if m0 != 0 {
                probe_tag6_lane(
                    &bkt.0, s0, m0, data, ctx, cur_b45,
                    &mut best6, &mut min_off6, &mut found, pareto,
                );
            }
        }
        let epos = self.epoch_base.wrapping_add(pos as u32) & EPOCH_MASK;
        bkt.0[s0] = t6 | epos;
        self.hand6[b6] = if hand < 8 { hand + 1 } else { 8 | ((hand + 1) & 7) };
        (best6, found, min_off6)
    }

    #[inline(always)]
    fn insert_hashes_h34(
        &mut self, data: &[u8], pos: usize,
    ) -> ([u32; 2], u32, u32, [u32; 2], u32, u32) {
        let epos = self.epoch_base.wrapping_add(pos as u32) & EPOCH_MASK;
        let rem = data.len() - pos;
        let (mut old3, mut t3, mut cur_v3) = ([0u32; 2], 0u32, 0u32);
        let (mut old4, mut t4, mut cur_v4) = ([0u32; 2], 0u32, 0u32);
        if rem >= 4 {
            cur_v4 = u32::from_le_bytes([
                data[pos], data[pos + 1], data[pos + 2], data[pos + 3],
            ]);
            cur_v3 = cur_v4 & 0x00FF_FFFF;
            let (b3, it3) = hash3_bkt_tag(cur_v3);
            t3 = it3;
            let s3 = &mut self.head3[b3];
            old3 = *s3;
            *s3 = [t3 | epos, old3[0]];
            let (o4, it4) = self.insert_h4_only(cur_v4, pos);
            old4 = o4;
            t4 = it4;
        } else if rem >= 3 {
            cur_v3 = u32::from(data[pos]) | (u32::from(data[pos + 1]) << 8)
                | (u32::from(data[pos + 2]) << 16);
            let (b3, it3) = hash3_bkt_tag(cur_v3);
            t3 = it3;
            let s3 = &mut self.head3[b3];
            old3 = *s3;
            *s3 = [t3 | epos, old3[0]];
        }
        (old3, t3, cur_v3, old4, t4, cur_v4)
    }

    #[inline(always)]
    fn insert_h4_only(&mut self, cur_v4: u32, pos: usize) -> ([u32; 2], u32) {
        let epos = self.epoch_base.wrapping_add(pos as u32) & EPOCH_MASK;
        let (b4, t4) = hash4_bkt_tag(cur_v4);
        let s4 = &mut self.head4[b4];
        let old4 = *s4;
        *s4 = [t4 | epos, old4[0]];
        (old4, t4)
    }

    #[inline(always)]
    fn insert_skip_h6(&mut self, data: &[u8], pos: usize) {
        if pos + 6 <= data.len() {
            let epos = self.epoch_base.wrapping_add(pos as u32) & EPOCH_MASK;
            let w = &data[pos..pos + 6];
            let v4 = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let v6 = u64::from(v4) | (u64::from(w[4]) << 32) | (u64::from(w[5]) << 40);
            let (b6, t6) = hash6_bkt_tag(v6);
            let hand = self.hand6[b6];
            self.head6[b6].0[usize::from(hand & 7)] = t6 | epos;
            self.hand6[b6] = if hand < 8 { hand + 1 } else { 8 | ((hand + 1) & 7) };
        }
    }

    #[inline(always)]
    fn insert_only(&mut self, data: &[u8], pos: usize) {
        if pos + 6 <= data.len() {
            let w = &data[pos..pos + 4];
            let v4 = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let _ = self.insert_h4_only(v4, pos);
            self.insert_skip_h6(data, pos);
        }
    }

    #[inline]
    fn trace_ring_chunk16(
        &mut self, mut cur: usize, stop: usize,
    ) -> usize {
        let ring = &self.dp.state;
        for _ in 0..16 {
            if cur <= stop { break; }
            let nd = ring.0[cur & DP_RING_MASK];
            let prev = nd.prev as usize;
            if prev >= cur { return stop; }
            self.path.push((prev, cur - prev, nd.is_match != 0, nd.off_code, nd.offset as usize));
            cur = prev;
        }
        cur
    }

    fn commit_ring_to(
        &mut self, target: usize, clear_future: bool, off_base: u8, pure_log2: bool,
        cs: &mut RingCommitState,
    ) {
        if target > cs.committed_pos {
            self.path.clear();
            let mut cur = target;
            for _ in 0..32 {
                if cur <= cs.committed_pos { break; }
                cur = self.trace_ring_chunk16(cur, cs.committed_pos);
            }
            self.path.reverse();
            let mut bw = RawBitWriter { buf: &mut self.raw_bits, acc: cs.bw_acc, bits: cs.bw_bits };
            for &(start, len, is_match, off_code, off) in &self.path {
                if !is_match {
                    if cs.lit_len == 0 { cs.lit_start = start; }
                    cs.lit_len += len;
                } else {
                    self.streams.push_packet(
                        &mut bw, off_base, pure_log2, cs.lit_start, cs.lit_len, cs.reps[0] as usize,
                        Some((len, off_code, off)),
                    );
                    cs.mtf(off);
                    cs.lit_len = 0;
                }
            }
            cs.bw_acc = bw.acc;
            cs.bw_bits = bw.bits;
            let mut p = cs.committed_pos;
            for _ in 0..DP_RING_SIZE {
                if p >= target { break; }
                self.dp.cost[p & DP_RING_MASK] = u32::MAX;
                p += 1;
            }
            cs.committed_pos = target;
        }
        if clear_future && target < cs.max_written {
            let mut q = target + 1;
            for _ in 0..DP_RING_SIZE {
                if q > cs.max_written { break; }
                self.dp.cost[q & DP_RING_MASK] = u32::MAX;
                q += 1;
            }
            cs.max_written = target;
        }
    }

    /// Find exact Lowest Common Ancestor (`<= pos`) of all active ring frontier nodes in `O(hi - committed)`.
    #[inline]
    fn find_survivor_anchor(&self, pos: usize, committed: usize, max_written: usize) -> (usize, usize) {
        let hi = max_written.min(pos + DP_MAX_SPAN);
        let mut q_best = pos;
        let mut best_adj = u32::MAX;
        let mut cnt = [0u16; DP_RING_SIZE];
        let mut total_live = 0u16;
        for q in pos..=hi {
            let slot = q & DP_RING_MASK;
            let c = self.dp.cost[slot];
            if c == u32::MAX { continue; }
            let adj = c.saturating_sub(((q - pos) as u32) * 32);
            if adj < best_adj {
                best_adj = adj;
                q_best = q;
            }
            cnt[slot] = 1;
            total_live += 1;
        }
        if total_live == 0 { return (committed, q_best); }
        let ring = &self.dp.state.0;
        let mut u = hi;
        while u > committed {
            let slot = u & DP_RING_MASK;
            let c = cnt[slot];
            if c != 0 {
                if u <= pos && c == total_live {
                    return (u, q_best);
                }
                let prev = ring[slot].prev as usize;
                if prev >= u || prev <= committed {
                    return (committed, q_best);
                }
                cnt[prev & DP_RING_MASK] += c;
            }
            u -= 1;
        }
        (committed, q_best)
    }

    #[inline]
    fn maybe_commit_ring(
        &mut self, pos: usize, off_base: u8, pure_log2: bool, cs: &mut RingCommitState,
    ) {
        let span = pos.saturating_sub(cs.committed_pos);
        if span >= DP_HARD_COMMIT {
            let (anchor, q_best) = self.find_survivor_anchor(pos, cs.committed_pos, cs.max_written);
            if anchor > cs.committed_pos && pos.saturating_sub(anchor) <= 320 {
                self.commit_ring_to(anchor, false, off_base, pure_log2, cs);
            } else {
                self.commit_ring_to(q_best, true, off_base, pure_log2, cs);
            }
        } else if span >= DP_SOFT_COMMIT && pos >= cs.max_written {
            self.commit_ring_to(pos, false, off_base, pure_log2, cs);
        }
    }

    fn emit_long_jump(
        &mut self, pos: usize, jump_len: usize, jump_off: usize, jump_code: u8,
        off_base: u8, pure_log2: bool, costs: &CostModelQ4, cs: &mut RingCommitState,
    ) {
        self.commit_ring_to(pos, true, off_base, pure_log2, cs);
        let pslot = pos & DP_RING_MASK;
        let base_cost = self.dp.cost[pslot];
        let cur_lit_run = self.dp.state.0[pslot].lit_run;
        self.dp.cost[pslot] = u32::MAX;
        let (ll_base, ml_ctx) = costs.ll_base_cost(cur_lit_run);
        let (off_extra, oc_idx) = costs.off_extra_cost(jump_code);
        let fixed3 = base_cost
            .saturating_add(ll_base)
            .saturating_add(off_extra)
            .saturating_add(u32::from(costs.off_code_cost[3][oc_idx]));
        let jump_cost = costs.match_len_total_fixed3(fixed3, ml_ctx, jump_len);
        let mut bw = RawBitWriter { buf: &mut self.raw_bits, acc: cs.bw_acc, bits: cs.bw_bits };
        self.streams.push_packet(
            &mut bw, off_base, pure_log2, cs.lit_start, cs.lit_len, cs.reps[0] as usize,
            Some((jump_len, jump_code, jump_off)),
        );
        cs.bw_acc = bw.acc;
        cs.bw_bits = bw.bits;
        cs.mtf(jump_off);
        cs.lit_len = 0;
        let end_pos = pos + jump_len;
        let eslot = end_pos & DP_RING_MASK;
        self.dp.cost[eslot] = jump_cost;
        self.dp.state.0[eslot] = DpStateNode {
            prev: end_pos as u32, offset: 0, lit_run: 0, off_code: 0, is_match: 0,
            reps: cs.reps, _pad: 0,
        };
        cs.committed_pos = end_pos;
        cs.max_written = end_pos;
    }

    fn finish_ring(
        &mut self, n: usize, off_base: u8, pure_log2: bool, cs: &mut RingCommitState,
    ) -> u32 {
        let final_cost = self.dp.cost[n & DP_RING_MASK];
        self.commit_ring_to(n, false, off_base, pure_log2, cs);
        if cs.lit_len > 0 {
            let mut bw = RawBitWriter { buf: &mut self.raw_bits, acc: cs.bw_acc, bits: cs.bw_bits };
            self.streams.push_packet(
                &mut bw, off_base, pure_log2, cs.lit_start, cs.lit_len, cs.reps[0] as usize, None,
            );
            cs.bw_acc = bw.acc;
            cs.bw_bits = bw.bits;
        }
        let bw = RawBitWriter { buf: &mut self.raw_bits, acc: cs.bw_acc, bits: cs.bw_bits };
        bw.finish();
        final_cost
    }
}

#[inline(always)]
fn relax_lit_step(
    dp: &mut DpState, data: &[u8], pos: usize, base_cost: u32, cur_lit_run: u16,
    cur_reps_u32: [u32; 4], stride: usize, lit_xform: u8, fast_raw_lit: bool,
    lit_o1_8: Option<&[[u16; 256]; 8]>, use_pm_diff: bool, costs: &CostModelQ4,
    max_written: &mut usize,
) {
    let next_lit_cost = if let Some(tbl) = lit_o1_8 {
        let b = data[pos];
        let r0 = cur_reps_u32[0] as usize;
        if use_pm_diff && cur_lit_run == 0 && pos >= r0 && r0 > 0 {
            let sym = b.wrapping_sub(data[pos - r0]);
            base_cost.saturating_add(u32::from(tbl[7][usize::from(sym)]))
        } else {
            let prev_b = if pos > 0 { data[pos - 1] } else { 0 };
            base_cost.saturating_add(u32::from(tbl[o1_class7(prev_b)][usize::from(b)]))
        }
    } else if fast_raw_lit {
        let b = data[pos];
        let prev_b = if pos > 0 { data[pos - 1] } else { 0 };
        let raw = i32::from(costs.lit_cost[usize::from(b)])
            + i32::from(costs.hi_delta[usize::from(prev_b >> 4)][usize::from(b >> 4)]);
        let lc = if raw < 4 { 4 } else if raw > 224 { 224 } else { raw };
        base_cost.saturating_add(lc as u32)
    } else {
        let pred = predict_literal(data, pos, cur_reps_u32[0] as usize, stride, lit_xform);
        let lit_sym = data[pos].wrapping_sub(pred);
        let prev_b = if pos > 0 { data[pos - 1] } else { 0 };
        base_cost.saturating_add(costs.literal_cost(lit_sym, prev_b))
    };
    let dst = pos + 1;
    let slot = dst & DP_RING_MASK;
    if next_lit_cost < dp.cost[slot] {
        dp.cost[slot] = next_lit_cost;
        dp.state.0[slot] = DpStateNode {
            prev: pos as u32, offset: 0,
            lit_run: cur_lit_run.saturating_add(1), off_code: 0, is_match: 0,
            reps: cur_reps_u32, _pad: 0,
        };
    }
    if dst > *max_written { *max_written = dst; }
}

#[inline(always)]
fn relax_rep_cands(
    dp: &mut DpState, data: &[u8], pos: usize, base_cost: u32, cur_lit_run: u16,
    reps_usize: [usize; 4], rep_cands: &[usize; 4], max_len: usize, fast_1d: bool,
    eff_relax: usize, fj_thresh: usize, costs: &CostModelQ4,
    fast_jump: &mut Option<(usize, usize, u8)>, max_written: &mut usize,
) -> usize {
    let mut best_rep_len = 0usize;
    for (r_idx, &off) in rep_cands.iter().enumerate() {
        if off == 0 || off > pos { continue; }
        let cpos = pos - off;
        if data[cpos] == data[pos] && data[cpos + 1] == data[pos + 1] {
            let mlen = match_len_at(data, cpos, pos, max_len);
            if mlen > best_rep_len || !fast_1d {
                let min_r = if fast_1d && best_rep_len >= 2 { best_rep_len + 1 } else { 2 };
                best_rep_len = best_rep_len.max(mlen);
                dp.relax_match(
                    pos, base_cost, cur_lit_run, reps_usize, r_idx as u8, off, mlen, min_r,
                    eff_relax, fj_thresh, costs, fast_jump, max_written,
                );
            }
        }
    }
    best_rep_len
}

#[inline]
fn advance_after_jump(
    scratch: &mut DpScratch, data: &[u8], pos: usize, n: usize,
    jump_len: usize, jump_off: usize, jump_code: u8,
    off_base: u8, pure_log2: bool, insert_cap: usize,
    costs: &CostModelQ4, cs: &mut RingCommitState,
) -> usize {
    let end_pos = pos + jump_len;
    if jump_len > DP_MAX_SPAN {
        scratch.emit_long_jump(pos, jump_len, jump_off, jump_code, off_base, pure_log2, costs, cs);
    }
    let cap = (pos + insert_cap).min(end_pos.min(n.saturating_sub(5)));
    for k in (pos + 1)..cap { scratch.insert_skip_h6(data, k); }
    end_pos
}

fn parse_arrival_dp(
    data: &[u8], stride: usize, min_match_1d: usize,
    relax_limit: usize, lit_xform: u8, costs: &CostModelQ4, scratch: &mut DpScratch,
) -> u32 {
    let n = data.len();
    scratch.streams.clear();
    scratch.raw_bits.clear();
    if n == 0 { return 0; }

    let use_2d_shell = stride >= 4;
    let fast_1d = relax_limit <= 12 && !use_2d_shell;
    let eff_relax = if fast_1d { 6usize } else { relax_limit };
    let fast_raw_lit = lit_xform == LIT_XFORM_RAW && costs.lit_o1_map.is_none();
    let off_base = if use_2d_shell { OFF_CODE_2D_BASE } else { OFF_CODE_1D_BASE };
    let shell = build_shell_table(stride);
    let init_r = initial_reps(stride);
    scratch.reset_epoch(n, init_r);
    let epoch_base = scratch.epoch_base;
    let mut cs = RingCommitState::new(init_r);

    let fj_thresh = if fast_1d { 36usize } else if relax_limit <= 12 { 64 } else { 128 };
    let interior_skip_min = if fast_1d { 16usize } else if relax_limit <= 12 { 16 } else { 256 };
    let (mut skip_chain_start, mut skip_chain_until) = (0usize, 0usize);

    let mut pos = 0usize;
    while pos < n {
        scratch.maybe_commit_ring(pos, off_base, false, &mut cs);
        let pslot = pos & DP_RING_MASK;
        let base_cost = scratch.dp.cost[pslot];
        if base_cost == u32::MAX {
            pos += 1;
            continue;
        }
        let cur_nd = scratch.dp.state.0[pslot];
        let cur_lit_run = cur_nd.lit_run;
        let cur_reps_u32 = cur_nd.reps;
        let reps_usize = [
            cur_reps_u32[0] as usize, cur_reps_u32[1] as usize,
            cur_reps_u32[2] as usize, cur_reps_u32[3] as usize,
        ];
        let max_len = n - pos;

        // 1. Literal step `pos -> pos + 1`.
        relax_lit_step(
            &mut scratch.dp, data, pos, base_cost, cur_lit_run, cur_reps_u32,
            stride, lit_xform, fast_raw_lit, None, false, costs, &mut cs.max_written,
        );
        if max_len < 2 {
            pos += 1;
            continue;
        }

        let skip_chains = pos >= skip_chain_start && pos < skip_chain_until;
        let rep_cands = active_rep_offsets(&reps_usize, cur_lit_run == 0);
        let mut fast_jump: Option<(usize, usize, u8)> = None;

        if fast_1d && skip_chains {
            scratch.insert_only(data, pos);
            let off = rep_cands[0];
            if off > 0 && off <= pos {
                let cpos = pos - off;
                if data[cpos] == data[pos] && data[cpos + 1] == data[pos + 1] {
                    let mlen = match_len_at(data, cpos, pos, max_len);
                    scratch.dp.relax_match(
                        pos, base_cost, cur_lit_run, reps_usize, 0, off, mlen, 2,
                        eff_relax, fj_thresh, costs, &mut fast_jump, &mut cs.max_written,
                    );
                }
            }
            if let Some((jl, jo, jc)) = fast_jump {
                pos = advance_after_jump(
                    scratch, data, pos, n, jl, jo, jc, off_base, false, 64, costs, &mut cs,
                );
            } else {
                pos += 1;
            }
            continue;
        }

        let (old3, t3, cur_v3, old4, t4, cur_v4) = scratch.insert_hashes_h34(data, pos);

        // 2. Check 4 MTF repeat offsets (`0..4`).
        let best_rep_len = relax_rep_cands(
            &mut scratch.dp, data, pos, base_cost, cur_lit_run, reps_usize, &rep_cands,
            max_len, fast_1d, eff_relax, fj_thresh, costs, &mut fast_jump, &mut cs.max_written,
        );

        // 3. Check 32 zero-extra-bit 2D stride-shell offsets (`4..36`) in 2D mode.
        let mut best_shell_len = 0usize;
        if use_2d_shell {
            let mut best_shell = 1usize;
            for (slot, &off) in shell.iter().enumerate() {
                if off == 0 || off > pos || rep_cands.contains(&off) { continue; }
                let cpos = pos - off;
                if data[cpos] == data[pos] && data[cpos + 1] == data[pos + 1] {
                    let mlen = match_len_at(data, cpos, pos, max_len);
                    if mlen > best_shell {
                        best_shell = mlen; best_shell_len = mlen;
                        scratch.dp.relax_match(
                            pos, base_cost, cur_lit_run, reps_usize, (4 + slot) as u8, off, mlen,
                            2, eff_relax, fj_thresh, costs, &mut fast_jump, &mut cs.max_written,
                        );
                    }
                }
            }
        }

        // 4. Unified Pareto-undominated probe across `head6`, `head4`, and near `head3`.
        let (ll_base, ml_ctx) = costs.ll_base_cost(cur_lit_run);
        let base_plus_ll = base_cost.saturating_add(ll_base);
        let mut pareto = Pareto4::new();
        let (best6, found6, min_off6) = if pos + 6 <= n && !skip_chains && best_rep_len < 32
            && fast_jump.is_none()
        {
            let ctx = Probe6Ctx {
                pos, max_len, cur_v4, epoch_base, early_stop: 64,
                best_rep: best_rep_len.min(u16::MAX as usize) as u16,
                off_base, pure_log2: false, _pad: [0; 2],
            };
            scratch.probe_and_insert_h6(data, &ctx, best_rep_len.max(5), &mut pareto)
        } else {
            if pos + 6 <= n { scratch.insert_skip_h6(data, pos); }
            (best_rep_len.max(5), false, usize::MAX)
        };
        let (best4, found4, min_off4) = if pos + 4 <= n && !skip_chains && best_rep_len < 16
            && (!found6 || best6 < 12) && fast_jump.is_none()
        {
            probe_head4_pareto(
                &old4, t4, cur_v4, epoch_base, data, pos, max_len,
                best_rep_len.max(3), if found6 { best6 } else { 0 }, min_off6,
                off_base, false, &mut pareto,
            )
        } else {
            (best_rep_len.max(3), false, usize::MAX)
        };
        if !skip_chains && min_match_1d <= 3 && max_len >= 3
            && best_rep_len < 6 && !found6 && min_off4 >= 4096 && fast_jump.is_none()
        {
            probe_head3_pareto(
                &old3, t3, cur_v3, epoch_base, data, pos, max_len,
                min_match_1d, off_base, false, &mut pareto,
            );
        }
        if pareto.n > 0 {
            let (mut ce, mut cc) = (0usize, u32::MAX);
            let _ = pareto.relax_all(
                &mut scratch.dp, pos, base_plus_ll, ml_ctx, cur_reps_u32,
                min_match_1d.max(best_rep_len + 1), eff_relax, fj_thresh, costs,
                &mut fast_jump, &mut cs.max_written, &mut ce, &mut cc,
            );
        }

        let best_pos_len = best_rep_len
            .max(best_shell_len)
            .max(if found4 { best4 } else { 0 })
            .max(if found6 { best6 } else { 0 });
        if best_pos_len >= interior_skip_min {
            let skip_to = pos.saturating_add(best_pos_len.saturating_sub(2)).min(n);
            if skip_to > skip_chain_until {
                if pos >= skip_chain_until { skip_chain_start = pos.saturating_add(2); }
                skip_chain_until = skip_to;
            }
        }

        if let Some((jl, jo, jc)) = fast_jump {
            pos = advance_after_jump(
                scratch, data, pos, n, jl, jo, jc, off_base, false, 64, costs, &mut cs,
            );
        } else {
            pos += 1;
        }
    }

    scratch.finish_ring(n, off_base, false, &mut cs)
}

#[inline(always)]
fn lit_cost_1d(
    data: &[u8], pos: usize, use_o1: bool,
    o1_map: &[u8; 256], o1_costs: &[[u16; 256]; O1_DP_BKTS], costs: &CostModelQ4,
) -> u32 {
    let b = data[pos];
    let prev_b = if pos > 0 { data[pos - 1] } else { 0 };
    if use_o1 {
        u32::from(o1_costs[usize::from(o1_map[usize::from(prev_b)])][usize::from(b)])
    } else {
        let raw = i32::from(costs.lit_cost[usize::from(b)])
            + i32::from(costs.hi_delta[usize::from(prev_b >> 4)][usize::from(b >> 4)]);
        (if raw < 4 { 4 } else if raw > 224 { 224 } else { raw }) as u32
    }
}

#[inline(always)]
fn fast_match_len_from(data: &[u8], a: usize, b: usize, mut m: usize, limit: usize) -> usize {
    if m + 8 <= limit {
        let sa = &data[a + m..a + m + 8];
        let sb = &data[b + m..b + m + 8];
        let va = u64::from_le_bytes([sa[0], sa[1], sa[2], sa[3], sa[4], sa[5], sa[6], sa[7]]);
        let vb = u64::from_le_bytes([sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7]]);
        let diff = va ^ vb;
        if diff != 0 { return m + (diff.trailing_zeros() as usize >> 3); }
        m += 8;
    }
    #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
    while m + 32 <= limit {
        let (Ok(sa), Ok(sb)) = (
            <&[u8; 32]>::try_from(&data[a + m..a + m + 32]),
            <&[u8; 32]>::try_from(&data[b + m..b + m + 32]),
        ) else { break; };
        let eq = run_match_eq32_len(sa, sb) as usize;
        m += eq;
        if eq < 32 { return m; }
    }
    while m + 8 <= limit {
        let sa = &data[a + m..a + m + 8];
        let sb = &data[b + m..b + m + 8];
        let va = u64::from_le_bytes([sa[0], sa[1], sa[2], sa[3], sa[4], sa[5], sa[6], sa[7]]);
        let vb = u64::from_le_bytes([sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7]]);
        let diff = va ^ vb;
        if diff != 0 { return m + (diff.trailing_zeros() as usize >> 3); }
        m += 8;
    }
    while m < limit && data[a + m] == data[b + m] { m += 1; }
    m
}

fn parse_1d_arrival_dp(
    data: &[u8], init_costs: &CostModelQ4, o1_map: &mut [u8; 256],
    o1_cnts: &mut [[u32; 256]; O1_DP_BKTS], o1_costs: &mut [[u16; 256]; O1_DP_BKTS],
    scratch: &mut DpScratch,
) -> u64 {
    const DOM_SHORT: u32 = 160;
    const DOM_LONG: u32 = 256;
    const COV_MIN: usize = 6;
    const LONG_MIN: usize = 10;
    const REP_SKIP_H: usize = 12;
    const SKIP4_B6: usize = 8;
    const EFF_RELAX: usize = 3;
    const FJ_THRESH: usize = 24;
    const EARLY_STOP_U16: u16 = 24;
    const O1_ALPHA: f64 = 24.0;
    const O1_HDR_Q4: f64 = 10.0;

    let n = data.len();
    scratch.streams.clear();
    scratch.raw_bits.clear();
    if n == 0 { return 0; }

    let init_r = initial_reps(0);
    scratch.reset_epoch(n, init_r);
    let epoch_base = scratch.epoch_base;
    let mut cs = RingCommitState::new(init_r);

    let mut costs = CostModelQ4 {
        lit_cost: init_costs.lit_cost,
        hi_delta: init_costs.hi_delta,
        lit_o1_map: None,
        lit_o1_costs: None,
        ll_code_cost: init_costs.ll_code_cost,
        ml_code_cost: init_costs.ml_code_cost,
        ml_base_lut: init_costs.ml_base_lut,
        off_code_cost: init_costs.off_code_cost,
        off_base: OFF_CODE_1D_BASE,
        pure_log2: false,
        o0_est_bytes: init_costs.o0_est_bytes,
    };
    let mut use_o1 = false;
    let mut next_recal = 512usize;
    let (mut cov_end, mut cov_cost, mut cov_slack) = (0usize, u32::MAX, 0u32);

    let mut pos = 0usize;
    while pos < n {
        scratch.maybe_commit_ring(pos, OFF_CODE_1D_BASE, false, &mut cs);
        if cs.max_written < cov_end || pos >= cov_end {
            cov_end = 0;
            cov_cost = u32::MAX;
            cov_slack = 0;
        }
        let pslot = pos & DP_RING_MASK;
        let base_cost = scratch.dp.cost[pslot];
        if base_cost == u32::MAX
            || (pos + 1 < cov_end && base_cost.saturating_add(cov_slack) >= cov_cost)
        {
            scratch.insert_skip_h6(data, pos);
            pos += 1;
            continue;
        }
        if pos >= next_recal {
            if scratch.streams.off_codes.len() >= 16 {
                let mut nc = CostModelQ4::from_streams_arena(&scratch.streams, &[], false);
                nc.lit_cost = init_costs.lit_cost;
                nc.hi_delta = init_costs.hi_delta;
                fill_o1_lit_costs_24(
                    &scratch.streams, data, o1_map, o1_cnts, o1_costs, O1_ALPHA, O1_HDR_Q4,
                );
                use_o1 = true;
                costs = nc;
            }
            next_recal = match next_recal {
                512 => 2048,
                2048 => 8192,
                8192 => 32_768,
                _ => usize::MAX,
            };
        }

        let cur_nd = scratch.dp.state.0[pslot];
        let cur_lit_run = cur_nd.lit_run;
        let cur_reps_u32 = cur_nd.reps;
        let max_len = n - pos;

        // 1. Literal step `pos -> pos + 1`.
        let lc = lit_cost_1d(data, pos, use_o1, o1_map, o1_costs, &costs);
        let nl = base_cost.saturating_add(lc);
        let dst = pos + 1;
        let dslot = dst & DP_RING_MASK;
        if nl < scratch.dp.cost[dslot] {
            scratch.dp.cost[dslot] = nl;
            scratch.dp.state.0[dslot] = DpStateNode {
                prev: pos as u32, offset: 0,
                lit_run: cur_lit_run.saturating_add(1), off_code: 0, is_match: 0,
                reps: cur_reps_u32, _pad: 0,
            };
        }
        if dst > cs.max_written { cs.max_written = dst; }
        if max_len < 2 {
            pos += 1;
            continue;
        }

        let cur_u16 = u16::from_le_bytes([data[pos], data[pos + 1]]);
        let mut fast_jump: Option<(usize, usize, u8)> = None;
        let (ll_base, ml_ctx) = costs.ll_base_cost(cur_lit_run);
        let base_plus_ll = base_cost.saturating_add(ll_base);

        // 2. Check 4 MTF repeat offsets (`0..4`) BEFORE hash table RMW.
        let reps_usize = [
            cur_reps_u32[0] as usize, cur_reps_u32[1] as usize,
            cur_reps_u32[2] as usize, cur_reps_u32[3] as usize,
        ];
        let rep_cands = active_rep_offsets(&reps_usize, cur_lit_run == 0);
        let mut best_rep_len = 0usize;
        for (r_idx, &off) in rep_cands.iter().enumerate() {
            if off == 0 || off > pos { continue; }
            let cpos = pos - off;
            if best_rep_len > 0
                && (best_rep_len >= max_len || data[cpos + best_rep_len] != data[pos + best_rep_len])
            {
                continue;
            }
            if u16::from_le_bytes([data[cpos], data[cpos + 1]]) == cur_u16 {
                let mlen = fast_match_len_from(data, cpos, pos, 2, max_len);
                if mlen > best_rep_len {
                    let min_r = if best_rep_len >= 2 { best_rep_len + 1 } else { 2 };
                    best_rep_len = mlen;
                    let ec = scratch.dp.relax_match_pre(
                        pos, base_plus_ll, ml_ctx, cur_reps_u32, r_idx as u8, off, mlen,
                        min_r, EFF_RELAX, FJ_THRESH, &costs,
                        &mut fast_jump, &mut cs.max_written,
                    );
                    if mlen >= COV_MIN
                        && update_cov_horizon(pos + mlen, ec, &mut cov_end, &mut cov_cost)
                    {
                        cov_slack = if mlen + 2 >= LONG_MIN { DOM_LONG } else { DOM_SHORT };
                    }
                    if fast_jump.is_some() { break; }
                }
            }
        }

        if fast_jump.is_some() || best_rep_len >= REP_SKIP_H {
            scratch.insert_skip_h6(data, pos);
            if let Some((jl, jo, jc)) = fast_jump {
                pos = advance_after_jump(
                    scratch, data, pos, n, jl, jo, jc, OFF_CODE_1D_BASE, false,
                    32, &costs, &mut cs,
                );
                cov_end = 0;
                cov_cost = u32::MAX;
                cov_slack = 0;
            } else {
                pos += 1;
            }
            continue;
        }

        // 3. Always-insert 2-way `head4` + pre-store `head6` probe (zero Zen 2 STLF stall).
        let mut pareto = Pareto4::new();
        let (cur_v4, old4, t4_h) = if max_len >= 4 {
            let cv4 = u32::from_le_bytes([
                data[pos], data[pos + 1], data[pos + 2], data[pos + 3],
            ]);
            let (o4, t4) = scratch.insert_h4_only(cv4, pos);
            (cv4, o4, t4)
        } else {
            (0u32, [0u32; 2], 0u32)
        };
        let (best6, found6, min_off6) = if max_len >= 6 {
            let ctx = Probe6Ctx {
                pos, max_len, cur_v4, epoch_base, early_stop: EARLY_STOP_U16,
                best_rep: best_rep_len.min(u16::MAX as usize) as u16,
                off_base: OFF_CODE_1D_BASE, pure_log2: false, _pad: [0; 2],
            };
            scratch.probe_and_insert_h6(data, &ctx, best_rep_len.max(5), &mut pareto)
        } else {
            (best_rep_len.max(5), false, usize::MAX)
        };

        let skip4 = found6 && (best6 >= SKIP4_B6 || (best6 >= 6 && min_off6 < 512));
        if max_len >= 4 && !skip4 {
            let _ = probe_head4_pareto(
                &old4, t4_h, cur_v4, epoch_base, data, pos, max_len,
                best_rep_len.max(3), if found6 { best6 } else { 0 }, min_off6,
                OFF_CODE_1D_BASE, false, &mut pareto,
            );
        }

        if pareto.n > 0 {
            let (mut ce_tmp, mut cc_tmp) = (cov_end, cov_cost);
            let updated = pareto.relax_all(
                &mut scratch.dp, pos, base_plus_ll, ml_ctx, cur_reps_u32,
                3usize.max(best_rep_len + 1), EFF_RELAX, FJ_THRESH, &costs,
                &mut fast_jump, &mut cs.max_written, &mut ce_tmp, &mut cc_tmp,
            );
            if updated && ce_tmp >= pos + COV_MIN {
                cov_end = ce_tmp;
                cov_cost = cc_tmp;
                cov_slack = if ce_tmp >= pos + LONG_MIN { DOM_LONG } else { DOM_SHORT };
            }
        }

        if let Some((jl, jo, jc)) = fast_jump {
            pos = advance_after_jump(
                scratch, data, pos, n, jl, jo, jc, OFF_CODE_1D_BASE, false,
                32, &costs, &mut cs,
            );
            cov_end = 0;
            cov_cost = u32::MAX;
            cov_slack = 0;
        } else {
            pos += 1;
        }
    }

    u64::from(scratch.finish_ring(n, OFF_CODE_1D_BASE, false, &mut cs))
}

#[inline]
fn keep_smaller(best: &mut Vec<u8>, cand: Vec<u8>) {
    if cand.len() < best.len() { *best = cand; }
}

#[inline]
pub(crate) fn write_bitpacked_freq(bw: &mut RawBitWriter<'_>, f: u16, bits: u32) {
    let v = u32::from(f.saturating_sub(1));
    if v == 0 {
        bw.write(0, 1);
    } else if v <= 2 {
        bw.write(1 | ((v - 1) << 2), 3);
    } else if v <= 6 {
        bw.write(3 | ((v - 3) << 3), 5);
    } else if v <= 22 {
        bw.write(7 | ((v - 7) << 4), 8);
    } else if v <= 54 {
        bw.write(15 | ((v - 23) << 5), 10);
    } else {
        bw.write(31 | (v << 5), (5 + bits) as u8);
    }
}

#[inline]
pub(crate) fn read_bitpacked_freq(
    br: &mut RawBitReader<'_>, total: u32, bits: u32, sum: &mut u32,
) -> Result<u16> {
    let v = if br.read(1)? == 0 {
        0u32
    } else if br.read(1)? == 0 {
        1 + br.read(1)?
    } else if br.read(1)? == 0 {
        3 + br.read(2)?
    } else if br.read(1)? == 0 {
        7 + br.read(4)?
    } else if br.read(1)? == 0 {
        23 + br.read(5)?
    } else {
        br.read(bits as u8)?
    };
    let f = v.checked_add(1).ok_or(Error::CorruptProbabilityTable)?;
    let next = sum.checked_add(f).ok_or(Error::CorruptProbabilityTable)?;
    if next >= total { return Err(Error::CorruptProbabilityTable); }
    *sum = next;
    Ok(f as u16)
}

fn read_compact_freqs<'a>(
    reader: &mut Reader<'a>, total: u32, ranged_bitmap: bool,
) -> Result<[u16; 256]> {
    let mut freqs = [0u16; 256];
    let tag = reader.read_u8()?;
    if tag == 0 {
        freqs[usize::from(reader.read_u8()?)] = total as u16;
        return Ok(freqs);
    }
    let mut sum = 0u32;
    if tag == 1 {
        let count = usize::from(reader.read_u8()?) + 1;
        if count > 32 { return Err(Error::CorruptProbabilityTable); }
        let mut prev: Option<u8> = None;
        for _ in 0..count {
            let sym = reader.read_u8()?;
            if prev.map_or(false, |p| sym <= p) { return Err(Error::CorruptProbabilityTable); }
            prev = Some(sym);
            freqs[usize::from(sym)] = read_checked_freq(reader, total, &mut sum)?;
        }
    } else if tag == 2 {
        let (lo, hi) = if ranged_bitmap {
            (usize::from(reader.read_u8()?), usize::from(reader.read_u8()?))
        } else {
            (0usize, 255usize)
        };
        if lo > hi { return Err(Error::CorruptProbabilityTable); }
        let bmp = reader.read_bytes(((hi - lo) >> 3) + 1)?;
        for s in lo..=hi {
            let d = s - lo;
            if (bmp[d >> 3] & (1u8 << (d & 7))) != 0 {
                freqs[s] = read_checked_freq(reader, total, &mut sum)?;
            }
        }
    } else if tag == 3 && ranged_bitmap {
        let bits = total.trailing_zeros();
        let (lo, hi) = (usize::from(reader.read_u8()?), usize::from(reader.read_u8()?));
        if lo >= hi { return Err(Error::CorruptProbabilityTable); }
        let bmp = reader.read_bytes(((hi - lo) >> 3) + 1)?;
        let d_hi = hi - lo;
        if (bmp[d_hi >> 3] & (1u8 << (d_hi & 7))) == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let rest = reader.read_rest();
        let mut br = RawBitReader::new(rest);
        for s in lo..hi {
            let d = s - lo;
            if (bmp[d >> 3] & (1u8 << (d & 7))) != 0 {
                freqs[s] = read_bitpacked_freq(&mut br, total, bits, &mut sum)?;
            }
        }
        freqs[hi] = (total - sum) as u16;
        sum = total;
        let used = br.finish_stream()?;
        *reader = Reader::new(&rest[used..]);
    } else if tag == 4 && ranged_bitmap {
        let bits = total.trailing_zeros();
        let count = usize::from(reader.read_u8()?) + 1;
        if count < 2 || count > 32 { return Err(Error::CorruptProbabilityTable); }
        let syms = reader.read_bytes(count)?;
        let mut prev: Option<u8> = None;
        for &sym in syms {
            if prev.map_or(false, |p| sym <= p) { return Err(Error::CorruptProbabilityTable); }
            prev = Some(sym);
        }
        let rest = reader.read_rest();
        let mut br = RawBitReader::new(rest);
        for &sym in &syms[..count - 1] {
            freqs[usize::from(sym)] = read_bitpacked_freq(&mut br, total, bits, &mut sum)?;
        }
        freqs[usize::from(syms[count - 1])] = (total - sum) as u16;
        sum = total;
        let used = br.finish_stream()?;
        *reader = Reader::new(&rest[used..]);
    } else {
        return Err(Error::CorruptProbabilityTable);
    }
    if sum != total { return Err(Error::CorruptProbabilityTable); }
    Ok(freqs)
}

#[inline(always)]
fn fast_log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000) - 1.0;
    (exp as f64) + m * (1.343 - 0.343 * m)
}

#[inline(always)]
pub(crate) fn fast_log2_u64(x: u64) -> f64 { fast_log2_f64(x as f64) }

#[inline]
fn seq_hdr_bits(nnz: usize, _lo: usize, _hi: usize) -> f64 {
    if nnz <= 1 { 16.0 } else if nnz <= 32 { 16.0 + (nnz as f64) * 18.0 }
    else { 264.0 + (nnz as f64) * 10.0 }
}

fn normalize_counts_n<const M: usize>(counts: &[u64; M], scale_total: u32) -> [u16; M] {
    let mut freqs = [0u16; M];
    let (mut total, mut nnz, mut max_sym, mut max_c) = (0u64, 0usize, 0usize, 0u64);
    let mut nz_syms = [0u8; M];
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            nz_syms[nnz] = s as u8;
            total += c; nnz += 1;
            if c > max_c { max_c = c; max_sym = s; }
        }
    }
    if nnz == 0 { freqs[0] = scale_total as u16; return freqs; }
    if nnz == 1 { freqs[max_sym] = scale_total as u16; return freqs; }
    let scale_mul = (u128::from(scale_total) << 32) / u128::from(total);
    let cap = scale_total - (nnz as u32 - 1);
    let mut sum = 0u32;
    for &sb in &nz_syms[..nnz] {
        let s = usize::from(sb);
        let q = ((((u128::from(counts[s]) * scale_mul) + (1u128 << 31)) >> 32) as u32).max(1).min(cap);
        freqs[s] = q as u16;
        sum += q;
    }
    while sum < scale_total {
        let (mut best_s, mut best_c, mut best_f) = (max_sym, 0u128, 1u128);
        for &sb in &nz_syms[..nnz] {
            let s = usize::from(sb);
            let (c, f) = (u128::from(counts[s]), u128::from(freqs[s]));
            if c * best_f > best_c * f { best_s = s; best_c = c; best_f = f; }
        }
        freqs[best_s] += 1;
        sum += 1;
    }
    while sum > scale_total {
        let (mut best_s, mut best_c, mut best_fm1) = (max_sym, u128::MAX, 1u128);
        for &sb in &nz_syms[..nnz] {
            let s = usize::from(sb);
            let f = u128::from(freqs[s]);
            if f > 1 {
                let (c, fm1) = (u128::from(counts[s]), f - 1);
                if best_c == u128::MAX || c * best_fm1 < best_c * fm1 {
                    best_s = s; best_c = c; best_fm1 = fm1;
                }
            }
        }
        freqs[best_s] -= 1;
        sum -= 1;
    }
    freqs
}

#[inline]
pub(crate) fn normalize_counts_bits(counts: &[u64; 256], scale_total: u32) -> [u16; 256] {
    normalize_counts_n::<256>(counts, scale_total)
}

pub(crate) fn fill_lut_bits<const N: usize, const BITS: u32>(
    freqs: &[u16; 256], lut: &mut [u32; N],
) {
    let mut cum = 0usize;
    let shift = 8 + BITS;
    for (sym, &f16) in freqs.iter().enumerate() {
        let f = usize::from(f16);
        if f == 0 { continue; }
        let base = (sym as u32) | (((f as u32) - 1) << shift);
        for bias in 0..f { lut[cum + bias] = base | ((bias as u32) << 8); }
        cum += f;
    }
}

fn write_compact_freqs(freqs: &[u16; 256], scale_bits: u32, out: &mut Vec<u8>) {
    let (mut nnz, mut lo, mut hi) = (0usize, 255usize, 0usize);
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 { nnz += 1; if s < lo { lo = s; } if s > hi { hi = s; } }
    }
    if nnz <= 1 { out.extend_from_slice(&[0u8, if nnz == 1 { lo as u8 } else { 0 }]); return; }
    let nbytes = ((hi - lo) >> 3) + 1;
    if nnz <= 32 && 1 + nnz < 2 + nbytes {
        out.push(4u8);
        out.push((nnz - 1) as u8);
        for (s, &f) in freqs.iter().enumerate() {
            if f > 0 { out.push(s as u8); }
        }
        let mut bw = RawBitWriter { buf: out, acc: 0, bits: 0 };
        for s in lo..hi {
            if freqs[s] > 0 { write_bitpacked_freq(&mut bw, freqs[s], scale_bits); }
        }
        bw.finish();
    } else {
        out.extend_from_slice(&[3u8, lo as u8, hi as u8]);
        let bmp_start = out.len();
        out.resize(bmp_start + nbytes, 0u8);
        for s in lo..=hi {
            if freqs[s] > 0 { out[bmp_start + ((s - lo) >> 3)] |= 1u8 << ((s - lo) & 7); }
        }
        let mut bw = RawBitWriter { buf: out, acc: 0, bits: 0 };
        for s in lo..hi {
            if freqs[s] > 0 { write_bitpacked_freq(&mut bw, freqs[s], scale_bits); }
        }
        bw.finish();
    }
}

#[repr(C, align(64))]
struct O1DpHist {
    prev_freq: [u32; 256],
    g_cnt: [u32; 256],
    row_tot: [u32; O1_DP_BKTS],
    g_base: [f64; 256],
    g_q4: [i32; 256],
    used: [bool; 256],
    nz_syms: [u8; 256],
    nz_prev: [u8; 256],
}

fn fill_o1_lit_costs_24(
    streams: &Lz2dStreams, data: &[u8], o1_map: &mut [u8; 256],
    cnts: &mut [[u32; 256]; O1_DP_BKTS], out: &mut [[u16; 256]; O1_DP_BKTS],
    alpha: f64, hdr_q4: f64,
) {
    let mut h = O1DpHist {
        prev_freq: [0u32; 256],
        g_cnt: [0u32; 256],
        row_tot: [0u32; O1_DP_BKTS],
        g_base: [0.0f64; 256],
        g_q4: [0i32; 256],
        used: [false; 256],
        nz_syms: [0u8; 256],
        nz_prev: [0u8; 256],
    };
    let lit_pos = &streams.lit_positions;
    for &p in lit_pos {
        let prev_b = if p > 0 { data[p - 1] } else { 0 };
        h.prev_freq[usize::from(prev_b)] += 1;
    }
    let mut n_nzp = 0usize;
    for b in 0..256usize {
        o1_map[b] = (O1_DP_TOP + o1_class7(b as u8)) as u8;
        if h.prev_freq[b] >= 12 {
            h.nz_prev[n_nzp] = b as u8;
            n_nzp += 1;
        }
    }
    let mut n_top = 0usize;
    for slot in 0..O1_DP_TOP {
        let (mut best_b, mut best_f) = (0usize, 11u32);
        for &pb in &h.nz_prev[..n_nzp] {
            let b = usize::from(pb);
            if !h.used[b] && h.prev_freq[b] > best_f {
                best_f = h.prev_freq[b];
                best_b = b;
            }
        }
        if best_f < 12 { break; }
        h.used[best_b] = true;
        o1_map[best_b] = slot as u8;
        n_top += 1;
    }
    for c in 0..n_top { cnts[c].fill(0); }
    for c in O1_DP_TOP..O1_DP_BKTS { cnts[c].fill(0); }
    let mut g_tot = 0u64;
    for &p in lit_pos {
        let sym = usize::from(data[p]);
        let prev_b = if p > 0 { data[p - 1] } else { 0 };
        let c = usize::from(o1_map[usize::from(prev_b)]);
        cnts[c][sym] += 1;
        h.row_tot[c] += 1;
        h.g_cnt[sym] += 1;
        g_tot += 1;
    }
    let inv_g = alpha / (g_tot.max(1) as f64);
    let mut n_nz = 0usize;
    for (sym, &gc) in h.g_cnt.iter().enumerate() {
        if gc > 0 {
            h.nz_syms[n_nz] = sym as u8;
            n_nz += 1;
            let gb = f64::from(gc) * inv_g + 0.001_953_125;
            h.g_base[sym] = gb;
            h.g_q4[sym] = crate::wire::round_f64(fast_log2_f64(gb) * 16.0) as i32;
        }
    }
    for c in (0..n_top).chain(O1_DP_TOP..O1_DP_BKTS) {
        out[c].fill(176);
        let log_tot = fast_log2_f64(f64::from(h.row_tot[c]) + alpha + 0.5);
        let log_tot_q4 = crate::wire::round_f64(log_tot * 16.0 + hdr_q4) as i32;
        for &sb in &h.nz_syms[..n_nz] {
            let sym = usize::from(sb);
            let cnt = cnts[c][sym];
            let q4 = if cnt == 0 {
                log_tot_q4 - h.g_q4[sym]
            } else {
                let bits = log_tot - fast_log2_f64(f64::from(cnt) + h.g_base[sym]);
                crate::wire::round_f64(bits * 16.0 + hdr_q4) as i32
            };
            out[c][sym] = (if q4 < 4 { 4 } else if q4 > 224 { 224 } else { q4 }) as u16;
        }
    }
}

struct SeqArena {
    nc: Box<NcScratchArena>,
    seq_luts: Vec<[u32; 4096]>,
    seq10_luts: Vec<[u32; SEQ_LUT_LEN]>,
    fused_seq: Box<FusedSeqArena>,
    o1: O1RansArena,
    seq_counts: Box<[[u64; 256]; 4]>,
    seq_models: Box<[Option<RansModel>; 4]>,
    rans_words: Vec<u16>,
    cand_buf: Vec<u8>,
}

impl SeqArena {
    fn new() -> Self {
        Self {
            nc: Box::new(NcScratchArena::new()),
            seq_luts: Vec::new(),
            seq10_luts: Vec::new(),
            fused_seq: Box::new(FusedSeqArena::new()),
            o1: O1RansArena::new(),
            seq_counts: boxed_array([0u64; 256]),
            seq_models: Box::new([None, None, None, None]),
            rans_words: Vec::new(),
            cand_buf: Vec::new(),
        }
    }

    #[inline]
    fn seq_luts_mut(&mut self) -> &mut [[u32; 4096]] {
        if self.seq_luts.len() < 4 {
            cold_resize(&mut self.seq_luts, 4, [0u32; 4096]);
        }
        &mut self.seq_luts
    }

    #[inline]
    fn seq10_luts_mut(&mut self) -> &mut [[u32; SEQ_LUT_LEN]] {
        if self.seq10_luts.len() < 4 {
            cold_resize(&mut self.seq10_luts, 4, [0u32; SEQ_LUT_LEN]);
        }
        &mut self.seq10_luts
    }
}

#[inline]
pub(crate) fn fill_enc_bits(freqs: &[u16; 256], scale_bits: u32, enc: &mut [EncSym; 256]) {
    let mut cum = 0u32;
    for (slot, &freq) in enc.iter_mut().zip(freqs.iter()) {
        let f = u32::from(freq);
        *slot = EncSym::from_freq_cum(f, cum, scale_bits);
        cum = cum.wrapping_add(f);
    }
}

fn encode_compact_seq_4way_into(
    syms: &[u8], sockets: Option<&[u8]>, n_sockets: usize, try_nibble: bool,
    seq: &mut SeqArena, out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    if syms.is_empty() { return Ok(()); }
    cold_reserve(out, syms.len() / 2 + 64);
    write_varint_u32(out, syms.len() as u32);
    let hdr_len = out.len();
    let use_10 = syms.len() <= 65_536;
    let hdr_fn = if use_10 { o1_hdr_bits } else { seq_hdr_bits };
    let (mut use_cl, mut n_cl, mut map) = (false, 1usize, [0u8; 4]);
    if let Some(socks) = sockets {
        if n_sockets > 1 && n_sockets <= 4 && syms.len() >= 64 {
            for row in seq.seq_counts.iter_mut().take(n_sockets) { row.fill(0); }
            for (&b, &s) in syms.iter().zip(socks.iter()) {
                let si = usize::from(s);
                if si >= n_sockets { return Err(Error::InvalidParameter); }
                seq.seq_counts[si][usize::from(b)] += 1;
            }
            let (nc, mp) = cluster_mdl::<4>(&mut *seq.seq_counts, n_sockets, 4, hdr_fn);
            n_cl = nc; map = mp; use_cl = n_cl >= 2;
        }
    }
    if use_10 {
        seq.o1.ensure_enc();
        if use_cl {
            if let Some(socks) = sockets {
                out.push(4u8);
                let mut map256 = [0u8; 256];
                map256[..n_sockets].copy_from_slice(&map[..n_sockets]);
                write_socket_map(out, n_sockets, n_cl, &map256);
                for c in 0..n_cl {
                    let freqs = normalize_counts_bits(&seq.seq_counts[c], SEQ_SCALE_TOTAL);
                    write_compact_freqs(&freqs, SEQ_SCALE_BITS, out);
                    fill_enc_bits(&freqs, SEQ_SCALE_BITS, &mut seq.o1.enc[c]);
                }
                let (encs, words) = (&seq.o1.enc, &mut seq.rans_words);
                encode_lanes_by_into::<4, _>(out, words, syms.len(), SEQ_SCALE_BITS, |i| {
                    &encs[usize::from(map[usize::from(socks[i])])][usize::from(syms[i])]
                })?;
            }
        } else {
            seq.seq_counts[0].fill(0);
            for &b in syms {
                seq.seq_counts[0][usize::from(b)] += 1;
            }
            let freqs = normalize_counts_bits(&seq.seq_counts[0], SEQ_SCALE_TOTAL);
            out.push(3u8);
            write_compact_freqs(&freqs, SEQ_SCALE_BITS, out);
            fill_enc_bits(&freqs, SEQ_SCALE_BITS, &mut seq.o1.enc[0]);
            let (enc, words) = (&seq.o1.enc[0], &mut seq.rans_words);
            encode_lanes_by_into::<4, _>(out, words, syms.len(), SEQ_SCALE_BITS, |i| {
                &enc[usize::from(syms[i])]
            })?;
        }
    } else if use_cl {
        if let Some(socks) = sockets {
            for c in 0..n_cl {
                seq.seq_models[c] = Some(RansModel::from_counts(&seq.seq_counts[c], ScaleBits::Bits12)?);
            }
            out.push(1u8);
            let mut map256 = [0u8; 256];
            map256[..n_sockets].copy_from_slice(&map[..n_sockets]);
            write_socket_map(out, n_sockets, n_cl, &map256);
            for c in 0..n_cl {
                if let Some(m) = seq.seq_models[c].as_ref() { write_compact_model(m, out); }
            }
            let models = &*seq.seq_models;
            encode_lanes_by_into::<4, _>(
                out, &mut seq.rans_words, syms.len(), ScaleBits::Bits12.bits(), |i| {
                    let cid = usize::from(map[usize::from(socks[i])]);
                    match models[cid].as_ref() {
                        Some(m) => &m.enc_table()[usize::from(syms[i]) & 255],
                        None => unreachable!(),
                    }
                },
            )?;
        }
    } else {
        seq.seq_counts[0].fill(0);
        for &b in syms { seq.seq_counts[0][usize::from(b)] += 1; }
        seq.seq_models[0] = Some(RansModel::from_counts(&seq.seq_counts[0], ScaleBits::Bits12)?);
        out.push(0u8);
        if let Some(m) = seq.seq_models[0].as_ref() {
            write_compact_model(m, out);
            encode_lanes_into::<4>(syms, m, &mut seq.rans_words, out)?;
        }
    }
    if try_nibble {
        if encode_nibble_seq_into(syms, None, 1, &mut seq.nc, &mut seq.cand_buf).is_ok()
            && hdr_len + 1 + seq.cand_buf.len() < out.len()
        {
            out.truncate(hdr_len); out.push(2u8); out.extend_from_slice(&seq.cand_buf);
        }
        if let Some(socks) = sockets {
            if n_sockets > 1 && n_sockets <= 16 && syms.len() >= 64
                && encode_nibble_seq_into(syms, Some(socks), n_sockets, &mut seq.nc, &mut seq.cand_buf)
                    .is_ok()
                && hdr_len + 1 + seq.cand_buf.len() < out.len()
            {
                out.truncate(hdr_len); out.push(2u8); out.extend_from_slice(&seq.cand_buf);
            }
        }
    }
    Ok(())
}

fn decode_compact_seq_4way_into(
    wire: &[u8], sockets: Option<&[u8]>, max_len: usize, seq: &mut SeqArena, out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    if wire.is_empty() { return Ok(()); }
    let mut reader = Reader::new(wire);
    let len = reader.read_varint_u32()? as usize;
    if len > max_len { return Err(Error::OutputTooLarge); }
    match reader.read_u8()? {
        0 => {
            let freqs = read_compact_freqs(&mut reader, ScaleBits::Bits12.total(), false)?;
            let model = RansModel::from_normalized_enc(&freqs, ScaleBits::Bits12)?;
            let luts = seq.seq_luts_mut();
            decode_lanes_into::<4>(&mut reader, &model, &mut luts[0], len, out)?;
        }
        1 => {
            let socks = sockets.ok_or(Error::InvalidParameter)?;
            if socks.len() != len { return Err(Error::CorruptLzStream); }
            let (n_sockets, n_clusters, map) = read_socket_map(&mut reader)?;
            if n_clusters == 0 || n_clusters > 4 { return Err(Error::CorruptProbabilityTable); }
            let luts = seq.seq_luts_mut();
            for c in 0..n_clusters {
                let freqs = read_compact_freqs(&mut reader, ScaleBits::Bits12.total(), false)?;
                let m = RansModel::from_normalized_enc(&freqs, ScaleBits::Bits12)?;
                m.fill_lut_12(&mut luts[c]);
            }
            let (states, stream) = parse_shared_stream::<4>(&mut reader)?;
            for &s in socks { if usize::from(s) >= n_sockets { return Err(Error::CorruptLzStream); } }
            cold_resize(out, len, 0);
            decode_lanes_by::<4, u32, 4096, 12, _>(
                |i| &luts[usize::from(map[usize::from(socks[i])])], states, stream, out,
            )?;
        }
        2 => decode_nibble_seq_into(reader.read_rest(), len, sockets, &mut seq.nc, out)?,
        3 => {
            let freqs = read_compact_freqs(&mut reader, SEQ_SCALE_TOTAL, true)?;
            let luts = seq.seq10_luts_mut();
            fill_lut_bits::<SEQ_LUT_LEN, SEQ_SCALE_BITS>(&freqs, &mut luts[0]);
            let (states, stream) = parse_shared_stream::<4>(&mut reader)?;
            cold_resize(out, len, 0);
            decode_lanes_by::<4, u32, SEQ_LUT_LEN, SEQ_SCALE_BITS, _>(
                |_| &luts[0], states, stream, out,
            )?;
        }
        4 => {
            let socks = sockets.ok_or(Error::InvalidParameter)?;
            if socks.len() != len { return Err(Error::CorruptLzStream); }
            let (n_sockets, n_clusters, map) = read_socket_map(&mut reader)?;
            if n_clusters == 0 || n_clusters > 4 { return Err(Error::CorruptProbabilityTable); }
            let luts = seq.seq10_luts_mut();
            for c in 0..n_clusters {
                let freqs = read_compact_freqs(&mut reader, SEQ_SCALE_TOTAL, true)?;
                fill_lut_bits::<SEQ_LUT_LEN, SEQ_SCALE_BITS>(&freqs, &mut luts[c]);
            }
            let (states, stream) = parse_shared_stream::<4>(&mut reader)?;
            for &s in socks { if usize::from(s) >= n_sockets { return Err(Error::CorruptLzStream); } }
            cold_resize(out, len, 0);
            decode_lanes_by::<4, u32, SEQ_LUT_LEN, SEQ_SCALE_BITS, _>(
                |i| &luts[usize::from(map[usize::from(socks[i])])], states, stream, out,
            )?;
        }
        _ => return Err(Error::UnsupportedFormat),
    }
    Ok(())
}

fn encode_rans8_compact_into(data: &[u8], words: &mut Vec<u16>, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    if data.is_empty() { out.push(0); return Ok(()); }
    let (mut counts, mut nnz, mut last_sym) = ([0u64; 256], 0usize, 0u8);
    for &b in data {
        let bi = usize::from(b);
        if counts[bi] == 0 { nnz += 1; last_sym = b; }
        counts[bi] += 1;
    }
    if nnz == 1 { out.extend_from_slice(&[1, last_sym]); return Ok(()); }
    if data.len() < 32 {
        cold_reserve(out, 1 + data.len());
        out.push(0); out.extend_from_slice(data);
        return Ok(());
    }
    let model = RansModel::from_counts(&counts, ScaleBits::Bits12)?;
    cold_reserve(out, data.len() + 64);
    out.push(2);
    write_compact_model(&model, out);
    encode_lanes_into::<8>(data, &model, words, out)?;
    if out.len() > 1 + data.len() { out.clear(); out.push(0); out.extend_from_slice(data); }
    Ok(())
}

fn decode_rans8_compact_into(
    wire: &[u8], len: usize, lut12: &mut [u32; 4096], out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    let mut reader = Reader::new(wire);
    match reader.read_u8()? {
        0 => {
            let raw = reader.read_bytes(len)?;
            reader.finish()?;
            cold_reserve(out, len);
            out.extend_from_slice(raw);
            Ok(())
        }
        1 => {
            if len == 0 { return Err(Error::CorruptLzStream); }
            let b = reader.read_u8()?;
            reader.finish()?;
            cold_resize(out, len, b);
            Ok(())
        }
        2 => {
            let freqs = read_compact_freqs(&mut reader, ScaleBits::Bits12.total(), false)?;
            let model = RansModel::from_normalized_enc(&freqs, ScaleBits::Bits12)?;
            decode_lanes_into::<8>(&mut reader, &model, lut12, len, out)
        }
        _ => Err(Error::UnsupportedFormat),
    }
}

fn extract_1d_lit_ctx_into(
    data: &[u8], streams: &Lz2dStreams, lits: &mut Vec<u8>, prevs: &mut Vec<u8>,
    match_bytes: &mut Vec<u8>, is_pm: &mut Vec<bool>, is_run_start: &mut Vec<bool>,
) {
    let n_l = streams.lit_positions.len();
    lits.clear(); prevs.clear(); match_bytes.clear(); is_pm.clear(); is_run_start.clear();
    cold_reserve(lits, n_l); cold_reserve(prevs, n_l);
    cold_reserve(match_bytes, n_l); cold_reserve(is_pm, n_l); cold_reserve(is_run_start, n_l);
    let mut prev_pos = usize::MAX;
    for (i, (&p, &r0)) in streams.lit_positions.iter().zip(streams.lit_rep0.iter()).enumerate() {
        lits.push(data[p]);
        prevs.push(if p > 0 { data[p - 1] } else { 0 });
        let run_start = i == 0 || p != prev_pos.wrapping_add(1);
        is_run_start.push(p > 0 && run_start);
        let pm = p > 0 && run_start && p >= r0 && r0 > 0;
        match_bytes.push(if pm { data[p - r0] } else { 0 });
        is_pm.push(pm);
        prev_pos = p;
    }
}

fn extract_literals_into(
    data: &[u8], streams: &Lz2dStreams, stride: usize, xform: u8, out: &mut Vec<u8>,
) {
    out.clear();
    cold_reserve(out, streams.lit_positions.len());
    for (&pos, &r0) in streams.lit_positions.iter().zip(streams.lit_rep0.iter()) {
        if pos < data.len() {
            out.push(data[pos].wrapping_sub(predict_literal(data, pos, r0, stride, xform)));
        }
    }
}

#[inline]
fn load_opt_u8(strip: &[u8], idx: isize) -> i32 {
    if idx >= 0 && (idx as usize) < strip.len() { i32::from(strip[idx as usize]) } else { 0 }
}

#[inline]
fn strip_neighbor_indices(j: usize, stride: usize) -> (isize, isize, isize) {
    if stride == 0 { return (-1, -1, -1); }
    let (col, ji) = (j % stride, j as isize);
    let n_raw = if j >= stride { ji - (stride as isize) } else { -1 };
    let w = if col > 0 { ji - 1 } else { n_raw };
    let n = if n_raw >= 0 { n_raw } else { w };
    let nw = if n_raw > 0 && col > 0 { n_raw - 1 } else { n };
    (w, n, nw)
}

#[inline]
fn load_strip_neighbors_u8(strip: &[u8], j: usize, stride: usize) -> (u8, u8, u8) {
    let (wi, ni, nwi) = strip_neighbor_indices(j, stride);
    (load_opt_u8(strip, wi) as u8, load_opt_u8(strip, ni) as u8, load_opt_u8(strip, nwi) as u8)
}

fn encode_causal_2d_grad_frame(
    data: &[u8], stride: usize, scale: ScaleBits, plan: &ZenTuningPlan,
) -> Result<Vec<u8>> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    let (n_rows, main_bytes) = (data.len() / stride, (data.len() / stride) * stride);
    let byte_bounds = crate::wire::balanced_chunks::<8>(n_rows).map(|(s, c)| (s * stride, c * stride));
    let (min_strip_len, rem_lanes) = ((n_rows / 8) * stride, n_rows % 8);
    let (mut residuals, mut sockets) = (vec![0u8; main_bytes], vec![0u8; main_bytes]);
    let tile_blocks = ((plan.l1_tile_bytes / (7 * 32)) & !7).max(8).min(256);
    let (mut w_t, mut n_t, mut nw_t, mut cur_t, mut pred_t, mut sock_t, mut res_t) = (
        vec![[0i32; 8]; tile_blocks], vec![[0i32; 8]; tile_blocks], vec![[0i32; 8]; tile_blocks],
        vec![[0i32; 8]; tile_blocks], vec![[0i32; 8]; tile_blocks], vec![[0i32; 8]; tile_blocks],
        vec![[0i32; 8]; tile_blocks],
    );
    let mut j0 = 0usize;
    while j0 < min_strip_len {
        let chunk = (min_strip_len - j0).min(tile_blocks);
        for t in 0..chunk {
            let (wi, ni, nwi) = strip_neighbor_indices(j0 + t, stride);
            for k in 0..8usize {
                let s0 = byte_bounds[k].0;
                let strip = &data[s0..];
                w_t[t][k] = load_opt_u8(strip, wi); n_t[t][k] = load_opt_u8(strip, ni);
                nw_t[t][k] = load_opt_u8(strip, nwi); cur_t[t][k] = i32::from(data[s0 + j0 + t]);
            }
        }
        run_paeth_pred8_batch(&w_t[..chunk], &n_t[..chunk], &nw_t[..chunk], &mut pred_t[..chunk]);
        run_grad_socket8_batch(&w_t[..chunk], &n_t[..chunk], &nw_t[..chunk], &mut sock_t[..chunk]);
        run_sub_mod256_8_batch(&cur_t[..chunk], &pred_t[..chunk], &mut res_t[..chunk]);
        for t in 0..chunk {
            for k in 0..8usize {
                let idx = byte_bounds[k].0 + j0 + t;
                residuals[idx] = res_t[t][k] as u8; sockets[idx] = sock_t[t][k] as u8;
            }
        }
        j0 += chunk;
    }
    for &(s0, slen) in byte_bounds.iter().take(rem_lanes) {
        let strip = &data[s0..];
        for j in min_strip_len..slen {
            let (wk, nk, nwk) = load_strip_neighbors_u8(strip, j, stride);
            residuals[s0 + j] = data[s0 + j].wrapping_sub(paeth_pred_u8(wk, nk, nwk));
            sockets[s0 + j] = grad_socket_u8(wk, nk, nwk);
        }
    }
    let cl = ClusteredSocketRans::fit(&residuals, &sockets, 64, scale)?;
    let scale_bits = scale.bits();
    let (mut states, mut words, mut stage) =
        ([RANS_L; 8], Vec::with_capacity(main_bytes / 2 + 64), [0u16; MAX_STAGE_WORDS]);
    if rem_lanes > 0 {
        for j in (min_strip_len..min_strip_len + stride).rev() {
            let mut lp = 0usize;
            for k in (0..rem_lanes).rev() {
                let idx = byte_bounds[k].0 + j;
                let cid = usize::from(cl.socket_to_cluster[usize::from(sockets[idx])]);
                let enc = &cl.models[cid].enc_table()[usize::from(residuals[idx])];
                states[k] = rans_enc_step_scalar(states[k], enc, scale_bits, &mut stage, &mut lp);
            }
            words.extend_from_slice(&stage[..lp]);
        }
    }
    let mut j_end = min_strip_len;
    while j_end > 0 {
        let (j_start, mut lp) = (j_end.saturating_sub(64), 0usize);
        for j in (j_start..j_end).rev() {
            for k in (0..8usize).rev() {
                let idx = byte_bounds[k].0 + j;
                let cid = usize::from(cl.socket_to_cluster[usize::from(sockets[idx])]);
                let enc = &cl.models[cid].enc_table()[usize::from(residuals[idx])];
                states[k] = rans_enc_step_scalar(states[k], enc, scale_bits, &mut stage, &mut lp);
            }
        }
        words.extend_from_slice(&stage[..lp]);
        j_end = j_start;
    }
    let mut out = Vec::with_capacity(words.len() * 2 + 256);
    write_framed_header(
        &mut out, &MAGIC_SOCKET_LZ2D, &[BRL2_MODE_CAUSAL_2D_GRAD, scale as u8], orig_len, data,
    );
    write_varint_u32(&mut out, stride as u32);
    write_substream(&mut out, &data[main_bytes..])?;
    write_socket_map(&mut out, cl.n_sockets, cl.n_clusters, &cl.socket_to_cluster);
    for model in &cl.models { write_compact_model(model, &mut out); }
    finish_shared_stream(&mut out, &states, &words)?;
    Ok(out)
}

#[inline]
fn decode_one_model_step(
    model: &RansModel, state: &mut u32, stream: &[u8], pos: &mut usize,
) -> Result<u8> {
    let s = *state;
    let (sym, freq, bias, shift) = match model.scale() {
        ScaleBits::Bits12 => {
            let lut = model.lut_12().ok_or(Error::CorruptProbabilityTable)?;
            let (sym, freq, bias) = decode_packed_slot::<u32, 4096, 12>(lut, s);
            (sym, freq, bias, 12u32)
        }
        ScaleBits::Bits14 => {
            let lut = model.lut_14().ok_or(Error::CorruptProbabilityTable)?;
            let (sym, freq, bias) = decode_packed_slot::<u64, 16384, 14>(lut, s);
            (sym, freq, bias, 14u32)
        }
    };
    *state = refill_checked_u16(freq * (s >> shift) + bias, stream, pos)?;
    Ok(sym)
}

fn verify_brl2_crc(meta: &[u8; 2], orig_len_u32: u32, out: &[u8], expected_crc: u32) -> Result<()> {
    if framed_header_crc(&MAGIC_SOCKET_LZ2D, meta, orig_len_u32, out) != expected_crc {
        return Err(Error::ChecksumMismatch);
    }
    Ok(())
}

fn decode_causal_2d_grad_frame(
    reader: &mut Reader<'_>, meta: [u8; 2], orig_len_u32: u32,
    expected_crc: u32, expected_stride: usize,
) -> Result<Vec<u8>> {
    let scale = ScaleBits::from_u8(meta[1])?;
    let stride = reader.read_varint_u32()? as usize;
    if stride < 4 || (expected_stride != 0 && expected_stride != stride) {
        return Err(Error::InvalidParameter);
    }
    let orig_len = orig_len_u32 as usize;
    let n_rows = orig_len / stride;
    if n_rows < 8 { return Err(Error::CorruptLzStream); }
    let main_bytes = n_rows * stride;
    let tail_bytes = reader.read_substream()?;
    if tail_bytes.len() != orig_len - main_bytes { return Err(Error::CorruptLzStream); }
    let (n_sockets, n_clusters, map) = read_socket_map(reader)?;
    if n_sockets != 64 { return Err(Error::CorruptProbabilityTable); }
    let mut models = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters { models.push(read_compact_model(reader, scale)?); }
    let (mut states, stream) = parse_shared_stream::<8>(reader)?;

    let byte_bounds = crate::wire::balanced_chunks::<8>(n_rows).map(|(s, c)| (s * stride, c * stride));
    let (min_strip_len, rem_lanes) = ((n_rows / 8) * stride, n_rows % 8);
    let (mut out, mut pos) = (vec![0u8; orig_len], 0usize);
    for j in 0..min_strip_len {
        let (wi, ni, nwi) = strip_neighbor_indices(j, stride);
        let (mut w, mut n, mut nw) = ([0i32; 8], [0i32; 8], [0i32; 8]);
        for k in 0..8usize {
            let strip = &out[byte_bounds[k].0..];
            w[k] = load_opt_u8(strip, wi); n[k] = load_opt_u8(strip, ni); nw[k] = load_opt_u8(strip, nwi);
        }
        let (mut pred, mut sock, mut res, mut pix) = ([0i32; 8], [0i32; 8], [0i32; 8], [0i32; 8]);
        run_paeth_pred8(&w, &n, &nw, &mut pred);
        run_grad_socket8(&w, &n, &nw, &mut sock);
        for k in 0..8usize {
            let cid = usize::from(map[(sock[k] as usize) & 63]);
            res[k] = i32::from(decode_one_model_step(&models[cid], &mut states[k], stream, &mut pos)?);
        }
        run_add_mod256_8(&res, &pred, &mut pix);
        for k in 0..8usize { out[byte_bounds[k].0 + j] = pix[k] as u8; }
    }
    if rem_lanes > 0 {
        for j in min_strip_len..min_strip_len + stride {
            for k in 0..rem_lanes {
                let s0 = byte_bounds[k].0;
                let (wk, nk, nwk) = load_strip_neighbors_u8(&out[s0..], j, stride);
                let pred = paeth_pred_u8(wk, nk, nwk);
                let cid = usize::from(map[usize::from(grad_socket_u8(wk, nk, nwk)) & 63]);
                let sym = decode_one_model_step(&models[cid], &mut states[k], stream, &mut pos)?;
                out[s0 + j] = sym.wrapping_add(pred);
            }
        }
    }
    verify_terminal_shared(&states, stream.len(), pos)?;
    out[main_bytes..].copy_from_slice(tail_bytes);
    verify_brl2_crc(&meta, orig_len_u32, &out, expected_crc)?;
    Ok(out)
}

#[repr(C, align(64))]
struct PreGateLine { seen: [u64; 4], hi_hist: [u16; 16] }
const _: () = assert!(core::mem::size_of::<PreGateLine>() == 64);

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    if a == 0 { return b; }
    if b == 0 { return a; }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b { core::mem::swap(&mut a, &mut b); }
        b -= a;
        if b == 0 { return a << shift; }
    }
}

#[inline]
fn dual_coprime_steps(span: usize) -> (usize, usize) {
    // Golden-ratio conjugate (phi - 1) and silver-ratio conjugate (sqrt(2) - 1).
    let mut s1 = ((span as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15u128) >> 64) as usize;
    if s1 == 0 || s1 >= span { s1 = 1; }
    while gcd_usize(s1, span) != 1 {
        s1 = if s1 + 1 < span { s1 + 1 } else { 1 };
    }
    let mut s2 = ((span as u128).wrapping_mul(0x6A09_E667_F3BC_C908u128) >> 64) as usize;
    if s2 == 0 || s2 >= span { s2 = 1; }
    while gcd_usize(s2, span) != 1 || gcd_usize(s2, s1) != 1 {
        s2 = if s2 + 1 < span { s2 + 1 } else { 1 };
    }
    (s1, s2)
}

#[inline]
fn half_windows_incompressible(
    data: &[u8], span: usize, step: usize, start: usize, half_wins: usize,
    seen_u32: &mut [u64; 128], occ: &mut [u64; 2], check_dup: bool,
) -> bool {
    const WIN_BYTES: usize = 8;
    let (mut line, mut adj_eq, mut same_d) = (
        PreGateLine { seen: [0u64; 4], hi_hist: [0u16; 16] },
        0u32,
        0u32,
    );
    let wrap = span - step;
    let mut pos = start;
    for _ in 0..half_wins {
        let win = &data[pos..pos + WIN_BYTES];
        if check_dup {
            for off in [0usize, 4] {
                let p = pos + off;
                let v = u32::from_le_bytes([win[off], win[off + 1], win[off + 2], win[off + 3]]);
                let h = (v.wrapping_mul(0x9E37_79B1) >> 25) as usize;
                let (wi, bi) = (h >> 6, 1u64 << (h & 63));
                if (occ[wi] & bi) != 0 {
                    let prev_packed = seen_u32[h];
                    if (prev_packed as u32) == v && p.abs_diff((prev_packed >> 32) as usize) >= 4 {
                        return false;
                    }
                }
                occ[wi] |= bi;
                seen_u32[h] = ((p as u64) << 32) | u64::from(v);
            }
        }
        let mut prev = win[0];
        let mut prev_d = 0u8;
        line.seen[usize::from(prev >> 6) & 3] |= 1u64 << (prev & 63);
        line.hi_hist[usize::from(prev >> 4) & 15] += 1;
        for (idx, &b) in win[1..].iter().enumerate() {
            line.seen[usize::from(b >> 6) & 3] |= 1u64 << (b & 63);
            line.hi_hist[usize::from(b >> 4) & 15] += 1;
            let d = b.wrapping_sub(prev);
            adj_eq += u32::from(d == 0);
            if idx > 0 { same_d += u32::from(d == prev_d); }
            prev_d = d;
            prev = b;
        }
        pos = if pos >= wrap { pos - wrap } else { pos + step };
    }
    let uniq = line.seen[0].count_ones() + line.seen[1].count_ones()
        + line.seen[2].count_ones() + line.seen[3].count_ones();
    let mut sum_sq = 0u32;
    for &c in &line.hi_hist { let v = u32::from(c); sum_sq += v * v; }
    if half_wins == 16 {
        (uniq >= 84) & (adj_eq <= 4) & (same_d <= 6) & (sum_sq <= 1480)
    } else {
        (uniq >= 134) & (adj_eq <= 6) & (same_d <= 8) & (sum_sq <= 5100)
    }
}

#[inline]
pub(crate) fn is_l1d_incompressible(data: &[u8]) -> bool {
    const WIN_BYTES: usize = 8;
    let n = data.len();
    if n < 256 { return false; }
    let span = n - WIN_BYTES;
    let (step1, step2) = dual_coprime_steps(span);
    let half_wins = if n >= 1024 { 32 } else { 16 };
    let check_dup = n >= 512 && u32::try_from(n).is_ok();
    let (mut seen_u32, mut occ) = ([0u64; 128], [0u64; 2]);
    half_windows_incompressible(data, span, step1, step1 >> 1, half_wins, &mut seen_u32, &mut occ, check_dup)
        && half_windows_incompressible(data, span, step2, step2 >> 1, half_wins, &mut seen_u32, &mut occ, check_dup)
}

// Compact byte-tagged RLE + LZ77 for small frames (< 4096 B, zero table/rANS header overhead):
//   0x00..=0x3F: literal run (1..=64 bytes)
//   0x40..=0x7F: zero run (2..=65 bytes; 0x7F => 65 + varint_u32)
//   0x80..=0x9F: 1B-offset match (off 1..=256, len 3..=34; 0x9F => 34 + varint_u32)
//   0xA0..=0xDF: 2B-offset match (off 1..=65536, len 4..=67; 0xDF => 67 + varint_u32)
//   0xE0..=0xEF: 12b-offset len=3 match (off 1..=4096)
//   0xF0..=0xFF: fused lit(1..=4) + zero(1..=4) run
fn encode_small_lz_into(src: &[u8], out: &mut Vec<u8>, lit_counts: Option<&mut [u32; 256]>) -> usize {
    out.clear();
    let n = src.len();
    cold_reserve(out, n + (n >> 6) + 8);
    let mut ht = [u16::MAX; 1024];
    let (mut p, mut lit_start, mut lit_total) = (0usize, 0usize, 0usize);
    let mut counts = lit_counts;
    let flush_lits = |out: &mut Vec<u8>, counts: &mut Option<&mut [u32; 256]>, s: usize, e: usize| {
        let mut i = s;
        while i < e {
            let k = (e - i).min(64);
            out.push((k - 1) as u8);
            let slice = &src[i..i + k];
            out.extend_from_slice(slice);
            if let Some(ref mut cnt) = counts {
                for &b in slice { cnt[usize::from(b)] += 1; }
            }
            i += k;
        }
    };
    while p < n {
        if src[p] == 0 && p + 1 < n && src[p + 1] == 0 {
            let mut z = 2usize;
            while p + z < n && src[p + z] == 0 { z += 1; }
            let ll = p - lit_start;
            if ll > 0 && ll <= 4 && z <= 4 {
                let slice = &src[lit_start..p];
                out.push(0xF0 | (((ll - 1) as u8) << 2) | ((z - 1) as u8));
                out.extend_from_slice(slice);
                if let Some(ref mut cnt) = counts {
                    for &b in slice { cnt[usize::from(b)] += 1; }
                }
                lit_total += ll;
                p += z;
                lit_start = p;
                continue;
            }
            if ll > 0 && ll <= 4 && z >= 6 {
                let slice = &src[lit_start..p];
                out.push(0xF0 | (((ll - 1) as u8) << 2) | 3);
                out.extend_from_slice(slice);
                if let Some(ref mut cnt) = counts {
                    for &b in slice { cnt[usize::from(b)] += 1; }
                }
                lit_total += ll;
                p += 4;
                z -= 4;
            } else {
                flush_lits(out, &mut counts, lit_start, p);
                lit_total += ll;
            }
            if z < 65 {
                out.push(0x40 | ((z - 2) as u8));
            } else {
                out.push(0x7F);
                write_varint_u32(out, (z - 65) as u32);
            }
            p += z;
            lit_start = p;
            continue;
        }
        if p + 3 <= n {
            let v3 = u32::from(src[p]) | (u32::from(src[p + 1]) << 8) | (u32::from(src[p + 2]) << 16);
            let h = ((v3.wrapping_mul(0x9E37_79B1)) >> 22) as usize & 1023;
            let cand = ht[h];
            ht[h] = p as u16;
            if cand != u16::MAX {
                let cp = cand as usize;
                let off = p - cp;
                if off > 0 && off <= 4096 && src[cp] == src[p] && src[cp + 1] == src[p + 1] && src[cp + 2] == src[p + 2] {
                    let mut m = 3usize;
                    while p + m < n && src[cp + m] == src[p + m] { m += 1; }
                    let tok_cost: isize = if off <= 256 || m == 3 { 2 } else { 3 };
                    let break_pen: isize = if lit_start < p && p + m < n { 1 } else { 0 };
                    if (m as isize) > tok_cost + break_pen {
                        lit_total += p - lit_start;
                        flush_lits(out, &mut counts, lit_start, p);
                        if off <= 256 {
                            if m < 34 {
                                out.push(0x80 | ((m - 3) as u8));
                            } else {
                                out.push(0x9F);
                                write_varint_u32(out, (m - 34) as u32);
                            }
                            out.push((off - 1) as u8);
                        } else if m == 3 {
                            let om = off - 1;
                            out.push(0xE0 | ((om >> 8) as u8));
                            out.push(om as u8);
                        } else {
                            if m < 67 {
                                out.push(0xA0 + ((m - 4) as u8));
                            } else {
                                out.push(0xDF);
                                write_varint_u32(out, (m - 67) as u32);
                            }
                            let om = (off - 1) as u16;
                            out.extend_from_slice(&om.to_le_bytes());
                        }
                        let end = p + m;
                        let mut q = p + 1;
                        while q < end && q + 3 <= n {
                            let u = u32::from(src[q]) | (u32::from(src[q + 1]) << 8) | (u32::from(src[q + 2]) << 16);
                            ht[((u.wrapping_mul(0x9E37_79B1)) >> 22) as usize & 1023] = q as u16;
                            q += 1;
                        }
                        p = end;
                        lit_start = p;
                        continue;
                    }
                }
            }
        }
        p += 1;
    }
    lit_total += n - lit_start;
    flush_lits(out, &mut counts, lit_start, n);
    lit_total
}

fn small_lz_lit_h0_bytes(counts: &[u32; 256], lit_total: usize) -> usize {
    if lit_total == 0 { return 0; }
    let log_n = fast_log2_u64(lit_total as u64);
    let mut bits = 0.0f64;
    for &c in counts {
        if c > 0 { bits += f64::from(c) * (log_n - fast_log2_u64(u64::from(c))); }
    }
    (bits * 0.125) as usize
}

fn decode_small_lz_into(wire: &[u8], orig_len: usize, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    cold_reserve(out, orig_len);
    let mut reader = Reader::new(wire);
    while out.len() < orig_len {
        let t = reader.read_u8()?;
        if t < 0x40 {
            let l = usize::from(t) + 1;
            if out.len().saturating_add(l) > orig_len { return Err(Error::CorruptLzStream); }
            out.extend_from_slice(reader.read_bytes(l)?);
        } else if t < 0x80 {
            let l = if t == 0x7F {
                65usize.checked_add(reader.read_varint_u32()? as usize).ok_or(Error::CorruptLzStream)?
            } else {
                usize::from(t - 0x40) + 2
            };
            if out.len().saturating_add(l) > orig_len { return Err(Error::CorruptLzStream); }
            out.resize(out.len() + l, 0u8);
        } else if t < 0xA0 {
            let l = if t == 0x9F {
                34usize.checked_add(reader.read_varint_u32()? as usize).ok_or(Error::CorruptLzStream)?
            } else {
                usize::from(t - 0x80) + 3
            };
            let off = usize::from(reader.read_u8()?) + 1;
            if off > out.len() || out.len().saturating_add(l) > orig_len {
                return Err(Error::CorruptLzStream);
            }
            let start = out.len() - off;
            if off >= l {
                out.extend_from_within(start..start + l);
            } else {
                for _ in 0..l {
                    let b = out[out.len() - off];
                    out.push(b);
                }
            }
        } else if t < 0xE0 {
            let l = if t == 0xDF {
                67usize.checked_add(reader.read_varint_u32()? as usize).ok_or(Error::CorruptLzStream)?
            } else {
                usize::from(t - 0xA0) + 4
            };
            let b_lo = reader.read_u8()?;
            let b_hi = reader.read_u8()?;
            let off = usize::from(u16::from_le_bytes([b_lo, b_hi])) + 1;
            if off > out.len() || out.len().saturating_add(l) > orig_len {
                return Err(Error::CorruptLzStream);
            }
            let start = out.len() - off;
            if off >= l {
                out.extend_from_within(start..start + l);
            } else {
                for _ in 0..l {
                    let b = out[out.len() - off];
                    out.push(b);
                }
            }
        } else if t < 0xF0 {
            let b_lo = reader.read_u8()?;
            let off = ((usize::from(t & 0x0F) << 8) | usize::from(b_lo)) + 1;
            if off > out.len() || out.len().saturating_add(3) > orig_len {
                return Err(Error::CorruptLzStream);
            }
            let start = out.len() - off;
            if off >= 3 {
                out.extend_from_within(start..start + 3);
            } else {
                for _ in 0..3 {
                    let b = out[out.len() - off];
                    out.push(b);
                }
            }
        } else {
            let ll = usize::from((t >> 2) & 3) + 1;
            let zl = usize::from(t & 3) + 1;
            if out.len().saturating_add(ll).saturating_add(zl) > orig_len {
                return Err(Error::CorruptLzStream);
            }
            out.extend_from_slice(reader.read_bytes(ll)?);
            out.resize(out.len() + zl, 0u8);
        }
    }
    reader.finish()?;
    if out.len() != orig_len { return Err(Error::CorruptLzStream); }
    Ok(())
}

#[inline]
fn varint_u32_len(v: u32) -> usize {
    if v < (1 << 7) { 1 } else if v < (1 << 14) { 2 } else if v < (1 << 21) { 3 }
    else if v < (1 << 28) { 4 } else { 5 }
}

#[inline]
fn substream_framed_len(body_len: usize) -> usize {
    varint_u32_len(body_len as u32).saturating_add(body_len)
}

fn write_stored_brl2_into(data: &[u8], out: &mut Vec<u8>) {
    let orig_len = data.len().min(u32::MAX as usize) as u32;
    cold_reserve(out, out.len() + 14 + data.len());
    write_framed_header(out, &MAGIC_SOCKET_LZ2D, &[BRL2_MODE_STORED, 0], orig_len, data);
    out.extend_from_slice(data);
}

fn store_raw_brl2(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(14 + data.len());
    write_stored_brl2_into(data, &mut out);
    out
}

fn write_brl2_substreams_into(
    data: &[u8], orig_len: u32, stride: usize, mode: u8, aux: u8,
    subs: &[&[u8]], out: &mut Vec<u8>,
) -> Result<()> {
    let mut body_len = 24usize;
    for s in subs { body_len += 4 + s.len(); }
    cold_reserve(out, out.len() + body_len);
    write_framed_header(out, &MAGIC_SOCKET_LZ2D, &[mode, aux], orig_len, data);
    write_varint_u32(out, stride as u32);
    for s in subs { write_substream(out, s)?; }
    Ok(())
}

fn write_literal_only_into(
    data: &[u8], orig_len: u32, stride: usize, aux: u8, body: &[u8], out: &mut Vec<u8>,
) -> Result<()> {
    write_brl2_substreams_into(data, orig_len, stride, BRL2_MODE_LITERAL_ONLY, aux, &[body], out)
}

fn write_lz2d_frame_into(
    data: &[u8], orig_len: u32, stride: usize, aux: u8,
    ll_w: &[u8], ml_w: &[u8], oc_w: &[u8], raw_bits: &[u8], lit_w: &[u8], out: &mut Vec<u8>,
) -> Result<()> {
    write_brl2_substreams_into(
        data, orig_len, stride, BRL2_MODE_LZ2D, aux, &[ll_w, ml_w, oc_w, raw_bits, lit_w], out,
    )
}

fn write_lz2d_fused_frame_into(
    data: &[u8], orig_len: u32, stride: usize, aux: u8,
    fused_seq_w: &[u8], raw_bits: &[u8], lit_w: &[u8], out: &mut Vec<u8>,
) -> Result<()> {
    write_brl2_substreams_into(
        data, orig_len, stride, BRL2_MODE_LZ2D_FUSED, aux, &[fused_seq_w, raw_bits, lit_w], out,
    )
}

struct WorkArena {
    seq: SeqArena,
    o1_lit_map: [u8; 256],
    o1_lit_cnts: Box<[[u32; 256]; O1_DP_BKTS]>,
    o1_lit_costs: Box<[[u16; 256]; O1_DP_BKTS]>,
    ll_w: Vec<u8>,
    ml_w: Vec<u8>,
    oc_w: Vec<u8>,
    lit_w: Vec<u8>,
    ll_zero: Vec<u8>,
    ml_socks: Vec<u8>,
    lits: Vec<u8>,
    prevs: Vec<u8>,
    match_bytes: Vec<u8>,
    is_pm: Vec<bool>,
    is_run_start: Vec<bool>,
    dec_ll: Vec<u8>,
    dec_ml: Vec<u8>,
    dec_oc: Vec<u8>,
    dec_lits: Vec<u8>,
    pkt_ll: Vec<usize>,
    pkt_ml: Vec<usize>,
    pkt_off: Vec<usize>,
}

impl WorkArena {
    fn new() -> Self {
        Self {
            seq: SeqArena::new(),
            o1_lit_map: [0u8; 256],
            o1_lit_cnts: boxed_array([0u32; 256]),
            o1_lit_costs: boxed_array([128u16; 256]),
            ll_w: Vec::new(), ml_w: Vec::new(), oc_w: Vec::new(), lit_w: Vec::new(),
            ll_zero: Vec::new(), ml_socks: Vec::new(), lits: Vec::new(), prevs: Vec::new(),
            match_bytes: Vec::new(), is_pm: Vec::new(), is_run_start: Vec::new(),
            dec_ll: Vec::new(), dec_ml: Vec::new(), dec_oc: Vec::new(), dec_lits: Vec::new(),
            pkt_ll: Vec::new(), pkt_ml: Vec::new(), pkt_off: Vec::new(),
        }
    }
}

fn encode_lz_seqs_into(
    streams: &Lz2dStreams, try_nib_ll_ml: bool, try_nib_oc: bool, work: &mut WorkArena,
) -> Result<()> {
    encode_compact_seq_4way_into(&streams.ll_codes, None, 1, try_nib_ll_ml, &mut work.seq, &mut work.ll_w)?;
    work.ll_zero.clear();
    cold_reserve(&mut work.ll_zero, streams.ll_codes.len());
    for &ll in &streams.ll_codes { work.ll_zero.push(u8::from(ll == 0)); }
    encode_compact_seq_4way_into(
        &streams.ml_codes, Some(&work.ll_zero), 2, try_nib_ll_ml, &mut work.seq, &mut work.ml_w,
    )?;
    work.ml_socks.clear();
    cold_reserve(&mut work.ml_socks, streams.off_codes.len());
    for &ml in &streams.ml_codes { if ml != ML_CODE_NONE { work.ml_socks.push(ml.min(3)); } }
    encode_compact_seq_4way_into(
        &streams.off_codes, Some(&work.ml_socks), 4, try_nib_oc, &mut work.seq, &mut work.oc_w,
    )
}

fn compress_1d_arena_append(data: &[u8], arena: &mut NibbleArena, out: &mut Vec<u8>) -> Result<()> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    if data.is_empty() || (data.len() >= 256 && is_l1d_incompressible(data)) {
        write_stored_brl2_into(data, out);
        return Ok(());
    }
    let stored_len = 14 + data.len();
    let mut small_framed = usize::MAX;
    if data.len() < 2048 {
        let work = &mut *arena.work;
        let check_h0 = data.len() > 1024;
        let mut lit_counts = [0u32; 256];
        let lit_total = encode_small_lz_into(
            data,
            &mut work.lit_w,
            if check_h0 { Some(&mut lit_counts) } else { None },
        );
        small_framed = 15 + substream_framed_len(work.lit_w.len());
        let skip_dp = !check_h0
            || lit_total < 64
            || small_lz_lit_h0_bytes(&lit_counts, lit_total).saturating_add(64) >= lit_total;
        if skip_dp {
            if small_framed < stored_len {
                let aux = LIT_XFORM_RAW | (SOCK_MODE_SMALL_LZ << 4);
                write_literal_only_into(data, orig_len, 0, aux, &work.lit_w, out)?;
            } else {
                write_stored_brl2_into(data, out);
            }
            return Ok(());
        }
    }
    let plan = host_tuning_plan();
    let costs = CostModelQ4::analytical(data, 0, LIT_XFORM_RAW, false);
    arena.scratch.prepare(data.len());
    let work = &mut *arena.work;
    let dp_q4 = parse_1d_arrival_dp(
        data, &costs, &mut work.o1_lit_map, &mut work.o1_lit_cnts,
        &mut work.o1_lit_costs, &mut arena.scratch,
    );

    let (pass1_lits, pass1_matches) = (
        arena.scratch.streams.lit_positions.len(), arena.scratch.streams.off_codes.len(),
    );
    let est_bytes = (dp_q4 as usize) / 128;
    let o0_est = costs.o0_est_bytes;
    let avg_m_x10 = if pass1_matches > 0 {
        data.len().saturating_sub(pass1_lits).saturating_mul(10) / pass1_matches
    } else { 0 };
    let lz_dominates = pass1_lits.saturating_mul(100) < data.len().saturating_mul(38)
        && avg_m_x10 >= 75
        && o0_est.saturating_mul(100) >= data.len().saturating_mul(55)
        && est_bytes.saturating_mul(100) < o0_est.saturating_mul(70);

    if pass1_matches == 0 || est_bytes.saturating_mul(100) > o0_est.saturating_mul(108) {
        encode_rans8_compact_into(data, &mut work.seq.rans_words, &mut work.lit_w)?;
        let (mut best_sm, mut best_len) =
            (SOCK_MODE_RANS8_COMPACT, 15 + substream_framed_len(work.lit_w.len()));
        if small_framed < best_len {
            let _ = encode_small_lz_into(data, &mut work.lit_w, None);
            best_sm = SOCK_MODE_SMALL_LZ;
            best_len = small_framed;
        }
        if data.len() >= 4096 {
            encode_adaptive_nc_nibble_into(
                data, plan.nc_o2_log2, plan.nc_o3_log2, &mut work.seq.nc, &mut work.seq.cand_buf,
            );
            let nc_len = 15 + substream_framed_len(work.seq.cand_buf.len());
            if nc_len < best_len {
                core::mem::swap(&mut work.lit_w, &mut work.seq.cand_buf);
                best_sm = SOCK_MODE_ADAPTIVE_NC;
                best_len = nc_len;
            }
        }
        if best_len < stored_len {
            write_literal_only_into(data, orig_len, 0, LIT_XFORM_RAW | (best_sm << 4), &work.lit_w, out)?;
        } else {
            write_stored_brl2_into(data, out);
        }
        return Ok(());
    }

    let streams = &arena.scratch.streams;
    encode_log2_fused_seqs(
        &streams.ll_codes,
        &streams.ml_codes,
        &streams.off_codes,
        FusedSeqLayout::socket_lz2d(false),
        &mut work.seq.fused_seq,
        &mut work.ll_w,
    )?;
    extract_1d_lit_ctx_into(
        data, streams, &mut work.lits, &mut work.prevs, &mut work.match_bytes,
        &mut work.is_pm, &mut work.is_run_start,
    );
    let mut best_sm = SOCK_MODE_RANS8_COMPACT;
    if work.lits.is_empty() {
        work.lit_w.clear();
        work.lit_w.push(0);
    } else {
        let mut has_o1 = false;
        if encode_o1_rans4_into(
            &work.lits,
            &work.prevs,
            &work.match_bytes,
            &work.is_pm,
            false,
            &mut work.seq.o1,
            &mut work.seq.rans_words,
            &mut work.lit_w,
        )? && work.lit_w.len() < 1 + work.lits.len()
        {
            best_sm = SOCK_MODE_O1_RANS4;
            has_o1 = true;
        }
        if has_o1 && work.lits.len() < 512 {
            encode_rans8_compact_into(&work.lits, &mut work.seq.rans_words, &mut work.seq.cand_buf)?;
            if work.seq.cand_buf.len() < work.lit_w.len() {
                core::mem::swap(&mut work.lit_w, &mut work.seq.cand_buf);
                best_sm = SOCK_MODE_RANS8_COMPACT;
            }
        }
        if !has_o1 {
            encode_rans8_compact_into(&work.lits, &mut work.seq.rans_words, &mut work.lit_w)?;
        }
    }

    let raw_bits = &arena.scratch.raw_bits;
    let lz_len = 15
        + substream_framed_len(work.ll_w.len())
        + substream_framed_len(raw_bits.len())
        + substream_framed_len(work.lit_w.len());

    if !lz_dominates && data.len() >= 4096 && lz_len.saturating_mul(100) >= o0_est.saturating_mul(80) {
        encode_adaptive_nc_nibble_into(
            data, plan.nc_o2_log2, plan.nc_o3_log2, &mut work.seq.nc, &mut work.seq.cand_buf,
        );
        let nc_len = 15 + substream_framed_len(work.seq.cand_buf.len());
        if nc_len < lz_len && nc_len < stored_len {
            let aux = LIT_XFORM_RAW | (SOCK_MODE_ADAPTIVE_NC << 4);
            write_literal_only_into(data, orig_len, 0, aux, &work.seq.cand_buf, out)?;
            return Ok(());
        }
    }

    if small_framed < lz_len && small_framed < stored_len {
        let _ = encode_small_lz_into(data, &mut work.lit_w, None);
        let aux = LIT_XFORM_RAW | (SOCK_MODE_SMALL_LZ << 4);
        write_literal_only_into(data, orig_len, 0, aux, &work.lit_w, out)?;
    } else if lz_len < stored_len {
        let aux = LIT_XFORM_RAW | (best_sm << 4);
        write_lz2d_fused_frame_into(data, orig_len, 0, aux, &work.ll_w, raw_bits, &work.lit_w, out)?;
    } else {
        write_stored_brl2_into(data, out);
    }
    Ok(())
}

fn compress_single_block_non_arena(
    data: &[u8], sockets: Option<&[u8]>, cfg: &SocketLz2dConfig, max_chain: usize, plan: &ZenTuningPlan,
) -> Result<Vec<u8>> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    if cfg.min_match < 2 || cfg.min_match > 8 || sockets.map_or(false, |s| s.len() != data.len()) {
        return Err(Error::InvalidParameter);
    }
    if data.is_empty() { return Ok(store_raw_brl2(&[])); }

    let stride = cfg.stride;
    if stride == 0 && sockets.is_none() && cfg.arrival_passes <= 1
        && cfg.min_match == 3 && max_chain == DEFAULT_FAST_CHAIN
    {
        let (mut arena, mut out) = (NibbleArena::new(), Vec::new());
        compress_1d_arena_append(data, &mut arena, &mut out)?;
        return Ok(out);
    }
    if stride == 0 && sockets.is_none() && data.len() >= 256 && is_l1d_incompressible(data) {
        return Ok(store_raw_brl2(data));
    }

    let ext_n_sockets = sockets.map_or(1usize, |s| s.iter().copied().max().map_or(1, |m| usize::from(m) + 1));
    let (mut best, mut work, mut dp_scratch) =
        (store_raw_brl2(data), WorkArena::new(), DpScratch::empty());

    let lit_only_xforms: &[u8] = if stride >= 4 && sockets.is_none() {
        &[LIT_XFORM_RAW, LIT_XFORM_SUB_STRIDE, LIT_XFORM_SUB_PAETH2D]
    } else if stride >= 2 { &[LIT_XFORM_RAW, LIT_XFORM_SUB_STRIDE] } else { &[LIT_XFORM_RAW] };
    let stride_socks: Option<(Vec<u8>, usize)> = if sockets.is_none() && stride >= 2 {
        let sv = (0..data.len()).map(|p| stride_phase_socket(p, stride)).collect();
        Some((sv, stride_phase_n_sockets(stride)))
    } else { None };

    let (mut best_prior_xform, mut best_prior_len) = (LIT_XFORM_RAW, usize::MAX);
    let mut xform_buf = Vec::new();
    let mut cand_buf = Vec::new();
    for &xf in lit_only_xforms {
        apply_full_buffer_xform_into(data, stride, xf, false, &mut xform_buf);
        let (sock_mode, sock_slice, n_sock) = if let Some(ext) = sockets {
            (SOCK_MODE_EXTERNAL, Some(ext), ext_n_sockets)
        } else if let Some((ref sv, ns)) = stride_socks {
            (SOCK_MODE_STRIDE_PHASE, Some(sv.as_slice()), ns)
        } else { (SOCK_MODE_NONE, None, 1) };
        let body = encode_substream_socket_auto(&xform_buf, sock_slice, n_sock, ScaleBits::Bits14)?;
        if body.len() < best_prior_len { best_prior_len = body.len(); best_prior_xform = xf; }
        cand_buf.clear();
        let aux = (xf & 0x0F) | (sock_mode << 4);
        write_literal_only_into(data, orig_len, stride, aux, &body, &mut cand_buf)?;
        if cand_buf.len() < best.len() { core::mem::swap(&mut best, &mut cand_buf); }
    }

    if sockets.is_none() && stride >= 4 && data.len() >= stride.saturating_mul(8) {
        if let Ok(cand) = encode_causal_2d_grad_frame(data, stride, ScaleBits::Bits14, plan) {
            keep_smaller(&mut best, cand);
        }
    }

    let (min_m, use_o1_1d) = (cfg.min_match.max(3), sockets.is_none() && stride < 2);
    let passes = bound_usize(usize::from(cfg.arrival_passes), 1, 3);
    let mut costs = CostModelQ4::analytical(data, stride, best_prior_xform, false);
    let pass1_relax = if passes >= 2 { 12usize } else { 24usize };

    dp_scratch.prepare(data.len());
    let dp_q4 = parse_arrival_dp(
        data, stride, min_m, pass1_relax, best_prior_xform,
        &costs, &mut dp_scratch,
    );
    let est_bytes = if dp_q4 == u32::MAX { usize::MAX } else { (dp_q4 as usize) / 128 };
    if use_o1_1d && data.len() >= 4096 {
        encode_adaptive_nc_nibble_into(
            data, plan.nc_o2_log2, plan.nc_o3_log2, &mut work.seq.nc, &mut work.seq.cand_buf,
        );
        cand_buf.clear();
        write_literal_only_into(
            data, orig_len, stride, LIT_XFORM_RAW | (SOCK_MODE_ADAPTIVE_NC << 4),
            &work.seq.cand_buf, &mut cand_buf,
        )?;
        if cand_buf.len() < best.len() { core::mem::swap(&mut best, &mut cand_buf); }
    }
    if est_bytes > best.len().saturating_mul(112) / 100 { return Ok(best); }

    for _ in 1..passes {
        extract_literals_into(data, &dp_scratch.streams, stride, best_prior_xform, &mut work.lits);
        let o1_fit = if use_o1_1d && work.lits.len() >= 128 {
            work.prevs.clear();
            for &p in &dp_scratch.streams.lit_positions {
                work.prevs.push(if p > 0 && p <= data.len() { data[p - 1] } else { 0 });
            }
            ClusteredSocketRans::fit(&work.lits, &work.prevs, 256, ScaleBits::Bits12).ok()
        } else { None };
        costs = CostModelQ4::from_streams(&dp_scratch.streams, stride, &work.lits, o1_fit.as_ref());
        let _ = parse_arrival_dp(
            data, stride, min_m, 32, best_prior_xform, &costs, &mut dp_scratch,
        );
    }

    let streams = &dp_scratch.streams;
    let try_nib_ll = passes >= 2 || streams.ll_codes.len() < 1024;
    let try_nib_oc = passes >= 2 || streams.off_codes.len() < 1024;
    encode_lz_seqs_into(streams, try_nib_ll, try_nib_oc, &mut work)?;

    let (base_sock_mode, lit_socks, n_lit_socks) = if let Some(ext) = sockets {
        (SOCK_MODE_EXTERNAL, Some(streams.lit_positions.iter().map(|&p| ext[p]).collect()), ext_n_sockets)
    } else if stride >= 2 {
        let ls: Vec<u8> = streams.lit_positions.iter().map(|&p| stride_phase_socket(p, stride)).collect();
        (SOCK_MODE_STRIDE_PHASE, Some(ls), stride_phase_n_sockets(stride))
    } else { (SOCK_MODE_NONE, None, 1) };

    let lz_xforms: &[u8] = if stride >= 4 && sockets.is_none() {
        &[LIT_XFORM_RAW, LIT_XFORM_SUB_REP0, LIT_XFORM_SUB_STRIDE, LIT_XFORM_SUB_PAETH2D]
    } else if stride >= 2 {
        &[LIT_XFORM_RAW, LIT_XFORM_SUB_REP0, LIT_XFORM_SUB_STRIDE]
    } else { &[LIT_XFORM_RAW, LIT_XFORM_SUB_REP0] };

    let (mut best_xf, mut best_sm, mut has_lit) = (LIT_XFORM_RAW, base_sock_mode, false);
    let mut best_lit = Vec::new();
    for &xf in lz_xforms {
        extract_literals_into(data, streams, stride, xf, &mut work.lits);
        let w = encode_substream_socket_auto(
            &work.lits, lit_socks.as_deref(), n_lit_socks, ScaleBits::Bits14,
        )?;
        if !has_lit || w.len() < best_lit.len() {
            best_xf = xf; best_sm = base_sock_mode; best_lit = w; has_lit = true;
        }
        if !use_o1_1d || work.lits.is_empty() || xf != LIT_XFORM_RAW { continue; }
        extract_1d_lit_ctx_into(
            data, streams, &mut work.lits, &mut work.prevs, &mut work.match_bytes,
            &mut work.is_pm, &mut work.is_run_start,
        );
        if encode_nibble_o1_match_into(
            &work.lits, &work.prevs, &work.match_bytes, &work.is_pm, &mut work.seq.nc, &mut work.lit_w,
        ).is_ok() && (!has_lit || work.lit_w.len() < best_lit.len()) {
            best_xf = xf; best_sm = SOCK_MODE_ADAPTIVE_O1;
            core::mem::swap(&mut best_lit, &mut work.lit_w); has_lit = true;
        }
        if passes >= 2 {
            encode_adaptive_nc_nibble_into(
                &work.lits, plan.nc_o2_log2, plan.nc_o3_log2, &mut work.seq.nc, &mut work.seq.cand_buf,
            );
            if !has_lit || work.seq.cand_buf.len() < best_lit.len() {
                best_xf = xf; best_sm = SOCK_MODE_ADAPTIVE_NC;
                core::mem::swap(&mut best_lit, &mut work.seq.cand_buf); has_lit = true;
            }
        }
    }

    if has_lit {
        cand_buf.clear();
        write_lz2d_frame_into(
            data, orig_len, stride, (best_xf & 0x0F) | (best_sm << 4),
            &work.ll_w, &work.ml_w, &work.oc_w, &dp_scratch.raw_bits, &best_lit, &mut cand_buf,
        )?;
        if cand_buf.len() < best.len() { core::mem::swap(&mut best, &mut cand_buf); }
    }
    Ok(best)
}

#[inline]
fn default_chain_for(cfg: &SocketLz2dConfig) -> usize {
    if cfg.arrival_passes <= 1 { DEFAULT_FAST_CHAIN } else { DEFAULT_MAX_CHAIN }
}

/// Compress `data` using `BRL2` with explicit `max_chain` matchfinder depth (`4..=256`).
pub fn compress_socket_lz2d_with_effort(
    data: &[u8], sockets: Option<&[u8]>, cfg: &SocketLz2dConfig, max_chain: usize,
) -> Result<Vec<u8>> {
    compress_single_block_non_arena(data, sockets, cfg, max_chain, &host_tuning_plan())
}

/// Compress `data` under an explicit [`CpuProfile`] and thread budget (`0` = profile default).
pub fn compress_socket_lz2d_with_profile(
    data: &[u8], cfg: &SocketLz2dConfig, profile: &CpuProfile, max_threads: usize,
) -> Result<Vec<u8>> {
    if cfg.min_match < 2 || cfg.min_match > 8 { return Err(Error::InvalidParameter); }
    let (plan, chain) = (profile.tuning_plan(), default_chain_for(cfg));
    if data.len() >= plan.parallel_threshold_bytes {
        let mut block_bytes = plan.l2_block_bytes;
        if cfg.stride >= 2 && cfg.stride <= block_bytes {
            block_bytes = (block_bytes / cfg.stride).max(1) * cfg.stride;
        }
        let eff_threads = if max_threads == 0 { plan.max_threads } else { max_threads.min(64) };
        let cfg_copy = *cfg;
        Ok(compress_blocks_pooled(data, block_bytes, eff_threads, move |blk| {
            compress_single_block_non_arena(blk, None, &cfg_copy, chain, &plan)
                .unwrap_or_else(|_| store_raw_brl2(blk))
        }))
    } else {
        compress_single_block_non_arena(data, None, cfg, chain, &plan)
    }
}

/// Compress `data` using the `BRL2`/`BRP2` 1D/2D arrival-parsed socket-plugged LZ architecture.
pub fn compress_socket_lz2d(
    data: &[u8], sockets: Option<&[u8]>, cfg: &SocketLz2dConfig,
) -> Result<Vec<u8>> {
    if sockets.is_some() {
        compress_single_block_non_arena(data, sockets, cfg, default_chain_for(cfg), &host_tuning_plan())
    } else {
        let profile = detect_host_profile();
        compress_socket_lz2d_with_profile(data, cfg, profile, profile.tuning_plan().max_threads)
    }
}

/// Decompress a `BRL2` or `BRP2` frame with optional caller `sockets`, row `stride`, and `max_out`.
pub fn decompress_socket_lz2d_with_limit(
    wire: &[u8], sockets: Option<&[u8]>, stride: usize, max_out: usize,
) -> Result<Vec<u8>> {
    if wire.len() < 4 { return Err(Error::TruncatedStream); }
    if wire[0..4] == MAGIC_PARALLEL_BLOCKS {
        if sockets.is_some() { return Err(Error::InvalidParameter); }
        let threads = host_tuning_plan().max_threads;
        decompress_blocks_pooled(wire, max_out, threads, move |blk, lim| {
            decompress_socket_lz2d_single_with_limit(blk, None, stride, lim)
        })
    } else if wire[0..4] == MAGIC_SOCKET_LZ2D {
        decompress_socket_lz2d_single_with_limit(wire, sockets, stride, max_out)
    } else {
        Err(Error::InvalidMagic)
    }
}

fn replay_bulk_literals_into(
    lits: &[u8], work: &WorkArena, enc_stride: usize, xform: u8, out: &mut Vec<u8>, orig_len: usize,
) -> Result<()> {
    let raw_1d = xform == LIT_XFORM_RAW && enc_stride == 0;
    cold_resize(out, orig_len, 0u8);
    let dst = out.as_mut_slice();
    let (mut reps, mut off_idx, mut pos, mut lit_pos) =
        (initial_reps(enc_stride), 0usize, 0usize, 0usize);
    for (&lit_len, &match_len) in work.pkt_ll.iter().zip(work.pkt_ml.iter()) {
        let lit_end = lit_pos.checked_add(lit_len).ok_or(Error::CorruptLzStream)?;
        let ls = lits.get(lit_pos..lit_end).ok_or(Error::CorruptLzStream)?;
        if raw_1d {
            dst[pos..pos + lit_len].copy_from_slice(ls);
            pos += lit_len;
        } else {
            for &r in ls {
                let pred = predict_literal(&dst[..pos], pos, reps[0], enc_stride, xform);
                dst[pos] = r.wrapping_add(pred);
                pos += 1;
            }
        }
        lit_pos = lit_end;
        if match_len > 0 {
            let offset = work.pkt_off[off_idx];
            off_idx += 1;
            copy_lz_match_slice(dst, pos, offset, match_len)?;
            pos += match_len;
            mtf_update(&mut reps, offset);
        }
    }
    if lit_pos != lits.len() || pos != orig_len || off_idx != work.pkt_off.len() {
        return Err(Error::CorruptLzStream);
    }
    Ok(())
}

fn decode_lz2d_packets_into(
    ll_s: &[u8], ml_s: &[u8], oc_s: &[u8], raw_bits_s: &[u8], orig_len: usize,
    enc_stride: usize, work: &mut WorkArena, mut lit_positions: Option<&mut Vec<usize>>,
) -> Result<usize> {
    decode_compact_seq_4way_into(ll_s, None, orig_len, &mut work.seq, &mut work.dec_ll)?;
    work.ll_zero.clear();
    cold_reserve(&mut work.ll_zero, work.dec_ll.len());
    for &ll in &work.dec_ll { work.ll_zero.push(u8::from(ll == 0)); }
    decode_compact_seq_4way_into(ml_s, Some(&work.ll_zero), orig_len, &mut work.seq, &mut work.dec_ml)?;
    if work.dec_ll.len() != work.dec_ml.len() { return Err(Error::CorruptLzStream); }
    work.ml_socks.clear();
    cold_reserve(&mut work.ml_socks, work.dec_ml.len());
    for &ml in &work.dec_ml { if ml != ML_CODE_NONE { work.ml_socks.push(ml.min(3)); } }
    decode_compact_seq_4way_into(oc_s, Some(&work.ml_socks), orig_len, &mut work.seq, &mut work.dec_oc)?;

    let use_2d_shell = enc_stride >= 4;
    let off_base = if use_2d_shell { OFF_CODE_2D_BASE } else { OFF_CODE_1D_BASE };
    let (shell, mut reps, mut bit_reader) =
        (build_shell_table(enc_stride), initial_reps(enc_stride), RawBitReader::new(raw_bits_s));
    work.pkt_ll.clear(); work.pkt_ml.clear(); work.pkt_off.clear();
    cold_reserve(&mut work.pkt_ll, work.dec_ll.len());
    cold_reserve(&mut work.pkt_ml, work.dec_ll.len());
    cold_reserve(&mut work.pkt_off, work.dec_oc.len());
    let (mut oc_pos, mut out_cursor, mut total_lits) = (0usize, 0usize, 0usize);

    for (&llc, &mlc) in work.dec_ll.iter().zip(work.dec_ml.iter()) {
        let lit_len = decode_len_code(llc, LL_EXACT_MAX, &mut bit_reader)?;
        if lit_len > orig_len.saturating_sub(out_cursor) { return Err(Error::OutputTooLarge); }
        if let Some(lp) = lit_positions.as_deref_mut() {
            for i in 0..lit_len { lp.push(out_cursor + i); }
        }
        out_cursor += lit_len; total_lits += lit_len;
        let match_len = if mlc == ML_CODE_NONE {
            0usize
        } else {
            let ml = decode_len_code(mlc, ML_EXACT_MAX, &mut bit_reader)?
                .checked_add(2).ok_or(Error::OutputTooLarge)?;
            if ml > orig_len.saturating_sub(out_cursor) { return Err(Error::OutputTooLarge); }
            let code = *work.dec_oc.get(oc_pos).ok_or(Error::CorruptLzStream)?;
            oc_pos += 1;
            let rep_cands = active_rep_offsets(&reps, lit_len == 0);
            let offset = decode_offset_code(
                code, use_2d_shell, off_base, &rep_cands, &shell, &mut bit_reader,
            )?;
            mtf_update(&mut reps, offset);
            work.pkt_off.push(offset);
            out_cursor += ml;
            ml
        };
        work.pkt_ll.push(lit_len);
        work.pkt_ml.push(match_len);
    }
    bit_reader.finish()?;
    if out_cursor != orig_len || oc_pos != work.dec_oc.len() { return Err(Error::CorruptLzStream); }
    Ok(total_lits)
}

fn decode_lz2d_adaptive_o1_into(
    lit_s: &[u8], total_lits: usize, enc_stride: usize, xform: u8,
    orig_len: usize, work: &mut WorkArena, out: &mut Vec<u8>,
) -> Result<()> {
    let mut dec = NibbleO1MatchDecoderRef::new(lit_s, total_lits, &mut work.seq.nc)?;
    let (mut reps, mut off_idx) = (initial_reps(enc_stride), 0usize);
    let raw_1d = xform == LIT_XFORM_RAW && enc_stride == 0;
    cold_resize(out, orig_len, 0u8);
    let (dst, mut pos) = (out.as_mut_slice(), 0usize);
    for (&lit_len, &match_len) in work.pkt_ll.iter().zip(work.pkt_ml.iter()) {
        let r0 = reps[0];
        for li in 0..lit_len {
            let prev = if pos >= 1 { dst[pos - 1] } else { 0 };
            let (mb, pm) = if li == 0 && pos > 0 && pos >= r0 && r0 > 0 {
                (dst[pos - r0], true)
            } else { (0u8, false) };
            let r = dec.decode_byte(prev, mb, pm)?;
            dst[pos] = if raw_1d {
                r
            } else {
                r.wrapping_add(predict_literal(&dst[..pos], pos, r0, enc_stride, xform))
            };
            pos += 1;
        }
        if match_len > 0 {
            let offset = work.pkt_off[off_idx];
            off_idx += 1;
            copy_lz_match_slice(dst, pos, offset, match_len)?;
            pos += match_len;
            mtf_update(&mut reps, offset);
        }
    }
    if pos != orig_len || off_idx != work.pkt_off.len() { return Err(Error::CorruptLzStream); }
    dec.finish()
}

fn decode_lz2d_bulk_lits_into(
    sock_mode: u8, lit_s: &[u8], total_lits: usize, work: &mut WorkArena,
) -> Result<()> {
    if sock_mode == SOCK_MODE_RANS8_COMPACT {
        let lut = &mut work.seq.seq_luts_mut()[0];
        decode_rans8_compact_into(lit_s, total_lits, lut, &mut work.dec_lits)
    } else {
        decode_adaptive_nc_nibble_into(lit_s, total_lits, &mut work.seq.nc, &mut work.dec_lits)
    }
}

fn decompress_1d_arena_limit_into(
    wire: &[u8], max_out: usize, work: &mut WorkArena, out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    work.dec_ll.clear(); work.dec_ml.clear(); work.dec_oc.clear();
    let mut reader = Reader::new(wire);
    expect_magic(&mut reader, &MAGIC_SOCKET_LZ2D)?;
    let (mode, aux) = (reader.read_u8()?, reader.read_u8()?);
    let orig_len_u32 = reader.read_u32_le()?;
    let orig_len = orig_len_u32 as usize;
    let expected_crc = reader.read_u32_le()?;
    if orig_len > max_out { return Err(Error::OutputTooLarge); }

    let meta = [mode, aux];
    if orig_len == 0 {
        if mode != BRL2_MODE_STORED || aux != 0 { return Err(Error::UnsupportedFormat); }
        reader.finish()?;
        return verify_brl2_crc(&meta, orig_len_u32, &[], expected_crc);
    }

    match mode {
        BRL2_MODE_STORED => {
            if aux != 0 { return Err(Error::UnsupportedFormat); }
            let raw = reader.read_bytes(orig_len)?;
            reader.finish()?;
            verify_brl2_crc(&meta, orig_len_u32, raw, expected_crc)?;
            cold_reserve(out, orig_len);
            out.extend_from_slice(raw);
            Ok(())
        }
        BRL2_MODE_LITERAL_ONLY => {
            let (xform, sock_mode) = (aux & 0x0F, aux >> 4);
            let enc_stride = reader.read_varint_u32()? as usize;
            if xform != LIT_XFORM_RAW || enc_stride != 0 { return Err(Error::UnsupportedFormat); }
            let body_s = reader.read_substream()?;
            reader.finish()?;
            match sock_mode {
                SOCK_MODE_RANS8_COMPACT => {
                    let lut = &mut work.seq.seq_luts_mut()[0];
                    decode_rans8_compact_into(body_s, orig_len, lut, out)?;
                }
                SOCK_MODE_ADAPTIVE_NC => {
                    decode_adaptive_nc_nibble_into(body_s, orig_len, &mut work.seq.nc, out)?;
                }
                SOCK_MODE_SMALL_LZ => {
                    decode_small_lz_into(body_s, orig_len, out)?;
                }
                _ => return Err(Error::UnsupportedFormat),
            }
            if out.len() != orig_len { return Err(Error::CorruptLzStream); }
            verify_brl2_crc(&meta, orig_len_u32, out, expected_crc)
        }
        BRL2_MODE_LZ2D | BRL2_MODE_LZ2D_FUSED => {
            let (xform, sock_mode) = (aux & 0x0F, aux >> 4);
            let enc_stride = reader.read_varint_u32()? as usize;
            if xform != LIT_XFORM_RAW || enc_stride != 0 { return Err(Error::UnsupportedFormat); }
            let (total_lits, lit_s) = if mode == BRL2_MODE_LZ2D_FUSED {
                let (fused_s, raw_bits_s, lit_s) =
                    (reader.read_substream()?, reader.read_substream()?, reader.read_substream()?);
                reader.finish()?;
                let tl = decode_log2_fused_seqs(
                    fused_s,
                    raw_bits_s,
                    FusedSeqDecodeCtx {
                        orig_len,
                        enc_stride: 0,
                        layout: FusedSeqLayout::socket_lz2d(false),
                        shell: None,
                    },
                    &mut work.seq.fused_seq,
                    FusedSeqDecodeOut {
                        pkt_ll: &mut work.pkt_ll,
                        pkt_ml: &mut work.pkt_ml,
                        pkt_off: &mut work.pkt_off,
                        lit_positions: None,
                    },
                )?;
                (tl, lit_s)
            } else {
                let (ll_s, ml_s, oc_s, raw_bits_s, lit_s) = (
                    reader.read_substream()?, reader.read_substream()?, reader.read_substream()?,
                    reader.read_substream()?, reader.read_substream()?,
                );
                reader.finish()?;
                let tl = decode_lz2d_packets_into(
                    ll_s, ml_s, oc_s, raw_bits_s, orig_len, 0, work, None,
                )?;
                (tl, lit_s)
            };
            match sock_mode {
                SOCK_MODE_ADAPTIVE_O1 => {
                    decode_lz2d_adaptive_o1_into(lit_s, total_lits, 0, xform, orig_len, work, out)?;
                }
                SOCK_MODE_O1_RANS4 => {
                    let inp = O1DecodeInput {
                        lit_s,
                        total_lits,
                        enc_stride: 0,
                        xform,
                        orig_len,
                        pkt_ll: &work.pkt_ll,
                        pkt_ml: &work.pkt_ml,
                        pkt_off: &work.pkt_off,
                    };
                    decode_lz2d_o1_rans4_into(&inp, &mut work.seq.o1, out)?;
                }
                SOCK_MODE_RANS8_COMPACT | SOCK_MODE_ADAPTIVE_NC => {
                    decode_lz2d_bulk_lits_into(sock_mode, lit_s, total_lits, work)?;
                    replay_bulk_literals_into(&work.dec_lits, work, 0, xform, out, orig_len)?;
                }
                _ => return Err(Error::UnsupportedFormat),
            }
            verify_brl2_crc(&meta, orig_len_u32, out, expected_crc)
        }
        _ => Err(Error::UnsupportedFormat),
    }
}

fn decompress_socket_lz2d_single_with_limit(
    wire: &[u8], sockets: Option<&[u8]>, stride: usize, max_out: usize,
) -> Result<Vec<u8>> {
    let (mut work, mut out) = (WorkArena::new(), Vec::new());
    let mut reader = Reader::new(wire);
    expect_magic(&mut reader, &MAGIC_SOCKET_LZ2D)?;
    let (mode, aux) = (reader.read_u8()?, reader.read_u8()?);
    let orig_len_u32 = reader.read_u32_le()?;
    let orig_len = orig_len_u32 as usize;
    let expected_crc = reader.read_u32_le()?;
    if orig_len > max_out { return Err(Error::OutputTooLarge); }

    let meta = [mode, aux];
    if orig_len == 0 || mode == BRL2_MODE_STORED {
        decompress_1d_arena_limit_into(wire, max_out, &mut work, &mut out)?;
        return Ok(out);
    }

    match mode {
        BRL2_MODE_LITERAL_ONLY => {
            let (xform, sock_mode) = (aux & 0x0F, aux >> 4);
            let enc_stride = reader.read_varint_u32()? as usize;
            if stride != 0 && enc_stride != stride { return Err(Error::InvalidParameter); }
            if xform == LIT_XFORM_RAW && enc_stride == 0
                && (sock_mode == SOCK_MODE_RANS8_COMPACT
                    || sock_mode == SOCK_MODE_ADAPTIVE_NC
                    || sock_mode == SOCK_MODE_SMALL_LZ)
            {
                decompress_1d_arena_limit_into(wire, max_out, &mut work, &mut out)?;
                return Ok(out);
            }
            if xform > LIT_XFORM_SUB_PAETH2D || sock_mode > SOCK_MODE_STRIDE_PHASE {
                return Err(Error::UnsupportedFormat);
            }
            let body_s = reader.read_substream()?;
            reader.finish()?;
            let mut stride_socks = Vec::new();
            let sock_slice: Option<&[u8]> = match sock_mode {
                SOCK_MODE_NONE => None,
                SOCK_MODE_EXTERNAL => {
                    let ext = sockets.ok_or(Error::InvalidParameter)?;
                    if ext.len() != orig_len { return Err(Error::InvalidParameter); }
                    Some(ext)
                }
                SOCK_MODE_STRIDE_PHASE => {
                    if enc_stride < 2 { return Err(Error::CorruptLzStream); }
                    stride_socks.reserve(orig_len);
                    for p in 0..orig_len { stride_socks.push(stride_phase_socket(p, enc_stride)); }
                    Some(&stride_socks)
                }
                _ => return Err(Error::UnsupportedFormat),
            };
            let res = decode_substream_socket_auto(body_s, sock_slice, orig_len)?;
            if res.len() != orig_len { return Err(Error::CorruptLzStream); }
            apply_full_buffer_xform_into(&res, enc_stride, xform, true, &mut out);
            if out.len() != orig_len { return Err(Error::CorruptLzStream); }
            verify_brl2_crc(&meta, orig_len_u32, &out, expected_crc)?;
            Ok(out)
        }
        BRL2_MODE_CAUSAL_2D_GRAD => {
            decode_causal_2d_grad_frame(&mut reader, meta, orig_len_u32, expected_crc, stride)
        }
        BRL2_MODE_LZ2D | BRL2_MODE_LZ2D_FUSED => {
            let (xform, sock_mode) = (aux & 0x0F, aux >> 4);
            let enc_stride = reader.read_varint_u32()? as usize;
            if stride != 0 && enc_stride != stride { return Err(Error::InvalidParameter); }
            if xform == LIT_XFORM_RAW && enc_stride == 0
                && matches!(
                    sock_mode,
                    SOCK_MODE_ADAPTIVE_O1 | SOCK_MODE_O1_RANS4
                    | SOCK_MODE_RANS8_COMPACT | SOCK_MODE_ADAPTIVE_NC
                )
            {
                decompress_1d_arena_limit_into(wire, max_out, &mut work, &mut out)?;
                return Ok(out);
            }
            if xform > LIT_XFORM_SUB_PAETH2D || sock_mode > SOCK_MODE_O1_RANS4 || sock_mode == 3 {
                return Err(Error::UnsupportedFormat);
            }
            let need_lp = sock_mode == SOCK_MODE_EXTERNAL || sock_mode == SOCK_MODE_STRIDE_PHASE;
            let mut lit_positions = Vec::new();
            let (total_lits, lit_s) = if mode == BRL2_MODE_LZ2D_FUSED {
                let (fused_s, raw_bits_s, lit_s) =
                    (reader.read_substream()?, reader.read_substream()?, reader.read_substream()?);
                reader.finish()?;
                let shell_arr = if enc_stride >= 4 {
                    Some(build_shell_table(enc_stride))
                } else {
                    None
                };
                let tl = decode_log2_fused_seqs(
                    fused_s,
                    raw_bits_s,
                    FusedSeqDecodeCtx {
                        orig_len,
                        enc_stride,
                        layout: FusedSeqLayout::socket_lz2d(enc_stride >= 4),
                        shell: shell_arr.as_ref(),
                    },
                    &mut work.seq.fused_seq,
                    FusedSeqDecodeOut {
                        pkt_ll: &mut work.pkt_ll,
                        pkt_ml: &mut work.pkt_ml,
                        pkt_off: &mut work.pkt_off,
                        lit_positions: if need_lp { Some(&mut lit_positions) } else { None },
                    },
                )?;
                (tl, lit_s)
            } else {
                let (ll_s, ml_s, oc_s, raw_bits_s, lit_s) = (
                    reader.read_substream()?, reader.read_substream()?, reader.read_substream()?,
                    reader.read_substream()?, reader.read_substream()?,
                );
                reader.finish()?;
                let tl = decode_lz2d_packets_into(
                    ll_s, ml_s, oc_s, raw_bits_s, orig_len, enc_stride, &mut work,
                    if need_lp { Some(&mut lit_positions) } else { None },
                )?;
                (tl, lit_s)
            };

            match sock_mode {
                SOCK_MODE_ADAPTIVE_O1 => {
                    decode_lz2d_adaptive_o1_into(
                        lit_s, total_lits, enc_stride, xform, orig_len, &mut work, &mut out,
                    )?;
                }
                SOCK_MODE_O1_RANS4 => {
                    let inp = O1DecodeInput {
                        lit_s,
                        total_lits,
                        enc_stride,
                        xform,
                        orig_len,
                        pkt_ll: &work.pkt_ll,
                        pkt_ml: &work.pkt_ml,
                        pkt_off: &work.pkt_off,
                    };
                    decode_lz2d_o1_rans4_into(&inp, &mut work.seq.o1, &mut out)?;
                }
                SOCK_MODE_RANS8_COMPACT | SOCK_MODE_ADAPTIVE_NC => {
                    decode_lz2d_bulk_lits_into(sock_mode, lit_s, total_lits, &mut work)?;
                    replay_bulk_literals_into(
                        &work.dec_lits, &work, enc_stride, xform, &mut out, orig_len,
                    )?;
                }
                SOCK_MODE_NONE | SOCK_MODE_EXTERNAL | SOCK_MODE_STRIDE_PHASE => {
                    let lit_socks: Option<Vec<u8>> = match sock_mode {
                        SOCK_MODE_NONE => None,
                        SOCK_MODE_EXTERNAL => {
                            let ext = sockets.ok_or(Error::InvalidParameter)?;
                            if ext.len() != orig_len { return Err(Error::InvalidParameter); }
                            Some(lit_positions.iter().map(|&p| ext[p]).collect())
                        }
                        SOCK_MODE_STRIDE_PHASE => {
                            if enc_stride < 2 { return Err(Error::CorruptLzStream); }
                            Some(lit_positions.iter()
                                .map(|&p| stride_phase_socket(p, enc_stride)).collect())
                        }
                        _ => return Err(Error::UnsupportedFormat),
                    };
                    let lits = decode_substream_socket_auto(lit_s, lit_socks.as_deref(), orig_len)?;
                    replay_bulk_literals_into(&lits, &work, enc_stride, xform, &mut out, orig_len)?;
                }
                _ => return Err(Error::UnsupportedFormat),
            }
            verify_brl2_crc(&meta, orig_len_u32, &out, expected_crc)?;
            Ok(out)
        }
        _ => Err(Error::UnsupportedFormat),
    }
}

#[inline]
pub(crate) fn decode_len_code(
    code: u8, exact_max: usize, bit_reader: &mut RawBitReader<'_>,
) -> Result<usize> {
    let c = usize::from(code);
    if c < exact_max { return Ok(c); }
    let ebits = c - exact_max;
    if ebits > 24 { return Err(Error::CorruptLzStream); }
    let extra = bit_reader.read(ebits as u8)? as usize;
    Ok((exact_max - 1) + (1usize << ebits) + extra)
}

#[inline]
fn decode_offset_code(
    code: u8, use_2d_shell: bool, off_base: u8, rep_cands: &[usize; 4],
    shell: &[usize; 32], bit_reader: &mut RawBitReader<'_>,
) -> Result<usize> {
    let c = usize::from(code);
    if c < 4 { return Ok(rep_cands[c]); }
    if use_2d_shell && c < (OFF_CODE_2D_BASE as usize) { return Ok(shell[c - 4]); }
    if code < off_base { return Err(Error::CorruptLzStream); }
    let slot = usize::from(code - off_base);
    if slot >= HALF_LOG2_SLOTS { return Err(Error::CorruptLzStream); }
    let d = if slot < 4 {
        slot
    } else {
        let ebits = (slot >> 1) - 1;
        let extra = bit_reader.read(ebits as u8)? as usize;
        ((2 + (slot & 1)) << ebits) + extra
    };
    let offset = d + 1;
    if offset == 0 || offset > MAX_OFFSET { return Err(Error::CorruptLzStream); }
    Ok(offset)
}

/// Convenience self-contained 2D arrival-parsed LZ compressor (`BRL2`).
pub fn compress_lz2d(data: &[u8], stride: usize) -> Result<Vec<u8>> {
    compress_socket_lz2d(data, None, &SocketLz2dConfig { stride, min_match: 3, arrival_passes: 1 })
}

/// Progressive anytime `BRL2` compressor mapping `budget_us` deterministically to search tiers.
pub fn compress_with_time_budget(data: &[u8], stride: usize, budget_us: u64) -> Result<(Vec<u8>, u8)> {
    let tier: u8 = if budget_us < 10_000 { 1 } else if budget_us < 40_000 { 2 }
        else if budget_us < 120_000 { 3 } else { 4 };
    let cfg1 = SocketLz2dConfig { stride, min_match: 3, arrival_passes: 1 };
    let mut best = compress_socket_lz2d_with_effort(data, None, &cfg1, DEFAULT_FAST_CHAIN)?;
    if tier >= 2 {
        let cfg2 = SocketLz2dConfig { stride, min_match: 3, arrival_passes: 2 };
        keep_smaller(&mut best, compress_socket_lz2d_with_effort(data, None, &cfg2, 48)?);
    }
    if tier >= 3 {
        let cfg3 = SocketLz2dConfig { stride, min_match: 3, arrival_passes: 2 };
        keep_smaller(&mut best, compress_socket_lz2d_with_effort(data, None, &cfg3, 96)?);
    }
    if tier >= 4 {
        let cfg4 = SocketLz2dConfig { stride, min_match: 3, arrival_passes: 3 };
        keep_smaller(&mut best, compress_socket_lz2d_with_effort(data, None, &cfg4, 256)?);
    }
    Ok((best, tier))
}

/// Caller-owned reusable L2-pinned scratch arena for zero-allocation `no_std` 1D codec cycles.
pub struct NibbleArena {
    scratch: Box<DpScratch>,
    work: Box<WorkArena>,
}

impl NibbleArena {
    /// Allocate a fresh L2-reusable scratch arena for [`compress_into_with_arena`] and decode.
    #[must_use]
    pub fn new() -> Self {
        Self { scratch: Box::new(DpScratch::empty()), work: Box::new(WorkArena::new()) }
    }

    /// Deterministically advance internal hash-table epoch state (for wraparound isolation tests).
    #[inline]
    pub fn advance_epoch(&mut self, delta: u32) {
        self.scratch.last_len = self.scratch.last_len.saturating_add(delta);
    }
}

impl Default for NibbleArena {
    #[inline]
    fn default() -> Self { Self::new() }
}

/// Outcome of [`compress_frame_isolated`] under isolation and Padme length-hiding constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameDisposition {
    /// Payload was bypassed raw (unisolated, incompressible, tiny, or padded length >= raw length).
    BypassRaw,
    /// Payload was compressed and zero-padded to the returned Padme bucket length (`<= raw_len - 1`).
    CompressedPadded(usize),
}

/// Compute the Purbs/Padme padded length (`<= 12.5%` max overhead, `O(log log N)` length buckets).
#[inline]
#[must_use]
pub const fn padme_padded_len(raw_len: usize) -> usize {
    if raw_len <= 8 { return raw_len; }
    let e = (usize::BITS - 1) - raw_len.leading_zeros();
    let s = (u32::BITS - 1) - e.leading_zeros();
    let z = e - s;
    let bit_mask = (1usize << z) - 1;
    if raw_len > usize::MAX - bit_mask { return raw_len; }
    (raw_len + bit_mask) & !bit_mask
}

/// Compress 1D `data` into caller-owned `out` reusing `arena` with `0` warm-path heap allocations.
pub fn compress_into_with_arena(data: &[u8], arena: &mut NibbleArena, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    compress_1d_arena_append(data, arena, out)
}

/// Decompress a 1D `BRL2` frame into caller-owned `out` reusing `arena` (`256 MiB` default limit).
pub fn decompress_into_with_arena(
    wire: &[u8], arena: &mut NibbleArena, out: &mut Vec<u8>,
) -> Result<()> {
    decompress_into_with_arena_limit(wire, DEFAULT_MAX_DECODE_BYTES, arena, out)
}

/// Decompress a 1D `BRL2` frame into `out` reusing `arena` with explicit `max_out` (`0` warm allocs).
pub fn decompress_into_with_arena_limit(
    wire: &[u8], max_out: usize, arena: &mut NibbleArena, out: &mut Vec<u8>,
) -> Result<()> {
    decompress_1d_arena_limit_into(wire, max_out, &mut arena.work, out)
}

/// Compress 1D `data` reusing a caller-owned [`NibbleArena`] (`Vec`-returning convenience wrapper).
pub fn compress_with_arena(data: &[u8], arena: &mut NibbleArena) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Default::default();
    compress_into_with_arena(data, arena, &mut out)?;
    Ok(out)
}

/// Compress a length-hiding isolated frame with Padme padding (`0` warm-path heap allocations).
pub fn compress_frame_isolated(
    data: &[u8], isolated: bool, arena: &mut NibbleArena, out: &mut Vec<u8>,
) -> Result<FrameDisposition> {
    out.clear();
    if !isolated || data.len() < 16 || (data.len() >= 256 && is_l1d_incompressible(data)) {
        return Ok(FrameDisposition::BypassRaw);
    }
    cold_reserve(out, data.len() + 32);
    out.extend_from_slice(&[0u8; 4]);
    compress_1d_arena_append(data, arena, out)?;
    let inner_len = out.len() - 4;
    let padded = padme_padded_len(4usize.saturating_add(inner_len));
    if padded >= data.len() { out.clear(); return Ok(FrameDisposition::BypassRaw); }
    let len_u32 = u32::try_from(inner_len).map_err(|_| Error::InvalidParameter)?;
    out[0..4].copy_from_slice(&len_u32.to_le_bytes());
    cold_resize(out, padded, 0u8);
    Ok(FrameDisposition::CompressedPadded(padded))
}

/// Decompress an isolated frame emitted by [`compress_frame_isolated`] (`0` warm-path allocs).
pub fn decompress_frame_isolated(
    wire: &[u8], is_compressed: bool, max_out: usize, arena: &mut NibbleArena, out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    if !is_compressed {
        if wire.len() > max_out { return Err(Error::OutputTooLarge); }
        cold_reserve(out, wire.len());
        out.extend_from_slice(wire);
        return Ok(());
    }
    if wire.len() < 4 { return Err(Error::TruncatedStream); }
    let inner_len = u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]) as usize;
    let framed_len = 4usize.checked_add(inner_len).ok_or(Error::CorruptLzStream)?;
    if framed_len > wire.len() || wire.len() != padme_padded_len(framed_len) {
        return Err(Error::CorruptLzStream);
    }
    let mut pad_or = 0u8;
    for &b in &wire[framed_len..] { pad_or |= b; }
    if pad_or != 0 { return Err(Error::TrailingBytes); }
    decompress_1d_arena_limit_into(&wire[4..framed_len], max_out, &mut arena.work, out)
}

/// Compress 1D `data` into a deterministic `BRP2` frame using caller-provided executor `exec`.
pub fn compress_parallel_with_exec<E>(data: &[u8], block_bytes: usize, exec: E) -> Vec<u8>
where
    E: for<'a> FnOnce(usize, &'a (dyn Fn(usize) -> (Vec<u8>, u32) + Sync + 'a)) -> Vec<(Vec<u8>, u32)>,
{
    let eff = if block_bytes == 0 { host_tuning_plan().l2_block_bytes } else { block_bytes };
    compress_blocks_with_exec(
        data, eff,
        |blk| {
            let (mut arena, mut out) = (NibbleArena::new(), Vec::new());
            if compress_1d_arena_append(blk, &mut arena, &mut out).is_ok() { out }
            else { store_raw_brl2(blk) }
        },
        exec,
    )
}

/// Decompress a `BRP2` (or single `BRL2`) frame using caller-provided executor `exec`.
pub fn decompress_parallel_with_exec<E>(wire: &[u8], max_out: usize, exec: E) -> Result<Vec<u8>>
where
    E: for<'a> FnOnce(usize, &'a (dyn Fn(usize) -> Result<Vec<u8>> + Sync + 'a)) -> Vec<Result<Vec<u8>>>,
{
    if wire.len() < 4 { return Err(Error::TruncatedStream); }
    if wire[0..4] == MAGIC_PARALLEL_BLOCKS {
        decompress_blocks_with_exec(
            wire, max_out,
            |blk, lim| {
                let (mut work, mut out) = (WorkArena::new(), Vec::new());
                if decompress_1d_arena_limit_into(blk, lim, &mut work, &mut out).is_ok() { Ok(out) }
                else { decompress_socket_lz2d_single_with_limit(blk, None, 0, lim) }
            },
            exec,
        )
    } else if wire[0..4] == MAGIC_SOCKET_LZ2D {
        decompress_socket_lz2d_single_with_limit(wire, None, 0, max_out)
    } else {
        Err(Error::InvalidMagic)
    }
}

/// Unified flagship single-call `zero-rans` compressor (`BRL2`/`BRP2`, fast empirical 1-pass DP).
pub fn compress(data: &[u8]) -> Result<Vec<u8>> { compress_lz2d(data, 0) }

/// Compress 1D `data` under an explicit [`CpuProfile`] and thread budget.
pub fn compress_with_profile(data: &[u8], profile: &CpuProfile, max_threads: usize) -> Result<Vec<u8>> {
    compress_socket_lz2d_with_profile(data, &SocketLz2dConfig::default(), profile, max_threads)
}

/// Compress 1D `data` using the detected host [`CpuProfile`] and explicit `max_threads` worker cap.
pub fn compress_parallel(data: &[u8], max_threads: usize) -> Result<Vec<u8>> {
    compress_with_profile(data, detect_host_profile(), max_threads)
}

/// Unified flagship single-call `zero-rans` decompressor (`BRL2`/`BRP2`, `256 MiB` default limit).
pub fn decompress(wire: &[u8]) -> Result<Vec<u8>> { decompress_lz2d(wire, 0) }

/// Convenience self-contained 2D arrival-parsed LZ decompressor (`BRL2`).
pub fn decompress_lz2d(wire: &[u8], stride: usize) -> Result<Vec<u8>> {
    decompress_socket_lz2d_with_limit(wire, None, stride, DEFAULT_MAX_DECODE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64_bytes(len: usize, mut z: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            out.extend_from_slice(&x.to_le_bytes()[..(len - out.len()).min(8)]);
        }
        out
    }

    #[test]
    fn l1d_incompressible_pregate_roundtrips_and_skips_compressible() {
        for &n in &[4096usize, 16_384, 65_536] {
            let ct = splitmix64_bytes(n, 0xCAFE_BABE_1234_5678 ^ (n as u64));
            assert!(is_l1d_incompressible(&ct), "ciphertext len={n} must hit pre-gate");
            let wire = compress(&ct).expect("compress ciphertext");
            assert_eq!(wire.len(), 14 + n);
            assert_eq!(decompress(&wire).expect("decompress ciphertext"), ct);
        }
        let text = b"fn compress(data: &[u8]) -> Result<Vec<u8>> { /* compressible */ }\n".repeat(64);
        assert!(!is_l1d_incompressible(&text));
        let wire = compress(&text).expect("compress text");
        assert!(wire.len() < text.len() / 2);
        assert_eq!(decompress(&wire).expect("decompress text"), text);
    }

    #[test]
    fn compress_with_arena_matches_compress_across_packets() {
        let mut arena = NibbleArena::new();
        let packets: [Vec<u8>; 4] = [
            Vec::new(),
            b"packet0_header_0000_packet0_header_0000_packet0_header_0000".to_vec(),
            splitmix64_bytes(4096, 0x1122_3344_5566_7788),
            b"fn step(x: u64) -> u64 { x.wrapping_mul(6364136223846793005) }\n".repeat(48),
        ];
        for pkt in &packets {
            let expected = compress(pkt).expect("compress");
            let actual = compress_with_arena(pkt, &mut arena).expect("compress_with_arena");
            assert_eq!(actual, expected);
            assert_eq!(decompress(&actual).expect("decompress"), *pkt);
        }
    }
}
