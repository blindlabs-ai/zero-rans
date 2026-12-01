#![forbid(unsafe_code)]
//! Stateful cross-packet VPN tunnel compression codec (`#![no_std]` + `alloc`, `0` floats).

use alloc::{vec, vec::Vec};
use core::fmt;
use core::mem::{replace, take};

use super::filters::{load32, load64, probe_stride_entropy, BitIo, FILTER_PAETH, FILTER_TRANSPOSE_D1};
use super::rans8::{decode_varint, encode_varint};
use super::stride_lz::{decode_stride_lz_block, encode_stride_lz_block, LzScratch, StreamLzState};
use super::{LARGE_BLOCK_SIZE, MAGIC_ZRANS, ZRANS_WIRE_VERSION};

/// Rolling cross-packet history window size (`64 KiB`).
pub const TUNNEL_WINDOW: usize = 65_536;
/// Maximum supported uncompressed packet size (`16 MiB`).
pub const MAX_TUNNEL_PACKET: usize = 16 * 1024 * 1024;

const FAST_PATH_LIMIT: usize = 4_096;
const TUNNEL_STATEFUL_CAP: usize = 32_768;
const MAX_HIST_BUF: usize = TUNNEL_WINDOW * 2;
const H4_BITS: u32 = 13;
const H6_BITS: u32 = 13;
const HASH_MUL: u64 = 0x9e37_79b9_7f4a_7c15;
const INIT_REPS: [u32; 4] = [1, 16, 32, 64];
const KIND_BYPASS: u8 = 0;
const KIND_RAW_HIST: u8 = 1;
const KIND_TUNNEL_LZ: u8 = 2;
const KIND_STRIDE_BLOCK: u8 = 3;
const TUNNEL_HDR_BIT: u8 = 0x40;
const SUB_OFF_EX: u8 = 0x01;
const SUB_EXT_LEN: u8 = 0x02;
const RANS_BITS: u32 = 11;
const RANS_M: u32 = 1 << RANS_BITS;
const RANS_MASK: u32 = RANS_M - 1;
const RANS_L: u32 = 1 << 14;
const RANS_UPPER: u32 = 1 << 30;

/// Error returned by [`TunnelDecoder`] on malformed frames or packet-loss desynchronization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelError {
    /// Wire frame failed magic, bounds, or entropy-stream validation.
    Malformed,
    /// Stateful packet sequence or epoch did not match the decoder's lockstep state.
    Desync {
        /// Expected session epoch on the decoder.
        expected_epoch: u32,
        /// Expected stateful packet sequence number on the decoder.
        expected_seq: u64,
        /// Epoch decoded from the incoming wire packet.
        got_epoch: u32,
        /// Sequence number decoded from the incoming wire packet.
        got_seq: u64,
    },
}

impl fmt::Display for TunnelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Malformed => f.write_str("malformed tunnel frame"),
            Self::Desync { expected_epoch: ee, expected_seq: es, got_epoch: ge, got_seq: gs } =>
                write!(f, "tunnel desync: expected epoch={ee} seq={es}, got epoch={ge} seq={gs}"),
        }
    }
}

#[inline(always)]
fn tunnel_hdr(kind: u8) -> u8 { ZRANS_WIRE_VERSION | TUNNEL_HDR_BIT | ((kind & 3) << 4) }

#[inline(always)]
fn write_hdr(kind: u8, len: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(&MAGIC_ZRANS);
    out.push(tunnel_hdr(kind));
    encode_varint(len, out);
}

#[inline(always)]
fn is_incompressible_tunnel(src: &[u8]) -> bool {
    let n = src.len();
    if n < 256 { return false; }
    let (pairs, step, td, tsd, tsame) = if n >= 512 {
        (96usize, (((n - 2) / 96).saturating_sub(1) | 1).max(1), 114u32, 13usize, 6usize)
    } else { (128usize, (n >> 7).max(1), 140u32, 17usize, 7usize) };
    let (mut seen, mut sd, mut same_d, mut prev_d, mut p) = ([0u64; 4], 0usize, 0usize, 0u8, 0usize);
    for _ in 0..pairs {
        let (a, b) = (src[p], src[p + 1]);
        let d = b.wrapping_sub(a);
        for x in [a, b] { seen[(x >> 6) as usize] |= 1u64 << (x & 63); }
        sd += usize::from(d <= 8 || d >= 248);
        same_d += usize::from(d == prev_d);
        prev_d = d;
        p += step;
    }
    seen.iter().map(|w| w.count_ones()).sum::<u32>() >= td && sd <= tsd && same_d <= tsame
}

#[inline(always)]
fn h4_idx(v32: u32) -> usize { ((v32 as u64).wrapping_mul(HASH_MUL) >> (64 - H4_BITS)) as usize }

#[inline(always)]
fn h6_idx(v64: u64) -> usize { (((v64 & 0xFFFF_FFFF_FFFF).wrapping_mul(HASH_MUL)) >> (64 - H6_BITS)) as usize }

#[inline(always)]
fn lcp_fast(a: &[u8], p1: usize, p2: usize, lim: usize) -> usize {
    let mut k = 0usize;
    while k + 8 <= lim {
        let d = load64(a, p1 + k) ^ load64(a, p2 + k);
        if d != 0 { return k + (d.trailing_zeros() >> 3) as usize; }
        k += 8;
    }
    while k < lim && a[p1 + k] == a[p2 + k] { k += 1; }
    k
}

#[inline(always)]
fn read_varint_u64(wire: &[u8], pos: &mut usize) -> Option<u64> {
    let (mut val, mut shift) = (0u64, 0u32);
    for (i, &b) in wire.get(*pos..)?.iter().take(10).enumerate() {
        let low = (b & 0x7F) as u64;
        if shift >= 64 || (low.checked_shl(shift)? >> shift) != low { return None; }
        val |= low << shift;
        if (b & 0x80) == 0 { *pos += i + 1; return Some(val); }
        shift += 7;
    }
    None
}

#[inline(always)]
fn write_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 { out.push(((v & 0x7F) as u8) | 0x80); v >>= 7; }
    out.push(v as u8);
}

#[inline(always)]
fn rv(wire: &[u8], pos: &mut usize) -> Option<usize> {
    let (v, used) = decode_varint(wire.get(*pos..)?)?;
    *pos += used;
    Some(v)
}

fn trim_hist(hist: &mut Vec<u8>) -> usize {
    let keep = TUNNEL_WINDOW.min(hist.len());
    let drop_n = hist.len() - keep;
    if drop_n > 0 { hist.copy_within(drop_n.., 0); hist.truncate(keep); }
    drop_n
}

#[inline(always)]
fn mal<T>(v: Option<T>) -> Result<T, TunnelError> { v.ok_or(TunnelError::Malformed) }

fn check_epoch_seq(exp_e: u32, exp_s: u64, wire: &[u8], pos: &mut usize) -> Result<(), TunnelError> {
    let got_e = u32::try_from(mal(rv(wire, pos))?).map_err(|_| TunnelError::Malformed)?;
    let got_s = mal(read_varint_u64(wire, pos))?;
    if got_e != exp_e || got_s != exp_s {
        return Err(TunnelError::Desync {
            expected_epoch: exp_e, expected_seq: exp_s, got_epoch: got_e, got_seq: got_s,
        });
    }
    Ok(())
}

#[inline(always)]
fn encode_offset(dist: u32, reps: &mut [u32; 4], bw: &mut BitIo<'_>) -> u8 {
    for i in 0..4 {
        if dist == reps[i] { if i > 0 { reps[..=i].rotate_right(1); } return i as u8; }
    }
    reps.rotate_right(1);
    reps[0] = dist;
    let dm1 = dist - 1;
    if dm1 < 4 { return 4 + dm1 as u8; }
    let (msb, eb) = (dm1.ilog2(), dm1.ilog2() - 1);
    bw.write_bits((dm1 & ((1u32 << eb) - 1)) as u64, eb);
    8 + (((msb - 2) << 1) | ((dm1 >> eb) & 1)) as u8
}

#[inline(always)]
fn decode_new_offset(oc: u8, br: &mut BitIo<'_>) -> Option<usize> {
    if oc < 8 { return Some((oc - 4) as usize + 1); }
    let (slot, msb) = ((oc - 8) as u32, ((oc - 8) as u32 >> 1) + 2);
    if msb > 17 { return None; }
    Some((((2 + (slot & 1)) << (msb - 1)) + (br.read_bits(msb - 1)? as u32) + 1) as usize)
}

#[inline(always)]
fn eval_slot(
    hist: &[u8], hp: usize, hist_base: u32, ent: u64, cvp: u32, min_valid: u32, v32: u32, max_len: usize,
) -> (usize, u32) {
    let vp = ent as u32;
    if (ent >> 32) as u32 != v32 || vp < min_valid || vp >= cvp { return (0, 0); }
    let (dist, cp) = ((cvp - vp) as usize, (vp - hist_base) as usize);
    if dist > TUNNEL_WINDOW || load32(hist, cp) != v32 { return (0, 0); }
    (4 + lcp_fast(hist, cp + 4, hp + 4, max_len - 4), dist as u32)
}

#[inline(always)]
fn match_score(len: usize, dist: u32, is_rep: bool) -> i32 {
    (len as i32) * 6 - if is_rep { 4 } else { 14 + dist.max(1).ilog2() as i32 }
}

#[derive(Clone, Copy, Default)]
struct EncSym11 { freq: u32, cum: u32, x_max: u32, rcp: u64, rcp_shift: u32 }

fn normalize_11bit(counts: &[u32; 256]) -> [u16; 256] {
    let tot: u64 = counts.iter().map(|&c| c as u64).sum();
    let shift = 70 + tot.ilog2();
    let (rcp, half) = (((1u128 << shift) + (tot as u128) - 1) / (tot as u128), (tot >> 1) as u128);
    let (mut freqs, mut sum, mut max_s) = ([0u16; 256], 0u32, 0usize);
    for s in 0..256usize {
        if counts[s] > counts[max_s] { max_s = s; }
        let f = ((((counts[s] as u128) * (RANS_M as u128) + half) * rcp) >> shift).max(1) as u16;
        freqs[s] = f;
        sum += f as u32;
    }
    while sum > RANS_M {
        let best = (0..256).max_by_key(|&s| freqs[s]).unwrap_or(0);
        if freqs[best] <= 1 { break; }
        let step = ((sum - RANS_M) as u16).min(freqs[best] - 1);
        freqs[best] -= step;
        sum -= step as u32;
    }
    if sum < RANS_M { freqs[max_s] += (RANS_M - sum) as u16; }
    freqs
}

struct TunnelModel {
    counts: [[u32; 256]; 3],
    updates: u64,
    enc_tbls: Vec<[EncSym11; 256]>,
    dec_luts: Vec<u32>,
}

impl TunnelModel {
    fn new(is_enc: bool) -> Self {
        let mut m = Self {
            counts: [[1u32; 256]; 3], updates: 0,
            enc_tbls: if is_enc { vec![[EncSym11::default(); 256]; 3] } else { Vec::new() },
            dec_luts: if is_enc { Vec::new() } else { vec![0u32; 3 * (RANS_M as usize)] },
        };
        m.rebuild(is_enc);
        m
    }
    fn reset(&mut self, is_enc: bool) { self.counts = [[1u32; 256]; 3]; self.updates = 0; self.rebuild(is_enc); }
    fn rebuild(&mut self, is_enc: bool) {
        for c in 0..3usize {
            let (freqs, mut cum) = (normalize_11bit(&self.counts[c]), 0usize);
            for (s, &fv) in freqs.iter().enumerate() {
                let f = fv as usize;
                if is_enc {
                    let fu = f as u32;
                    let rs = 31 + if fu == 1 { 0 } else { (fu - 1).ilog2() + 1 };
                    self.enc_tbls[c][s] = EncSym11 {
                        freq: fu, cum: cum as u32, x_max: ((RANS_L >> RANS_BITS) << 16).wrapping_mul(fu),
                        rcp: (1u64 << rs).div_ceil(fu as u64), rcp_shift: rs,
                    };
                } else {
                    let base = (s as u32) | (((f as u32) - 1) << 20);
                    let lut = &mut self.dec_luts[(c << RANS_BITS)..((c + 1) << RANS_BITS)];
                    for off in 0..f { lut[cum + off] = base | ((off as u32) << 8); }
                }
                cum += f;
            }
        }
    }
    fn observe(&mut self, toks: &[u8], ocs: &[u8], tail: &[u8], is_enc: bool) {
        for (c, sl) in [toks, ocs, tail].into_iter().enumerate() { for &b in sl { self.counts[c][b as usize] += 16; } }
        self.updates += 1;
        if self.updates <= 4 || (self.updates & 31) == 0 {
            self.rebuild(is_enc);
            for ctx in &mut self.counts { for v in ctx.iter_mut() { *v = (*v >> 1).max(1); } }
        }
    }
}

#[inline(always)]
fn rans11_enc_step(state: &mut u32, sym: &EncSym11, words: &mut Vec<u16>) {
    let mut x = *state;
    if x >= sym.x_max { words.push(x as u16); x >>= 16; }
    let q = ((x as u64).wrapping_mul(sym.rcp) >> (sym.rcp_shift & 63)) as u32;
    *state = q.wrapping_shl(RANS_BITS).wrapping_add(x.wrapping_sub(q.wrapping_mul(sym.freq))).wrapping_add(sym.cum);
}

#[inline(always)]
fn rans11_step_val(st: u32, e: u32) -> u32 {
    ((e >> 20) + 1).wrapping_mul(st >> RANS_BITS).wrapping_add((e >> 8) & RANS_MASK)
}

#[inline(always)]
fn rans11_dec_step(state: &mut u32, lut: &[u32], stream: &[u8], spos: &mut usize) -> Option<u8> {
    let e = lut[(*state & RANS_MASK) as usize];
    let next = rans11_step_val(*state, e);
    *state = if next < RANS_L {
        let b = stream.get(*spos..spos.checked_add(2)?)?;
        *spos += 2;
        (next << 16) | (u16::from_le_bytes([b[0], b[1]]) as u32)
    } else { next };
    Some(e as u8)
}

fn decode_ctx_slice(
    states: &mut [u32; 2], lane: &mut usize, lut: &[u32], stream: &[u8], spos: &mut usize, dst: &mut [u8],
) -> Option<()> {
    let (mut i, len) = (0usize, dst.len());
    if *lane == 1 && len > 0 { dst[0] = rans11_dec_step(&mut states[1], lut, stream, spos)?; *lane = 0; i = 1; }
    while i + 2 <= len && stream.len().saturating_sub(*spos) >= 4 {
        let (e0, e1) = (lut[(states[0] & RANS_MASK) as usize], lut[(states[1] & RANS_MASK) as usize]);
        let (n0, n1) = (rans11_step_val(states[0], e0), rans11_step_val(states[1], e1));
        let p = *spos;
        let w0 = u16::from_le_bytes([stream[p], stream[p + 1]]) as u32;
        let adv0 = usize::from(n0 < RANS_L) * 2;
        let w1 = u16::from_le_bytes([stream[p + adv0], stream[p + adv0 + 1]]) as u32;
        states[0] = if n0 < RANS_L { (n0 << 16) | w0 } else { n0 };
        states[1] = if n1 < RANS_L { (n1 << 16) | w1 } else { n1 };
        *spos = p + adv0 + usize::from(n1 < RANS_L) * 2;
        dst[i] = e0 as u8;
        dst[i + 1] = e1 as u8;
        i += 2;
    }
    while i < len { dst[i] = rans11_dec_step(&mut states[*lane], lut, stream, spos)?; *lane ^= 1; i += 1; }
    Some(())
}

struct TunnelState { hist: Vec<u8>, epoch: u32, state_seq: u64, model: TunnelModel, stride_sc: LzScratch }
impl TunnelState {
    fn new(is_enc: bool) -> Self {
        Self {
            hist: Vec::with_capacity(MAX_HIST_BUF), epoch: 0, state_seq: 0,
            model: TunnelModel::new(is_enc), stride_sc: LzScratch::new(),
        }
    }
    fn reset_epoch(&mut self, epoch: u32, is_enc: bool) {
        self.hist.clear();
        self.epoch = epoch;
        self.state_seq = 0;
        self.model.reset(is_enc);
    }
    fn push_hist(&mut self, pkt: &[u8]) {
        if self.hist.len() + pkt.len() > MAX_HIST_BUF { let _ = trim_hist(&mut self.hist); }
        self.hist.extend_from_slice(pkt);
        self.state_seq = self.state_seq.wrapping_add(1);
    }
}

/// Stateful cross-packet `ZRANS` tunnel encoder (`64 KiB` rolling dictionary, `0` per-packet `memset`).
///
/// Encrypted/incompressible packets bypass in `< 0.6 us` without writing to or evicting the `64 KiB`
/// compressible history ring. Packets `4,097..=32,768 B` are routed by geometry so 1D bursts stay
/// stateful while 2D Paeth/Transpose tiles and `> 32,768 B` frames use stateless stride blocks.
pub struct TunnelEncoder {
    core: TunnelState,
    h4: Vec<[u64; 2]>,
    h6: Vec<u64>,
    cur_vpos: u32,
    hist_base_vpos: u32,
    min_valid: u32,
    words: Vec<u16>,
    vecs: [Vec<u8>; 6], // [toks, ocs, ex, lits, off_b, tail]
    stride_state: StreamLzState,
}

impl Default for TunnelEncoder { fn default() -> Self { Self::new() } }

impl TunnelEncoder {
    /// Allocates a new stateful `TunnelEncoder` with a `64 KiB` rolling history and stamped tables.
    pub fn new() -> Self {
        Self {
            core: TunnelState::new(true), h4: vec![[0u64; 2]; 1 << H4_BITS], h6: vec![0u64; 1 << H6_BITS],
            cur_vpos: 1, hist_base_vpos: 1, min_valid: 1, words: Vec::with_capacity(FAST_PATH_LIMIT),
            vecs: Default::default(), stride_state: StreamLzState::new(),
        }
    }
    /// Resets the tunnel state to `(epoch = 0, seq = 0)` and invalidates history in `O(1)`.
    pub fn reset(&mut self) { self.reset_epoch(0); }
    /// Resets the tunnel state to `epoch` (`seq = 0`), invalidating history (`0` `memset`).
    pub fn reset_epoch(&mut self, epoch: u32) {
        self.core.reset_epoch(epoch, true);
        self.hist_base_vpos = self.cur_vpos;
        self.min_valid = self.cur_vpos;
        self.stride_state.reset();
    }
    /// Returns the current session epoch.
    pub fn epoch(&self) -> u32 { self.core.epoch }
    /// Returns the next stateful packet sequence number.
    pub fn state_seq(&self) -> u64 { self.core.state_seq }
    /// Returns the number of active compressible history bytes currently retained (`<= TUNNEL_WINDOW`).
    pub fn history_len(&self) -> usize { (self.cur_vpos - self.min_valid).min(TUNNEL_WINDOW as u32) as usize }

    #[inline(always)]
    fn insert_pos(&mut self, pos: usize, v32: u32, vp: u32) {
        let ent = ((v32 as u64) << 32) | (vp as u64);
        let bkt = &mut self.h4[h4_idx(v32)];
        bkt[1] = bkt[0];
        bkt[0] = ent;
        if pos + 8 <= self.core.hist.len() { self.h6[h6_idx(load64(&self.core.hist, pos))] = ent; }
    }

    fn append_and_prepare(&mut self, src: &[u8]) -> (usize, u32) {
        if self.cur_vpos > u32::MAX - 262_144 {
            let _ = trim_hist(&mut self.core.hist);
            self.h4.fill([0u64; 2]);
            self.h6.fill(0);
            (self.hist_base_vpos, self.min_valid) = (1, 1);
            self.cur_vpos = 1 + (self.core.hist.len() as u32);
            for i in 0..self.core.hist.len().saturating_sub(3) {
                self.insert_pos(i, load32(&self.core.hist, i), 1 + (i as u32));
            }
        } else if self.core.hist.len() + src.len() > MAX_HIST_BUF {
            let drop_n = trim_hist(&mut self.core.hist);
            self.hist_base_vpos = self.hist_base_vpos.wrapping_add(drop_n as u32);
            self.min_valid = self.min_valid.max(self.hist_base_vpos);
        }
        let (pkt_start, pkt_vpos) = (self.core.hist.len(), self.cur_vpos);
        self.core.hist.extend_from_slice(src);
        self.cur_vpos = self.cur_vpos.wrapping_add(src.len() as u32);
        // Anchor validity at pkt_vpos so 32 KiB packets retain the full 64 KiB rolling lookback.
        self.min_valid = self.min_valid.max(pkt_vpos.saturating_sub(TUNNEL_WINDOW as u32)).max(self.hist_base_vpos);
        (pkt_start, pkt_vpos)
    }

    #[inline(always)]
    fn write_bypass_frame(src: &[u8], out: &mut Vec<u8>) {
        let len = src.len();
        if len >= 128 && len < 16_384 {
            let hdr = [
                MAGIC_ZRANS[0], MAGIC_ZRANS[1], MAGIC_ZRANS[2], MAGIC_ZRANS[3], MAGIC_ZRANS[4],
                tunnel_hdr(KIND_BYPASS), ((len & 0x7F) as u8) | 0x80, (len >> 7) as u8,
            ];
            out.reserve(8 + len);
            out.extend_from_slice(&hdr);
        } else {
            out.reserve(10 + len);
            write_hdr(KIND_BYPASS, len, out);
        }
        out.extend_from_slice(src);
    }

    fn write_raw_hist_frame(&self, src: &[u8], out: &mut Vec<u8>) {
        write_hdr(KIND_RAW_HIST, src.len(), out);
        encode_varint(self.core.epoch as usize, out);
        write_varint_u64(self.core.state_seq, out);
        out.extend_from_slice(src);
    }

    fn encode_stride_frame(&mut self, src: &[u8], pre_probe: Option<(u8, u16, u32)>, out: &mut Vec<u8>) {
        out.reserve((src.len() >> 1) + 32);
        write_hdr(KIND_STRIDE_BLOCK, src.len(), out);
        let body_start = out.len();
        encode_stride_lz_block(&mut self.stride_state, &mut self.core.stride_sc, src, &[], 0, true, false,
            pre_probe, out);
        if out.len() - body_start >= src.len() { out.clear(); Self::write_bypass_frame(src, out); }
    }

    fn match_tunnel_lz(&mut self, pkt_start: usize, pkt_vpos: u32) {
        let (hist_len, valid_start) = (self.core.hist.len(), (self.min_valid - self.hist_base_vpos) as usize);
        let mut obw = BitIo::with_buf(&[], take(&mut self.vecs[4]));
        let limit = hist_len.saturating_sub(7);
        let (mut reps, mut anc, mut p, mut miss) = (INIT_REPS, pkt_start, pkt_start, 0usize);
        while p < limit {
            let (v32, cvp) = (load32(&self.core.hist, p), pkt_vpos + (p - pkt_start) as u32);
            let cur_ent = ((v32 as u64) << 32) | (cvp as u64);
            let b4 = &mut self.h4[h4_idx(v32)];
            let e4 = *b4;
            b4[1] = b4[0];
            b4[0] = cur_ent;
            let e6 = if p + 8 <= hist_len {
                replace(&mut self.h6[h6_idx(load64(&self.core.hist, p))], cur_ent)
            } else { 0 };
            let max_len = (hist_len - p).min(TUNNEL_STATEFUL_CAP);
            let avail_hist = (p - valid_start).min(TUNNEL_WINDOW);
            let (mut ml, mut dist, mut best_sc) = (0usize, 0u32, i32::MIN);
            for &r in &reps {
                let ru = r as usize;
                if ru <= avail_hist && ((load32(&self.core.hist, p - ru) ^ v32) & 0xff_ffff) == 0 {
                    let l = 3 + lcp_fast(&self.core.hist, p - ru + 3, p + 3, max_len - 3);
                    let sc = match_score(l, r, true);
                    if sc > best_sc { (ml, dist, best_sc) = (l, r, sc); }
                }
            }
            for (thresh, slot) in [(16usize, e6), (12, e4[0]), (12, e4[1])] {
                if ml < thresh {
                    let (l, d) = eval_slot(&self.core.hist, p, self.hist_base_vpos, slot, cvp,
                        self.min_valid, v32, max_len);
                    if l > 0 {
                        let sc = match_score(l, d, false);
                        if sc > best_sc { (ml, dist, best_sc) = (l, d, sc); }
                    }
                }
            }
            if ml == 0 { p += 1 + (miss >> 6); miss += 1; continue; }
            let mut q = p;
            if ml < 12 && q + 1 < limit && q + 9 <= hist_len {
                let nv64 = load64(&self.core.hist, q + 1);
                let (nl, nd) = eval_slot(&self.core.hist, q + 1, self.hist_base_vpos, self.h6[h6_idx(nv64)],
                    cvp + 1, self.min_valid, nv64 as u32, max_len - 1);
                if nl > ml && match_score(nl, nd, false) > best_sc + 6 { (ml, dist) = (nl, nd); q += 1; }
            }
            let mut cp = q - dist as usize;
            while q > anc && cp > valid_start && self.core.hist[q - 1] == self.core.hist[cp - 1] {
                q -= 1; cp -= 1; ml += 1;
            }
            miss = 0;
            let ll = q - anc;
            self.vecs[3].extend_from_slice(&self.core.hist[anc..q]);
            let ll4 = if ll < 15 { ll as u8 } else { encode_varint(ll - 15, &mut self.vecs[2]); 15 };
            let ml4 = if ml < 18 { (ml - 3) as u8 } else { encode_varint(ml - 18, &mut self.vecs[2]); 15 };
            self.vecs[0].push((ll4 << 4) | ml4);
            self.vecs[1].push(encode_offset(dist, &mut reps, &mut obw));
            anc = q + ml;
            let step = if ml > 24 { 2 } else { 1 };
            let mut r = p + 1;
            while r < anc.min(limit) {
                self.insert_pos(r, load32(&self.core.hist, r), pkt_vpos + (r - pkt_start) as u32);
                r += step;
            }
            p = anc;
        }
        if anc < hist_len { self.vecs[3].extend_from_slice(&self.core.hist[anc..hist_len]); }
        for r in limit..hist_len.saturating_sub(3) {
            self.insert_pos(r, load32(&self.core.hist, r), pkt_vpos + (r - pkt_start) as u32);
        }
        self.vecs[4] = obw.finish();
    }

    /// Encodes one packet into `out`, reusing all internal scratch buffers (`0` table `memset`).
    pub fn encode_packet_into(&mut self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let n = src.len();
        if n == 0 || is_incompressible_tunnel(src) { Self::write_bypass_frame(src, out); return; }
        if n > TUNNEL_STATEFUL_CAP { self.encode_stride_frame(src, None, out); return; }
        if n > FAST_PATH_LIMIT {
            let probe = probe_stride_entropy(src);
            if probe.0 == FILTER_PAETH || probe.0 == FILTER_TRANSPOSE_D1 {
                self.encode_stride_frame(src, Some(probe), out);
                return;
            }
        }
        let (pkt_start, pkt_vpos) = self.append_and_prepare(src);
        for v in &mut self.vecs[..4] { v.clear(); }
        if n < 16 { self.vecs[3].extend_from_slice(src); } else { self.match_tunnel_lz(pkt_start, pkt_vpos); }
        if self.vecs[0].is_empty() {
            self.write_raw_hist_frame(src, out);
            self.core.state_seq = self.core.state_seq.wrapping_add(1);
            return;
        }
        let [toks, ocs, ex, lits, off_b, tail] = &mut self.vecs;
        let sub_flags = (u8::from(!off_b.is_empty()) * SUB_OFF_EX) | (u8::from(!ex.is_empty()) * SUB_EXT_LEN);
        out.reserve(n + 36);
        write_hdr(KIND_TUNNEL_LZ, n, out);
        encode_varint(self.core.epoch as usize, out);
        write_varint_u64(self.core.state_seq, out);
        encode_varint(toks.len(), out);
        encode_varint(lits.len(), out);
        out.push(sub_flags);
        if !off_b.is_empty() { encode_varint(off_b.len(), out); }
        if !ex.is_empty() { encode_varint(ex.len(), out); }
        tail.clear();
        for sl in [off_b.as_slice(), ex.as_slice(), lits.as_slice()] { tail.extend_from_slice(sl); }
        let (mut lane, mut states) = ((toks.len() + ocs.len() + tail.len() - 1) & 1, [RANS_L; 2]);
        self.words.clear();
        let tbls = &self.core.model.enc_tbls;
        for (tbl, sl) in [(&tbls[2], tail.as_slice()), (&tbls[1], ocs.as_slice()), (&tbls[0], toks.as_slice())] {
            for &b in sl.iter().rev() {
                rans11_enc_step(&mut states[lane], &tbl[b as usize], &mut self.words);
                lane ^= 1;
            }
        }
        for st in states { out.extend_from_slice(&st.to_le_bytes()); }
        encode_varint(self.words.len(), out);
        let w_base = out.len();
        out.resize(w_base + self.words.len() * 2, 0);
        for (dst, &w) in out[w_base..].chunks_exact_mut(2).zip(self.words.iter().rev()) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        if out.len() >= n + 11 { out.clear(); self.write_raw_hist_frame(src, out); }
        else { self.core.model.observe(toks, ocs, tail, true); }
        self.core.state_seq = self.core.state_seq.wrapping_add(1);
    }

    /// Encodes one packet and returns the framed `ZRANS` tunnel wire bytes.
    pub fn encode_packet(&mut self, src: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() + 16);
        self.encode_packet_into(src, &mut out);
        out
    }
}

/// Stateful cross-packet `ZRANS` tunnel decoder operating in lockstep with [`TunnelEncoder`].
///
/// Encrypted bypass frames and stateless stride blocks do not mutate or depend on the `64 KiB`
/// rolling dictionary. Truncated, malformed, or out-of-order stateful frames roll back cleanly with
/// zero state mutation.
pub struct TunnelDecoder { core: TunnelState, tmp: Vec<u8> }

impl Default for TunnelDecoder { fn default() -> Self { Self::new() } }

impl TunnelDecoder {
    /// Allocates a new stateful `TunnelDecoder`.
    pub fn new() -> Self { Self { core: TunnelState::new(false), tmp: Vec::with_capacity(FAST_PATH_LIMIT + 256) } }
    /// Resets the decoder to `(epoch = 0, seq = 0)` and clears history without freeing capacity.
    pub fn reset(&mut self) { self.reset_epoch(0); }
    /// Resets the decoder to `epoch` (`seq = 0`) and clears history.
    pub fn reset_epoch(&mut self, epoch: u32) { self.core.reset_epoch(epoch, false); }
    /// Returns the current session epoch.
    pub fn epoch(&self) -> u32 { self.core.epoch }
    /// Returns the next expected stateful packet sequence number.
    pub fn state_seq(&self) -> u64 { self.core.state_seq }
    /// Returns the number of active compressible history bytes currently retained (`<= TUNNEL_WINDOW`).
    pub fn history_len(&self) -> usize { self.core.hist.len().min(TUNNEL_WINDOW) }

    /// Decodes one `ZRANS` tunnel frame into `out`, leaving state and `out` untouched on any error.
    pub fn decode_packet_into(&mut self, wire: &[u8], out: &mut Vec<u8>) -> Result<(), TunnelError> {
        out.clear();
        if mal(wire.get(..5))? != MAGIC_ZRANS { return Err(TunnelError::Malformed); }
        let hdr = *mal(wire.get(5))?;
        if (hdr & 0xC0) != TUNNEL_HDR_BIT || (hdr & 0x0F) != ZRANS_WIRE_VERSION {
            return Err(TunnelError::Malformed);
        }
        let (kind, mut pos) = ((hdr >> 4) & 0x03, 6usize);
        let raw_len = mal(rv(wire, &mut pos))?;
        if raw_len > MAX_TUNNEL_PACKET { return Err(TunnelError::Malformed); }
        match kind {
            KIND_BYPASS | KIND_RAW_HIST => {
                if kind == KIND_RAW_HIST { check_epoch_seq(self.core.epoch, self.core.state_seq, wire, &mut pos)?; }
                let end = mal(pos.checked_add(raw_len))?;
                if end != wire.len() { return Err(TunnelError::Malformed); }
                let payload = mal(wire.get(pos..end))?;
                out.try_reserve_exact(raw_len).map_err(|_| TunnelError::Malformed)?;
                out.extend_from_slice(payload);
                if kind == KIND_RAW_HIST { self.core.push_hist(payload); }
                Ok(())
            }
            KIND_TUNNEL_LZ => self.decode_tunnel_lz(wire, pos, raw_len, out),
            KIND_STRIDE_BLOCK => {
                if raw_len > wire.len().saturating_sub(pos).saturating_mul(LARGE_BLOCK_SIZE) {
                    return Err(TunnelError::Malformed);
                }
                let body = mal(wire.get(pos..))?;
                let used = mal(decode_stride_lz_block(&mut self.core.stride_sc, body, &[], raw_len, out))?;
                if pos.checked_add(used) != Some(wire.len()) || out.len() != raw_len {
                    out.clear(); return Err(TunnelError::Malformed);
                }
                Ok(())
            }
            _ => Err(TunnelError::Malformed),
        }
    }

    fn decode_tunnel_lz(
        &mut self, wire: &[u8], mut pos: usize, raw_len: usize, out: &mut Vec<u8>,
    ) -> Result<(), TunnelError> {
        if raw_len > TUNNEL_STATEFUL_CAP { return Err(TunnelError::Malformed); }
        check_epoch_seq(self.core.epoch, self.core.state_seq, wire, &mut pos)?;
        let (n_seq, n_lits) = (mal(rv(wire, &mut pos))?, mal(rv(wire, &mut pos))?);
        if n_seq == 0 || n_seq > raw_len || n_lits > raw_len { return Err(TunnelError::Malformed); }
        let sub_flags = *mal(wire.get(pos))?;
        pos += 1;
        if (sub_flags & !(SUB_OFF_EX | SUB_EXT_LEN)) != 0 { return Err(TunnelError::Malformed); }
        let sub_cap = raw_len.saturating_mul(2).saturating_add(32);
        let mut read_sub = |flag: u8| -> Result<usize, TunnelError> {
            if (sub_flags & flag) == 0 { return Ok(0); }
            let l = mal(rv(wire, &mut pos))?;
            if l > sub_cap { Err(TunnelError::Malformed) } else { Ok(l) }
        };
        let (off_ex_len, ext_len) = (read_sub(SUB_OFF_EX)?, read_sub(SUB_EXT_LEN)?);
        let tail_len = mal(off_ex_len.checked_add(ext_len).and_then(|v| v.checked_add(n_lits)))?;
        let packed_len = mal(n_seq.checked_mul(2).and_then(|v| v.checked_add(tail_len)))?;
        let st_b = mal(wire.get(pos..mal(pos.checked_add(8))?))?;
        pos += 8;
        let mut states = [load32(st_b, 0), load32(st_b, 4)];
        if states.iter().any(|&s| s < RANS_L || s >= RANS_UPPER) { return Err(TunnelError::Malformed); }
        let n_words = mal(rv(wire, &mut pos))?;
        let end = mal(pos.checked_add(mal(n_words.checked_mul(2))?))?;
        if end != wire.len() { return Err(TunnelError::Malformed); }
        let stream = mal(wire.get(pos..end))?;
        self.tmp.clear();
        self.tmp.try_reserve_exact(packed_len).map_err(|_| TunnelError::Malformed)?;
        self.tmp.resize(packed_len, 0);
        let (m_sz, mut spos, mut lane) = (RANS_M as usize, 0usize, 0usize);
        for (c, range) in [(0usize, 0..n_seq), (1, n_seq..n_seq * 2), (2, n_seq * 2..packed_len)] {
            let lut = &self.core.model.dec_luts[c * m_sz..(c + 1) * m_sz];
            mal(decode_ctx_slice(&mut states, &mut lane, lut, stream, &mut spos, &mut self.tmp[range]))?;
        }
        if spos != stream.len() || states != [RANS_L; 2] { return Err(TunnelError::Malformed); }
        let (toks, ocs, tail) = (&self.tmp[..n_seq], &self.tmp[n_seq..n_seq * 2], &self.tmp[n_seq * 2..]);
        let (off_ex, rest) = tail.split_at(off_ex_len);
        let (ex, lits) = rest.split_at(ext_len);
        out.try_reserve_exact(raw_len).map_err(|_| TunnelError::Malformed)?;
        out.resize(raw_len, 0);
        let dict = &self.core.hist[self.core.hist.len() - self.core.hist.len().min(TUNNEL_WINDOW)..];
        if decode_tunnel_ops(toks, ocs, off_ex, ex, lits, dict, out).is_none() {
            out.clear(); return Err(TunnelError::Malformed);
        }
        self.core.model.observe(toks, ocs, tail, false);
        self.core.push_hist(&out[..raw_len]);
        Ok(())
    }

    /// Decodes one `ZRANS` tunnel frame into a newly allocated `Vec<u8>`.
    pub fn decode_packet(&mut self, wire: &[u8]) -> Result<Vec<u8>, TunnelError> {
        let mut out = Vec::new();
        self.decode_packet_into(wire, &mut out)?;
        Ok(out)
    }
}

fn decode_tunnel_ops(
    toks: &[u8], ocs: &[u8], off_ex: &[u8], ex: &[u8], lits: &[u8], dict: &[u8], out: &mut [u8],
) -> Option<()> {
    let (mut br, raw_len, n_lits) = (BitIo::with_buf(off_ex, Vec::new()), out.len(), lits.len());
    let (mut ext_pos, mut lit_pos, mut cur, mut reps) = (0usize, 0usize, 0usize, INIT_REPS);
    for (&tok, &oc) in toks.iter().zip(ocs.iter()) {
        let (ll4, ml4) = ((tok >> 4) as usize, (tok & 0x0f) as usize);
        let ll = if ll4 < 15 { ll4 } else { 15usize.checked_add(rv(ex, &mut ext_pos)?)? };
        let (lit_end, cur_lit) = (lit_pos.checked_add(ll)?, cur.checked_add(ll)?);
        if lit_end > n_lits || cur_lit > raw_len { return None; }
        if ll > 0 { out[cur..cur_lit].copy_from_slice(&lits[lit_pos..lit_end]); }
        (lit_pos, cur) = (lit_end, cur_lit);
        let dist = if oc < 4 {
            let d = reps[oc as usize] as usize;
            reps[..=oc as usize].rotate_right(1);
            d
        } else {
            let d = decode_new_offset(oc, &mut br)?;
            if d > TUNNEL_WINDOW { return None; }
            reps.rotate_right(1);
            reps[0] = d as u32;
            d
        };
        let ml = if ml4 < 15 { ml4 + 3 } else { 18usize.checked_add(rv(ex, &mut ext_pos)?)? };
        if dist == 0 || dist > TUNNEL_WINDOW || cur.checked_add(ml)? > raw_len { return None; }
        let (mut pos, mut rem) = (cur, ml);
        if dist > pos {
            let back = dist - pos;
            if back > dict.len() { return None; }
            let (ds, first) = (dict.len() - back, rem.min(back));
            out[pos..pos + first].copy_from_slice(&dict[ds..ds + first]);
            pos += first;
            rem -= first;
        }
        while rem > 0 {
            let step = if dist == 1 { let b = out[pos - 1]; out[pos..pos + rem].fill(b); rem }
            else { let s = dist.min(rem); out.copy_within(pos - dist..pos - dist + s, pos); s };
            pos += step;
            rem -= step;
        }
        cur += ml;
    }
    if n_lits - lit_pos != raw_len - cur || ext_pos != ex.len() { return None; }
    out[cur..raw_len].copy_from_slice(&lits[lit_pos..n_lits]);
    Some(())
}
