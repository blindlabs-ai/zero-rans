//! Compact ultra-low-bitrate (`<= 0.050 bpp`) video profile (`BVF1` + `VF_COMPACT_V2`).

use alloc::vec;
use alloc::vec::Vec;

use crate::lz_split::decompress_lz_split_with_limit;
use crate::rans8::{encode_order1_8way, ContextMap, RansModel};
use crate::residual::{
    forward_dct_8x8, inverse_dct_8x8, zigzag_decode_u16, zigzag_encode_i16, ResidualStreamObs,
    ZIGZAG_8X8,
};
use crate::video::{
    apply_8x8_edge_filter, avc_deblock_delta, blit_quad8, block_dist, decode_with_optional_prior,
    encode_side_stream, encode_with_optional_prior, extract_quad8, finish_bvf1_frame,
    predict_intra_block, resolve_decode_reference, validate_encode_inputs, validate_yuv420_dims,
    write_patch, CodecProfile, FrameKind, FramePriors, FrameSymbolObs, PaddedCanvas, VideoConfig,
    Yuv420Frame, MAGIC_VIDEO_FRAME, VF_COMPACT_V2, VF_INTRA_REFRESH, VF_KNOCKOUT_RAW_MV,
    VF_LOOP_FILTER, VF_LZ_SIDE,
};
use crate::wire::{expect_magic, framed_header_crc, write_substream, Error, Reader, Result};

const COMPACT_INTRA_BASE: u8 = 0;
const COMPACT_PMV_SKIP: u8 = 4;
const COMPACT_MVD_SKIP: u8 = 5;
const COMPACT_PMV_RES: u8 = 6;
const COMPACT_MVD_RES: u8 = 7;

const TOK_LAST_BASE: u8 = 0xF0;
const TOK_ZRL15: u8 = 0xFE;
const TOK_EOB: u8 = 0xFF;
const LAMBDA_QUAD_COEFF: u64 = 36;

/// Perceptual `8x8` quantizer step rows and exact 40-bit reciprocal rows.
struct CompactQuantTable {
    steps: [[i32; 8]; 8],
    recips: [[u64; 8]; 8],
}

/// Fill one 8-column row of perceptual quantizer steps `(16 + 3 * (row + c)) / 16`.
/// @domain qp: 1..=4096, row: 0..=7
#[inline]
fn build_quant_steps_row8_core(qp: i32, row: i32, steps: &mut [i32; 8]) {
    for c in 0..8usize {
        let s = (qp * 8 * (16 + 3 * (row + (c as i32))) + 8) >> 4;
        steps[c] = if s < 1 { 1 } else { s };
    }
}

#[inline]
fn recip40_step(step: i32) -> u64 {
    let d = if step < 1 { 1u64 } else { step as u64 };
    ((1u64 << 40) + d - 1) / d
}

fn build_quant_table(q_plane: i32) -> CompactQuantTable {
    let qp = if q_plane < 1 { 1 } else if q_plane > 4096 { 4096 } else { q_plane };
    let mut steps = [[1i32; 8]; 8];
    let mut recips = [[0u64; 8]; 8];
    for r in 0..8usize {
        build_quant_steps_row8_core(qp, r as i32, &mut steps[r]);
        recips[r] = [
            recip40_step(steps[r][0]), recip40_step(steps[r][1]),
            recip40_step(steps[r][2]), recip40_step(steps[r][3]),
            recip40_step(steps[r][4]), recip40_step(steps[r][5]),
            recip40_step(steps[r][6]), recip40_step(steps[r][7]),
        ];
    }
    CompactQuantTable { steps, recips }
}

/// Quadratic Lagrangian rate multiplier `lambda_q8(q_px) = 36 * q_px^2`.
#[inline]
#[must_use]
pub const fn quadratic_lambda_q8(q_px: u8) -> u64 {
    let q = if q_px == 0 { 1u64 } else { q_px as u64 };
    LAMBDA_QUAD_COEFF * q * q
}

/// Exact 40-bit reciprocal dead-zone perceptual quantizer for one 8-coefficient row.
/// @domain coeffs: -4194304..=4194304, steps: 1..=120000, recips: 1..=1099511627776, is_intra: 0..=1
#[inline]
fn quantize_row8_perceptual_core(
    coeffs: &[i32; 8], steps: &[i32; 8], recips: &[u64; 8], is_intra: u32, out: &mut [i16; 8],
) {
    for c in 0..8usize {
        let v = coeffs[c] as i64;
        let step = steps[c] as u64;
        let dz = if is_intra != 0 {
            (step * 1_431_655_766u64) >> 32
        } else {
            (step * 1_431_655_766u64) >> 33
        };
        let av = (if v < 0 { -v } else { v }) as u64;
        let q = ((av + dz) * recips[c]) >> 40;
        let sq = if v < 0 { -(q as i64) } else { q as i64 };
        out[c] = if sq > 32_767 {
            32_767
        } else if sq < -32_768 {
            -32_768
        } else {
            sq as i16
        };
    }
}

#[inline]
fn quantize_8x8_perceptual(coeffs: &[i32; 64], qt: &CompactQuantTable, is_intra: bool) -> [i16; 64] {
    let mut out = [0i16; 64];
    let intra_u32 = u32::from(is_intra);
    for r in 0..8usize {
        let base = r * 8;
        let mut crow = [0i32; 8];
        crow.copy_from_slice(&coeffs[base..base + 8]);
        let mut qrow = [0i16; 8];
        quantize_row8_perceptual_core(&crow, &qt.steps[r], &qt.recips[r], intra_u32, &mut qrow);
        out[base..base + 8].copy_from_slice(&qrow);
    }
    out
}

/// Dequantize one 8-coefficient row against perceptual step weights using widened `i64` arithmetic.
/// @domain qcoeffs: -32768..=32767, steps: 1..=120000
#[inline]
fn dequant_row8_core(qcoeffs: &[i16; 8], steps: &[i32; 8], out: &mut [i32; 8]) {
    for c in 0..8usize {
        let p = (qcoeffs[c] as i64) * (steps[c] as i64);
        out[c] = if p > 2_147_483_647 {
            2_147_483_647
        } else if p < -2_147_483_648 {
            -2_147_483_648
        } else {
            p as i32
        };
    }
}

#[inline]
fn dequant_idct_8x8(qcoeffs: &[i16; 64], steps: &[[i32; 8]; 8]) -> [i16; 64] {
    let mut dq = [0i32; 64];
    for r in 0..8usize {
        let base = r * 8;
        let mut qrow = [0i16; 8];
        qrow.copy_from_slice(&qcoeffs[base..base + 8]);
        let mut drow = [0i32; 8];
        dequant_row8_core(&qrow, &steps[r], &mut drow);
        dq[base..base + 8].copy_from_slice(&drow);
    }
    inverse_dct_8x8(&dq)
}

/// Compute 8 clipped 1D sample offsets `(p0, p1)` for half-pel motion interpolation.
/// @domain s0: -512..=16384, f: 0..=1, lim: 1..=16384, stride: 1..=16384
#[inline]
fn halfpel_clip_axis8_core(
    s0: i32, f: i32, lim: i32, stride: i32, out0: &mut [u32; 8], out1: &mut [u32; 8],
) {
    let hi = lim - 1;
    for k in 0..8usize {
        let a = s0 + (k as i32);
        let b = a + f;
        let ca = if a <= 0 { 0 } else if a >= hi { hi } else { a };
        let cb = if b <= 0 { 0 } else if b >= hi { hi } else { b };
        out0[k] = (ca * stride) as u32;
        out1[k] = (cb * stride) as u32;
    }
}

/// Branchless 8-pixel half-pel bilinear blend (exact for all `(fx, fy)` via axis replication).
#[inline]
fn halfpel_blend_row8_core(
    a0: &[u8; 8], a1: &[u8; 8], b0: &[u8; 8], b1: &[u8; 8], out: &mut [u8; 8],
) {
    for c in 0..8usize {
        let sum = (a0[c] as u32) + (a1[c] as u32) + (b0[c] as u32) + (b1[c] as u32) + 2;
        out[c] = (sum >> 2) as u8;
    }
}

/// Subtract one 8-pixel prediction row from source pixels into `i16` residuals.
#[inline]
fn sub_row8_res_core(src: &[u8; 8], pred: &[u8; 8], out: &mut [i16; 8]) {
    for c in 0..8usize {
        out[c] = (src[c] as i16) - (pred[c] as i16);
    }
}

/// Add one 8-pixel inverse-DCT residual row to prediction pixels and clamp into `0..=255`.
#[inline]
fn add_clip_row8_core(pred: &[u8; 8], inv: &[i16; 8], out: &mut [u8; 8]) {
    for c in 0..8usize {
        let s = (pred[c] as i32) + (inv[c] as i32);
        out[c] = if s < 0 { 0u8 } else if s > 255 { 255u8 } else { s as u8 };
    }
}

/// Compute one 8-pixel constant-DC residual row `v_dc - rec[c]` for 31-P drift verification.
/// @domain v_dc: 0..=255
#[inline]
fn sub_dc_row8_core(v_dc: i32, rec: &[u8; 8], out: &mut [i16; 8]) {
    for c in 0..8usize {
        out[c] = (v_dc - (rec[c] as i32)) as i16;
    }
}

/// Unpack 6-bit coded block pattern into 6 per-block flags (`0` or `1`).
/// @domain cbp6: 0..=63
#[inline]
fn unpack_cbp6_core(cbp6: u32, out: &mut [u8; 6]) {
    for bi in 0..6usize {
        out[bi] = ((cbp6 >> bi) & 1) as u8;
    }
}

/// Select the top-2 lowest-SAD intra modes out of 4 candidates.
#[inline]
fn select_top2_sad4_core(sads: &[u32; 4], out_subs: &mut [u32; 2]) {
    let (mut s0, mut d0) = (0u32, 4_294_967_295u32);
    for sub in 0..4usize {
        let sad = sads[sub];
        let lt = sad < d0;
        s0 = if lt { sub as u32 } else { s0 };
        d0 = if lt { sad } else { d0 };
    }
    let (mut s1, mut d1) = (if s0 == 0 { 1u32 } else { 0u32 }, 4_294_967_295u32);
    for sub in 0..4usize {
        let sad = sads[sub];
        let sub_u = sub as u32;
        let lt = sub_u != s0 && sad < d1;
        s1 = if lt { sub_u } else { s1 };
        d1 = if lt { sad } else { d1 };
    }
    out_subs[0] = s0;
    out_subs[1] = s1;
}

/// Pick the lowest-cost motion candidate index (`0..=3`, or `4` if none improves `best_in`).
#[inline]
fn pick_best_mv4_core(
    costs: &[u64; 4], valid: &[u8; 4], best_in: &[u64; 1], out_best: &mut [u64; 1],
    out_idx: &mut [u32; 1],
) {
    let mut best = best_in[0];
    let mut idx = 4u32;
    for k in 0..4usize {
        let take = valid[k] != 0 && costs[k] < best;
        best = if take { costs[k] } else { best };
        idx = if take { k as u32 } else { idx };
    }
    out_best[0] = best;
    out_idx[0] = idx;
}

/// Count occurrences of `target` across an 8-byte mode chunk.
#[inline]
fn count_mode_eq8_core(modes: &[u8; 8], target: u8, out: &mut [u32; 1]) {
    let mut acc = 0u32;
    for c in 0..8usize {
        acc += (modes[c] == target) as u32;
    }
    out[0] = acc;
}

/// Scan an 8-element zig-zag coefficient chunk and update `last_plus1` (`0..=64`).
/// @domain base_pos: 0..=56, cur_last_p1: 0..=64
#[inline]
fn scan_nz_row8_core(vals: &[i16; 8], base_pos: u32, cur_last_p1: u32, out_last_p1: &mut [u32; 1]) {
    let mut lp1 = cur_last_p1;
    for c in 0..8usize {
        let p1 = base_pos + (c as u32) + 1;
        lp1 = if vals[c] != 0 { p1 } else { lp1 };
    }
    out_last_p1[0] = lp1;
}

/// Compute per-coefficient magnitude bit cost (`0`, `3`, `5`, or `6 + 2*bitlen`) across 8 lanes.
#[inline]
fn coeff_mag_bits_row8_core(vals: &[i16; 8], out_mag: &mut [u8; 8]) {
    for c in 0..8usize {
        let v = vals[c] as i32;
        let av = (if v < 0 { -v } else { v }) as u32;
        let b8 = ((av >= 256) as u32) << 3;
        let r8 = av >> b8;
        let b4 = ((r8 >= 16) as u32) << 2;
        let r4 = r8 >> b4;
        let b2 = ((r4 >= 4) as u32) << 1;
        let r2 = r4 >> b2;
        let bitlen = b8 + b4 + b2 + ((r2 >= 2) as u32) + 1;
        let mag_ge2 = if av <= 3 { 5u32 } else { 6u32 + (bitlen << 1) };
        let mag_nz = if av == 1 { 3u32 } else { mag_ge2 };
        out_mag[c] = (if av == 0 { 0u32 } else { mag_nz }) as u8;
    }
}

/// Accumulate exact bit cost for 1 pre-scored zig-zag magnitude (`pos <= last_pos`).
/// Writes `out = [bits, zrun_out]`.
/// @domain mag: 0..=40, pos: 0..=63, last_pos: 0..=63, zrun: 0..=63
#[inline]
fn estimate_zrun1_bits_core(mag: u32, pos: u32, last_pos: u32, zrun: u32, out: &mut [u32; 2]) {
    let zc = (zrun & 63) as i32;
    let mc = (mag & 63) as i32;
    let z15 = (zc * 2_185) >> 15;
    let zr = zc - z15 * 15;
    let is_last = (pos == last_pos) as i32;
    let is_short = is_last & ((zr <= 6) as i32) & ((mc == 3) as i32);
    let z_ext = ((zr != 0) as i32) << 1;
    let norm_b = mc + z_ext + ((is_last & ((last_pos < 63) as i32)) << 1);
    let tok_b = (z15 * 6) + if is_short != 0 { 3 + z_ext } else { norm_b };
    out[0] = (if mc != 0 { tok_b } else { 0 }) as u32;
    out[1] = (if mc != 0 { 0 } else { zc + 1 }) as u32;
}

/// Filter 4 candidate motion coordinates along one axis against `[lo, hi]`.
/// @domain coords: -256..=255, lo: -128..=127, hi: -128..=127, out_v: 0..=1
#[inline]
fn mv_axis_bounds4_core(coords: &[i32; 4], lo: i32, hi: i32, out_v: &mut [u8; 4]) {
    for k in 0..4usize {
        let v = coords[k];
        out_v[k] = if v >= lo && v <= hi { out_v[k] } else { 0u8 };
    }
}

fn fetch_halfpel_patch<const W: usize, const H: usize>(
    plane: &[u8], stride: usize, ph: usize, bx: usize, by: usize, mv_x_hp: i8, mv_y_hp: i8,
) -> [[u8; W]; H] {
    let (fx, fy) = ((mv_x_hp & 1) as usize, (mv_y_hp & 1) as usize);
    let (sx0, sy0) = (
        (bx as isize) + ((mv_x_hp >> 1) as isize),
        (by as isize) + ((mv_y_hp >> 1) as isize),
    );
    let mut out = [[128u8; W]; H];
    if fx == 0 && fy == 0 && sx0 >= 0 && sy0 >= 0
        && (sx0 as usize) + W <= stride && (sy0 as usize) + H <= ph
    {
        let (ux, uy) = (sx0 as usize, sy0 as usize);
        for r in 0..H {
            let off = (uy + r) * stride + ux;
            out[r].copy_from_slice(&plane[off..off + W]);
        }
        return out;
    }
    let (mut ys0, mut ys1, mut xs0, mut xs1) = ([0u32; 16], [0u32; 16], [0u32; 16], [0u32; 16]);
    let mut b = 0usize;
    while b + 8 <= H {
        let (mut y0, mut y1) = ([0u32; 8], [0u32; 8]);
        halfpel_clip_axis8_core(
            (sy0 as i32) + (b as i32), fy as i32, ph as i32, stride as i32, &mut y0, &mut y1,
        );
        ys0[b..b + 8].copy_from_slice(&y0);
        ys1[b..b + 8].copy_from_slice(&y1);
        b += 8;
    }
    let mut xb = 0usize;
    while xb + 8 <= W {
        let (mut x0, mut x1) = ([0u32; 8], [0u32; 8]);
        halfpel_clip_axis8_core(
            (sx0 as i32) + (xb as i32), fx as i32, stride as i32, 1, &mut x0, &mut x1,
        );
        xs0[xb..xb + 8].copy_from_slice(&x0);
        xs1[xb..xb + 8].copy_from_slice(&x1);
        xb += 8;
    }
    for r in 0..H {
        let (r0, r1) = (ys0[r] as usize, ys1[r] as usize);
        let mut c0 = 0usize;
        while c0 + 8 <= W {
            let (p0, p1) = (&xs0[c0..c0 + 8], &xs1[c0..c0 + 8]);
            let a0 = [
                plane[r0 + p0[0] as usize], plane[r0 + p0[1] as usize],
                plane[r0 + p0[2] as usize], plane[r0 + p0[3] as usize],
                plane[r0 + p0[4] as usize], plane[r0 + p0[5] as usize],
                plane[r0 + p0[6] as usize], plane[r0 + p0[7] as usize],
            ];
            let a1 = [
                plane[r0 + p1[0] as usize], plane[r0 + p1[1] as usize],
                plane[r0 + p1[2] as usize], plane[r0 + p1[3] as usize],
                plane[r0 + p1[4] as usize], plane[r0 + p1[5] as usize],
                plane[r0 + p1[6] as usize], plane[r0 + p1[7] as usize],
            ];
            let b0 = [
                plane[r1 + p0[0] as usize], plane[r1 + p0[1] as usize],
                plane[r1 + p0[2] as usize], plane[r1 + p0[3] as usize],
                plane[r1 + p0[4] as usize], plane[r1 + p0[5] as usize],
                plane[r1 + p0[6] as usize], plane[r1 + p0[7] as usize],
            ];
            let b1 = [
                plane[r1 + p1[0] as usize], plane[r1 + p1[1] as usize],
                plane[r1 + p1[2] as usize], plane[r1 + p1[3] as usize],
                plane[r1 + p1[4] as usize], plane[r1 + p1[5] as usize],
                plane[r1 + p1[6] as usize], plane[r1 + p1[7] as usize],
            ];
            let mut dst = [0u8; 8];
            halfpel_blend_row8_core(&a0, &a1, &b0, &b1, &mut dst);
            out[r][c0..c0 + 8].copy_from_slice(&dst);
            c0 += 8;
        }
    }
    out
}

fn fetch_mb_halfpel(
    ref_c: &PaddedCanvas, bx: usize, by: usize, mv: (i8, i8),
) -> ([[u8; 16]; 16], [[u8; 8]; 8], [[u8; 8]; 8]) {
    let (cbx, cby) = (bx >> 1, by >> 1);
    (
        fetch_halfpel_patch::<16, 16>(&ref_c.y, ref_c.pw, ref_c.ph, bx, by, mv.0, mv.1),
        fetch_halfpel_patch::<8, 8>(&ref_c.u, ref_c.cw, ref_c.ch, cbx, cby, mv.0 >> 1, mv.1 >> 1),
        fetch_halfpel_patch::<8, 8>(&ref_c.v, ref_c.cw, ref_c.ch, cbx, cby, mv.0 >> 1, mv.1 >> 1),
    )
}

#[inline]
fn sse16_hp(
    cur: &[u8], ref_p: &[u8], stride: usize, ph: usize, bx: usize, by: usize, mx: i8, my: i8,
) -> u64 {
    let patch = fetch_halfpel_patch::<16, 16>(ref_p, stride, ph, bx, by, mx, my);
    block_dist::<16, true>(cur, stride, bx, by, &patch)
}

/// Bit length of a signed 8-bit motion vector delta in Exp-Golomb code.
#[inline]
const fn mvd_eg_bits(delta: i8) -> u64 {
    let d = delta as i32;
    let a = (if d < 0 { -d } else { d }) as u32;
    let b4 = ((a >= 16) as u32) << 2;
    let r4 = a >> b4;
    let b2 = ((r4 >= 4) as u32) << 1;
    let r2 = r4 >> b2;
    let bitlen = b4 + b2 + ((r2 >= 2) as u32) + 1;
    if a == 0 { 1 } else { 1 + ((bitlen as u64) << 1) }
}

#[inline]
const fn mvd_pair_bits(mv: (i8, i8), pmv: (i8, i8)) -> u64 {
    if mv.0 == pmv.0 && mv.1 == pmv.1 {
        0
    } else {
        2 + mvd_eg_bits(mv.0.wrapping_sub(pmv.0)) + mvd_eg_bits(mv.1.wrapping_sub(pmv.1))
    }
}

#[inline]
const fn clip_i8(v: i32) -> i8 {
    if v < -128 { -128 } else if v > 127 { 127 } else { v as i8 }
}

#[inline]
const fn median3_i8(a: i8, b: i8, c: i8) -> i8 {
    if a <= b {
        if b <= c { b } else if a <= c { c } else { a }
    } else if a <= c {
        a
    } else if b <= c {
        c
    } else {
        b
    }
}

/// Compute causal spatial median motion predictor (`PMV`) in half-pel units.
#[inline]
#[must_use]
pub fn spatial_median_pmv(
    mv_grid: &[(i8, i8)], mb_cols: usize, mb_x: usize, mb_y: usize,
) -> (i8, i8) {
    if mb_y == 0 {
        return if mb_x == 0 { (0, 0) } else { mv_grid[mb_x - 1] };
    }
    let top = mv_grid[(mb_y - 1) * mb_cols + mb_x];
    if mb_x == 0 {
        return if mb_cols > 1 {
            let tr = mv_grid[(mb_y - 1) * mb_cols + 1];
            (median3_i8(0, top.0, tr.0), median3_i8(0, top.1, tr.1))
        } else {
            top
        };
    }
    let left = mv_grid[mb_y * mb_cols + mb_x - 1];
    let tr = if mb_x + 1 < mb_cols {
        mv_grid[(mb_y - 1) * mb_cols + mb_x + 1]
    } else {
        mv_grid[(mb_y - 1) * mb_cols + mb_x - 1]
    };
    (median3_i8(left.0, top.0, tr.0), median3_i8(left.1, top.1, tr.1))
}

fn eval_mv_batch4<F: FnMut(i8, i8) -> u64>(
    cxs: [i32; 4], cys: [i32; 4], bounds: [i32; 4], eval: &mut F, best: (i8, i8, u64),
) -> ((i8, i8, u64), bool) {
    let (mut costs, mut valid) = ([u64::MAX; 4], [1u8; 4]);
    mv_axis_bounds4_core(&cxs, bounds[0], bounds[1], &mut valid);
    mv_axis_bounds4_core(&cys, bounds[2], bounds[3], &mut valid);
    if valid[0] != 0 { costs[0] = eval(cxs[0] as i8, cys[0] as i8); }
    if valid[1] != 0 { costs[1] = eval(cxs[1] as i8, cys[1] as i8); }
    if valid[2] != 0 { costs[2] = eval(cxs[2] as i8, cys[2] as i8); }
    if valid[3] != 0 { costs[3] = eval(cxs[3] as i8, cys[3] as i8); }
    let (mut out_best, mut out_idx) = ([best.2], [4u32]);
    pick_best_mv4_core(&costs, &valid, &[best.2], &mut out_best, &mut out_idx);
    if out_idx[0] < 4 {
        let k = out_idx[0] as usize;
        ((cxs[k] as i8, cys[k] as i8, out_best[0]), true)
    } else {
        (best, false)
    }
}

fn diamond_mv_search<F: FnMut(i8, i8) -> u64>(
    start: (i8, i8), bounds: [i32; 4], max_iters: usize,
    mut eval: F, mut best: (i8, i8, u64),
) -> (i8, i8, u64) {
    let (mut cx, mut cy) = start;
    for step in [16i32, 8, 4, 2] {
        for _ in 0..max_iters {
            let (ix, iy) = (i32::from(cx), i32::from(cy));
            let cxs = [ix + step, ix - step, ix, ix];
            let cys = [iy, iy, iy + step, iy - step];
            let (mut costs, mut valid) = ([u64::MAX; 4], [1u8; 4]);
            mv_axis_bounds4_core(&cxs, bounds[0], bounds[1], &mut valid);
            mv_axis_bounds4_core(&cys, bounds[2], bounds[3], &mut valid);
            if valid[0] != 0 { costs[0] = eval(cxs[0] as i8, cys[0] as i8); }
            if valid[1] != 0 { costs[1] = eval(cxs[1] as i8, cys[1] as i8); }
            if valid[2] != 0 { costs[2] = eval(cxs[2] as i8, cys[2] as i8); }
            if valid[3] != 0 { costs[3] = eval(cxs[3] as i8, cys[3] as i8); }
            let (mut out_best, mut out_idx) = ([best.2], [4u32]);
            pick_best_mv4_core(&costs, &valid, &[best.2], &mut out_best, &mut out_idx);
            if out_idx[0] < 4 {
                let k = out_idx[0] as usize;
                best = (cxs[k] as i8, cys[k] as i8, out_best[0]);
                cx = cxs[k] as i8;
                cy = cys[k] as i8;
            } else {
                break;
            }
        }
    }
    best
}

/// Quadratic Lagrangian half-pel motion search (`[-128..=127]` half-pel) around `pmv_hp`.
#[must_use]
pub fn search_halfpel_mvd(
    cur: &[u8], ref_p: &[u8], stride: usize, mb_x: usize, mb_y: usize, pmv_hp: (i8, i8),
    lambda_q8: u64,
) -> (i8, i8, u64) {
    if stride == 0 {
        return (0, 0, u64::MAX);
    }
    let (ph, bx, by) = (ref_p.len() / stride, mb_x * 16, mb_y * 16);
    let mut eval = |mx: i8, my: i8| -> u64 {
        sse16_hp(cur, ref_p, stride, ph, bx, by, mx, my)
            + ((lambda_q8 * mvd_pair_bits((mx, my), pmv_hp)) >> 8)
    };
    let mut best = (pmv_hp.0, pmv_hp.1, eval(pmv_hp.0, pmv_hp.1));
    for cand in [(0i8, 0i8), (pmv_hp.0 & !1, pmv_hp.1 & !1)] {
        let mut costs = [u64::MAX; 4];
        let mut valid = [0u8; 4];
        if cand != (best.0, best.1) {
            costs[0] = eval(cand.0, cand.1);
            valid[0] = 1;
        }
        let (mut ob, mut oi) = ([best.2], [4u32]);
        pick_best_mv4_core(&costs, &valid, &[best.2], &mut ob, &mut oi);
        if oi[0] == 0 {
            best = (cand.0, cand.1, ob[0]);
        }
    }
    if best.2 <= 96 {
        return best;
    }
    let bounds = [
        i32::from(clip_i8(i32::from(pmv_hp.0) - 48)),
        i32::from(clip_i8(i32::from(pmv_hp.0) + 48)),
        i32::from(clip_i8(i32::from(pmv_hp.1) - 48)),
        i32::from(clip_i8(i32::from(pmv_hp.1) + 48)),
    ];
    best = diamond_mv_search((best.0 & !1, best.1 & !1), bounds, 4, &mut eval, best);
    let (bx0, by0) = (i32::from(best.0), i32::from(best.1));
    let full_bounds = [-128, 127, -128, 127];
    let (b1, _) = eval_mv_batch4(
        [bx0 - 1, bx0, bx0 + 1, bx0 - 1], [by0 - 1, by0 - 1, by0 - 1, by0],
        full_bounds, &mut eval, best,
    );
    let (b2, _) = eval_mv_batch4(
        [bx0 + 1, bx0 - 1, bx0, bx0 + 1], [by0, by0 + 1, by0 + 1, by0 + 1],
        full_bounds, &mut eval, b1,
    );
    b2
}

fn search_intpel_knockout(
    cur: &[u8], ref_p: &[u8], stride: usize, mb_x: usize, mb_y: usize, lambda_q8: u64,
) -> (i8, i8, u64) {
    let (ph, bx, by) = (ref_p.len() / stride, mb_x * 16, mb_y * 16);
    let eval = |mx: i8, my: i8| -> u64 {
        let bits = 16 + mvd_eg_bits(mx) + mvd_eg_bits(my);
        sse16_hp(cur, ref_p, stride, ph, bx, by, mx, my) + ((lambda_q8 * bits) >> 8)
    };
    let start = (0i8, 0i8, eval(0, 0));
    diamond_mv_search((0, 0), [-48, 48, -48, 48], 1, eval, start)
}

#[inline]
fn gather_zigzag_last(q: &[i16; 64]) -> ([i16; 64], usize) {
    let mut vals = [0i16; 64];
    let mut lp1 = [0u32; 1];
    for blk in 0..8usize {
        let base = blk * 8;
        let row = [
            q[ZIGZAG_8X8[base]], q[ZIGZAG_8X8[base + 1]],
            q[ZIGZAG_8X8[base + 2]], q[ZIGZAG_8X8[base + 3]],
            q[ZIGZAG_8X8[base + 4]], q[ZIGZAG_8X8[base + 5]],
            q[ZIGZAG_8X8[base + 6]], q[ZIGZAG_8X8[base + 7]],
        ];
        vals[base..base + 8].copy_from_slice(&row);
        let cur = lp1[0];
        scan_nz_row8_core(&row, base as u32, cur, &mut lp1);
    }
    (vals, lp1[0] as usize)
}

#[inline]
fn estimate_block8_bits(q: &[i16; 64]) -> u64 {
    let (vals, lp1) = gather_zigzag_last(q);
    if lp1 == 0 {
        return 0;
    }
    let last = (lp1 - 1) as u32;
    let mut mags = [0u8; 64];
    for blk in 0..8usize {
        let base = blk * 8;
        let mut row = [0i16; 8];
        row.copy_from_slice(&vals[base..base + 8]);
        let mut mrow = [0u8; 8];
        coeff_mag_bits_row8_core(&row, &mut mrow);
        mags[base..base + 8].copy_from_slice(&mrow);
    }
    let (mut total_bits, mut zrun) = (0u64, 0u32);
    for pos in 0..=last {
        let mut out_st = [0u32; 2];
        estimate_zrun1_bits_core(u32::from(mags[pos as usize]), pos, last, zrun, &mut out_st);
        total_bits += u64::from(out_st[0]);
        zrun = out_st[1];
    }
    total_bits
}

fn push_block8_tokens(q: &[i16; 64], tokens: &mut Vec<u8>, esc: &mut Vec<u8>) {
    let (vals, lp1) = gather_zigzag_last(q);
    if lp1 == 0 {
        tokens.push(TOK_EOB);
        return;
    }
    let last_pos = lp1 - 1;
    let mut zrun = 0u8;
    for pos in 0..=last_pos {
        let coeff = vals[pos];
        if coeff == 0 {
            zrun += 1;
            continue;
        }
        let z15 = (u32::from(zrun) * 2_185) >> 15;
        zrun -= (z15 * 15) as u8;
        if z15 >= 1 { tokens.push(TOK_ZRL15); }
        if z15 >= 2 { tokens.push(TOK_ZRL15); }
        if z15 >= 3 { tokens.push(TOK_ZRL15); }
        if z15 >= 4 { tokens.push(TOK_ZRL15); }
        let zz_m1 = zigzag_encode_i16(coeff) - 1;
        if pos == last_pos && zrun <= 6 && zz_m1 <= 1 {
            tokens.push(TOK_LAST_BASE + (zrun << 1) + (zz_m1 as u8));
            return;
        }
        if zz_m1 < 15 {
            tokens.push((zrun << 4) | (zz_m1 as u8));
        } else {
            tokens.push((zrun << 4) | 0x0F);
            esc.extend_from_slice(&zz_m1.to_le_bytes());
        }
        if pos == last_pos && last_pos < 63 {
            tokens.push(TOK_EOB);
        }
        zrun = 0;
    }
}

fn decode_block8_tokens(
    tokens: &[u8], tok_pos: &mut usize, esc: &[u8], esc_pos: &mut usize,
) -> Result<[i16; 64]> {
    let (mut out, mut idx) = ([0i16; 64], 0usize);
    while idx < 64 {
        let tok = *tokens.get(*tok_pos).ok_or(Error::CorruptVideoFrame)?;
        *tok_pos += 1;
        if tok == TOK_EOB {
            break;
        }
        if tok == TOK_ZRL15 {
            idx += 15;
            if idx >= 64 {
                return Err(Error::CorruptVideoFrame);
            }
            continue;
        }
        let is_last = tok >= TOK_LAST_BASE;
        idx += if is_last {
            ((tok - TOK_LAST_BASE) >> 1) as usize
        } else {
            (tok >> 4) as usize
        };
        if idx >= 64 {
            return Err(Error::CorruptVideoFrame);
        }
        let zz_m1 = if is_last {
            u16::from((tok - TOK_LAST_BASE) & 1)
        } else if (tok & 0x0F) < 15 {
            u16::from(tok & 0x0F)
        } else {
            let p = esc.get(*esc_pos..*esc_pos + 2).ok_or(Error::CorruptVideoFrame)?;
            *esc_pos += 2;
            u16::from_le_bytes([p[0], p[1]])
        };
        out[ZIGZAG_8X8[idx]] = zigzag_decode_u16(zz_m1 + 1);
        if is_last {
            break;
        }
        idx += 1;
    }
    Ok(out)
}

#[repr(C, align(64))]
struct CodedBlock8 {
    coded: bool,
    q: [i16; 64],
    rec: [[u8; 8]; 8],
    sse: u64,
    bits: u64,
}

fn eval_block8_rdo(
    src: &[u8], stride: usize, bx: usize, by: usize, pred: &[[u8; 8]; 8],
    qt: &CompactQuantTable, is_intra: bool, lambda_q8: u64,
) -> CodedBlock8 {
    let sse_zero = block_dist::<8, true>(src, stride, bx, by, pred);
    let mut res = [0i16; 64];
    for r in 0..8usize {
        let row = (by + r) * stride + bx;
        let mut srow = [0u8; 8];
        srow.copy_from_slice(&src[row..row + 8]);
        let mut rrow = [0i16; 8];
        sub_row8_res_core(&srow, &pred[r], &mut rrow);
        res[r * 8..r * 8 + 8].copy_from_slice(&rrow);
    }
    let q = quantize_8x8_perceptual(&forward_dct_8x8(&res), qt, is_intra);
    let bits = estimate_block8_bits(&q);
    if bits == 0 {
        return CodedBlock8 { coded: false, q, rec: *pred, sse: sse_zero, bits: 0 };
    }
    let inv = dequant_idct_8x8(&q, &qt.steps);
    let mut rec = [[0u8; 8]; 8];
    for r in 0..8usize {
        let mut irow = [0i16; 8];
        irow.copy_from_slice(&inv[r * 8..r * 8 + 8]);
        add_clip_row8_core(&pred[r], &irow, &mut rec[r]);
    }
    let sse_coded = block_dist::<8, true>(src, stride, bx, by, &rec);
    if sse_coded + ((lambda_q8 * bits) >> 8) < sse_zero {
        CodedBlock8 { coded: true, q, rec, sse: sse_coded, bits }
    } else {
        CodedBlock8 { coded: false, q: [0; 64], rec: *pred, sse: sse_zero, bits: 0 }
    }
}

#[repr(C, align(64))]
struct CompactMbEval {
    mode: u8,
    mv: (i8, i8),
    cbp6: u8,
    q_blocks: [[i16; 64]; 6],
    rec_y: [[u8; 16]; 16],
    rec_u: [[u8; 8]; 8],
    rec_v: [[u8; 8]; 8],
    cost: u64,
}

fn eval_mb_skip(
    src: &PaddedCanvas, bx: usize, by: usize,
    preds: ([[u8; 16]; 16], [[u8; 8]; 8], [[u8; 8]; 8]),
    mode: u8, mv: (i8, i8), bits: u64, lambda_q8: u64,
) -> (CompactMbEval, u64) {
    let (cbx, cby) = (bx >> 1, by >> 1);
    let sse = block_dist::<16, true>(&src.y, src.pw, bx, by, &preds.0)
        + block_dist::<8, true>(&src.u, src.cw, cbx, cby, &preds.1)
        + block_dist::<8, true>(&src.v, src.cw, cbx, cby, &preds.2);
    let ev = CompactMbEval {
        mode, mv, cbp6: 0, q_blocks: [[0; 64]; 6],
        rec_y: preds.0, rec_u: preds.1, rec_v: preds.2,
        cost: sse + ((lambda_q8 * bits) >> 8),
    };
    (ev, sse)
}

fn eval_mb_residual(
    src: &PaddedCanvas, bx: usize, by: usize,
    pred_y: &[[u8; 16]; 16], pred_u: &[[u8; 8]; 8], pred_v: &[[u8; 8]; 8],
    qt_y: &CompactQuantTable, qt_uv: &CompactQuantTable,
    is_intra: bool, lambda_q8: u64, mode: u8, mv: (i8, i8), overhead_bits: u64,
) -> CompactMbEval {
    let (mut cbp6, mut q_blocks, mut rec_y) = (0u8, [[0i16; 64]; 6], [[0u8; 16]; 16]);
    let (mut total_sse, mut total_bits) = (0u64, overhead_bits);
    let mut record = |bi: usize, cb: &CodedBlock8| {
        if cb.coded {
            cbp6 |= 1u8 << bi;
            q_blocks[bi] = cb.q;
        }
        total_sse += cb.sse;
        total_bits += cb.bits;
    };
    for qi in 0..4usize {
        let (qx, qy) = (qi & 1, qi >> 1);
        let pq = extract_quad8(pred_y, qx, qy);
        let (ox, oy) = (bx + qx * 8, by + qy * 8);
        let cb = eval_block8_rdo(&src.y, src.pw, ox, oy, &pq, qt_y, is_intra, lambda_q8);
        record(qi, &cb);
        blit_quad8(&mut rec_y, qx, qy, &cb.rec);
    }
    let (cbx, cby) = (bx >> 1, by >> 1);
    let cb_u = eval_block8_rdo(&src.u, src.cw, cbx, cby, pred_u, qt_uv, is_intra, lambda_q8);
    record(4, &cb_u);
    let cb_v = eval_block8_rdo(&src.v, src.cw, cbx, cby, pred_v, qt_uv, is_intra, lambda_q8);
    record(5, &cb_v);
    CompactMbEval {
        mode, mv, cbp6, q_blocks, rec_y, rec_u: cb_u.rec, rec_v: cb_v.rec,
        cost: total_sse + ((lambda_q8 * total_bits) >> 8),
    }
}

fn apply_compact_deblock(rec: &mut PaddedCanvas, width: usize, height: usize, q_px: u8) {
    let q = i32::from(q_px);
    let (a, b, tc) = (
        (((q * 3) >> 1) + 4).min(56),
        ((q >> 1) + 3).min(24),
        ((q >> 2) + 1).min(12),
    );
    apply_8x8_edge_filter(&mut rec.y, rec.pw, width, height, |p1, p0, q0, q1| {
        avc_deblock_delta(p1, p0, q0, q1, a, b, tc)
    });
    let (ca, cb, ctc) = ((a * 3) >> 2, (b * 3) >> 2, ((tc * 3) >> 2).max(1));
    apply_8x8_edge_filter(&mut rec.u, rec.cw, width / 2, height / 2, |p1, p0, q0, q1| {
        avc_deblock_delta(p1, p0, q0, q1, ca, cb, ctc)
    });
    apply_8x8_edge_filter(&mut rec.v, rec.cw, width / 2, height / 2, |p1, p0, q0, q1| {
        avc_deblock_delta(p1, p0, q0, q1, ca, cb, ctc)
    });
}

fn encode_best_modes(modes: &[u8], prior: Option<&RansModel>) -> Result<Vec<u8>> {
    let mut best = encode_with_optional_prior(modes, prior)?;
    if modes.len() >= 128 {
        if let Ok(ord1) = encode_order1_8way(modes, ContextMap::Low15) {
            if ord1.len() < best.len() {
                best = ord1;
            }
        }
    }
    Ok(best)
}

#[inline]
fn consider_compact(best: &mut Option<CompactMbEval>, cand: CompactMbEval) {
    if best.as_ref().map_or(true, |b| cand.cost < b.cost) {
        *best = Some(cand);
    }
}

#[inline]
fn compact_tables(qstep_u8: u8) -> (CompactQuantTable, CompactQuantTable) {
    let qy = i32::from(qstep_u8);
    (build_quant_table(qy), build_quant_table(((qy * 3) >> 1).max(1)))
}

fn eval_compact_inter_mb(
    src: &PaddedCanvas, ref_c: &PaddedCanvas, mbx: usize, mby: usize, pmv_hp: (i8, i8),
    qt_y: &CompactQuantTable, qt_uv: &CompactQuantTable, lambda_q8: u64,
    knockout_no_halfpel_pmv: bool,
) -> CompactMbEval {
    let (bx, by) = (mbx * 16, mby * 16);
    if knockout_no_halfpel_pmv {
        let (mx, my, _) = search_intpel_knockout(&src.y, &ref_c.y, src.pw, mbx, mby, lambda_q8);
        let preds_m = fetch_mb_halfpel(ref_c, bx, by, (mx, my));
        return eval_mb_residual(
            src, bx, by, &preds_m.0, &preds_m.1, &preds_m.2,
            qt_y, qt_uv, false, lambda_q8, COMPACT_MVD_RES, (mx, my), 24,
        );
    }
    let preds_p = fetch_mb_halfpel(ref_c, bx, by, pmv_hp);
    let (skip_ev, skip_sse) =
        eval_mb_skip(src, bx, by, preds_p, COMPACT_PMV_SKIP, pmv_hp, 1, lambda_q8);
    let mut best = Some(skip_ev);
    if skip_sse <= (lambda_q8 >> 8) * 3 {
        return best.unwrap();
    }
    let cand = eval_mb_residual(
        src, bx, by, &preds_p.0, &preds_p.1, &preds_p.2,
        qt_y, qt_uv, false, lambda_q8, COMPACT_PMV_RES, pmv_hp, 8,
    );
    if cand.cbp6 != 0 {
        consider_compact(&mut best, cand);
    }
    let (mx, my, _) = search_halfpel_mvd(&src.y, &ref_c.y, src.pw, mbx, mby, pmv_hp, lambda_q8);
    if (mx, my) != pmv_hp {
        let preds_m = fetch_mb_halfpel(ref_c, bx, by, (mx, my));
        let mv_bits = 4 + mvd_pair_bits((mx, my), pmv_hp);
        let (mskip, _) =
            eval_mb_skip(src, bx, by, preds_m, COMPACT_MVD_SKIP, (mx, my), mv_bits, lambda_q8);
        consider_compact(&mut best, mskip);
        let mres = eval_mb_residual(
            src, bx, by, &preds_m.0, &preds_m.1, &preds_m.2, qt_y, qt_uv,
            false, lambda_q8, COMPACT_MVD_RES, (mx, my), mv_bits + 5,
        );
        if mres.cbp6 != 0 {
            consider_compact(&mut best, mres);
        }
    }
    best.unwrap()
}

fn eval_compact_intra_mb(
    src: &PaddedCanvas, rec: &PaddedCanvas, bx: usize, by: usize,
    qt_y: &CompactQuantTable, qt_uv: &CompactQuantTable, lambda_q8: u64, force_intra: bool,
    best: &mut Option<CompactMbEval>,
) {
    let (cbx, cby) = (bx >> 1, by >> 1);
    let mut sads = [u32::MAX; 4];
    for sub in 0..4usize {
        let pred = predict_intra_block::<16>(CodecProfile::Av1, sub as u8, &rec.y, src.pw, bx, by);
        sads[sub] = block_dist::<16, false>(&src.y, src.pw, bx, by, &pred) as u32;
    }
    let mut top2 = [0u32; 2];
    select_top2_sad4_core(&sads, &mut top2);
    let count = if force_intra { 2usize } else { 1usize };
    let overhead = if force_intra { 6u64 } else { 11u64 };
    for idx in 0..count {
        let sub = top2[idx] as u8;
        let py = predict_intra_block::<16>(CodecProfile::Av1, sub, &rec.y, rec.pw, bx, by);
        let pu = predict_intra_block::<8>(CodecProfile::Av1, sub, &rec.u, rec.cw, cbx, cby);
        let pv = predict_intra_block::<8>(CodecProfile::Av1, sub, &rec.v, rec.cw, cbx, cby);
        consider_compact(
            best,
            eval_mb_residual(
                src, bx, by, &py, &pu, &pv, qt_y, qt_uv, true, lambda_q8,
                COMPACT_INTRA_BASE + sub, (0, 0), overhead,
            ),
        );
    }
}

fn emit_compact_mb_blocks(
    cbp_flags: &[u8; 6], q_blocks: &[[i16; 64]; 6], tokens: &mut Vec<u8>, esc: &mut Vec<u8>,
) {
    if cbp_flags[0] != 0 { push_block8_tokens(&q_blocks[0], tokens, esc); }
    if cbp_flags[1] != 0 { push_block8_tokens(&q_blocks[1], tokens, esc); }
    if cbp_flags[2] != 0 { push_block8_tokens(&q_blocks[2], tokens, esc); }
    if cbp_flags[3] != 0 { push_block8_tokens(&q_blocks[3], tokens, esc); }
    if cbp_flags[4] != 0 { push_block8_tokens(&q_blocks[4], tokens, esc); }
    if cbp_flags[5] != 0 { push_block8_tokens(&q_blocks[5], tokens, esc); }
}

fn encode_compact_mb(
    src: &PaddedCanvas, ref_canvas: Option<&PaddedCanvas>, rec: &mut PaddedCanvas,
    mv_grid: &mut [(i8, i8)], mb_cols: usize, mbx: usize, mby: usize, kind: FrameKind,
    cfg: VideoConfig, qt_y: &CompactQuantTable, qt_uv: &CompactQuantTable, lambda_q8: u64,
    knockout_no_halfpel_pmv: bool, modes: &mut Vec<u8>, side: &mut Vec<u8>,
) -> (u8, [[i16; 64]; 6]) {
    let (bx, by, cbx, cby) = (mbx * 16, mby * 16, mbx * 8, mby * 8);
    let force_intra = kind == FrameKind::Key
        || cfg.intra_refresh_col.is_some_and(|col| usize::from(col) == mbx);
    let pmv_hp = if !force_intra && !knockout_no_halfpel_pmv {
        spatial_median_pmv(mv_grid, mb_cols, mbx, mby)
    } else {
        (0, 0)
    };
    let mut best: Option<CompactMbEval> = if !force_intra {
        ref_canvas.map(|rc| {
            eval_compact_inter_mb(
                src, rc, mbx, mby, pmv_hp, qt_y, qt_uv, lambda_q8, knockout_no_halfpel_pmv,
            )
        })
    } else {
        None
    };
    if force_intra || best.as_ref().map_or(true, |b| b.cost > (lambda_q8 >> 8) * 14) {
        eval_compact_intra_mb(src, rec, bx, by, qt_y, qt_uv, lambda_q8, force_intra, &mut best);
    }
    let w = best.unwrap_or(CompactMbEval {
        mode: COMPACT_INTRA_BASE, mv: (0, 0), cbp6: 0, q_blocks: [[0; 64]; 6],
        rec_y: [[128; 16]; 16], rec_u: [[128; 8]; 8], rec_v: [[128; 8]; 8], cost: 0,
    });
    write_patch::<16>(&mut rec.y, rec.pw, bx, by, &w.rec_y);
    write_patch::<8>(&mut rec.u, rec.cw, cbx, cby, &w.rec_u);
    write_patch::<8>(&mut rec.v, rec.cw, cbx, cby, &w.rec_v);
    mv_grid[mby * mb_cols + mbx] = if w.mode >= COMPACT_PMV_SKIP { w.mv } else { (0, 0) };
    modes.push(w.mode);
    if matches!(w.mode, COMPACT_MVD_SKIP | COMPACT_MVD_RES) {
        side.push((w.mv.0.wrapping_sub(pmv_hp.0) as u8).wrapping_add(128));
        side.push((w.mv.1.wrapping_sub(pmv_hp.1) as u8).wrapping_add(128));
    }
    if matches!(w.mode, 0..=3 | COMPACT_PMV_RES | COMPACT_MVD_RES) {
        side.push(w.cbp6);
    }
    (w.cbp6, w.q_blocks)
}

pub(crate) fn encode_compact_frame_internal(
    frame: &Yuv420Frame, reference: Option<&Yuv420Frame>, kind: FrameKind,
    cfg: VideoConfig, priors: Option<FramePriors<'_>>, knockout_no_halfpel_pmv: bool,
) -> Result<(Vec<u8>, Yuv420Frame, FrameSymbolObs)> {
    let ref_crc = validate_encode_inputs(frame, reference, kind)?;
    let qstep_u8 = cfg.qstep.max(1);
    let ((qt_y, qt_uv), lambda_q8) = (compact_tables(qstep_u8), quadratic_lambda_q8(qstep_u8));
    let src = PaddedCanvas::from_frame(frame);
    let ref_canvas =
        (kind == FrameKind::Inter).then(|| reference.map(PaddedCanvas::from_frame)).flatten();
    let mut rec = PaddedCanvas::new_blank(frame.width, frame.height);
    let (mb_cols, mb_rows) = (src.pw / 16, src.ph / 16);
    let num_mbs = mb_rows * mb_cols;
    let (mut mv_grid, mut modes, mut side, mut tokens, mut esc) = (
        vec![(0i8, 0i8); num_mbs], Vec::with_capacity(num_mbs),
        Vec::with_capacity(num_mbs * 2), Vec::with_capacity(num_mbs * 4), Vec::new(),
    );

    for mby in 0..mb_rows {
        for mbx in 0..mb_cols {
            let (cbp6, q_blocks) = encode_compact_mb(
                &src, ref_canvas.as_ref(), &mut rec, &mut mv_grid, mb_cols, mbx, mby, kind, cfg,
                &qt_y, &qt_uv, lambda_q8, knockout_no_halfpel_pmv, &mut modes, &mut side,
            );
            let mut cbp_flags = [0u8; 6];
            unpack_cbp6_core(u32::from(cbp6), &mut cbp_flags);
            emit_compact_mb_blocks(&cbp_flags, &q_blocks, &mut tokens, &mut esc);
        }
    }

    if cfg.loop_filter {
        apply_compact_deblock(&mut rec, frame.width, frame.height, qstep_u8);
    }
    let rec_frame = rec.to_frame(frame.width, frame.height);
    let mode_enc = encode_best_modes(&modes, priors.map(|p| p.mode))?;
    let (side_enc, use_lz_side) = encode_side_stream(&side, priors.map(|p| p.side), true)?;
    let tok_enc = if tokens.is_empty() {
        Vec::new()
    } else {
        encode_with_optional_prior(&tokens, priors.map(|p| p.res.level_lo))?
    };
    let mut body = Vec::with_capacity(
        mode_enc.len() + side_enc.len() + tok_enc.len() + esc.len() + 24,
    );
    write_substream(&mut body, &mode_enc)?;
    write_substream(&mut body, &side_enc)?;
    write_substream(&mut body, &tok_enc)?;
    write_substream(&mut body, &esc)?;

    let profile_kind = ((CodecProfile::Compact as u8) & 0x07) | ((kind as u8) << 4);
    let mut flags = VF_COMPACT_V2
        | (u8::from(knockout_no_halfpel_pmv) * VF_KNOCKOUT_RAW_MV)
        | (u8::from(cfg.loop_filter) * VF_LOOP_FILTER)
        | (u8::from(use_lz_side) * VF_LZ_SIDE);
    let refresh_col_u8 = match cfg.intra_refresh_col {
        Some(col) if col <= 255 => {
            flags |= VF_INTRA_REFRESH;
            col as u8
        }
        _ => 0,
    };
    let wire = finish_bvf1_frame(
        profile_kind, flags, qstep_u8, refresh_col_u8, ref_crc, &rec_frame, body,
    )?;
    let obs = FrameSymbolObs {
        modes, side, res4: ResidualStreamObs::default(),
        res8: ResidualStreamObs { cbp: Vec::new(), runs: Vec::new(), levels_lo: tokens },
    };
    Ok((wire, rec_frame, obs))
}

/// Public entry point for the counterfactual knockout benchmark (`disable_halfpel_and_pmv = true`).
pub fn encode_compact_frame_knockout(
    frame: &Yuv420Frame, reference: Option<&Yuv420Frame>, kind: FrameKind,
    cfg: VideoConfig, disable_halfpel_and_pmv: bool,
) -> Result<(Vec<u8>, Yuv420Frame)> {
    let (wire, rec, _) =
        encode_compact_frame_internal(frame, reference, kind, cfg, None, disable_halfpel_and_pmv)?;
    Ok((wire, rec))
}

fn recon_block8(
    dst: &mut [u8], stride: usize, ox: usize, oy: usize, pred: &[[u8; 8]; 8], coded: bool,
    steps: &[[i32; 8]; 8], tokens: &[u8], tok_pos: &mut usize, esc: &[u8], esc_pos: &mut usize,
) -> Result<()> {
    if !coded {
        write_patch::<8>(dst, stride, ox, oy, pred);
        return Ok(());
    }
    let q = decode_block8_tokens(tokens, tok_pos, esc, esc_pos)?;
    let inv = dequant_idct_8x8(&q, steps);
    for r in 0..8usize {
        let mut irow = [0i16; 8];
        irow.copy_from_slice(&inv[r * 8..r * 8 + 8]);
        let mut out8 = [0u8; 8];
        add_clip_row8_core(&pred[r], &irow, &mut out8);
        let off = (oy + r) * stride + ox;
        dst[off..off + 8].copy_from_slice(&out8);
    }
    Ok(())
}

fn recon_compact_mb_blocks(
    rec: &mut PaddedCanvas, bx: usize, by: usize,
    pred_y: &[[u8; 16]; 16], pred_u: &[[u8; 8]; 8], pred_v: &[[u8; 8]; 8],
    cbp_flags: &[u8; 6], steps_y: &[[i32; 8]; 8], steps_uv: &[[i32; 8]; 8],
    tokens: &[u8], tok_pos: &mut usize, esc_s: &[u8], esc_pos: &mut usize,
) -> Result<()> {
    let (cbx, cby) = (bx >> 1, by >> 1);
    for qi in 0..4usize {
        let (qx, qy) = (qi & 1, qi >> 1);
        let pq = extract_quad8(pred_y, qx, qy);
        recon_block8(
            &mut rec.y, rec.pw, bx + qx * 8, by + qy * 8, &pq, cbp_flags[qi] != 0,
            steps_y, tokens, tok_pos, esc_s, esc_pos,
        )?;
    }
    recon_block8(
        &mut rec.u, rec.cw, cbx, cby, pred_u, cbp_flags[4] != 0,
        steps_uv, tokens, tok_pos, esc_s, esc_pos,
    )?;
    recon_block8(
        &mut rec.v, rec.cw, cbx, cby, pred_v, cbp_flags[5] != 0,
        steps_uv, tokens, tok_pos, esc_s, esc_pos,
    )
}

fn next_cbp(side: &[u8], pos: &mut usize) -> Result<u8> {
    let c = *side.get(*pos).ok_or(Error::CorruptVideoFrame)?;
    *pos += 1;
    if c > 63 {
        return Err(Error::CorruptVideoFrame);
    }
    Ok(c)
}

fn decode_compact_mb(
    mode: u8, flags: u8, kind: FrameKind, refresh_col_u8: u8,
    ref_canvas: Option<&PaddedCanvas>, rec: &mut PaddedCanvas, mv_grid: &mut [(i8, i8)],
    mb_cols: usize, mbx: usize, mby: usize, side: &[u8], side_pos: &mut usize,
) -> Result<([[u8; 16]; 16], [[u8; 8]; 8], [[u8; 8]; 8], u8)> {
    if (flags & VF_INTRA_REFRESH) != 0 && kind == FrameKind::Inter
        && mbx == usize::from(refresh_col_u8) && mode >= COMPACT_PMV_SKIP
    {
        return Err(Error::CorruptVideoFrame);
    }
    let (bx, by, cbx, cby) = (mbx * 16, mby * 16, mbx * 8, mby * 8);
    let (pred_y, pred_u, pred_v, cbp6, mv_out) = match mode {
        0..=3 => {
            let sub = mode - COMPACT_INTRA_BASE;
            (
                predict_intra_block::<16>(CodecProfile::Av1, sub, &rec.y, rec.pw, bx, by),
                predict_intra_block::<8>(CodecProfile::Av1, sub, &rec.u, rec.cw, cbx, cby),
                predict_intra_block::<8>(CodecProfile::Av1, sub, &rec.v, rec.cw, cbx, cby),
                next_cbp(side, side_pos)?,
                (0i8, 0i8),
            )
        }
        COMPACT_PMV_SKIP | COMPACT_MVD_SKIP | COMPACT_PMV_RES | COMPACT_MVD_RES => {
            if kind != FrameKind::Inter {
                return Err(Error::CorruptVideoFrame);
            }
            let ref_c = ref_canvas.ok_or(Error::ReferenceMismatch)?;
            let pmv = if (flags & VF_KNOCKOUT_RAW_MV) != 0 {
                (0, 0)
            } else {
                spatial_median_pmv(mv_grid, mb_cols, mbx, mby)
            };
            let mv = if matches!(mode, COMPACT_MVD_SKIP | COMPACT_MVD_RES) {
                let b0 = *side.get(*side_pos).ok_or(Error::CorruptVideoFrame)?;
                let b1 = *side.get(*side_pos + 1).ok_or(Error::CorruptVideoFrame)?;
                *side_pos += 2;
                (
                    pmv.0.wrapping_add(b0.wrapping_sub(128) as i8),
                    pmv.1.wrapping_add(b1.wrapping_sub(128) as i8),
                )
            } else {
                pmv
            };
            let cbp = if matches!(mode, COMPACT_PMV_RES | COMPACT_MVD_RES) {
                next_cbp(side, side_pos)?
            } else {
                0
            };
            let (py, pu, pv) = fetch_mb_halfpel(ref_c, bx, by, mv);
            (py, pu, pv, cbp, mv)
        }
        _ => return Err(Error::CorruptVideoFrame),
    };
    if let Some(slot) = mv_grid.get_mut(mby * mb_cols + mbx) {
        *slot = mv_out;
    }
    Ok((pred_y, pred_u, pred_v, cbp6))
}

pub(crate) fn decode_compact_frame_internal(
    meta: [u8; 12], orig_len_u32: u32, expected_hdr_crc: u32, body: &[u8],
    reference: Option<&Yuv420Frame>, max_bytes: usize, resilient_heal: bool,
    priors: Option<FramePriors<'_>>,
) -> Result<(Yuv420Frame, FrameSymbolObs)> {
    let (profile_kind, flags, qstep_u8, refresh_col_u8) = (meta[0], meta[1], meta[2], meta[3]);
    let width = usize::from(u16::from_le_bytes([meta[4], meta[5]]));
    let height = usize::from(u16::from_le_bytes([meta[6], meta[7]]));
    let expected_ref_crc = u32::from_le_bytes([meta[8], meta[9], meta[10], meta[11]]);
    if qstep_u8 == 0 {
        return Err(Error::CorruptVideoFrame);
    }
    let kind = match profile_kind >> 4 {
        0 => FrameKind::Key,
        1 => FrameKind::Inter,
        _ => return Err(Error::UnsupportedFormat),
    };
    let (y_len, uv_len) = validate_yuv420_dims(width, height, max_bytes)?;
    if (orig_len_u32 as usize) != y_len + uv_len * 2 {
        return Err(Error::CorruptVideoFrame);
    }
    if framed_header_crc(&MAGIC_VIDEO_FRAME, &meta, orig_len_u32, body) != expected_hdr_crc {
        return Err(Error::ChecksumMismatch);
    }
    let (ref_canvas, reference_mismatched) = resolve_decode_reference(
        kind, reference, width, height, expected_ref_crc, max_bytes, resilient_heal,
    )?;

    let mut br = Reader::new(body);
    let (mode_s, side_s, tok_s, esc_s) = (
        br.read_substream()?, br.read_substream()?, br.read_substream()?, br.read_substream()?,
    );
    let expected_rec_crc = br.read_u32_le()?;
    br.finish()?;
    if (esc_s.len() & 1) != 0 {
        return Err(Error::CorruptVideoFrame);
    }

    let mut rec = PaddedCanvas::new_blank(width, height);
    let (mb_cols, mb_rows) = (rec.pw / 16, rec.ph / 16);
    let num_mbs = mb_rows.checked_mul(mb_cols).ok_or(Error::OutputTooLarge)?;
    let (mut modes, mut side, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
    decode_with_optional_prior(mode_s, num_mbs, priors.map(|p| p.mode), &mut modes)?;
    if modes.len() != num_mbs {
        return Err(Error::CorruptVideoFrame);
    }
    let max_side = num_mbs.checked_mul(4).ok_or(Error::OutputTooLarge)?;
    if !side_s.is_empty() {
        if (flags & VF_LZ_SIDE) != 0 {
            side = decompress_lz_split_with_limit(side_s, max_side)?;
        } else {
            decode_with_optional_prior(side_s, max_side, priors.map(|p| p.side), &mut side)?;
        }
    }
    if !tok_s.is_empty() {
        let max_tok = num_mbs.checked_mul(6 * 65).ok_or(Error::OutputTooLarge)?;
        decode_with_optional_prior(tok_s, max_tok, priors.map(|p| p.res.level_lo), &mut tokens)?;
    }

    let (qt_y, qt_uv) = compact_tables(qstep_u8);
    let (mut mv_grid, mut side_pos, mut tok_pos, mut esc_pos) =
        (vec![(0i8, 0i8); num_mbs], 0usize, 0usize, 0usize);

    for mby in 0..mb_rows {
        for mbx in 0..mb_cols {
            let mode = modes[mby * mb_cols + mbx];
            let (pred_y, pred_u, pred_v, cbp6) = decode_compact_mb(
                mode, flags, kind, refresh_col_u8, ref_canvas.as_ref(), &mut rec, &mut mv_grid,
                mb_cols, mbx, mby, &side, &mut side_pos,
            )?;
            let mut cbp_flags = [0u8; 6];
            unpack_cbp6_core(u32::from(cbp6), &mut cbp_flags);
            recon_compact_mb_blocks(
                &mut rec, mbx * 16, mby * 16, &pred_y, &pred_u, &pred_v, &cbp_flags,
                &qt_y.steps, &qt_uv.steps, &tokens, &mut tok_pos, esc_s, &mut esc_pos,
            )?;
        }
    }

    if side_pos != side.len() || tok_pos != tokens.len() || esc_pos != esc_s.len() {
        return Err(Error::CorruptVideoFrame);
    }
    if (flags & VF_LOOP_FILTER) != 0 {
        apply_compact_deblock(&mut rec, width, height, qstep_u8);
    }
    let rec_frame = rec.to_frame(width, height);
    if !reference_mismatched && rec_frame.digest_crc32() != expected_rec_crc {
        return Err(Error::ChecksumMismatch);
    }
    let obs = FrameSymbolObs {
        modes, side, res4: ResidualStreamObs::default(),
        res8: ResidualStreamObs { cbp: Vec::new(), runs: Vec::new(), levels_lo: tokens },
    };
    Ok((rec_frame, obs))
}

/// Verify counterfactual knockout byte-reduction law (`p_opt_bytes * 3 < p_ko_bytes`).
#[inline]
#[must_use]
pub const fn verify_pmv_knockout(p_opt_bytes: usize, p_ko_bytes: usize) -> bool {
    let lim = usize::MAX / 3;
    p_opt_bytes <= lim && p_opt_bytes * 3 < p_ko_bytes
}

/// Decode only the macroblock mode histogram `[intra0..3, pmv_skip, mvd_skip, pmv_res, mvd_res]`.
pub fn compact_frame_mode_histogram(
    packet: &[u8], mode_prior: Option<&RansModel>,
) -> Result<[usize; 8]> {
    let mut r = Reader::new(packet);
    expect_magic(&mut r, &MAGIC_VIDEO_FRAME)?;
    let meta = r.read_bytes(12)?;
    let width = usize::from(u16::from_le_bytes([meta[4], meta[5]]));
    let height = usize::from(u16::from_le_bytes([meta[6], meta[7]]));
    let (orig_len, hdr_crc) = (r.read_u32_le()?, r.read_u32_le()?);
    if orig_len == 0 && hdr_crc == 0 && packet.len() < 24 {
        return Err(Error::TruncatedStream);
    }
    let body = r.read_bytes(packet.len().saturating_sub(24))?;
    r.finish()?;
    let mode_s = Reader::new(body).read_substream()?;
    let num_mbs = width.div_ceil(16) * height.div_ceil(16);
    let mut modes = Vec::with_capacity(num_mbs);
    decode_with_optional_prior(mode_s, num_mbs, mode_prior, &mut modes)?;
    let mut hist = [0usize; 8];
    let mut pos = 0usize;
    while pos + 8 <= modes.len() {
        let mut blk = [0u8; 8];
        blk.copy_from_slice(&modes[pos..pos + 8]);
        let mut cnt = [0u32; 1];
        for t in 0..8usize {
            count_mode_eq8_core(&blk, t as u8, &mut cnt);
            hist[t] += cnt[0] as usize;
        }
        pos += 8;
    }
    while pos < modes.len() {
        let m = usize::from(modes[pos]);
        if m < 8 {
            hist[m] += 1;
        }
        pos += 1;
    }
    Ok(hist)
}

/// Measure signed DC reconstruction residual (`recon_31 - v_dc`) after `1` I-frame + `31` P-frames.
#[must_use]
pub fn check_dc_drift_31p(v_dc: u8, q_inter: u8) -> i16 {
    let q_p = q_inter.max(1);
    let qt_i = build_quant_table(i32::from((q_p / 2).max(1)));
    let qt_p = build_quant_table(i32::from(q_p));
    let mut rec = [[128u8; 8]; 8];
    for step_idx in 0..=31usize {
        let mut res = [0i16; 64];
        for r in 0..8usize {
            let mut rrow = [0i16; 8];
            sub_dc_row8_core(i32::from(v_dc), &rec[r], &mut rrow);
            res[r * 8..r * 8 + 8].copy_from_slice(&rrow);
        }
        let (is_intra, qt) = (step_idx == 0, if step_idx == 0 { &qt_i } else { &qt_p });
        let q = quantize_8x8_perceptual(&forward_dct_8x8(&res), qt, is_intra);
        let inv = dequant_idct_8x8(&q, &qt.steps);
        for r in 0..8usize {
            let mut irow = [0i16; 8];
            irow.copy_from_slice(&inv[r * 8..r * 8 + 8]);
            let mut dst = [0u8; 8];
            add_clip_row8_core(&rec[r], &irow, &mut dst);
            rec[r] = dst;
        }
    }
    i16::from(rec[0][0]) - i16::from(v_dc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode_video_frame, encode_video_frame};

    #[test]
    fn compact_zero_dc_drift_31p_all_q_and_luma() {
        let (mut max_abs, mut sum_signed, mut count) = (0i16, 0i64, 0i64);
        for q_inter in [1u8, 8, 16, 24, 32, 48, 64, 96, 128, 200, 255] {
            let bound = i16::from(q_inter.div_ceil(2));
            for v_dc in (0u8..=255).step_by(5) {
                let err = check_dc_drift_31p(v_dc, q_inter);
                max_abs = max_abs.max(err.abs());
                sum_signed += i64::from(err);
                count += 1;
                assert!(err.abs() <= bound, "v_dc={v_dc}, q={q_inter}, err={err}, bound={bound}");
            }
        }
        assert!(count > 0 && max_abs <= 22 && sum_signed.unsigned_abs() < (count as u64));
    }

    #[test]
    fn compact_roundtrip_normal_and_knockout() {
        let f0 = Yuv420Frame::synth_natural_motion(128, 96, 0).expect("f0");
        let f1 = Yuv420Frame::synth_natural_motion(128, 96, 1).expect("f1");
        let cfg_k = VideoConfig {
            profile: CodecProfile::Compact, qstep: 24, lambda_q8: 1024,
            search_range: 16, loop_filter: true, intra_refresh_col: None,
        };
        let cfg_p = VideoConfig { qstep: 48, ..cfg_k };
        let (pkt0, rec0) = encode_video_frame(&f0, None, FrameKind::Key, cfg_k).expect("enc k");
        let dec0 = decode_video_frame(&pkt0, None).expect("dec k");
        assert_eq!(rec0, dec0);
        let (pkt1, rec1) =
            encode_compact_frame_knockout(&f1, Some(&rec0), FrameKind::Inter, cfg_p, false)
                .expect("opt");
        assert_eq!(rec1, decode_video_frame(&pkt1, Some(&dec0)).expect("dec opt"));
        let (pkt_ko, rec_ko) =
            encode_compact_frame_knockout(&f1, Some(&rec0), FrameKind::Inter, cfg_p, true)
                .expect("ko");
        assert_eq!(rec_ko, decode_video_frame(&pkt_ko, Some(&dec0)).expect("dec ko"));
        assert_ne!(pkt1.len(), pkt_ko.len());
    }
}
