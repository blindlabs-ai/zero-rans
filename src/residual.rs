//! H.264/HEVC/VP9/AV1 4x4 and 8x8 video transform residual entropy coder (`BRV4` / `BRV8`).

use alloc::vec;
use alloc::vec::Vec;

use crate::rans8::{
    decode_with_limit_into, decode_with_model_and_limit_into, encode_8way_with_model,
    encode_8way_with_scale, encode_order1_8way, ContextMap, RansModel, ScaleBits,
};
use crate::wire::{expect_magic, write_substream, Error, Reader, Result, DEFAULT_MAX_DECODE_BYTES};

/// Framed 4x4 residual stream magic (`BRV4`).
pub const MAGIC_RESIDUAL_4X4: [u8; 4] = *b"BRV4";
/// Framed 8x8 residual stream magic (`BRV8`).
pub const MAGIC_RESIDUAL_8X8: [u8; 4] = *b"BRV8";
/// Standard ITU-T H.264 4x4 zig-zag scan table (Table 8-13).
pub const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Standard ITU-T H.264 8x8 zig-zag scan table (Table 8-14).
pub const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const LEVEL_ESCAPE: u8 = 255;
const ORDER1_CBP_MIN_BLOCKS: usize = 512;
const DCT8_ODD_FLAT: [i64; 16] = [
    12, 10, 6, 3, 10, -3, -12, -6, 6, -12, 3, 10, 3, -6, 10, -12,
];
const DST7_M_FLAT: [i64; 16] = [
    29, 55, 74, 84, 74, 74, 0, -74, 84, -29, -74, 55, 55, -84, 74, -29,
];
const DST7_MT_FLAT: [i64; 16] = [
    29, 74, 84, 55, 55, 74, -29, -84, 74, 0, -74, 74, 84, -74, 55, -29,
];

/// Configuration options for transform residual entropy coding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidualConfig {
    /// rANS probability precision (`Bits12` default for L1D-hot LUT decode).
    pub scale: ScaleBits,
    /// Enable order-1 context modeling on `cbp_stream` to capture spatial skip-block runs.
    pub order1_cbp: bool,
}

impl Default for ResidualConfig {
    #[inline]
    fn default() -> Self { Self { scale: ScaleBits::Bits12, order1_cbp: true } }
}

/// Bijective signed-to-unsigned zigzag mapping (`0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, ...`).
#[inline] #[must_use]
pub const fn zigzag_encode_i16(v: i16) -> u16 { ((v << 1) ^ (v >> 15)) as u16 }
/// Inverse of [`zigzag_encode_i16`], exact across all 65,536 `u16` values.
#[inline] #[must_use]
pub const fn zigzag_decode_u16(z: u16) -> i16 { ((z >> 1) as i16) ^ -((z & 1) as i16) }

/// Saturate a 32-bit signed integer to `[-32768, 32767]`.
/// @domain v: -2147483648..=2147483647
#[inline]
pub(crate) const fn saturate_i16(v: i32) -> i16 {
    if v > 32_767 { 32_767 } else if v < -32_768 { -32_768 } else { v as i16 }
}
#[inline]
const fn sat_i32(v: i64) -> i32 {
    if v > 2_147_483_647 { 2_147_483_647 } else if v < -2_147_483_648 { -2_147_483_648 } else { v as i32 }
}
#[inline]
pub(crate) fn map_arr<T: Copy, O: Copy + Default, const N: usize>(
    inp: &[T; N], f: impl Fn(T) -> O,
) -> [O; N] {
    let mut out = [O::default(); N];
    for (dst, &v) in out.iter_mut().zip(inp) { *dst = f(v); }
    out
}

/// 4-lane sign-extension kernel (`i32 -> i64`).
/// @domain src: -2147483648..=2147483647
#[inline]
fn widen_i32_to_i64_4_core(src: &[i32; 4], dst: &mut [i64; 4]) {
    for k in 0..4usize {
        dst[k] = src[k] as i64;
    }
}

#[inline]
fn widen_i32_to_i64_16(inp: &[i32; 16]) -> [i64; 16] {
    let (mut s, mut d, mut out) = ([0i32; 4], [0i64; 4], [0i64; 16]);
    for off in [0usize, 4, 8, 12] {
        s.copy_from_slice(&inp[off..off + 4]);
        widen_i32_to_i64_4_core(&s, &mut d);
        out[off..off + 4].copy_from_slice(&d);
    }
    out
}

/// 8-lane sign-extension kernel (`i16 -> i32`).
/// @domain src: -32768..=32767
#[inline]
fn widen_i16_to_i32_8_core(src: &[i16; 8], dst: &mut [i32; 8]) {
    for k in 0..8usize {
        dst[k] = src[k] as i32;
    }
}

/// 4-lane constant-shift `i32 -> i64` scaling `((src[k] as i64) * pre_mul + 256) >> 9`.
/// @domain src: -2147483648..=2147483647, pre_mul: 1..=128
#[inline]
fn shift_scale_i64_row4_core(src: &[i32; 4], pre_mul: i64, dst: &mut [i64; 4]) {
    for k in 0..4usize {
        dst[k] = ((src[k] as i64) * pre_mul + 256) >> 9;
    }
}

/// 8-lane constant-shift `i32` normalization `(((src[k] as i64) * pre_mul + 32) >> 6) as i32`.
/// @domain src: -2147483648..=2147483647, pre_mul: 1..=8
#[inline]
fn shift_i32_row8_core(src: &[i32; 8], pre_mul: i64, dst: &mut [i32; 8]) {
    for k in 0..8usize {
        dst[k] = (((src[k] as i64) * pre_mul + 32) >> 6) as i32;
    }
}

/// 8-lane column gather from a flat 8x8 `i32` buffer (`out[k] = src[k * 8 + col]`).
/// @domain col: 0..=7
#[inline]
fn transpose_8x8_i32_col_core(src: &[i32; 64], col: usize, out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = src[k * 8 + col];
    }
}

/// 8-lane uniform inverse quantizer (`out[k] = (q[k] as i32) * step`).
/// @domain q: -32768..=32767, step: 1..=65535
#[inline]
fn dequant_row8_core(q: &[i16; 8], step: i32, out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = (q[k] as i32) * step;
    }
}

/// 8-lane zigzag encode kernel (`out[k] = ((src[k] << 1) ^ (src[k] >> 15)) as u16`).
/// @domain src: -32768..=32767
#[inline]
fn zigzag_encode_row8_core(src: &[i16; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        let v = src[k];
        out[k] = ((v << 1) ^ (v >> 15)) as u16;
    }
}

#[inline]
fn apply_row8<T: Copy + Default, O: Copy + Default>(
    inp: &[T; 64], off: usize, out: &mut [O; 64], f: &impl Fn(&[T; 8], &mut [O; 8]),
) {
    let (mut s, mut d) = ([T::default(); 8], [O::default(); 8]);
    s.copy_from_slice(&inp[off..off + 8]);
    f(&s, &mut d);
    out[off..off + 8].copy_from_slice(&d);
}

#[inline]
fn apply_rows_8x8<T: Copy + Default, O: Copy + Default>(
    inp: &[T; 64], f: impl Fn(&[T; 8], &mut [O; 8]),
) -> [O; 64] {
    let mut out = [O::default(); 64];
    apply_row8(inp, 0, &mut out, &f);
    apply_row8(inp, 8, &mut out, &f);
    apply_row8(inp, 16, &mut out, &f);
    apply_row8(inp, 24, &mut out, &f);
    apply_row8(inp, 32, &mut out, &f);
    apply_row8(inp, 40, &mut out, &f);
    apply_row8(inp, 48, &mut out, &f);
    apply_row8(inp, 56, &mut out, &f);
    out
}

#[inline]
fn t8_col(src: &[i32; 64], c: usize, dst: &mut [i32; 64]) {
    let mut col = [0i32; 8];
    transpose_8x8_i32_col_core(src, c, &mut col);
    dst[c * 8..c * 8 + 8].copy_from_slice(&col);
}

#[inline]
fn transpose_8x8_flat(src: &[i32; 64]) -> [i32; 64] {
    let mut out = [0i32; 64];
    t8_col(src, 0, &mut out);
    t8_col(src, 1, &mut out);
    t8_col(src, 2, &mut out);
    t8_col(src, 3, &mut out);
    t8_col(src, 4, &mut out);
    t8_col(src, 5, &mut out);
    t8_col(src, 6, &mut out);
    t8_col(src, 7, &mut out);
    out
}

/// 4-lane column gather from a flat 4x4 `i32` buffer (`out[k] = src[k * 4 + col]`).
/// @domain col: 0..=3
#[inline]
fn transpose_4x4_i32_row_core(src: &[i32; 16], col: usize, out: &mut [i32; 4]) {
    for k in 0..4usize {
        out[k] = src[k * 4 + col];
    }
}

/// 4-lane column gather from a flat 4x4 `i64` buffer (`out[k] = src[k * 4 + col]`).
/// @domain col: 0..=3
#[inline]
fn transpose_4x4_i64_row_core(src: &[i64; 16], col: usize, out: &mut [i64; 4]) {
    for k in 0..4usize {
        out[k] = src[k * 4 + col];
    }
}

#[inline]
fn shift_sat_i16_row8(src: &[i32; 8], pre_mul: i64, dst: &mut [i16; 8]) {
    let (mut s0, mut s1, mut m0, mut m1) = ([0i32; 4], [0i32; 4], [0i64; 4], [0i64; 4]);
    let (mut d0, mut d1) = ([0i16; 4], [0i16; 4]);
    s0.copy_from_slice(&src[..4]);
    s1.copy_from_slice(&src[4..]);
    shift_scale_i64_row4_core(&s0, pre_mul, &mut m0);
    shift_scale_i64_row4_core(&s1, pre_mul, &mut m1);
    sat_i16_row4_core(&m0, &mut d0);
    sat_i16_row4_core(&m1, &mut d1);
    dst[..4].copy_from_slice(&d0);
    dst[4..].copy_from_slice(&d1);
}

#[inline]
fn transpose_4x4_step<T: Copy + Default>(
    src: &[T; 16], r: usize, dst: &mut [T; 16], f: fn(&[T; 16], usize, &mut [T; 4]),
) {
    let mut row = [T::default(); 4];
    f(src, r, &mut row);
    dst[r * 4..r * 4 + 4].copy_from_slice(&row);
}

#[inline]
fn apply_halves_16<T: Copy + Default, O: Copy + Default>(
    inp: &[T; 16], f: impl Fn(&[T; 8], &mut [O; 8]),
) -> [O; 16] {
    let (mut s0, mut s1) = ([T::default(); 8], [T::default(); 8]);
    let (mut d0, mut d1) = ([O::default(); 8], [O::default(); 8]);
    s0.copy_from_slice(&inp[..8]);
    s1.copy_from_slice(&inp[8..]);
    f(&s0, &mut d0);
    f(&s1, &mut d1);
    let mut out = [O::default(); 16];
    out[..8].copy_from_slice(&d0);
    out[8..].copy_from_slice(&d1);
    out
}

/// 4-point 1D forward H.264 integer DCT kernel (wrapping arithmetic, zero overflow).
#[inline]
fn dct4_fwd_1d_core(a: &[i32; 4], out: &mut [i32; 4]) {
    let s0 = a[0].wrapping_add(a[3]);
    let s1 = a[1].wrapping_add(a[2]);
    let d0 = a[0].wrapping_sub(a[3]);
    let d1 = a[1].wrapping_sub(a[2]);
    out[0] = s0.wrapping_add(s1);
    out[1] = d0.wrapping_shl(1).wrapping_add(d1);
    out[2] = s0.wrapping_sub(s1);
    out[3] = d0.wrapping_sub(d1.wrapping_shl(1));
}

/// 4-point 1D inverse H.264 integer DCT kernel (wrapping arithmetic, zero overflow).
#[inline]
fn dct4_inv_1d_core(a: &[i32; 4], out: &mut [i32; 4]) {
    let e0 = a[0].wrapping_add(a[2]);
    let e1 = a[0].wrapping_sub(a[2]);
    let o0 = (a[1] >> 1).wrapping_sub(a[3]);
    let o1 = a[1].wrapping_add(a[3] >> 1);
    out[0] = e0.wrapping_add(o1);
    out[1] = e1.wrapping_add(o0);
    out[2] = e1.wrapping_sub(o0);
    out[3] = e0.wrapping_sub(o1);
}

#[inline]
fn dct4_1d_dispatch(a: &[i32; 4], is_inv: bool) -> [i32; 4] {
    let mut out = [0i32; 4];
    if is_inv { dct4_inv_1d_core(a, &mut out); } else { dct4_fwd_1d_core(a, &mut out); }
    out
}

#[inline]
fn dct4_row_step(src: &[i32; 16], off: usize, is_inv: bool, dst: &mut [i32; 16]) {
    let mut row = [0i32; 4];
    row.copy_from_slice(&src[off..off + 4]);
    let res = dct4_1d_dispatch(&row, is_inv);
    dst[off..off + 4].copy_from_slice(&res);
}

#[inline]
fn dct4_col_step(src: &[i32; 16], col: usize, is_inv: bool, dst: &mut [i32; 16]) {
    let mut c = [0i32; 4];
    transpose_4x4_i32_row_core(src, col, &mut c);
    let res = dct4_1d_dispatch(&c, is_inv);
    dst[col * 4..col * 4 + 4].copy_from_slice(&res);
}

fn dct4_2d(inp: [i32; 16], is_inv: bool) -> [i32; 16] {
    let (mut mid, mut cols, mut out) = ([0i32; 16], [0i32; 16], [0i32; 16]);
    dct4_row_step(&inp, 0, is_inv, &mut mid);
    dct4_row_step(&inp, 4, is_inv, &mut mid);
    dct4_row_step(&inp, 8, is_inv, &mut mid);
    dct4_row_step(&inp, 12, is_inv, &mut mid);
    dct4_col_step(&mid, 0, is_inv, &mut cols);
    dct4_col_step(&mid, 1, is_inv, &mut cols);
    dct4_col_step(&mid, 2, is_inv, &mut cols);
    dct4_col_step(&mid, 3, is_inv, &mut cols);
    transpose_4x4_step(&cols, 0, &mut out, transpose_4x4_i32_row_core);
    transpose_4x4_step(&cols, 1, &mut out, transpose_4x4_i32_row_core);
    transpose_4x4_step(&cols, 2, &mut out, transpose_4x4_i32_row_core);
    transpose_4x4_step(&cols, 3, &mut out, transpose_4x4_i32_row_core);
    out
}

/// ITU-T H.264 4x4 forward integer transform (`C_f * X * C_f^T`).
#[must_use]
pub fn forward_dct_4x4(input: &[i16; 16]) -> [i32; 16] {
    let wide = apply_halves_16(input, widen_i16_to_i32_8_core);
    dct4_2d(wide, false)
}

/// ITU-T H.264 4x4 inverse integer transform (with `1/64` normalization shift).
#[must_use]
pub fn inverse_dct_4x4(coeffs: &[i32; 16]) -> [i16; 16] {
    let raw = dct4_2d(*coeffs, true);
    apply_halves_16(&raw, |s, d| shift_sat_i16_row8(s, 8, d))
}

/// 4-lane DCT-8 odd-part 4x4 matrix-vector product over flat `[i64; 16]` matrix.
/// @domain v: -5000000000..=5000000000, mat: -16..=16
#[inline]
fn mul_dct8_odd_core(v: &[i64; 4], mat: &[i64; 16], out: &mut [i64; 4]) {
    for k in 0..4usize {
        let b = k * 4;
        out[k] = mat[b] * v[0] + mat[b + 1] * v[1] + mat[b + 2] * v[2] + mat[b + 3] * v[3];
    }
}

/// 4-lane DCT-8 even/odd butterfly (`a[k] = x[k] + x_rev[k]`, `b[k] = x[k] - x_rev[k]`).
/// @domain x_lo: -2147483648..=2147483647, x_rev: -2147483648..=2147483647
#[inline]
fn dct8_butterfly4_core(x_lo: &[i32; 4], x_rev: &[i32; 4], a: &mut [i64; 4], b: &mut [i64; 4]) {
    for k in 0..4usize {
        let lo = x_lo[k] as i64;
        let hi = x_rev[k] as i64;
        a[k] = lo + hi;
        b[k] = lo - hi;
    }
}

/// 4-lane IDCT-8 odd coefficient prescaler (`(raw[2*k+1] * 256 + 144) / 289`).
/// Exact Barrett reciprocal for `|n| <= 549_755_813_776`: `ceil(2^46 / 289) = 243_490_464_283`,
/// error term `e = m * 289 - 2^46 = 123`, `U * e < 2^46`.
/// @domain raw: -2147483648..=2147483647
#[inline]
fn idct8_odd_scale4_core(raw: &[i32; 8], y_odd: &mut [i64; 4]) {
    const RECIP_289_Q46: u128 = 243_490_464_283;
    for k in 0..4usize {
        let n = (raw[2 * k + 1] as i64) * 256 + 144;
        let abs_n = if n < 0 { -n } else { n } as u128;
        let q = ((abs_n * RECIP_289_Q46) >> 46) as i64;
        y_odd[k] = if n < 0 { -q } else { q };
    }
}

/// 4-lane IDCT-8 even/odd saturated combine (`lo[k] = sat_i32(e+o)`, `hi[k] = sat_i32(e-o)`).
/// @domain even: -70000000000..=70000000000, odd: -70000000000..=70000000000
#[inline]
fn idct8_combine4_core(
    even: &[i64; 4], odd: &[i64; 4], out_lo: &mut [i32; 4], out_hi: &mut [i32; 4],
) {
    for k in 0..4usize {
        let a = even[k];
        let b = odd[k];
        let s = a + b;
        let d = a - b;
        out_lo[k] = if s > 2_147_483_647 {
            2_147_483_647
        } else if s < -2_147_483_648 {
            -2_147_483_648
        } else {
            s as i32
        };
        out_hi[k] = if d > 2_147_483_647 {
            2_147_483_647
        } else if d < -2_147_483_648 {
            -2_147_483_648
        } else {
            d as i32
        };
    }
}

/// 4-lane DCT-8 even-part butterfly and saturation to `i32`.
/// @domain a: -4294967296..=4294967296
#[inline]
fn dct8_even_sat4_core(a: &[i64; 4], even_out: &mut [i32; 4]) {
    let e0 = a[0] + a[3];
    let e1 = a[1] + a[2];
    let e2 = a[0] - a[3];
    let e3 = a[1] - a[2];
    let raw = [(e0 + e1) * 8, 10 * e2 + 4 * e3, (e0 - e1) * 8, 4 * e2 - 10 * e3];
    for k in 0..4usize {
        let v = raw[k];
        even_out[k] = if v > 2_147_483_647 {
            2_147_483_647
        } else if v < -2_147_483_648 {
            -2_147_483_648
        } else {
            v as i32
        };
    }
}

/// 4-lane IDCT-8 even-part butterfly over `raw[0, 2, 4, 6]`.
/// @domain raw: -2147483648..=2147483647
#[inline]
fn idct8_even4_core(raw: &[i32; 8], even_out: &mut [i64; 4]) {
    let y0 = raw[0] as i64;
    let y4 = raw[4] as i64;
    let y2 = ((raw[2] as i64) * 32 + 14) / 29;
    let y6 = ((raw[6] as i64) * 32 + 14) / 29;
    let e0 = 8 * (y0 + y4);
    let e2 = 10 * y2 + 4 * y6;
    let e1 = 8 * (y0 - y4);
    let e3 = 4 * y2 - 10 * y6;
    even_out[0] = e0 + e2;
    even_out[1] = e1 + e3;
    even_out[2] = e1 - e3;
    even_out[3] = e0 - e2;
}

/// 4-lane saturation of `i64` odd DCT-8 lane to `i32`.
/// @domain v: -500000000000..=500000000000
#[inline]
fn sat_odd_i32_4_core(v: &[i64; 4], out: &mut [i32; 4]) {
    for k in 0..4usize {
        let x = v[k];
        let clamped = if x > 2_147_483_647 { 2_147_483_647 } else { x };
        out[k] = if clamped < -2_147_483_648 { -2_147_483_648 } else { clamped as i32 };
    }
}

#[inline]
fn dct8_1d(x: &[i32; 8]) -> [i32; 8] {
    let (mut a, mut b, mut odd) = ([0i64; 4], [0i64; 4], [0i64; 4]);
    let (mut ev, mut od) = ([0i32; 4], [0i32; 4]);
    let x_lo = [x[0], x[1], x[2], x[3]];
    let x_rev = [x[7], x[6], x[5], x[4]];
    dct8_butterfly4_core(&x_lo, &x_rev, &mut a, &mut b);
    dct8_even_sat4_core(&a, &mut ev);
    mul_dct8_odd_core(&b, &DCT8_ODD_FLAT, &mut odd);
    sat_odd_i32_4_core(&odd, &mut od);
    [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
}

#[inline]
fn idct8_1d_halves(raw: &[i32; 8]) -> ([i64; 4], [i64; 4]) {
    let (mut even, mut y_odd, mut odd) = ([0i64; 4], [0i64; 4], [0i64; 4]);
    idct8_even4_core(raw, &mut even);
    idct8_odd_scale4_core(raw, &mut y_odd);
    mul_dct8_odd_core(&y_odd, &DCT8_ODD_FLAT, &mut odd);
    (even, odd)
}

/// Combine 4 even and 4 odd `i64` IDCT-8 lanes into 8 saturated `i32` outputs.
/// @domain even: -70000000000..=70000000000, odd: -70000000000..=70000000000
#[inline]
fn idct8_1d_combine(even: &[i64; 4], odd: &[i64; 4]) -> [i32; 8] {
    let (mut lo, mut hi) = ([0i32; 4], [0i32; 4]);
    idct8_combine4_core(even, odd, &mut lo, &mut hi);
    [lo[0], lo[1], lo[2], lo[3], hi[3], hi[2], hi[1], hi[0]]
}

/// Batched 8-row 1D forward or inverse integer DCT-8 accelerator callback.
pub type Dct8BatchFn = fn(&[[i32; 8]; 8], &mut [[i32; 8]; 8]);
/// Register optional 8-row batched 1D DCT-8 and IDCT-8 accelerator callbacks (`no_std` stub).
pub fn register_dct8_accel(fwd: Dct8BatchFn, inv: Dct8BatchFn) -> bool {
    let _ = (fwd, inv);
    false
}

#[inline]
fn dct8_pass_flat(in_buf: &[i32; 64], is_inv: bool) -> [i32; 64] {
    apply_rows_8x8(in_buf, |row, dst| {
        *dst = if is_inv {
            let (e, o) = idct8_1d_halves(row);
            idct8_1d_combine(&e, &o)
        } else {
            dct8_1d(row)
        };
    })
}

/// Separable 8x8 orthogonal integer forward DCT (`D_8 * X * D_8^T`, `1/64` -> `4x` gain).
#[must_use]
pub fn forward_dct_8x8(input: &[i16; 64]) -> [i32; 64] {
    let rows = apply_rows_8x8(input, widen_i16_to_i32_8_core);
    let tr_rows = dct8_pass_flat(&rows, false);
    let cols = transpose_8x8_flat(&tr_rows);
    let tr_cols = dct8_pass_flat(&cols, false);
    let tr_t = transpose_8x8_flat(&tr_cols);
    apply_rows_8x8(&tr_t, |s, d| shift_i32_row8_core(s, 1, d))
}

/// Separable 8x8 orthogonal integer inverse DCT (`D_8^T * Y * D_8`) paired with [`forward_dct_8x8`].
#[must_use]
pub fn inverse_dct_8x8(coeffs: &[i32; 64]) -> [i16; 64] {
    let tr_rows = dct8_pass_flat(coeffs, true);
    let raw_cols = transpose_8x8_flat(&tr_rows);
    let cols = apply_rows_8x8(&raw_cols, |s, d| shift_i32_row8_core(s, 8, d));
    let tr_cols = dct8_pass_flat(&cols, true);
    let tr_t = transpose_8x8_flat(&tr_cols);
    apply_rows_8x8(&tr_t, |s, d| shift_sat_i16_row8(s, 1, d))
}

/// HEVC/VP9/AV1 1D 4-point DST-VII / ADST mode-0 projection (`29*x0 + 55*x1 + 74*x2 + 84*x3`).
/// @domain x0: -32768..=32767, x1: -32768..=32767, x2: -32768..=32767, x3: -32768..=32767
#[inline]
pub const fn dst7_4_step(x0: i32, x1: i32, x2: i32, x3: i32) -> i32 {
    sat_i32(29 * (x0 as i64) + 55 * (x1 as i64) + 74 * (x2 as i64) + 84 * (x3 as i64))
}

/// 4-lane 1D DST-VII matrix-vector row with constant `>> 9` shift (`scale = 8, 4, 1` for `>> 6, 7, 9`).
/// @domain v: -2147483648..=2147483647, mat: -128..=128, rnd: 0..=1024, scale: 1..=8, sat_mid: 0..=1
#[inline]
fn dst7_1d_row4_core(
    v: &[i64; 4], mat: &[i64; 16], rnd: i64, scale: i64, sat_mid: u32, out: &mut [i64; 4],
) {
    for k in 0..4usize {
        let b = k * 4;
        let dot = mat[b] * v[0] + mat[b + 1] * v[1] + mat[b + 2] * v[2] + mat[b + 3] * v[3];
        let val = ((dot + rnd) * scale) >> 9;
        let sat = if val > 32_767 { 32_767 } else if val < -32_768 { -32_768 } else { val };
        out[k] = if sat_mid != 0 { sat } else { val };
    }
}

/// 8-lane final forward DST-VII column narrow (`i64 -> i32`, exact since `|v| <= 468,512`).
/// @domain v: -2147483648..=2147483647
#[inline]
fn narrow_i32_row8_core(v: &[i64; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = v[k] as i32;
    }
}

/// 4-lane final inverse DST-VII column saturation to `i16`.
/// @domain v: -500000000000..=500000000000
#[inline]
fn sat_i16_row4_core(v: &[i64; 4], out: &mut [i16; 4]) {
    for k in 0..4usize {
        let x = v[k];
        out[k] = if x > 32_767 { 32_767 } else if x < -32_768 { -32_768 } else { x as i16 };
    }
}

#[inline]
fn dst7_line_step(
    inp: &[i64; 16], idx: usize, mat: &[i64; 16], rnd: i64, scale: i64,
    sat_mid: u32, transpose_in: bool, dst: &mut [i64; 16],
) {
    let (mut line, mut res) = ([0i64; 4], [0i64; 4]);
    let off = idx * 4;
    if transpose_in {
        transpose_4x4_i64_row_core(inp, idx, &mut line);
    } else {
        line.copy_from_slice(&inp[off..off + 4]);
    }
    dst7_1d_row4_core(&line, mat, rnd, scale, sat_mid, &mut res);
    dst[off..off + 4].copy_from_slice(&res);
}

#[inline]
fn dst7_2d_core(
    inp: &[i64; 16], mat: &[i64; 16], rnd0: i64, scale0: i64, rnd1: i64, scale1: i64, sat_mid: u32,
) -> [i64; 16] {
    let (mut mid, mut cols, mut out) = ([0i64; 16], [0i64; 16], [0i64; 16]);
    dst7_line_step(inp, 0, mat, rnd0, scale0, sat_mid, false, &mut mid);
    dst7_line_step(inp, 1, mat, rnd0, scale0, sat_mid, false, &mut mid);
    dst7_line_step(inp, 2, mat, rnd0, scale0, sat_mid, false, &mut mid);
    dst7_line_step(inp, 3, mat, rnd0, scale0, sat_mid, false, &mut mid);
    dst7_line_step(&mid, 0, mat, rnd1, scale1, 0, true, &mut cols);
    dst7_line_step(&mid, 1, mat, rnd1, scale1, 0, true, &mut cols);
    dst7_line_step(&mid, 2, mat, rnd1, scale1, 0, true, &mut cols);
    dst7_line_step(&mid, 3, mat, rnd1, scale1, 0, true, &mut cols);
    transpose_4x4_step(&cols, 0, &mut out, transpose_4x4_i64_row_core);
    transpose_4x4_step(&cols, 1, &mut out, transpose_4x4_i64_row_core);
    transpose_4x4_step(&cols, 2, &mut out, transpose_4x4_i64_row_core);
    transpose_4x4_step(&cols, 3, &mut out, transpose_4x4_i64_row_core);
    out
}

/// Separable 4x4 integer DST-VII / ADST forward transform (`S_4 * X * S_4^T`, `4x` gain).
#[must_use]
pub fn forward_dst7_4x4(input: &[i16; 16]) -> [i32; 16] {
    let mid32 = apply_halves_16(input, widen_i16_to_i32_8_core);
    let wide = widen_i32_to_i64_16(&mid32);
    let raw = dst7_2d_core(&wide, &DST7_M_FLAT, 32, 8, 32, 8, 0);
    apply_halves_16(&raw, narrow_i32_row8_core)
}

/// Separable 4x4 integer DST-VII / ADST inverse transform (`S_4^T * Y * S_4`).
#[must_use]
pub fn inverse_dst7_4x4(coeffs: &[i32; 16]) -> [i16; 16] {
    let wide = widen_i32_to_i64_16(coeffs);
    let raw = dst7_2d_core(&wide, &DST7_MT_FLAT, 64, 4, 256, 1, 1);
    let (mut r0, mut d0, mut out) = ([0i64; 4], [0i16; 4], [0i16; 16]);
    for off in [0usize, 4, 8, 12] {
        r0.copy_from_slice(&raw[off..off + 4]);
        sat_i16_row4_core(&r0, &mut d0);
        out[off..off + 4].copy_from_slice(&d0);
    }
    out
}

/// 8-lane forward Identity Transform (`IDTX`: `src[k] << 2`).
/// @domain src: -32768..=32767
#[inline]
fn idtx_fwd8_core(src: &[i16; 8], dst: &mut [i32; 8]) {
    for k in 0..8usize {
        dst[k] = (src[k] as i32) << 2;
    }
}

/// AV1 4x4 forward Identity Transform (`IDTX`, `4x` orthonormal energy scale).
#[must_use]
pub fn forward_idtx_4x4(input: &[i16; 16]) -> [i32; 16] {
    apply_halves_16(input, idtx_fwd8_core)
}

/// AV1 4x4 inverse Identity Transform (`IDTX`) paired with [`forward_idtx_4x4`].
#[must_use]
pub fn inverse_idtx_4x4(coeffs: &[i32; 16]) -> [i16; 16] {
    apply_halves_16(coeffs, |s, d| shift_sat_i16_row8(s, 128, d))
}

/// 4-lane dead-zone uniform quantizer via exact `>> 32` reciprocal multiply (`step >= 2`).
/// @domain coeffs: -2147483648..=2147483647, dz: 0..=715827882, step: 2..=2147483647, recip: 1..=2147483648
#[inline]
fn quantize_row4_core(
    coeffs: &[i32; 4], dz: u64, step: u64, recip: u64, out: &mut [i16; 4],
) {
    for k in 0..4usize {
        let v = coeffs[k];
        let is_neg = v < 0;
        let abs_v = if is_neg { (-(v as i64)) as u64 } else { v as u64 };
        let num = abs_v + dz;
        let q0 = (num * recip) >> 32;
        let q = if (q0 + 1) * step <= num { q0 + 1 } else { q0 };
        out[k] = if is_neg {
            if q >= 32_768 { -32_768i16 } else { -(q as i32) as i16 }
        } else if q >= 32_767 {
            32_767i16
        } else {
            q as i16
        };
    }
}

/// Dead-zone uniform quantizer for transform blocks (`qstep >= 1`).
#[must_use]
pub fn quantize_block<const N: usize>(coeffs: &[i32; N], qstep: i32) -> [i16; N] {
    let step = qstep.max(1);
    let dz = i64::from(step / 3);
    if step >= 2 && (N == 16 || N == 64) {
        let (step_u, dz_u) = (step as u64, dz as u64);
        let recip = (1u64 << 32) / step_u;
        let mut out = [0i16; N];
        let mut pos = 0usize;
        while pos < N {
            let (mut s, mut d) = ([0i32; 4], [0i16; 4]);
            s.copy_from_slice(&coeffs[pos..pos + 4]);
            quantize_row4_core(&s, dz_u, step_u, recip, &mut d);
            out[pos..pos + 4].copy_from_slice(&d);
            pos += 4;
        }
        return out;
    }
    map_arr(coeffs, |v| {
        let q = (v.unsigned_abs() as i64 + dz) / i64::from(step);
        saturate_i16((if v < 0 { -q } else { q }) as i32)
    })
}

/// Uniform inverse quantizer for transform blocks (`qstep >= 1`).
#[must_use]
pub fn dequantize_block<const N: usize>(qcoeffs: &[i16; N], qstep: i32) -> [i32; N] {
    let step = qstep.max(1);
    if step <= 65_535 && (N == 16 || N == 64) {
        let mut out = [0i32; N];
        let mut pos = 0usize;
        while pos < N {
            let (mut s, mut d) = ([0i16; 8], [0i32; 8]);
            s.copy_from_slice(&qcoeffs[pos..pos + 8]);
            dequant_row8_core(&s, step, &mut d);
            out[pos..pos + 8].copy_from_slice(&d);
            pos += 8;
        }
        return out;
    }
    map_arr(qcoeffs, |v| i32::from(v) * step)
}

#[derive(Clone, Copy)]
pub(crate) struct ResidualPriors<'a> {
    pub(crate) cbp: &'a RansModel,
    pub(crate) run: &'a RansModel,
    pub(crate) level_lo: &'a RansModel,
}
#[derive(Debug, Clone, Default)]
pub(crate) struct ResidualStreamObs {
    pub(crate) cbp: Vec<u8>,
    pub(crate) runs: Vec<u8>,
    pub(crate) levels_lo: Vec<u8>,
}

pub(crate) fn encode_substream_best(
    data: &[u8], scale: ScaleBits, prior: Option<&RansModel>,
) -> Result<Vec<u8>> {
    let inline = encode_8way_with_scale(data, scale)?;
    if let Some(model) = prior {
        if let Ok(ext) = encode_8way_with_model(data, model) {
            if ext.len() < inline.len() { return Ok(ext); }
        }
    }
    Ok(inline)
}
pub(crate) fn decode_substream_maybe_prior(
    slice: &[u8], max_len: usize, prior: Option<&RansModel>, out: &mut Vec<u8>,
) -> Result<()> {
    if let Some(m) = prior { decode_with_model_and_limit_into(slice, m, max_len, out) }
    else { decode_with_limit_into(slice, max_len, out) }
}

/// Decode one residual level from `(lo, esc_lo, esc_hi)` (`i32::MIN` signals corrupt escape).
/// @domain lo: 0..=255, e0: 0..=255, e1: 0..=255
#[inline]
fn decode_residual_level_core(lo: u8, e0: u8, e1: u8) -> i32 {
    let zz_m1 = if lo < 255 {
        lo as u32
    } else {
        let v = (e0 as u32) | ((e1 as u32) << 8);
        if v < 255 || v == 65_535 { return -2_147_483_648; }
        v
    };
    let z = (zz_m1 + 1) as u16;
    (((z >> 1) as i16) ^ -((z & 1) as i16)) as i32
}

/// 16-lane zigzag last-nonzero scan over a 64-entry residual buffer (`out[0] = last nonzero + 1`).
/// @domain zz: 0..=63, base: 0..=48, prev: 0..=64
#[inline]
fn last_nz16_buf64_core(
    block: &[i16; 64], zz: &[usize; 64], base: usize, prev: u32, out: &mut [u32; 1],
) {
    let mut best = prev;
    for k in 0..4usize {
        let p = base + k * 4;
        if block[zz[p]] != 0 { best = (p + 1) as u32; }
        if block[zz[p + 1]] != 0 { best = (p + 2) as u32; }
        if block[zz[p + 2]] != 0 { best = (p + 3) as u32; }
        if block[zz[p + 3]] != 0 { best = (p + 4) as u32; }
    }
    out[0] = best;
}

#[inline]
fn encode_one_residual_block<const N: usize>(
    block: &[i16; N], zigzag: &[usize; N],
    cbp: &mut Vec<u8>, runs: &mut Vec<u8>, levels_lo: &mut Vec<u8>, levels_esc: &mut Vec<u8>,
) {
    let (mut b64, mut z64, mut out_nz) = ([0i16; 64], [0usize; 64], [0u32; 1]);
    b64[..N].copy_from_slice(block);
    z64[..N].copy_from_slice(zigzag);
    last_nz16_buf64_core(&b64, &z64, 0, 0, &mut out_nz);
    if N > 16 {
        last_nz16_buf64_core(&b64, &z64, 16, out_nz[0], &mut out_nz);
        last_nz16_buf64_core(&b64, &z64, 32, out_nz[0], &mut out_nz);
        last_nz16_buf64_core(&b64, &z64, 48, out_nz[0], &mut out_nz);
    }
    let last_nz = out_nz[0] as usize;
    cbp.push(last_nz as u8);
    if last_nz == 0 { return; }
    let zz_all = apply_rows_8x8(&b64, zigzag_encode_row8_core);
    let mut zero_run = 0u8;
    for &idx in &zigzag[..last_nz] {
        let zz = zz_all[idx];
        if zz == 0 {
            zero_run += 1;
        } else {
            runs.push(zero_run);
            zero_run = 0;
            let zz_m1 = zz - 1;
            if zz_m1 < u16::from(LEVEL_ESCAPE) {
                levels_lo.push(zz_m1 as u8);
            } else {
                levels_lo.push(LEVEL_ESCAPE);
                levels_esc.extend_from_slice(&zz_m1.to_le_bytes());
            }
        }
    }
}

#[inline]
fn decode_one_residual_block<const N: usize>(
    block: &mut [i16; N], last_u8: u8, zigzag: &[usize; N],
    runs: &[u8], levels_lo: &[u8], levels_esc: &[u8],
    nz_idx: &mut usize, esc_idx: &mut usize,
) -> Result<()> {
    let last_plus1 = usize::from(last_u8);
    if last_plus1 == 0 { return Ok(()); }
    if last_plus1 > N { return Err(Error::CorruptResidualBlock); }
    let (target, mut pos) = (last_plus1 - 1, 0usize);
    loop {
        let run = usize::from(*runs.get(*nz_idx).ok_or(Error::CorruptResidualBlock)?);
        let lo = *levels_lo.get(*nz_idx).ok_or(Error::CorruptResidualBlock)?;
        *nz_idx += 1;
        pos = pos.checked_add(run).ok_or(Error::CorruptResidualBlock)?;
        if pos > target { return Err(Error::CorruptResidualBlock); }
        let (e0, e1) = if lo < LEVEL_ESCAPE {
            (0u8, 0u8)
        } else {
            let p = levels_esc.get(*esc_idx..*esc_idx + 2).ok_or(Error::CorruptResidualBlock)?;
            *esc_idx += 2;
            (p[0], p[1])
        };
        let dec = decode_residual_level_core(lo, e0, e1);
        if dec == i32::MIN { return Err(Error::CorruptResidualBlock); }
        block[zigzag[pos]] = dec as i16;
        if pos == target { break; }
        pos += 1;
    }
    Ok(())
}

pub(crate) fn encode_residual_blocks_with_priors<const N: usize>(
    blocks: &[[i16; N]], zigzag: &[usize; N], magic: &[u8; 4],
    cfg: ResidualConfig, priors: Option<ResidualPriors<'_>>,
) -> Result<(Vec<u8>, ResidualStreamObs)> {
    let num_blocks = u32::try_from(blocks.len()).map_err(|_| Error::InvalidParameter)?;
    let (mut cbp, mut runs, mut levels_lo, mut levels_esc) = (
        Vec::with_capacity(blocks.len()), Vec::with_capacity(blocks.len() * 2),
        Vec::with_capacity(blocks.len() * 2), Vec::new(),
    );
    for block in blocks {
        encode_one_residual_block(block, zigzag, &mut cbp, &mut runs, &mut levels_lo, &mut levels_esc);
    }
    let mut cbp_enc = encode_substream_best(&cbp, cfg.scale, priors.map(|p| p.cbp))?;
    if cfg.order1_cbp && blocks.len() >= ORDER1_CBP_MIN_BLOCKS {
        let ord1 = encode_order1_8way(&cbp, ContextMap::Low15)?;
        if ord1.len() < cbp_enc.len() { cbp_enc = ord1; }
    }
    let runs_enc = encode_substream_best(&runs, cfg.scale, priors.map(|p| p.run))?;
    let lo_enc = encode_substream_best(&levels_lo, cfg.scale, priors.map(|p| p.level_lo))?;
    let esc_enc = encode_8way_with_scale(&levels_esc, cfg.scale)?;
    let mut out = Vec::with_capacity(16 + cbp_enc.len() + runs_enc.len() + lo_enc.len() + esc_enc.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&num_blocks.to_le_bytes());
    write_substream(&mut out, &cbp_enc)?;
    write_substream(&mut out, &runs_enc)?;
    write_substream(&mut out, &lo_enc)?;
    write_substream(&mut out, &esc_enc)?;
    Ok((out, ResidualStreamObs { cbp, runs, levels_lo }))
}

pub(crate) fn decode_residual_blocks_with_priors<const N: usize>(
    input: &[u8], zigzag: &[usize; N], magic: &[u8; 4],
    max_blocks: usize, priors: Option<ResidualPriors<'_>>,
) -> Result<(Vec<[i16; N]>, ResidualStreamObs)> {
    let mut r = Reader::new(input);
    expect_magic(&mut r, magic)?;
    let num_blocks = r.read_u32_le()? as usize;
    if num_blocks > max_blocks { return Err(Error::OutputTooLarge); }
    let (cbp_s, runs_s, lo_s, esc_s) =
        (r.read_substream()?, r.read_substream()?, r.read_substream()?, r.read_substream()?);
    r.finish()?;
    let max_coeffs = num_blocks.checked_mul(N).ok_or(Error::OutputTooLarge)?;
    let max_esc = max_coeffs.checked_mul(2).ok_or(Error::OutputTooLarge)?;
    let (mut cbp, mut runs, mut levels_lo, mut levels_esc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    decode_substream_maybe_prior(cbp_s, num_blocks, priors.map(|p| p.cbp), &mut cbp)?;
    decode_substream_maybe_prior(runs_s, max_coeffs, priors.map(|p| p.run), &mut runs)?;
    decode_substream_maybe_prior(lo_s, max_coeffs, priors.map(|p| p.level_lo), &mut levels_lo)?;
    decode_with_limit_into(esc_s, max_esc, &mut levels_esc)?;
    if cbp.len() != num_blocks || runs.len() != levels_lo.len() || (levels_esc.len() & 1) != 0 {
        return Err(Error::CorruptResidualBlock);
    }
    let (mut blocks, mut nz_idx, mut esc_idx) = (vec![[0i16; N]; num_blocks], 0usize, 0usize);
    for (block, &last_u8) in blocks.iter_mut().zip(&cbp) {
        decode_one_residual_block(
            block, last_u8, zigzag, &runs, &levels_lo, &levels_esc, &mut nz_idx, &mut esc_idx,
        )?;
    }
    if nz_idx != runs.len() || esc_idx != levels_esc.len() { return Err(Error::CorruptResidualBlock); }
    Ok((blocks, ResidualStreamObs { cbp, runs, levels_lo }))
}

macro_rules! residual_api {
    ($enc:ident, $enc_cfg:ident, $dec:ident, $dec_lim:ident, $n:expr, $zz:expr, $mag:expr, $d:literal) => {
        #[doc = concat!("Encode quantized ", $d, " video transform residual blocks.")]
        pub fn $enc(blocks: &[[i16; $n]]) -> Result<Vec<u8>> { $enc_cfg(blocks, ResidualConfig::default()) }
        #[doc = concat!("Encode quantized ", $d, " video transform residual blocks with config.")]
        pub fn $enc_cfg(blocks: &[[i16; $n]], cfg: ResidualConfig) -> Result<Vec<u8>> {
            Ok(encode_residual_blocks_with_priors(blocks, &$zz, &$mag, cfg, None)?.0)
        }
        #[doc = concat!("Decode framed ", $d, " quantized transform residual blocks.")]
        pub fn $dec(input: &[u8]) -> Result<Vec<[i16; $n]>> {
            $dec_lim(input, DEFAULT_MAX_DECODE_BYTES / ($n * 2))
        }
        #[doc = concat!("Decode framed ", $d, " residual blocks with explicit block ceiling.")]
        pub fn $dec_lim(input: &[u8], max_blocks: usize) -> Result<Vec<[i16; $n]>> {
            Ok(decode_residual_blocks_with_priors(input, &$zz, &$mag, max_blocks, None)?.0)
        }
    };
}
residual_api!(
    encode_residuals_4x4, encode_residuals_4x4_with_config,
    decode_residuals_4x4, decode_residuals_4x4_with_limit, 16, ZIGZAG_4X4, MAGIC_RESIDUAL_4X4, "4x4"
);
residual_api!(
    encode_residuals_8x8, encode_residuals_8x8_with_config,
    decode_residuals_8x8, decode_residuals_8x8_with_limit, 64, ZIGZAG_8X8, MAGIC_RESIDUAL_8X8, "8x8"
);

#[cfg(test)]
mod tests {
    use super::*;

    fn sat_i32_128(v: i128) -> i32 {
        if v > i128::from(i32::MAX) { i32::MAX }
        else if v < i128::from(i32::MIN) { i32::MIN }
        else { v as i32 }
    }
    #[test]
    fn zigzag_bijection_all_i16() {
        for raw in i16::MIN..=i16::MAX { assert_eq!(zigzag_decode_u16(zigzag_encode_i16(raw)), raw); }
    }
    #[test]
    fn residual_4x4_and_8x8_roundtrip_extremes() {
        let mut b4 = vec![[0i16; 16]; 8];
        (b4[1][0], b4[1][15], b4[7][5]) = (i16::MIN, i16::MAX, -32767);
        b4[3] = [1, -1, 2, -2, 127, -127, 128, -128, 0, 0, 500, -500, 0, 0, 0, 1];
        assert_eq!(decode_residuals_4x4(&encode_residuals_4x4(&b4).expect("enc4")).expect("dec4"), b4);
        let mut b8 = vec![[0i16; 64]; 6];
        (b8[0][0], b8[0][63], b8[4][17], b8[4][18]) = (i16::MAX, i16::MIN, 128, -128);
        assert_eq!(decode_residuals_8x8(&encode_residuals_8x8(&b8).expect("enc8")).expect("dec8"), b8);
        assert!(decode_residuals_4x4(&encode_residuals_4x4(&[]).expect("empty")).expect("dec").is_empty());
    }
    #[test]
    fn h264_4x4_dct_exact_inverse_norm() {
        const NORM: [i32; 16] = [
            256, 205, 256, 205, 205, 164, 205, 164, 256, 205, 256, 205, 205, 164, 205, 164,
        ];
        let blk: [i16; 16] = core::array::from_fn(|i| (i as i16) * 9 - 60);
        let tr = forward_dct_4x4(&blk);
        let rec = inverse_dct_4x4(&core::array::from_fn(|i| (tr[i] * NORM[i] + 32) >> 6));
        for i in 0..16 { assert!((blk[i] - rec[i]).abs() <= 1); }
    }
    #[test]
    fn dct8_dst7_idtx_near_lossless_accuracy() {
        let blk8: [i16; 64] = core::array::from_fn(|i| {
            ((i / 8) as i16) * 11 - ((i % 8) as i16) * 9 + ((i as i16 & 3) * 5) - 20
        });
        let rec8 = inverse_dct_8x8(&forward_dct_8x8(&blk8));
        for i in 0..64 { assert!((blk8[i] - rec8[i]).abs() <= 2); }
        let blk4: [i16; 16] = core::array::from_fn(|i| (i as i16) * 13 - 95);
        let tr_dst = forward_dst7_4x4(&blk4);
        let rec_dst = inverse_dst7_4x4(&tr_dst);
        for i in 0..16 { assert!((blk4[i] - rec_dst[i]).abs() <= 2); }
        let tr_id = forward_idtx_4x4(&blk4);
        assert_eq!(inverse_idtx_4x4(&tr_id), blk4);
        assert_ne!(tr_dst, tr_id);
    }
    #[test]
    fn dct8_idct8_and_dst7_extreme_i32_corners_exact_and_envelope_bound() {
        let (mut max_even, mut max_odd) = (0i64, 0i64);
        for mask in 0u16..256u16 {
            let v: [i32; 8] =
                core::array::from_fn(|k| if ((mask >> k) & 1) != 0 { i32::MAX } else { i32::MIN });
            assert_eq!(dct8_1d(&v)[0], sat_i32_128(v.iter().map(|&x| i128::from(x)).sum::<i128>() * 8));
            let (even, odd) = idct8_1d_halves(&v);
            let out = idct8_1d_combine(&even, &odd);
            for k in 0..4usize {
                (max_even, max_odd) = (max_even.max(even[k].abs()), max_odd.max(odd[k].abs()));
                assert!(even[k].abs() < 70_000_000_000 && odd[k].abs() < 70_000_000_000);
                assert_eq!(out[k], sat_i32_128(i128::from(even[k]) + i128::from(odd[k])));
                assert_eq!(out[7 - k], sat_i32_128(i128::from(even[k]) - i128::from(odd[k])));
            }
        }
        assert!(max_even > 60_000_000_000 && max_odd > 50_000_000_000);
        let ext = [
            i32::MAX, i32::MIN, i32::MAX, i32::MIN, i32::MIN, i32::MAX, i32::MIN, i32::MAX,
            i32::MAX, i32::MAX, i32::MIN, i32::MIN, 0, i32::MAX, i32::MIN, 1,
        ];
        assert_ne!(inverse_dst7_4x4(&ext), [0i16; 16]);
    }
}
