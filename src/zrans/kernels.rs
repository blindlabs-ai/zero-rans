#![forbid(unsafe_code)]
//! Pure-integer `#![no_std]` 8-lane kernels for 2D prediction, byte residuals,
//! stride-delta L1 probing, 12-bit rANS decode refill, and BWT LF steps.

/// Branchless 8-lane Paeth predictor from left (`w`), top (`n`), and top-left (`nw`).
/// @domain w: 0..=255, n: 0..=255, nw: 0..=255
#[inline]
pub fn paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let (d_n, d_w) = (n[k] - nw[k], w[k] - nw[k]);
        let (pa, pb) = (d_n.max(-d_n), d_w.max(-d_w));
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let (m_ab, m_ac, m_bc) = (
            (pa - pb - 1) >> 31,
            (pa - pc - 1) >> 31,
            (pb - pc - 1) >> 31,
        );
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & (m_ab & m_ac));
    }
}

/// Branchless 8-lane modulo-256 residual subtraction `(cur[k] - ref_b[k]) & 255`.
/// @domain cur: 0..=255, ref_b: 0..=255
#[inline]
pub fn sub_mod256_8(cur: &[i32; 8], ref_b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = (cur[k] - ref_b[k]) & 255;
    }
}

/// Branchless 8-lane modulo-256 residual reconstruction `(res[k] + ref_b[k]) & 255`.
/// @domain res: 0..=255, ref_b: 0..=255
#[inline]
pub fn add_mod256_8(res: &[i32; 8], ref_b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = (res[k] + ref_b[k]) & 255;
    }
}

/// Branchless 8-lane circular byte-delta L1 sum (`0..=1024`) over `cur` and `prev`.
/// @domain cur: 0..=255, prev: 0..=255
#[inline]
pub fn diff_abs_sum8(cur: &[i32; 8], prev: &[i32; 8], out: &mut [u32; 1]) {
    let mut acc = 0u32;
    for k in 0..8usize {
        let d = ((cur[k] - prev[k]) & 255) as u32;
        let neg = 256u32 - d;
        acc += d.min(neg);
    }
    out[0] = acc;
}

/// Branchless 8-lane 12-bit rANS decode step with in-place state refill (`L = 32768`).
///
/// Each `lut_entries[k]` packs `(freq - 1) << 20 | (slot_bias << 8) | sym`.
/// `syms_out[k]` receives `(need_refill << 8) | sym`.
/// @domain states: 0..=4294967295, lut_entries: 0..=4294967295, refill_words: 0..=4294967295
#[inline]
pub fn rans_renorm_step8(
    states: &mut [u32; 8],
    lut_entries: &[u32; 8],
    refill_words: &[u32; 8],
    syms_out: &mut [u32; 8],
) {
    for k in 0..8usize {
        let e = lut_entries[k];
        let freq = (e >> 20) + 1;
        let bias = (e >> 8) & 4095;
        let next = freq * (states[k] >> 12) + bias;
        let need = (next < 32_768) as u32;
        let refilled = (next << 16) | (refill_words[k] & 65_535);
        let mask = 0u32.wrapping_sub(need);
        states[k] = next ^ ((refilled ^ next) & mask);
        syms_out[k] = (need << 8) | (e & 255);
    }
}

/// Branchless 8-lane BWT LF-entry unpacker splitting 24-bit next pointers and 8-bit symbols.
/// @domain lf_entries: 0..=4294967295
#[inline]
pub fn bwt_lf_step8(lf_entries: &[u32; 8], ptrs: &mut [u32; 8], out_syms: &mut [u32; 8]) {
    for k in 0..8usize {
        let v = lf_entries[k];
        ptrs[k] = v & 0x00FF_FFFF;
        out_syms[k] = v >> 24;
    }
}
