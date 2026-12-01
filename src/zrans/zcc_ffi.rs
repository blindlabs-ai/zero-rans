#![cfg_attr(not(feature = "zero-cc-native"), forbid(unsafe_code))]
//! Batched 1,024-lane (`128` x 8-lane) accelerator bridge for [`super::kernels`].
//!
//! Default builds stay 100% `#![forbid(unsafe_code)]` and execute the pure-Rust kernels in
//! [`super::kernels`]. Opt-in `--features zero-cc-native` on `x86_64` Unix dispatches wide
//! `1,024`-lane batches to static `zero-cc` AVX2 kernels to amortize FFI call overhead.

#[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
use super::kernels::{
    add_mod256_8, bwt_lf_step8, diff_abs_sum8, paeth_pred8, rans_renorm_step8, sub_mod256_8,
};

/// Number of scalar lanes per amortized FFI batch (`128` blocks x `8` lanes).
pub const ZCC_BATCH_LANES: usize = 1024;
/// Number of 8-lane blocks per amortized FFI chunk.
pub const ZCC_BATCH_BLOCKS: usize = ZCC_BATCH_LANES / 8;

/// Returns `true` when static `zero-cc` native AVX2 batches are active at compile time.
#[inline]
#[must_use]
pub const fn has_zcc_native() -> bool {
    cfg!(all(feature = "zero-cc-native", target_arch = "x86_64", unix))
}

#[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
mod zcc_native {
    extern "C" {
        pub fn zero_cc_paeth_pred8_batch(
            w: *const i32,
            n: *const i32,
            nw: *const i32,
            out: *mut i32,
            count: usize,
        );
        pub fn zero_cc_sub_mod256_8_batch(
            cur: *const i32,
            ref_b: *const i32,
            out: *mut i32,
            count: usize,
        );
        pub fn zero_cc_add_mod256_8_batch(
            res: *const i32,
            ref_b: *const i32,
            out: *mut i32,
            count: usize,
        );
        pub fn zero_cc_diff_abs_sum8_batch(
            cur: *const i32,
            prev: *const i32,
            out: *mut u32,
            count: usize,
        );
        pub fn zero_cc_rans_renorm_step8_batch(
            states: *mut u32,
            lut_entries: *const u32,
            refill_words: *const u32,
            syms_out: *mut u32,
            count: usize,
        );
        pub fn zero_cc_bwt_lf_step8_batch(
            lf_entries: *const u32,
            ptrs: *mut u32,
            out_syms: *mut u32,
            count: usize,
        );
    }
}

/// Runs batched 8-lane Paeth prediction in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_paeth_pred8_batch(
    w: &[[i32; 8]],
    n: &[[i32; 8]],
    nw: &[[i32; 8]],
    out: &mut [[i32; 8]],
) {
    let len = w.len().min(n.len()).min(nw.len()).min(out.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_paeth_pred8_batch(
                w[off..].as_ptr().cast(),
                n[off..].as_ptr().cast(),
                nw[off..].as_ptr().cast(),
                out[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            paeth_pred8(&w[i], &n[i], &nw[i], &mut out[i]);
        }
        off += take;
    }
}

/// Runs batched 8-lane modulo-256 subtraction in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_sub_mod256_8_batch(cur: &[[i32; 8]], ref_b: &[[i32; 8]], out: &mut [[i32; 8]]) {
    let len = cur.len().min(ref_b.len()).min(out.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_sub_mod256_8_batch(
                cur[off..].as_ptr().cast(),
                ref_b[off..].as_ptr().cast(),
                out[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            sub_mod256_8(&cur[i], &ref_b[i], &mut out[i]);
        }
        off += take;
    }
}

/// Runs batched 8-lane modulo-256 addition in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_add_mod256_8_batch(res: &[[i32; 8]], ref_b: &[[i32; 8]], out: &mut [[i32; 8]]) {
    let len = res.len().min(ref_b.len()).min(out.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_add_mod256_8_batch(
                res[off..].as_ptr().cast(),
                ref_b[off..].as_ptr().cast(),
                out[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            add_mod256_8(&res[i], &ref_b[i], &mut out[i]);
        }
        off += take;
    }
}

/// Runs batched 8-lane circular byte-delta L1 sums in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_diff_abs_sum8_batch(cur: &[[i32; 8]], prev: &[[i32; 8]], out: &mut [[u32; 1]]) {
    let len = cur.len().min(prev.len()).min(out.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_diff_abs_sum8_batch(
                cur[off..].as_ptr().cast(),
                prev[off..].as_ptr().cast(),
                out[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            diff_abs_sum8(&cur[i], &prev[i], &mut out[i]);
        }
        off += take;
    }
}

/// Runs batched 8-lane rANS decode refill steps in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_rans_renorm_step8_batch(
    states: &mut [[u32; 8]],
    lut_entries: &[[u32; 8]],
    refill_words: &[[u32; 8]],
    syms_out: &mut [[u32; 8]],
) {
    let len = states
        .len()
        .min(lut_entries.len())
        .min(refill_words.len())
        .min(syms_out.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_rans_renorm_step8_batch(
                states[off..].as_mut_ptr().cast(),
                lut_entries[off..].as_ptr().cast(),
                refill_words[off..].as_ptr().cast(),
                syms_out[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            rans_renorm_step8(
                &mut states[i],
                &lut_entries[i],
                &refill_words[i],
                &mut syms_out[i],
            );
        }
        off += take;
    }
}

/// Runs batched 8-lane BWT LF-entry unpacking in `1,024`-lane (`128`-block) chunks.
#[inline]
pub fn run_bwt_lf_step8_batch(
    lf_entries: &[[u32; 8]],
    ptrs: &mut [[u32; 8]],
    out_syms: &mut [[u32; 8]],
) {
    let len = lf_entries.len().min(ptrs.len()).min(out_syms.len());
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(ZCC_BATCH_BLOCKS);
        #[cfg(all(feature = "zero-cc-native", target_arch = "x86_64", unix))]
        unsafe {
            zcc_native::zero_cc_bwt_lf_step8_batch(
                lf_entries[off..].as_ptr().cast(),
                ptrs[off..].as_mut_ptr().cast(),
                out_syms[off..].as_mut_ptr().cast(),
                take,
            );
        }
        #[cfg(not(all(feature = "zero-cc-native", target_arch = "x86_64", unix)))]
        for i in off..off + take {
            bwt_lf_step8(&lf_entries[i], &mut ptrs[i], &mut out_syms[i]);
        }
        off += take;
    }
}
