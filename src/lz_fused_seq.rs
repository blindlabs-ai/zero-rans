//! 1D half-`log2` / 2D pure-`log2` offset coding and adaptive 8/9/10-bit 3-lane fused rANS.
//!
//! 1D blocks (`use_2d_shell = false`) use 40-slot half-`log2` offset coding (`44` symbols:
//! `4` MTF repeat registers + `40` buckets covering `1..=1_048_576`) so the top offset
//! mantissa bit is entropy-coded inside the contiguous L1D-resident `8`/`9`/`10`-bit rANS
//! LUT bank (`7 KiB` / `14 KiB` / `28 KiB < 32 KiB`). 2D blocks (`use_2d_shell = true`)
//! pair the 32-entry 2D shell with 24-slot pure-`log2` (`60` symbols <= `MAX_SEQ_SYMS = 64`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::rans8::{
    finish_shared_stream, parse_shared_stream, rans_enc_step_scalar, refill_checked_u16,
    verify_terminal_shared, EncSym, MAX_STAGE_WORDS, RANS_L,
};
use crate::socket_lz2d::{
    active_rep_offsets, initial_reps, RawBitReader, RawBitWriter, LL_EXACT_MAX, ML_CODE_NONE,
    ML_EXACT_MAX, NUM_LL_CODES, NUM_ML_CODES, OFF_CODE_1D_BASE,
};
use crate::wire::{write_varint_u32, Error, Reader, Result};

/// Maximum scale precision (`10` bits -> `1024`-slot LUTs) for 3-lane fused sequence rANS.
pub(crate) const FUSED_SEQ_BITS: u32 = 10;
/// Maximum normalization sum (`1024`) for fused sequence rANS tables.
pub(crate) const FUSED_SEQ_TOTAL: u32 = 1 << FUSED_SEQ_BITS;
/// Maximum LUT slots per decode table (`1024`; active stride is `256`/`512`/`1024`).
pub(crate) const FUSED_SEQ_LUT_LEN: usize = FUSED_SEQ_TOTAL as usize;
/// Maximum symbol alphabet size supported by fused sequence tables (`<= 64`).
pub(crate) const MAX_SEQ_SYMS: usize = 64;
/// Maximum active tables (`1 ll + 2 ml + 4 oc = 7`, `<= 28 KiB` L1D-resident).
pub(crate) const FUSED_SEQ_MAX_TABLES: usize = 7;
/// Total `u32` slots in the flat contiguous LUT bank (`7 * 1024 = 7168`, `28 KiB`).
pub(crate) const FUSED_SEQ_BANK_LEN: usize = FUSED_SEQ_MAX_TABLES * FUSED_SEQ_LUT_LEN;

const FUSED_MIN_BITS: u32 = 8;
const FUSED_MAX_BITS: u32 = 10;
const OC_NUM_CTXS: usize = 8;
const OC_MAX_CLUSTERS: usize = 4;
const RICE_Q_CAP: u32 = 6;

/// First non-repeat 1D offset symbol (`0..4` are repeat slots).
pub(crate) const LOG2_OFF_1D_BASE: u8 = OFF_CODE_1D_BASE;
/// Number of pure-`log2` 1D offset codes (`4` repeat slots + `24` power-of-two buckets).
pub(crate) const NUM_LOG2_OFF_CODES: usize = 28;
/// Number of 1D half-`log2` offset codes (`4` repeat slots + `40` half-`log2` buckets).
pub(crate) const NUM_HALF_LOG2_1D_OFF_CODES: usize = 44;
/// Symbol bit width for 1D half-`log2` offset codes (`2^6 = 64 >= 44`).
pub(crate) const HALF_LOG2_OFF_1D_SYM_BITS: u8 = 6;

/// First non-repeat, non-shell 2D pure-`log2` offset symbol (`4` reps + `32` 2D shell).
pub(crate) const LOG2_OFF_2D_BASE: u8 = 36;
/// Number of 2D pure-`log2` offset codes (`36 + 24 = 60 <= 64`).
pub(crate) const NUM_LOG2_2D_OFF_CODES: usize = 60;
/// Symbol bit width for 2D pure-`log2` offset codes (`2^6 = 64 >= 60`).
pub(crate) const LOG2_OFF_2D_SYM_BITS: u8 = 6;

const LOG2_MAX_EXTRA_BITS: u32 = 23;

/// Encode a 1D match offset (`1..=16_777_215`) into pure-`log2` `(off_code, extra_val, nbits)`.
///
/// Maps `offset >= 1` to `off_code = 4 + floor(log2(offset))` in `4..28`, with
/// `nbits = floor(log2(offset))` in `0..=23` and `extra_val = offset - (1 << nbits)`.
/// @domain offset: 1..=16777215
#[inline]
pub(crate) const fn offset_to_log2(offset: usize) -> (u8, u64, u8) {
    if offset <= 1 {
        return (LOG2_OFF_1D_BASE, 0, 0);
    }
    let msb = (usize::BITS - 1) - offset.leading_zeros();
    let extra_bits = if msb > LOG2_MAX_EXTRA_BITS {
        LOG2_MAX_EXTRA_BITS
    } else {
        msb
    };
    let base = 1usize << extra_bits;
    let extra_val = ((offset - base) & (base - 1)) as u64;
    (LOG2_OFF_1D_BASE + (extra_bits as u8), extra_val, extra_bits as u8)
}

/// Decode a pure-`log2` 1D offset code (`4..28`) into `(base_offset, num_extra_bits)`.
///
/// Returns `(1 << (code - 4), code - 4)` for `code` in `4..28`, or `(0, 0)` outside that range.
/// @domain code: 4..=27
#[inline]
pub(crate) const fn log2_to_offset_base(code: u8) -> (usize, u8) {
    if code < LOG2_OFF_1D_BASE || (code as usize) >= NUM_LOG2_OFF_CODES {
        return (0, 0);
    }
    let extra_bits = code - LOG2_OFF_1D_BASE;
    (1usize << extra_bits, extra_bits)
}

/// 64-entry branchless decode LUT `(base, extra_bits)` for 1D half-`log2` codes `4..44`.
const OC_1D_HALF_LUTS: ([u32; MAX_SEQ_SYMS], [u8; MAX_SEQ_SYMS]) = (
    [
    0, 0, 0, 0, 1, 2, 3, 4, 5, 7,
    9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577, 32769, 49153, 65537, 98305, 131073, 196609,
    262145, 393217, 524289, 786433, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
    ],
    [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4,
    5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
);

/// 64-entry branchless decode LUT `(base, extra_bits)` for 2D pure-`log2` codes `36..60`.
const OC_2D_LOG2_LUTS: ([u32; MAX_SEQ_SYMS], [u8; MAX_SEQ_SYMS]) = (
    [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 2, 4, 8,
    16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
    16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608,
    0, 0, 0, 0,
    ],
    [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 0, 0, 0, 0,
    ],
);

/// Exact precomputed `round(log2(i) * 65536)` table for `i in 0..=1024` (`0` runtime float ops).
const LOG2_Q16: [u32; FUSED_SEQ_LUT_LEN + 1] = [
    0, 0, 65536, 103872, 131072, 152170, 169408, 183983, 196608, 207744, 217706, 226717,
    234944, 242512, 249519, 256042, 262144, 267876, 273280, 278392, 283242, 287855, 292253, 296456,
    300480, 304340, 308048, 311616, 315055, 318373, 321578, 324678, 327680, 330589, 333412, 336153,
    338816, 341407, 343928, 346384, 348778, 351113, 353391, 355616, 357789, 359914, 361992, 364026,
    366016, 367966, 369876, 371748, 373584, 375385, 377152, 378887, 380591, 382264, 383909, 385525,
    387114, 388677, 390214, 391727, 393216, 394682, 396125, 397547, 398948, 400328, 401689, 403030,
    404352, 405656, 406943, 408212, 409464, 410700, 411920, 413125, 414314, 415488, 416649, 417795,
    418927, 420046, 421152, 422245, 423325, 424394, 425450, 426495, 427528, 428550, 429562, 430562,
    431552, 432532, 433502, 434462, 435412, 436353, 437284, 438206, 439120, 440025, 440921, 441809,
    442688, 443560, 444423, 445279, 446127, 446967, 447800, 448626, 449445, 450256, 451061, 451859,
    452650, 453435, 454213, 454985, 455750, 456510, 457263, 458010, 458752, 459488, 460218, 460942,
    461661, 462375, 463083, 463786, 464484, 465177, 465864, 466547, 467225, 467898, 468566, 469229,
    469888, 470543, 471192, 471838, 472479, 473115, 473748, 474376, 475000, 475620, 476236, 476848,
    477456, 478060, 478661, 479257, 479850, 480439, 481024, 481606, 482185, 482759, 483331, 483898,
    484463, 485024, 485582, 486136, 486688, 487236, 487781, 488323, 488861, 489397, 489930, 490459,
    490986, 491510, 492031, 492549, 493064, 493577, 494086, 494593, 495098, 495599, 496098, 496594,
    497088, 497579, 498068, 498554, 499038, 499519, 499998, 500474, 500948, 501419, 501889, 502355,
    502820, 503282, 503742, 504200, 504656, 505109, 505561, 506010, 506457, 506902, 507345, 507786,
    508224, 508661, 509096, 509528, 509959, 510388, 510815, 511240, 511663, 512084, 512503, 512921,
    513336, 513750, 514162, 514572, 514981, 515387, 515792, 516195, 516597, 516997, 517395, 517791,
    518186, 518579, 518971, 519361, 519749, 520136, 520521, 520904, 521286, 521667, 522046, 522423,
    522799, 523173, 523546, 523918, 524288, 524657, 525024, 525390, 525754, 526117, 526478, 526839,
    527197, 527555, 527911, 528266, 528619, 528971, 529322, 529672, 530020, 530367, 530713, 531057,
    531400, 531742, 532083, 532422, 532761, 533098, 533434, 533768, 534102, 534434, 534765, 535095,
    535424, 535752, 536079, 536404, 536728, 537052, 537374, 537695, 538015, 538334, 538651, 538968,
    539284, 539598, 539912, 540225, 540536, 540847, 541156, 541465, 541772, 542079, 542384, 542689,
    542992, 543295, 543596, 543897, 544197, 544495, 544793, 545090, 545386, 545681, 545975, 546268,
    546560, 546852, 547142, 547432, 547721, 548008, 548295, 548581, 548867, 549151, 549434, 549717,
    549999, 550280, 550560, 550839, 551118, 551396, 551672, 551948, 552224, 552498, 552772, 553045,
    553317, 553588, 553859, 554128, 554397, 554666, 554933, 555200, 555466, 555731, 555995, 556259,
    556522, 556784, 557046, 557307, 557567, 557826, 558085, 558343, 558600, 558857, 559113, 559368,
    559622, 559876, 560129, 560382, 560634, 560885, 561135, 561385, 561634, 561883, 562130, 562378,
    562624, 562870, 563115, 563360, 563604, 563847, 564090, 564332, 564574, 564815, 565055, 565294,
    565534, 565772, 566010, 566247, 566484, 566720, 566955, 567190, 567425, 567658, 567891, 568124,
    568356, 568588, 568818, 569049, 569278, 569508, 569736, 569964, 570192, 570419, 570645, 570871,
    571097, 571322, 571546, 571770, 571993, 572216, 572438, 572660, 572881, 573101, 573322, 573541,
    573760, 573979, 574197, 574415, 574632, 574848, 575064, 575280, 575495, 575710, 575924, 576138,
    576351, 576564, 576776, 576988, 577199, 577410, 577620, 577830, 578039, 578248, 578457, 578665,
    578872, 579079, 579286, 579492, 579698, 579903, 580108, 580313, 580517, 580720, 580923, 581126,
    581328, 581530, 581731, 581932, 582133, 582333, 582533, 582732, 582931, 583129, 583327, 583525,
    583722, 583919, 584115, 584311, 584507, 584702, 584897, 585091, 585285, 585478, 585672, 585864,
    586057, 586249, 586440, 586631, 586822, 587013, 587203, 587392, 587582, 587771, 587959, 588147,
    588335, 588522, 588709, 588896, 589082, 589268, 589454, 589639, 589824, 590008, 590193, 590376,
    590560, 590743, 590926, 591108, 591290, 591472, 591653, 591834, 592014, 592195, 592375, 592554,
    592733, 592912, 593091, 593269, 593447, 593625, 593802, 593979, 594155, 594331, 594507, 594683,
    594858, 595033, 595208, 595382, 595556, 595730, 595903, 596076, 596249, 596421, 596593, 596765,
    596936, 597107, 597278, 597449, 597619, 597789, 597958, 598128, 598297, 598465, 598634, 598802,
    598970, 599137, 599304, 599471, 599638, 599804, 599970, 600136, 600301, 600466, 600631, 600796,
    600960, 601124, 601288, 601451, 601615, 601777, 601940, 602102, 602264, 602426, 602588, 602749,
    602910, 603070, 603231, 603391, 603551, 603710, 603870, 604029, 604187, 604346, 604504, 604662,
    604820, 604977, 605134, 605291, 605448, 605605, 605761, 605917, 606072, 606228, 606383, 606538,
    606692, 606847, 607001, 607155, 607308, 607461, 607615, 607767, 607920, 608072, 608225, 608376,
    608528, 608680, 608831, 608982, 609132, 609283, 609433, 609583, 609733, 609882, 610031, 610180,
    610329, 610478, 610626, 610774, 610922, 611069, 611217, 611364, 611511, 611658, 611804, 611950,
    612096, 612242, 612388, 612533, 612678, 612823, 612968, 613112, 613257, 613401, 613544, 613688,
    613831, 613974, 614117, 614260, 614403, 614545, 614687, 614829, 614970, 615112, 615253, 615394,
    615535, 615676, 615816, 615956, 616096, 616236, 616375, 616515, 616654, 616793, 616932, 617070,
    617208, 617347, 617484, 617622, 617760, 617897, 618034, 618171, 618308, 618444, 618581, 618717,
    618853, 618988, 619124, 619259, 619395, 619530, 619664, 619799, 619933, 620068, 620202, 620335,
    620469, 620602, 620736, 620869, 621002, 621134, 621267, 621399, 621531, 621663, 621795, 621927,
    622058, 622189, 622320, 622451, 622582, 622712, 622843, 622973, 623103, 623233, 623362, 623492,
    623621, 623750, 623879, 624008, 624136, 624265, 624393, 624521, 624649, 624776, 624904, 625031,
    625158, 625285, 625412, 625539, 625665, 625792, 625918, 626044, 626170, 626295, 626421, 626546,
    626671, 626796, 626921, 627046, 627170, 627294, 627419, 627543, 627666, 627790, 627914, 628037,
    628160, 628283, 628406, 628529, 628651, 628774, 628896, 629018, 629140, 629262, 629383, 629505,
    629626, 629747, 629868, 629989, 630110, 630230, 630351, 630471, 630591, 630711, 630830, 630950,
    631070, 631189, 631308, 631427, 631546, 631665, 631783, 631901, 632020, 632138, 632256, 632374,
    632491, 632609, 632726, 632843, 632961, 633077, 633194, 633311, 633427, 633544, 633660, 633776,
    633892, 634008, 634124, 634239, 634354, 634470, 634585, 634700, 634814, 634929, 635044, 635158,
    635272, 635386, 635500, 635614, 635728, 635842, 635955, 636068, 636181, 636295, 636407, 636520,
    636633, 636745, 636858, 636970, 637082, 637194, 637306, 637417, 637529, 637640, 637752, 637863,
    637974, 638085, 638196, 638306, 638417, 638527, 638637, 638748, 638858, 638967, 639077, 639187,
    639296, 639406, 639515, 639624, 639733, 639842, 639951, 640059, 640168, 640276, 640384, 640492,
    640600, 640708, 640816, 640924, 641031, 641139, 641246, 641353, 641460, 641567, 641674, 641780,
    641887, 641993, 642100, 642206, 642312, 642418, 642524, 642629, 642735, 642840, 642946, 643051,
    643156, 643261, 643366, 643471, 643575, 643680, 643784, 643888, 643993, 644097, 644201, 644305,
    644408, 644512, 644615, 644719, 644822, 644925, 645028, 645131, 645234, 645337, 645439, 645542,
    645644, 645746, 645849, 645951, 646053, 646154, 646256, 646358, 646459, 646561, 646662, 646763,
    646864, 646965, 647066, 647167, 647267, 647368, 647468, 647569, 647669, 647769, 647869, 647969,
    648069, 648168, 648268, 648367, 648467, 648566, 648665, 648764, 648863, 648962, 649061, 649159,
    649258, 649356, 649455, 649553, 649651, 649749, 649847, 649945, 650043, 650140, 650238, 650335,
    650433, 650530, 650627, 650724, 650821, 650918, 651014, 651111, 651208, 651304, 651400, 651496,
    651593, 651689, 651785, 651880, 651976, 652072, 652167, 652263, 652358, 652453, 652549, 652644,
    652739, 652834, 652928, 653023, 653118, 653212, 653307, 653401, 653495, 653589, 653683, 653777,
    653871, 653965, 654058, 654152, 654245, 654339, 654432, 654525, 654618, 654711, 654804, 654897,
    654990, 655083, 655175, 655268, 655360,
];

/// Minimum bit width required to represent integers in `0..=max_val`.
/// @domain max_val: 0..=65535
#[inline]
const fn bit_width_u32(max_val: u32) -> u8 {
    if max_val == 0 {
        0
    } else {
        (32 - max_val.leading_zeros()) as u8
    }
}

/// EMA-adapted Rice parameter `k` in `0..=6` from previous frequency residual `prev_v`.
/// @domain prev_v: 0..=1024
#[inline]
const fn rice_ema_k(prev_v: u32) -> u8 {
    let pred = (prev_v + 1) >> 1;
    let w = bit_width_u32(pred);
    if w > 6 {
        6
    } else {
        w
    }
}

/// Exact bit cost of one capped bounded Rice frequency `f` in `1..=(max_v + 1)` with `q_cap = 6`.
/// @domain f: 1..=1024, max_v: 0..=1023, k: 0..=6
#[inline]
const fn fused_freq_bits(f: u16, max_v: u32, k: u8) -> u32 {
    if max_v == 0 {
        return 0;
    }
    let ks = if k > 6 { 6u32 } else { k as u32 };
    let flat = bit_width_u32(max_v) as u32;
    if ks >= flat {
        return flat;
    }
    let v = if f > 0 { (f as u32).wrapping_sub(1) } else { 0u32 };
    let max_q = max_v >> ks;
    let cap = if max_q < RICE_Q_CAP { max_q } else { RICE_Q_CAP };
    let q = v >> ks;
    if q < cap {
        q.wrapping_add(1).wrapping_add(ks)
    } else {
        let esc_base = cap << ks;
        let esc_rem = if max_v > esc_base { max_v.wrapping_sub(esc_base) } else { 0u32 };
        cap.wrapping_add(bit_width_u32(esc_rem) as u32)
    }
}

/// Offset context index `(ml.min(3), ll == 0)` in `0..8`.
/// @domain ml: 0..=63, ll: 0..=63
#[inline(always)]
const fn oc_context_idx(ml: u8, ll: u8) -> usize {
    let m = if ml < 3 { ml as usize } else { 3usize };
    let z = if ll == 0 { 1usize } else { 0usize };
    (m << 1) | z
}

/// Map-header bit overhead for `n_cl` clusters over `k_ctxs` contexts (`0` / `K` / `2*K` bits).
/// @domain n_cl: 0..=8, k_ctxs: 1..=8
#[inline]
const fn map_overhead_bits(n_cl: u32, k_ctxs: u32) -> u32 {
    if k_ctxs <= 2 || n_cl <= 1 {
        0
    } else if n_cl == 2 {
        k_ctxs
    } else {
        k_ctxs << 1
    }
}

/// 16-lane AVX2-clean histogram addition kernel (`spills == 0`).
#[inline]
fn add_hist_16(a: &[u32; 16], b: &[u32; 16], dst: &mut [u32; 16]) {
    for k in 0..16usize {
        dst[k] = a[k].wrapping_add(b[k]);
    }
}

/// Copy a 16-lane tile starting at `off` from a 64-symbol histogram.
#[inline]
fn tile16(src: &[u32; MAX_SEQ_SYMS], off: usize) -> [u32; 16] {
    let mut out = [0u32; 16];
    out.copy_from_slice(&src[off..off + 16]);
    out
}

/// Complete elementwise sum of two 64-symbol histograms given precomputed first 16 lanes `td0`.
#[inline]
fn add_hist_tail48(
    a: &[u32; MAX_SEQ_SYMS],
    b: &[u32; MAX_SEQ_SYMS],
    td0: &[u32; 16],
    dst: &mut [u32; MAX_SEQ_SYMS],
) {
    dst[..16].copy_from_slice(td0);
    let mut base = 16usize;
    while base < MAX_SEQ_SYMS {
        let mut td = [0u32; 16];
        add_hist_16(&tile16(a, base), &tile16(b, base), &mut td);
        dst[base..base + 16].copy_from_slice(&td);
        base += 16;
    }
}

/// 16-lane AVX2-clean packed LUT slot writer (`spills == 0`).
/// @domain bias0: 0..=1008
#[inline]
fn pack_lut_16(dst: &mut [u32; 16], base: u32, bias0: u32) {
    for k in 0..16usize {
        dst[k] = base | (bias0.wrapping_add(k as u32) << 8);
    }
}

/// 4-lane active-count and total-count histogram scan kernel (`spills == 0`).
/// Caller zero-pads lanes beyond `max_sym`.
/// @domain counts: 0..=16777215, base: 0..=60
#[inline]
fn hist_scan_stats4_core(counts: &[u32; 4], base: u32, acc: &mut [u64; 3]) {
    let mut total = acc[0];
    let mut active = acc[1];
    let mut only_sym = acc[2];
    for k in 0..4usize {
        let c = counts[k];
        let nz = c > 0;
        total = total.wrapping_add(c as u64);
        active = active.wrapping_add(if nz { 1u64 } else { 0u64 });
        only_sym = if nz { (base + (k as u32)) as u64 } else { only_sym };
    }
    acc[0] = total;
    acc[1] = active;
    acc[2] = only_sym;
}

/// Complete active-range and total-count scan of `counts[start..max_sym]` into `acc`.
#[inline]
fn hist_scan_stats_from(
    counts: &[u32; MAX_SEQ_SYMS],
    start: usize,
    max_sym: usize,
    mut acc: [u64; 3],
) -> (u64, usize, usize) {
    let limit = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym };
    let mut base = start;
    while base < limit {
        let take = (limit - base).min(4);
        let mut tile = [0u32; 4];
        tile[..take].copy_from_slice(&counts[base..base + take]);
        hist_scan_stats4_core(&tile, base as u32, &mut acc);
        base += 4;
    }
    (acc[0], acc[1] as usize, acc[2] as usize)
}

/// Branchless active-range and total-count scan of `counts[..max_sym]`.
/// @domain max_sym: 1..=64
#[inline]
fn hist_scan_stats(counts: &[u32; MAX_SEQ_SYMS], max_sym: usize) -> (u64, usize, usize) {
    hist_scan_stats_from(counts, 0, max_sym, [0u64; 3])
}

/// 4-lane initial proportional scaling kernel (`spills == 0`).
/// Caller zero-pads lanes beyond `max_sym`.
/// @domain counts: 0..=16777215, scale: 0..=4398046511104
#[inline]
fn norm_init_pass4_core(
    counts: &[u32; 4],
    scale: u64,
    freqs_out: &mut [u16; 4],
    sum_out: &mut [u32; 1],
) {
    let mut sum = sum_out[0];
    for k in 0..4usize {
        let c = counts[k];
        let est = (((c as u64).wrapping_mul(scale).wrapping_add(2147483648u64)) >> 32) as u32;
        let f_cap = if est > 1024u32 {
            1024u32
        } else if est < 1u32 {
            1u32
        } else {
            est
        };
        let f = if c > 0 { f_cap } else { 0u32 };
        freqs_out[k] = f as u16;
        sum = sum.wrapping_add(f);
    }
    sum_out[0] = sum;
}

/// Branchless initial proportional scaling pass (`u64` exact: `c <= total` => `c * scale <= 2^42`).
/// @domain max_sym: 1..=64
#[inline]
fn norm_init_pass(
    counts: &[u32; MAX_SEQ_SYMS],
    freqs: &mut [u16; MAX_SEQ_SYMS],
    max_sym: usize,
    scale: u64,
) -> u32 {
    let limit = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym };
    let mut sum_out = [0u32; 1];
    let mut ftile = [0u16; 4];
    let mut base = 0usize;
    while base < limit {
        let take = (limit - base).min(4);
        let mut ctile = [0u32; 4];
        ctile[..take].copy_from_slice(&counts[base..base + take]);
        norm_init_pass4_core(&ctile, scale, &mut ftile, &mut sum_out);
        freqs[base..base + take].copy_from_slice(&ftile[..take]);
        base += 4;
    }
    sum_out[0]
}

/// 2-lane KL-optimal increment target selection kernel (`spills == 0`).
/// `best = [(best_idx << 16) | best_d, best_c]` (`best_d == 0` means no candidate yet).
/// @domain counts: 0..=4294967295, freqs: 0..=1024, base: 0..=62
#[inline]
fn norm_pick_inc2_core(
    counts: &[u32; 2],
    freqs: &[u16; 2],
    base: u32,
    best: &mut [u64; 2],
) {
    let mut best_pd = best[0];
    let mut best_c = best[1] & 0xFFFF_FFFFu64;
    for k in 0..2usize {
        let f_raw = freqs[k] as u32;
        let f = if f_raw > 1024u32 { 1024u32 } else { f_raw };
        let c = counts[k] as u64;
        let d = ((f << 1) | 1u32) as u64;
        let best_d = best_pd & 0xFFFFu64;
        let take = f > 0 && (best_d == 0 || c.wrapping_mul(best_d) > best_c.wrapping_mul(d));
        let cand_pd = (((base.wrapping_add(k as u32)) as u64) << 16) | d;
        best_pd = if take { cand_pd } else { best_pd };
        best_c = if take { c } else { best_c };
    }
    best[0] = best_pd;
    best[1] = best_c;
}

/// 2-lane KL-optimal decrement target selection kernel (`spills == 0`).
/// `best = [(best_idx << 16) | best_d, best_c]` (`best_d == 0` means no candidate yet).
/// @domain counts: 0..=4294967295, freqs: 0..=1024, base: 0..=62
#[inline]
fn norm_pick_dec2_core(
    counts: &[u32; 2],
    freqs: &[u16; 2],
    base: u32,
    best: &mut [u64; 2],
) {
    let mut best_pd = best[0];
    let mut best_c = best[1] & 0xFFFF_FFFFu64;
    for k in 0..2usize {
        let f_raw = freqs[k] as u32;
        let f = if f_raw > 1024u32 { 1024u32 } else { f_raw };
        let f_safe = if f > 1u32 { f } else { 1u32 };
        let c = counts[k] as u64;
        let d = ((f_safe << 1).wrapping_sub(1)) as u64;
        let best_d = best_pd & 0xFFFFu64;
        let take = f > 1 && (best_d == 0 || c.wrapping_mul(best_d) < best_c.wrapping_mul(d));
        let cand_pd = (((base.wrapping_add(k as u32)) as u64) << 16) | d;
        best_pd = if take { cand_pd } else { best_pd };
        best_c = if take { c } else { best_c };
    }
    best[0] = best_pd;
    best[1] = best_c;
}

/// Branchless KL-optimal increment (`is_inc`) or decrement target selection from `start..max_sym`.
/// @domain max_sym: 1..=64
#[inline]
fn norm_pick_adjust_from(
    counts: &[u32; MAX_SEQ_SYMS],
    freqs: &[u16; MAX_SEQ_SYMS],
    start: usize,
    max_sym: usize,
    is_inc: bool,
    mut best: [u64; 2],
) -> usize {
    let limit = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym };
    let mut base = start;
    while base < limit {
        let take = (limit - base).min(2);
        let (mut ctile, mut ftile) = ([0u32; 2], [0u16; 2]);
        ctile[..take].copy_from_slice(&counts[base..base + take]);
        ftile[..take].copy_from_slice(&freqs[base..base + take]);
        if is_inc {
            norm_pick_inc2_core(&ctile, &ftile, base as u32, &mut best);
        } else {
            norm_pick_dec2_core(&ctile, &ftile, base as u32, &mut best);
        }
        base += 2;
    }
    (best[0] >> 16) as usize
}

/// 8-lane non-zero frequency bitmask kernel (`spills == 0`).
/// @domain freqs: 0..=1024, base: 0..=56, limit: 1..=64
#[inline]
fn active_mask8_core(freqs: &[u16; 8], base: u32, limit: u32, out_mask: &mut [u32; 1]) {
    let mut mask = 0u32;
    let mut bit = 1u32;
    for k in 0..8usize {
        let in_rng = (base + (k as u32)) < limit;
        let nz = in_rng && freqs[k] > 0;
        mask |= if nz { bit } else { 0u32 };
        bit = bit.wrapping_add(bit);
    }
    out_mask[0] = mask;
}

#[inline]
fn push_active_lane(
    syms: &mut [u8; MAX_SEQ_SYMS],
    active: &mut usize,
    sym: usize,
    mask: u32,
    bit: u32,
) {
    if (mask & bit) != 0 && *active < MAX_SEQ_SYMS {
        syms[*active] = sym as u8;
        *active += 1;
    }
}

/// Collect active symbols in ascending order into `syms[..active]`.
/// @domain max_sym: 1..=64
#[inline]
fn collect_active_syms(
    freqs: &[u16; MAX_SEQ_SYMS],
    max_sym: usize,
    syms: &mut [u8; MAX_SEQ_SYMS],
) -> usize {
    let limit = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym } as u32;
    let mut active = 0usize;
    let mut ftile = [0u16; 8];
    let mut mask_out = [0u32; 1];
    let mut base = 0usize;
    while base < MAX_SEQ_SYMS {
        ftile.copy_from_slice(&freqs[base..base + 8]);
        active_mask8_core(&ftile, base as u32, limit, &mut mask_out);
        let m = mask_out[0];
        if m != 0 {
            push_active_lane(syms, &mut active, base, m, 1);
            push_active_lane(syms, &mut active, base + 1, m, 2);
            push_active_lane(syms, &mut active, base + 2, m, 4);
            push_active_lane(syms, &mut active, base + 3, m, 8);
            push_active_lane(syms, &mut active, base + 4, m, 16);
            push_active_lane(syms, &mut active, base + 5, m, 32);
            push_active_lane(syms, &mut active, base + 6, m, 64);
            push_active_lane(syms, &mut active, base + 7, m, 128);
        }
        base += 8;
    }
    active
}

/// Populate remaining `count - start_bias` packed rANS LUT slots starting at `cum + start_bias`.
#[inline]
fn fill_lut_slots_from(
    dst: &mut [u32],
    cum: usize,
    base: u32,
    count: usize,
    mut bias: usize,
) {
    let mut tile = [0u32; 16];
    while bias + 16 <= count {
        pack_lut_16(&mut tile, base, bias as u32);
        dst[cum + bias..cum + bias + 16].copy_from_slice(&tile);
        bias += 16;
    }
    if bias < count {
        pack_lut_16(&mut tile, base, bias as u32);
        dst[cum + bias..cum + count].copy_from_slice(&tile[..count - bias]);
    }
}

/// Populate `freq` contiguous packed rANS LUT slots starting at `cum` for `sym`.
/// @domain cum: 0..=1023, sym: 0..=63, freq: 1..=1024, scale_bits: 8..=10
#[inline]
fn fill_lut_slots(
    dst: &mut [u32],
    cum: usize,
    sym: u32,
    freq: usize,
    scale_bits: u32,
) {
    let sb = if scale_bits < FUSED_MIN_BITS {
        FUSED_MIN_BITS
    } else if scale_bits > FUSED_MAX_BITS {
        FUSED_MAX_BITS
    } else {
        scale_bits
    };
    let f_m1 = freq.saturating_sub(1) as u32;
    let base = (sym & 0xFF) | (f_m1 << (8 + sb));
    let end = if cum.saturating_add(freq) > dst.len() { dst.len() } else { cum + freq };
    let count = end.saturating_sub(cum);
    fill_lut_slots_from(dst, cum, base, count, 0);
}

/// Alphabet and length-coding layout (`16 B`, exact 1/4 cache line) for fused sequences.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusedSeqLayout {
    /// Number of literal-length symbols (`1..=64`).
    pub(crate) num_ll_codes: u8,
    /// Bit width of literal-length symbol IDs (`<= 6`).
    pub(crate) ll_sym_bits: u8,
    /// Exact literal-length threshold before extra mantissa bits begin.
    pub(crate) ll_exact_max: u8,
    /// Number of match-length symbols including `ml_code_none` (`2..=64`).
    pub(crate) num_ml_codes: u8,
    /// Bit width of match-length symbol IDs (`<= 6`).
    pub(crate) ml_sym_bits: u8,
    /// Exact match-length threshold before extra mantissa bits begin.
    pub(crate) ml_exact_max: u8,
    /// Sentinel match-length symbol marking a trailing literal-only packet.
    pub(crate) ml_code_none: u8,
    /// Minimum match length bias added to decoded match lengths (typically `2`).
    pub(crate) ml_base: u8,
    /// When `true`, codes `4..36` address the 32-entry 2D shell and `36..60` are pure-`log2`.
    pub(crate) use_2d_shell: bool,
}

impl FusedSeqLayout {
    /// Standard `socket_lz2d` layout for 1D (`use_2d_shell = false`) or 2D (`true`).
    #[inline]
    pub(crate) const fn socket_lz2d(use_2d_shell: bool) -> Self {
        Self {
            num_ll_codes: NUM_LL_CODES as u8,
            ll_sym_bits: 6,
            ll_exact_max: LL_EXACT_MAX as u8,
            num_ml_codes: NUM_ML_CODES as u8,
            ml_sym_bits: 6,
            ml_exact_max: ML_EXACT_MAX as u8,
            ml_code_none: ML_CODE_NONE,
            ml_base: 2,
            use_2d_shell,
        }
    }

    /// Total offset symbol count (`44` for 1D half-`log2`, `60` for 2D shell + pure-`log2`).
    #[inline]
    pub(crate) const fn oc_max(self) -> usize {
        if self.use_2d_shell { NUM_LOG2_2D_OFF_CODES } else { NUM_HALF_LOG2_1D_OFF_CODES }
    }

    /// Bit width of offset symbol IDs (`6` for 1D half-`log2` and 2D).
    #[inline]
    pub(crate) const fn oc_sym_bits(self) -> u8 {
        if self.use_2d_shell { LOG2_OFF_2D_SYM_BITS } else { HALF_LOG2_OFF_1D_SYM_BITS }
    }

    fn validate(self) -> Result<()> {
        let n_ll = usize::from(self.num_ll_codes);
        let n_ml = usize::from(self.num_ml_codes);
        let ll_ok = n_ll >= 1
            && n_ll <= MAX_SEQ_SYMS
            && self.ll_sym_bits <= 6
            && n_ll <= (1usize << self.ll_sym_bits)
            && self.ll_exact_max >= 1
            && self.ll_exact_max <= self.num_ll_codes;
        let ml_ok = n_ml >= 2
            && n_ml <= MAX_SEQ_SYMS
            && self.ml_sym_bits <= 6
            && n_ml <= (1usize << self.ml_sym_bits)
            && self.ml_exact_max >= 1
            && self.ml_exact_max <= self.num_ml_codes
            && self.ml_code_none < self.num_ml_codes;
        if ll_ok && ml_ok { Ok(()) } else { Err(Error::InvalidParameter) }
    }
}

/// Cache-line-aligned flat LUT bank (`7 * 4 KiB = 28 KiB < 32 KiB` L1D).
/// Packed tightly at stride `1 << scale_bits` (`7 KiB` @ 8b, `14 KiB` @ 9b, `28 KiB` @ 10b)
/// so Zen 2 L1D suffers zero 4K-aliasing conflicts across tables.
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct FusedLutBank(pub(crate) [u32; FUSED_SEQ_BANK_LEN]);

/// Reusable zero-steady-state-allocation workspace for adaptive 8/9/10-bit fused sequence rANS.
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct FusedSeqArena {
    /// Contiguous packed decode LUT bank (`28 KiB`, allocated once in `new()`).
    pub(crate) luts: Box<FusedLutBank>,
    /// Reciprocal-division encoder tables (`7 * 64 * 32 B = 14 KiB`).
    pub(crate) enc: Box<[[EncSym; MAX_SEQ_SYMS]; FUSED_SEQ_MAX_TABLES]>,
    /// Reusable LIFO `u16` rANS word staging buffer.
    pub(crate) rans_words: Vec<u16>,
}

impl Default for FusedSeqArena {
    fn default() -> Self {
        Self::new()
    }
}

impl FusedSeqArena {
    /// Allocate a fresh cache-line-aligned fused sequence workspace without large stack frames.
    pub(crate) fn new() -> Self {
        let luts = Box::new(FusedLutBank([0u32; FUSED_SEQ_BANK_LEN]));
        let enc = Box::new([[EncSym::default(); MAX_SEQ_SYMS]; FUSED_SEQ_MAX_TABLES]);
        Self { luts, enc, rans_words: Vec::new() }
    }

    /// Clear active head LUT slice prior to table load so stale tables never leak across calls.
    #[inline]
    pub(crate) fn reset_luts(&mut self, lut_len: usize) {
        let n = if lut_len > FUSED_SEQ_LUT_LEN { FUSED_SEQ_LUT_LEN } else { lut_len };
        self.luts.0[..n].fill(0);
    }
}

/// Exact integer KL-optimal normalization of `counts[..max_sym]` to `1 << scale_bits`.
/// @domain max_sym: 1..=64, scale_bits: 8..=10
fn normalize_seq_counts(
    counts: &[u32; MAX_SEQ_SYMS],
    max_sym: usize,
    scale_bits: u32,
) -> [u16; MAX_SEQ_SYMS] {
    let sb = if scale_bits < FUSED_MIN_BITS {
        FUSED_MIN_BITS
    } else if scale_bits > FUSED_MAX_BITS {
        FUSED_MAX_BITS
    } else {
        scale_bits
    };
    let target = 1u32 << sb;
    let mut freqs = [0u16; MAX_SEQ_SYMS];
    let (total, active, only_sym) = hist_scan_stats(counts, max_sym);
    if active == 0 || total == 0 {
        return freqs;
    }
    if active == 1 {
        if only_sym < MAX_SEQ_SYMS {
            freqs[only_sym] = target as u16;
        }
        return freqs;
    }
    let scale = (u64::from(target) << 32) / total;
    let mut sum = norm_init_pass(counts, &mut freqs, max_sym, scale);
    let take0 = max_sym.min(2);
    let mut guard = 0u32;
    while sum < target && guard < 1024 {
        let mut best = [0u64, 0u64];
        let (mut c0, mut f0) = ([0u32; 2], [0u16; 2]);
        c0[..take0].copy_from_slice(&counts[..take0]);
        f0[..take0].copy_from_slice(&freqs[..take0]);
        norm_pick_inc2_core(&c0, &f0, 0, &mut best);
        let best_idx = norm_pick_adjust_from(counts, &freqs, 2, max_sym, true, best);
        if best_idx < MAX_SEQ_SYMS && freqs[best_idx] < u16::MAX {
            freqs[best_idx] += 1;
        }
        sum += 1;
        guard += 1;
    }
    guard = 0;
    while sum > target && guard < 65536 {
        let mut best = [0u64, 0u64];
        let (mut c0, mut f0) = ([0u32; 2], [0u16; 2]);
        c0[..take0].copy_from_slice(&counts[..take0]);
        f0[..take0].copy_from_slice(&freqs[..take0]);
        norm_pick_dec2_core(&c0, &f0, 0, &mut best);
        let best_idx = norm_pick_adjust_from(counts, &freqs, 2, max_sym, false, best);
        if best_idx < MAX_SEQ_SYMS && freqs[best_idx] > 0 {
            freqs[best_idx] -= 1;
        }
        sum -= 1;
        guard += 1;
    }
    freqs
}

/// Normalize `counts[..max_sym]` and populate reciprocal-division `EncSym` table in one step.
fn build_enc_table(
    counts: &[u32; MAX_SEQ_SYMS],
    max_sym: usize,
    scale_bits: u32,
    dst: &mut [EncSym; MAX_SEQ_SYMS],
) -> [u16; MAX_SEQ_SYMS] {
    let freqs = normalize_seq_counts(counts, max_sym, scale_bits);
    let _ = dst
        .iter_mut()
        .zip(freqs.iter())
        .take(max_sym)
        .fold(0u32, |cum, (slot, &f_u16)| {
            let freq = u32::from(f_u16);
            *slot = EncSym::from_freq_cum(freq, cum, scale_bits);
            cum + freq
        });
    freqs
}

/// Write one remaining-budget bounded prefix-coded frequency `f` in `1..=(max_v + 1)`.
/// Preserved verbatim for `lz_o1_rans.rs` wire compatibility.
pub(crate) fn write_bounded_freq(bw: &mut RawBitWriter<'_>, f: u16, max_v: u32) {
    if max_v == 0 {
        return;
    }
    let v = u32::from(f) - 1;
    if max_v == 1 {
        bw.write(v, 1);
        return;
    }
    if v == 0 {
        bw.write(0, 1);
    } else if max_v == 2 {
        bw.write(1 | ((v - 1) << 1), 2);
    } else if v <= 2 {
        bw.write(0b01 | ((v - 1) << 2), 3);
    } else if max_v <= 6 {
        bw.write(0b11, 2);
        bw.write(v - 3, bit_width_u32(max_v - 3));
    } else if v <= 6 {
        bw.write(0b011 | ((v - 3) << 3), 5);
    } else if max_v <= 22 {
        bw.write(0b111, 3);
        bw.write(v - 7, bit_width_u32(max_v - 7));
    } else if v <= 22 {
        bw.write(0b0111 | ((v - 7) << 4), 8);
    } else if max_v <= 86 {
        bw.write(0b1111, 4);
        bw.write(v - 23, bit_width_u32(max_v - 23));
    } else if v <= 86 {
        bw.write(0b01111 | ((v - 23) << 5), 11);
    } else {
        bw.write(0b11111, 5);
        bw.write(v - 87, bit_width_u32(max_v - 87));
    }
}

/// Read one remaining-budget bounded prefix-coded frequency `f` in `1..=(max_v + 1)`.
/// Preserved verbatim for `lz_o1_rans.rs` wire compatibility.
pub(crate) fn read_bounded_freq(br: &mut RawBitReader<'_>, max_v: u32) -> Result<u16> {
    let v = if max_v == 0 {
        0u32
    } else if max_v == 1 {
        br.read(1)?
    } else if br.read(1)? == 0 {
        0
    } else if max_v == 2 {
        1 + br.read(1)?
    } else if br.read(1)? == 0 {
        1 + br.read(1)?
    } else if max_v <= 6 {
        3 + br.read(bit_width_u32(max_v - 3))?
    } else if br.read(1)? == 0 {
        3 + br.read(2)?
    } else if max_v <= 22 {
        7 + br.read(bit_width_u32(max_v - 7))?
    } else if br.read(1)? == 0 {
        7 + br.read(4)?
    } else if max_v <= 86 {
        23 + br.read(bit_width_u32(max_v - 23))?
    } else if br.read(1)? == 0 {
        23 + br.read(6)?
    } else {
        87 + br.read(bit_width_u32(max_v - 87))?
    };
    if v > max_v {
        return Err(Error::CorruptProbabilityTable);
    }
    Ok((v as u16) + 1)
}

/// Write one capped bounded Rice frequency `f` in `1..=(max_v + 1)` (`q_cap = 6`).
fn write_fused_freq(bw: &mut RawBitWriter<'_>, f: u16, max_v: u32, k: u8) {
    if max_v == 0 {
        return;
    }
    let v = u32::from(f) - 1;
    let flat = bit_width_u32(max_v);
    if k >= flat {
        bw.write(v, flat);
        return;
    }
    let max_q = max_v >> k;
    let cap = if max_q < RICE_Q_CAP { max_q } else { RICE_Q_CAP };
    let q = v >> k;
    if q < cap {
        let prefix = (1u32 << q) - 1;
        let rem = v & ((1u32 << k) - 1);
        bw.write(prefix | (rem << (q + 1)), (q + 1) as u8 + k);
    } else {
        let esc_base = cap << k;
        let esc_bits = bit_width_u32(max_v - esc_base);
        bw.write((1u32 << cap) - 1, cap as u8);
        bw.write(v - esc_base, esc_bits);
    }
}

/// Read one capped bounded Rice frequency `f` in `1..=(max_v + 1)` (`q_cap = 6`).
fn read_fused_freq(br: &mut RawBitReader<'_>, max_v: u32, k: u8) -> Result<u16> {
    if max_v == 0 {
        return Ok(1);
    }
    let flat = bit_width_u32(max_v);
    if k >= flat {
        let v = br.read(flat)?;
        return if v > max_v { Err(Error::CorruptProbabilityTable) } else { Ok((v as u16) + 1) };
    }
    let max_q = max_v >> k;
    let cap = if max_q < RICE_Q_CAP { max_q } else { RICE_Q_CAP };
    let mut q = 0u32;
    while q < cap {
        if br.read(1)? == 0 {
            let rem = br.read(k)?;
            let v = (q << k) | rem;
            return if v > max_v {
                Err(Error::CorruptProbabilityTable)
            } else {
                Ok((v as u16) + 1)
            };
        }
        q += 1;
    }
    let esc_base = cap << k;
    let esc_bits = bit_width_u32(max_v - esc_base);
    let v = esc_base + br.read(esc_bits)?;
    if v > max_v { Err(Error::CorruptProbabilityTable) } else { Ok((v as u16) + 1) }
}

/// 2-lane Rice EMA `(sum, prev_v, left)` state update kernel (`spills == 0`).
/// `state = [sum, prev_v, left]`; `f2[j] == 0` is a no-op lane.
/// @domain f2: 0..=1024, state: 0..=1024
#[inline]
fn rice_ema_state2_core(f2: &[u16; 2], state: &mut [u32; 3]) {
    let mut sum = state[0];
    let mut prev_v = state[1];
    let mut left = state[2];
    for j in 0..2usize {
        let f_raw = f2[j] as u32;
        let f = if f_raw > 1024u32 { 1024u32 } else { f_raw };
        let nz = f > 0u32;
        let pv = if prev_v > 1024u32 { 1024u32 } else { prev_v };
        prev_v = if nz { pv.wrapping_add(f) >> 1 } else { prev_v };
        let ns = sum.wrapping_add(f);
        sum = if ns > 2048u32 { 2048u32 } else { ns };
        left = if nz && left > 0u32 { left.wrapping_sub(1) } else { left };
    }
    state[0] = sum;
    state[1] = prev_v;
    state[2] = left;
}

/// Exact serialized bit length of `freqs[..max_sym]` under `write_seq_table` (`lo+rice_ema`).
/// @domain max_sym: 1..=64, sym_bits: 1..=6, scale_bits: 8..=10
fn seq_table_header_bits(
    freqs: &[u16; MAX_SEQ_SYMS],
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
) -> u32 {
    let mut syms = [0u8; MAX_SEQ_SYMS];
    let active = collect_active_syms(freqs, max_sym, &mut syms);
    if active <= 1 || active > MAX_SEQ_SYMS {
        return 1u32.wrapping_add(u32::from(sym_bits));
    }
    let total = if scale_bits <= FUSED_MIN_BITS {
        256u32
    } else if scale_bits == 9 {
        512u32
    } else {
        1024u32
    };
    let ms = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym };
    let lo = usize::from(syms[0]) & (MAX_SEQ_SYMS - 1);
    let hi = usize::from(syms[active.wrapping_sub(1) & (MAX_SEQ_SYMS - 1)]) & (MAX_SEQ_SYMS - 1);
    let ms2 = if ms > 2 { ms.wrapping_sub(2) } else { 0usize };
    let hi_span = if ms2 > lo { ms2.wrapping_sub(lo) as u32 } else { 0u32 };
    let d_hl = if hi > lo { hi.wrapping_sub(lo) } else { 0usize };
    let span = if d_hl > 1 { d_hl.wrapping_sub(1) } else { 0usize };
    let mask_bits = if span == 0 {
        0u32
    } else if span == 1 || active == d_hl.wrapping_add(1) {
        1u32
    } else {
        1u32.wrapping_add(span as u32)
    };
    let mut bits = 1u32
        .wrapping_add(u32::from(sym_bits))
        .wrapping_add(u32::from(bit_width_u32(hi_span)))
        .wrapping_add(mask_bits);
    let act_raw = (active & 127) as u32;
    let div_act = if act_raw < 2 { 2u32 } else { act_raw };
    let init_q = total / div_act;
    let prev_v = if init_q > 0 { init_q.wrapping_sub(1) } else { 0u32 };
    let mut st = [0u32, prev_v, (active.wrapping_sub(1) & 63) as u32];
    for idx in 1..active {
        let f_raw = freqs[usize::from(syms[idx & 63]) & 63];
        let f = if f_raw == 0 { 1u16 } else if f_raw > 1024 { 1024u16 } else { f_raw };
        let sub_a = st[0].wrapping_add(st[2]).wrapping_add(1);
        let mv = if total > sub_a { total.wrapping_sub(sub_a) } else { 0u32 };
        let pv = if st[1] > 1024 { 1024u32 } else { st[1] };
        let nb = bits.wrapping_add(fused_freq_bits(f, mv, rice_ema_k(pv)));
        bits = if nb > 65535u32 { 65535u32 } else { nb };
        rice_ema_state2_core(&[f, 0], &mut st);
    }
    bits
}

/// 16-lane non-zero frequency bitmask packer for `write_seq_table` (`spills == 0`).
/// @domain f16: 0..=1024, take: 0..=16
#[inline]
fn pack_nz_bits16_core(f16: &[u16; 16], take: u32, out_bits: &mut [u32; 1]) {
    let t = take as usize;
    let mut mask = 0u32;
    for k in 0..16usize {
        let bit = if k < t && f16[k] > 0 { 1u32 } else { 0u32 };
        mask |= bit << (k as u32);
    }
    out_bits[0] = mask;
}

/// 16-lane `u8` contiguous symbol ramp `out[k] = start + k` (`spills == 0`).
/// @domain start: 0..=48
#[inline]
fn iota_u8_16_core(start: u8, out: &mut [u8; 16]) {
    for k in 0..16usize {
        out[k] = start.wrapping_add(k as u8);
    }
}

/// Write one compact `scale_bits` frequency table using free-`lo` + `is_contiguous` + `rice_ema`.
fn write_seq_table(
    bw: &mut RawBitWriter<'_>,
    freqs: &[u16; MAX_SEQ_SYMS],
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
) {
    let mut syms = [0u8; MAX_SEQ_SYMS];
    let active = collect_active_syms(freqs, max_sym, &mut syms);
    if active <= 1 {
        bw.write(1, 1);
        bw.write(if active == 1 { u32::from(syms[0]) } else { 0 }, sym_bits);
        return;
    }
    let total = 1u32 << scale_bits;
    let lo = usize::from(syms[0]);
    let hi = usize::from(syms[active - 1]);
    bw.write(0, 1);
    bw.write(lo as u32, sym_bits);
    bw.write((hi - lo - 1) as u32, bit_width_u32((max_sym - 2 - lo) as u32));
    let span = hi - lo - 1;
    if span == 1 {
        bw.write(u32::from(freqs[lo + 1] > 0), 1);
    } else if span >= 2 {
        let is_contig = active == hi - lo + 1;
        bw.write(u32::from(is_contig), 1);
        if !is_contig {
            let mut pos = lo + 1;
            let mut bits = [0u32; 1];
            while pos < hi {
                let take = (hi - pos).min(16);
                let mut f16 = [0u16; 16];
                f16[..take].copy_from_slice(&freqs[pos..pos + take]);
                pack_nz_bits16_core(&f16, take as u32, &mut bits);
                bw.write(bits[0], take as u8);
                pos += take;
            }
        }
    }
    let prev_v = (total / (active as u32)).saturating_sub(1);
    let mut st = [0u32, prev_v, (active - 1) as u32];
    for idx in 1..active {
        let f = freqs[usize::from(syms[idx])];
        let max_v = total - st[0] - st[2] - 1;
        write_fused_freq(bw, f, max_v, rice_ema_k(st[1]));
        rice_ema_state2_core(&[f, 0], &mut st);
    }
}

/// Read one `scale_bits` table (`lo+rice_ema`) and fill its `1 << scale_bits` slice in `dst`.
fn read_and_fill_lut(
    br: &mut RawBitReader<'_>,
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
    dst: &mut [u32],
) -> Result<()> {
    let total = 1u32 << scale_bits;
    let mut freqs = [0u16; MAX_SEQ_SYMS];
    if br.read(1)? != 0 {
        let s = br.read(sym_bits)? as usize;
        if s >= max_sym {
            return Err(Error::CorruptProbabilityTable);
        }
        fill_lut_slots(dst, 0, s as u32, total as usize, scale_bits);
        return Ok(());
    }
    if max_sym < 2 {
        return Err(Error::CorruptProbabilityTable);
    }
    let lo = br.read(sym_bits)? as usize;
    if lo + 1 >= max_sym {
        return Err(Error::CorruptProbabilityTable);
    }
    let hi = lo + 1 + (br.read(bit_width_u32((max_sym - 2 - lo) as u32))? as usize);
    if hi >= max_sym {
        return Err(Error::CorruptProbabilityTable);
    }
    let mut syms = [0u8; MAX_SEQ_SYMS];
    syms[0] = lo as u8;
    let mut cnt = 1usize;
    let span = hi - lo - 1;
    if span == 1 {
        if br.read(1)? != 0 {
            syms[cnt] = (lo + 1) as u8;
            cnt += 1;
        }
    } else if span >= 2 {
        if br.read(1)? != 0 {
            let mut pos = lo + 1;
            let mut ramp = [0u8; 16];
            while pos < hi {
                let take = (hi - pos).min(16);
                iota_u8_16_core(pos as u8, &mut ramp);
                syms[cnt..cnt + take].copy_from_slice(&ramp[..take]);
                cnt += take;
                pos += take;
            }
        } else {
            let mut pos = lo + 1;
            let mut ramp = [0u8; 16];
            while pos < hi {
                let take = (hi - pos).min(8);
                let mask = br.read(take as u8)?;
                iota_u8_16_core(pos as u8, &mut ramp);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[0]), mask, 1);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[1]), mask, 2);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[2]), mask, 4);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[3]), mask, 8);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[4]), mask, 16);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[5]), mask, 32);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[6]), mask, 64);
                push_active_lane(&mut syms, &mut cnt, usize::from(ramp[7]), mask, 128);
                pos += take;
            }
        }
    }
    syms[cnt] = hi as u8;
    cnt += 1;

    let init_prev = (total / (cnt as u32)).saturating_sub(1);
    let mut st = [0u32, init_prev, (cnt - 1) as u32];
    for idx in 1..cnt {
        let rem = total
            .checked_sub(st[0])
            .and_then(|r| r.checked_sub(st[2]))
            .ok_or(Error::CorruptProbabilityTable)?;
        if rem == 0 {
            return Err(Error::CorruptProbabilityTable);
        }
        let f = read_fused_freq(br, rem - 1, rice_ema_k(st[1]))?;
        freqs[usize::from(syms[idx])] = f;
        rice_ema_state2_core(&[f, 0], &mut st);
    }
    let first = total.checked_sub(st[0]).ok_or(Error::CorruptProbabilityTable)?;
    if first == 0 {
        return Err(Error::CorruptProbabilityTable);
    }
    freqs[lo] = first as u16;

    let sb = if scale_bits < FUSED_MIN_BITS {
        FUSED_MIN_BITS
    } else if scale_bits > FUSED_MAX_BITS {
        FUSED_MAX_BITS
    } else {
        scale_bits
    };
    let mut cum = 0usize;
    let mut tile = [0u32; 16];
    for &sym_b in &syms[..cnt] {
        let s = usize::from(sym_b);
        let f = usize::from(freqs[s]);
        let base = ((s as u32) & 0xFF) | ((f.saturating_sub(1) as u32) << (8 + sb));
        let end = if cum.saturating_add(f) > dst.len() { dst.len() } else { cum + f };
        let count = end.saturating_sub(cum);
        let first_n = count.min(16);
        pack_lut_16(&mut tile, base, 0);
        dst[cum..cum + first_n].copy_from_slice(&tile[..first_n]);
        if count > first_n {
            fill_lut_slots_from(dst, cum, base, count, first_n);
        }
        cum += f;
    }
    Ok(())
}

/// 8-lane Q16 code-bit cost accumulator (`spills == 0`).
/// @domain counts: 0..=16777215, log2_vals: 0..=655360, scale_q16: 524288..=655360
#[inline]
fn cluster_code_bits8_core(
    counts: &[u32; 8],
    log2_vals: &[u32; 8],
    scale_q16: u64,
    acc: &mut [u64; 1],
) {
    let mut code_q16 = acc[0];
    for k in 0..8usize {
        let c = counts[k] as u64;
        let lv = log2_vals[k] as u64;
        let cost = if scale_q16 > lv { scale_q16 - lv } else { 0u64 };
        let term = if c > 0 { c.wrapping_mul(cost) } else { 0u64 };
        code_q16 = code_q16.wrapping_add(term);
    }
    acc[0] = code_q16;
}

/// Exact Q16 bit cost of a quantized `scale_bits` table (`0` float ops, `0` divisions).
fn exact_cluster_bits_q16(
    counts: &[u32; MAX_SEQ_SYMS],
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
) -> u64 {
    let freqs = normalize_seq_counts(counts, max_sym, scale_bits);
    let hdr_q16 = u64::from(seq_table_header_bits(&freqs, max_sym, sym_bits, scale_bits)) << 16;
    let scale_q16 = u64::from(scale_bits) << 16;
    let limit = if max_sym > MAX_SEQ_SYMS { MAX_SEQ_SYMS } else { max_sym };
    let mut acc = [0u64; 1];
    let mut base = 0usize;
    while base < limit {
        let take = (limit - base).min(8);
        let mut c8 = [0u32; 8];
        let mut l8 = [0u32; 8];
        c8[..take].copy_from_slice(&counts[base..base + take]);
        if take > 0 { l8[0] = LOG2_Q16[usize::from(freqs[base]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 1 { l8[1] = LOG2_Q16[usize::from(freqs[base + 1]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 2 { l8[2] = LOG2_Q16[usize::from(freqs[base + 2]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 3 { l8[3] = LOG2_Q16[usize::from(freqs[base + 3]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 4 { l8[4] = LOG2_Q16[usize::from(freqs[base + 4]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 5 { l8[5] = LOG2_Q16[usize::from(freqs[base + 5]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 6 { l8[6] = LOG2_Q16[usize::from(freqs[base + 6]).min(FUSED_SEQ_LUT_LEN)]; }
        if take > 7 { l8[7] = LOG2_Q16[usize::from(freqs[base + 7]).min(FUSED_SEQ_LUT_LEN)]; }
        cluster_code_bits8_core(&c8, &l8, scale_q16, &mut acc);
        base += 8;
    }
    hdr_q16 + acc[0]
}

/// 4-lane cluster merge-gain argmax kernel (`spills == 0`).
/// `cfg = [base_plus_delta, active_mask4, i_idx, base_j]`; `best = [best_gain, (i << 8) | j]`.
/// @domain pair_row: 0..=1125899906842624, costs_row: 0..=1125899906842624
#[inline]
fn best_merge_row4_core(
    pair_row: &[u64; 4],
    costs_row: &[u64; 4],
    cfg: &[i64; 4],
    best: &mut [i64; 2],
) {
    let base_delta = cfg[0];
    let mask4 = (cfg[1] as u32) & 15u32;
    let i_hi = (cfg[2] & 15i64) << 8;
    let base_j = cfg[3] & 15i64;
    let mut best_gain = best[0];
    let mut best_pair = best[1];
    for k in 0..4usize {
        let active = ((mask4 >> (k as u32)) & 1u32) != 0;
        let cj = (costs_row[k] & 0x00FF_FFFF_FFFF_FFFFu64) as i64;
        let pj = (pair_row[k] & 0x00FF_FFFF_FFFF_FFFFu64) as i64;
        let gain = base_delta.wrapping_add(cj).wrapping_sub(pj);
        let take = active && gain > best_gain;
        best_gain = if take { gain } else { best_gain };
        best_pair = if take { i_hi | base_j.wrapping_add(k as i64) } else { best_pair };
    }
    best[0] = best_gain;
    best[1] = best_pair;
}

/// 8-lane cluster-map rewrite kernel (`spills == 0`).
/// @domain from: 0..=7, to: 0..=7
#[inline]
fn remap_map8_core(map: &mut [u8; 8], from: u8, to: u8) {
    for k in 0..8usize {
        let v = map[k];
        map[k] = if v == from { to } else { v };
    }
}

/// 8-lane inactive-context map fill kernel (`spills == 0`).
/// @domain active_mask: 0..=255, first_act: 0..=7
#[inline]
fn fill_inactive_map8_core(map: &mut [u8; 8], active_mask: u32, first_act: u8) {
    for k in 0..8usize {
        let is_act = ((active_mask >> (k as u32)) & 1u32) != 0;
        map[k] = if is_act { map[k] } else { first_act };
    }
}

/// 8-lane cluster-ID remap gather kernel (`spills == 0`).
/// @domain map: 0..=7, remap: 0..=7
#[inline]
fn gather_map8_core(map: &mut [u8; 8], remap: &[u8; 8]) {
    for k in 0..8usize {
        let old = (map[k] as usize) & 7;
        map[k] = remap[old];
    }
}

/// 8-lane `oc_map` bitpacker kernel (`cid_bits` in `1..=2`, `spills == 0`).
/// @domain oc_map: 0..=3, cid_bits: 1..=2
#[inline]
fn pack_oc_map8_core(oc_map: &[u8; 8], cid_bits: u32, out_bits: &mut [u32; 1]) {
    let sh = if cid_bits == 1u32 { 1u32 } else { 2u32 };
    let mut acc = 0u32;
    for k in 0..8usize {
        let cid = (oc_map[k] as u32) & 3u32;
        acc |= cid << ((k as u32).wrapping_mul(sh));
    }
    out_bits[0] = acc;
}

/// 4-lane `oc_map` bit-unpack + range check kernel (`spills == 0`).
/// `cfg = [raw_bits, cid_bits, count]`; writes `1` to `out_bad[0]` if any `cid >= count`.
/// @domain cfg: 0..=65535
#[inline]
fn unpack_oc_map4_core(cfg: &[u32; 3], out_map: &mut [u8; 4], out_bad: &mut [u32; 1]) {
    let raw = cfg[0];
    let is1 = cfg[1] == 1u32;
    let mask = if is1 { 1u32 } else { 3u32 };
    let count = cfg[2];
    let mut bad = 0u32;
    for k in 0..4usize {
        let cid = (if is1 { raw >> (k as u32) } else { raw >> ((k as u32) << 1) }) & mask;
        out_map[k] = cid as u8;
        bad |= if cid >= count { 1u32 } else { 0u32 };
    }
    out_bad[0] = bad;
}

#[inline]
fn init_pair_row<const K: usize>(
    i: usize,
    counts: &[[u32; MAX_SEQ_SYMS]; K],
    active: &[bool; K],
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
    pair_row: &mut [u64; K],
) {
    let mut merged = [0u32; MAX_SEQ_SYMS];
    for j in (i + 1)..K {
        if active[j] {
            let mut td0 = [0u32; 16];
            add_hist_16(&tile16(&counts[i], 0), &tile16(&counts[j], 0), &mut td0);
            add_hist_tail48(&counts[i], &counts[j], &td0, &mut merged);
            pair_row[j] = exact_cluster_bits_q16(&merged, max_sym, sym_bits, scale_bits);
        }
    }
}

#[inline]
fn pack_merge_tile<const K: usize>(
    i: usize,
    base_j: usize,
    active: &[bool; K],
    costs: &[u64; K],
    pair_row: &[u64; K],
) -> ([u64; 4], [u64; 4], u32) {
    let mut prow = [0u64; 4];
    let mut crow = [0u64; 4];
    let mut mask = 0u32;
    let j0 = base_j;
    if j0 < K && j0 > i && active[j0] {
        prow[0] = pair_row[j0];
        crow[0] = costs[j0];
        mask |= 1u32;
    }
    let j1 = base_j + 1;
    if j1 < K && j1 > i && active[j1] {
        prow[1] = pair_row[j1];
        crow[1] = costs[j1];
        mask |= 2u32;
    }
    let j2 = base_j + 2;
    if j2 < K && j2 > i && active[j2] {
        prow[2] = pair_row[j2];
        crow[2] = costs[j2];
        mask |= 4u32;
    }
    let j3 = base_j + 3;
    if j3 < K && j3 > i && active[j3] {
        prow[3] = pair_row[j3];
        crow[3] = costs[j3];
        mask |= 8u32;
    }
    (prow, crow, mask)
}

#[inline]
fn find_best_merge_pair<const K: usize>(
    active: &[bool; K],
    costs: &[u64; K],
    pair_mc: &[[u64; K]; K],
    map_delta: i64,
) -> (i64, usize, usize) {
    let mut best = [i64::MIN, 0i64];
    for i in 0..K {
        if active[i] {
            let base_delta = (costs[i] as i64).wrapping_add(map_delta);
            let (p0, c0, m0) = pack_merge_tile(i, 0, active, costs, &pair_mc[i]);
            if m0 != 0 {
                let cfg = [base_delta, i64::from(m0), i as i64, 0];
                best_merge_row4_core(&p0, &c0, &cfg, &mut best);
            }
            if K > 4 {
                let (p1, c1, m1) = pack_merge_tile(i, 4, active, costs, &pair_mc[i]);
                if m1 != 0 {
                    let cfg = [base_delta, i64::from(m1), i as i64, 4];
                    best_merge_row4_core(&p1, &c1, &cfg, &mut best);
                }
            }
        }
    }
    let pair = best[1] as usize;
    (best[0], pair >> 8, pair & 0xFF)
}

#[inline]
fn update_pair_after_merge<const K: usize>(
    a: usize,
    counts: &[[u32; MAX_SEQ_SYMS]; K],
    active: &[bool; K],
    max_sym: usize,
    sym_bits: u8,
    scale_bits: u32,
    pair_mc: &mut [[u64; K]; K],
) {
    let mut merged = [0u32; MAX_SEQ_SYMS];
    for j in 0..K {
        if active[j] && j != a {
            let mut td0 = [0u32; 16];
            add_hist_16(&tile16(&counts[a], 0), &tile16(&counts[j], 0), &mut td0);
            add_hist_tail48(&counts[a], &counts[j], &td0, &mut merged);
            let mc = exact_cluster_bits_q16(&merged, max_sym, sym_bits, scale_bits);
            if j < a {
                pair_mc[j][a] = mc;
            } else {
                pair_mc[a][j] = mc;
            }
        }
    }
}

#[inline]
fn compact_clusters<const K: usize>(
    counts: &mut [[u32; MAX_SEQ_SYMS]; K],
    active: &[bool; K],
    costs: &[u64; K],
    map: &mut [u8; K],
) -> (usize, u64) {
    let mut remap8 = [0u8; 8];
    let mut next_id = 0usize;
    let mut total_cost = 0u64;
    for c in 0..K {
        if active[c] {
            if c != next_id {
                counts[next_id] = counts[c];
                counts[c].fill(0);
            }
            remap8[c] = next_id as u8;
            total_cost += costs[c];
            next_id += 1;
        }
    }
    let mut m8 = [0u8; 8];
    m8[..K].copy_from_slice(&map[..K]);
    gather_map8_core(&mut m8, &remap8);
    map[..K].copy_from_slice(&m8[..K]);
    (next_id, total_cost)
}

/// Exact-MDL agglomerative clustering of `K` contexts down to `<= max_cl` clusters (`Q16` bits).
/// Returns `(n_clusters, ctx_to_cluster_map, total_tables_cost_q16)`.
fn cluster_seq_contexts<const K: usize>(
    counts: &mut [[u32; MAX_SEQ_SYMS]; K],
    max_sym: usize,
    sym_bits: u8,
    max_cl: usize,
    scale_bits: u32,
) -> (usize, [u8; K], u64) {
    let mut active = [false; K];
    let mut active_mask = 0u32;
    let mut map = [0u8; K];
    let mut n_active = 0usize;
    let take0 = max_sym.min(4);
    for c in 0..K {
        let mut acc = [0u64; 3];
        let mut t0 = [0u32; 4];
        t0[..take0].copy_from_slice(&counts[c][..take0]);
        hist_scan_stats4_core(&t0, 0, &mut acc);
        if hist_scan_stats_from(&counts[c], 4, max_sym, acc).1 > 0 {
            active[c] = true;
            active_mask |= 1u32 << (c as u32);
            map[c] = c as u8;
            n_active += 1;
        }
    }
    if n_active <= 1 {
        if active_mask != 0 {
            let first = active_mask.trailing_zeros() as usize;
            if first != 0 {
                counts[0] = counts[first];
                counts[first].fill(0);
            }
        }
        let cost = if n_active == 1 {
            exact_cluster_bits_q16(&counts[0], max_sym, sym_bits, scale_bits)
        } else {
            0
        };
        return (1, [0u8; K], cost);
    }
    let first_act = active_mask.trailing_zeros() as u8;
    let mut m8 = [0u8; 8];
    m8[..K].copy_from_slice(&map[..K]);
    fill_inactive_map8_core(&mut m8, active_mask, first_act);
    map[..K].copy_from_slice(&m8[..K]);

    let mut costs = [0u64; K];
    for c in 0..K {
        if active[c] {
            costs[c] = exact_cluster_bits_q16(&counts[c], max_sym, sym_bits, scale_bits);
        }
    }
    let mut pair_mc = [[0u64; K]; K];
    for i in 0..K {
        if active[i] {
            init_pair_row(i, counts, &active, max_sym, sym_bits, scale_bits, &mut pair_mc[i]);
        }
    }

    let mut merged_buf = [0u32; MAX_SEQ_SYMS];
    while n_active > 1 {
        let map_delta = (i64::from(map_overhead_bits(n_active as u32, K as u32))
            - i64::from(map_overhead_bits((n_active - 1) as u32, K as u32)))
            << 16;
        let (best_gain, a, b) = find_best_merge_pair(&active, &costs, &pair_mc, map_delta);
        if n_active <= max_cl && best_gain <= 0 {
            break;
        }
        let mut td0 = [0u32; 16];
        add_hist_16(&tile16(&counts[a], 0), &tile16(&counts[b], 0), &mut td0);
        add_hist_tail48(&counts[a], &counts[b], &td0, &mut merged_buf);
        counts[a] = merged_buf;
        counts[b].fill(0);
        active[b] = false;
        costs[a] = pair_mc[a][b];
        let mut m8 = [0u8; 8];
        m8[..K].copy_from_slice(&map[..K]);
        remap_map8_core(&mut m8, b as u8, a as u8);
        map[..K].copy_from_slice(&m8[..K]);
        n_active -= 1;
        if n_active > 1 {
            update_pair_after_merge(a, counts, &active, max_sym, sym_bits, scale_bits, &mut pair_mc);
        }
    }

    let (next_id, total_cost) = compact_clusters(counts, &active, &costs, &mut map);
    (next_id, map, total_cost)
}

/// Evaluate total quantized Q16 bit cost across all active final tables at `scale_bits`.
fn eval_total_table_bits_q16(
    ll_counts: &[u32; MAX_SEQ_SYMS],
    ml_counts: &[[u32; MAX_SEQ_SYMS]; 2],
    n_ml_cl: usize,
    oc_counts: &[[u32; MAX_SEQ_SYMS]; OC_NUM_CTXS],
    n_oc_cl: usize,
    layout: FusedSeqLayout,
    scale_bits: u32,
) -> u64 {
    let n_ll = usize::from(layout.num_ll_codes);
    let n_ml = usize::from(layout.num_ml_codes);
    let oc_max = layout.oc_max();
    let oc_sym_bits = layout.oc_sym_bits();
    let mut total = exact_cluster_bits_q16(ll_counts, n_ll, layout.ll_sym_bits, scale_bits);
    if n_ml_cl > 0 {
        total += exact_cluster_bits_q16(&ml_counts[0], n_ml, layout.ml_sym_bits, scale_bits);
    }
    if n_ml_cl > 1 {
        total += exact_cluster_bits_q16(&ml_counts[1], n_ml, layout.ml_sym_bits, scale_bits);
    }
    if n_oc_cl > 0 {
        total += exact_cluster_bits_q16(&oc_counts[0], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 1 {
        total += exact_cluster_bits_q16(&oc_counts[1], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 2 {
        total += exact_cluster_bits_q16(&oc_counts[2], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 3 {
        total += exact_cluster_bits_q16(&oc_counts[3], oc_max, oc_sym_bits, scale_bits);
    }
    total
}

/// 4-lane packet context packing kernel (`spills == 0`).
/// Packs `oc_ctx (bits 0..3) | ((ll == 0) << 3) | ((ml != ml_code_none) << 4)`.
/// @domain ll4: 0..=63, ml4: 0..=63, ml_code_none: 0..=63
#[inline]
fn prep_pkt_ctx4_core(
    ll4: &[u8; 4],
    ml4: &[u8; 4],
    ml_code_none: u8,
    out_packed: &mut [u8; 4],
) {
    for k in 0..4usize {
        let ll = ll4[k];
        let ml = ml4[k];
        let m = if ml < 3u8 { ml } else { 3u8 };
        let z = if ll == 0u8 { 1u8 } else { 0u8 };
        let has_oc = if ml != ml_code_none { 16u8 } else { 0u8 };
        out_packed[k] = (m << 1) | z | (z << 3) | has_oc;
    }
}

/// 4-lane symbol bounds & non-empty match count kernel (`spills == 0`).
/// Caller pads unused lanes with `ll=0` and `ml=ml_code_none`.
/// `cfg = [n_ll, n_ml, ml_code_none, 0]`; writes `(bad_flag << 8) | oc_count` to `out_stat[0]`.
/// @domain ll4: 0..=255, ml4: 0..=255
#[inline]
fn check_seq_bounds4_core(
    ll4: &[u8; 4],
    ml4: &[u8; 4],
    cfg: &[u8; 4],
    out_stat: &mut [u32; 1],
) {
    let n_ll = cfg[0];
    let n_ml = cfg[1];
    let ml_none = cfg[2];
    let mut bad = 0u32;
    let mut oc_cnt = 0u32;
    for k in 0..4usize {
        let ll = ll4[k];
        let ml = ml4[k];
        let oob = ll >= n_ll || ml >= n_ml;
        bad |= if oob { 1u32 } else { 0u32 };
        oc_cnt = oc_cnt.wrapping_add(if ml != ml_none { 1u32 } else { 0u32 });
    }
    out_stat[0] = (bad << 8) | oc_cnt;
}

/// 16-lane offset-code upper-bound check kernel (`spills == 0`).
/// Sets `out_bad[0] = 1` if any active lane `k < take` has `oc16[k] >= oc_max`.
/// @domain oc_max: 1..=64, take: 0..=16
#[inline]
fn check_off_bounds16_core(oc16: &[u8; 16], oc_max: u8, take: u32, out_bad: &mut [u32; 1]) {
    let t = take as usize;
    let mut bad = 0u32;
    for k in 0..16usize {
        let oob = k < t && oc16[k] >= oc_max;
        bad |= if oob { 1u32 } else { 0u32 };
    }
    out_bad[0] = bad;
}

#[inline]
fn validate_off_codes(off_codes: &[u8], oc_max: u8) -> Result<()> {
    let mut base = 0usize;
    let mut bad = [0u32; 1];
    while base < off_codes.len() {
        let take = (off_codes.len() - base).min(16);
        let mut o16 = [0u8; 16];
        o16[..take].copy_from_slice(&off_codes[base..base + take]);
        check_off_bounds16_core(&o16, oc_max, take as u32, &mut bad);
        if bad[0] != 0 {
            return Err(Error::InvalidParameter);
        }
        base += 16;
    }
    Ok(())
}

#[inline]
fn scatter_hist_lane(
    ll: u8,
    ml: u8,
    p: u8,
    off_codes: &[u8],
    oi: &mut usize,
    ll_counts: &mut [u32; MAX_SEQ_SYMS],
    ml_counts: &mut [[u32; MAX_SEQ_SYMS]; 2],
    oc_counts: &mut [[u32; MAX_SEQ_SYMS]; OC_NUM_CTXS],
) {
    ll_counts[usize::from(ll)] += 1;
    ml_counts[usize::from((p >> 3) & 1)][usize::from(ml)] += 1;
    if (p & 16) != 0 {
        let oci = usize::from(off_codes[*oi]);
        oc_counts[usize::from(p & 7)][oci] += 1;
        *oi += 1;
    }
}

fn collect_seq_histograms(
    ll_codes: &[u8],
    ml_codes: &[u8],
    off_codes: &[u8],
    layout: FusedSeqLayout,
    ll_counts: &mut [u32; MAX_SEQ_SYMS],
    ml_counts: &mut [[u32; MAX_SEQ_SYMS]; 2],
    oc_counts: &mut [[u32; MAX_SEQ_SYMS]; OC_NUM_CTXS],
) -> Result<()> {
    validate_off_codes(off_codes, layout.oc_max() as u8)?;
    let n_pkts = ll_codes.len();
    let n_oc = off_codes.len();
    let cfg = [layout.num_ll_codes, layout.num_ml_codes, layout.ml_code_none, 0];
    let mut base = 0usize;
    let mut oi = 0usize;
    let mut stat = [0u32; 1];
    let mut ctx4 = [0u8; 4];
    while base < n_pkts {
        let take = (n_pkts - base).min(4);
        let mut l4 = [0u8; 4];
        let mut m4 = [layout.ml_code_none; 4];
        l4[..take].copy_from_slice(&ll_codes[base..base + take]);
        m4[..take].copy_from_slice(&ml_codes[base..base + take]);
        check_seq_bounds4_core(&l4, &m4, &cfg, &mut stat);
        let batch_oc = (stat[0] & 0xFF) as usize;
        if (stat[0] >> 8) != 0 || oi + batch_oc > n_oc {
            return Err(Error::InvalidParameter);
        }
        prep_pkt_ctx4_core(&l4, &m4, layout.ml_code_none, &mut ctx4);
        scatter_hist_lane(
            l4[0], m4[0], ctx4[0], off_codes, &mut oi, ll_counts, ml_counts, oc_counts,
        );
        if take > 1 {
            scatter_hist_lane(
                l4[1], m4[1], ctx4[1], off_codes, &mut oi, ll_counts, ml_counts, oc_counts,
            );
        }
        if take > 2 {
            scatter_hist_lane(
                l4[2], m4[2], ctx4[2], off_codes, &mut oi, ll_counts, ml_counts, oc_counts,
            );
        }
        if take > 3 {
            scatter_hist_lane(
                l4[3], m4[3], ctx4[3], off_codes, &mut oi, ll_counts, ml_counts, oc_counts,
            );
        }
        base += 4;
    }
    if oi != n_oc {
        return Err(Error::InvalidParameter);
    }
    Ok(())
}

#[inline(always)]
fn encode_one_pkt<const BITS: u32>(
    ll: u8,
    ml: u8,
    p: u8,
    off_codes: &[u8],
    n_ml_cl: usize,
    ml_map: &[u8; 2],
    oc_map: &[u8; OC_NUM_CTXS],
    encs: &[[EncSym; MAX_SEQ_SYMS]; FUSED_SEQ_MAX_TABLES],
    states: &mut [u32; 3],
    oc_idx: &mut usize,
    stage: &mut [u16; MAX_STAGE_WORDS],
    lp: &mut usize,
) {
    if (p & 16) != 0 {
        *oc_idx -= 1;
        let oc = off_codes[*oc_idx];
        let oc_cid = 1 + n_ml_cl + usize::from(oc_map[usize::from(p & 7)]);
        let eo = &encs[oc_cid][usize::from(oc)];
        states[2] = rans_enc_step_scalar(states[2], eo, BITS, stage, lp);
    }
    let ml_cid = 1 + usize::from(ml_map[usize::from((p >> 3) & 1)]);
    let em = &encs[ml_cid][usize::from(ml)];
    states[1] = rans_enc_step_scalar(states[1], em, BITS, stage, lp);
    let el = &encs[0][usize::from(ll)];
    states[0] = rans_enc_step_scalar(states[0], el, BITS, stage, lp);
}

/// Const-generic LIFO 3-lane `[ll, ml, oc]` rANS encoding loop for `BITS` in `{8, 9, 10}`.
fn encode_fused_loop<const BITS: u32>(
    ll_codes: &[u8],
    ml_codes: &[u8],
    off_codes: &[u8],
    ml_code_none: u8,
    n_ml_cl: usize,
    ml_map: &[u8; 2],
    oc_map: &[u8; OC_NUM_CTXS],
    arena: &mut FusedSeqArena,
) -> [u32; 3] {
    let encs = &arena.enc;
    let rans_words = &mut arena.rans_words;
    let n_pkts = ll_codes.len();
    let n_oc = off_codes.len();
    rans_words.clear();
    let need_words = n_pkts.saturating_add(64);
    if rans_words.capacity() < need_words {
        rans_words.reserve(need_words - rans_words.len());
    }
    let (mut states, mut stage) = ([RANS_L; 3], [0u16; MAX_STAGE_WORDS]);
    let (mut end, mut oc_idx) = (n_pkts, n_oc);
    while end > 0 {
        let start = end.saturating_sub(4);
        let take = end - start;
        let (mut l4, mut m4, mut p4) = ([0u8; 4], [0u8; 4], [0u8; 4]);
        l4[..take].copy_from_slice(&ll_codes[start..end]);
        m4[..take].copy_from_slice(&ml_codes[start..end]);
        prep_pkt_ctx4_core(&l4, &m4, ml_code_none, &mut p4);
        let mut lp = 0usize;
        if take > 3 {
            encode_one_pkt::<BITS>(
                l4[3], m4[3], p4[3], off_codes, n_ml_cl, ml_map, oc_map, encs,
                &mut states, &mut oc_idx, &mut stage, &mut lp,
            );
        }
        if take > 2 {
            encode_one_pkt::<BITS>(
                l4[2], m4[2], p4[2], off_codes, n_ml_cl, ml_map, oc_map, encs,
                &mut states, &mut oc_idx, &mut stage, &mut lp,
            );
        }
        if take > 1 {
            encode_one_pkt::<BITS>(
                l4[1], m4[1], p4[1], off_codes, n_ml_cl, ml_map, oc_map, encs,
                &mut states, &mut oc_idx, &mut stage, &mut lp,
            );
        }
        if take > 0 {
            encode_one_pkt::<BITS>(
                l4[0], m4[0], p4[0], off_codes, n_ml_cl, ml_map, oc_map, encs,
                &mut states, &mut oc_idx, &mut stage, &mut lp,
            );
        }
        rans_words.extend_from_slice(&stage[..lp]);
        end = start;
    }
    states
}

/// Encode `[ll_codes, ml_codes, off_codes]` into an adaptive 8/9/10-bit 3-lane rANS stream
/// with `lo+rice_ema` frequency tables and `(ml.min(3), ll == 0)` exact-MDL `oc` clustering.
pub(crate) fn encode_log2_fused_seqs(
    ll_codes: &[u8],
    ml_codes: &[u8],
    off_codes: &[u8],
    layout: FusedSeqLayout,
    arena: &mut FusedSeqArena,
    out: &mut Vec<u8>,
) -> Result<()> {
    layout.validate()?;
    let n_pkts = ll_codes.len();
    let n_oc = off_codes.len();
    if n_pkts != ml_codes.len() || n_oc > n_pkts || n_pkts - n_oc > 1 {
        return Err(Error::InvalidParameter);
    }
    out.clear();
    if n_pkts == 0 {
        return Ok(());
    }
    let need_out = n_pkts.saturating_mul(2).saturating_add(128);
    if out.capacity() < need_out {
        out.reserve(need_out - out.len());
    }
    write_varint_u32(out, u32::try_from(n_pkts).map_err(|_| Error::InvalidParameter)?);

    let n_ll = usize::from(layout.num_ll_codes);
    let n_ml = usize::from(layout.num_ml_codes);
    let oc_max = layout.oc_max();
    let oc_sym_bits = layout.oc_sym_bits();

    // 1) Collect `ll`, `ml | (ll == 0)`, and `oc | (ml.min(3), ll == 0)` histograms.
    let mut ll_counts = [0u32; MAX_SEQ_SYMS];
    let mut ml_counts = [[0u32; MAX_SEQ_SYMS]; 2];
    let mut oc_counts = [[0u32; MAX_SEQ_SYMS]; OC_NUM_CTXS];
    collect_seq_histograms(
        ll_codes,
        ml_codes,
        off_codes,
        layout,
        &mut ll_counts,
        &mut ml_counts,
        &mut oc_counts,
    )?;

    // 2) Cluster once at initial precision, then compare adjacent precision on final tables.
    let init_bits: u32 = if n_pkts < 6000 { 8 } else if n_pkts < 15_000 { 9 } else { 10 };
    let (n_ml_cl, ml_map, ml_init_cost) =
        cluster_seq_contexts::<2>(&mut ml_counts, n_ml, layout.ml_sym_bits, 2, init_bits);
    let (n_oc_cl, oc_map, oc_init_cost) = if n_oc > 0 {
        cluster_seq_contexts::<OC_NUM_CTXS>(
            &mut oc_counts,
            oc_max,
            oc_sym_bits,
            OC_MAX_CLUSTERS,
            init_bits,
        )
    } else {
        (0usize, [0u8; OC_NUM_CTXS], 0u64)
    };

    let scale_bits = if n_pkts < 1500 {
        8u32
    } else {
        let alt_bits = if n_pkts < 12_000 {
            if init_bits == 8 { 9u32 } else { 8u32 }
        } else if init_bits == 9 {
            10u32
        } else {
            9u32
        };
        let ll_init_cost = exact_cluster_bits_q16(&ll_counts, n_ll, layout.ll_sym_bits, init_bits);
        let c_init = ll_init_cost + ml_init_cost + oc_init_cost;
        let c_alt = eval_total_table_bits_q16(
            &ll_counts, &ml_counts, n_ml_cl, &oc_counts, n_oc_cl, layout, alt_bits,
        );
        if c_alt < c_init { alt_bits } else { init_bits }
    };

    // 3) Build final encoder tables at selected `scale_bits`.
    let enc_tables = &mut arena.enc;
    let ll_freqs = build_enc_table(&ll_counts, n_ll, scale_bits, &mut enc_tables[0]);
    let mut ml_freqs = [[0u16; MAX_SEQ_SYMS]; 2];
    if n_ml_cl > 0 {
        ml_freqs[0] = build_enc_table(&ml_counts[0], n_ml, scale_bits, &mut enc_tables[1]);
    }
    if n_ml_cl > 1 {
        ml_freqs[1] = build_enc_table(&ml_counts[1], n_ml, scale_bits, &mut enc_tables[2]);
    }
    let mut oc_freqs = [[0u16; MAX_SEQ_SYMS]; OC_MAX_CLUSTERS];
    for c in 0..n_oc_cl {
        oc_freqs[c] = build_enc_table(
            &oc_counts[c],
            oc_max,
            scale_bits,
            &mut enc_tables[1 + n_ml_cl + c],
        );
    }

    // 4) Emit compact bitpacked header (`2`-bit `scale_bits - 8`, `lo+rice_ema` tables).
    let mut bw = RawBitWriter { buf: out, acc: 0, bits: 0 };
    bw.write(scale_bits - FUSED_MIN_BITS, 2);
    bw.write(u32::from(n_oc < n_pkts), 1);
    bw.write(u32::from(n_ml_cl == 2), 1);
    if n_oc > 0 {
        bw.write((n_oc_cl - 1) as u32, 2);
        if n_oc_cl > 1 {
            let cid_bits = if n_oc_cl == 2 { 1u8 } else { 2u8 };
            let mut packed = [0u32; 1];
            pack_oc_map8_core(&oc_map, u32::from(cid_bits), &mut packed);
            bw.write(packed[0], cid_bits * 8);
        }
    }
    write_seq_table(&mut bw, &ll_freqs, n_ll, layout.ll_sym_bits, scale_bits);
    if n_ml_cl > 0 {
        write_seq_table(&mut bw, &ml_freqs[0], n_ml, layout.ml_sym_bits, scale_bits);
    }
    if n_ml_cl > 1 {
        write_seq_table(&mut bw, &ml_freqs[1], n_ml, layout.ml_sym_bits, scale_bits);
    }
    if n_oc_cl > 0 {
        write_seq_table(&mut bw, &oc_freqs[0], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 1 {
        write_seq_table(&mut bw, &oc_freqs[1], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 2 {
        write_seq_table(&mut bw, &oc_freqs[2], oc_max, oc_sym_bits, scale_bits);
    }
    if n_oc_cl > 3 {
        write_seq_table(&mut bw, &oc_freqs[3], oc_max, oc_sym_bits, scale_bits);
    }
    bw.finish();

    // 5) LIFO 3-lane `[ll, ml, oc]` rANS encoding via const-generic precision dispatch.
    let states = match scale_bits {
        8 => encode_fused_loop::<8>(
            ll_codes, ml_codes, off_codes, layout.ml_code_none, n_ml_cl, &ml_map, &oc_map, arena,
        ),
        9 => encode_fused_loop::<9>(
            ll_codes, ml_codes, off_codes, layout.ml_code_none, n_ml_cl, &ml_map, &oc_map, arena,
        ),
        _ => encode_fused_loop::<10>(
            ll_codes, ml_codes, off_codes, layout.ml_code_none, n_ml_cl, &ml_map, &oc_map, arena,
        ),
    };
    finish_shared_stream::<3>(out, &states, &arena.rans_words)
}

/// Branchless rANS decode step + 16-bit refill kernel (`RANS_L = 32_768`, `spills == 0`).
/// `args = [state, lut_entry, next_word_u16, bits]`; writes `[new_state, adv_bytes]` to `out`.
/// @domain args: 0..=4294967295
#[inline]
fn rans_step_refill_core(args: &[u32; 4], out: &mut [u32; 2]) {
    let state = args[0];
    let entry = args[1];
    let word = args[2] & 0xFFFFu32;
    let b = args[3];
    let shift = if b <= 8u32 { 8u32 } else if b == 9u32 { 9u32 } else { 10u32 };
    let mask = (1u32 << shift).wrapping_sub(1);
    let bias = (entry >> 8) & mask;
    let freq = ((entry >> (8u32.wrapping_add(shift))) & mask).wrapping_add(1);
    let next = freq.wrapping_mul(state >> shift).wrapping_add(bias);
    let need = next < 32_768u32;
    out[0] = if need { (next << 16) | word } else { next };
    out[1] = if need { 2u32 } else { 0u32 };
}

/// 4-lane MTF repeat-register update kernel (`spills == 0`).
/// @domain reps: 0..=16777216, used: 0..=16777216
#[inline]
fn mtf_update4_core(reps: &mut [u32; 4], used: u32) {
    let mut prev = used;
    let mut found = 0u32;
    for k in 0..4usize {
        let cur = reps[k];
        let keep = found != 0u32;
        reps[k] = if keep { cur } else { prev };
        found |= if cur == used { 1u32 } else { 0u32 };
        prev = cur;
    }
}

/// 8-lane contiguous position ramp `out[k] = start + k` (`spills == 0`).
/// @domain start: 0..=1073741824
#[inline]
fn iota_u64_8_core(start: u64, out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = start.wrapping_add(k as u64);
    }
}

#[inline]
fn push_lit_positions(lp: &mut Vec<usize>, start: usize, len: usize) {
    let mut done = 0usize;
    let mut ramp = [0u64; 8];
    while done < len {
        let take = (len - done).min(8);
        iota_u64_8_core((start + done) as u64, &mut ramp);
        if take > 0 { lp.push(ramp[0] as usize); }
        if take > 1 { lp.push(ramp[1] as usize); }
        if take > 2 { lp.push(ramp[2] as usize); }
        if take > 3 { lp.push(ramp[3] as usize); }
        if take > 4 { lp.push(ramp[4] as usize); }
        if take > 5 { lp.push(ramp[5] as usize); }
        if take > 6 { lp.push(ramp[6] as usize); }
        if take > 7 { lp.push(ramp[7] as usize); }
        done += take;
    }
}

#[inline(always)]
fn decode_lane<const BITS: u32>(
    luts: &[u32; FUSED_SEQ_BANK_LEN],
    tbl: usize,
    state: &mut u32,
    stream: &[u8],
    spos: &mut usize,
) -> Result<u8> {
    let mask = (1u32 << BITS) - 1;
    let tbl_safe = if tbl < FUSED_SEQ_MAX_TABLES { tbl } else { FUSED_SEQ_MAX_TABLES - 1 };
    let entry = luts[(tbl_safe << BITS) | ((*state & mask) as usize)];
    let sym = (entry & 0xFF) as u8;
    if *spos + 2 <= stream.len() {
        let w = u16::from_le_bytes([stream[*spos], stream[*spos + 1]]);
        let args = [*state, entry, u32::from(w), BITS];
        let mut res = [0u32; 2];
        rans_step_refill_core(&args, &mut res);
        *state = res[0];
        *spos += res[1] as usize;
    } else {
        let bias = (entry >> 8) & mask;
        let freq = ((entry >> (8 + BITS)) & mask) + 1;
        let next = freq * (*state >> BITS) + bias;
        *state = refill_checked_u16(next, stream, spos)?;
    }
    Ok(sym)
}

#[inline(always)]
fn read_varlen(code: u8, exact: usize, br: &mut RawBitReader<'_>) -> Result<usize> {
    if usize::from(code) < exact {
        return Ok(usize::from(code));
    }
    let shift = code - (exact as u8);
    if shift > 30 {
        return Err(Error::CorruptLzStream);
    }
    let mantissa = br.read(shift)? as usize;
    exact
        .wrapping_sub(1)
        .checked_add(1usize << shift)
        .and_then(|base| base.checked_add(mantissa))
        .ok_or(Error::OutputTooLarge)
}

/// Immutable stream parameters passed to [`decode_log2_fused_seqs`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct FusedSeqDecodeCtx<'a> {
    /// Expected total uncompressed output byte length.
    pub(crate) orig_len: usize,
    /// Encoded row stride (`>= 4` enables 2D shell mode and stride-seeded repeat offsets).
    pub(crate) enc_stride: usize,
    /// Alphabet and length-coding layout matching the encoder.
    pub(crate) layout: FusedSeqLayout,
    /// Optional 32-entry 2D shell offset table (required when `layout.use_2d_shell`).
    pub(crate) shell: Option<&'a [usize; 32]>,
}

/// Output buffers populated by [`decode_log2_fused_seqs`].
pub(crate) struct FusedSeqDecodeOut<'a> {
    /// Decoded literal run length per packet.
    pub(crate) pkt_ll: &'a mut Vec<usize>,
    /// Decoded match length per packet (`0` for a trailing literal-only packet).
    pub(crate) pkt_ml: &'a mut Vec<usize>,
    /// Decoded positive match offsets (one per packet with `pkt_ml[i] > 0`).
    pub(crate) pkt_off: &'a mut Vec<usize>,
    /// Optional literal output byte positions collected during fused decoding.
    pub(crate) lit_positions: Option<&'a mut Vec<usize>>,
}

struct DecodeLoopCfg<'a> {
    n_pkts: usize,
    expected_oc: usize,
    n_ml_cl: usize,
    n_oc_cl: usize,
    oc_map: [u8; OC_NUM_CTXS],
    stream: &'a [u8],
    raw_bits_s: &'a [u8],
    ctx: FusedSeqDecodeCtx<'a>,
}

/// Monomorphized hot packet decode loop for `BITS` in `{8, 9, 10}` (`0` per-packet scale branch).
fn decode_fused_loop<const BITS: u32>(
    cfg: DecodeLoopCfg<'_>,
    luts: &[u32; FUSED_SEQ_BANK_LEN],
    mut states: [u32; 3],
    out: FusedSeqDecodeOut<'_>,
) -> Result<usize> {
    let n_pkts = cfg.n_pkts;
    let expected_oc = cfg.expected_oc;
    let n_ml_cl = cfg.n_ml_cl;
    let n_oc_cl = cfg.n_oc_cl;
    let oc_map = cfg.oc_map;
    let stream = cfg.stream;
    let raw_bits_s = cfg.raw_bits_s;
    let layout = cfg.ctx.layout;
    let orig_len = cfg.ctx.orig_len;
    let enc_stride = cfg.ctx.enc_stride;
    let shell = cfg.ctx.shell;
    let use_2d_shell = layout.use_2d_shell;
    let ml_code_none = layout.ml_code_none;
    let pkt_ll = out.pkt_ll;
    let pkt_ml = out.pkt_ml;
    let pkt_off = out.pkt_off;
    let mut lit_positions = out.lit_positions;
    let (oc_base_lut, oc_ebits_lut) = if use_2d_shell {
        (&OC_2D_LOG2_LUTS.0, &OC_2D_LOG2_LUTS.1)
    } else {
        (&OC_1D_HALF_LUTS.0, &OC_1D_HALF_LUTS.1)
    };
    let mut bit_reader = RawBitReader::new(raw_bits_s);
    let mut reps = initial_reps(enc_stride);
    let ll_exact = usize::from(layout.ll_exact_max);
    let ml_exact = usize::from(layout.ml_exact_max);
    let ml_base = usize::from(layout.ml_base);
    let (mut spos, mut oc_cnt, mut out_cursor, mut total_lits) = (0usize, 0usize, 0usize, 0usize);

    for _ in 0..n_pkts {
        let llc = decode_lane::<BITS>(luts, 0, &mut states[0], stream, &mut spos)?;
        let ml_lut = 1 + usize::from(n_ml_cl == 2 && llc == 0);
        let mlc = decode_lane::<BITS>(luts, ml_lut, &mut states[1], stream, &mut spos)?;

        let lit_len = read_varlen(llc, ll_exact, &mut bit_reader)?;
        if lit_len > orig_len.saturating_sub(out_cursor) {
            return Err(Error::OutputTooLarge);
        }
        if let Some(lp) = lit_positions.as_deref_mut() {
            push_lit_positions(lp, out_cursor, lit_len);
        }
        out_cursor += lit_len;
        total_lits += lit_len;

        let match_len = if mlc == ml_code_none {
            0usize
        } else {
            if n_oc_cl == 0 {
                return Err(Error::CorruptLzStream);
            }
            let oc_lut = 1 + n_ml_cl + usize::from(oc_map[oc_context_idx(mlc, llc)]);
            let code = decode_lane::<BITS>(luts, oc_lut, &mut states[2], stream, &mut spos)?;
            oc_cnt += 1;

            let ml = read_varlen(mlc, ml_exact, &mut bit_reader)?
                .checked_add(ml_base)
                .ok_or(Error::OutputTooLarge)?;
            if ml > orig_len.saturating_sub(out_cursor) {
                return Err(Error::OutputTooLarge);
            }

            let offset = if code < LOG2_OFF_1D_BASE {
                let rep_cands = active_rep_offsets(&reps, lit_len == 0);
                rep_cands[usize::from(code)]
            } else if use_2d_shell && code < LOG2_OFF_2D_BASE {
                let sh = shell.ok_or(Error::InvalidParameter)?;
                sh[usize::from(code - LOG2_OFF_1D_BASE)]
            } else {
                let ci = usize::from(code) & (MAX_SEQ_SYMS - 1);
                let base = oc_base_lut[ci] as usize;
                if base == 0 {
                    return Err(Error::CorruptLzStream);
                }
                let extra = bit_reader.read(oc_ebits_lut[ci])? as usize;
                base.checked_add(extra).ok_or(Error::CorruptLzStream)?
            };
            if offset == 0 || offset > out_cursor {
                return Err(Error::CorruptLzStream);
            }
            let mut r4 = [reps[0] as u32, reps[1] as u32, reps[2] as u32, reps[3] as u32];
            mtf_update4_core(&mut r4, offset as u32);
            reps = [r4[0] as usize, r4[1] as usize, r4[2] as usize, r4[3] as usize];
            pkt_off.push(offset);
            out_cursor += ml;
            ml
        };
        pkt_ll.push(lit_len);
        pkt_ml.push(match_len);
    }

    bit_reader.finish()?;
    if out_cursor != orig_len || oc_cnt != expected_oc {
        return Err(Error::CorruptLzStream);
    }
    verify_terminal_shared::<3>(&states, stream.len(), spos)?;
    Ok(total_lits)
}

/// Decode an adaptive 8/9/10-bit 3-lane `[ll, ml, oc]` rANS stream + `raw_bits_s` in one pass.
///
/// Uses a contiguous `#[repr(C, align(64))]` L1D-resident LUT bank in `arena` (`7`/`14`/`28 KiB`),
/// `spos + 2 <= stream.len()` safe tiny-stream refills, and `socket_lz2d` repeat-offset MTF rules.
pub(crate) fn decode_log2_fused_seqs(
    fused_s: &[u8],
    raw_bits_s: &[u8],
    ctx: FusedSeqDecodeCtx<'_>,
    arena: &mut FusedSeqArena,
    out: FusedSeqDecodeOut<'_>,
) -> Result<usize> {
    let layout = ctx.layout;
    let orig_len = ctx.orig_len;
    layout.validate()?;
    if layout.use_2d_shell && ctx.shell.is_none() {
        return Err(Error::InvalidParameter);
    }
    out.pkt_ll.clear();
    out.pkt_ml.clear();
    out.pkt_off.clear();
    if fused_s.is_empty() {
        if orig_len == 0 && raw_bits_s.is_empty() {
            return Ok(0);
        }
        return Err(Error::TruncatedStream);
    }

    let mut reader = Reader::new(fused_s);
    let n_pkts = reader.read_varint_u32()? as usize;
    if n_pkts == 0 || n_pkts > orig_len {
        return Err(Error::OutputTooLarge);
    }
    let rest = reader.read_rest();
    let mut br = RawBitReader::new(rest);
    let scale_bits = FUSED_MIN_BITS + br.read(2)?;
    if scale_bits > FUSED_MAX_BITS {
        return Err(Error::CorruptProbabilityTable);
    }
    let has_trail = br.read(1)? as usize;
    let n_ml_cl = (br.read(1)? as usize) + 1;
    let expected_oc = n_pkts.saturating_sub(has_trail);

    let mut oc_map = [0u8; OC_NUM_CTXS];
    let n_oc_cl = if expected_oc > 0 {
        let count = (br.read(2)? as usize) + 1;
        if count > 1 {
            let cid_bits = if count == 2 { 1u8 } else { 2u8 };
            let raw = br.read(cid_bits * 8)?;
            let mut lo = [0u8; 4];
            let mut hi = [0u8; 4];
            let mut bad0 = [0u32; 1];
            let mut bad1 = [0u32; 1];
            let cfg0 = [raw, u32::from(cid_bits), count as u32];
            let cfg1 = [raw >> (u32::from(cid_bits) * 4), u32::from(cid_bits), count as u32];
            unpack_oc_map4_core(&cfg0, &mut lo, &mut bad0);
            unpack_oc_map4_core(&cfg1, &mut hi, &mut bad1);
            if (bad0[0] | bad1[0]) != 0 {
                return Err(Error::CorruptProbabilityTable);
            }
            oc_map[..4].copy_from_slice(&lo);
            oc_map[4..8].copy_from_slice(&hi);
        }
        count
    } else {
        0usize
    };

    let n_ll = usize::from(layout.num_ll_codes);
    let n_ml = usize::from(layout.num_ml_codes);
    let oc_max = layout.oc_max();
    let oc_sym_bits = layout.oc_sym_bits();
    let stride = 1usize << scale_bits;

    arena.reset_luts(stride);
    let bank = &mut arena.luts.0;
    read_and_fill_lut(&mut br, n_ll, layout.ll_sym_bits, scale_bits, &mut bank[0..stride])?;
    read_and_fill_lut(
        &mut br,
        n_ml,
        layout.ml_sym_bits,
        scale_bits,
        &mut bank[stride..stride * 2],
    )?;
    if n_ml_cl > 1 {
        read_and_fill_lut(
            &mut br,
            n_ml,
            layout.ml_sym_bits,
            scale_bits,
            &mut bank[stride * 2..stride * 3],
        )?;
    }
    for c in 0..n_oc_cl {
        let off = (1 + n_ml_cl + c) * stride;
        read_and_fill_lut(
            &mut br,
            oc_max,
            oc_sym_bits,
            scale_bits,
            &mut bank[off..off + stride],
        )?;
    }
    let used = br.finish_stream()?;
    let mut sr = Reader::new(&rest[used..]);
    let (states, stream) = parse_shared_stream::<3>(&mut sr)?;

    if out.pkt_ll.capacity() < n_pkts {
        out.pkt_ll.reserve(n_pkts - out.pkt_ll.len());
    }
    if out.pkt_ml.capacity() < n_pkts {
        out.pkt_ml.reserve(n_pkts - out.pkt_ml.len());
    }
    if out.pkt_off.capacity() < expected_oc {
        out.pkt_off.reserve(expected_oc - out.pkt_off.len());
    }

    let cfg = DecodeLoopCfg {
        n_pkts,
        expected_oc,
        n_ml_cl,
        n_oc_cl,
        oc_map,
        stream,
        raw_bits_s,
        ctx,
    };
    match scale_bits {
        8 => decode_fused_loop::<8>(cfg, &arena.luts.0, states, out),
        9 => decode_fused_loop::<9>(cfg, &arena.luts.0, states, out),
        10 => decode_fused_loop::<10>(cfg, &arena.luts.0, states, out),
        _ => Err(Error::CorruptProbabilityTable),
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::socket_lz2d::{len_to_code, offset_to_half_log2};

    fn synthetic_seq_stream(
        n_pkts: usize,
        use_2d: bool,
    ) -> (
        FusedSeqLayout,
        usize,
        [usize; 32],
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<u8>,
        usize,
        usize,
    ) {
        let layout = FusedSeqLayout::socket_lz2d(use_2d);
        let enc_stride = if use_2d { 32 } else { 0 };
        let shell = [
            2, 3, 4, 8, 16, 24, 28, 29, 30, 31, 32, 33, 34, 35, 36, 40, 60, 62, 63, 64, 65, 66,
            68, 95, 96, 97, 124, 128, 132, 192, 256, 512,
        ];
        let mut reps = initial_reps(enc_stride);
        let (mut ll_codes, mut ml_codes, mut off_codes) = (Vec::new(), Vec::new(), Vec::new());
        let (mut exp_ll, mut exp_ml, mut exp_off) = (Vec::new(), Vec::new(), Vec::new());
        let mut raw_bits = Vec::new();
        let mut bw = RawBitWriter::new(&mut raw_bits);
        let mut cursor = 0usize;
        let mut expected_lits = 0usize;

        for i in 0..n_pkts {
            let lit_len = if i == 0 {
                40
            } else if i % 5 == 0 {
                0
            } else {
                let r = (i.wrapping_mul(2654435761) >> 20) & 0xFF;
                if r < 140 {
                    1 + (r & 3)
                } else if r < 220 {
                    5 + (r & 7)
                } else {
                    13 + (r & 31)
                }
            };
            let (llc, lle, lln) = len_to_code(lit_len, usize::from(layout.ll_exact_max));
            bw.write(lle, lln);
            ll_codes.push(llc);
            exp_ll.push(lit_len);
            cursor += lit_len;
            expected_lits += lit_len;

            if i + 1 == n_pkts {
                ml_codes.push(layout.ml_code_none);
                exp_ml.push(0);
                continue;
            }
            let match_len = match i % 8 {
                0 | 1 | 2 => 3,
                3 | 4 => 4 + (i & 3),
                5 | 6 => 9 + (i % 9),
                _ => 20 + (i % 37),
            };
            let (mlc, mle, mln) = len_to_code(
                match_len - usize::from(layout.ml_base),
                usize::from(layout.ml_exact_max),
            );
            bw.write(mle, mln);
            ml_codes.push(mlc);
            exp_ml.push(match_len);

            let rep_cands = active_rep_offsets(&reps, lit_len == 0);
            let use_rep = if lit_len == 0 { i % 3 == 0 } else { i % 7 == 0 };
            let off = if use_rep && rep_cands[0] <= cursor {
                off_codes.push(0);
                rep_cands[0]
            } else if use_2d && i % 6 == 0 && shell[10] <= cursor {
                off_codes.push(LOG2_OFF_1D_BASE + 10);
                shell[10]
            } else if use_2d {
                let cap = cursor.min(1 << ((i % 13) + 4));
                let target = ((i.wrapping_mul(97) + 13) % cap) + 1;
                let (c1d, extra, nb) = offset_to_log2(target);
                let code = c1d - LOG2_OFF_1D_BASE + LOG2_OFF_2D_BASE;
                off_codes.push(code);
                bw.write(extra as u32, nb);
                target
            } else {
                let cap = cursor.min(1 << ((i % 15) + 3));
                let target = ((i.wrapping_mul(97) + 13) % cap) + 1;
                let (slot, extra, nb) = offset_to_half_log2(target);
                off_codes.push(LOG2_OFF_1D_BASE + slot);
                bw.write(extra, nb);
                target
            };
            crate::socket_lz2d::mtf_update(&mut reps, off);
            exp_off.push(off);
            cursor += match_len;
        }
        bw.finish();
        (
            layout,
            enc_stride,
            shell,
            ll_codes,
            ml_codes,
            off_codes,
            exp_ll,
            exp_ml,
            exp_off,
            raw_bits,
            cursor,
            expected_lits,
        )
    }

    fn peek_scale_bits(fused: &[u8]) -> u32 {
        let mut r = Reader::new(fused);
        let _ = r.read_varint_u32().unwrap();
        let mut br = RawBitReader::new(r.read_rest());
        FUSED_MIN_BITS + br.read(2).unwrap()
    }

    #[test]
    fn offset_log2_roundtrip_exhaustive_and_16mib_edges() {
        assert_eq!(NUM_LOG2_OFF_CODES, 28);
        assert_eq!(log2_to_offset_base(0), (0, 0));
        assert_eq!(log2_to_offset_base(3), (0, 0));
        assert_eq!(log2_to_offset_base(28), (0, 0));
        assert_eq!(LOG2_Q16[1], 0);
        assert_eq!(LOG2_Q16[2], 65536);
        assert_eq!(LOG2_Q16[1024], 10 * 65536);

        for off in 1..=65_536usize {
            let (code, extra, nbits) = offset_to_log2(off);
            assert!(code >= 4 && usize::from(code) < NUM_LOG2_OFF_CODES);
            assert!(extra < (1u64 << nbits));
            let (base, dec_nbits) = log2_to_offset_base(code);
            assert_eq!(dec_nbits, nbits);
            assert_eq!(base + (extra as usize), off);
        }
        for shift in 0..24u32 {
            for off in [1usize << shift, (1usize << (shift + 1)) - 1] {
                let (code, extra, nbits) = offset_to_log2(off);
                assert_eq!(code, 4 + shift as u8);
                assert_eq!(nbits, shift as u8);
                let (base, dec_nbits) = log2_to_offset_base(code);
                assert_eq!(dec_nbits, nbits);
                assert_eq!(base + (extra as usize), off);
            }
        }
    }

    #[test]
    fn fused_freq_rice_ema_exhaustive_roundtrip_and_bit_accounting() {
        let mut buf = Vec::new();
        for k in 0..=6u8 {
            for max_v in [0u32, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1022] {
                let step = if max_v > 64 { max_v / 17 } else { 1 };
                let mut v = 0u32;
                while v <= max_v {
                    let f = (v + 1) as u16;
                    let exp_bits = fused_freq_bits(f, max_v, k);
                    let mut bw = RawBitWriter::new(&mut buf);
                    write_fused_freq(&mut bw, f, max_v, k);
                    let written = (bw.buf.len() as u32) * 8 + bw.bits;
                    bw.finish();
                    assert_eq!(written, exp_bits, "k={k} max_v={max_v} f={f}");
                    let mut br = RawBitReader::new(&buf);
                    let dec = read_fused_freq(&mut br, max_v, k).unwrap();
                    assert_eq!(dec, f, "k={k} max_v={max_v}");
                    if v == max_v {
                        break;
                    }
                    v = (v + step).min(max_v);
                }
            }
        }
    }

    #[test]
    fn fused_seq_empty_and_tiny_trailing_literal_roundtrip() {
        let layout = FusedSeqLayout::socket_lz2d(false);
        let mut arena = FusedSeqArena::new();
        let mut fused = Vec::new();
        encode_log2_fused_seqs(&[], &[], &[], layout, &mut arena, &mut fused).unwrap();
        assert!(fused.is_empty());

        let (mut ll_o, mut ml_o, mut off_o) = (Vec::new(), Vec::new(), Vec::new());
        let lits = decode_log2_fused_seqs(
            &fused,
            &[],
            FusedSeqDecodeCtx { orig_len: 0, enc_stride: 0, layout, shell: None },
            &mut arena,
            FusedSeqDecodeOut {
                pkt_ll: &mut ll_o,
                pkt_ml: &mut ml_o,
                pkt_off: &mut off_o,
                lit_positions: None,
            },
        )
        .unwrap();
        assert_eq!(lits, 0);
        assert!(ll_o.is_empty() && ml_o.is_empty() && off_o.is_empty());

        let mut raw_bits = Vec::new();
        let (llc, lle, lln) = len_to_code(7, usize::from(layout.ll_exact_max));
        let mut bw = RawBitWriter::new(&mut raw_bits);
        bw.write(lle, lln);
        bw.finish();
        encode_log2_fused_seqs(&[llc], &[layout.ml_code_none], &[], layout, &mut arena, &mut fused)
            .unwrap();

        let mut lit_pos = Vec::new();
        let lits = decode_log2_fused_seqs(
            &fused,
            &raw_bits,
            FusedSeqDecodeCtx { orig_len: 7, enc_stride: 0, layout, shell: None },
            &mut arena,
            FusedSeqDecodeOut {
                pkt_ll: &mut ll_o,
                pkt_ml: &mut ml_o,
                pkt_off: &mut off_o,
                lit_positions: Some(&mut lit_pos),
            },
        )
        .unwrap();
        assert_eq!(lits, 7);
        assert_eq!(ll_o, vec![7]);
        assert_eq!(ml_o, vec![0]);
        assert!(off_o.is_empty());
        assert_eq!(lit_pos, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn fused_seq_1d_and_2d_multi_cluster_roundtrip_and_corruption() {
        for use_2d in [false, true] {
            let (
                layout,
                enc_stride,
                shell,
                ll_codes,
                ml_codes,
                off_codes,
                exp_ll,
                exp_ml,
                exp_off,
                raw_bits,
                cursor,
                expected_lits,
            ) = synthetic_seq_stream(300, use_2d);
            let mut arena = FusedSeqArena::new();
            let mut fused = Vec::new();
            encode_log2_fused_seqs(
                &ll_codes, &ml_codes, &off_codes, layout, &mut arena, &mut fused,
            )
            .unwrap();
            assert_eq!(peek_scale_bits(&fused), 8);

            let (mut ll_o, mut ml_o, mut off_o) = (Vec::new(), Vec::new(), Vec::new());
            let ctx = FusedSeqDecodeCtx {
                orig_len: cursor,
                enc_stride,
                layout,
                shell: if use_2d { Some(&shell) } else { None },
            };
            let total_lits = decode_log2_fused_seqs(
                &fused,
                &raw_bits,
                ctx,
                &mut arena,
                FusedSeqDecodeOut {
                    pkt_ll: &mut ll_o,
                    pkt_ml: &mut ml_o,
                    pkt_off: &mut off_o,
                    lit_positions: None,
                },
            )
            .unwrap();
            assert_eq!(total_lits, expected_lits);
            assert_eq!(ll_o, exp_ll);
            assert_eq!(ml_o, exp_ml);
            assert_eq!(off_o, exp_off);

            let mut bad = fused.clone();
            if let Some(last) = bad.last_mut() {
                *last ^= 0xFF;
            }
            assert!(decode_log2_fused_seqs(
                &bad,
                &raw_bits,
                ctx,
                &mut arena,
                FusedSeqDecodeOut {
                    pkt_ll: &mut ll_o,
                    pkt_ml: &mut ml_o,
                    pkt_off: &mut off_o,
                    lit_positions: None,
                },
            )
            .is_err());

            let mut r = Reader::new(&fused);
            let _ = r.read_varint_u32().unwrap();
            let hdr_off = fused.len() - r.read_rest().len();
            let mut bad_hdr = fused.clone();
            bad_hdr[hdr_off] |= 0x03;
            assert!(matches!(
                decode_log2_fused_seqs(
                    &bad_hdr,
                    &raw_bits,
                    ctx,
                    &mut arena,
                    FusedSeqDecodeOut {
                        pkt_ll: &mut ll_o,
                        pkt_ml: &mut ml_o,
                        pkt_off: &mut off_o,
                        lit_positions: None,
                    },
                ),
                Err(Error::CorruptProbabilityTable)
            ));
        }
    }

    #[test]
    fn fused_seq_adaptive_8_9_10_bit_large_20k_roundtrip() {
        let mut arena = FusedSeqArena::new();
        let mut fused = Vec::new();
        let (mut ll_o, mut ml_o, mut off_o) = (Vec::new(), Vec::new(), Vec::new());

        for &(n_pkts, min_expected_bits) in &[(400usize, 8u32), (8000usize, 8u32), (20_000usize, 9u32)] {
            let (
                layout,
                enc_stride,
                _shell,
                ll_codes,
                ml_codes,
                off_codes,
                exp_ll,
                exp_ml,
                exp_off,
                raw_bits,
                cursor,
                expected_lits,
            ) = synthetic_seq_stream(n_pkts, false);

            encode_log2_fused_seqs(
                &ll_codes, &ml_codes, &off_codes, layout, &mut arena, &mut fused,
            )
            .unwrap();
            let used_bits = peek_scale_bits(&fused);
            assert!(
                used_bits >= min_expected_bits && used_bits <= FUSED_MAX_BITS,
                "n_pkts={n_pkts} used_bits={used_bits}"
            );

            let ctx = FusedSeqDecodeCtx { orig_len: cursor, enc_stride, layout, shell: None };
            let total_lits = decode_log2_fused_seqs(
                &fused,
                &raw_bits,
                ctx,
                &mut arena,
                FusedSeqDecodeOut {
                    pkt_ll: &mut ll_o,
                    pkt_ml: &mut ml_o,
                    pkt_off: &mut off_o,
                    lit_positions: None,
                },
            )
            .unwrap();
            assert_eq!(total_lits, expected_lits);
            assert_eq!(ll_o, exp_ll);
            assert_eq!(ml_o, exp_ml);
            assert_eq!(off_o, exp_off);
        }

        // Explicitly exercise 10-bit path (`n_pkts = 20_000` with heavy rare-tail symbols).
        let layout = FusedSeqLayout::socket_lz2d(false);
        let n_pkts = 20_000usize;
        let mut ll_codes = Vec::with_capacity(n_pkts);
        let mut ml_codes = Vec::with_capacity(n_pkts);
        let mut off_codes = Vec::with_capacity(n_pkts - 1);
        let mut raw_bits = Vec::new();
        let mut bw = RawBitWriter::new(&mut raw_bits);
        let mut cursor = 0usize;
        for i in 0..n_pkts {
            let lit_len = if i == 0 { 64 } else if i % 40 == 0 { (i / 40) % 24 } else { 1 };
            let (llc, lle, lln) = len_to_code(lit_len, usize::from(layout.ll_exact_max));
            bw.write(lle, lln);
            ll_codes.push(llc);
            cursor += lit_len;
            if i + 1 == n_pkts {
                ml_codes.push(layout.ml_code_none);
                continue;
            }
            let match_len = if i % 60 == 0 { 3 + ((i / 60) % 20) } else { 3 };
            let (mlc, mle, mln) = len_to_code(
                match_len - usize::from(layout.ml_base),
                usize::from(layout.ml_exact_max),
            );
            bw.write(mle, mln);
            ml_codes.push(mlc);
            let target = if i % 50 == 0 { ((i * 131) % cursor.min(4096)) + 1 } else { 1 + (i & 3) };
            let (slot, extra, nb) = offset_to_half_log2(target);
            off_codes.push(LOG2_OFF_1D_BASE + slot);
            bw.write(extra, nb);
            cursor += match_len;
        }
        bw.finish();
        encode_log2_fused_seqs(&ll_codes, &ml_codes, &off_codes, layout, &mut arena, &mut fused)
            .unwrap();
        assert_eq!(peek_scale_bits(&fused), 10);
        let ctx = FusedSeqDecodeCtx { orig_len: cursor, enc_stride: 0, layout, shell: None };
        let lits = decode_log2_fused_seqs(
            &fused,
            &raw_bits,
            ctx,
            &mut arena,
            FusedSeqDecodeOut {
                pkt_ll: &mut ll_o,
                pkt_ml: &mut ml_o,
                pkt_off: &mut off_o,
                lit_positions: None,
            },
        )
        .unwrap();
        assert!(lits > 0);
        assert_eq!(ll_o.len(), n_pkts);
        assert_eq!(ml_o.len(), n_pkts);
        assert_eq!(off_o.len(), n_pkts - 1);
    }
}
