#![forbid(unsafe_code)]
//! Deterministic law, parity, knockout, and fuzz suite for `zero_rans::zrans`.

use zero_rans::zrans::bwt_block::{
    decode_bwt_block, decode_bwt_block_1way_ref, encode_bwt_block, x86_branch_transform, BwtScratch,
};
use zero_rans::zrans::dispatch::{classify_max_ratio, l1_iid_probe, MaxRoute};
use zero_rans::zrans::filters::is_incompressible_fast;
use zero_rans::zrans::kernels::{
    add_mod256_8, bwt_lf_step8, diff_abs_sum8, paeth_pred8, rans_renorm_step8, sub_mod256_8,
};
use zero_rans::zrans::opt_lz::{decode_opt_lz_block, encode_opt_lz_block, OptLzScratch};
use zero_rans::zrans::zcc_ffi::{
    has_zcc_native, run_add_mod256_8_batch, run_bwt_lf_step8_batch, run_diff_abs_sum8_batch,
    run_paeth_pred8_batch, run_rans_renorm_step8_batch, run_sub_mod256_8_batch, ZCC_BATCH_LANES,
};
use zero_rans::zrans::{
    compress_packet, compress_stream, decompress_packet, decompress_stream, select_block_mode,
    DeadzoneQuantizer, ResidualFrontend, TunnelDecoder, TunnelEncoder, TunnelError, ZransDecoder,
    ZransEncoder, ZransProfile, MAGIC_ZRANS, MODE_BWT, MODE_OPT_LZ, MODE_RANS0, MODE_RAW,
    MODE_STRIDE_LZ, TUNNEL_WINDOW,
};

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

#[test]
fn zrans_exact_roundtrip_all_modes_and_profiles() {
    let mut s = 0x1234_5678_9abc_def0u64;
    let ramp: Vec<u8> = (0..131_073usize).map(|i| ((i.wrapping_mul(17) ^ (i >> 5)) & 255) as u8).collect();
    let rnd: Vec<u8> = (0..4096usize).map(|_| (lcg(&mut s) >> 56) as u8).collect();
    let cases = [
        Vec::new(),
        vec![42u8],
        vec![0u8; 65_536],
        (0..=255u8).collect::<Vec<u8>>(),
        rnd,
        ramp,
    ];
    let (mut enc, mut dec) = (ZransEncoder::new(), ZransDecoder::new());
    for prof in [ZransProfile::VpnFast, ZransProfile::MaxRatio] {
        for c in &cases {
            let w = enc.compress_stream(c, prof);
            assert_eq!(&w[..5], &MAGIC_ZRANS);
            assert_eq!(dec.decompress(&w).as_ref(), Some(c));
            assert_eq!(decompress_stream(&compress_stream(c, prof)).as_ref(), Some(c));
            for cut in 0..w.len().min(96) {
                assert!(dec.decompress(&w[..cut]).is_none());
            }
        }
        let pkt: Vec<u8> = (0..1400usize).map(|i| b"hello_zrans_vpn_packet_0123456789 "[i % 34]).collect();
        let pw = compress_packet(&pkt, prof);
        assert_eq!(decompress_packet(&pw).as_ref(), Some(&pkt));
    }
    // Exercise every explicit block mode 0..=4 on the same structured payload.
    let pat = b"fn step(x: u32) -> u32 { x.wrapping_add(1) }\n";
    let structured: Vec<u8> = (0..8192usize).map(|i| pat[i % pat.len()]).collect();
    for mode in [MODE_RAW, MODE_RANS0, MODE_STRIDE_LZ, MODE_BWT, MODE_OPT_LZ] {
        let mut blk = Vec::new();
        let chosen = enc.encode_block_forced(&structured, &[], 0, mode, false, true, None, &mut blk);
        let mut out = Vec::new();
        let res = dec.decode_block(&blk, &[], structured.len(), &mut out);
        assert_eq!(res, Some((chosen, blk.len())));
        assert_eq!(out, structured);
    }
}

#[test]
fn zrans_x86_branch_and_rip_exact_bijection() {
    // Adversarial overlapping headers (E8 followed immediately by 0F 85 and REX RIP-rel).
    let mut adv = vec![
        0xE8, 0x0F, 0x85, 0x11, 0x42, 0x00, 0x00, 0x00,
        0x48, 0x8D, 0x05, 0x20, 0x01, 0x00, 0x00, 0xE9,
        0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 0x84, 0x10, 0x00,
        0x00, 0xFF, 0x4C, 0x8B, 0x0D, 0x00, 0x00, 0x00, 0x00,
    ];
    let mut s = 0xfeed_face_cafe_beefu64;
    for _ in 0..8192 { adv.push((lcg(&mut s) >> 56) as u8); }
    for i in (64..8000).step_by(19) {
        match i % 3 {
            0 => { adv[i] = 0xE8; adv[i + 4] = 0xFF; }
            1 => { adv[i] = 0x0F; adv[i + 1] = 0x85; adv[i + 5] = 0x00; }
            _ => { adv[i] = 0x48; adv[i + 1] = 0x8D; adv[i + 2] = 0x05; adv[i + 6] = 0x00; }
        }
    }
    let orig = adv.clone();
    let h_fwd = x86_branch_transform(&mut adv, false);
    assert!(h_fwd > 200);
    assert_ne!(adv, orig);
    let h_inv = x86_branch_transform(&mut adv, true);
    assert_eq!(h_inv, h_fwd);
    assert_eq!(adv, orig);
}

#[test]
fn zrans_bwt_8way_1way_parity_and_opt_lz_fuzz() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut bsc = BwtScratch::new();
    let mut osc = OptLzScratch::new();
    for &len in &[0usize, 1, 2, 7, 63, 64, 65, 1024, 65_536, 70_000] {
        let data: Vec<u8> = (0..len).map(|i| (((lcg(&mut s) >> 40) % 7) + (i as u64 & 1)) as u8).collect();
        let mut bw = Vec::new();
        encode_bwt_block(&mut bsc, &data, &mut bw);
        let (mut d8, mut d1) = (Vec::new(), Vec::new());
        assert_eq!(decode_bwt_block(&mut bsc, &bw, len, &mut d8), Some(bw.len()));
        assert_eq!(decode_bwt_block_1way_ref(&mut bsc, &bw, len, &mut d1), Some(bw.len()));
        assert_eq!(d8, data);
        assert_eq!(d1, data);
        let mut ow = Vec::new();
        encode_opt_lz_block(&mut osc, &data, &mut ow);
        let mut od = Vec::new();
        assert_eq!(decode_opt_lz_block(&mut osc, &ow, len, &mut od), Some(ow.len()));
        assert_eq!(od, data);
    }
    // Knockouts: incompressible bypass, mode sensitivity, residual quantizer.
    let rand4k: Vec<u8> = (0..4096).map(|_| (lcg(&mut s) >> 56) as u8).collect();
    let structured: Vec<u8> = (0..4096usize).map(|i| ((i >> 2) & 255) as u8).collect();
    assert!(is_incompressible_fast(&rand4k));
    assert!(!is_incompressible_fast(&structured));
    assert_ne!(
        select_block_mode(&rand4k, ZransProfile::VpnFast),
        select_block_mode(&structured, ZransProfile::VpnFast),
    );
    let (q1, q8) = (DeadzoneQuantizer { step: 1 }, DeadzoneQuantizer { step: 8 });
    let (w1, w8) = (compress_stream(&q1.quantize(&structured), ZransProfile::VpnFast),
        compress_stream(&q8.quantize(&structured), ZransProfile::VpnFast));
    assert_ne!(w1.len(), w8.len());
    assert_eq!(decompress_stream(&w8), Some(q8.quantize(&structured)));
}

#[test]
fn zrans_mod_tunnel_integration_and_non_eviction_laws() {
    assert_eq!(TUNNEL_WINDOW, 65_536);

    let mut corpus = Vec::new();
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("zrans");
    let mut paths: Vec<_> = std::fs::read_dir(&src_dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            corpus.extend_from_slice(&std::fs::read(p).unwrap());
        }
    }
    let pkts: Vec<Vec<u8>> = corpus.chunks_exact(1_400).take(80).map(|c| c.to_vec()).collect();
    assert!(pkts.len() >= 64);

    let mut enc = TunnelEncoder::new();
    let mut dec = TunnelDecoder::new();
    let mut stat_enc = ZransEncoder::new();
    let mut stat_dec = ZransDecoder::new();
    let (mut raw_tot, mut state_tot, mut stat_tot) = (0usize, 0usize, 0usize);
    let (mut wire, mut swire, mut out) = (Vec::new(), Vec::new(), Vec::new());

    for pkt in &pkts {
        raw_tot += pkt.len();
        enc.encode_packet_into(pkt, &mut wire);
        assert_eq!(&wire[..5], &MAGIC_ZRANS);
        assert_eq!(wire[5] & 0xC0, 0x40);
        state_tot += wire.len();
        assert_eq!(dec.decode_packet_into(&wire, &mut out), Ok(()));
        assert_eq!(&out, pkt);

        stat_enc.compress_packet_into(pkt, ZransProfile::VpnFast, &mut swire);
        assert_eq!(&swire[..5], &MAGIC_ZRANS);
        assert_eq!(swire[5] & 0xC0, 0x00);
        stat_tot += swire.len();
    }
    // Fail-closed cross-decoder rejection between unified MAGIC_ZRANS stateless and tunnel frames.
    assert!(stat_dec.decompress(&wire).is_none());
    assert_eq!(TunnelDecoder::new().decode_packet(&swire), Err(TunnelError::Malformed));
    assert_eq!(dec.decode_packet(&swire), Err(TunnelError::Malformed));

    let state_saved_bps = ((raw_tot - state_tot) * 10_000) / raw_tot;
    let stat_saved_bps = ((raw_tot - stat_tot) * 10_000) / raw_tot;
    assert!(state_saved_bps >= 6_800, "stateful savings {state_saved_bps} bps < 6800 bps");
    assert!(state_saved_bps >= stat_saved_bps + 2_000);

    // 128 KiB random 4K-Direct burst causes 0 history eviction on subsequent App packet.
    let mut enc_clean = TunnelEncoder::new();
    let mut enc_burst = TunnelEncoder::new();
    let mut dec_burst = TunnelDecoder::new();
    for pkt in &pkts[..16] {
        let _ = enc_clean.encode_packet(pkt);
        let w = enc_burst.encode_packet(pkt);
        assert_eq!(dec_burst.decode_packet(&w).as_deref(), Ok(pkt.as_slice()));
    }
    let (h_before, s_before) = (enc_burst.history_len(), enc_burst.state_seq());
    let mut s = 0x5566_7788_99aa_bbccu64;
    for _ in 0..32 {
        let rnd_4k: Vec<u8> = (0..4_096).map(|_| (lcg(&mut s) >> 56) as u8).collect();
        let w = enc_burst.encode_packet(&rnd_4k);
        assert_eq!(w.len(), 4_096 + 8);
        assert_eq!(&w[..5], &MAGIC_ZRANS);
        assert_eq!(w[5] & 0xC0, 0x40);
        assert!(stat_dec.decompress(&w).is_none());
        assert_eq!(dec_burst.decode_packet(&w).as_deref(), Ok(rnd_4k.as_slice()));
    }
    assert_eq!(enc_burst.history_len(), h_before);
    assert_eq!(enc_burst.state_seq(), s_before);
    let w_clean = enc_clean.encode_packet(&pkts[16]);
    let w_burst = enc_burst.encode_packet(&pkts[16]);
    assert_eq!(w_burst, w_clean);

    // Epoch resync rejects stale epoch frames cleanly.
    enc_burst.reset_epoch(3);
    dec_burst.reset_epoch(3);
    assert!(matches!(
        dec_burst.decode_packet(&w_burst),
        Err(TunnelError::Desync { expected_epoch: 3, .. })
    ));
    let w_new = enc_burst.encode_packet(&pkts[17]);
    assert_eq!(dec_burst.decode_packet(&w_new).as_deref(), Ok(pkts[17].as_slice()));
}

#[test]
fn zrans_dispatch_kernels_and_zcc_ffi_laws() {
    assert_eq!(ZCC_BATCH_LANES, 1_024);
    assert!(!has_zcc_native());
    assert_eq!(classify_max_ratio(&[]).route, MaxRoute::Raw);
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let rand_blk: Vec<u8> = (0..65_536).map(|_| (lcg(&mut s) >> 56) as u8).collect();
    assert_eq!(l1_iid_probe(&rand_blk).0, true);
    assert_eq!(classify_max_ratio(&rand_blk).route, MaxRoute::Raw);

    let w = [10, 200, 128, 255, 0, 77, 199, 42];
    let n = [12, 190, 64, 250, 5, 70, 205, 42];
    let nw = [11, 195, 96, 252, 2, 73, 200, 42];
    let cur = [15, 198, 120, 1, 254, 75, 202, 43];
    let (mut pred, mut res, mut rec, mut l1) = ([0i32; 8], [0i32; 8], [0i32; 8], [0u32; 1]);
    paeth_pred8(&w, &n, &nw, &mut pred);
    sub_mod256_8(&cur, &pred, &mut res);
    add_mod256_8(&res, &pred, &mut rec);
    assert_eq!(rec, cur);
    diff_abs_sum8(&cur, &w, &mut l1);
    assert_eq!(l1[0], 5 + 2 + 8 + 2 + 2 + 2 + 3 + 1);

    let (mut b_pred, mut b_res) = ([[0i32; 8]; 130], [[0i32; 8]; 130]);
    let (mut b_rec, mut b_l1) = ([[0i32; 8]; 130], [[0u32; 1]; 130]);
    run_paeth_pred8_batch(&[w; 130], &[n; 130], &[nw; 130], &mut b_pred);
    run_sub_mod256_8_batch(&[cur; 130], &b_pred, &mut b_res);
    run_add_mod256_8_batch(&b_res, &b_pred, &mut b_rec);
    run_diff_abs_sum8_batch(&[cur; 130], &[w; 130], &mut b_l1);
    for i in 0..130 {
        assert_eq!(b_pred[i], pred);
        assert_eq!(b_res[i], res);
        assert_eq!(b_rec[i], cur);
        assert_eq!(b_l1[i], l1);
    }

    let lut = [(99u32 << 20) | (11u32 << 8) | 0x2A; 8];
    let refills = [0xBEEFu32; 8];
    let (mut st_a, mut syms_a) = ([40_960u32; 8], [0u32; 8]);
    let (mut st_b, mut syms_b) = ([[40_960u32; 8]; 2], [[0u32; 8]; 2]);
    rans_renorm_step8(&mut st_a, &lut, &refills, &mut syms_a);
    run_rans_renorm_step8_batch(&mut st_b, &[lut; 2], &[refills; 2], &mut syms_b);
    assert_eq!((st_b[0], syms_b[0]), (st_a, syms_a));
    assert_eq!((st_b[1], syms_b[1]), (st_a, syms_a));

    let lf = [0xAB12_3456u32; 8];
    let (mut p_a, mut s_a) = ([0u32; 8], [0u32; 8]);
    let (mut p_b, mut s_b) = ([[0u32; 8]; 2], [[0u32; 8]; 2]);
    bwt_lf_step8(&lf, &mut p_a, &mut s_a);
    run_bwt_lf_step8_batch(&[lf; 2], &mut p_b, &mut s_b);
    assert_eq!((p_a, s_a), ([0x0012_3456; 8], [0xAB; 8]));
    assert_eq!((p_b[0], s_b[0]), (p_a, s_a));
}
