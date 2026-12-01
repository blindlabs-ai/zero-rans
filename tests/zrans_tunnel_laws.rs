#![forbid(unsafe_code)]
//! Law, knockout, resync, fuzz, and throughput proofs for `zero_rans::zrans::tunnel`.

use std::fs;
use std::path::Path;
#[cfg(not(debug_assertions))]
use std::time::Instant;

use zero_rans::zrans::tunnel::{TunnelDecoder, TunnelEncoder, TunnelError, TUNNEL_WINDOW};
use zero_rans::zrans::{
    compress_packet, ZransDecoder, ZransEncoder, ZransProfile, MAGIC_ZRANS, ZRANS_WIRE_VERSION,
};

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn gen_random(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| (lcg(&mut s) >> 56) as u8).collect()
}

fn gen_ui_2d(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = if x < (w >> 2) {
                ((x >> 1) + (y >> 1)) & 255
            } else if (y & 31) < 2 {
                240
            } else if x > (w >> 1) && y > (h >> 1) && x < (w * 3) / 4 && y < (h * 3) / 4 {
                40
            } else {
                (180usize + (x >> 3) + (y >> 3)) & 255
            };
            out[y * w + x] = v as u8;
        }
    }
    out
}

fn load_rust_app_corpus() -> Vec<u8> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let zrans_dir = manifest_dir.join("src").join("zrans");
    let mut files = Vec::new();
    if let Ok(rd) = fs::read_dir(&zrans_dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut corpus = Vec::new();
    for p in files {
        if let Ok(bytes) = fs::read(p) {
            corpus.extend_from_slice(&bytes);
        }
    }
    assert!(corpus.len() >= 65_536);
    corpus
}

fn build_sequential_web_app_packets_len(count: usize, pkt_len: usize) -> Vec<Vec<u8>> {
    let mut pkts = Vec::with_capacity(count);
    for seq in 0..count {
        let mut p = Vec::with_capacity(pkt_len);
        let path = match seq & 3 {
            0 => "/api/v2/telemetry/stream",
            1 => "/api/v2/session/heartbeat",
            2 => "/api/v2/feed/timeline",
            _ => "/api/v2/metrics/window",
        };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n\
             Cache-Control: public, max-age=60, stale-while-revalidate=30\r\n\
             X-Request-Id: req-{seq:06x}-node-04\r\nX-Route: {path}\r\n\r\n"
        );
        p.extend_from_slice(&hdr.as_bytes()[..hdr.len().min(pkt_len)]);
        let mut row = 0usize;
        while p.len() < pkt_len {
            let val = (seq * 17 + row * 13) & 1023;
            let item = format!(
                "{{\"id\":{},\"seq\":{},\"status\":\"active\",\"region\":\"us-central\",\
                 \"latency_us\":{},\"rx_bytes\":{},\"tx_bytes\":{}}},\n",
                10_000 + (row & 15),
                seq,
                120 + (val & 31),
                1400 + (val & 127),
                420 + (val & 63)
            );
            let rem = pkt_len - p.len();
            let take = rem.min(item.len());
            p.extend_from_slice(&item.as_bytes()[..take]);
            row += 1;
        }
        pkts.push(p);
    }
    pkts
}

fn build_sequential_web_app_packets(count: usize) -> Vec<Vec<u8>> {
    build_sequential_web_app_packets_len(count, 1_400)
}

#[test]
fn tunnel_mixed_stream_exact_roundtrip_and_edges() {
    let rust = load_rust_app_corpus();
    let ui_tile = gen_ui_2d(256, 256);
    let mut enc = TunnelEncoder::new();
    let mut dec = TunnelDecoder::new();

    let mut packets: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![7u8],
        vec![0xABu8; 15],
        vec![0xCDu8; 16],
        gen_random(200, 0x1122_3344),
        gen_random(256, 0x2233_4455),
        gen_random(1_400, 0x3344_5566),
        gen_random(4_096, 0x4455_6677),
        vec![0x5Au8; 4_096],
        vec![0x5Au8; 4_097],
    ];
    for off in (0..rust.len().saturating_sub(1_400)).step_by(1_400).take(90) {
        packets.push(rust[off..off + 1_400].to_vec());
        if (off / 1_400) % 5 == 0 {
            packets.push(gen_random(4_096, 0x9000 + off as u64));
        }
        if (off / 1_400) % 17 == 0 {
            packets.push(ui_tile.clone());
        }
    }

    let mut wire = Vec::new();
    let mut out = Vec::new();
    let mut zdec = ZransDecoder::new();
    for pkt in &packets {
        enc.encode_packet_into(pkt, &mut wire);
        assert_eq!(&wire[..5], &MAGIC_ZRANS);
        assert_eq!(wire[5] & 0xC0, 0x40);
        assert_eq!(wire[5] & 0x0F, ZRANS_WIRE_VERSION);
        assert!(zdec.decompress(&wire).is_none());
        assert_eq!(dec.decode_packet_into(&wire, &mut out), Ok(()));
        assert_eq!(&out, pkt);
        assert_eq!(enc.history_len(), dec.history_len());
        assert_eq!(enc.state_seq(), dec.state_seq());
    }
    for pkt in [&packets[0], &packets[6], &packets[8], &packets[10]] {
        let seq_before = dec.state_seq();
        let hist_before = dec.history_len();
        let stat_wire = compress_packet(pkt, ZransProfile::VpnFast);
        assert_eq!(dec.decode_packet(&stat_wire), Err(TunnelError::Malformed));
        assert_eq!(dec.state_seq(), seq_before);
        assert_eq!(dec.history_len(), hist_before);
    }
}

#[test]
fn tunnel_stateful_beats_stateless_by_over_20_pct_pts() {
    let rust = load_rust_app_corpus();
    let mut rust_pkts = Vec::new();
    for off in (0..rust.len().saturating_sub(1_400)).step_by(1_400).take(120) {
        rust_pkts.push(rust[off..off + 1_400].to_vec());
    }
    let web_pkts = build_sequential_web_app_packets(120);

    for (label, pkts) in [("Rust-1400B", &rust_pkts), ("WebApp-1400B", &web_pkts)] {
        let mut enc = TunnelEncoder::new();
        let mut dec = TunnelDecoder::new();
        let mut stat_enc = ZransEncoder::new();
        let (mut raw_tot, mut tunnel_tot, mut stateless_tot) = (0usize, 0usize, 0usize);
        let (mut wire, mut stat_wire, mut out) = (Vec::new(), Vec::new(), Vec::new());

        for pkt in pkts {
            raw_tot += pkt.len();
            enc.encode_packet_into(pkt, &mut wire);
            tunnel_tot += wire.len();
            dec.decode_packet_into(&wire, &mut out).unwrap();
            assert_eq!(&out, pkt);

            stat_enc.compress_packet_into(pkt, ZransProfile::VpnFast, &mut stat_wire);
            stateless_tot += stat_wire.len();
            let one_shot = compress_packet(pkt, ZransProfile::VpnFast);
            assert_eq!(one_shot.len(), stat_wire.len());
        }

        let tunnel_saved_bps = ((raw_tot - tunnel_tot) * 10_000) / raw_tot;
        let stateless_saved_bps = ((raw_tot - stateless_tot) * 10_000) / raw_tot;
        println!(
            "{label}: raw={} tunnel={} ({:.2}%) stateless={} ({:.2}%)",
            raw_tot,
            tunnel_tot,
            tunnel_saved_bps as f64 / 100.0,
            stateless_tot,
            stateless_saved_bps as f64 / 100.0
        );
        assert!(
            tunnel_saved_bps >= 6_800,
            "{label}: stateful savings {} bps < 6800 bps",
            tunnel_saved_bps
        );
        assert!(
            tunnel_saved_bps >= stateless_saved_bps + 2_000,
            "{label}: stateful {} bps did not beat stateless {} bps by >= 2000 bps",
            tunnel_saved_bps,
            stateless_saved_bps
        );
    }
}

#[test]
fn tunnel_encrypted_4k_burst_does_not_evict_history() {
    let web_pkts = build_sequential_web_app_packets(24);
    let mut enc_clean = TunnelEncoder::new();
    let mut enc_burst = TunnelEncoder::new();
    let mut dec_burst = TunnelDecoder::new();

    for pkt in &web_pkts[..20] {
        let w1 = enc_clean.encode_packet(pkt);
        let w2 = enc_burst.encode_packet(pkt);
        assert_eq!(w1, w2);
        assert_eq!(dec_burst.decode_packet(&w2).as_deref(), Ok(pkt.as_slice()));
    }
    let hist_before = enc_burst.history_len();
    let seq_before = enc_burst.state_seq();
    assert!(hist_before > 16_384 && hist_before <= TUNNEL_WINDOW);

    // Inject 128 KiB (32 x 4,096 B) of high-entropy 4K-Direct ciphertext + a 64 KiB UI tile.
    for i in 0..32u64 {
        let cipher_4k = gen_random(4_096, 0xabcd_0000 + i);
        let w = enc_burst.encode_packet(&cipher_4k);
        assert_eq!(w.len(), 4_096 + 8);
        assert_eq!(dec_burst.decode_packet(&w).as_deref(), Ok(cipher_4k.as_slice()));
    }
    let ui_64k = gen_ui_2d(256, 256);
    let ui_w = enc_burst.encode_packet(&ui_64k);
    assert!(ui_w.len() < 1_024);
    assert_eq!(dec_burst.decode_packet(&ui_w).as_deref(), Ok(ui_64k.as_slice()));

    assert_eq!(enc_burst.history_len(), hist_before);
    assert_eq!(dec_burst.history_len(), hist_before);
    assert_eq!(enc_burst.state_seq(), seq_before);
    assert_eq!(dec_burst.state_seq(), seq_before);

    // Counterfactual: burst-interleaved encoder produces exact same wire bytes as clean encoder,
    // and strictly smaller wire bytes than a freshly reset encoder with cold history.
    let probe_pkt = &web_pkts[20];
    let wire_clean = enc_clean.encode_packet(probe_pkt);
    let wire_after_burst = enc_burst.encode_packet(probe_pkt);
    assert_eq!(wire_after_burst, wire_clean);
    assert_eq!(dec_burst.decode_packet(&wire_after_burst).as_deref(), Ok(probe_pkt.as_slice()));

    let mut enc_cold = TunnelEncoder::new();
    enc_cold.reset();
    let wire_cold = enc_cold.encode_packet(probe_pkt);
    assert_ne!(wire_after_burst, wire_cold);
    assert!(wire_after_burst.len() * 2 < wire_cold.len());
}

#[test]
fn tunnel_desync_resync_and_truncation_corruption_fuzz() {
    let web_pkts = build_sequential_web_app_packets(12);
    let mut enc = TunnelEncoder::new();
    let mut dec = TunnelDecoder::new();

    let w0 = enc.encode_packet(&web_pkts[0]);
    let w1 = enc.encode_packet(&web_pkts[1]);
    let w2 = enc.encode_packet(&web_pkts[2]);
    assert_eq!(dec.decode_packet(&w0).as_deref(), Ok(web_pkts[0].as_slice()));

    // Truncation + single-byte corruption fuzz on w1 before accepting w1.
    let saved_hist = dec.history_len();
    let saved_seq = dec.state_seq();
    let mut out = vec![0xEE; 17];
    for cut in 0..w1.len() {
        assert_eq!(dec.decode_packet_into(&w1[..cut], &mut out), Err(TunnelError::Malformed));
        assert!(out.is_empty());
        assert_eq!(dec.history_len(), saved_hist);
        assert_eq!(dec.state_seq(), saved_seq);
    }
    let mut bad = w1.clone();
    for i in 0..bad.len() {
        bad[i] ^= 0x5A;
        let res = dec.decode_packet_into(&bad, &mut out);
        if res.is_err() {
            assert!(out.is_empty());
            assert_eq!(dec.history_len(), saved_hist);
            assert_eq!(dec.state_seq(), saved_seq);
        } else {
            // Restore if a rare non-structural bit happened to pass, though our state must stay synced.
            dec.reset();
            let _ = dec.decode_packet(&w0).unwrap();
        }
        bad[i] ^= 0x5A;
    }

    // Packet loss: feeding w2 when decoder expects seq=1 must fail with Desync without mutating state.
    assert_eq!(
        dec.decode_packet(&w2),
        Err(TunnelError::Desync {
            expected_epoch: 0,
            expected_seq: 1,
            got_epoch: 0,
            got_seq: 2,
        })
    );
    assert_eq!(dec.history_len(), saved_hist);
    assert_eq!(dec.state_seq(), saved_seq);

    // Explicit epoch resync: old-epoch packets rejected, new-epoch stream succeeds cleanly.
    enc.reset_epoch(7);
    dec.reset_epoch(7);
    assert_eq!(dec.decode_packet(&w1), Err(TunnelError::Desync {
        expected_epoch: 7,
        expected_seq: 0,
        got_epoch: 0,
        got_seq: 1,
    }));
    let w_new = enc.encode_packet(&web_pkts[3]);
    assert_eq!(dec.decode_packet(&w_new).as_deref(), Ok(web_pkts[3].as_slice()));
}

#[test]
fn tunnel_geometry_routing_eliminates_4096_cliff_and_routes_2d_tiles() {
    let rust = load_rust_app_corpus();
    let mut rust_4096 = Vec::new();
    let mut rust_4097 = Vec::new();
    for i in 0..24usize {
        let off4096 = (i * 4_096) % (rust.len() - 4_096);
        let off4097 = (i * 4_097) % (rust.len() - 4_097);
        rust_4096.push(rust[off4096..off4096 + 4_096].to_vec());
        rust_4097.push(rust[off4097..off4097 + 4_097].to_vec());
    }
    let json_4096 = build_sequential_web_app_packets_len(24, 4_096);
    let json_4097 = build_sequential_web_app_packets_len(24, 4_097);

    let run_stream = |pkts: &[Vec<u8>], check_stateful: bool| -> usize {
        let mut enc = TunnelEncoder::new();
        let mut dec = TunnelDecoder::new();
        let (mut raw_tot, mut wire_tot) = (0usize, 0usize);
        let (mut wire, mut out) = (Vec::new(), Vec::new());
        for (idx, pkt) in pkts.iter().enumerate() {
            enc.encode_packet_into(pkt, &mut wire);
            assert_eq!(&wire[..5], &MAGIC_ZRANS);
            assert_eq!(wire[5] & 0xC0, 0x40);
            let kind = (wire[5] >> 4) & 3;
            if check_stateful {
                assert!(kind == 1 || kind == 2, "expected stateful kind, got {kind}");
                assert_eq!(enc.state_seq(), (idx + 1) as u64);
            }
            assert_eq!(dec.decode_packet_into(&wire, &mut out), Ok(()));
            assert_eq!(&out, pkt);
            assert_eq!(dec.state_seq(), enc.state_seq());
            raw_tot += pkt.len();
            wire_tot += wire.len();
        }
        ((raw_tot - wire_tot) * 10_000) / raw_tot
    };

    for (label, s4096, s4097) in [("Rust", &rust_4096, &rust_4097), ("Json", &json_4096, &json_4097)] {
        let bps_4096 = run_stream(s4096, false);
        let bps_4097 = run_stream(s4097, true);
        let diff = bps_4096.abs_diff(bps_4097);
        println!(
            "CLIFF_{label}: 4096={:.2}% 4097={:.2}% delta={:.2}pp",
            bps_4096 as f64 / 100.0,
            bps_4097 as f64 / 100.0,
            diff as f64 / 100.0
        );
        assert!(bps_4096 >= 6_800, "{label} 4096 savings {bps_4096} bps < 6800 bps");
        assert!(bps_4097 >= 6_800, "{label} 4097 savings {bps_4097} bps < 6800 bps");
        assert!(diff < 500, "{label} cliff delta {diff} bps >= 500 bps");
    }

    // 3 x 32,768 B (96 KiB > TUNNEL_WINDOW) 1D burst stays stateful via KIND_TUNNEL_LZ.
    let mut enc = TunnelEncoder::new();
    let mut dec = TunnelDecoder::new();
    let big_pkts = build_sequential_web_app_packets_len(3, 32_768);
    for (idx, pkt) in big_pkts.iter().enumerate() {
        let wire = enc.encode_packet(pkt);
        assert_eq!((wire[5] >> 4) & 3, 2, "32 KiB 1D packet must route to KIND_TUNNEL_LZ");
        assert_eq!(enc.state_seq(), (idx + 1) as u64);
        assert_eq!(dec.decode_packet(&wire).as_deref(), Ok(pkt.as_slice()));
        assert_eq!(dec.state_seq(), enc.state_seq());
    }

    // 128x128 (16,384 B) 2D UI tile routes to KIND_STRIDE_BLOCK with zero state mutation.
    let hist_before = enc.history_len();
    let seq_before = enc.state_seq();
    let ui_tile = gen_ui_2d(128, 128);
    let ui_wire = enc.encode_packet(&ui_tile);
    assert_eq!((ui_wire[5] >> 4) & 3, 3, "128x128 2D tile must route to KIND_STRIDE_BLOCK");
    assert_eq!(enc.history_len(), hist_before);
    assert_eq!(enc.state_seq(), seq_before);
    assert_eq!(dec.decode_packet(&ui_wire).as_deref(), Ok(ui_tile.as_slice()));
    assert_eq!(dec.history_len(), hist_before);
    assert_eq!(dec.state_seq(), seq_before);
}

#[cfg(not(debug_assertions))]
#[test]
fn tunnel_release_throughput_and_4k_bypass_latency() {
    let rust = load_rust_app_corpus();
    let ui_1m = gen_ui_2d(1024, 1024);
    let mut s = 0xfeed_face_1234_5678u64;
    let (mut app_off, mut ui_off) = (0usize, 0usize);
    let (mut enc_b, mut app_b, mut ui_b) = (0usize, 0usize, 0usize);
    let (enc_lim, app_lim, ui_lim) = (11_744_051usize, 3_355_443usize, 1_677_721usize);
    let mut pkts: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut idx = 0usize;

    while enc_b < enc_lim || app_b < app_lim || ui_b < ui_lim {
        idx += 1;
        if enc_b < enc_lim && (idx % 10 < 6 || (app_b >= app_lim && ui_b >= ui_lim)) {
            let sz = if (idx & 7) == 0 { 16_384 } else { 4_096 };
            let p = gen_random(sz, lcg(&mut s));
            enc_b += p.len();
            pkts.push((0, p));
        } else if app_b < app_lim && (idx % 10 < 9 || ui_b >= ui_lim) {
            let end = (app_off + 1_400).min(rust.len());
            let p = if end - app_off >= 1_400 {
                rust[app_off..end].to_vec()
            } else {
                rust[..1_400].to_vec()
            };
            app_off = (app_off + 1_400) % rust.len().saturating_sub(1_400).max(1);
            app_b += p.len();
            pkts.push((1, p));
        } else if ui_b < ui_lim {
            let chunk = 65_536usize;
            let p = ui_1m[ui_off..ui_off + chunk].to_vec();
            ui_off = (ui_off + chunk) % ui_1m.len();
            ui_b += p.len();
            pkts.push((2, p));
        }
    }

    let total_in = enc_b + app_b + ui_b;
    let mut enc = TunnelEncoder::new();
    let mut dec = TunnelDecoder::new();
    let mut wires: Vec<Vec<u8>> = pkts
        .iter()
        .map(|(_, p)| vec![0u8; p.len() + 32])
        .collect();
    for w in &mut wires {
        w.clear();
    }
    let mut bypass_us = Vec::new();
    let mut bypass_reuse_us = Vec::new();

    // Warmup bypass path.
    let warm_4k = gen_random(4_096, 0x5555);
    let mut warm_out = Vec::with_capacity(4_128);
    for _ in 0..32 {
        enc.encode_packet_into(&warm_4k, &mut warm_out);
    }

    let (mut app_in, mut app_out) = (0usize, 0usize);
    let t0 = Instant::now();
    for (i, (kind, p)) in pkts.iter().enumerate() {
        let tp = Instant::now();
        enc.encode_packet_into(p, &mut wires[i]);
        if *kind == 0 && p.len() == 4_096 {
            bypass_us.push(tp.elapsed().as_secs_f64() * 1e6);
        }
        if *kind == 1 {
            app_in += p.len();
            app_out += wires[i].len();
        }
    }
    let enc_s = t0.elapsed().as_secs_f64();

    let mut dec_buf = Vec::with_capacity(65_536);
    let t1 = Instant::now();
    for (i, (_, p)) in pkts.iter().enumerate() {
        dec.decode_packet_into(&wires[i], &mut dec_buf).unwrap();
        assert_eq!(&dec_buf, p);
    }
    let dec_s = t1.elapsed().as_secs_f64();

    bypass_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_bypass_us = bypass_us[bypass_us.len() / 2];
    let mb = total_in as f64 / 1_048_576.0;
    let enc_mbps = mb / enc_s;
    let dec_mbps = mb / dec_s;
    let mut tx_buf = vec![0u8; 4_128];
    tx_buf.clear();
    for _ in 0..128 {
        let tp = Instant::now();
        enc.encode_packet_into(&warm_4k, &mut tx_buf);
        bypass_reuse_us.push(tp.elapsed().as_secs_f64() * 1e6);
    }
    bypass_reuse_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_reuse_us = bypass_reuse_us[bypass_reuse_us.len() / 2];

    let app_saved_pct = (1.0 - (app_out as f64 / app_in as f64)) * 100.0;
    println!(
        "MIXED_16M: enc={:.1} MB/s dec={:.1} MB/s app_saved={:.2}% ({}->{}) \
         bypass_4k_med={:.3} us reuse_4k_med={:.3} us",
        enc_mbps, dec_mbps, app_saved_pct, app_in, app_out, med_bypass_us, med_reuse_us
    );

    assert!(app_saved_pct >= 68.0, "app_saved_pct={app_saved_pct:.2}% < 68%");
    assert!(enc_mbps >= 300.0, "enc_mbps={enc_mbps:.1} < 300 MB/s");
    assert!(dec_mbps >= 800.0, "dec_mbps={dec_mbps:.1} < 800 MB/s");
    assert!(med_bypass_us < 0.6, "med_bypass_us={med_bypass_us:.3} us >= 0.6 us");
}
