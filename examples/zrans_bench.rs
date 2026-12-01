#![forbid(unsafe_code)]
//! Live `ZRANS` benchmark and verification harness against `zstd -3`, `zstd -19`, `bzip2 -9`, `xz -9`.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;
use zero_rans::zrans::bwt_block::{
    decode_bwt_block, decode_bwt_block_1way_ref, encode_bwt_block, x86_branch_transform, BwtScratch,
};
use zero_rans::zrans::filters::is_incompressible_fast;
use zero_rans::zrans::{
    compress_stream, decompress_stream, select_block_mode, DeadzoneQuantizer, ResidualFrontend,
    TunnelDecoder, TunnelEncoder, TunnelError, ZransDecoder, ZransEncoder, ZransProfile,
    MAGIC_ZRANS, MODE_RAW,
};

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

fn gen_ui_2d(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = if x < (w >> 2) { ((x >> 1) + (y >> 1)) & 255 }
                else if (y & 31) < 2 { 240 }
                else if x > (w >> 1) && y > (h >> 1) && x < (w * 3) / 4 && y < (h * 3) / 4 { 40 }
                else { (180usize + (x >> 3) + (y >> 3)) & 255 };
            out[y * w + x] = v as u8;
        }
    }
    out
}

fn gen_col32(n: usize) -> Vec<u8> {
    let (mut out, mut s) = (vec![0u8; n], 0x1122_3344_5566_7788u64);
    for row in 0..(n / 32) {
        let base = row * 32;
        for col in 0..4usize {
            let v = ((row as u64) * (17 + col as u64 * 13) + (col as u64) * 1000).wrapping_add(lcg(&mut s) & 3);
            out[base + col * 8..base + (col + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn gen_iid(n: usize) -> Vec<u8> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..n).map(|_| (((lcg(&mut s) >> 33) % 11) as i8 - 5) as u8).collect()
}

fn gen_perm16(n: usize) -> Vec<u8> {
    let (mut out, mut s) = (Vec::with_capacity(n), 0xabcd_ef01_2345_6789u64);
    let mut base: Vec<u8> = (0..16u8).map(|i| i.wrapping_mul(13).wrapping_add(5)).collect();
    while out.len() < n {
        let a = (lcg(&mut s) >> 40) as usize & 15;
        let b = (lcg(&mut s) >> 40) as usize & 15;
        base.swap(a, b);
        out.extend_from_slice(&base);
    }
    out.truncate(n);
    out
}

fn gen_random(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| (lcg(&mut s) >> 56) as u8).collect()
}

fn collect_rs_corpus(dir: &Path, out: &mut Vec<u8>) {
    let Ok(rd) = fs::read_dir(dir) else { return; };
    let mut ents: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    ents.sort();
    for p in ents {
        if p.is_dir() { collect_rs_corpus(&p, out); }
        else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            if let Ok(b) = fs::read(&p) { out.extend_from_slice(&b); }
        }
    }
}

fn run_ext(bin: &str, enc_args: &[&str], dec_args: &[&str], data: &[u8]) -> Option<(usize, f64, f64)> {
    let pipe_run = |args: &[&str], inp: &[u8]| -> Option<(Vec<u8>, f64)> {
        let t0 = Instant::now();
        let mut ch = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut stdin = ch.stdin.take()?;
        let owned = inp.to_vec();
        let writer = std::thread::spawn(move || { let _ = stdin.write_all(&owned); });
        let out = ch.wait_with_output().ok()?;
        let _ = writer.join();
        if !out.status.success() { return None; }
        Some((out.stdout, t0.elapsed().as_secs_f64()))
    };
    let (wire, et) = pipe_run(enc_args, data)?;
    let (dec, dt) = pipe_run(dec_args, &wire)?;
    if dec != data { return None; }
    let mb = data.len() as f64 / 1_048_576.0;
    Some((wire.len(), mb / et.max(1e-9), mb / dt.max(1e-9)))
}

fn bench_zrans(enc: &mut ZransEncoder, dec: &mut ZransDecoder, data: &[u8], prof: ZransProfile, iters: usize) -> (usize, f64, f64) {
    let mut wire = Vec::new();
    let mut out = Vec::new();
    enc.compress_stream_into(data, prof, &mut wire);
    assert!(dec.decompress_into(&wire, &mut out).is_some() && out == data);
    let t0 = Instant::now();
    for _ in 0..iters { enc.compress_stream_into(data, prof, &mut wire); }
    let et = t0.elapsed().as_secs_f64() / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters { assert!(dec.decompress_into(&wire, &mut out).is_some()); }
    let dt = t1.elapsed().as_secs_f64() / iters as f64;
    let mb = data.len() as f64 / 1_048_576.0;
    (wire.len(), mb / et.max(1e-9), mb / dt.max(1e-9))
}

fn build_vpn_16m_mix(rust_src: &[u8], ui_1m: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut pkts: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut s = 0xfeed_face_1234_5678u64;
    let (mut app_off, mut ui_off) = (0usize, 0usize);
    // Strict byte-weighted mix: 11.2 MiB encrypted (1400B + 16KiB), 3.2 MiB 1400B app, 1.6 MiB UI tiles.
    let (mut enc_b, mut app_b, mut ui_b) = (0usize, 0usize, 0usize);
    let (enc_lim, app_lim, ui_lim) = (11_744_051usize, 3_355_443usize, 1_677_721usize);
    let mut idx = 0usize;
    while enc_b < enc_lim || app_b < app_lim || ui_b < ui_lim {
        idx += 1;
        if enc_b < enc_lim && (idx % 10 < 6 || (app_b >= app_lim && ui_b >= ui_lim)) {
            let sz = if (idx & 7) == 0 { 16_384 } else { 1_400 };
            let p = gen_random(sz, lcg(&mut s));
            enc_b += p.len();
            pkts.push((0, p));
        } else if app_b < app_lim && (idx % 10 < 9 || ui_b >= ui_lim) {
            let end = (app_off + 1_400).min(rust_src.len());
            let p = if end - app_off >= 1_400 {
                rust_src[app_off..end].to_vec()
            } else {
                rust_src[..1_400].to_vec()
            };
            app_off = (app_off + 1_400) % rust_src.len().saturating_sub(1_400).max(1);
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
    pkts
}

fn suite1_vpn(enc: &mut ZransEncoder, dec: &mut ZransDecoder, pkts: &[(u8, Vec<u8>)]) -> (usize, f64) {
    println!("=== SUITE 1: VPN 16 MiB Strict Byte-Weighted Tunnel (70% Enc, 20% 1400B App, 10% UI) ===");
    let total_in: usize = pkts.iter().map(|(_, p)| p.len()).sum();
    let mut wires: Vec<Vec<u8>> = pkts.iter().map(|(_, p)| vec![0u8; p.len() + 64]).collect();
    for w in &mut wires { w.clear(); }
    let mut enc_us: Vec<f64> = Vec::new();
    let (mut raw_in, mut raw_out, mut app_in, mut app_out, mut ui_in, mut ui_out) = (0, 0, 0, 0, 0, 0);
    let mut tmp = Vec::with_capacity(4096);
    for (_, p) in pkts.iter().take(16) { enc.compress_packet_into(p, ZransProfile::VpnFast, &mut tmp); }
    let t0 = Instant::now();
    for (i, (kind, p)) in pkts.iter().enumerate() {
        let tp = Instant::now();
        enc.compress_packet_into(p, ZransProfile::VpnFast, &mut wires[i]);
        if *kind == 0 && p.len() == 1_400 { enc_us.push(tp.elapsed().as_secs_f64() * 1e6); }
        match kind {
            0 => { raw_in += p.len(); raw_out += wires[i].len(); }
            1 => { app_in += p.len(); app_out += wires[i].len(); }
            _ => { ui_in += p.len(); ui_out += wires[i].len(); }
        }
    }
    let enc_s = t0.elapsed().as_secs_f64();
    let mut dec_buf = Vec::with_capacity(65_536);
    let t1 = Instant::now();
    for (i, (_, p)) in pkts.iter().enumerate() {
        assert!(dec.decompress_into(&wires[i], &mut dec_buf).is_some() && dec_buf == *p);
    }
    let dec_s = t1.elapsed().as_secs_f64();
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = enc_us[enc_us.len() / 2];
    let p99 = enc_us[(enc_us.len() * 99) / 100];
    let tot_out = raw_out + app_out + ui_out;
    let mb = total_in as f64 / 1_048_576.0;
    let comp_in = app_in + ui_in;
    let comp_out = app_out + ui_out;
    let app_saved = (1.0 - app_out as f64 / app_in as f64) * 100.0;
    println!(
        "  Stateless: Pkts={} | In={} B -> Out={} B (saved {:.1}%, compressible saved {:.1}%)",
        pkts.len(), total_in, tot_out,
        (1.0 - tot_out as f64 / total_in as f64) * 100.0,
        (1.0 - comp_out as f64 / comp_in as f64) * 100.0,
    );
    println!(
        "  Per-Packet Encode: {:.1} MB/s | Decode: {:.1} MB/s | Enc-1400B bypass: med {:.2} us, p99 {:.2} us",
        mb / enc_s, mb / dec_s, med, p99,
    );
    println!(
        "  Breakdown: Enc {}->{} B | App {}->{} B ({:.1}% saved) | UI {}->{} B ({:.1}% saved)",
        raw_in, raw_out, app_in, app_out, app_saved, ui_in, ui_out,
        (1.0 - ui_out as f64 / ui_in as f64) * 100.0,
    );
    (tot_out, app_saved)
}

fn suite1b_stateful_tunnel(pkts: &[(u8, Vec<u8>)], stateless_tot_out: usize, stateless_app_saved: f64) {
    println!("\n=== SUITE 1B: Stateful TunnelEncoder vs Stateless (Same 16 MiB VPN Mix) ===");
    let total_in: usize = pkts.iter().map(|(_, p)| p.len()).sum();
    let mut tenc = TunnelEncoder::new();
    let mut tdec = TunnelDecoder::new();
    let mut wires: Vec<Vec<u8>> = pkts.iter().map(|(_, p)| vec![0u8; p.len() + 64]).collect();
    for w in &mut wires { w.clear(); }

    let warm_4k = gen_random(4_096, 0x4b4b_1234);
    let mut warm_buf = Vec::with_capacity(4_160);
    for _ in 0..32 { tenc.encode_packet_into(&warm_4k, &mut warm_buf); }
    tenc.reset();

    let mut enc_us: Vec<f64> = Vec::new();
    let (mut raw_out, mut app_in, mut app_out, mut ui_in, mut ui_out) = (0, 0, 0, 0, 0);
    let t0 = Instant::now();
    for (i, (kind, p)) in pkts.iter().enumerate() {
        let tp = Instant::now();
        tenc.encode_packet_into(p, &mut wires[i]);
        if *kind == 0 && p.len() == 1_400 { enc_us.push(tp.elapsed().as_secs_f64() * 1e6); }
        match kind {
            0 => { raw_out += wires[i].len(); }
            1 => { app_in += p.len(); app_out += wires[i].len(); }
            _ => { ui_in += p.len(); ui_out += wires[i].len(); }
        }
    }
    let enc_s = t0.elapsed().as_secs_f64();

    let mut dec_buf = Vec::with_capacity(65_536);
    let t1 = Instant::now();
    for (i, (_, p)) in pkts.iter().enumerate() {
        tdec.decode_packet_into(&wires[i], &mut dec_buf).unwrap();
        assert_eq!(&dec_buf, p);
    }
    let dec_s = t1.elapsed().as_secs_f64();

    let mut bypass_4k_us = Vec::with_capacity(256);
    for _ in 0..256 {
        let tp = Instant::now();
        tenc.encode_packet_into(&warm_4k, &mut warm_buf);
        bypass_4k_us.push(tp.elapsed().as_secs_f64() * 1e6);
    }
    enc_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    bypass_4k_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_1400 = enc_us[enc_us.len() / 2];
    let p99_1400 = enc_us[(enc_us.len() * 99) / 100];
    let med_4k = bypass_4k_us[bypass_4k_us.len() / 2];

    let tot_out = raw_out + app_out + ui_out;
    let mb = total_in as f64 / 1_048_576.0;
    let enc_mbps = mb / enc_s;
    let dec_mbps = mb / dec_s;
    let app_saved = (1.0 - app_out as f64 / app_in as f64) * 100.0;
    let comp_in = app_in + ui_in;
    let comp_out = app_out + ui_out;
    println!(
        "  Stateful : Pkts={} | In={} B -> Out={} B (saved {:.1}%, compressible saved {:.1}%)",
        pkts.len(), total_in, tot_out,
        (1.0 - tot_out as f64 / total_in as f64) * 100.0,
        (1.0 - comp_out as f64 / comp_in as f64) * 100.0,
    );
    println!(
        "  Tunnel Encode: {:.1} MB/s | Decode: {:.1} MB/s | 1400B med {:.3} us (p99 {:.3}) | 4K-Direct med {:.3} us",
        enc_mbps, dec_mbps, med_1400, p99_1400, med_4k,
    );
    println!(
        "  A/B Delta: App {:.1}% vs {:.1}% ({:+.1} pp) | Total wire {:+} B",
        app_saved, stateless_app_saved, app_saved - stateless_app_saved,
        tot_out as isize - stateless_tot_out as isize,
    );

    // Non-eviction + epoch resync counterfactual: 128 KiB 4K-Direct burst + 64 KiB UI tile causes 0 eviction.
    let app_pkts: Vec<&[u8]> = pkts.iter().filter(|(k, _)| *k == 1).map(|(_, p)| p.as_slice()).take(25).collect();
    let (mut e_clean, mut e_burst, mut d_burst) = (TunnelEncoder::new(), TunnelEncoder::new(), TunnelDecoder::new());
    for p in &app_pkts[..24] {
        let _ = e_clean.encode_packet(p);
        let w = e_burst.encode_packet(p);
        assert_eq!(d_burst.decode_packet(&w).as_deref(), Ok(*p));
    }
    let (h_before, s_before) = (e_burst.history_len(), e_burst.state_seq());
    for i in 0..32u64 {
        let c4k = gen_random(4_096, 0x9900_0000 + i);
        let cw = e_burst.encode_packet(&c4k);
        assert_eq!(cw.len(), 4_096 + 8);
        assert_eq!(&cw[..5], &MAGIC_ZRANS);
        assert_eq!(cw[5] & 0xC0, 0x40);
        assert_eq!(d_burst.decode_packet(&cw).as_deref(), Ok(c4k.as_slice()));
    }
    if let Some((_, ui_pkt)) = pkts.iter().find(|(k, _)| *k == 2) {
        let uw = e_burst.encode_packet(ui_pkt);
        assert_eq!(d_burst.decode_packet(&uw).as_deref(), Ok(ui_pkt.as_slice()));
    }
    assert_eq!(e_burst.history_len(), h_before);
    assert_eq!(e_burst.state_seq(), s_before);
    let w_clean = e_clean.encode_packet(app_pkts[24]);
    let w_burst = e_burst.encode_packet(app_pkts[24]);
    assert_eq!(w_burst, w_clean);
    assert_eq!(d_burst.decode_packet(&w_burst).as_deref(), Ok(app_pkts[24]));

    e_burst.reset_epoch(1);
    d_burst.reset_epoch(1);
    assert!(matches!(d_burst.decode_packet(&w_burst), Err(TunnelError::Desync { expected_epoch: 1, .. })));
    let w_resync = e_burst.encode_packet(app_pkts[0]);
    assert_eq!(d_burst.decode_packet(&w_resync).as_deref(), Ok(app_pkts[0]));

    assert!(app_saved >= 68.0, "app_saved={app_saved:.2}% < 68%");
    assert!(enc_mbps >= 300.0, "enc_mbps={enc_mbps:.1} < 300 MB/s");
    assert!(dec_mbps >= 800.0, "dec_mbps={dec_mbps:.1} < 800 MB/s");
    assert!(med_4k < 0.6, "med_4k={med_4k:.3} us >= 0.6 us");
    println!("  Suite 1B PASS: App {:.1}% (>=68%), Enc {:.1} MB/s (>=300), Dec {:.1} MB/s (>=800), 4K {:.3} us (<0.6), 0 eviction.",
        app_saved, enc_mbps, dec_mbps, med_4k);
}

fn suite2_64k(enc: &mut ZransEncoder, dec: &mut ZransDecoder, rust_src: &[u8]) -> usize {
    println!("\n=== SUITE 2: 64 KiB 6-Workload Shootout (ZRANS vs zstd-3 / zstd-19 / bzip2-9 / xz-9) ===");
    let isa64 = if rust_src.len() >= 65_536 { rust_src[..65_536].to_vec() } else { gen_ui_2d(256, 256) };
    let cases: [(&str, Vec<u8>); 6] = [
        ("UI-256", gen_ui_2d(256, 256)),
        ("Col32", gen_col32(65_536)),
        ("IID", gen_iid(65_536)),
        ("Perm16", gen_perm16(65_536)),
        ("Rust64K", isa64),
        ("Random", gen_random(65_536, 0xdead_beef_cafe_babe)),
    ];
    println!(
        "{:<10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}  Beat-xz9?",
        "Workload", "ZR-Fast", "ZR-Max", "zstd-3", "zstd-19", "bzip2-9", "xz-9"
    );
    let mut wins = 0usize;
    for (name, data) in &cases {
        let (sf, _, _) = bench_zrans(enc, dec, data, ZransProfile::VpnFast, 5);
        let (sm, _, _) = bench_zrans(enc, dec, data, ZransProfile::MaxRatio, 3);
        let z3 = run_ext("zstd", &["-3", "-c"], &["-d", "-c"], data).map_or(0, |x| x.0);
        let z19 = run_ext("zstd", &["-19", "-c"], &["-d", "-c"], data).map_or(0, |x| x.0);
        let bz = run_ext("bzip2", &["-9", "-c"], &["-d", "-c"], data).map_or(0, |x| x.0);
        let xz = run_ext("xz", &["-9", "-c"], &["-d", "-c"], data).map_or(0, |x| x.0);
        let beat = sm < xz;
        if beat { wins += 1; }
        let win = if beat { "YES" } else { "NO" };
        println!("{:<10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}  {}", name, sf, sm, z3, z19, bz, xz, win);
    }
    println!("  Suite 2 Beat-xz9: {}/6", wins);
    wins
}

fn suite3_corpus(enc: &mut ZransEncoder, dec: &mut ZransDecoder, rust_src: &[u8], elf: &[u8], ui_1m: &[u8]) -> usize {
    println!("\n=== SUITE 3: 7.28 MiB Real Host Corpus (ZRANS vs zstd-3 / zstd-19 / bzip2-9 / xz-9) ===");
    let cases: [(&str, &[u8]); 3] = [
        ("rust_src", rust_src),
        ("zero-cc ELF", elf),
        ("ui_2d 1024", ui_1m),
    ];
    let (mut tot_in, mut tot_zf, mut tot_zm, mut tot_z3, mut tot_z19, mut tot_bz, mut tot_xz) = (0, 0, 0, 0, 0, 0, 0);
    let mut wins = 0usize;
    for (name, data) in cases {
        if data.is_empty() { continue; }
        let (sf, ef, df) = bench_zrans(enc, dec, data, ZransProfile::VpnFast, 2);
        let (sm, em, dm) = bench_zrans(enc, dec, data, ZransProfile::MaxRatio, 1);
        let z3 = run_ext("zstd", &["-3", "-c"], &["-d", "-c"], data).unwrap_or((0, 0.0, 0.0));
        let z19 = run_ext("zstd", &["-19", "-c"], &["-d", "-c"], data).unwrap_or((0, 0.0, 0.0));
        let bz = run_ext("bzip2", &["-9", "-c"], &["-d", "-c"], data).unwrap_or((0, 0.0, 0.0));
        let xz = run_ext("xz", &["-9", "-c"], &["-d", "-c"], data).unwrap_or((0, 0.0, 0.0));
        tot_in += data.len(); tot_zf += sf; tot_zm += sm;
        tot_z3 += z3.0; tot_z19 += z19.0; tot_bz += bz.0; tot_xz += xz.0;
        let diff_xz = sm as isize - xz.0 as isize;
        if sm < xz.0 { wins += 1; }
        println!("--- {} ({} B) | ZR-Max vs xz-9: {:+} B ({}) ---", name, data.len(), diff_xz, if sm < xz.0 { "WIN" } else { "LOSS" });
        println!("  ZR-VpnFast : {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", sf, data.len() as f64 / sf as f64, ef, df);
        println!("  ZR-MaxRatio: {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", sm, data.len() as f64 / sm as f64, em, dm);
        println!("  zstd -3    : {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", z3.0, data.len() as f64 / z3.0.max(1) as f64, z3.1, z3.2);
        println!("  zstd -19   : {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", z19.0, data.len() as f64 / z19.0.max(1) as f64, z19.1, z19.2);
        println!("  bzip2 -9   : {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", bz.0, data.len() as f64 / bz.0.max(1) as f64, bz.1, bz.2);
        println!("  xz -9      : {:>9} B ({:.2}x) | enc {:>6.1} MB/s | dec {:>6.1} MB/s", xz.0, data.len() as f64 / xz.0.max(1) as f64, xz.1, xz.2);
    }
    println!(
        "\nCOMBINED ({} B): ZR-Fast={} | ZR-Max={} | zstd-3={} | zstd-19={} | bzip2-9={} | xz-9={} | ZR-Max vs xz-9: {:+} B | Suite 3 Beat-xz9: {}/3",
        tot_in, tot_zf, tot_zm, tot_z3, tot_z19, tot_bz, tot_xz, tot_zm as isize - tot_xz as isize, wins,
    );
    wins
}

fn suite4_knockouts_and_fuzz(enc: &mut ZransEncoder, dec: &mut ZransDecoder) {
    println!("\n=== SUITE 4: Knockouts (K1..K6), x86 Bijection, 8-Way vs 1-Way BWT Parity, Fuzz ===");
    let rand4k = gen_random(4096, 0x1111_2222);
    let zeros4k = vec![0u8; 4096];
    assert!(is_incompressible_fast(&rand4k));
    assert!(!is_incompressible_fast(&zeros4k));
    assert_ne!(select_block_mode(&rand4k, ZransProfile::VpnFast), select_block_mode(&gen_ui_2d(64, 64), ZransProfile::VpnFast));
    assert_eq!(select_block_mode(&rand4k, ZransProfile::VpnFast), MODE_RAW);

    // x86 branch filter exact bijection on adversarial random + synthetic CALL/JMP/Jcc streams
    let mut x86_adv = gen_random(16_384, 0x9988_7766);
    for i in (0..16_000).step_by(23) {
        x86_adv[i] = if (i & 1) == 0 { 0xE8 } else { 0xE9 };
        x86_adv[i + 4] = if (i & 2) == 0 { 0x00 } else { 0xFF };
    }
    let orig = x86_adv.clone();
    let hits = x86_branch_transform(&mut x86_adv, false);
    assert!(hits > 100 && x86_adv != orig);
    let inv_hits = x86_branch_transform(&mut x86_adv, true);
    assert_eq!(inv_hits, hits);
    assert_eq!(x86_adv, orig);

    // 8-way vs 1-way BWT parity
    let mut bsc = BwtScratch::new();
    let bwt_src = gen_iid(70_000);
    let mut bwt_wire = Vec::new();
    encode_bwt_block(&mut bsc, &bwt_src, &mut bwt_wire);
    let (mut d8, mut d1) = (Vec::new(), Vec::new());
    assert_eq!(decode_bwt_block(&mut bsc, &bwt_wire, bwt_src.len(), &mut d8), Some(bwt_wire.len()));
    assert_eq!(decode_bwt_block_1way_ref(&mut bsc, &bwt_wire, bwt_src.len(), &mut d1), Some(bwt_wire.len()));
    assert_eq!(d8, bwt_src);
    assert_eq!(d1, bwt_src);

    // ResidualFrontend knockout
    let sig: Vec<u8> = (0..4096usize).map(|i| ((i * 5) & 255) as u8).collect();
    let (q1, q8) = (DeadzoneQuantizer { step: 1 }, DeadzoneQuantizer { step: 8 });
    let (w1, w8) = (compress_stream(&q1.quantize(&sig), ZransProfile::VpnFast), compress_stream(&q8.quantize(&sig), ZransProfile::VpnFast));
    assert_ne!(w1.len(), w8.len());
    assert_eq!(decompress_stream(&w8), Some(q8.quantize(&sig)));

    // Truncation + bit-flip fuzz
    let sample = gen_ui_2d(128, 128);
    let wire = enc.compress_stream(&sample, ZransProfile::MaxRatio);
    for cut in 0..wire.len() { assert!(dec.decompress(&wire[..cut]).is_none()); }
    let mut mut_w = wire.clone();
    for i in 0..mut_w.len().min(256) {
        mut_w[i] ^= 0x55;
        let _ = dec.decompress(&mut_w);
        mut_w[i] ^= 0x55;
    }
    println!("  ALL knockouts, x86 bijection, 8-way/1-way parity, and truncation/flip fuzz PASSED.");
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut rust_src = Vec::new();
    if let Ok(extra) = std::env::var("ZRANS_RUST_SRC_DIRS") {
        for dir in extra.split(':').filter(|s| !s.is_empty()) {
            collect_rs_corpus(Path::new(dir), &mut rust_src);
        }
    } else {
        if let Some(parent) = manifest_dir.parent() {
            collect_rs_corpus(&parent.join("zero-cc/src"), &mut rust_src);
            collect_rs_corpus(&parent.join("zero-check/src"), &mut rust_src);
        }
        collect_rs_corpus(&manifest_dir.join("src"), &mut rust_src);
    }
    if rust_src.len() > 2_951_278 { rust_src.truncate(2_951_278); }
    let elf = std::env::var("ZRANS_ELF_PATH")
        .ok()
        .and_then(|p| fs::read(p).ok())
        .or_else(|| {
            manifest_dir
                .parent()
                .and_then(|p| fs::read(p.join("zero-cc/target/release/zero-cc")).ok())
        })
        .or_else(|| fs::read("/usr/bin/git").ok())
        .or_else(|| std::env::current_exe().ok().and_then(|p| fs::read(p).ok()))
        .unwrap_or_default();
    let ui_1m = gen_ui_2d(1024, 1024);
    let pkts = build_vpn_16m_mix(&rust_src, &ui_1m);

    let (mut enc, mut dec) = (ZransEncoder::new(), ZransDecoder::new());
    let (stat_out, stat_app_saved) = suite1_vpn(&mut enc, &mut dec, &pkts);
    suite1b_stateful_tunnel(&pkts, stat_out, stat_app_saved);
    let w2 = suite2_64k(&mut enc, &mut dec, &rust_src);
    let w3 = suite3_corpus(&mut enc, &mut dec, &rust_src, &elf, &ui_1m);
    assert_eq!(w2 + w3, 9, "expected 9/9 Beat-xz9 across Suite 2 + Suite 3");
    println!("  Total zrans_bench Beat-xz9: {}/9", w2 + w3);
    suite4_knockouts_and_fuzz(&mut enc, &mut dec);
}
