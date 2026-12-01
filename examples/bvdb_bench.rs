#![forbid(unsafe_code)]
//! Live comparison of `ZRANS` vs legacy `zero_rans::compress`/`compress_lz2d`, `zstd -19`, `gzip -9`, `xz -9`
//! on the exact `BVDB0001` corpora (`Web Feed`, `2D UI Stream`, `32 B Columnar`, `1,200 B Wide`, `YUV420`).

use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;
use zero_rans::video::Yuv420Frame;
use zero_rans::zrans::{ZransDecoder, ZransEncoder, ZransProfile};
use zero_rans::{compress, compress_lz2d, decompress, decompress_lz2d};

struct SplitMix64(u64);
impl SplitMix64 {
    const fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize { (self.next_u64() as usize) % bound }
}

fn build_ui_2d_corpus() -> (Vec<u8>, usize) {
    let (w, h) = (256usize, 256usize);
    let mut buf = vec![0u8; w * h];
    let mut rng = SplitMix64::new(0x2D01_FACE);
    for y in 0..h {
        for x in 0..w {
            let bg = (((x * 3 + y * 5) >> 3) + 20) as u8;
            let v = if y < 24 {
                if (x & 31) < 4 { 220u8 } else { (32 + (x >> 2)) as u8 }
            } else if ((16..112).contains(&x) || (136..232).contains(&x)) && (36..140).contains(&y) {
                let (lx, ly) = (if x >= 136 { x - 136 } else { x - 16 }, y - 36);
                if lx == 0 || lx == 95 || ly == 0 || ly == 103 { 245u8 }
                else if (ly % 16) == 8 && (8..88).contains(&lx) { 180u8 }
                else { (60 + ((lx + ly * 2) >> 1)) as u8 }
            } else if (156..244).contains(&y) {
                let val = (((x * 5 + y * 7) >> 3) as i32) + ((rng.next_usize(3) as i32) - 1);
                u8::try_from(val).unwrap_or(if val < 0 { 0 } else { 255 })
            } else { bg };
            buf[y * w + x] = v;
        }
    }
    (buf, w)
}

fn build_columnar_32b_corpus() -> (Vec<u8>, usize) {
    let (stride, n_rec) = (32usize, 2048usize);
    let mut out = Vec::with_capacity(n_rec * stride);
    let mut rng = SplitMix64::new(0xC010_3232);
    let (mut ts, mut px) = (1_732_000_000_000u64, 91_250_000i32);
    let tags: [&[u8; 8]; 8] = [
        b"BTC-PERP", b"ETH-PERP", b"SOL-PERP", b"AVAXPERP",
        b"LINKPERP", b"ARB-PERP", b"SUI-PERP", b"DOGEPERP",
    ];
    for i in 0..n_rec {
        ts = ts.wrapping_add(25 + (rng.next_usize(15) as u64));
        px = px.wrapping_add((rng.next_usize(17) as i32) - 8);
        let qty = ((rng.next_usize(64) + 1) as u32) * 5;
        let flags = ((i & 7) as u32) | (((i % 19 == 0) as u32) << 8);
        out.extend_from_slice(&ts.to_le_bytes());
        out.extend_from_slice(&px.to_le_bytes());
        out.extend_from_slice(&qty.to_le_bytes());
        out.extend_from_slice(tags[(i / 4) & 7]);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(i as u32).to_le_bytes());
    }
    (out, stride)
}

fn build_wide_1200b_corpus() -> Vec<u8> {
    let rows = 64usize;
    let mut out = Vec::with_capacity(rows * 1200);
    let mut rng = SplitMix64::new(0x1200_50C0);
    let regions = ["ch-zrh", "is-rek", "de-fra", "nl-ams", "us-iad", "jp-nrt", "sg-sin", "gb-lhr"];
    for c in 0..10usize {
        let mut v = 1_732_700_000_000u64 + (c as u64) * 100_000;
        for _ in 0..rows { v = v.wrapping_add(15 + (rng.next_usize(9) as u64)); out.extend_from_slice(&v.to_le_bytes()); }
    }
    for c in 0..20usize {
        let mut g = 40_000i32 + (c as i32) * 1250;
        for _ in 0..rows { g = g.wrapping_add((rng.next_usize(13) as i32) - 6); out.extend_from_slice(&g.to_le_bytes()); }
    }
    for c in 0..10usize {
        for r in 0..rows {
            let s = format!("col{:02}:{}:tls13:hop2:row{:03}     ", c, regions[(r + c) & 7], r);
            out.extend_from_slice(&s.as_bytes()[..32]);
        }
    }
    for c in 0..10usize {
        for r in 0..rows {
            let ms = 9 + rng.next_usize(18);
            let s = format!(
                "svc=edge-{:02} pop={} proto=bvpn0001 rtt={:02}ms ok=1 seq={:04}                 ",
                c, regions[(r / 2 + c) & 7], ms, r * 10 + c
            );
            out.extend_from_slice(&s.as_bytes()[..72]);
        }
    }
    out
}

fn ext_len(bin: &str, args: &[&str], data: &[u8]) -> usize {
    let mut ch = Command::new(bin).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = ch.stdin.take().unwrap();
    let owned = data.to_vec();
    let w = std::thread::spawn(move || { let _ = stdin.write_all(&owned); });
    let out = ch.wait_with_output().unwrap();
    let _ = w.join();
    assert!(out.status.success());
    out.stdout.len()
}

fn build_web_feed_corpus() -> Vec<u8> {
    if let Ok(path) = std::env::var("ZRANS_WEB_CORPUS") {
        if let Ok(bytes) = fs::read(path) {
            if !bytes.is_empty() {
                return bytes;
            }
        }
    }
    let mut out = String::with_capacity(40_960);
    out.push_str(
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>ZRANS Telemetry Console</title><style>\
         body{font-family:system-ui,sans-serif;margin:0;background:#0b1020;color:#e5e7eb}\
         .card{border:1px solid #1f2937;border-radius:8px;padding:12px;margin:8px}\
         .metric{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}\
         </style></head><body><main id=\"app\">\n",
    );
    let regions = ["us-east", "eu-central", "ap-northeast", "us-west", "eu-west", "ap-south"];
    let mut rng = SplitMix64::new(0xFEED_0404);
    for i in 0..240usize {
        let reg = regions[i % regions.len()];
        let rtt = 8 + rng.next_usize(35);
        let saved = 58 + rng.next_usize(26);
        let kbps = 12_000 + rng.next_usize(85_000);
        out.push_str(&format!(
            "<section class=\"card\" data-node=\"edge-{:03}\" data-region=\"{}\">\
             <div class=\"metric\"><span>node=edge-{:03}</span><span>rtt={}ms</span>\
             <span>saved={}%</span><span>rate={}kbps</span></div></section>\n",
            i, reg, i, rtt, saved, kbps
        ));
    }
    out.push_str(
        "<script>const cards=document.querySelectorAll('.card');\
         for(const c of cards){c.dataset.ok='1';}</script></main></body></html>\n",
    );
    out.into_bytes()
}

fn main() {
    let web = build_web_feed_corpus();
    let (ui, ui_s) = build_ui_2d_corpus();
    let (col32, col_s) = build_columnar_32b_corpus();
    let wide = build_wide_1200b_corpus();
    let mut yuv_raw = Vec::new();
    for f in 0..4usize {
        let fr = Yuv420Frame::synth_natural_motion(128, 96, f).unwrap();
        yuv_raw.extend_from_slice(&fr.y);
        yuv_raw.extend_from_slice(&fr.u);
        yuv_raw.extend_from_slice(&fr.v);
    }

    let (mut enc, mut dec) = (ZransEncoder::new(), ZransDecoder::new());
    let rows: [(&str, &[u8], Option<usize>); 5] = [
        ("Web Feed", &web, None),
        ("2D UI Stream", &ui, Some(ui_s)),
        ("32 B Columnar", &col32, Some(col_s)),
        ("1,200 B Wide", &wide, None),
        ("YUV420 4f Raw", &yuv_raw, Some(128)),
    ];
    println!(
        "{:<15} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}  Old(us) ZR-Max(us) ZR-Fast(us)  Beat-xz9?",
        "BVDB0001 Row", "Raw", "LegacyZR", "ZR-Fast", "ZR-Max", "zstd-19", "gzip-9", "xz-9"
    );
    let mut wins = 0usize;
    for (name, data, stride) in rows {
        let t_old = Instant::now();
        let old = if let Some(s) = stride {
            let c = compress_lz2d(data, s).unwrap();
            assert_eq!(decompress_lz2d(&c, s).unwrap(), data);
            c
        } else {
            let c = compress(data).unwrap();
            assert_eq!(decompress(&c).unwrap(), data);
            c
        };
        let old_us = t_old.elapsed().as_micros();

        let t_f = Instant::now();
        let zf = enc.compress_stream(data, ZransProfile::VpnFast);
        let zf_us = t_f.elapsed().as_micros();
        assert_eq!(dec.decompress(&zf).as_deref(), Some(data));

        let t_m = Instant::now();
        let zm = enc.compress_stream(data, ZransProfile::MaxRatio);
        let zm_us = t_m.elapsed().as_micros();
        assert_eq!(dec.decompress(&zm).as_deref(), Some(data));

        let z19 = ext_len("zstd", &["-19", "-q", "-c"], data);
        let gz9 = ext_len("gzip", &["-9", "-c"], data);
        let xz9 = ext_len("xz", &["-9", "-c"], data);
        let beat = zm.len() < xz9;
        if beat { wins += 1; }
        let tag = if beat { "YES" } else { "NO" };
        println!(
            "{:<15} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}  {:>7} {:>10} {:>11}  {}",
            name, data.len(), old.len(), zf.len(), zm.len(), z19, gz9, xz9, old_us, zm_us, zf_us, tag
        );
    }
    println!("BVDB0001 Beat-xz9: {}/5", wins);
    assert_eq!(wins, 5, "expected 5/5 Beat-xz9 across BVDB0001 corpora");
}
