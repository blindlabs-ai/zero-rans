#![forbid(unsafe_code)]
//! Counterfactual laws for dual-coprime non-aliasing pre-gate and wire roundtrips.

use zero_rans::zrans::filters::is_incompressible_fast;
use zero_rans::{
    compress, compress_into_with_arena, decompress, decompress_into_with_arena, NibbleArena,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            let k = chunk.len();
            chunk.copy_from_slice(&b[..k]);
        }
    }

    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = Self(seed);
        let mut out = vec![0u8; len];
        rng.fill(&mut out);
        out
    }
}

fn synth_geyser_stream(count: usize) -> Vec<u8> {
    const REC: usize = 192;
    let mut rng = SplitMix64(0x517C_C1B7_2722_0A95);
    let owners: Vec<[u8; 32]> = (0..16)
        .map(|_| {
            let mut k = [0u8; 32];
            rng.fill(&mut k);
            k
        })
        .collect();
    let mut out = Vec::with_capacity(count * REC);
    for i in 0..count {
        let mut rec = [0u8; REC];
        let slot = 310_000_000u64 + (i as u64 / 16);
        let wv = 900_000_000u64 + (i as u64);
        rec[0..8].copy_from_slice(&slot.to_le_bytes());
        rec[8..16].copy_from_slice(&wv.to_le_bytes());
        rec[16..48].copy_from_slice(&owners[i & 15]);
        rec[48..80].copy_from_slice(&owners[(i >> 2) & 3]);
        rec[80..88].copy_from_slice(&(6_124_800u64 + ((i as u64) % 5) * 5_000).to_le_bytes());
        rec[88..96].copy_from_slice(&(100_000_000_000u64 + (i as u64) * 37).to_le_bytes());
        let mut h = [0u8; 16];
        rng.fill(&mut h);
        rec[120..136].copy_from_slice(&h);
        rec[136..144].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00]);
        out.extend_from_slice(&rec);
    }
    out
}

fn synth_shred_stream(count: usize) -> Vec<u8> {
    const REC: usize = 1228;
    const BODY: usize = 1060;
    let mut rng = SplitMix64(0x9E37_79B9_1234_ABCD);
    let mut tx_pool = vec![0u8; 4096];
    for i in (0..tx_pool.len()).step_by(64) {
        tx_pool[i..i + 8].copy_from_slice(&(i as u64).to_le_bytes());
        tx_pool[i + 8..i + 16].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x01, 0x02, 0x03, 0x04]);
    }
    let mut out = Vec::with_capacity(count * REC);
    let mut cur = 0usize;
    for i in 0..count {
        let mut rec = [0u8; REC];
        // 64B high-entropy signature at offset 0..64.
        rng.fill(&mut rec[0..64]);
        rec[64] = 0xA5;
        let slot = 310_000_000u64 + (i as u64 / 64);
        rec[65..73].copy_from_slice(&slot.to_le_bytes());
        rec[73..77].copy_from_slice(&(i as u32).to_le_bytes());
        let fill = if i % 5 == 4 { 600 } else { BODY };
        for j in 0..fill {
            rec[88 + j] = tx_pool[cur];
            cur = (cur + 1) % tx_pool.len();
        }
        // 80B high-entropy Merkle proof at tail.
        rng.fill(&mut rec[88 + BODY..REC]);
        out.extend_from_slice(&rec);
    }
    out
}

fn synth_periodic_hdr(rec_len: usize, total_len: usize, hdr_rand: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    let mut out = vec![0u8; total_len];
    let mut off = 0usize;
    while off < total_len {
        let end = (off + rec_len).min(total_len);
        let h_end = (off + hdr_rand).min(end);
        rng.fill(&mut out[off..h_end]);
        for (idx, slot) in out[h_end..end].iter_mut().enumerate() {
            *slot = if idx & 7 == 0 { 0x42 } else { 0 };
        }
        off = end;
    }
    out
}

fn synth_periodic_counter(rec_len: usize, total_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; total_len];
    let mut off = 0usize;
    let mut idx = 0u64;
    while off < total_len {
        let end = (off + rec_len).min(total_len);
        let slot = 310_000_000u64 + (idx / 16);
        let bytes = slot.to_le_bytes();
        let copy_n = (end - off).min(8);
        out[off..off + copy_n].copy_from_slice(&bytes[..copy_n]);
        off = end;
        idx += 1;
    }
    out
}

#[test]
fn geyser_4096x192_and_shreds_2048x1228_compress_without_bypass() {
    let geyser = synth_geyser_stream(4096);
    let shreds = synth_shred_stream(2048);
    assert_eq!(geyser.len(), 4096 * 192);
    assert_eq!(shreds.len(), 2048 * 1228);

    assert!(!is_incompressible_fast(&geyser), "geyser 4096x192 must not bypass");
    assert!(!is_incompressible_fast(&shreds), "shreds 2048x1228 must not bypass");

    let g_wire = compress(&geyser).expect("compress geyser");
    assert!(
        g_wire.len() < geyser.len() / 2,
        "geyser must compress <50%, got {} / {}",
        g_wire.len(),
        geyser.len()
    );
    assert_eq!(decompress(&g_wire).expect("decompress geyser"), geyser);

    let s_wire = compress(&shreds).expect("compress shreds");
    assert!(
        s_wire.len() < shreds.len() / 2,
        "shreds must compress <50%, got {} / {}",
        s_wire.len(),
        shreds.len()
    );
    assert_eq!(decompress(&s_wire).expect("decompress shreds"), shreds);

    let (mut enc, mut dec) = (NibbleArena::new(), NibbleArena::new());
    let (mut w, mut rt) = (Vec::new(), Vec::new());
    compress_into_with_arena(&geyser, &mut enc, &mut w).expect("arena enc geyser");
    assert!(w.len() < geyser.len() / 2);
    decompress_into_with_arena(&w, &mut dec, &mut rt).expect("arena dec geyser");
    assert_eq!(rt, geyser);

    compress_into_with_arena(&shreds, &mut enc, &mut w).expect("arena enc shreds");
    assert!(w.len() < shreds.len() / 2);
    decompress_into_with_arena(&w, &mut dec, &mut rt).expect("arena dec shreds");
    assert_eq!(rt, shreds);
}

#[test]
fn adversarial_periodic_and_fibonacci_resonance_reject_bypass() {
    let periods = [64usize, 128, 165, 173, 192, 256, 257, 512, 752, 1000, 1228, 1500, 4096];
    for (p_idx, &r) in periods.iter().enumerate() {
        for &extra in &[0usize, 1, 7] {
            let k = if r < 512 { 128 } else { 64 };
            let n = k * r + extra;
            let hdr_rand = if r <= 64 { 16 } else { 64 };
            let buf_hdr = synth_periodic_hdr(r, n, hdr_rand, 0xA5A5_0000 ^ (p_idx as u64) ^ (extra as u64));
            assert!(
                !is_incompressible_fast(&buf_hdr),
                "periodic random-hdr R={r} n={n} falsely triggered bypass"
            );
            let buf_cnt = synth_periodic_counter(r, n);
            assert!(
                !is_incompressible_fast(&buf_cnt),
                "periodic counter R={r} n={n} falsely triggered bypass"
            );
            if r == 173 || r == 192 || r == 257 || r == 1000 || r == 1228 {
                let w = compress(&buf_hdr).expect("compress periodic");
                assert!(w.len() < buf_hdr.len(), "R={r} n={n} failed to shrink: {} >= {}", w.len(), buf_hdr.len());
                assert_eq!(decompress(&w).expect("decompress periodic"), buf_hdr);
            }
        }
    }

    // Fibonacci resonance ratios (n / R ~= 144 / 89) and exact 144x/89x multiples.
    let fib_cases = [
        (178usize, 288usize),
        (445, 720),
        (890, 1440),
        (1780, 2880),
        (8900, 14400),
        (192, 192 * 144),
        (1228, 1228 * 144),
    ];
    for &(r, n) in &fib_cases {
        let buf = synth_periodic_hdr(r, n, 64, 0xF1B0_1234 ^ (r as u64));
        assert!(
            !is_incompressible_fast(&buf),
            "Fibonacci resonance R={r} n={n} falsely triggered bypass"
        );
        let w = compress(&buf).expect("compress fib");
        assert!(w.len() < buf.len() * 3 / 4, "fib R={r} n={n}: {} vs {}", w.len(), buf.len());
        assert_eq!(decompress(&w).expect("decompress fib"), buf);
    }
}

#[test]
fn prefix_random_tail_zero_and_linear_ramp_reject_bypass() {
    // Regression for old filters.rs n=512 (step=1 -> 0..256 blind) and n=1024 (step=3 -> 768..1024 blind).
    let mut half512 = SplitMix64::bytes(512, 0xDEAD_BEEF_0512_0001);
    half512[256..].fill(0);
    assert!(!is_incompressible_fast(&half512), "256B rnd + 256B zero must reject bypass");

    let mut tail1024 = SplitMix64::bytes(1024, 0xDEAD_BEEF_1024_0002);
    tail1024[768..].fill(0);
    assert!(!is_incompressible_fast(&tail1024), "768B rnd + 256B zero must reject bypass");

    for &n in &[1000usize, 4096, 16_384] {
        let mut mix = SplitMix64::bytes(n, 0x8020_0000 ^ (n as u64));
        let cut = (n * 4) / 5;
        mix[cut..].fill(0);
        assert!(!is_incompressible_fast(&mix), "80% rnd + 20% zero n={n} must reject bypass");
        assert_eq!(decompress(&compress(&mix).expect("compress mix")).expect("dec mix"), mix);
    }

    for &n in &[4096usize, 65_536] {
        let ramp: Vec<u8> = (0..n).map(|i| (i & 255) as u8).collect();
        assert!(!is_incompressible_fast(&ramp), "linear byte ramp n={n} must reject bypass");
        let w = compress(&ramp).expect("compress ramp");
        assert!(w.len() < n / 4, "ramp n={n} must compress tightly, got {}", w.len());
        assert_eq!(decompress(&w).expect("decompress ramp"), ramp);
    }
}

#[test]
fn splitmix64_high_entropy_counterfactual_still_bypasses() {
    for &n in &[0usize, 15, 64, 255] {
        let short = SplitMix64::bytes(n, 0x1234 ^ (n as u64));
        assert!(!is_incompressible_fast(&short), "short n={n} < 256 must return false");
    }

    let geyser = synth_geyser_stream(4096);
    for &n in &[256usize, 512, 1024, 4096, 16_384, 65_536, 786_432, 2_514_944] {
        let rnd = SplitMix64::bytes(n, 0xCAFE_BABE_1234_5678 ^ (n as u64));
        assert!(is_incompressible_fast(&rnd), "SplitMix64 n={n} must still bypass");
        assert_ne!(
            is_incompressible_fast(&geyser),
            is_incompressible_fast(&rnd),
            "counterfactual gate must distinguish geyser vs random n={n}"
        );
        let mut arena = NibbleArena::new();
        let mut arena_wire = Vec::new();
        compress_into_with_arena(&rnd, &mut arena, &mut arena_wire).expect("arena compress rnd");
        assert_eq!(arena_wire.len(), 14 + n, "high-entropy n={n} must emit stored BRL2");
        assert_eq!(decompress(&arena_wire).expect("decompress arena rnd"), rnd);

        let wire = compress(&rnd).expect("compress rnd");
        if n <= 65_536 {
            assert_eq!(wire.len(), 14 + n, "high-entropy n={n} must emit stored BRL2");
        } else {
            assert_eq!(&wire[0..4], b"BRP2", "large high-entropy n={n} uses BRP2 container");
            assert!(wire.len() < n + 512, "large stored BRP2 overhead bounded: {} vs {}", wire.len(), n);
        }
        assert_eq!(decompress(&wire).expect("decompress rnd"), rnd);
    }

    // Repeated 32B high-entropy pubkeys (locally uniform random, globally 16x-64x compressible).
    let mut rng = SplitMix64(0x91E1_0DA5_C79E_7B1D);
    let mut pool = [[0u8; 32]; 16];
    for k in &mut pool { rng.fill(k); }
    let mut rep_blk = Vec::with_capacity(65_536);
    for i in 0..2048usize {
        rep_blk.extend_from_slice(&pool[i & 15]);
    }
    assert!(!is_incompressible_fast(&rep_blk), "repeated 32B pubkeys must veto bypass");
    let w = compress(&rep_blk).expect("compress repeated pubkeys");
    assert!(w.len() < rep_blk.len() / 8, "repeated pubkeys must compress tightly: {}", w.len());
    assert_eq!(decompress(&w).expect("decompress repeated pubkeys"), rep_blk);
}

#[test]
fn small_frame_wire_roundtrip_and_counterfactual() {
    let geyser = synth_geyser_stream(64);
    let mut enc = NibbleArena::new();
    let mut dec = NibbleArena::new();
    let (mut w0, mut w1, mut rt) = (Vec::new(), Vec::new(), Vec::new());
    let mut total_raw = 0usize;
    let mut total_comp = 0usize;
    for chunk in geyser.chunks_exact(192) {
        compress_into_with_arena(chunk, &mut enc, &mut w0).expect("wire enc");
        decompress_into_with_arena(&w0, &mut dec, &mut rt).expect("wire dec");
        assert_eq!(rt.as_slice(), chunk);
        assert_eq!(decompress(&w0).expect("non-arena dec"), chunk);
        let mut flipped = chunk.to_vec();
        flipped[17] ^= 0x5A;
        compress_into_with_arena(&flipped, &mut enc, &mut w1).expect("wire enc cf");
        assert_ne!(w0, w1, "1-byte mutation must change wire bytes");
        total_raw += chunk.len();
        total_comp += w0.len();
    }
    assert!(
        total_comp.saturating_mul(125) <= total_raw.saturating_mul(100),
        "64x192B wire must reach >=1.25x: {total_comp} vs {total_raw}"
    );

    // Exhaustive small-LZ boundary & overlap cases (zero runs, 1B/2B/12b matches, lit+zero fusion).
    let mut edge_cases: Vec<Vec<u8>> = vec![
        vec![0u8; 192],
        vec![0x41u8; 192],
        vec![0x00, 0x01].into_iter().cycle().take(192).collect(),
        [b"abc".as_slice(), &[0x55; 10], b"abc".as_slice(), &[0x77; 300], b"abc".as_slice()].concat(),
        [vec![0xAAu8; 3], vec![0xBBu8; 270], vec![0xAAu8; 3], vec![0xCCu8; 40], vec![0xAAu8; 70]].concat(),
    ];
    for &n in &[1usize, 3, 4, 33, 34, 35, 64, 65, 66, 67, 68, 256, 257, 1024, 1228, 4095, 4096] {
        let mut pat = Vec::with_capacity(n);
        for i in 0..n {
            pat.push(if i % 8 < 3 { (i.wrapping_mul(37)) as u8 | 1 } else { 0 });
        }
        edge_cases.push(pat);
    }
    for (idx, case) in edge_cases.iter().enumerate() {
        compress_into_with_arena(case, &mut enc, &mut w0).expect("edge enc");
        decompress_into_with_arena(&w0, &mut dec, &mut rt).expect("edge arena dec");
        assert_eq!(&rt, case, "edge arena roundtrip idx={idx} len={}", case.len());
        assert_eq!(&decompress(&w0).expect("edge dec"), case, "edge non-arena idx={idx}");
    }

    // Fail-closed corruption check on truncated small-LZ frame.
    let sample = &geyser[0..192];
    compress_into_with_arena(sample, &mut enc, &mut w0).expect("sample enc");
    assert!(w0.len() < sample.len(), "sample must compress via small-LZ");
    assert!(decompress_into_with_arena(&w0[..w0.len() - 1], &mut dec, &mut rt).is_err());
    let mut bad_crc = w0.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x01;
    assert!(decompress_into_with_arena(&bad_crc, &mut dec, &mut rt).is_err());
    assert!(decompress(&bad_crc).is_err());
}
