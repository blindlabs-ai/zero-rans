use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use zero_rans::nc_nibble::{
    compress_parallel_blocks, decode_adaptive_nc_nibble, decompress_parallel_blocks,
    encode_adaptive_nc_nibble, MAGIC_PARALLEL_BLOCKS,
};
use zero_rans::{
    compress_frame_isolated, compress_into_with_arena, compress_parallel_with_exec,
    decompress_frame_isolated, decompress_into_with_arena, decompress_parallel_with_exec,
    padme_padded_len, Error, FrameDisposition, NibbleArena, DEFAULT_MAX_DECODE_BYTES,
};

struct CountingAlloc;

static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static SERIAL_TEST_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn zstd19_len(data: &[u8]) -> Option<usize> {
    let mut child = Command::new("zstd")
        .args(["-19", "-c", "-q"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(data).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(out.stdout.len())
}

fn synth_nc_trigram_corpus(len: usize) -> Vec<u8> {
    let mut rng = SplitMix64::new(0xA1B2_C3D4_0001);
    let mut out = Vec::with_capacity(len);
    let alphabet: [u8; 8] = *b"ABCDEFGH";
    while out.len() + 3 <= len {
        let a_idx = rng.next_usize(8);
        let mut b_idx = rng.next_usize(7);
        if b_idx >= a_idx {
            b_idx += 1;
        }
        let a = alphabet[a_idx];
        let b = alphabet[b_idx];
        let target = if a_idx < b_idx {
            b'a' + (((a_idx * 3 + b_idx * 5) & 15) as u8)
        } else {
            b'q' + (((a_idx * 7 + b_idx * 2) & 7) as u8)
        };
        out.push(a);
        out.push(b);
        out.push(target);
    }
    while out.len() < len {
        out.push(b'A');
    }
    out
}

fn synth_nc_dihedral_d8_walk(len: usize) -> Vec<u8> {
    let mul_d8 = |lhs: u8, rhs: u8| -> u8 {
        let (r1, f1) = (lhs & 3, (lhs >> 2) & 1);
        let (r2, f2) = (rhs & 3, (rhs >> 2) & 1);
        let r = if f1 == 0 {
            (r1 + r2) & 3
        } else {
            (r1 + 4 - r2) & 3
        };
        let f = f1 ^ f2;
        (f << 2) | r
    };
    let gens: [u8; 4] = [1, 3, 4, 5];
    let mut rng = SplitMix64::new(0xD800_CA1E_0002);
    let mut state = 0u8;
    let mut out = Vec::with_capacity(len);
    while out.len() + 2 <= len {
        let g = gens[rng.next_usize(gens.len())];
        state = mul_d8(state, g);
        out.push(b'g' + g);
        out.push(b'0' + state);
    }
    while out.len() < len {
        out.push(b'0');
    }
    out
}

fn synth_nc_dyck_ast(len: usize) -> Vec<u8> {
    let opens: [u8; 3] = [b'{', b'(', b'['];
    let closes: [u8; 3] = [b'}', b')', b']'];
    let payload_alpha: &[u8] = b"abcdefghijklmnopqrstuvwxyz012345";
    let mut rng = SplitMix64::new(0xD1C4_A570_0003);
    let mut stack: Vec<usize> = Vec::with_capacity(16);
    let mut out = Vec::with_capacity(len);

    while out.len() + 16 < len {
        let do_push = stack.is_empty() || (stack.len() < 10 && rng.next_usize(10) < 5);
        if do_push {
            let kind = rng.next_usize(3);
            out.push(opens[kind]);
            stack.push(kind);
            let inner = 2 + rng.next_usize(4);
            for _ in 0..inner {
                out.push(payload_alpha[rng.next_usize(payload_alpha.len())]);
            }
        } else if let Some(kind) = stack.pop() {
            out.push(closes[kind]);
        }
    }
    while let Some(kind) = stack.pop() {
        if out.len() < len {
            out.push(closes[kind]);
        }
    }
    while out.len() < len {
        out.push(b' ');
    }
    out
}

fn synth_nc_stack_bytecode(len: usize) -> Vec<u8> {
    let mut rng = SplitMix64::new(0xB17E_C0DE_0004);
    let mut out = Vec::with_capacity(len);
    while out.len() + 4 <= len {
        let ra = rng.next_usize(8) as u8;
        let rb = rng.next_usize(8) as u8;
        let op = if ra > rb {
            0x40u8
        } else if ra < rb {
            0x41u8
        } else {
            0x42u8
        };
        let dst = ((ra.wrapping_mul(5).wrapping_add(rb.wrapping_mul(3))) & 7) | 0x80;
        out.push(0x10 | ra);
        out.push(0x20 | rb);
        out.push(op);
        out.push(dst);
    }
    while out.len() < len {
        out.push(0x00);
    }
    out
}

#[test]
fn nc_nibble_nc1_nc4_ratio_speed_and_cross_profile() {
    let _guard = SERIAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let corpora: [(&str, Vec<u8>); 4] = [
        ("NC-1 Trigram (AB->X / BA->Y)", synth_nc_trigram_corpus(65_536)),
        ("NC-2 Non-Abelian D_8 Walk", synth_nc_dihedral_d8_walk(65_536)),
        ("NC-3 Nested Dyck/AST Stack", synth_nc_dyck_ast(65_536)),
        ("NC-4 Stack Bytecode (SUB/DIV)", synth_nc_stack_bytecode(65_536)),
    ];

    let mut rng = SplitMix64::new(0x5A0F_F1E0_7777);
    for (name, data) in &corpora {
        // Zen 1-3 L2 profile (`o2_log2=9`, `o3_log2=8`).
        let enc_z2 = encode_adaptive_nc_nibble(data, 9, 8);
        assert_eq!(enc_z2[0], 9);
        assert_eq!(enc_z2[1], 8);
        let dec_z2 = decode_adaptive_nc_nibble(&enc_z2, data.len()).expect("decode z2");
        assert_eq!(&dec_z2, data, "{name}: Zen 1-3 roundtrip mismatch");

        // Zen 4-5 L2 profile (`o2_log2=10`, `o3_log2=9`) decodable bit-exactly on Zen 2.
        let enc_z4 = encode_adaptive_nc_nibble(data, 10, 9);
        assert_eq!(enc_z4[0], 10);
        assert_eq!(enc_z4[1], 9);
        let dec_z4 = decode_adaptive_nc_nibble(&enc_z4, data.len()).expect("decode z4");
        assert_eq!(&dec_z4, data, "{name}: Zen 4-5 cross-profile roundtrip mismatch");

        // Also test boundary table sizes (`o2=6, o3=6` and `o2=12, o3=11`).
        let enc_min = encode_adaptive_nc_nibble(&data[..4096], 6, 6);
        assert_eq!(
            decode_adaptive_nc_nibble(&enc_min, 4096).expect("decode min"),
            &data[..4096]
        );
        let enc_max = encode_adaptive_nc_nibble(&data[..4096], 12, 11);
        assert_eq!(
            decode_adaptive_nc_nibble(&enc_max, 4096).expect("decode max"),
            &data[..4096]
        );

        // Counterfactual knockout: Fisher-Yates shuffle must strictly degrade size.
        let mut shuffled = data.clone();
        for i in (1..shuffled.len()).rev() {
            let j = rng.next_usize(i + 1);
            shuffled.swap(i, j);
        }
        let enc_shuf = encode_adaptive_nc_nibble(&shuffled, 9, 8);
        assert_ne!(enc_z2.len(), enc_shuf.len());
        assert!(
            enc_z2.len() < enc_shuf.len(),
            "{name}: ordered ({} B) must beat shuffled ({} B)",
            enc_z2.len(),
            enc_shuf.len()
        );

        // Timed encode & decode throughput (best of 5 runs after 1 warmup).
        let _ = encode_adaptive_nc_nibble(data, 9, 8);
        let _ = decode_adaptive_nc_nibble(&enc_z2, data.len()).expect("warmup dec");
        let iters = 5usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let c = encode_adaptive_nc_nibble(data, 9, 8);
            assert_eq!(c.len(), enc_z2.len());
        }
        let enc_sec = t0.elapsed().as_secs_f64();
        let enc_mbps = (data.len() * iters) as f64 / (1_048_576.0 * enc_sec);

        let t1 = Instant::now();
        for _ in 0..iters {
            let d = decode_adaptive_nc_nibble(&enc_z2, data.len()).expect("timed dec");
            assert_eq!(d.len(), data.len());
        }
        let dec_sec = t1.elapsed().as_secs_f64();
        let dec_mbps = (data.len() * iters) as f64 / (1_048_576.0 * dec_sec);

        let z19 = zstd19_len(data).unwrap_or(0);
        let pct = if z19 > 0 {
            100.0 * (enc_z2.len() as f64 - z19 as f64) / (z19 as f64)
        } else {
            0.0
        };
        eprintln!(
            "{name:32} | nib_z2={} B | nib_z4={} B | zstd19={} B ({:+.1}%) | enc={:.1} MB/s | dec={:.1} MB/s",
            enc_z2.len(),
            enc_z4.len(),
            z19,
            pct,
            enc_mbps,
            dec_mbps
        );
    }

    // Verify zstd -19 dominance across all 4 NC corpora.
    for (name, data) in &corpora {
        let enc_z2 = encode_adaptive_nc_nibble(data, 9, 8);
        if let Some(z19) = zstd19_len(data) {
            assert!(
                enc_z2.len() < z19,
                "{name}: nc_nibble ({} B) must beat zstd -19 ({} B)",
                enc_z2.len(),
                z19
            );
        }
    }

    // Fail-closed header / state / trailing-byte checks on nc_nibble.
    let empty_enc = encode_adaptive_nc_nibble(&[], 9, 8);
    assert_eq!(decode_adaptive_nc_nibble(&empty_enc, 0), Ok(Vec::new()));
    let mut bad_hdr = empty_enc.clone();
    bad_hdr[0] = 13;
    assert_eq!(
        decode_adaptive_nc_nibble(&bad_hdr, 0),
        Err(Error::UnsupportedFormat)
    );
    let mut trailing = empty_enc.clone();
    trailing.push(0xAA);
    assert_eq!(
        decode_adaptive_nc_nibble(&trailing, 0),
        Err(Error::TrailingBytes)
    );
}

#[test]
fn brp2_parallel_blocks_determinism_scaling_and_security_laws() {
    let _guard = SERIAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Edge cases: empty, 1 byte, exact multiple, non-multiple.
    for len in [0usize, 1, 7, 1024, 4096, 4097] {
        let data = synth_nc_trigram_corpus(len);
        let f1 = compress_parallel_blocks(&data, 1024, 1, |b| encode_adaptive_nc_nibble(b, 9, 8));
        let f4 = compress_parallel_blocks(&data, 1024, 4, |b| encode_adaptive_nc_nibble(b, 9, 8));
        let f8 = compress_parallel_blocks(&data, 1024, 8, |b| encode_adaptive_nc_nibble(b, 9, 8));
        assert_eq!(&f1[0..4], &MAGIC_PARALLEL_BLOCKS);
        assert_eq!(f1, f4, "len={len}: t=1 must equal t=4");
        assert_eq!(f1, f8, "len={len}: t=1 must equal t=8");

        for dec_threads in [1usize, 4, 8] {
            let dec = decompress_parallel_blocks(&f1, DEFAULT_MAX_DECODE_BYTES, dec_threads, |c, l| {
                decode_adaptive_nc_nibble(c, l)
            })
            .expect("decode brp2");
            assert_eq!(dec, data, "len={len}, dec_threads={dec_threads}");
        }
    }

    // 2. Determinism & multi-core scaling on 512 KiB (128 KiB blocks) and 1 MiB (128 KiB & 256 KiB blocks).
    for &(total_bytes, block_bytes, o2_l, o3_l) in &[
        (512 * 1024usize, 128 * 1024usize, 9u8, 8u8),
        (1024 * 1024usize, 128 * 1024usize, 9u8, 8u8),
        (1024 * 1024usize, 256 * 1024usize, 10u8, 9u8),
    ] {
        let data = synth_nc_stack_bytecode(total_bytes);
        let t_e1 = Instant::now();
        let w1 = compress_parallel_blocks(&data, block_bytes, 1, |b| {
            encode_adaptive_nc_nibble(b, o2_l, o3_l)
        });
        let e1_sec = t_e1.elapsed().as_secs_f64();

        let t_e8 = Instant::now();
        let w8 = compress_parallel_blocks(&data, block_bytes, 8, |b| {
            encode_adaptive_nc_nibble(b, o2_l, o3_l)
        });
        let e8_sec = t_e8.elapsed().as_secs_f64();

        let w12 = compress_parallel_blocks(&data, block_bytes, 12, |b| {
            encode_adaptive_nc_nibble(b, o2_l, o3_l)
        });
        assert_eq!(w1, w8, "BRP2 t=1 vs t=8 determinism violated");
        assert_eq!(w1, w12, "BRP2 t=1 vs t=12 determinism violated");

        let t_d1 = Instant::now();
        let d1 = decompress_parallel_blocks(&w1, total_bytes, 1, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        })
        .expect("dec t=1");
        let d1_sec = t_d1.elapsed().as_secs_f64();

        let t_d8 = Instant::now();
        let d8 = decompress_parallel_blocks(&w8, total_bytes, 8, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        })
        .expect("dec t=8");
        let d8_sec = t_d8.elapsed().as_secs_f64();

        assert_eq!(d1, data);
        assert_eq!(d8, data);

        let mb = total_bytes as f64 / 1_048_576.0;
        eprintln!(
            "BRP2 {} KiB (blk={} KiB, o2={}, o3={}) | comp={} B | enc 1T={:.1} MB/s 8T={:.1} MB/s ({:.2}x) | dec 1T={:.1} MB/s 8T={:.1} MB/s ({:.2}x)",
            total_bytes / 1024,
            block_bytes / 1024,
            o2_l,
            o3_l,
            w1.len(),
            mb / e1_sec,
            mb / e8_sec,
            e1_sec / e8_sec,
            mb / d1_sec,
            mb / d8_sec,
            d1_sec / d8_sec
        );
    }

    // 3. Fail-closed adversarial security checks on BRP2 framing.
    let sample = synth_nc_dihedral_d8_walk(8192);
    let valid = compress_parallel_blocks(&sample, 2048, 4, |b| encode_adaptive_nc_nibble(b, 9, 8));

    // Counterfactual knockout: different block size produces distinct wire bytes.
    let valid_alt =
        compress_parallel_blocks(&sample, 4096, 4, |b| encode_adaptive_nc_nibble(b, 9, 8));
    assert_ne!(valid, valid_alt);

    // Output limit rejection.
    assert_eq!(
        decompress_parallel_blocks(&valid, sample.len() - 1, 4, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        }),
        Err(Error::OutputTooLarge)
    );

    // Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        decompress_parallel_blocks(&bad_magic, sample.len(), 2, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        }),
        Err(Error::InvalidMagic)
    );

    // Unsupported flags.
    let mut bad_flags = valid.clone();
    bad_flags[4] = 1;
    assert_eq!(
        decompress_parallel_blocks(&bad_flags, sample.len(), 2, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        }),
        Err(Error::UnsupportedFormat)
    );

    // Header CRC tamper.
    let mut bad_hcrc = valid.clone();
    bad_hcrc[5] ^= 0x01;
    assert_eq!(
        decompress_parallel_blocks(&bad_hcrc, sample.len(), 2, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        }),
        Err(Error::ChecksumMismatch)
    );

    // Trailing garbage rejection.
    let mut trailing = valid.clone();
    trailing.push(0x00);
    assert_eq!(
        decompress_parallel_blocks(&trailing, sample.len(), 2, |c, l| {
            decode_adaptive_nc_nibble(c, l)
        }),
        Err(Error::TrailingBytes)
    );

    // Truncated stream rejection.
    let truncated = &valid[..valid.len() - 1];
    assert!(decompress_parallel_blocks(truncated, sample.len(), 2, |c, l| {
        decode_adaptive_nc_nibble(c, l)
    })
    .is_err());

    // Payload single-bit tamper caught by decoder or per-block CRC.
    let mut bad_payload = valid.clone();
    let mid = bad_payload.len() - 32;
    bad_payload[mid] ^= 0x01;
    assert!(decompress_parallel_blocks(&bad_payload, sample.len(), 4, |c, l| {
        decode_adaptive_nc_nibble(c, l)
    })
    .is_err());

    // Block CRC tamper with identity codec (proves per-block CRC verification directly).
    let raw_id = compress_parallel_blocks(&sample, 2048, 4, |b| b.to_vec());
    let mut raw_corrupt = raw_id.clone();
    let last_idx = raw_corrupt.len() - 1;
    raw_corrupt[last_idx] ^= 0x80;
    assert_eq!(
        decompress_parallel_blocks(&raw_corrupt, sample.len(), 4, |c, _| Ok(c.to_vec())),
        Err(Error::ChecksumMismatch)
    );
}

struct AllocCountGuard;

impl AllocCountGuard {
    fn start() -> Self {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNTING_ACTIVE.store(true, Ordering::SeqCst);
        Self
    }

    fn count(&self) -> usize {
        ALLOC_COUNT.load(Ordering::SeqCst)
    }
}

impl Drop for AllocCountGuard {
    fn drop(&mut self) {
        COUNTING_ACTIVE.store(false, Ordering::SeqCst);
    }
}

fn synth_random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let word = rng.next_u64().to_le_bytes();
        let take = (len - out.len()).min(8);
        out.extend_from_slice(&word[..take]);
    }
    out
}

fn scoped_exec<R: Send>(
    n: usize,
    f: &(dyn Fn(usize) -> R + Sync),
) -> Vec<R> {
    let workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(8)
        .min(n.max(1));
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let chunk = (n + workers - 1) / workers;
    std::thread::scope(|s| {
        for (wi, slice) in slots.chunks_mut(chunk.max(1)).enumerate() {
            let base = wi * chunk;
            s.spawn(move || {
                for (off, slot) in slice.iter_mut().enumerate() {
                    *slot = Some(f(base + off));
                }
            });
        }
    });
    slots.into_iter().map(|opt| opt.expect("worker slot filled")).collect()
}

#[test]
fn falsifier1_arena_zero_alloc_10000_warm_cycles() {
    let _guard = SERIAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut arena = NibbleArena::new();
    let mut wire = Vec::with_capacity(65_536);
    let mut dec = Vec::with_capacity(65_536);

    let p_comp = b"fn step_packet(seq: u64, dst: &mut [u8]) -> usize { dst[0] ^= seq as u8; seq as usize }\n"
        .repeat(18);
    let p_incomp = synth_random_bytes(1500, 0xA5A5_1337_DEAD_BEEF);
    let mut p_mixed = b"header: frame=1024; stream=alpha; mode=isolated; checksum=ok;\n".repeat(12);
    p_mixed.extend_from_slice(&synth_random_bytes(768, 0xFACE_FEED_0001_0002));
    let p_large = b"pub fn arena_cycle_check(x: u32, y: u32) -> u32 { x.wrapping_add(y ^ 0x9E37_79B9) }\n"
        .repeat(192);
    let payloads: [&[u8]; 4] = [&p_comp, &p_incomp, &p_mixed, &p_large];

    // Warm up every internal arena Vec and output buffer across all payload shapes.
    for &p in &payloads {
        compress_into_with_arena(p, &mut arena, &mut wire).expect("warm enc");
        decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("warm dec");
        assert_eq!(dec.as_slice(), p);

        let disp = compress_frame_isolated(p, true, &mut arena, &mut wire).expect("warm iso enc");
        match disp {
            FrameDisposition::BypassRaw => {
                decompress_frame_isolated(p, false, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
                    .expect("warm iso bypass dec");
            }
            FrameDisposition::CompressedPadded(n) => {
                assert_eq!(wire.len(), n);
                decompress_frame_isolated(&wire, true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
                    .expect("warm iso comp dec");
            }
        }
        assert_eq!(dec.as_slice(), p);
    }

    let counter = AllocCountGuard::start();
    for i in 0..10_000usize {
        let p = payloads[i % 3];
        compress_into_with_arena(p, &mut arena, &mut wire).expect("arena enc");
        decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("arena dec");
        assert_eq!(dec.as_slice(), p);

        let disp = compress_frame_isolated(p, true, &mut arena, &mut wire).expect("iso enc");
        match disp {
            FrameDisposition::BypassRaw => {
                decompress_frame_isolated(p, false, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
                    .expect("iso bypass dec");
            }
            FrameDisposition::CompressedPadded(n) => {
                assert_eq!(wire.len(), n);
                decompress_frame_isolated(&wire, true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
                    .expect("iso comp dec");
            }
        }
        assert_eq!(dec.as_slice(), p);
    }
    for _ in 0..64usize {
        compress_into_with_arena(&p_large, &mut arena, &mut wire).expect("large enc");
        decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("large dec");
        assert_eq!(dec.as_slice(), p_large.as_slice());
    }
    let allocs = counter.count();
    drop(counter);
    eprintln!("Falsifier 1: 10,000 warm arena+isolated cycles + 64 large cycles -> allocs={allocs}");
    assert_eq!(allocs, 0, "warm NibbleArena path must perform 0 heap allocations");
}

#[test]
fn falsifier2_zen2_1d_speed_parallel_gbps_and_zstd19() {
    let _guard = SERIAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let video = std::fs::read(root.join("src/video.rs")).expect("read src/video.rs");
    let lz2d = std::fs::read(root.join("src/socket_lz2d.rs")).expect("read src/socket_lz2d.rs");
    let rans8 = std::fs::read(root.join("src/rans8.rs")).expect("read src/rans8.rs");

    let mut arena = NibbleArena::new();
    let mut wire = Vec::with_capacity(video.len() + 64);
    let mut dec = Vec::with_capacity(video.len() + 64);

    // Warm up and measure 1D encode & decode throughput on src/video.rs.
    compress_into_with_arena(&video, &mut arena, &mut wire).expect("warm video enc");
    decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("warm video dec");
    assert_eq!(dec, video);

    let enc_iters = 16usize;
    let mut best_enc_mbps = 0.0f64;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..enc_iters {
            compress_into_with_arena(&video, &mut arena, &mut wire).expect("timed enc");
        }
        let mbps = (video.len() * enc_iters) as f64 / (1_048_576.0 * t0.elapsed().as_secs_f64());
        if mbps > best_enc_mbps {
            best_enc_mbps = mbps;
        }
    }

    let dec_iters = 64usize;
    let mut best_dec_mbps = 0.0f64;
    for _ in 0..3 {
        let t1 = Instant::now();
        for _ in 0..dec_iters {
            decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("timed dec");
        }
        let mbps = (video.len() * dec_iters) as f64 / (1_048_576.0 * t1.elapsed().as_secs_f64());
        if mbps > best_dec_mbps {
            best_dec_mbps = mbps;
        }
    }
    assert_eq!(dec, video);

    // Parallel 4 MiB roundtrip + >= 1.0 GB/s parallel decode check.
    let target_4m = 4 * 1024 * 1024usize;
    let mut buf_4m = Vec::with_capacity(target_4m);
    while buf_4m.len() < target_4m {
        let rem = target_4m - buf_4m.len();
        buf_4m.extend_from_slice(&video[..rem.min(video.len())]);
    }
    let par_wire = compress_parallel_with_exec(&buf_4m, 0, scoped_exec);
    let par_dec_warm =
        decompress_parallel_with_exec(&par_wire, target_4m, scoped_exec).expect("par dec warm");
    assert_eq!(par_dec_warm, buf_4m);

    let mut best_par_dec_gbps = 0.0f64;
    let mut best_par_enc_mbps = 0.0f64;
    for _ in 0..5 {
        let te = Instant::now();
        let pw = compress_parallel_with_exec(&buf_4m, 0, scoped_exec);
        let embps = target_4m as f64 / (1_048_576.0 * te.elapsed().as_secs_f64());
        if embps > best_par_enc_mbps {
            best_par_enc_mbps = embps;
        }
        assert_eq!(pw.len(), par_wire.len());

        let td = Instant::now();
        let pd = decompress_parallel_with_exec(&par_wire, target_4m, scoped_exec).expect("par dec");
        let dgbps = target_4m as f64 / (1_073_741_824.0 * td.elapsed().as_secs_f64());
        if dgbps > best_par_dec_gbps {
            best_par_dec_gbps = dgbps;
        }
        assert_eq!(pd.len(), target_4m);
    }

    eprintln!(
        "Falsifier 2: video.rs 1D enc={best_enc_mbps:.1} MB/s dec={best_dec_mbps:.1} MB/s | 4MiB par enc={best_par_enc_mbps:.1} MB/s dec={best_par_dec_gbps:.2} GB/s"
    );
    for (name, data) in [("src/video.rs", &video), ("src/socket_lz2d.rs", &lz2d), ("src/rans8.rs", &rans8)] {
        compress_into_with_arena(data, &mut arena, &mut wire).expect("ratio enc");
        decompress_into_with_arena(&wire, &mut arena, &mut dec).expect("ratio dec");
        assert_eq!(&dec, data, "{name} roundtrip mismatch");
        if let Some(z19) = zstd19_len(data) {
            eprintln!("Falsifier 2 ratio: {name:18} wire={} B vs zstd-19={} B (delta={:+})",
                wire.len(), z19, wire.len() as isize - z19 as isize);
        }
    }
    assert!(best_enc_mbps >= 20.0, "1D enc {best_enc_mbps:.1} MB/s < 20.0 MB/s");
    assert!(best_dec_mbps >= 200.0, "1D dec {best_dec_mbps:.1} MB/s < 200.0 MB/s");
    assert!(best_par_dec_gbps >= 1.0, "4MiB parallel dec {best_par_dec_gbps:.2} GB/s < 1.0 GB/s");

    for (name, data) in [("src/video.rs", &video), ("src/socket_lz2d.rs", &lz2d), ("src/rans8.rs", &rans8)] {
        compress_into_with_arena(data, &mut arena, &mut wire).expect("ratio enc");
        if let Some(z19) = zstd19_len(data) {
            assert!(
                wire.len() < z19,
                "{name}: wire {} B must beat zstd -19 ({} B)",
                wire.len(),
                z19
            );
        }
    }
}

#[test]
fn falsifier3_isolated_frame_padme_oracle_and_epoch_wrap_isolation() {
    let _guard = SERIAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut arena = NibbleArena::new();
    let mut wire = Vec::with_capacity(65_536);
    let mut dec = Vec::with_capacity(65_536);

    let sample = b"GET /api/v1/session HTTP/1.1\r\nHost: internal.mesh\r\nX-Frame-Mode: isolated\r\n"
        .repeat(48);

    // 1. Unisolated, tiny, and incompressible frames bypass raw.
    let d_uniso = compress_frame_isolated(&sample, false, &mut arena, &mut wire).expect("uniso");
    assert_eq!(d_uniso, FrameDisposition::BypassRaw);
    assert!(wire.is_empty());
    decompress_frame_isolated(&sample, false, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
        .expect("dec uniso");
    assert_eq!(dec, sample);

    let d_tiny = compress_frame_isolated(b"short_frame", true, &mut arena, &mut wire).expect("tiny");
    assert_eq!(d_tiny, FrameDisposition::BypassRaw);

    let rnd = synth_random_bytes(4096, 0x9988_7766_5544_3322);
    let d_rnd = compress_frame_isolated(&rnd, true, &mut arena, &mut wire).expect("rnd");
    assert_eq!(d_rnd, FrameDisposition::BypassRaw);

    // 2. Padme bucket stability under 1-byte secret mutations & fail-closed decoding.
    let mut base_pkt = b"Record-Type: Telemetry-Envelope; Routing-Tag: Alpha-7; Padding-Spec: Padme;\n"
        .repeat(48);
    let sec_off = base_pkt.len();
    base_pkt.extend_from_slice(b"SECRET=A9F0_K3Q7_Z1M8_X4W2\n");
    base_pkt.extend_from_slice(&b"Payload-Footer: CRC32-Verified; Status=Nominal;\n".repeat(16));

    let disp0 = compress_frame_isolated(&base_pkt, true, &mut arena, &mut wire).expect("iso0");
    let padded0 = match disp0 {
        FrameDisposition::CompressedPadded(n) => n,
        FrameDisposition::BypassRaw => panic!("compressible isolated frame must compress"),
    };
    assert_eq!(wire.len(), padded0);
    assert_eq!(padded0, padme_padded_len(padded0));
    assert!(padded0 < base_pkt.len());
    decompress_frame_isolated(&wire, true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
        .expect("dec iso0");
    assert_eq!(dec, base_pkt);

    for delta in 0u8..16 {
        let mut mutated = base_pkt.clone();
        mutated[sec_off + 7 + (delta as usize % 16)] ^= 1u8 << (delta & 7);
        let disp_m = compress_frame_isolated(&mutated, true, &mut arena, &mut wire).expect("iso mut");
        assert_eq!(
            disp_m,
            FrameDisposition::CompressedPadded(padded0),
            "1-byte secret mutation delta={delta} must stay in the same Padme length bucket"
        );
        decompress_frame_isolated(&wire, true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec)
            .expect("dec mut");
        assert_eq!(dec, mutated);
    }

    // Fail-closed: non-zero pad byte -> TrailingBytes; truncation -> CorruptLzStream / TruncatedStream.
    compress_frame_isolated(&base_pkt, true, &mut arena, &mut wire).expect("iso re-enc");
    let inner_len = u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]) as usize;
    assert!(4 + inner_len <= wire.len());
    if wire.len() > 4 + inner_len {
        let mut bad_pad = wire.clone();
        let last = bad_pad.len() - 1;
        bad_pad[last] = 0x01;
        assert_eq!(
            decompress_frame_isolated(&bad_pad, true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec),
            Err(Error::TrailingBytes)
        );
    }
    assert_eq!(
        decompress_frame_isolated(&wire[..wire.len() - 1], true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec),
        Err(Error::CorruptLzStream)
    );
    assert_eq!(
        decompress_frame_isolated(&wire[..3], true, DEFAULT_MAX_DECODE_BYTES, &mut arena, &mut dec),
        Err(Error::TruncatedStream)
    );
    assert_eq!(
        decompress_frame_isolated(&wire, true, base_pkt.len() - 1, &mut arena, &mut dec),
        Err(Error::OutputTooLarge)
    );

    // 3. Chosen-plaintext Padme oracle advantage <= baseline (1/64) + 0.02 over 32 secrets x 64 guesses.
    let mut rng = SplitMix64::new(0x0BAC_1E5E_C0DE_2026);
    let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut total_prob = 0.0f64;
    let n_secrets = 32usize;
    let n_guesses = 64usize;
    let hdr_prefix = b"HDR: v=2; tenant=isolated; schema=compact_telemetry; region=us-west-2;\n".repeat(40);
    let mut frame = Vec::with_capacity(hdr_prefix.len() + 64);

    for _ in 0..n_secrets {
        let mut secret = [0u8; 4];
        for b in &mut secret {
            *b = alpha[rng.next_usize(alpha.len())];
        }
        let mut guesses = [[0u8; 4]; 64];
        let true_idx = rng.next_usize(n_guesses);
        for (gi, g) in guesses.iter_mut().enumerate() {
            if gi == true_idx {
                *g = secret;
            } else {
                loop {
                    for b in g.iter_mut() {
                        *b = alpha[rng.next_usize(alpha.len())];
                    }
                    if *g != secret {
                        break;
                    }
                }
            }
        }
        let mut lens = [0usize; 64];
        let mut min_len = usize::MAX;
        for (gi, g) in guesses.iter().enumerate() {
            frame.clear();
            frame.extend_from_slice(&hdr_prefix);
            frame.extend_from_slice(b"tok=");
            frame.extend_from_slice(&secret);
            frame.extend_from_slice(b"&q=");
            frame.extend_from_slice(g);
            let disp = compress_frame_isolated(&frame, true, &mut arena, &mut wire).expect("oracle");
            let observed = match disp {
                FrameDisposition::CompressedPadded(n) => n,
                FrameDisposition::BypassRaw => frame.len(),
            };
            lens[gi] = observed;
            if observed < min_len {
                min_len = observed;
            }
        }
        let min_count = lens.iter().filter(|&&l| l == min_len).count();
        if lens[true_idx] == min_len {
            total_prob += 1.0 / (min_count as f64);
        }
    }
    let oracle_acc = total_prob / (n_secrets as f64);
    let baseline = 1.0 / (n_guesses as f64);
    eprintln!(
        "Falsifier 3: Padme oracle accuracy={oracle_acc:.4} vs baseline={baseline:.4} (limit={:.4})",
        baseline + 0.02
    );
    assert!(
        oracle_acc <= baseline + 0.02,
        "Padme oracle accuracy {oracle_acc:.4} exceeded baseline+0.02 ({:.4})",
        baseline + 0.02
    );

    // 4. Cross-caller determinism and forced epoch-wraparound isolation.
    let long_a = synth_nc_stack_bytecode(65_536);
    let short_b = synth_nc_dyck_ast(2_048);

    let mut fresh = NibbleArena::new();
    let mut wire_fresh = Vec::new();
    compress_into_with_arena(&short_b, &mut fresh, &mut wire_fresh).expect("fresh B");

    let mut shared = NibbleArena::new();
    let mut wire_tmp = Vec::new();
    compress_into_with_arena(&long_a, &mut shared, &mut wire_tmp).expect("shared A");
    compress_into_with_arena(&short_b, &mut shared, &mut wire_tmp).expect("shared B after A");
    assert_eq!(wire_tmp, wire_fresh, "wire_B(after_A) must match wire_B(fresh_arena)");

    shared.advance_epoch(1u32 << 31);
    compress_into_with_arena(&long_a, &mut shared, &mut wire_tmp).expect("wrap A");
    compress_into_with_arena(&short_b, &mut shared, &mut wire_tmp).expect("wrap B");
    assert_eq!(wire_tmp, wire_fresh, "wire_B after 2^31 epoch wrap must match fresh arena");

    shared.advance_epoch(u32::MAX - 8);
    compress_into_with_arena(&short_b, &mut shared, &mut wire_tmp).expect("wrap2 B");
    assert_eq!(wire_tmp, wire_fresh, "wire_B after near-u32::MAX epoch wrap must match fresh arena");
}
