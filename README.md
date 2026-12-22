# `zero-rans` (`ZRANS`)

**Zero-dependency, `#![no_std]`-ready, pure-integer lossless compression engine for real-time tunnels and high-ratio archival streams.**

[![License](https://img.shields.io/badge/license-PolyForm--Noncommercial--1.0.0-orange.svg)](#license)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#)
[![Unsafe Code](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](#)
[![Sweep vs xz -9](https://img.shields.io/badge/ZRANS-20%2F20%20vs%20xz%20--9-brightgreen.svg)](#2020-clean-lossless-sweep-vs-xz--9)
[![Tunnel Speed](https://img.shields.io/badge/Tunnel-367%20Enc%20%7C%20961%20Dec%20MB%2Fs-brightgreen.svg)](#stateful-cross-packet-tunnel-tunnelencoder--tunneldecoder)
[![zero-check](https://img.shields.io/badge/zero--check-6%2F6%20kernels%20%7C%202.42%20ms-brightgreen.svg)](#formal-verification--direct-machine-code-kernels)
[![zero-cc](https://img.shields.io/badge/zero--cc-0%20spills%20%7C%20WASM32%2BSIMD128-brightgreen.svg)](#formal-verification--direct-machine-code-kernels)

`zero-rans` pairs a unified **`ZRANS`** engine (`src/zrans/`, `5,398` LOC, `0` floats, `0` external crates, `#![forbid(unsafe_code)]` by default, canonical `MAGIC_ZRANS = *b"ZRANS"` alpha `v0` framing) with L1/L2-tiled multi-core block framing (`BRP2`), AMD Zen 1..5 microarchitecture tuning, and planar `YUV420p` video residual coding.

![zero-rans (ZRANS) Architecture Overview: One Pure-Integer Codec for Live Tunnels and Deep Archives](assets/zrans_what_it_does.svg)

![ZRANS vs xz -9 20/20 Lossless Compression Sweep and Throughput Comparison](assets/zrans_vs_xz9_sweep.svg)

![ZRANS Stateful Cross-Packet Tunnel Performance and Formally Verified Bare-Metal Kernels](assets/zrans_tunnel_and_kernels.svg)

![zero-rans Rattle Wasm32 Clients and zero --perf Self-Optimization](assets/zero_rans_rattle_wasm_bench.svg)

- **Single unified wire format (`MAGIC_ZRANS = *b"ZRANS"`):** One codec family spans sub-microsecond packet pass-through, `366.9 MB/s` stateful cross-packet tunnels (`71.3%` app savings), and `MaxRatio` streams that beat `xz -9` on **20/20** workloads (`0` stride hints) including unseen `SQLite3`, `WASM32`, `ARM64`, and `x86_64` ELF binaries.
- **Unified Rattle (`.rt`) `ZRANS` Entropy Backend (`crates/zrans_core/src/lib.rt`, `v0.3.1`):** One shared `#![no_std]`-clean, zero-`std::`, division-free 16-bit word-renorm `zrans_core` Rattle kernel (`EncSym`, `rans_enc_step_core`, `rans_enc_4lanes_core`, `rans_refill_branchless`, `count_bytes_4way`, `normalize_counts_12`, `fill_decode_lut_12`, `shannon_h0_q16`, `encode_varint`/`decode_varint`) powers **all** codecs (`zrans`, `rans8`, `socket_lz2d`, `socket_rans`, `video`, `residual`, `lz_split`, `nc_nibble`, `tunnel`) and compiles seamlessly under both `zero` and standard `cargo build --target wasm32-unknown-unknown`.
- **Open-Source Compress-Then-Encrypt Envelope (`src/encrypt_envelope.rs`, `MAGIC_PRE_ENCRYPT = *b"ZPE1"`):** Reusable `PreEncryptCodec` (zero warm 4 MiB Wasm scratch churn, `13.6x-63.3x` faster Wasm32 encode & `2.2x-3.4x` faster decode up to `1.47 GB/s` in V8) with PADME length-hiding padding (`<= 12.5%` overhead, `O(log log N)` buckets), `< 1 us` incompressible bypass (`5.05 GB/s` Wasm32), and constant-time zero-pad anti-malleability verification.
- **Structural CRIME/BREACH Immunity (`src/crime_shield.rs`, `MAGIC_PRE_ENCRYPT_V2 = *b"ZPE2"`, `v0.3.3`):** Formally verified in `--cubical --safe --guardedness` Cubical Agda (`agda/ZeroRansCrimeImmunity.agda`) and enforced in CI via `zero-sentinel` (`DOM-CRIME-COMP-01`). Separates typed `TrustClass::{Secret, Untrusted, PublicMeta}` compartments (`Secret` is never compressed by default -> `0`-bit length oracle across all attacker guesses while `Untrusted` payloads still compress `> 10x`), appends per-message SplitMix64 jitter (`0..=63 B`) + PADME (`<= 12.5%`) with constant-time zero-tail verification, and isolates stateful streams per tenant/room via `DomainTunnelEncoder` / `DomainTunnelDecoder` (`domain_id: u64`).
- **Pure integer, `#![no_std]` + `alloc`, fail-closed:** Zero floating-point arithmetic in `src/zrans/`, zero external crates (`Cargo.lock` `"source ="` count `== 0`), deterministic bounded decoding, and atomic rollback on malformed or truncated frames.
- **Static verification & direct SIMD codegen:** Built to pair with [`zero-check`](https://github.com/blindlabs-ai/zero-check) (`--prove-fns`, `--kernel-strict`, `--ntf1`) and [`zero-cc`](https://github.com/blindlabs-ai/zero-cc) (direct `ELF64` AVX2 and `0`-import `WASM32+SIMD128` compilation via opt-in `--features zero-cc-native`).

---

## `20/20` Clean Lossless Sweep vs `xz -9`

Every workload below was verified bit-exact end-to-end with `ZransProfile::MaxRatio` (`0` manual stride hints) against `xz -9`, `zstd -19`, and `gzip -9` / `bzip2 -9` on the exact same byte buffers (AMD Ryzen 9 3900X, `env -u RUSTFLAGS --release --offline`).

### A. `6/6` `64 KiB` Micro-Corpus (`examples/zrans_bench.rs` Suite 2)

| Workload (`65,536 B`) | `ZRANS MaxRatio` (B) | `xz -9` (B) | Delta vs `xz -9` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `UI-256` (`256x256` 2D raster) | **`199`** | `832` | **`-76.1%`** | Auto stride + Paeth residual |
| `Col32` (`32 B` columnar records) | **`170`** | `9,208` | **`-98.2%`** | Auto transpose + delta filter |
| `IID` (`[-5,+5]` uniform noise) | **`28,398`** | `30,128` | **`-5.7%`** | 8-way 12-bit rANS Order-0 |
| `Perm16` (16-state permutation) | **`9,627`** | `9,644` | **`-0.2%`** | BWT + dual-rate range coder |
| `Rust64K` (Rust source slice) | **`13,388`** | `13,496` | **`-0.8%`** | SA-IS BWT + adaptive range coder |
| `Random` (incompressible CSPRNG) | **`65,546`** | `65,608` | **`-62 B`** | Raw pass-through (`+10 B` header) |

### B. `3/3` Multi-Megabyte Host Corpus (`7.28 MiB`, `examples/zrans_bench.rs` Suite 3)

| Corpus | Raw (B) | `ZRANS MaxRatio` (B) | Enc (MB/s) | `xz -9` (B) | `xz -9` (MB/s) | Delta vs `xz -9` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rust_src` (Rust source tree) | `2,951,278` | **`532,129`** | **`15.6`** | `536,888` | `2.8` | **`-4,759 B`** |
| `zero-cc` (`x86_64` ELF) | `3,632,688` | **`971,840`** | `1.9` | `1,005,320` | `1.3` | **`-33,480 B`** |
| `ui_2d 1024` (`1024x1024` UI) | `1,048,576` | **`552`** | **`431.6`** | `2,916` | `12.9` | **`-2,364 B`** |
| **Combined (`7.28 MiB`)** | **`7,632,542`** | **`1,504,521`** | -- | **`1,545,124`** | -- | **`-40,603 B` (`-2.63%`)** |

### C. `5/5` Structured Telemetry, UI & Raw Frame Suite (`examples/bvdb_bench.rs`)

| Corpus | `ZRANS MaxRatio` (B) | `xz -9` (B) | vs `xz -9` | `zstd -19` (B) | vs `zstd -19` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Web Feed` (HTML/CSS/JS app) | **`10,451`** | `10,580` | **`-1.2%`** | `10,728` | **`-2.6%`** |
| `2D UI Stream` (`256x256`) | **`5,475`** | `7,744` | **`-29.3%`** | `8,940` | **`-38.8%`** |
| `32 B Columnar` (`2,048` rows) | **`5,980`** | `11,320` | **`-47.2%`** | `13,048` | **`-54.2%`** |
| `1,200 B Wide` (`64` rows) | **`4,176`** | `4,412` | **`-5.3%`** | `5,733` | **`-27.2%`** |
| `YUV420 4f Raw` (`128x96 x 4`) | **`10,667`** | `10,812` | **`-1.3%`** | `13,236` | **`-19.4%`** |

### D. `6/6` Real Unseen Held-Out Generalization Suite (`4.76 MiB`, `examples/heldout_bench.rs`)

| Unseen Corpus | Raw (B) | `ZRANS MaxRatio` (B) | `xz -9` (B) | Delta vs `xz -9` | Pre-Filter / Engine |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `md_docs` (Markdown docs) | `524,288` | **`83,466`** | `83,664` | **`-198 B`** | SA-IS BWT + dual-rate range |
| `web_c_src` (JS/CSS/HTML/C) | `524,288` | **`102,160`** | `102,460` | **`-300 B`** | SA-IS BWT + dual-rate range |
| `sqlite_db` (SQLite 3 B-tree) | `1,630,208` | **`82,545`** | `83,320` | **`-775 B`** | Optimal-parse BT4 LZ + range |
| `wasm32_bin` (WASM32 module) | `215,916` | **`30,909`** | `31,312` | **`-403 B`** | Optimal-parse BT4 LZ + range |
| `arm64_elf` (`aarch64` `libstd.so`) | `1,048,576` | **`324,485`** | `338,644` | **`-14,159 B`** | `arm64_branch_transform` + OPT_LZ |
| `host_git_elf` (`/usr/bin/git`) | `1,048,576` | **`392,189`** | `459,484` | **`-67,295 B`** | `x86_branch_transform` + OPT_LZ |
| **Combined (`4.76 MiB`)** | **`4,991,852`** | **`1,015,754`** | **`1,098,884`** | **`-83,130 B` (`-7.56%`)** | **6/6 wins (`max_w = -198 B`)** |

---

## Stateful Cross-Packet Tunnel (`TunnelEncoder` / `TunnelDecoder`)

For MTU-sized and multi-kilobyte network frames (`<= 32,768 B`), `src/zrans/tunnel.rs` maintains a lockstep `64 KiB` (`TUNNEL_WINDOW = 65_536`) sliding dictionary and adaptive `2`-way `11`-bit `3`-context rANS coder with **`0 B` wire frequency-table overhead**, `0`-memset generation-stamped `2`-way `h4` + `h6` hash tables, and `0`-eviction `4K-Direct` bypass for incompressible packets.

Measured on a `16 MiB` `70/20/10` mixed-traffic packet stream (`examples/zrans_bench.rs` Suite 1B):

| Metric | Stateless `VpnFast` | Stateful `TunnelEncoder` | Delta |
| :--- | ---: | ---: | ---: |
| App Payload Savings | `42.8%` | **`71.3%`** | **`+28.5 pp`** |
| Encode Throughput | `380+ MB/s` | **`366.9 MB/s`** | Sub-`4 us` per MTU |
| Decode Throughput | `900+ MB/s` | **`961.3 MB/s`** | Lockstep zero-alloc |
| `4K-Direct` Bypass Latency | `< 1 us` | **`0.230 us`** | **`0` history eviction** |
| `4,096 -> 4,097 B` Cliff Delta | -- | **`0.00 pp` Rust / `0.06 pp` JSON** | Continuous up to `32 KiB` |

- **Unified Framing & Safety:** Tunnel frames share `MAGIC_ZRANS = *b"ZRANS"` (`hdr` bit `6` = `0x40`). Cross-decoding a tunnel frame with `ZransDecoder` (or vice versa) fails closed (`None`). Corrupt or truncated packets roll back decoder window and probability state atomically.

---

## Architecture (`src/zrans/`: `11` Modules, `5,398` LOC)

| Module (`src/zrans/`) | LOC | Role |
| :--- | ---: | :--- |
| `mod.rs` | `410` | Public API (`MAGIC_ZRANS`, `ZransProfile::{VpnFast, MaxRatio}`, `ZransEncoder`, `ZransDecoder`, `ResidualFrontend`, `DeadzoneQuantizer`) |
| `dispatch.rs` | `158` | `<= 16 KiB` strided pure-integer classifier (`MaxRoute::{Raw, Rans0, StrideLz, Bwt, OptLz, TrialBwtOpt, TrialAll}`) |
| `filters.rs` | `340` | `< 1 us` `is_incompressible_fast`, stride-entropy probe, Paeth / Transpose+D1 / Delta reversible filters |
| `stride_lz.rs` | `751` | L1-hot `0`-memset packet LZ77 and persistent `4 MiB` streaming LZ77 |
| `tunnel.rs` | `749` | Lockstep `64 KiB` stateful cross-packet `TunnelEncoder` / `TunnelDecoder` with `4K-Direct` bypass and atomic rollback |
| `bwt_block.rs` | `789` | `4 MiB` linear-time SA-IS BWT, exact-bijection `x86_branch_transform` (`CALL`/`JMP`/`Jcc`/REX RIP-rel) & `arm64_branch_transform` (`BL`/`B` with ISA opcode guard), `8`-way parallel LF-inverse |
| `opt_lz.rs` | `969` | Optimal-parse `12`-state `4`-rep context-range LZ with `BT4` binary-tree match finder (`H4_BITS = 19`), L1-cached price tables, `Lit + Rep0` DP lookahead, match-byte literal prediction |
| `range_rc.rs` | `218` | Shared `#![no_std]` carry-safe 32-bit adaptive binary range coder (`PROB_BITS = 11` & `12`, `DualProb`) |
| `rans8.rs` | `689` | Shared 8-way 12-bit rANS (Order-0, multi-group MDL, `16`-ctx Order-1, LEB128 varints, integer `shannon_h0_q16`) |
| `kernels.rs` | `89` | `6` total `#![forbid(unsafe_code)]` pure-integer 8-lane kernels (`paeth_pred8`, `sub_mod256_8`, `add_mod256_8`, `diff_abs_sum8`, `rans_renorm_step8`, `bwt_lf_step8`) |
| `zcc_ffi.rs` | `236` | `ZCC_BATCH_LANES = 1024` batched FFI behind `#[cfg(feature = "zero-cc-native")]` with safe scalar fallback |

---

## Formal Verification & Direct Machine-Code Kernels

1. **`src/zrans/kernels.rs` (`6/6` Verified & Compiled):**
   - **`zero-check`:** `6/6` kernels proven in **`2.42 ms`** (`0` errors, `0` warnings, `11/11` gauntlet, `0` divisions, `0` panics, `0` out-of-bounds indices).
   - **`zero-cc --emit-elf` (`x86_64` AVX2):** `6/6` kernels compiled with `zero_spills = true`, `0` `div`/`idiv`, and `0` `rsp` stack references.
   - **`zero-cc --target wasm32` (`WASM32+SIMD128`):** **`10,594 B`** module, `0` imports, `0` `wasm_divs`, verified bit-exact against Rust across `256` single-call + `1,024`-lane batch vectors under Node v22.
2. **Opt-In Native AVX2 Static Linking (`--features zero-cc-native`):**
   - `build.rs` compiles and links `src/socket_kernels.rs` AVX2 kernels automatically, and `src/zrans/zcc_ffi.rs` exposes the `ZCC_BATCH_LANES = 1024` batched FFI bridge for `src/zrans/kernels.rs` (`6/6` `0`-spill kernels). Default builds remain `100%` `#![forbid(unsafe_code)]` with `0` external crates.
3. **Kani Bounded Model Checking (`#[cfg(kani)]` in `src/lib.rs`):**
   - Formal proofs for branchless rANS reciprocal multiplication, bijection roundtrip, zig-zag encoding, canonical varint parsing, and `4x4` integer DCT overflow freedom.
4. **Rattle `.rt` Port (`zero-rans-rattle`), Zero-Import Wasm32 Clients & `zero --perf` Self-Optimization:**
   - **7-Crate Rattle Workspace (`../zero-rans-rattle`, `proved = True`):** Ports `rans8`, `lz_wire`, `o1_rans`, `bwt_stride`, `socket_lz2d`, `video_res`, and `codec` into `#![dialect(Rust)]` `.rt` sources (`0` non-comment `unsafe` in `src/`, `0` clamp calls, every file `< 40 KiB`), dual-compiled cleanly across Rust editions `2021` and `2024` (`0` warnings) with pure `std.*` AnTT proofs and Z3 `4.15.1` `QF_BV` translation validation (`Avx2ByteSum` `92.90 GB/s`, `Avx2PopcntCsa` `50.02x`).
   - **Zero-Import Wasm32 Clients (Node `v22.17.0`):**
     - `zero_rans_rattle.wasm` (`76,510 B` / `76.5 KB`, `0` imports, `21/21` client smoke checks pass): `ohlcv_64k / lz2d` `65,536 -> 77 B` (**`851.12x`**, `613.94 MB/s` enc, `5,562.63 MB/s` dec live V8; peak `12.83 GB/s` LZ2D dec receipt), `ohlcv_64k / bwt` `65,536 -> 131 B` (`500.27x`), `grid_64k / lz2d` `65,536 -> 495 B` (`132.40x`, `7,711.06 MB/s` dec), `markov_64k / o1` `65,536 -> 15,527 B` (`4.22x`), `blindcall_json_sig / lz2d` `4.47x`, `blindchat_msgpack_sig / lz2d` `4.27x`, `blindlive_tile_64x64 / bwt` `19.44x`, `zero_ui_telemetry_512 / bwt` `7.27x`.
     - `blindlive_codec.wasm` (`85,325 B` / `85.3 KB`, `0` imports, `ABI v1`, `10/10` fail-closed rejections): `rgba_64x64 / Paeth` `16,384 -> 172 B` (**`95.26x`**, `0.843 ms` enc, `0.187 ms` dec), `rgba_64x64 / TemporalPrev` `46.41x`, `rgba_64x64 / Up` `38.92x`, `plane_64x64 / TemporalPrev` `24.67x`, `rgba_64x64 / Left` `20.13x`.
   - **`zero --perf` Loop Optimization (`src/`):** Eliminated both `[PERF-04 medium]` runtime non-power-of-2 divisions inside loops while preserving 100% bit-exact parity (`perf_findings: 4 -> 2`, penalty `680c -> 440c`, `-240c`):
     - `src/residual.rs` (`idct8_odd_scale4_core`): replaced `/ 289` with exact Q46 Barrett reciprocal (`RECIP_289_Q46 = 243_490_464_283u128`, error term `e = 123`, exact for all `raw: i32`).
     - `src/zrans/dispatch.rs` (`classify_max_ratio`): hoisted `q = span / 7; r = span - q * 7;` out of the 8-window sampler loop with overflow-free Bresenham stepping.

---

## Additional Crate Subsystems (Preserved APIs)

Alongside `zero_rans::zrans`, the crate preserves its existing subsystems and AMD Zen 1..5 / EPYC 7001..9005 microarchitecture tuning (`specs/amd_zen_epyc.spec`, `src/cpu_spec.rs`):

- **L2-Pinned Multi-Core `BRP2` & `BRL2` (`compress` / `compress_parallel` / `compress_lz2d`):** Auto-detects Zen 1..5 cache geometry (`128 KiB`..`256 KiB` L2 blocks) for bit-identical `1T == NT` multi-core encoding (`7.02x`..`7.55x` on `12` threads, `546+ MB/s` decode) and stride-aware 2D lifting.
- **Planar `YUV420p` Video Residual Codec (`AdaptiveStreamEncoder` / `AdaptiveStreamDecoder`):** Online `CodecProfile::Auto` (`AVC`/`HEVC`/`VP9`/`AV1`) with mirrored empirical CDF priors and deterministic state digests (`src/video.rs`, `src/adaptive_stream.rs`).

![Legacy Nibble 12/12 Benchmark Sweep, BRP2 Scaling, and zero-cc Acceleration Dashboard](assets/zero_rans_benchmarks.svg)

---

## Quickstart

```rust
use zero_rans::zrans::{
    DeadzoneQuantizer, ResidualFrontend, TunnelDecoder, TunnelEncoder, ZransDecoder,
    ZransEncoder, ZransProfile,
};

// 1. Stateless packet or archive stream (single canonical MAGIC_ZRANS wire format)
let mut enc = ZransEncoder::new();
let mut dec = ZransDecoder::new();
let payload = b"fn step(a: i32, b: i32) -> i32 { (a - b) + (b - a) }";

let fast_wire = enc.compress_packet(payload, ZransProfile::VpnFast);
assert_eq!(dec.decompress(&fast_wire).as_deref(), Some(payload.as_slice()));

let max_wire = enc.compress_stream(payload, ZransProfile::MaxRatio);
assert_eq!(dec.decompress(&max_wire).as_deref(), Some(payload.as_slice()));

// 2. Stateful cross-packet tunnel (64 KiB lockstep dictionary, 0 B table overhead)
let mut t_enc = TunnelEncoder::new();
let mut t_dec = TunnelDecoder::new();
let mut wire = Vec::new();
let mut plain = Vec::new();
for seq in 0..4u32 {
    let pkt = format!("{{\"seq\":{},\"status\":\"ok\",\"region\":\"us-east\"}}", seq);
    t_enc.compress_packet(pkt.as_bytes(), &mut wire);
    assert!(t_dec.decompress_packet(&wire, &mut plain).is_ok());
    assert_eq!(plain.as_slice(), pkt.as_bytes());
}

// 3. Optional lossy-to-lossless residual front-end
let quant = DeadzoneQuantizer { step: 8 };
let quantized = quant.quantize(payload);
let q_wire = enc.compress_stream(&quantized, ZransProfile::VpnFast);
assert_eq!(dec.decompress(&q_wire).as_deref(), Some(quantized.as_slice()));
```

Enable automatic `zero-cc` native AVX2 static linking:

```bash
env -u RUSTFLAGS cargo build --release --features zero-cc-native
env -u RUSTFLAGS cargo test --release --features zero-cc-native
```

---

## Verification & Benchmark Commands

```bash
# 1. Full library, doc-test, ZRANS law, and tunnel law suites
env -u RUSTFLAGS cargo test --release --offline
env -u RUSTFLAGS cargo test --doc --offline
env -u RUSTFLAGS cargo test --release --offline --test zrans_laws --test zrans_tunnel_laws

# 2. Live ZRANS suites (VPN 16 MiB tunnel + 64 KiB + multi-MB corpus + knockouts)
env -u RUSTFLAGS cargo run --release --offline --example zrans_bench
env -u RUSTFLAGS cargo run --release --offline --example bvdb_bench

# 3. Held-out unseen-spectrum sweep (portable defaults; optional ZRANS_* path overrides)
#    Env overrides: ZRANS_MD_DIRS, ZRANS_C_DIRS, ZRANS_SQLITE_DB,
#                   ZRANS_WASM_BIN, ZRANS_ARM64_ELF, ZRANS_HOST_ELF
env -u RUSTFLAGS cargo run --release --offline --example heldout_bench

# 4. Static kernel proofs and direct machine-code compilation
zero-check --no-ledger --prove-fns --kernel-strict src/zrans/kernels.rs
zero-cc --emit-elf src/zrans/kernels.rs
zero-cc --target wasm32 src/zrans/kernels.rs
```

---

## License

Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) (see also [NOTICE](NOTICE)). Commercial use requires a separate license from Blind Labs (https://blindlabs.ai).

---

## Live Blind Labs Ecosystem

- **Blind Labs Platform:** [https://blindlabs.ai/](https://blindlabs.ai/) | [Drop-In Engine](https://blindlabs.ai/dropin/) | [Managed Hosting](https://blindlabs.ai/host/) | [Engineering Blog](https://blindlabs.ai/blog/)
- **BlindVPN (Powered by Zero-Dependency Rust):** [https://blindvpn.lol/](https://blindvpn.lol/) | [Guides & Benchmarks](https://blindvpn.lol/guides/) | [Linux VPN](https://blindvpn.lol/guides/linux-vpn/) | [Post-Quantum VPN](https://blindvpn.lol/guides/post-quantum-vpn/) | [WASM Lab](https://blindvpn.lol/lab)
