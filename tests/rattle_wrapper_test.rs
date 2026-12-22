// Copyright 2026 BlindLabs
//! Round-trip and counterfactual tamper tests for `zero_rans::rattle_wrapper`
//! exercising all 6 vendored Rattle (`.rt`) codec crates.

#![forbid(unsafe_code)]

use zero_rans::rattle_wrapper::video_res_rt::Predictor;
use zero_rans::zrans::ZransProfile;
use zero_rans::{
    rattle_compress, rattle_decode_video_residual, rattle_decompress,
    rattle_decompress_with_limit, rattle_encode_video_residual, Error, RattleCodecMode,
    MAGIC_RATTLE_WRAPPER,
};

fn structured_grid(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(((x.wrapping_mul(3) + (y / 4).wrapping_mul(5)) & 0xFF) as u8);
        }
    }
    out
}

fn markov_payload(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut s = 0x1234_5678u32;
    for i in 0..len {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let b = if (i & 3) == 0 {
            b'A' + ((s >> 28) as u8 & 3)
        } else {
            b'a' + ((s >> 29) as u8 & 1)
        };
        out.push(b);
    }
    out
}

#[test]
fn all_rattle_modes_roundtrip_bit_exact() {
    let grid = structured_grid(64, 32);
    let text = markov_payload(4096);
    let modes = [
        RattleCodecMode::Raw,
        RattleCodecMode::Rans8,
        RattleCodecMode::LzWire,
        RattleCodecMode::O1Rans,
        RattleCodecMode::NcNibble,
        RattleCodecMode::BwtMtfRans,
        RattleCodecMode::StrideLz { stride: 64 },
        RattleCodecMode::Lz2d { stride: 64 },
        RattleCodecMode::AdaptiveStream {
            block_size: 1024,
            stride: 64,
        },
        RattleCodecMode::Zrans {
            profile: ZransProfile::VpnFast,
        },
        RattleCodecMode::Zrans {
            profile: ZransProfile::MaxRatio,
        },
        RattleCodecMode::AutoBest,
    ];

    for payload in [&grid[..], &text[..], b"", b"x"] {
        for mode in modes {
            let frame = rattle_compress(payload, mode).expect("rattle_compress");
            assert_eq!(&frame[0..4], &MAGIC_RATTLE_WRAPPER);
            let dec = rattle_decompress(&frame).expect("rattle_decompress");
            assert_eq!(dec, payload, "mismatch for mode={mode:?} len={}", payload.len());
        }
    }

    // Counterfactual non-degeneracy: AutoBest must compress structured grid strictly smaller than Raw.
    let raw_frame = rattle_compress(&grid, RattleCodecMode::Raw).expect("raw");
    let best_frame = rattle_compress(&grid, RattleCodecMode::AutoBest).expect("auto");
    assert_ne!(raw_frame.len(), best_frame.len());
    assert!(best_frame.len() < raw_frame.len() / 2);
}

#[test]
fn video_residual_all_predictors_roundtrip_and_knockout() {
    let (w, h) = (32, 24);
    let prev = structured_grid(w, h);
    let mut curr = prev.clone();
    for (i, b) in curr.iter_mut().enumerate() {
        *b = b.wrapping_add(((i * 7) & 3) as u8);
    }

    for pred in [
        Predictor::Left,
        Predictor::Up,
        Predictor::Paeth,
        Predictor::TemporalPrev,
    ] {
        let prev_arg = if pred == Predictor::TemporalPrev {
            Some(prev.as_slice())
        } else {
            None
        };
        let res = rattle_encode_video_residual(&curr, prev_arg, w, h, pred).expect("encode res");
        let rec = rattle_decode_video_residual(&res, prev_arg, w, h, pred).expect("decode res");
        assert_eq!(rec, curr);

        // Compress the Rattle video residual through Rattle Rans8 and roundtrip back to exact frame.
        let pkt = rattle_compress(&res, RattleCodecMode::Rans8).expect("rans8 res");
        let res2 = rattle_decompress(&pkt).expect("dec res");
        let rec2 = rattle_decode_video_residual(&res2, prev_arg, w, h, pred).expect("rec2");
        assert_eq!(rec2, curr);
    }

    // Counterfactual: missing prev for TemporalPrev fails closed.
    let err = rattle_encode_video_residual(&curr, None, w, h, Predictor::TemporalPrev);
    assert_eq!(err, Err(Error::InvalidDimensions));
}

#[test]
fn fail_closed_tamper_and_limit_knockouts() {
    let data = markov_payload(1024);
    let frame = rattle_compress(&data, RattleCodecMode::O1Rans).expect("encode");

    // 1-bit flip in header, payload, and CRC trailer must all fail closed.
    for idx in [0usize, 4, 17, frame.len() / 2, frame.len() - 1] {
        let mut tampered = frame.clone();
        tampered[idx] ^= 0x01;
        let res = rattle_decompress(&tampered);
        assert!(res.is_err(), "tampered byte at idx={idx} must fail");
    }

    // Decode limit enforcement.
    assert_eq!(
        rattle_decompress_with_limit(&frame, 512),
        Err(Error::OutputTooLarge)
    );

    // Zero stride rejected fail-closed.
    assert_eq!(
        rattle_compress(&data, RattleCodecMode::Lz2d { stride: 0 }),
        Err(Error::InvalidParameter)
    );
    assert_eq!(
        rattle_compress(&data, RattleCodecMode::StrideLz { stride: 0 }),
        Err(Error::InvalidParameter)
    );
}
