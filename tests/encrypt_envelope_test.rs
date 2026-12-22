// Copyright 2026 BlindLabs
//! Round-trip, PADME length-bucket, incompressible-bypass, and fail-closed
//! tamper knockout tests for `zero_rans::encrypt_envelope` (`ZPE1`).

#![forbid(unsafe_code)]

use zero_rans::{
    open_after_decryption, padme_padded_len, peek_envelope_orig_len, seal_for_encryption,
    EncryptProfile, Error, PreEncryptCodec, MAGIC_PRE_ENCRYPT,
};

fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        out.push(((z ^ (z >> 31)) & 0xFF) as u8);
    }
    out
}

#[test]
fn zpe1_all_profiles_padme_and_raw_roundtrip() {
    let json =
        br#"{"user":"alice","event":"vault_sync","chunk":42,"ok":true,"tags":["e2ee","zrans"]}\n"#
            .repeat(200);
    let rand_blob = pseudo_random(4096, 0xCAFE_BABE_1234_5678);
    let mut codec = PreEncryptCodec::new();

    for payload in [&json[..], &rand_blob[..], b"", b"short secret"] {
        for profile in [
            EncryptProfile::Fast,
            EncryptProfile::Balanced,
            EncryptProfile::MaxRatio,
            EncryptProfile::FastBwt,
        ] {
            for padme in [false, true] {
                let env = codec
                    .seal_for_encryption(payload, profile, padme)
                    .expect("seal");
                assert_eq!(&env[0..4], &MAGIC_PRE_ENCRYPT);
                assert_eq!(
                    peek_envelope_orig_len(&env, payload.len() + 64).expect("peek"),
                    payload.len()
                );
                let dec = codec
                    .open_after_decryption(&env, payload.len() + 64)
                    .expect("open");
                assert_eq!(dec, payload);
            }
        }
    }

    // Counterfactual: structured JSON compresses > 10x even WITH PADME padding enabled.
    let env_fast = seal_for_encryption(&json, EncryptProfile::Fast, true).expect("fast");
    let env_max = seal_for_encryption(&json, EncryptProfile::MaxRatio, true).expect("max");
    assert!(env_fast.len() < json.len() / 10);
    assert!(env_max.len() < json.len() / 10);
    assert_eq!(open_after_decryption(&env_fast).expect("dec fast"), json);
    assert_eq!(open_after_decryption(&env_max).expect("dec max"), json);

    // Counterfactual: incompressible CSPRNG bypasses compression cleanly without bloat.
    let env_rand = seal_for_encryption(&rand_blob, EncryptProfile::Fast, true).expect("rand");
    assert_eq!(env_rand[4] & 0x01, 0, "random blob must take raw bypass");
    assert_eq!(env_rand.len(), padme_padded_len(13 + rand_blob.len()));
    assert_eq!(open_after_decryption(&env_rand).expect("dec rand"), rand_blob);
}

#[test]
fn padme_hides_fine_grained_length_differences() {
    // Payloads of 1001..1020 incompressible bytes must collapse to the exact same PADME bucket.
    let mut codec = PreEncryptCodec::new();
    let bucket_ref = codec
        .seal_for_encryption(&pseudo_random(1001, 1), EncryptProfile::Fast, true)
        .expect("seal 1001")
        .len();
    for len in 1002..=1010 {
        let env = codec
            .seal_for_encryption(&pseudo_random(len, len as u64), EncryptProfile::Fast, true)
            .expect("seal");
        assert_eq!(env.len(), bucket_ref, "PADME bucket must mask delta at len={len}");
    }
}

#[test]
fn fail_closed_tamper_malleability_and_zip_bomb_knockouts() {
    let payload = pseudo_random(1005, 99);
    let mut codec = PreEncryptCodec::new();
    let env = codec
        .seal_for_encryption(&payload, EncryptProfile::Fast, true)
        .expect("seal");
    let unpadded = 13 + payload.len();
    assert!(env.len() > unpadded, "test requires non-empty PADME zero tail");

    // 1) Non-zero byte in PADME zero-pad tail MUST fail closed (anti-malleability).
    let mut bad_pad = env.clone();
    bad_pad[unpadded] ^= 0x01;
    assert_eq!(
        codec.open_after_decryption(&bad_pad, 4096),
        Err(Error::TrailingBytes)
    );

    // 2) Reserved flag bit MUST fail closed.
    let mut bad_flag = env.clone();
    bad_flag[4] |= 0x80;
    assert_eq!(
        codec.open_after_decryption(&bad_flag, 4096),
        Err(Error::UnsupportedFormat)
    );

    // 3) Bad magic MUST fail closed.
    let mut bad_magic = env.clone();
    bad_magic[0] ^= 0x01;
    assert_eq!(
        codec.open_after_decryption(&bad_magic, 4096),
        Err(Error::InvalidMagic)
    );

    // 4) Zip-bomb max_out cap enforced before decompression.
    let big_json = br#"{"k":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}"#.repeat(256);
    let comp = codec
        .seal_for_encryption(&big_json, EncryptProfile::Balanced, true)
        .expect("seal big");
    assert_eq!(
        codec.open_after_decryption(&comp, 512),
        Err(Error::OutputTooLarge)
    );
    assert_eq!(
        peek_envelope_orig_len(&comp, 512),
        Err(Error::OutputTooLarge)
    );
}
