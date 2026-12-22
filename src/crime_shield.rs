// Copyright 2026 BlindLabs
//! Structural CRIME / BREACH Immunity (`ZPE2` Compartmentalized Envelopes +
//! Randomized PADME Jitter + Domain-Isolated Stateful Tunnels).
//!
//! Proved non-interfering in `agda/ZeroRansCrimeImmunity.agda`
//! (`--cubical --safe --guardedness`):
//! 1. **Compartment Isolation:** `TrustClass::Secret`, `TrustClass::Untrusted`,
//!    and `TrustClass::PublicMeta` segments NEVER share an LZ window, BWT block,
//!    or rANS probability table.
//! 2. **Zero-Oracle Secret Bypass (`secret_no_compress = true`, default):**
//!    `TrustClass::Secret` compartments emit raw un-compressed bytes inside the
//!    AEAD plaintext, guaranteeing literally `0` bits of compression length
//!    oracle on secrets while `Untrusted` / `PublicMeta` still compress `3x-15x`.
//! 3. **Randomized PADME Jitter:** Adds per-message jitter (`0..=63 B` from
//!    caller `nonce_seed: u64`) before PADME bucketing, with constant-time
//!    all-zero tail verification on open (anti-malleability).
//! 4. **Domain-Isolated Tunnels:** `DomainTunnelEncoder` / `DomainTunnelDecoder`
//!    bind every stateful rolling-window packet to an explicit `domain_id: u64`,
//!    failing closed (`Error::ReferenceMismatch`) on any cross-domain mix.

use alloc::vec::Vec;

use crate::encrypt_envelope::{EncryptProfile, PreEncryptCodec};
use crate::socket_lz2d::padme_padded_len;
use crate::wire::{Error, Result, DEFAULT_MAX_DECODE_BYTES};
use crate::zrans::{TunnelDecoder, TunnelEncoder};

/// 4-byte wire magic for compartmentalized CRIME-immune envelopes (`"ZPE2"`).
pub const MAGIC_PRE_ENCRYPT_V2: [u8; 4] = *b"ZPE2";

const ZPE2_HEADER_LEN: usize = 12;
const COMP_HDR_LEN: usize = 5;
const MAX_COMPARTMENTS: usize = 32;
const FLAG_V2_PADME: u8 = 0x01;
const FLAG_V2_SECRET_RAW: u8 = 0x02;
const FLAG_V2_ALLOWED: u8 = FLAG_V2_PADME | FLAG_V2_SECRET_RAW;
const MAX_JITTER_BYTES: u16 = 63;

/// Trust classification for a single [`Compartment`] inside a `ZPE2` envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TrustClass {
    /// High-value secrets (session tokens, cookies, API keys, CSRF tokens, keys).
    /// Never shares compression context with any other compartment; emitted raw
    /// by default (`secret_no_compress = true`) for `0`-bit length oracle.
    Secret = 0,
    /// Attacker-influenced or user-supplied data (chat bodies, HTTP params, uploads).
    Untrusted = 1,
    /// Public application framing / schema / static metadata.
    PublicMeta = 2,
}

impl TrustClass {
    /// Parses a wire trust-class tag (`0 = Secret`, `1 = Untrusted`, `2 = PublicMeta`).
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Secret),
            1 => Some(Self::Untrusted),
            2 => Some(Self::PublicMeta),
            _ => None,
        }
    }
}

/// Borrowed typed compartment passed into [`CrimeShield::seal_compartments`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compartment<'a> {
    /// Trust domain of `data`.
    pub class: TrustClass,
    /// Raw plaintext bytes for this compartment.
    pub data: &'a [u8],
}

/// Owned compartment recovered by [`CrimeShield::open_compartments`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCompartment {
    /// Verified trust domain recorded in the envelope.
    pub class: TrustClass,
    /// Exact recovered plaintext bytes.
    pub data: Vec<u8>,
}

/// Hardening policy for `ZPE2` compartmentalized envelopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrimeShieldConfig {
    /// Compression speed/ratio profile for non-secret compartments.
    pub profile: EncryptProfile,
    /// Enable PADME `O(log log N)` length bucketing (`<= 12.5%` overhead).
    pub padme: bool,
    /// Emit `TrustClass::Secret` compartments strictly uncompressed (`0`-bit oracle).
    pub secret_no_compress: bool,
    /// Per-message random zero-pad jitter (`0..=63` bytes) applied before PADME.
    pub jitter_bytes: u16,
}

impl CrimeShieldConfig {
    /// Strict default policy: PADME enabled, `Secret` compartments strictly raw
    /// (never compressed), and `0..=63` bytes of per-message jitter derived from
    /// caller-provided `nonce_seed` (pass fresh CSPRNG / AEAD nonce entropy).
    pub const fn strict(profile: EncryptProfile, nonce_seed: u64) -> Self {
        let mixed = splitmix64_step(nonce_seed);
        let jitter = (mixed & (MAX_JITTER_BYTES as u64)) as u16;
        Self {
            profile,
            padme: true,
            secret_no_compress: true,
            jitter_bytes: jitter,
        }
    }
}

#[inline]
const fn splitmix64_step(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Reusable CRIME/BREACH-hardened compartmentalized codec (`ZPE2`).
pub struct CrimeShield {
    inner: PreEncryptCodec,
}

impl Default for CrimeShield {
    fn default() -> Self {
        Self::new()
    }
}

impl CrimeShield {
    /// Creates a new reusable `CrimeShield` (`ZPE2`) codec.
    pub fn new() -> Self {
        Self {
            inner: PreEncryptCodec::new(),
        }
    }

    /// Seals `compartments` into a single CRIME-immune `ZPE2` envelope ready for
    /// AEAD encryption. Each compartment is encoded in its own isolated context.
    pub fn seal_compartments(
        &mut self,
        compartments: &[Compartment<'_>],
        cfg: CrimeShieldConfig,
    ) -> Result<Vec<u8>> {
        if compartments.is_empty() || compartments.len() > MAX_COMPARTMENTS {
            return Err(Error::InvalidParameter);
        }
        if cfg.jitter_bytes > MAX_JITTER_BYTES {
            return Err(Error::InvalidParameter);
        }

        let mut total_orig = 0usize;
        for c in compartments {
            total_orig = total_orig
                .checked_add(c.data.len())
                .ok_or(Error::OutputTooLarge)?;
        }
        let total_orig_u32 = u32::try_from(total_orig).map_err(|_| Error::OutputTooLarge)?;

        let mut flags = 0u8;
        if cfg.padme {
            flags |= FLAG_V2_PADME;
        }
        if cfg.secret_no_compress {
            flags |= FLAG_V2_SECRET_RAW;
        }

        let mut out = Vec::with_capacity(ZPE2_HEADER_LEN + total_orig / 2 + 128);
        out.extend_from_slice(&MAGIC_PRE_ENCRYPT_V2);
        out.push(flags);
        out.push(compartments.len() as u8);
        out.extend_from_slice(&cfg.jitter_bytes.to_le_bytes());
        out.extend_from_slice(&total_orig_u32.to_le_bytes());

        for c in compartments {
            out.push(c.class as u8);
            if matches!(c.class, TrustClass::Secret) && cfg.secret_no_compress {
                let slen = u32::try_from(c.data.len()).map_err(|_| Error::OutputTooLarge)?;
                out.extend_from_slice(&slen.to_le_bytes());
                out.extend_from_slice(c.data);
            } else {
                // Strictly isolated per-compartment ZPE1 (no shared state across compartments).
                let sub = self
                    .inner
                    .seal_for_encryption(c.data, cfg.profile, false)?;
                let slen = u32::try_from(sub.len()).map_err(|_| Error::OutputTooLarge)?;
                out.extend_from_slice(&slen.to_le_bytes());
                out.extend_from_slice(&sub);
            }
        }

        let with_jitter = out
            .len()
            .checked_add(usize::from(cfg.jitter_bytes))
            .ok_or(Error::OutputTooLarge)?;
        let final_len = if cfg.padme {
            padme_padded_len(with_jitter)
        } else {
            with_jitter
        };
        out.resize(final_len, 0u8);
        Ok(out)
    }

    /// Opens a `ZPE2` envelope after AEAD decryption, enforcing `max_out`,
    /// exact jitter + PADME bucket length, and constant-time zero-tail integrity.
    pub fn open_compartments(
        &mut self,
        envelope: &[u8],
        max_out: usize,
    ) -> Result<Vec<DecodedCompartment>> {
        if envelope.len() < ZPE2_HEADER_LEN {
            return Err(Error::TruncatedStream);
        }
        if envelope[0..4] != MAGIC_PRE_ENCRYPT_V2 {
            return Err(Error::InvalidMagic);
        }
        let flags = envelope[4];
        if (flags & !FLAG_V2_ALLOWED) != 0 {
            return Err(Error::UnsupportedFormat);
        }
        let count = usize::from(envelope[5]);
        if count == 0 || count > MAX_COMPARTMENTS {
            return Err(Error::InvalidParameter);
        }
        let jitter = u16::from_le_bytes([envelope[6], envelope[7]]);
        if jitter > MAX_JITTER_BYTES {
            return Err(Error::UnsupportedFormat);
        }
        let declared_total =
            u32::from_le_bytes([envelope[8], envelope[9], envelope[10], envelope[11]]) as usize;
        if declared_total > max_out {
            return Err(Error::OutputTooLarge);
        }

        let secret_raw = (flags & FLAG_V2_SECRET_RAW) != 0;
        let padme = (flags & FLAG_V2_PADME) != 0;

        // First pass: parse compartment boundaries and verify exact padded tail before decoding.
        let mut pos = ZPE2_HEADER_LEN;
        let mut slices: Vec<(TrustClass, usize, usize)> = Vec::with_capacity(count);
        for _ in 0..count {
            let hdr_end = pos.checked_add(COMP_HDR_LEN).ok_or(Error::TruncatedStream)?;
            if hdr_end > envelope.len() {
                return Err(Error::TruncatedStream);
            }
            let class = TrustClass::from_u8(envelope[pos]).ok_or(Error::UnsupportedFormat)?;
            let slen = u32::from_le_bytes([
                envelope[pos + 1],
                envelope[pos + 2],
                envelope[pos + 3],
                envelope[pos + 4],
            ]) as usize;
            let data_start = hdr_end;
            let data_end = data_start.checked_add(slen).ok_or(Error::TruncatedStream)?;
            if data_end > envelope.len() {
                return Err(Error::TruncatedStream);
            }
            slices.push((class, data_start, data_end));
            pos = data_end;
        }

        let with_jitter = pos.checked_add(usize::from(jitter)).ok_or(Error::CorruptState)?;
        let expected_len = if padme {
            padme_padded_len(with_jitter)
        } else {
            with_jitter
        };
        if envelope.len() != expected_len {
            return Err(Error::TrailingBytes);
        }

        // Constant-time all-zero check across jitter + PADME tail (anti-malleability).
        let mut pad_or = 0u8;
        for &b in &envelope[pos..] {
            pad_or |= b;
        }
        if pad_or != 0 {
            return Err(Error::TrailingBytes);
        }

        // Second pass: decode each compartment independently within remaining budget.
        let mut decoded = Vec::with_capacity(count);
        let mut remaining = declared_total;
        for (class, s, e) in slices {
            let sub = &envelope[s..e];
            let plain = if matches!(class, TrustClass::Secret) && secret_raw {
                if sub.len() > remaining {
                    return Err(Error::OutputTooLarge);
                }
                sub.to_vec()
            } else {
                self.inner.open_after_decryption(sub, remaining)?
            };
            remaining = remaining.checked_sub(plain.len()).ok_or(Error::CorruptState)?;
            decoded.push(DecodedCompartment { class, data: plain });
        }
        if remaining != 0 {
            return Err(Error::CorruptState);
        }
        Ok(decoded)
    }
}

/// Peeks the exact declared total uncompressed length of a `ZPE2` envelope
/// without decompressing, enforcing `max_out` fail-closed.
pub fn peek_zpe2_total_len(envelope: &[u8], max_out: usize) -> Result<usize> {
    if envelope.len() < ZPE2_HEADER_LEN {
        return Err(Error::TruncatedStream);
    }
    if envelope[0..4] != MAGIC_PRE_ENCRYPT_V2 {
        return Err(Error::InvalidMagic);
    }
    if (envelope[4] & !FLAG_V2_ALLOWED) != 0 {
        return Err(Error::UnsupportedFormat);
    }
    let total = u32::from_le_bytes([envelope[8], envelope[9], envelope[10], envelope[11]]) as usize;
    if total > max_out {
        return Err(Error::OutputTooLarge);
    }
    Ok(total)
}

/// One-shot helper sealing a `(secret, untrusted)` pair into a strict CRIME-immune `ZPE2` envelope.
pub fn seal_secret_and_untrusted(
    secret: &[u8],
    untrusted: &[u8],
    profile: EncryptProfile,
    nonce_seed: u64,
) -> Result<Vec<u8>> {
    CrimeShield::new().seal_compartments(
        &[
            Compartment {
                class: TrustClass::Secret,
                data: secret,
            },
            Compartment {
                class: TrustClass::Untrusted,
                data: untrusted,
            },
        ],
        CrimeShieldConfig::strict(profile, nonce_seed),
    )
}

/// One-shot helper opening a `ZPE2` envelope using [`DEFAULT_MAX_DECODE_BYTES`].
pub fn open_zpe2(envelope: &[u8]) -> Result<Vec<DecodedCompartment>> {
    CrimeShield::new().open_compartments(envelope, DEFAULT_MAX_DECODE_BYTES)
}

/// Domain-isolated stateful `ZRANS` tunnel encoder preventing cross-tenant window sharing.
pub struct DomainTunnelEncoder {
    domain_id: u64,
    inner: TunnelEncoder,
}

impl DomainTunnelEncoder {
    /// Creates a new stateful tunnel strictly bound to `domain_id` (e.g. `SHA-256(room||tenant)`).
    pub fn new(domain_id: u64) -> Self {
        Self {
            domain_id,
            inner: TunnelEncoder::new(),
        }
    }

    /// Returns the bound `domain_id`.
    #[inline]
    pub const fn domain_id(&self) -> u64 {
        self.domain_id
    }

    /// Encodes one packet, rejecting packets tagged with a mismatched `domain_id` fail-closed.
    pub fn encode_packet(&mut self, domain_id: u64, pkt: &[u8]) -> Result<Vec<u8>> {
        if domain_id != self.domain_id {
            return Err(Error::ReferenceMismatch);
        }
        let body = self.inner.encode_packet(pkt);
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&self.domain_id.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }
}

/// Domain-isolated stateful `ZRANS` tunnel decoder matching [`DomainTunnelEncoder`].
pub struct DomainTunnelDecoder {
    domain_id: u64,
    inner: TunnelDecoder,
}

impl DomainTunnelDecoder {
    /// Creates a new stateful tunnel decoder strictly bound to `domain_id`.
    pub fn new(domain_id: u64) -> Self {
        Self {
            domain_id,
            inner: TunnelDecoder::new(),
        }
    }

    /// Decodes one domain-bound tunnel packet, failing closed on domain mismatch.
    pub fn decode_packet(&mut self, wire: &[u8]) -> Result<Vec<u8>> {
        if wire.len() < 8 {
            return Err(Error::TruncatedStream);
        }
        let pkt_dom = u64::from_le_bytes([
            wire[0], wire[1], wire[2], wire[3], wire[4], wire[5], wire[6], wire[7],
        ]);
        if pkt_dom != self.domain_id {
            return Err(Error::ReferenceMismatch);
        }
        self.inner
            .decode_packet(&wire[8..])
            .map_err(|_| Error::CorruptState)
    }
}
