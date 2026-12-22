//! Split-stream LZ77 + 8-way interleaved rANS compression (`BRL1`).

use alloc::vec;
use alloc::vec::Vec;

use crate::rans8::{decode_with_limit_into, encode_8way_with_scale, ScaleBits};
use crate::wire::{
    expect_magic, framed_header_crc, write_framed_header, write_substream, Error, Reader, Result,
    DEFAULT_MAX_DECODE_BYTES,
};

/// Framed split-stream LZ magic header (`BRL1`).
pub const MAGIC_LZ_SPLIT: [u8; 4] = *b"BRL1";

const MODE_STORED: u8 = 0;
const MODE_LZ_RANS8: u8 = 1;
const MIN_MATCH: usize = 4;
const MAX_OFFSET: usize = 65_535;
const LZ_ROW_BUCKETS: usize = 2048;
const LZ_ROW_MASK: usize = LZ_ROW_BUCKETS - 1;

/// Single 64-byte cache-line 12-way tag-filtered epoch-biased hash bucket (`0` pointer chasing).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct RowHash64 {
    pub(crate) tags: [u8; 16],
    pub(crate) pos: [u32; 12],
}

const _: () = assert!(core::mem::size_of::<RowHash64>() == 64);

/// Compute 12-way tag ballot mask for `RowHash64` (6x unrolled).
#[inline(always)]
fn row_hash_tag_mask12(tags: &[u8; 16], needle: &[u8; 1], mask_out: &mut [u16; 1]) {
    let t = needle[0];
    let mut mask = 0u16;
    for i in 0..2usize {
        let k = i * 6;
        let eq0 = if tags[k] == t { 1u16 } else { 0u16 };
        let eq1 = if tags[k + 1] == t { 1u16 } else { 0u16 };
        let eq2 = if tags[k + 2] == t { 1u16 } else { 0u16 };
        let eq3 = if tags[k + 3] == t { 1u16 } else { 0u16 };
        let eq4 = if tags[k + 4] == t { 1u16 } else { 0u16 };
        let eq5 = if tags[k + 5] == t { 1u16 } else { 0u16 };
        mask |= (eq0 << k) | (eq1 << (k + 1)) | (eq2 << (k + 2))
            | (eq3 << (k + 3)) | (eq4 << (k + 4)) | (eq5 << (k + 5));
    }
    mask_out[0] = mask;
}

/// Shift 12-way `RowHash64` tag and position arrays right by 1 and insert new head entry.
#[inline(always)]
fn row_hash_shift_insert12(
    tags: &mut [u8; 16], pos: &mut [u32; 12], new_tag: &[u8; 1], new_pos: &[u32; 1],
) {
    tags[11] = tags[10]; tags[10] = tags[9]; tags[9] = tags[8]; tags[8] = tags[7];
    tags[7] = tags[6]; tags[6] = tags[5]; tags[5] = tags[4]; tags[4] = tags[3];
    tags[3] = tags[2]; tags[2] = tags[1]; tags[1] = tags[0]; tags[0] = new_tag[0];
    pos[11] = pos[10]; pos[10] = pos[9]; pos[9] = pos[8]; pos[8] = pos[7];
    pos[7] = pos[6]; pos[6] = pos[5]; pos[5] = pos[4]; pos[4] = pos[3];
    pos[3] = pos[2]; pos[2] = pos[1]; pos[1] = pos[0]; pos[0] = new_pos[0];
}

impl RowHash64 {
    pub(crate) const ZERO: Self = Self { tags: [0u8; 16], pos: [0u32; 12] };

    #[inline(always)]
    pub(crate) fn tag_mask(&self, tag: u8) -> u16 {
        let mut out = [0u16; 1];
        row_hash_tag_mask12(&self.tags, &[tag], &mut out);
        out[0]
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, tag: u8, epoch_pos: u32) {
        row_hash_shift_insert12(&mut self.tags, &mut self.pos, &[tag], &[epoch_pos]);
    }
}

/// Configuration for the split-stream LZ + rANS compressor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzConfig {
    #[doc = "Maximum hash-chain links inspected per position."] pub max_chain: usize,
    #[doc = "Check pos + 1 for a strictly longer match before emitting."] pub lazy_match: bool,
    #[doc = "Probability scale used for the 5 rans8 substreams."] pub scale: ScaleBits,
    #[doc = "Fall back to stored mode when LZ+rANS does not shrink payload."] pub allow_stored_fallback: bool,
}

impl Default for LzConfig {
    #[inline]
    fn default() -> Self {
        Self { max_chain: 12, lazy_match: true, scale: ScaleBits::Bits12, allow_stored_fallback: true }
    }
}

/// Knuth multiplicative 4-byte hash mapped into `(bucket, tag)` for `RowHash64`.
/// @domain v: 0..=4294967295
#[inline(always)]
const fn hash4_row_tag(v: u32) -> (usize, u8) {
    let h = v.wrapping_mul(2_654_435_761);
    (((h >> 21) as usize) & LZ_ROW_MASK, (h >> 13) as u8)
}

/// Saturating 4-bit LZ token nibble encoder (`0..=14` verbatim, `>= 15` -> `15`).
/// @domain len: 0..=65535
#[inline]
const fn token_nibble(len: usize) -> u8 { if len < 15 { len as u8 } else { 15 } }

#[inline]
fn word4_at(data: &[u8], pos: usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let chunk: [u8; 4] = data.get(pos..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(chunk))
}

/// Branchless 32-byte prefix match length kernel (`0..=32`, 16x unrolled).
/// @domain a: 0..=255, b: 0..=255
#[inline]
fn match_eq32_core(a: &[u8; 32], b: &[u8; 32], out: &mut [u32; 1]) {
    let mut matched = 0u32;
    let mut alive = 1u32;
    for k in 0..2usize {
        let idx = k * 16;
        alive &= if a[idx] == b[idx] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 1] == b[idx + 1] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 2] == b[idx + 2] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 3] == b[idx + 3] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 4] == b[idx + 4] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 5] == b[idx + 5] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 6] == b[idx + 6] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 7] == b[idx + 7] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 8] == b[idx + 8] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 9] == b[idx + 9] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 10] == b[idx + 10] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 11] == b[idx + 11] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 12] == b[idx + 12] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 13] == b[idx + 13] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 14] == b[idx + 14] { 1u32 } else { 0u32 };
        matched += alive;
        alive &= if a[idx + 15] == b[idx + 15] { 1u32 } else { 0u32 };
        matched += alive;
    }
    out[0] = matched;
}

/// Branchless 4-byte prefix equality kernel (`1` if all 4 bytes match, else `0`).
/// @domain a: 0..=255, b: 0..=255
#[inline]
fn match_eq4_core(a: &[u8; 4], b: &[u8; 4], out: &mut [u32; 1]) {
    let mut diff = 0u32;
    for k in 0..4usize {
        diff |= (a[k] ^ b[k]) as u32;
    }
    out[0] = if diff == 0 { 1u32 } else { 0u32 };
}

/// 4-lane Knuth multiplicative 4-byte hash kernel (`buckets[k] in 0..2048`, `tags[k] in 0..256`).
/// @domain words: 0..=4294967295
#[inline]
fn hash4_row_tag_batch4_core(words: &[u32; 4], buckets: &mut [u32; 4], tags: &mut [u8; 4]) {
    for k in 0..4usize {
        let h = words[k].wrapping_mul(2_654_435_761);
        buckets[k] = (h >> 21) & 2047;
        tags[k] = ((h >> 13) & 255) as u8;
    }
}

/// 4-step overlapping LZ copy doubling plan (`steps[0..4]`, `state_out = [rem, span, count]`).
/// @domain rem_in: 0..=16777216, span_in: 1..=16777216
#[inline]
fn copy_overlap_plan4_core(
    rem_in: u32, span_in: u32, steps: &mut [u32; 4], state_out: &mut [u32; 3],
) {
    let mut rem = rem_in;
    let mut span = span_in;
    let mut count = 0u32;
    for k in 0..4usize {
        let step = if rem < span { rem } else { span };
        steps[k] = step;
        count += if step > 0 { 1u32 } else { 0u32 };
        rem -= step;
        span += step;
    }
    state_out[0] = rem;
    state_out[1] = span;
    state_out[2] = count;
}

/// 8-lane LZ token nibble unpacker (`lit_n[k] = tok >> 4`, `mat_n[k] = tok & 0x0F`).
/// @domain toks: 0..=255
#[inline]
fn split_tok_nibbles8_core(toks: &[u8; 8], lit_n: &mut [u8; 8], mat_n: &mut [u8; 8]) {
    for k in 0..8usize {
        let t = toks[k];
        lit_n[k] = t >> 4;
        mat_n[k] = t & 0x0F;
    }
}

/// Scan up to 4 LZ4-style base-255 extension bytes into `out = [sum, consumed, done]`.
/// @domain take: 1..=4
#[inline]
fn scan_ext_len4_core(chunk: &[u8; 4], take: u32, out: &mut [u32; 3]) {
    let mut sum = 0u32;
    let mut consumed = 0u32;
    let mut done = 0u32;
    for k in 0..4usize {
        if done == 0 && (k as u32) < take {
            let b = chunk[k] as u32;
            sum += b;
            consumed += 1;
            if b < 255 { done = 1; }
        }
    }
    out[0] = sum;
    out[1] = consumed;
    out[2] = done;
}

#[inline]
fn load_pair32(data: &[u8], a: usize, b: usize, ba: &mut [u8; 32], bb: &mut [u8; 32]) -> bool {
    let (Some(sa), Some(sb)) = (data.get(a..a + 32), data.get(b..b + 32)) else { return false; };
    ba.copy_from_slice(sa);
    bb.copy_from_slice(sb);
    true
}

/// Fast 32-byte-at-a-time match length computation (pure safe Rust).
#[inline]
pub(crate) fn match_len_at(data: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut len = 0usize;
    let mut m_out = [0u32; 1];
    let (mut ba, mut bb) = ([0u8; 32], [0u8; 32]);
    while len + 32 <= limit {
        if !load_pair32(data, a + len, b + len, &mut ba, &mut bb) { break; }
        match_eq32_core(&ba, &bb, &mut m_out);
        len += m_out[0] as usize;
        if m_out[0] < 32 { return len; }
    }
    let rem = limit.saturating_sub(len);
    if rem > 0 {
        ba = [0u8; 32];
        bb = [0u8; 32];
        let take = rem.min(32);
        ba[..take].copy_from_slice(&data[a + len..a + len + take]);
        bb[..take].copy_from_slice(&data[b + len..b + len + take]);
        match_eq32_core(&ba, &bb, &mut m_out);
        len += (m_out[0] as usize).min(take);
    }
    len
}

struct MatchFinder { rows: Vec<RowHash64> }

impl MatchFinder {
    fn new() -> Self { Self { rows: vec![RowHash64::ZERO; LZ_ROW_BUCKETS] } }

    #[inline]
    fn insert_only(&mut self, data: &[u8], pos: usize) {
        if let Some(w) = word4_at(data, pos) {
            let (b, tag) = hash4_row_tag(w);
            self.rows[b].insert(tag, (pos as u32).wrapping_add(1));
        }
    }

    fn find_and_insert(&mut self, data: &[u8], pos: usize, max_chain: usize) -> (usize, usize) {
        let max_len = data.len() - pos;
        let Some(cur_w) = word4_at(data, pos) else { return (0, 0); };
        let (b, tag) = hash4_row_tag(cur_w);
        let row = self.rows[b];
        self.rows[b].insert(tag, (pos as u32).wrapping_add(1));
        if max_len < MIN_MATCH { return (0, 0); }
        let (mut best_len, mut best_off, mut steps) = (MIN_MATCH - 1, 0usize, 0usize);
        let mut mask = row.tag_mask(tag);
        let limit = max_chain.min(12);
        while mask != 0 && steps < limit {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(cpos_u32) = row.pos[slot].checked_sub(1) else { continue; };
            let cpos = cpos_u32 as usize;
            if pos <= cpos || pos - cpos > MAX_OFFSET { continue; }
            if data[cpos + best_len] != data[pos + best_len] { steps += 1; continue; }
            let (mut pa, mut pb) = ([0u8; 4], [0u8; 4]);
            pa.copy_from_slice(&data[cpos..cpos + 4]);
            pb.copy_from_slice(&data[pos..pos + 4]);
            let mut eq4 = [0u32; 1];
            match_eq4_core(&pa, &pb, &mut eq4);
            if eq4[0] != 0 {
                let mlen = match_len_at(data, cpos, pos, max_len);
                if mlen > best_len {
                    (best_len, best_off) = (mlen, pos - cpos);
                    if best_len == max_len || best_len >= 258 { break; }
                }
            }
            steps += 1;
        }
        if best_len >= MIN_MATCH { (best_len, best_off) } else { (0, 0) }
    }
}

/// Encode up to 4 bytes of LZ4-style base-255 length extension into a fixed stack chunk.
/// `meta = [next_rem_plus1_or_0, bytes_written]`.
#[inline]
fn encode_ext_len_chunk4(rem_in: &[u32; 1], out: &mut [u8; 4], meta: &mut [u32; 2]) {
    let mut rem = rem_in[0];
    let mut written = 0u32;
    let mut active = 1u32;
    for i in 0..4 {
        let ge = rem >= 255;
        out[i] = if ge { 255u8 } else { rem as u8 };
        rem = if ge { rem.wrapping_sub(255) } else { 0 };
        written = written.wrapping_add(active);
        active = if ge { active } else { 0 };
    }
    meta[0] = if active != 0 { rem.wrapping_add(1) } else { 0 };
    meta[1] = written;
}

/// Append LZ4-style base-255 length extension bytes to `ext`.
#[inline]
pub(crate) fn push_ext_len(ext: &mut Vec<u8>, mut extra: usize) {
    let mut buf = [0u8; 4];
    let mut meta = [0u32; 2];
    loop {
        if extra > (u32::MAX as usize - 1) {
            ext.extend_from_slice(&[255u8; 4]);
            extra -= 4 * 255;
            continue;
        }
        encode_ext_len_chunk4(&[extra as u32], &mut buf, &mut meta);
        ext.extend_from_slice(&buf[..meta[1] as usize]);
        if meta[0] == 0 { break; }
        extra = (meta[0] - 1) as usize;
    }
}

/// Pack LZ packet token byte and `(offset - 1)` lo/hi bytes from `[lit_len, mat_adj, off_m1]`.
#[inline]
fn pack_lz_token_off(params: &[u32; 3], hdr: &mut [u8; 3]) {
    let lit_n = if params[0] < 15 { params[0] as u8 } else { 15 };
    let mat_n = if params[1] < 15 { params[1] as u8 } else { 15 };
    hdr[0] = (lit_n << 4) | mat_n;
    hdr[1] = (params[2] & 0xFF) as u8;
    hdr[2] = ((params[2] >> 8) & 0xFF) as u8;
}

/// Read LZ4-style base-255 length extension bytes with overflow and budget checks.
#[inline]
pub(crate) fn read_ext_len(ext: &[u8], pos: &mut usize, max_add: usize) -> Result<usize> {
    let mut total = 0usize;
    let mut out = [0u32; 3];
    loop {
        let take = ext.len().saturating_sub(*pos).min(4);
        if take == 0 { return Err(Error::CorruptLzStream); }
        let mut chunk = [0u8; 4];
        chunk[..take].copy_from_slice(&ext[*pos..*pos + take]);
        scan_ext_len4_core(&chunk, take as u32, &mut out);
        *pos += out[1] as usize;
        total = total.checked_add(out[0] as usize).ok_or(Error::CorruptLzStream)?;
        if total > max_add { return Err(Error::OutputTooLarge); }
        if out[2] != 0 { return Ok(total); }
    }
}

fn push_packet(streams: &mut [Vec<u8>; 5], lits: &[u8], match_pair: Option<(usize, usize)>) {
    let lit_n = token_nibble(lits.len());
    let (mat_adj, off_m1) = match_pair
        .map_or((0usize, 0usize), |(mlen, off)| (mlen - (MIN_MATCH - 1), off - 1));
    let mut hdr = [0u8; 3];
    pack_lz_token_off(&[lits.len().min(15) as u32, mat_adj.min(15) as u32, off_m1 as u32], &mut hdr);
    let mat_n = hdr[0] & 0x0F;
    streams[0].push(hdr[0]);
    if lit_n == 15 { push_ext_len(&mut streams[4], lits.len() - 15); }
    streams[1].extend_from_slice(lits);
    if match_pair.is_some() {
        if mat_n == 15 { push_ext_len(&mut streams[4], mat_adj - 15); }
        streams[2].push(hdr[1]);
        streams[3].push(hdr[2]);
    }
}

#[inline]
fn apply_insert4(finder: &mut MatchFinder, b4: &[u32; 4], t4: &[u8; 4], cur: usize) {
    let base = cur as u32;
    finder.rows[b4[0] as usize].insert(t4[0], base.wrapping_add(1));
    finder.rows[b4[1] as usize].insert(t4[1], base.wrapping_add(2));
    finder.rows[b4[2] as usize].insert(t4[2], base.wrapping_add(3));
    finder.rows[b4[3] as usize].insert(t4[3], base.wrapping_add(4));
}

#[inline]
fn load_word4_quad(data: &[u8], cur: usize) -> Option<[u32; 4]> {
    Some([
        word4_at(data, cur)?,
        word4_at(data, cur.checked_add(1)?)?,
        word4_at(data, cur.checked_add(2)?)?,
        word4_at(data, cur.checked_add(3)?)?,
    ])
}

fn insert_span_batch(finder: &mut MatchFinder, data: &[u8], start: usize, end: usize) {
    let mut cur = start;
    while cur + 4 <= end {
        if let Some(words) = load_word4_quad(data, cur) {
            let (mut b4, mut t4) = ([0u32; 4], [0u8; 4]);
            hash4_row_tag_batch4_core(&words, &mut b4, &mut t4);
            apply_insert4(finder, &b4, &t4, cur);
            cur += 4;
        } else {
            finder.insert_only(data, cur);
            cur += 1;
        }
    }
    if cur < end { finder.insert_only(data, cur); cur += 1; }
    if cur < end { finder.insert_only(data, cur); cur += 1; }
    if cur < end { finder.insert_only(data, cur); }
}

#[inline]
fn resolve_lazy_match(
    finder: &mut MatchFinder, data: &[u8], pos: usize, limit: usize,
    cfg: LzConfig, best_len: usize, best_off: usize,
) -> (usize, usize, usize) {
    if !cfg.lazy_match || pos >= limit || best_len >= 128 {
        return (pos, best_len, best_off);
    }
    let (nl, no) = finder.find_and_insert(data, pos + 1, cfg.max_chain.max(1));
    if nl > best_len + 1 { (pos + 1, nl, no) } else { (pos, best_len, best_off) }
}

#[inline]
fn emit_match_and_advance(
    finder: &mut MatchFinder, s: &mut [Vec<u8>; 5], data: &[u8],
    pos: usize, anchor: usize, limit: usize, cfg: LzConfig, bl: usize, bo: usize,
) -> usize {
    let (mpos, best_len, best_off) = resolve_lazy_match(finder, data, pos, limit, cfg, bl, bo);
    push_packet(s, &data[anchor..mpos], Some((best_len, best_off)));
    let end_match = mpos + best_len;
    insert_span_batch(finder, data, mpos + 1, end_match.min(limit + 1));
    end_match
}

fn parse_lz_split(data: &[u8], cfg: LzConfig) -> [Vec<u8>; 5] {
    let n = data.len();
    let mut s = [
        Vec::with_capacity(n / 8 + 16), Vec::with_capacity(n / 2 + 16),
        Vec::with_capacity(n / 8 + 16), Vec::with_capacity(n / 8 + 16),
        Vec::with_capacity(n / 32 + 16),
    ];
    if n == 0 { return s; }
    if n < MIN_MATCH {
        push_packet(&mut s, data, None);
        return s;
    }
    let (max_chain, mut finder, mut pos, mut anchor) = (cfg.max_chain.max(1), MatchFinder::new(), 0, 0);
    let limit = n - MIN_MATCH;
    while pos <= limit {
        let (bl, bo) = finder.find_and_insert(data, pos, max_chain);
        if bl < MIN_MATCH {
            pos += 1;
            continue;
        }
        pos = emit_match_and_advance(&mut finder, &mut s, data, pos, anchor, limit, cfg, bl, bo);
        anchor = pos;
    }
    if anchor < n { push_packet(&mut s, &data[anchor..], None); }
    s
}

/// Compress `data` using split-stream LZ77 + 8-way interleaved rANS.
pub fn compress_lz_split(data: &[u8]) -> Result<Vec<u8>> {
    compress_lz_split_with_config(data, LzConfig::default())
}

/// Compress `data` using split-stream LZ77 + 8-way interleaved rANS with custom [`LzConfig`].
pub fn compress_lz_split_with_config(data: &[u8], cfg: LzConfig) -> Result<Vec<u8>> {
    let orig_len = u32::try_from(data.len()).map_err(|_| Error::InvalidParameter)?;
    if data.is_empty() {
        let mut out = Vec::with_capacity(13);
        write_framed_header(&mut out, &MAGIC_LZ_SPLIT, &[MODE_STORED], 0, &[]);
        return Ok(out);
    }
    let streams = parse_lz_split(data, cfg);
    let c0 = encode_8way_with_scale(&streams[0], cfg.scale)?;
    let c1 = encode_8way_with_scale(&streams[1], cfg.scale)?;
    let c2 = encode_8way_with_scale(&streams[2], cfg.scale)?;
    let c3 = encode_8way_with_scale(&streams[3], cfg.scale)?;
    let c4 = encode_8way_with_scale(&streams[4], cfg.scale)?;
    let est = 32usize + c0.len() + c1.len() + c2.len() + c3.len() + c4.len();
    if cfg.allow_stored_fallback && est >= 13 + data.len() {
        let mut out = Vec::with_capacity(13 + data.len());
        write_framed_header(&mut out, &MAGIC_LZ_SPLIT, &[MODE_STORED], orig_len, data);
        out.extend_from_slice(data);
        return Ok(out);
    }
    let mut out = Vec::with_capacity(est);
    write_framed_header(&mut out, &MAGIC_LZ_SPLIT, &[MODE_LZ_RANS8], orig_len, data);
    write_substream(&mut out, &c0)?;
    write_substream(&mut out, &c1)?;
    write_substream(&mut out, &c2)?;
    write_substream(&mut out, &c3)?;
    write_substream(&mut out, &c4)?;
    Ok(out)
}

/// Copy `match_len` bytes into pre-sized `buf[pos..]` with 16-byte fast path (100% safe Rust).
#[inline]
pub(crate) fn copy_lz_match_slice(
    buf: &mut [u8], pos: usize, offset: usize, match_len: usize,
) -> Result<()> {
    if offset == 0 || offset > pos || match_len > buf.len().saturating_sub(pos) {
        return Err(Error::CorruptLzStream);
    }
    let src = pos - offset;
    if offset >= 16 && match_len <= 16 && pos + 16 <= buf.len() {
        let mut tmp = [0u8; 16];
        tmp.copy_from_slice(&buf[src..src + 16]);
        buf[pos..pos + 16].copy_from_slice(&tmp);
    } else if offset >= 8 && match_len <= 8 && pos + 8 <= buf.len() {
        let mut tmp = [0u8; 8];
        tmp.copy_from_slice(&buf[src..src + 8]);
        buf[pos..pos + 8].copy_from_slice(&tmp);
    } else if offset >= match_len {
        buf.copy_within(src..src + match_len, pos);
    } else if offset == 1 {
        let b = buf[pos - 1];
        buf[pos..pos + match_len].fill(b);
    } else {
        let (mut dst, mut rem, mut span) = (pos, match_len, offset);
        let (mut steps, mut st) = ([0u32; 4], [0u32; 3]);
        while rem > 0 {
            if rem <= 16_777_216 && span <= 16_777_216 {
                copy_overlap_plan4_core(rem as u32, span as u32, &mut steps, &mut st);
                apply_copy_steps_slice(buf, &steps, st[2] as usize, &mut dst, &mut span);
                rem = st[0] as usize;
            } else {
                copy_overlap_one_slice(buf, &mut dst, &mut rem, &mut span);
            }
        }
    }
    Ok(())
}

#[inline]
fn apply_copy_steps_slice(
    buf: &mut [u8], steps: &[u32; 4], count: usize, dst: &mut usize, span: &mut usize,
) {
    if count > 0 {
        let s = steps[0] as usize;
        buf.copy_within(*dst - *span..*dst - *span + s, *dst);
        *dst += s; *span += s;
    }
    if count > 1 {
        let s = steps[1] as usize;
        buf.copy_within(*dst - *span..*dst - *span + s, *dst);
        *dst += s; *span += s;
    }
    if count > 2 {
        let s = steps[2] as usize;
        buf.copy_within(*dst - *span..*dst - *span + s, *dst);
        *dst += s; *span += s;
    }
    if count > 3 {
        let s = steps[3] as usize;
        buf.copy_within(*dst - *span..*dst - *span + s, *dst);
        *dst += s; *span += s;
    }
}

#[inline]
fn apply_copy_steps_vec(out: &mut Vec<u8>, steps: &[u32; 4], count: usize, span: &mut usize) {
    if count > 0 {
        let s = steps[0] as usize;
        let st = out.len() - *span;
        out.extend_from_within(st..st + s);
        *span += s;
    }
    if count > 1 {
        let s = steps[1] as usize;
        let st = out.len() - *span;
        out.extend_from_within(st..st + s);
        *span += s;
    }
    if count > 2 {
        let s = steps[2] as usize;
        let st = out.len() - *span;
        out.extend_from_within(st..st + s);
        *span += s;
    }
    if count > 3 {
        let s = steps[3] as usize;
        let st = out.len() - *span;
        out.extend_from_within(st..st + s);
        *span += s;
    }
}

/// Copy `match_len` bytes from `out[out.len() - offset..]` supporting overlapping periodic matches.
#[inline]
pub(crate) fn copy_lz_match(out: &mut Vec<u8>, offset: usize, match_len: usize) -> Result<()> {
    let pos = out.len();
    if offset == 0 || offset > pos { return Err(Error::CorruptLzStream); }
    if offset >= match_len {
        let start = pos - offset;
        out.extend_from_within(start..start + match_len);
    } else if offset == 1 {
        let b = out[pos - 1];
        out.resize(pos + match_len, b);
    } else {
        let (mut rem, mut span) = (match_len, offset);
        let (mut steps, mut st) = ([0u32; 4], [0u32; 3]);
        while rem > 0 {
            if rem <= 16_777_216 && span <= 16_777_216 {
                copy_overlap_plan4_core(rem as u32, span as u32, &mut steps, &mut st);
                apply_copy_steps_vec(out, &steps, st[2] as usize, &mut span);
                rem = st[0] as usize;
            } else {
                copy_overlap_one_vec(out, &mut rem, &mut span);
            }
        }
    }
    Ok(())
}

#[inline]
fn decode_nibble_len(nibble: usize, base: usize, budget: usize, ext: &[u8], ep: &mut usize) -> Result<usize> {
    if nibble > 15 || base > 16 { return Err(Error::CorruptLzStream); }
    let mut len = nibble + base;
    if nibble == 15 {
        let extra = read_ext_len(ext, ep, budget.saturating_sub(15 + base))?;
        len = len.checked_add(extra).ok_or(Error::OutputTooLarge)?;
    }
    if len > budget { Err(Error::OutputTooLarge) } else { Ok(len) }
}

#[inline]
fn decode_lz_offset_plus1(lo: u8, hi: u8) -> u32 {
    (((hi as u32) << 8) | (lo as u32)) + 1
}

#[inline]
fn copy_overlap_one_slice(buf: &mut [u8], dst: &mut usize, rem: &mut usize, span: &mut usize) {
    let step = (*rem).min(*span);
    buf.copy_within(*dst - *span..*dst - *span + step, *dst);
    *dst += step;
    *rem -= step;
    *span += step;
}

#[inline]
fn copy_overlap_one_vec(out: &mut Vec<u8>, rem: &mut usize, span: &mut usize) {
    let step = (*rem).min(*span);
    let start = out.len() - *span;
    out.extend_from_within(start..start + step);
    *rem -= step;
    *span += step;
}

#[inline]
fn decode_one_lz_token(
    lit_n: u8, mat_n: u8, orig_len: usize,
    literals: &[u8], offset_lo: &[u8], offset_hi: &[u8], ext_lens: &[u8],
    out: &mut Vec<u8>, curs: &mut [usize; 3],
) -> Result<()> {
    let bud = orig_len - out.len();
    let lit_len = decode_nibble_len(usize::from(lit_n), 0, bud, ext_lens, &mut curs[2])?;
    let lit_end = curs[0].checked_add(lit_len).ok_or(Error::CorruptLzStream)?;
    out.extend_from_slice(literals.get(curs[0]..lit_end).ok_or(Error::CorruptLzStream)?);
    curs[0] = lit_end;
    if mat_n > 0 {
        let mlen = decode_nibble_len(
            usize::from(mat_n), MIN_MATCH - 1, orig_len - out.len(), ext_lens, &mut curs[2],
        )?;
        let lo = *offset_lo.get(curs[1]).ok_or(Error::CorruptLzStream)?;
        let hi = *offset_hi.get(curs[1]).ok_or(Error::CorruptLzStream)?;
        curs[1] += 1;
        copy_lz_match(out, decode_lz_offset_plus1(lo, hi) as usize, mlen)?;
    }
    Ok(())
}

#[inline]
fn decode_lz_token_batch(
    lit_n8: &[u8; 8], mat_n8: &[u8; 8], take: usize, orig_len: usize,
    literals: &[u8], offset_lo: &[u8], offset_hi: &[u8], ext_lens: &[u8],
    out: &mut Vec<u8>, curs: &mut [usize; 3],
) -> Result<()> {
    if take > 0 {
        decode_one_lz_token(
            lit_n8[0], mat_n8[0], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 1 {
        decode_one_lz_token(
            lit_n8[1], mat_n8[1], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 2 {
        decode_one_lz_token(
            lit_n8[2], mat_n8[2], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 3 {
        decode_one_lz_token(
            lit_n8[3], mat_n8[3], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 4 {
        decode_one_lz_token(
            lit_n8[4], mat_n8[4], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 5 {
        decode_one_lz_token(
            lit_n8[5], mat_n8[5], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 6 {
        decode_one_lz_token(
            lit_n8[6], mat_n8[6], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    if take > 7 {
        decode_one_lz_token(
            lit_n8[7], mat_n8[7], orig_len, literals, offset_lo, offset_hi, ext_lens, out, curs,
        )?;
    }
    Ok(())
}

/// Decompress a `BRL1` split-stream LZ + 8-way rANS frame.
pub fn decompress_lz_split(input: &[u8]) -> Result<Vec<u8>> {
    decompress_lz_split_with_limit(input, DEFAULT_MAX_DECODE_BYTES)
}

/// Decompress a `BRL1` frame enforcing a caller-specified maximum output length.
pub fn decompress_lz_split_with_limit(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut reader = Reader::new(input);
    expect_magic(&mut reader, &MAGIC_LZ_SPLIT)?;
    let (mode, orig_u32, expected_crc) = (reader.read_u8()?, reader.read_u32_le()?, reader.read_u32_le()?);
    let orig_len = orig_u32 as usize;
    if orig_len > max_output_bytes { return Err(Error::OutputTooLarge); }
    let meta = [mode];
    if orig_len == 0 || mode == MODE_STORED {
        if orig_len == 0 && mode != MODE_STORED { return Err(Error::UnsupportedFormat); }
        let raw = if orig_len == 0 { &[][..] } else { reader.read_bytes(orig_len)? };
        reader.finish()?;
        if framed_header_crc(&MAGIC_LZ_SPLIT, &meta, orig_u32, raw) != expected_crc {
            return Err(Error::ChecksumMismatch);
        }
        return Ok(raw.to_vec());
    }
    if mode != MODE_LZ_RANS8 { return Err(Error::UnsupportedFormat); }
    let mut bufs: [Vec<u8>; 5] = Default::default();
    decode_with_limit_into(reader.read_substream()?, orig_len, &mut bufs[0])?;
    decode_with_limit_into(reader.read_substream()?, orig_len, &mut bufs[1])?;
    decode_with_limit_into(reader.read_substream()?, orig_len, &mut bufs[2])?;
    decode_with_limit_into(reader.read_substream()?, orig_len, &mut bufs[3])?;
    decode_with_limit_into(reader.read_substream()?, orig_len, &mut bufs[4])?;
    reader.finish()?;
    let [tokens, literals, offset_lo, offset_hi, ext_lens] = bufs;
    if offset_lo.len() != offset_hi.len() { return Err(Error::CorruptLzStream); }

    let (mut out, mut curs) = (Vec::with_capacity(orig_len), [0usize; 3]);
    let mut t_idx = 0usize;
    let (mut lit_n8, mut mat_n8) = ([0u8; 8], [0u8; 8]);
    while t_idx < tokens.len() {
        let take = (tokens.len() - t_idx).min(8);
        let mut t8 = [0u8; 8];
        t8[..take].copy_from_slice(&tokens[t_idx..t_idx + take]);
        split_tok_nibbles8_core(&t8, &mut lit_n8, &mut mat_n8);
        decode_lz_token_batch(
            &lit_n8, &mat_n8, take, orig_len, &literals, &offset_lo, &offset_hi,
            &ext_lens, &mut out, &mut curs,
        )?;
        t_idx += take;
    }
    let ok = out.len() == orig_len && curs[0] == literals.len()
        && curs[1] == offset_lo.len() && curs[2] == ext_lens.len();
    if !ok { return Err(Error::CorruptLzStream); }
    if framed_header_crc(&MAGIC_LZ_SPLIT, &meta, orig_u32, &out) != expected_crc {
        return Err(Error::ChecksumMismatch);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz_split_roundtrip_repetitive_overlapping_and_short() {
        let mut data = Vec::new();
        for i in 0..400usize {
            data.extend_from_slice(b"ABCDABCDABCD_frame_delta_00000000_");
            data.push((i & 0xFF) as u8);
        }
        data.extend(core::iter::repeat(0x7Au8).take(512));
        for _ in 0..200 { data.extend_from_slice(b"XYZ"); }
        let comp = compress_lz_split(&data).expect("compress");
        assert!(comp.len() * 4 < data.len());
        assert_eq!(decompress_lz_split(&comp).expect("decompress"), data);
        for len in 0..=20usize {
            let s: Vec<u8> = (0..len).map(|i| (i * 13) as u8).collect();
            assert_eq!(decompress_lz_split(&compress_lz_split(&s).expect("c")).expect("d"), s);
        }
    }
}
