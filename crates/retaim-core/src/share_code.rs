// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Native zero-dependency codec for official Genshin Impact TCG 68-char Deck Share Codes,
// matching `genius-invokation/packages/assets-manager/src/sharing.ts` (`decodeRaw` / `encodeRaw`).

use crate::card_def::Registry;
use crate::generated_share_ids::{official_to_share_id, share_id_to_official};
use crate::types::OfficialId;

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Decode a standard Base64 string (68 chars -> 51 bytes for official deck codes).
fn base64_decode_51(src: &str) -> Result<[u8; 51], String> {
    let trimmed = src.trim();
    if trimmed.len() != 68 {
        return Err(format!(
            "invalid share code length: expected 68 base64 chars, got {}",
            trimmed.len()
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut out = [0u8; 51];
    for (chunk_idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let mut vals = [0u8; 4];
        for (k, &ch) in chunk.iter().enumerate() {
            vals[k] = decode_b64_char(ch).ok_or_else(|| {
                format!(
                    "invalid base64 character `{}` at pos {}",
                    ch as char,
                    chunk_idx * 4 + k
                )
            })?;
        }
        let n = (u32::from(vals[0]) << 18)
            | (u32::from(vals[1]) << 12)
            | (u32::from(vals[2]) << 6)
            | u32::from(vals[3]);
        out[chunk_idx * 3] = ((n >> 16) & 0xff) as u8;
        out[chunk_idx * 3 + 1] = ((n >> 8) & 0xff) as u8;
        out[chunk_idx * 3 + 2] = (n & 0xff) as u8;
    }
    Ok(out)
}

#[inline]
fn decode_b64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Encode 51 bytes into a 68-character standard Base64 string (no padding needed: 51 % 3 == 0).
fn base64_encode_51(raw: &[u8; 51]) -> String {
    let mut out = String::with_capacity(68);
    for chunk in raw.as_chunks::<3>().0 {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[(n & 0x3f) as usize] as char);
    }
    out
}

/// Decode raw 68-char share code into 33 official 12-bit share IDs (3 chars + 30 action cards).
pub fn decode_raw_share_ids(code: &str) -> Result<[u16; 33], String> {
    let buf = base64_decode_51(code)?;
    let last = buf[50];
    let mut reordered = [0u8; 51];
    for i in 0..25 {
        reordered[i] = buf[2 * i].wrapping_sub(last);
        reordered[25 + i] = buf[2 * i + 1].wrapping_sub(last);
    }
    reordered[50] = 0;

    let mut ids = [0u16; 33];
    for i in 0..17 {
        let a = (u16::from(reordered[i * 3]) << 4) | (u16::from(reordered[i * 3 + 1]) >> 4);
        let b = ((u16::from(reordered[i * 3 + 1]) & 0x0f) << 8) | u16::from(reordered[i * 3 + 2]);
        ids[i * 2] = a;
        if i * 2 + 1 < 33 {
            ids[i * 2 + 1] = b;
        }
    }
    Ok(ids)
}

/// Encode 33 official 12-bit share IDs into a 68-char share code with given salt byte (`0..=255`).
pub fn encode_raw_share_ids(ids: &[u16; 33], salt: u8) -> String {
    debug_assert!(
        ids.iter().all(|&id| id < 4096),
        "share IDs must fit in 12 bits (< 4096)"
    );
    let mut padded = [0u16; 34];
    padded[..33].copy_from_slice(ids);
    padded[33] = 0;

    let mut reordered = [0u8; 51];
    for i in 0..17 {
        let a = padded[i * 2];
        let b = padded[i * 2 + 1];
        reordered[i * 3] = (a >> 4) as u8;
        reordered[i * 3 + 1] = (((a & 0x0f) << 4) | (b >> 8)) as u8;
        reordered[i * 3 + 2] = (b & 0xff) as u8;
    }

    let mut buf = [0u8; 51];
    for i in 0..25 {
        buf[2 * i] = reordered[i].wrapping_add(salt);
        buf[2 * i + 1] = reordered[25 + i].wrapping_add(salt);
    }
    buf[50] = salt;
    base64_encode_51(&buf)
}

/// Decode a 68-char Genshin Impact TCG share code into `(characters, cards)` official IDs
/// and verify every entry exists in `reg`.
pub fn decode_share_code(
    reg: &Registry,
    code: &str,
) -> Result<([OfficialId; 3], [OfficialId; 30]), String> {
    let raw_ids = decode_raw_share_ids(code)?;
    let mut characters = [0u32; 3];
    for (dst, &sid) in characters.iter_mut().zip(raw_ids[..3].iter()) {
        let oid =
            share_id_to_official(sid).ok_or_else(|| format!("unknown character share_id {sid}"))?;
        if reg.find_character_idx(oid).is_none() {
            return Err(format!("character official_id {oid} not in registry"));
        }
        *dst = oid;
    }
    let mut cards = [0u32; 30];
    for (dst, &sid) in cards.iter_mut().zip(raw_ids[3..33].iter()) {
        let oid =
            share_id_to_official(sid).ok_or_else(|| format!("unknown card share_id {sid}"))?;
        if reg.find_card_idx(oid).is_none() {
            return Err(format!("card official_id {oid} not in registry"));
        }
        *dst = oid;
    }
    Ok((characters, cards))
}

/// Encode `(characters, cards)` official IDs into an official 68-char Genshin TCG share code.
pub fn encode_share_code(
    characters: &[OfficialId; 3],
    cards: &[OfficialId; 30],
) -> Result<String, String> {
    let mut raw_ids = [0u16; 33];
    for (dst, &oid) in raw_ids[..3].iter_mut().zip(characters.iter()) {
        *dst = official_to_share_id(oid)
            .ok_or_else(|| format!("character official_id {oid} has no share_id"))?;
    }
    for (dst, &oid) in raw_ids[3..33].iter_mut().zip(cards.iter()) {
        *dst = official_to_share_id(oid)
            .ok_or_else(|| format!("card official_id {oid} has no share_id"))?;
    }
    Ok(encode_raw_share_ids(&raw_ids, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{CORE_REGISTRY, META_DECKS};

    #[test]
    fn share_code_roundtrips_all_builtin_meta_decks() {
        for deck in META_DECKS {
            let code = encode_share_code(&deck.characters, &deck.cards)
                .unwrap_or_else(|e| panic!("encode failed for {}: {e}", deck.name));
            assert_eq!(code.len(), 68);
            let (chars, cards) = decode_share_code(CORE_REGISTRY, &code)
                .unwrap_or_else(|e| panic!("decode failed for {}: {e}", deck.name));
            assert_eq!(chars, deck.characters);
            assert_eq!(cards, deck.cards);
        }
    }

    #[test]
    fn decodes_live_v73_community_share_codes() {
        // Flins + Ineffa + Columbina Lunar-Charged (GI v7.3.0)
        let (chars, cards) = decode_share_code(
            CORE_REGISTRY,
            "IhDC80gPJkDC9G4PJmDi9i8PIoDw+cMPDZHgy+UcDrJQHuYhDuJiakUmJKFQCvEQD6AA",
        )
        .expect("v7.3 Flins/Ineffa/Columbina share code must decode");
        assert_eq!(chars, [1417, 1418, 1217]);
        assert_eq!(cards.len(), 30);
    }

    #[test]
    fn share_code_rejects_malformed_inputs_and_preserves_salts() {
        assert!(decode_share_code(CORE_REGISTRY, "").is_err());
        assert!(decode_share_code(CORE_REGISTRY, "short").is_err());
        assert!(decode_share_code(CORE_REGISTRY, &"A".repeat(67)).is_err());
        assert!(decode_share_code(CORE_REGISTRY, &"A".repeat(69)).is_err());
        // Invalid base64 char '!' at length 68
        let mut bad_b64 = "A".repeat(67);
        bad_b64.push('!');
        assert!(decode_share_code(CORE_REGISTRY, &bad_b64).is_err());
        // All-zero share IDs are unknown -> error
        assert!(decode_share_code(CORE_REGISTRY, &"A".repeat(68)).is_err());
        // Unknown official ID on encode -> error
        assert!(encode_share_code(&[999_999, 1301, 1303], &META_DECKS[0].cards).is_err());

        // Salt variation roundtrips (0, 1, 127, 255)
        let raw = decode_raw_share_ids(
            "IhDC80gPJkDC9G4PJmDi9i8PIoDw+cMPDZHgy+UcDrJQHuYhDuJiakUmJKFQCvEQD6AA",
        )
        .unwrap();
        for salt in [0u8, 1, 127, 255] {
            let reencoded = encode_raw_share_ids(&raw, salt);
            assert_eq!(reencoded.len(), 68);
            assert_eq!(decode_raw_share_ids(&reencoded).unwrap(), raw);
        }
    }
}
