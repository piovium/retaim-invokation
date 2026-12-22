// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Native zero-dependency codec for official Genshin Impact TCG 68-char Deck Share Codes,
// matching `genius-invokation/packages/assets-manager/src/sharing.ts` (`decodeRaw` / `encodeRaw`).

use crate::generated_share_ids::{official_to_share_id, share_id_to_official};
use crate::types::OfficialId;
use crate::v2::defs::RegistryV2;

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Exact upstream blocked substrings from `packages/assets-manager/src/sharing.ts` (`BLOCK_WORDS`).
/// Matched case-insensitively after ignoring Base64 `+` and `/` separators.
const BLOCK_WORDS: &[&str] = &[
    "1s", "2c8", "2g1c", "4jg", "4jk", "5l3", "64", "6four", "6iv", "6si", "89", "8jiu", "92f",
    "99bb", "a55", "anal", "anus", "ass", "ash0le", "b00b", "b1tch", "b17ch", "ba9", "bb1", "bbw",
    "bdsm", "beaner", "bi7ch", "bimbos", "bitch", "boob", "boner", "c0cks", "c0n", "c4", "cag",
    "ccp", "chink", "clit", "cnm", "cnn", "cock", "coons", "cum", "cunt", "cuum", "cv0", "darkie",
    "dick", "dildo", "dilld0", "dommes", "dpp", "dvda", "ecchi", "erotic", "f4k", "fag1t",
    "fagg1t", "faggot", "fck", "fdp", "fecal", "felch", "feltch", "femdom", "flg", "fm2", "fuck",
    "gay", "gcd", "gdm", "ggc", "girlon", "goatcx", "goatse", "gokkun", "grope", "guro", "gwg",
    "hentai", "hitler", "hjt", "honkey", "hooker", "incest", "j8", "jba", "ji8", "jiba", "jiz",
    "juggs", "jzm", "k7", "kike", "kinky", "kmt", "kock", "liu4", "liusi", "lolita", "lsp", "m0m",
    "m2f", "mh0", "milf", "mof0", "nambla", "negro", "nignog", "nigga", "nigger", "nipple",
    "njink", "nmd", "ntd", "ntr", "nympho", "orgasm", "orgy", "p0rn", "p2np", "p3t", "paki",
    "panty", "pcp", "penis", "phuq", "pig", "poof", "poon", "porn", "pqp", "prr", "pthc", "pu55i",
    "pu55y", "pubes", "puki", "punany", "pussy", "queaf", "queef", "queer", "quim", "rape",
    "raping", "rapist", "rbq", "rectum", "rimjob", "s2x", "s3x", "sadism", "scat", "semen", "sex",
    "sh7t", "shit", "shota", "six4", "skeet", "slut", "slvt", "smut", "sodomy", "spic", "spooge",
    "spunk", "suck", "t3k", "t41", "t43", "t4e", "t4i", "tits", "tiedup", "titty", "tmd", "tosser",
    "tranny", "tushy", "twat", "twink", "vagina", "vi4", "viiv", "vpn", "vulva", "waf", "wank",
    "whore", "wh0re", "wtf", "x3r", "xdd", "xjp", "yaoi", "yiffy",
];

/// Returns `true` if `code` matches upstream `BLOCK_WORDS_RE` (case-insensitive substring match
/// ignoring Base64 `+` and `/` separators, matching `packages/assets-manager/src/sharing.ts`).
pub fn contains_block_word(code: &str) -> bool {
    let mut stack_buf = [0u8; 68];
    let heap_buf;
    let stripped: &[u8] = if code.len() <= stack_buf.len() {
        let mut len = 0;
        for b in code.bytes() {
            if b != b'+' && b != b'/' {
                stack_buf[len] = b.to_ascii_lowercase();
                len += 1;
            }
        }
        &stack_buf[..len]
    } else {
        heap_buf = code
            .bytes()
            .filter(|&b| b != b'+' && b != b'/')
            .map(|b| b.to_ascii_lowercase())
            .collect::<Vec<u8>>();
        &heap_buf
    };
    BLOCK_WORDS.iter().any(|word| {
        let needle = word.as_bytes();
        stripped.windows(needle.len()).any(|w| w == needle)
    })
}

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

/// Encode 33 official 12-bit share IDs into a 68-char share code, searching `salt in 0..=255`
/// to avoid upstream `BLOCK_WORDS_RE` substrings (`packages/assets-manager/src/sharing.ts`).
pub fn encode_raw_share_ids_clean(ids: &[u16; 33]) -> Result<String, String> {
    for salt in 0u8..=255 {
        let code = encode_raw_share_ids(ids, salt);
        if !contains_block_word(&code) {
            return Ok(code);
        }
    }
    Err("no clean share code salt found in 0..=255".to_string())
}

/// Decode a 68-char Genshin Impact TCG share code into `(characters, cards)` official IDs
/// and verify every entry exists in `reg`.
pub fn decode_share_code(
    reg: &RegistryV2,
    code: &str,
) -> Result<([OfficialId; 3], [OfficialId; 30]), String> {
    let raw_ids = decode_raw_share_ids(code)?;
    let mut characters = [0u32; 3];
    for (dst, &sid) in characters.iter_mut().zip(raw_ids[..3].iter()) {
        let oid =
            share_id_to_official(sid).ok_or_else(|| format!("unknown character share_id {sid}"))?;
        if reg.find_char(oid).is_none() {
            return Err(format!("character official_id {oid} not in registry"));
        }
        *dst = oid;
    }
    let mut cards = [0u32; 30];
    for (dst, &sid) in cards.iter_mut().zip(raw_ids[3..33].iter()) {
        let oid =
            share_id_to_official(sid).ok_or_else(|| format!("unknown card share_id {sid}"))?;
        if reg.find_entity(oid).is_none() {
            return Err(format!("card official_id {oid} not in registry"));
        }
        *dst = oid;
    }
    Ok((characters, cards))
}

fn resolve_raw_share_ids(
    characters: &[OfficialId; 3],
    cards: &[OfficialId; 30],
) -> Result<[u16; 33], String> {
    let mut raw_ids = [0u16; 33];
    for (dst, &oid) in raw_ids[..3].iter_mut().zip(characters.iter()) {
        *dst = official_to_share_id(oid)
            .ok_or_else(|| format!("character official_id {oid} has no share_id"))?;
    }
    for (dst, &oid) in raw_ids[3..33].iter_mut().zip(cards.iter()) {
        *dst = official_to_share_id(oid)
            .ok_or_else(|| format!("card official_id {oid} has no share_id"))?;
    }
    Ok(raw_ids)
}

/// Encode `(characters, cards)` official IDs into an official 68-char Genshin TCG share code
/// using an explicit salt byte (`0..=255`).
pub fn encode_share_code_with_salt(
    characters: &[OfficialId; 3],
    cards: &[OfficialId; 30],
    salt: u8,
) -> Result<String, String> {
    let raw_ids = resolve_raw_share_ids(characters, cards)?;
    Ok(encode_raw_share_ids(&raw_ids, salt))
}

/// Encode `(characters, cards)` official IDs into an official 68-char Genshin TCG share code,
/// searching `salt in 0..255` to avoid upstream `BLOCK_WORDS_RE` substrings.
pub fn encode_share_code(
    characters: &[OfficialId; 3],
    cards: &[OfficialId; 30],
) -> Result<String, String> {
    let raw_ids = resolve_raw_share_ids(characters, cards)?;
    encode_raw_share_ids_clean(&raw_ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck_pool::DeckPool;
    use crate::v2::generated::registry::REGISTRY_V2;

    #[test]
    fn share_code_roundtrips_all_builtin_classic_decks() {
        let pool = DeckPool::builtin_classic();
        for deck in &pool.decks {
            let code = encode_share_code(&deck.characters, &deck.cards)
                .unwrap_or_else(|e| panic!("encode failed for {}: {e}", deck.name));
            assert_eq!(code.len(), 68);
            assert!(
                !contains_block_word(&code),
                "encoded share code for {} must avoid blocked substrings: {code}",
                deck.name
            );
            let (chars, cards) = decode_share_code(&REGISTRY_V2, &code)
                .unwrap_or_else(|e| panic!("decode failed for {}: {e}", deck.name));
            assert_eq!(chars, deck.characters);
            assert_eq!(cards, deck.cards);
        }
    }

    #[test]
    fn block_word_detection_matches_upstream_plus_slash_and_case_rules() {
        assert!(contains_block_word("abcNTRxyz"));
        assert!(contains_block_word("abcnt+rxyz"));
        assert!(contains_block_word("abcn/t/rxyz"));
        assert!(contains_block_word("abcN+/T//Rxyz"));
        assert!(contains_block_word("xxx6+4yyy"));
        assert!(contains_block_word("AAA1/SBBB"));
        assert!(!contains_block_word("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"));
        assert!(!contains_block_word(
            "IhDC80gPJkDC9G4PJmDi9i8PIoDw+cMPDZHgy+UcDrJQHuYhDuJiakUmJKFQCvEQD6AA"
        ));
    }

    #[test]
    fn encode_share_code_skips_salts_producing_block_words() {
        let mut target_code = "AA".repeat(34);
        target_code.replace_range(0..4, "NT+R");
        let raw = decode_raw_share_ids(&target_code).unwrap();
        let at_salt_0 = encode_raw_share_ids(&raw, 0);
        assert!(
            contains_block_word(&at_salt_0),
            "salt=0 code must trigger block-word filter: {at_salt_0}"
        );

        let clean = encode_raw_share_ids_clean(&raw).unwrap();
        assert_ne!(clean, at_salt_0, "clean encoder must advance past salt=0");
        assert!(!contains_block_word(&clean));
        assert_eq!(decode_raw_share_ids(&clean).unwrap(), raw);

        let pool = DeckPool::builtin_classic();
        let d0 = &pool.decks[0];
        let explicit = encode_share_code_with_salt(&d0.characters, &d0.cards, 7).unwrap();
        let buf = base64_decode_51(&explicit).unwrap();
        assert_eq!(buf[50], 7);
        let (chars, cards) = decode_share_code(&REGISTRY_V2, &explicit).unwrap();
        assert_eq!(chars, d0.characters);
        assert_eq!(cards, d0.cards);
    }

    #[test]
    fn decodes_live_v73_community_share_codes() {
        let (chars, cards) = decode_share_code(
            &REGISTRY_V2,
            "IhDC80gPJkDC9G4PJmDi9i8PIoDw+cMPDZHgy+UcDrJQHuYhDuJiakUmJKFQCvEQD6AA",
        )
        .expect("v7.3 Flins/Ineffa/Columbina share code must decode");
        assert_eq!(chars, [1417, 1418, 1217]);
        assert_eq!(cards.len(), 30);
    }

    #[test]
    fn share_code_rejects_malformed_inputs_and_preserves_salts() {
        let pool = DeckPool::builtin_classic();
        assert!(decode_share_code(&REGISTRY_V2, "").is_err());
        assert!(decode_share_code(&REGISTRY_V2, "short").is_err());
        assert!(decode_share_code(&REGISTRY_V2, &"A".repeat(67)).is_err());
        assert!(decode_share_code(&REGISTRY_V2, &"A".repeat(69)).is_err());
        let mut bad_b64 = "A".repeat(67);
        bad_b64.push('!');
        assert!(decode_share_code(&REGISTRY_V2, &bad_b64).is_err());
        assert!(decode_share_code(&REGISTRY_V2, &"A".repeat(68)).is_err());
        assert!(encode_share_code(&[999_999, 1301, 1303], &pool.decks[0].cards).is_err());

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
