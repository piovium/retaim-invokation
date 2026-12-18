// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// External versioned `decks/meta.toml` loader + Synergy-Aware General Deck Generator.
// Enables general-purpose AI training across both latest v7.3.0 tournament/community Meta decks
// and procedurally constructed synergistic decks spanning all 149 zero-diff verified characters.

use std::fs;
use std::path::Path;

use crate::card_def::Registry;
use crate::cards::{CORE_REGISTRY, DeckSpec, META_DECKS};
use crate::rng::MinStdRng;
use crate::share_code::decode_share_code;
use crate::types::{CardKind, DiceType, EquipmentSlot, OfficialId};

/// Built-in copy of the latest v7.3.0 `decks/meta.toml` pool embedded at compile time.
pub const EMBEDDED_META_TOML: &str = include_str!("../../../decks/meta.toml");

/// Playable character IDs verified 100% zero-diff against `@gi-tcg/core` + `@gi-tcg/data` v7.3.0
/// via `retaim-diff micro-skills --scope all --fail-on-diff` (149 / 149 shareable characters -> 540,274 trios).
pub const VERIFIED_CHAR_IDS: &[OfficialId] = &[
    1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116,
    1117, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211, 1213, 1214, 1215, 1216,
    1217, 1301, 1302, 1303, 1304, 1305, 1306, 1307, 1308, 1309, 1310, 1311, 1312, 1313, 1314, 1315,
    1316, 1317, 1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414,
    1415, 1416, 1417, 1418, 1501, 1502, 1503, 1504, 1505, 1506, 1507, 1508, 1509, 1510, 1511, 1512,
    1513, 1514, 1515, 1516, 1517, 1601, 1602, 1603, 1604, 1605, 1606, 1607, 1608, 1609, 1610, 1611,
    1612, 1614, 1701, 1702, 1703, 1704, 1705, 1706, 1707, 1708, 1709, 1710, 1711, 1712, 2101, 2102,
    2103, 2104, 2105, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2301, 2302, 2303, 2304, 2305,
    2306, 2401, 2402, 2403, 2404, 2405, 2406, 2501, 2502, 2503, 2504, 2601, 2602, 2603, 2604, 2605,
    2701, 2702, 2703, 2704, 2705,
];

/// Owned deck specification loaded from `decks/meta.toml` or generated procedurally.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedDeckSpec {
    pub name: String,
    pub characters: [OfficialId; 3],
    pub cards: [OfficialId; 30],
    pub weight: f32,
}

impl From<&DeckSpec> for OwnedDeckSpec {
    fn from(d: &DeckSpec) -> Self {
        Self {
            name: d.name.to_string(),
            characters: d.characters,
            cards: d.cards,
            weight: 1.0,
        }
    }
}

/// Weighted collection of decks used for training, evaluation, and differential auditing.
#[derive(Clone, Debug)]
pub struct DeckPool {
    pub source: String,
    pub decks: Vec<OwnedDeckSpec>,
    cum_weights: Vec<f32>,
    total_weight: f32,
}

impl DeckPool {
    pub fn from_owned(
        source: impl Into<String>,
        decks: Vec<OwnedDeckSpec>,
    ) -> Result<Self, String> {
        if decks.is_empty() {
            return Err("deck pool cannot be empty".to_string());
        }
        let mut cum = Vec::with_capacity(decks.len());
        let mut acc = 0.0f32;
        for d in &decks {
            let w = if d.weight.is_finite() {
                d.weight.max(0.01)
            } else {
                1.0
            };
            acc += w;
            cum.push(acc);
        }
        Ok(Self {
            source: source.into(),
            decks,
            cum_weights: cum,
            total_weight: acc,
        })
    }

    /// Classic 8-archetype zero-diff Meta pool from `cards::META_DECKS`.
    pub fn classic_meta() -> Self {
        let decks = META_DECKS.iter().map(OwnedDeckSpec::from).collect();
        Self::from_owned("builtin:classic-meta", decks).expect("classic meta is non-empty")
    }

    /// Latest GI v7.3.0 tournament/community Meta pool embedded from `decks/meta.toml`.
    pub fn builtin_v73() -> Self {
        Self::from_toml_str(CORE_REGISTRY, "builtin:decks/meta.toml", EMBEDDED_META_TOML)
            .expect("embedded decks/meta.toml must be valid")
    }

    /// Load a `decks/meta.toml` file from disk and decode/validate every `share_code`.
    pub fn from_file(reg: &Registry, path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read deck file {}: {e}", path.display()))?;
        Self::from_toml_str(reg, path.display().to_string(), &content)
    }

    /// Lightweight zero-dep parser for `[[deck]]` blocks containing `name`, `share_code`, `weight`.
    pub fn from_toml_str(
        reg: &Registry,
        source: impl Into<String>,
        toml_str: &str,
    ) -> Result<Self, String> {
        let mut decks = Vec::new();
        let mut cur_name: Option<String> = None;
        let mut cur_code: Option<String> = None;
        let mut cur_weight: f32 = 1.0;
        let mut in_deck = false;

        let flush = |decks: &mut Vec<OwnedDeckSpec>,
                     name: &mut Option<String>,
                     code: &mut Option<String>,
                     weight: &mut f32|
         -> Result<(), String> {
            if let Some(sc) = code.take() {
                let deck_name = name
                    .take()
                    .unwrap_or_else(|| format!("Deck-{}", decks.len() + 1));
                let (characters, cards) = decode_share_code(reg, &sc)
                    .map_err(|e| format!("deck `{deck_name}` invalid share_code: {e}"))?;
                decks.push(OwnedDeckSpec {
                    name: deck_name,
                    characters,
                    cards,
                    weight: *weight,
                });
            }
            *name = None;
            *weight = 1.0;
            Ok(())
        };

        for raw_line in toml_str.lines() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "[[deck]]" {
                if in_deck {
                    flush(&mut decks, &mut cur_name, &mut cur_code, &mut cur_weight)?;
                }
                in_deck = true;
                continue;
            }
            if !in_deck {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = v.trim();
                match key {
                    "name" => cur_name = Some(val.trim_matches('"').to_string()),
                    "share_code" => cur_code = Some(val.trim_matches('"').to_string()),
                    "weight" => {
                        if let Ok(w) = val.parse::<f32>() {
                            cur_weight = w;
                        }
                    }
                    _ => {}
                }
            }
        }
        if in_deck {
            flush(&mut decks, &mut cur_name, &mut cur_code, &mut cur_weight)?;
        }
        Self::from_owned(source, decks)
    }

    pub fn len(&self) -> usize {
        self.decks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.decks.is_empty()
    }

    /// Weighted random sample from the pool.
    #[inline]
    pub fn sample(&self, rng: &mut MinStdRng) -> &OwnedDeckSpec {
        let u = (rng.next_u32() as f32 / 2_147_483_647.0) * self.total_weight;
        let idx = self
            .cum_weights
            .partition_point(|&w| w < u)
            .min(self.decks.len() - 1);
        &self.decks[idx]
    }
}

/// Proven zero-diff staple cards used to fill procedural decks cleanly (2x each when selected).
const STAPLE_POOL: &[OfficialId] = &[
    332001, // The Bestest Travel Companion!
    332002, // Changing Shifts
    332004, // Strategize
    332006, // Leave It to Me!
    332008, // Starsigns
    332009, // Calx's Arts
    322001, // Paimon
    322002, // Katheryne
    322007, // Timmie
    322008, // Liben
    321001, // Liyue Harbor Wharf
    321004, // Dawn Winery
    321006, // Favonius Cathedral
    333002, // Adeptus' Temptation
    333003, // Lotus Flower Crisp
    333004, // Northern Smoked Chicken
    333006, // Mondstadt Hash Brown
    312004, // Gambler's Earrings
];

/// Strip `# ...` comments outside quoted strings so names like `"Top #1 Deck"` parse intact.
fn strip_toml_comment(line: &str) -> &str {
    let mut in_quote = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quote = !in_quote;
        } else if ch == '#' && !in_quote {
            return &line[..i];
        }
    }
    line
}

/// Official Elemental Resonance cards `(dice_card_id, effect_card_id)` per element.
fn elemental_resonance_cards(elem: DiceType) -> Option<(OfficialId, OfficialId)> {
    match elem {
        DiceType::Cryo => Some((331101, 331102)),
        DiceType::Hydro => Some((331201, 331202)),
        DiceType::Pyro => Some((331301, 331302)),
        DiceType::Electro => Some((331401, 331402)),
        DiceType::Anemo => Some((331501, 331502)),
        DiceType::Geo => Some((331601, 331602)),
        DiceType::Dendro => Some((331701, 331702)),
        _ => None,
    }
}

/// Matching elemental artifact cards per element.
fn elemental_artifact_card(elem: DiceType) -> Option<OfficialId> {
    match elem {
        DiceType::Cryo => Some(312102),    // Blizzard Strayer
        DiceType::Hydro => Some(312202),   // Heart of Depth
        DiceType::Pyro => Some(312302),    // Crimson Witch of Flames
        DiceType::Electro => Some(312402), // Thundering Fury
        DiceType::Anemo => Some(312502),   // Viridescent Venerer
        DiceType::Geo => Some(312602),     // Archaic Petra
        DiceType::Dendro => Some(312702),  // Deepwood Memories
        _ => None,
    }
}

/// Generate a synergistic, rules-legal 3-character + 30-card deck from `char_whitelist`.
/// - 50% of decks force at least 2 same-element characters (unlocking Elemental Resonance cards);
///   the other 50% pick 3 distinct elements for multi-element reaction lines.
/// - Automatically equips matching Character Talents, matching Weapons, Elemental Artifacts,
///   Elemental Resonance cards (when 2+ share an element), and balanced competitive staples.
pub fn generate_synergy_deck(
    reg: &Registry,
    char_whitelist: &[OfficialId],
    rng: &mut MinStdRng,
) -> OwnedDeckSpec {
    let pool = if char_whitelist.len() >= 3 {
        char_whitelist
    } else {
        VERIFIED_CHAR_IDS
    };

    // 1. Sample 3 distinct characters with synergy bias
    let want_resonance = (rng.next_u32() & 1) == 0;
    let c0 = pool[rng.next_bound(pool.len())];
    let e0 = reg
        .find_character_idx(c0)
        .map(|i| reg.characters[i as usize].element)
        .unwrap_or(DiceType::Pyro);

    let mut c1 = c0;
    for _ in 0..64 {
        let cand = pool[rng.next_bound(pool.len())];
        if cand == c0 {
            continue;
        }
        let ec = reg
            .find_character_idx(cand)
            .map(|i| reg.characters[i as usize].element)
            .unwrap_or(DiceType::Pyro);
        if (want_resonance && ec == e0) || (!want_resonance && ec != e0) {
            c1 = cand;
            break;
        }
    }
    if c1 == c0 {
        c1 = pool.iter().copied().find(|&id| id != c0).unwrap_or(1101);
    }

    let mut c2 = c0;
    for _ in 0..64 {
        let cand = pool[rng.next_bound(pool.len())];
        if cand == c0 || cand == c1 {
            continue;
        }
        let ec = reg
            .find_character_idx(cand)
            .map(|i| reg.characters[i as usize].element)
            .unwrap_or(DiceType::Pyro);
        if ec != e0 {
            c2 = cand;
            break;
        }
    }
    if c2 == c0 || c2 == c1 {
        c2 = pool
            .iter()
            .copied()
            .find(|&id| id != c0 && id != c1)
            .unwrap_or(1201);
    }
    let characters = [c0, c1, c2];

    // 2. Build 30-card legal deck (max 2 copies of each card)
    let mut cards: Vec<OfficialId> = Vec::with_capacity(30);
    let push_pair = |cards: &mut Vec<OfficialId>, cid: OfficialId, count: usize| {
        if reg.find_card_idx(cid).is_none() {
            return;
        }
        let existing = cards.iter().filter(|&&x| x == cid).count();
        let can_add = (2usize.saturating_sub(existing))
            .min(count)
            .min(30usize.saturating_sub(cards.len()));
        for _ in 0..can_add {
            cards.push(cid);
        }
    };

    // (a) Elemental Resonance if >=2 characters share an element
    let elems: [DiceType; 3] = characters.map(|id| {
        reg.find_character_idx(id)
            .map(|i| reg.characters[i as usize].element)
            .unwrap_or(DiceType::Pyro)
    });
    let res_elem = if elems[0] == elems[1] || elems[0] == elems[2] {
        Some(elems[0])
    } else if elems[1] == elems[2] {
        Some(elems[1])
    } else {
        None
    };
    if let Some(re) = res_elem
        && let Some((woven, effect)) = elemental_resonance_cards(re)
    {
        push_pair(&mut cards, woven, 2);
        push_pair(&mut cards, effect, 2);
    }

    // (b) 1-2 Character Talents belonging to our 3 characters
    for &cid in &characters {
        if cards.len() >= 10 {
            break;
        }
        if let Some(talent) = reg
            .cards
            .iter()
            .find(|cd| cd.equipment_slot == EquipmentSlot::Talent && cd.talent_char_id == cid)
        {
            push_pair(&mut cards, talent.official_id, 2);
        }
    }

    // (c) Matching Weapons for our characters' weapon tags (up to 4 cards)
    const PLAYABLE_WEAPON_MASK: u32 = crate::types::char_tag::SWORD
        | crate::types::char_tag::CLAYMORE
        | crate::types::char_tag::POLE
        | crate::types::char_tag::BOW
        | crate::types::char_tag::CATALYST;
    let mut weapon_mask = 0u32;
    for &cid in &characters {
        if let Some(idx) = reg.find_character_idx(cid) {
            weapon_mask |= reg.characters[idx as usize].tags & PLAYABLE_WEAPON_MASK;
        }
    }
    if weapon_mask != 0 {
        let matching_weapons: Vec<OfficialId> = reg
            .cards
            .iter()
            .filter(|cd| {
                cd.kind == CardKind::Equipment
                    && cd.equipment_slot == EquipmentSlot::Weapon
                    && (cd.weapon_tag & weapon_mask) != 0
            })
            .map(|cd| cd.official_id)
            .collect();
        if !matching_weapons.is_empty() {
            let w1 = matching_weapons[rng.next_bound(matching_weapons.len())];
            push_pair(&mut cards, w1, 2);
            if matching_weapons.len() > 1 {
                let w2 = matching_weapons[rng.next_bound(matching_weapons.len())];
                push_pair(&mut cards, w2, 2);
            }
        }
    }

    // (d) Matching elemental artifact for lead character
    if let Some(art) = elemental_artifact_card(elems[0]) {
        push_pair(&mut cards, art, 2);
    }

    // (e) Fill remaining slots with shuffled proven competitive staples (pairs of 2)
    let mut staple_order: Vec<OfficialId> = STAPLE_POOL.to_vec();
    rng.shuffle(&mut staple_order);
    for sid in staple_order {
        if cards.len() >= 30 {
            break;
        }
        push_pair(&mut cards, sid, 2);
    }

    // Fallback safety if somehow < 30: add legal non-duplicate general cards from registry
    if cards.len() < 30 {
        for cd in reg.cards {
            if cards.len() >= 30 {
                break;
            }
            if !cd.is_token && !cd.is_legend && cd.talent_char_id == 0 {
                push_pair(&mut cards, cd.official_id, 2);
            }
        }
    }

    let mut card_arr = [0u32; 30];
    card_arr.copy_from_slice(&cards[..30]);
    OwnedDeckSpec {
        name: format!("Synergy-{}-{}-{}", c0, c1, c2),
        characters,
        cards: card_arr,
        weight: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_v73_meta_toml_loads_and_decodes_cleanly() {
        let pool = DeckPool::builtin_v73();
        assert!(
            pool.len() >= 16,
            "expected >= 16 v7.3 meta decks, got {}",
            pool.len()
        );
        for d in &pool.decks {
            assert_ne!(d.characters[0], d.characters[1]);
            assert_ne!(d.characters[1], d.characters[2]);
            assert_ne!(d.characters[0], d.characters[2]);
            for &cid in &d.characters {
                assert!(CORE_REGISTRY.find_character_idx(cid).is_some());
            }
            for &aid in &d.cards {
                assert!(CORE_REGISTRY.find_card_idx(aid).is_some());
            }
        }
    }

    #[test]
    fn synergy_deck_generator_builds_legal_diverse_decks() {
        let mut rng = MinStdRng::new(2026);
        for _ in 0..64 {
            let deck = generate_synergy_deck(CORE_REGISTRY, VERIFIED_CHAR_IDS, &mut rng);
            assert_ne!(deck.characters[0], deck.characters[1]);
            assert_ne!(deck.characters[1], deck.characters[2]);
            assert_ne!(deck.characters[0], deck.characters[2]);
            // Verify every card is valid and appears at most twice
            let mut counts = std::collections::HashMap::<OfficialId, usize>::new();
            for &cid in &deck.cards {
                assert!(CORE_REGISTRY.find_card_idx(cid).is_some());
                *counts.entry(cid).or_default() += 1;
            }
            for (&cid, &cnt) in &counts {
                assert!(cnt <= 2, "card {cid} exceeded 2 copies ({cnt})");
            }
        }
    }

    #[test]
    fn deck_pool_handles_empty_malformed_and_non_finite_weights() {
        assert!(DeckPool::from_owned("empty", vec![]).is_err());
        assert!(DeckPool::from_toml_str(CORE_REGISTRY, "empty", "# comments only\n").is_err());
        assert!(
            DeckPool::from_toml_str(
                CORE_REGISTRY,
                "bad",
                "[[deck]]\nname = \"Bad\"\nshare_code = \"not_a_code\"\n"
            )
            .is_err()
        );

        let d0 = OwnedDeckSpec {
            weight: f32::NAN,
            ..OwnedDeckSpec::from(&META_DECKS[0])
        };
        let d1 = OwnedDeckSpec {
            weight: -10.0,
            ..OwnedDeckSpec::from(&META_DECKS[1])
        };
        let d2 = OwnedDeckSpec {
            weight: f32::INFINITY,
            ..OwnedDeckSpec::from(&META_DECKS[2])
        };
        let pool = DeckPool::from_owned("sanitized", vec![d0, d1, d2]).unwrap();
        assert!(!pool.is_empty());
        assert!(pool.total_weight.is_finite() && pool.total_weight > 0.0);
        let mut rng = MinStdRng::new(7);
        for _ in 0..20 {
            let sampled = pool.sample(&mut rng);
            assert_eq!(sampled.cards.len(), 30);
        }
    }
}
