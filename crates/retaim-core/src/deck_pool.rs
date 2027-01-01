// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Upstream-exact deck validator, versioned `decks/*.toml` pool loader (`meta.toml` / `classic.toml`),
// full-catalog Synergy-Aware Deck Generator, and legal Deck Mutator over `v2::RegistryV2`.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use crate::generated_share_ids::official_to_share_id;
use crate::rng::MinStdRng;
use crate::share_code::decode_share_code;
use crate::types::{DiceType, OfficialId};
use crate::v2::defs::{EntityDefV2, RegistryV2, ent_flag};
use crate::v2::generated::registry::REGISTRY_V2;
use crate::v2::types::{DiceKind, EntityKind, INVALID_SKILL, tag_bit};

/// Built-in copy of the latest v7.3.0 `decks/meta.toml` pool embedded at compile time.
pub const EMBEDDED_META_TOML: &str = include_str!("../../../decks/meta.toml");

/// Built-in copy of the classic 8-archetype `decks/classic.toml` pool embedded at compile time.
pub const EMBEDDED_CLASSIC_TOML: &str = include_str!("../../../decks/classic.toml");

/// All 149 shareable playable character IDs in GI v7.3.0 (verified against `@gi-tcg/core` + `@gi-tcg/data`).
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

/// All nation/faction tags that have dedicated resonance cards.
const RESONANCE_FACTION_TAGS: &[u128] = &[
    tag_bit::MONDSTADT,
    tag_bit::LIYUE,
    tag_bit::INAZUMA,
    tag_bit::SUMERU,
    tag_bit::FONTAINE,
    tag_bit::NATLAN,
    tag_bit::NODKRAI,
    tag_bit::MONSTER,
    tag_bit::FATUI,
];

/// Upstream-exact deck validation error, matching `packages/server/src/utils.ts:69-159`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeckError {
    InvalidCharacterCount(usize),
    InvalidCardCount(usize),
    DuplicateCharacter(OfficialId),
    UnknownCharacter(OfficialId),
    UnobtainableCharacter(OfficialId),
    UnknownCard(OfficialId),
    UnobtainableCard(OfficialId),
    TokenCard(OfficialId),
    CopyLimitExceeded {
        card_id: OfficialId,
        count: usize,
        max: usize,
    },
    MissingTalentCharacter {
        card_id: OfficialId,
        required_char_id: OfficialId,
    },
    MissingElementalResonance {
        card_id: OfficialId,
        required_element: DiceType,
    },
    MissingTagResonance {
        card_id: OfficialId,
        required_tag_name: &'static str,
    },
    /// Strict global deck-legality limit: at most 1 Arcane Legend total across the 30-card deck.
    TooManyLegends(usize),
    /// Strict global deck-legality limit: at most 1 Elemental Blessing total across the 30-card deck.
    TooManyBlessings(usize),
}

impl fmt::Display for DeckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCharacterCount(n) => {
                write!(f, "deck must contain exactly 3 characters, got {n}")
            }
            Self::InvalidCardCount(n) => {
                write!(f, "deck must contain exactly 30 cards, got {n}")
            }
            Self::DuplicateCharacter(id) => {
                write!(f, "deck contains duplicate character {id}")
            }
            Self::UnknownCharacter(id) => write!(f, "character {id} not found in registry"),
            Self::UnobtainableCharacter(id) => write!(f, "character {id} is not obtainable"),
            Self::UnknownCard(id) => write!(f, "card {id} not found in registry"),
            Self::UnobtainableCard(id) => write!(f, "card {id} is not obtainable"),
            Self::TokenCard(id) => write!(f, "card {id} is a generated token card"),
            Self::CopyLimitExceeded {
                card_id,
                count,
                max,
            } => write!(
                f,
                "card {card_id} has {count} copies, exceeding limit of {max}"
            ),
            Self::MissingTalentCharacter {
                card_id,
                required_char_id,
            } => write!(
                f,
                "talent card {card_id} requires character {required_char_id} on the team"
            ),
            Self::MissingElementalResonance {
                card_id,
                required_element,
            } => write!(
                f,
                "elemental resonance card {card_id} requires >= 2 {required_element:?} characters"
            ),
            Self::MissingTagResonance {
                card_id,
                required_tag_name,
            } => write!(
                f,
                "resonance card {card_id} requires >= 2 {required_tag_name} characters"
            ),
            Self::TooManyLegends(n) => {
                write!(f, "deck contains {n} Arcane Legend cards, max allowed is 1")
            }
            Self::TooManyBlessings(n) => {
                write!(
                    f,
                    "deck contains {n} Elemental Blessing cards, max allowed is 1"
                )
            }
        }
    }
}

impl std::error::Error for DeckError {}

/// Trait unifying deck specifications for `verify_deck`.
pub trait DeckLike {
    fn characters(&self) -> &[OfficialId];
    fn cards(&self) -> &[OfficialId];
}

/// Owned deck specification loaded from `decks/*.toml` or generated procedurally.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedDeckSpec {
    pub name: String,
    pub characters: [OfficialId; 3],
    pub cards: [OfficialId; 30],
    pub weight: f32,
    pub tags: Vec<String>,
}

impl DeckLike for OwnedDeckSpec {
    fn characters(&self) -> &[OfficialId] {
        &self.characters
    }

    fn cards(&self) -> &[OfficialId] {
        &self.cards
    }
}

/// Required character official ID for an obtainable talent card (`21xxxx` / `22xxxx`).
#[inline]
pub const fn talent_required_char_id(ed: &EntityDefV2) -> Option<OfficialId> {
    if (ed.tags & tag_bit::TALENT) != 0 && ed.official_id >= 210_000 && ed.official_id < 300_000 {
        Some((ed.official_id - 200_000) / 10)
    } else {
        None
    }
}

/// Returns the required element if `card_id` is an Elemental Resonance card (`3311xx..3317xx`),
/// matching `relatedCharacterTags` in upstream `assets-manager/src/data/EN/entities.json`.
#[inline]
pub const fn card_required_element(card_id: OfficialId) -> Option<DiceType> {
    match card_id {
        331101 | 331102 => Some(DiceType::Cryo),
        331201 | 331202 => Some(DiceType::Hydro),
        331301 | 331302 => Some(DiceType::Pyro),
        331401 | 331402 => Some(DiceType::Electro),
        331501 | 331502 => Some(DiceType::Anemo),
        331601 | 331602 => Some(DiceType::Geo),
        331701 | 331702 => Some(DiceType::Dendro),
        _ => None,
    }
}

/// Returns the required `(tag_bit, display_name)` if `card_id` is a Nation or Faction
/// resonance card requiring >= 2 matching characters on the team, matching upstream
/// `relatedCharacterTags` in `packages/assets-manager/src/data/EN/entities.json`.
#[inline]
pub const fn card_required_char_tag(card_id: OfficialId) -> Option<(u128, &'static str)> {
    match card_id {
        331801 => Some((tag_bit::MONDSTADT, "Mondstadt")),
        331802 => Some((tag_bit::LIYUE, "Liyue")),
        331803 => Some((tag_bit::INAZUMA, "Inazuma")),
        331804 => Some((tag_bit::SUMERU, "Sumeru")),
        331805 => Some((tag_bit::FONTAINE, "Fontaine")),
        331806 => Some((tag_bit::NATLAN, "Natlan")),
        331721 | 331807 => Some((tag_bit::NODKRAI, "Nod-Krai")),
        332015 | 332063 => Some((tag_bit::MONSTER, "Monster")),
        332016 => Some((tag_bit::FATUI, "Fatui")),
        _ => None,
    }
}

/// Maximum allowed copies of `ed` in a single deck (`1` for Arcane Legends and Elemental Blessings,
/// `2` for all other obtainable cards), matching upstream `SINGLETON_REQUIRED_TAGS`.
#[inline]
pub const fn card_max_copies(ed: &EntityDefV2) -> usize {
    if (ed.tags & (tag_bit::LEGEND | tag_bit::BLESSING)) != 0 {
        1
    } else {
        2
    }
}

/// Returns `true` if `ed` is an obtainable deck-legal action card (not a generated token/status/summon).
/// Upstream `packages/assets-manager/src/sharing.ts` assigns a `shareId` strictly to obtainable
/// deck cards (including Talents, Arcane Legends, and Elemental Blessings, which are marked
/// `undiscoverable` in runtime data so random discover effects skip them).
#[inline]
pub const fn is_obtainable_action_card(ed: &EntityDefV2) -> bool {
    (ed.flags & ent_flag::DECK_LEGAL) != 0
}

#[inline]
fn entity_base_dice_cost(reg: &RegistryV2, ed: &EntityDefV2) -> u8 {
    if ed.play_skill != INVALID_SKILL
        && let Some(ic) = reg.skills[ed.play_skill as usize].init_cfg
    {
        return ic.required_cost.dice_total();
    }
    0
}

#[inline]
fn dice_kind_to_type(dk: DiceKind) -> DiceType {
    DiceType::from_u8(dk as u8)
}

/// Validate raw `(characters, cards)` slices against upstream `verifyDeck` rules
/// (`vendor/genius-invokation/packages/server/src/utils.ts:69-159`).
pub fn verify_deck_parts(
    reg: &RegistryV2,
    characters: &[OfficialId],
    cards: &[OfficialId],
) -> Result<(), DeckError> {
    if characters.len() != 3 {
        return Err(DeckError::InvalidCharacterCount(characters.len()));
    }
    if cards.len() != 30 {
        return Err(DeckError::InvalidCardCount(cards.len()));
    }

    let mut team_elems = [DiceType::Unspecified; 3];
    let mut team_tags = [0u128; 3];
    for (slot, &cid) in characters.iter().enumerate() {
        if characters[..slot].contains(&cid) {
            return Err(DeckError::DuplicateCharacter(cid));
        }
        let Some(idx) = reg.find_char(cid) else {
            return Err(DeckError::UnknownCharacter(cid));
        };
        if official_to_share_id(cid).is_none() {
            return Err(DeckError::UnobtainableCharacter(cid));
        }
        let ch = &reg.characters[idx as usize];
        team_elems[slot] = dice_kind_to_type(tag_bit::element_from_tags(ch.tags));
        team_tags[slot] = ch.tags;
    }

    let mut counts: HashMap<OfficialId, usize> = HashMap::with_capacity(30);
    for &card_id in cards {
        let Some(idx) = reg.find_entity(card_id) else {
            return Err(DeckError::UnknownCard(card_id));
        };
        let ed = &reg.entities[idx as usize];
        let is_card_kind = matches!(
            ed.kind,
            EntityKind::EventCard | EntityKind::Support | EntityKind::Equipment
        );
        if official_to_share_id(card_id).is_none() || !is_card_kind {
            return if (ed.flags & ent_flag::OBTAINABLE) == 0 {
                Err(DeckError::TokenCard(card_id))
            } else {
                Err(DeckError::UnobtainableCard(card_id))
            };
        }
        if !is_obtainable_action_card(ed) {
            return Err(DeckError::TokenCard(card_id));
        }

        let max = card_max_copies(ed);
        let entry = counts.entry(card_id).or_insert(0);
        *entry += 1;
        if *entry > max {
            return Err(DeckError::CopyLimitExceeded {
                card_id,
                count: *entry,
                max,
            });
        }

        if *entry == 1 {
            if let Some(req_char) = talent_required_char_id(ed)
                && !characters.contains(&req_char)
            {
                return Err(DeckError::MissingTalentCharacter {
                    card_id,
                    required_char_id: req_char,
                });
            }
            if let Some(req_elem) = card_required_element(card_id)
                && team_elems.iter().filter(|&&e| e == req_elem).count() < 2
            {
                return Err(DeckError::MissingElementalResonance {
                    card_id,
                    required_element: req_elem,
                });
            }
            if let Some((tbit, tag_name)) = card_required_char_tag(card_id)
                && team_tags.iter().filter(|&&t| (t & tbit) != 0).count() < 2
            {
                return Err(DeckError::MissingTagResonance {
                    card_id,
                    required_tag_name: tag_name,
                });
            }
        }
    }

    Ok(())
}

/// Validate a deck (`&OwnedDeckSpec`) against upstream rules
/// (`vendor/genius-invokation/packages/server/src/utils.ts:69-159`).
pub fn verify_deck<D: DeckLike>(reg: &RegistryV2, deck: &D) -> Result<(), DeckError> {
    verify_deck_parts(reg, deck.characters(), deck.cards())
}

/// Tournament-strict deck validator enforcing upstream `verify_deck_parts` rules PLUS global
/// singleton caps (`total_legends <= 1` and `total_blessings <= 1`). Note that the upstream live
/// server (`packages/server/src/utils.ts:110-126`) enforces only per-card singleton caps via
/// [`verify_deck_parts`], so live-meta ingestion should use [`verify_deck_parts`].
pub fn verify_deck_strict(
    reg: &RegistryV2,
    characters: &[OfficialId],
    cards: &[OfficialId],
) -> Result<(), DeckError> {
    verify_deck_parts(reg, characters, cards)?;
    let mut total_legends = 0usize;
    let mut total_blessings = 0usize;
    for &card_id in cards {
        if let Some(idx) = reg.find_entity(card_id) {
            let tags = reg.entities[idx as usize].tags;
            if (tags & tag_bit::LEGEND) != 0 {
                total_legends += 1;
            }
            if (tags & tag_bit::BLESSING) != 0 {
                total_blessings += 1;
            }
        }
    }
    if total_legends > 1 {
        return Err(DeckError::TooManyLegends(total_legends));
    }
    if total_blessings > 1 {
        return Err(DeckError::TooManyBlessings(total_blessings));
    }
    Ok(())
}

/// Controls how raw deck weights are transformed when building `DeckPool` sampling CDFs.
///
/// Default values (`deck_temp_alpha = 1.0`, `min_char_card_floor = false`,
/// `cross_slice_sharp_prob = 0.0`) preserve exact legacy sampling bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeckSamplingConfig {
    /// Temper raw weights via `w.max(0.01).powf(deck_temp_alpha)`.
    /// `1.0` preserves exact legacy weights; `< 1.0` (e.g. `0.5`) raises ESS on skewed pools.
    pub deck_temp_alpha: f32,
    /// When `true`, boosts sampling weights of decks containing under-represented playable
    /// characters or `DECK_LEGAL` action cards (discovered dynamically from `REGISTRY_V2`,
    /// zero hardcoded IDs) so every char/card present in the pool gets a minimum exposure floor.
    pub min_char_card_floor: bool,
    /// Under `v9_curriculum`, probability that Slice 1/2 pairs against a sharp Slice-0 deck
    /// instead of intra-slice pairing.
    pub cross_slice_sharp_prob: f32,
}

impl Default for DeckSamplingConfig {
    fn default() -> Self {
        Self {
            deck_temp_alpha: 1.0,
            min_char_card_floor: false,
            cross_slice_sharp_prob: 0.0,
        }
    }
}

/// Transform raw deck weights according to `cfg` using `reg` to identify playable characters and
/// `DECK_LEGAL` action cards (zero hardcoded IDs).
///
/// When `deck_temp_alpha == 1.0` and `min_char_card_floor == false`, each weight is strictly
/// `w.max(0.01)` (or `1.0` if non-finite), matching legacy `DeckPool::from_owned` bit-for-bit.
pub fn compute_effective_deck_weights_with_reg(
    reg: &RegistryV2,
    decks: &[OwnedDeckSpec],
    cfg: DeckSamplingConfig,
) -> Vec<f32> {
    let alpha = if cfg.deck_temp_alpha.is_finite() {
        cfg.deck_temp_alpha.max(0.0)
    } else {
        1.0
    };
    let use_pow = alpha != 1.0;
    let mut weights: Vec<f32> = decks
        .iter()
        .map(|d| {
            let raw = if d.weight.is_finite() {
                d.weight.max(0.01)
            } else {
                1.0
            };
            if use_pow { raw.powf(alpha) } else { raw }
        })
        .collect();

    if !cfg.min_char_card_floor || decks.is_empty() {
        return weights;
    }

    let total_w: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    if !total_w.is_finite() || total_w <= 0.0 {
        return weights;
    }

    // Track total probability mass and deck frequency for every playable char & DECK_LEGAL card
    // present in the pool (discovered purely from `reg` with zero hardcoded IDs).
    let mut char_mass: HashMap<OfficialId, (f64, usize)> = HashMap::new();
    let mut card_mass: HashMap<OfficialId, (f64, usize)> = HashMap::new();
    let mut seen_cards: Vec<OfficialId> = Vec::with_capacity(30);

    for (deck, &w) in decks.iter().zip(weights.iter()) {
        let p = f64::from(w) / total_w;
        for &cid in &deck.characters {
            if reg.find_char(cid).is_some() {
                let entry = char_mass.entry(cid).or_insert((0.0, 0));
                entry.0 += p;
                entry.1 += 1;
            }
        }
        seen_cards.clear();
        for &card_id in &deck.cards {
            if seen_cards.contains(&card_id) {
                continue;
            }
            if let Some(idx) = reg.find_entity(card_id)
                && is_obtainable_action_card(&reg.entities[idx as usize])
            {
                seen_cards.push(card_id);
                let entry = card_mass.entry(card_id).or_insert((0.0, 0));
                entry.0 += p;
                entry.1 += 1;
            }
        }
    }

    let char_floor = if !char_mass.is_empty() {
        let sum_c: f64 = char_mass.values().map(|&(m, _)| m).sum();
        0.25 * (sum_c / char_mass.len() as f64)
    } else {
        0.0
    };
    let card_floor = if !card_mass.is_empty() {
        let sum_k: f64 = card_mass.values().map(|&(m, _)| m).sum();
        0.15 * (sum_k / card_mass.len() as f64)
    } else {
        0.0
    };

    for (deck, w) in decks.iter().zip(weights.iter_mut()) {
        let mut max_boost = 0.0f64;
        for &cid in &deck.characters {
            if let Some(&(mass, count)) = char_mass.get(&cid)
                && count > 0
                && mass < char_floor
            {
                let b = (char_floor - mass) * total_w / (count as f64);
                if b > max_boost {
                    max_boost = b;
                }
            }
        }
        seen_cards.clear();
        for &card_id in &deck.cards {
            if seen_cards.contains(&card_id) {
                continue;
            }
            seen_cards.push(card_id);
            if let Some(&(mass, count)) = card_mass.get(&card_id)
                && count > 0
                && mass < card_floor
            {
                let b = (card_floor - mass) * total_w / (count as f64);
                if b > max_boost {
                    max_boost = b;
                }
            }
        }
        if max_boost.is_finite() && max_boost > 0.0 {
            let next = (f64::from(*w) + max_boost).min(f64::from(f32::MAX / 4.0));
            *w = next as f32;
        }
    }

    weights
}

/// Transform raw deck weights according to `cfg` using the embedded `REGISTRY_V2`.
#[inline]
pub fn compute_effective_deck_weights(
    decks: &[OwnedDeckSpec],
    cfg: DeckSamplingConfig,
) -> Vec<f32> {
    compute_effective_deck_weights_with_reg(&REGISTRY_V2, decks, cfg)
}

/// Compute Kish's Effective Sample Size `(sum w)^2 / sum(w^2)` over a slice of weights.
#[inline]
pub fn effective_sample_size_of(weights: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &w in weights {
        if w.is_finite() && w > 0.0 {
            let wf = f64::from(w);
            sum += wf;
            sum_sq += wf * wf;
        }
    }
    if sum_sq <= 0.0 {
        0.0
    } else {
        ((sum * sum) / sum_sq) as f32
    }
}

/// Weighted collection of decks used for training, evaluation, and differential auditing.
#[derive(Clone, Debug)]
pub struct DeckPool {
    pub source: String,
    pub decks: Vec<OwnedDeckSpec>,
    cum_weights: Vec<f32>,
    total_weight: f32,
    sampling_config: DeckSamplingConfig,
}

impl DeckPool {
    pub fn from_owned(
        source: impl Into<String>,
        decks: Vec<OwnedDeckSpec>,
    ) -> Result<Self, String> {
        if decks.is_empty() {
            return Err("deck pool cannot be empty".to_string());
        }
        let cfg = DeckSamplingConfig::default();
        let eff = compute_effective_deck_weights(&decks, cfg);
        let mut cum = Vec::with_capacity(eff.len());
        let mut acc = 0.0f32;
        for w in eff {
            acc += w;
            cum.push(acc);
        }
        Ok(Self {
            source: source.into(),
            decks,
            cum_weights: cum,
            total_weight: acc,
            sampling_config: cfg,
        })
    }

    /// Return the currently active [`DeckSamplingConfig`].
    #[inline]
    pub fn sampling_config(&self) -> DeckSamplingConfig {
        self.sampling_config
    }

    /// Recompute sampling CDF weights from raw `self.decks` weights using `cfg`.
    /// Never mutates raw `OwnedDeckSpec::weight` values, so reverting to default is exact.
    pub fn set_sampling_config(&mut self, cfg: DeckSamplingConfig) {
        let eff = compute_effective_deck_weights(&self.decks, cfg);
        self.cum_weights.clear();
        self.cum_weights.reserve(eff.len());
        let mut acc = 0.0f32;
        for w in eff {
            acc += w;
            self.cum_weights.push(acc);
        }
        self.total_weight = acc;
        self.sampling_config = cfg;
    }

    /// Builder-style variant of [`Self::set_sampling_config`].
    pub fn with_sampling_config(mut self, cfg: DeckSamplingConfig) -> Self {
        self.set_sampling_config(cfg);
        self
    }

    /// Active per-deck effective sampling weights (derived from raw weights + `sampling_config`).
    pub fn effective_weights(&self) -> Vec<f32> {
        compute_effective_deck_weights(&self.decks, self.sampling_config)
    }

    /// Kish's Effective Sample Size `(sum w)^2 / sum(w^2)` under the active `sampling_config`.
    pub fn effective_sample_size(&self) -> f32 {
        let eff = self.effective_weights();
        effective_sample_size_of(&eff)
    }

    /// Classic 8-archetype Meta pool embedded from `decks/classic.toml`.
    pub fn classic_meta() -> Self {
        Self::builtin_classic()
    }

    /// Latest tournament/community Meta pool embedded from `decks/meta.toml`.
    pub fn builtin_meta() -> Self {
        Self::from_toml_str(&REGISTRY_V2, "builtin:decks/meta.toml", EMBEDDED_META_TOML)
            .expect("embedded decks/meta.toml must be valid")
    }

    /// Classic 8-archetype pool embedded from `decks/classic.toml`.
    pub fn builtin_classic() -> Self {
        Self::from_toml_str(
            &REGISTRY_V2,
            "builtin:decks/classic.toml",
            EMBEDDED_CLASSIC_TOML,
        )
        .expect("embedded decks/classic.toml must be valid")
    }

    /// Forwarding alias for `DeckPool::builtin_meta()`.
    pub fn builtin_v73() -> Self {
        Self::builtin_meta()
    }

    /// Load a `decks/*.toml` file from disk and decode/validate every `share_code`.
    pub fn from_file(reg: &RegistryV2, path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read deck file {}: {e}", path.display()))?;
        Self::from_toml_str(reg, path.display().to_string(), &content)
    }

    /// Load a `decks/*.toml` file from disk, skipping individual invalid decks and returning
    /// `(pool, skipped_count)`. Tracked `decks/*.toml` and `xtask check-decks` stay strict via
    /// [`Self::from_file`].
    pub fn from_file_skip_invalid(reg: &RegistryV2, path: &Path) -> Result<(Self, usize), String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read deck file {}: {e}", path.display()))?;
        Self::from_toml_str_inner(reg, path.display().to_string(), &content, true)
    }

    /// Lightweight zero-dep parser for `[[deck]]` blocks containing `name`, `share_code`, `weight`, and `tags`.
    pub fn from_toml_str(
        reg: &RegistryV2,
        source: impl Into<String>,
        toml_str: &str,
    ) -> Result<Self, String> {
        Self::from_toml_str_inner(reg, source, toml_str, false).map(|(pool, _)| pool)
    }

    fn from_toml_str_inner(
        reg: &RegistryV2,
        source: impl Into<String>,
        toml_str: &str,
        skip_invalid: bool,
    ) -> Result<(Self, usize), String> {
        let mut decks = Vec::new();
        let mut skipped = 0usize;
        let mut cur_name: Option<String> = None;
        let mut cur_code: Option<String> = None;
        let mut cur_weight: f32 = 1.0;
        let mut cur_tags: Vec<String> = Vec::new();
        let mut in_deck = false;

        let flush = |decks: &mut Vec<OwnedDeckSpec>,
                     skipped: &mut usize,
                     name: &mut Option<String>,
                     code: &mut Option<String>,
                     weight: &mut f32,
                     tags: &mut Vec<String>|
         -> Result<(), String> {
            if let Some(sc) = code.take() {
                let deck_name = name
                    .take()
                    .unwrap_or_else(|| format!("Deck-{}", decks.len() + 1));
                let validated = decode_share_code(reg, &sc)
                    .map_err(|e| format!("deck `{deck_name}` invalid share_code: {e}"))
                    .and_then(|(characters, cards)| {
                        verify_deck_parts(reg, &characters, &cards)
                            .map(|()| (characters, cards))
                            .map_err(|e| format!("deck `{deck_name}` failed verification: {e}"))
                    });
                match validated {
                    Ok((characters, cards)) => {
                        decks.push(OwnedDeckSpec {
                            name: deck_name,
                            characters,
                            cards,
                            weight: *weight,
                            tags: std::mem::take(tags),
                        });
                    }
                    Err(e) if skip_invalid => {
                        let _ = e;
                        *skipped += 1;
                    }
                    Err(e) => return Err(e),
                }
            }
            *name = None;
            *weight = 1.0;
            tags.clear();
            Ok(())
        };

        for raw_line in toml_str.lines() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "[[deck]]" {
                if in_deck {
                    flush(
                        &mut decks,
                        &mut skipped,
                        &mut cur_name,
                        &mut cur_code,
                        &mut cur_weight,
                        &mut cur_tags,
                    )?;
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
                    "tags" => cur_tags = parse_toml_string_array(val),
                    _ => {}
                }
            }
        }
        if in_deck {
            flush(
                &mut decks,
                &mut skipped,
                &mut cur_name,
                &mut cur_code,
                &mut cur_weight,
                &mut cur_tags,
            )?;
        }
        Self::from_owned(source, decks).map(|pool| (pool, skipped))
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

fn parse_toml_string_array(val: &str) -> Vec<String> {
    let trimmed = val.trim();
    let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut in_quote = false;
    let mut escaped = false;
    let mut cur = String::new();
    for ch in inner.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote {
            escaped = true;
            continue;
        }
        if ch == '"' {
            if in_quote {
                out.push(std::mem::take(&mut cur));
                in_quote = false;
            } else {
                in_quote = true;
            }
        } else if in_quote {
            cur.push(ch);
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardCategory {
    Blessing,
    Legend,
    ElementalResonance,
    TagResonance,
    Talent,
    Weapon,
    Artifact,
    Technique,
    Food,
    Support,
    Event,
}

fn classify_card(ed: &EntityDefV2) -> CardCategory {
    if (ed.tags & tag_bit::BLESSING) != 0 {
        return CardCategory::Blessing;
    }
    if (ed.tags & tag_bit::LEGEND) != 0 {
        return CardCategory::Legend;
    }
    if card_required_element(ed.official_id).is_some() {
        return CardCategory::ElementalResonance;
    }
    if card_required_char_tag(ed.official_id).is_some() {
        return CardCategory::TagResonance;
    }
    if (ed.tags & tag_bit::TALENT) != 0 {
        return CardCategory::Talent;
    }
    if ed.kind == EntityKind::Equipment {
        if (ed.tags & tag_bit::WEAPON) != 0 {
            return CardCategory::Weapon;
        }
        if (ed.tags & tag_bit::ARTIFACT) != 0 {
            return CardCategory::Artifact;
        }
        if (ed.tags & tag_bit::TECHNIQUE) != 0 {
            return CardCategory::Technique;
        }
        return CardCategory::Talent;
    }
    if (ed.tags & tag_bit::FOOD) != 0 {
        return CardCategory::Food;
    }
    if ed.kind == EntityKind::Support {
        return CardCategory::Support;
    }
    CardCategory::Event
}

struct TeamProfile {
    characters: [OfficialId; 3],
    elems: [DiceType; 3],
    tags: [u128; 3],
    weapon_mask: u128,
}

impl TeamProfile {
    fn from_characters(reg: &RegistryV2, characters: [OfficialId; 3]) -> Self {
        let mut elems = [DiceType::Unspecified; 3];
        let mut tags = [0u128; 3];
        let mut weapon_mask = 0u128;
        for (i, &cid) in characters.iter().enumerate() {
            if let Some(idx) = reg.find_char(cid) {
                let ch = &reg.characters[idx as usize];
                elems[i] = dice_kind_to_type(tag_bit::element_from_tags(ch.tags));
                tags[i] = ch.tags;
                weapon_mask |= ch.tags & tag_bit::WEAPON_MASK;
            }
        }
        Self {
            characters,
            elems,
            tags,
            weapon_mask,
        }
    }

    fn is_card_legal(&self, ed: &EntityDefV2) -> bool {
        if !is_obtainable_action_card(ed) {
            return false;
        }
        if let Some(req_char) = talent_required_char_id(ed)
            && !self.characters.contains(&req_char)
        {
            return false;
        }
        if let Some(req_elem) = card_required_element(ed.official_id)
            && self.elems.iter().filter(|&&e| e == req_elem).count() < 2
        {
            return false;
        }
        if let Some((tbit, _)) = card_required_char_tag(ed.official_id)
            && self.tags.iter().filter(|&&t| (t & tbit) != 0).count() < 2
        {
            return false;
        }
        true
    }
}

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

fn elemental_artifact_card(elem: DiceType) -> Option<OfficialId> {
    match elem {
        DiceType::Cryo => Some(312102),
        DiceType::Hydro => Some(312202),
        DiceType::Pyro => Some(312302),
        DiceType::Electro => Some(312402),
        DiceType::Anemo => Some(312502),
        DiceType::Geo => Some(312602),
        DiceType::Dendro => Some(312702),
        _ => None,
    }
}

fn push_legal_copies(
    reg: &RegistryV2,
    team: &TeamProfile,
    cards: &mut Vec<OfficialId>,
    cid: OfficialId,
    desired: usize,
) {
    let Some(idx) = reg.find_entity(cid) else {
        return;
    };
    let ed = &reg.entities[idx as usize];
    if !team.is_card_legal(ed) {
        return;
    }
    let max_copies = card_max_copies(ed);
    let existing = cards.iter().filter(|&&x| x == cid).count();
    let can_add = max_copies
        .saturating_sub(existing)
        .min(desired)
        .min(30usize.saturating_sub(cards.len()));
    for _ in 0..can_add {
        cards.push(cid);
    }
}

fn add_from_bucket(
    reg: &RegistryV2,
    team: &TeamProfile,
    cards: &mut Vec<OfficialId>,
    bucket: &mut [OfficialId],
    rng: &mut MinStdRng,
    target_added: usize,
) {
    if bucket.is_empty() || cards.len() >= 30 {
        return;
    }
    rng.shuffle(bucket);
    let mut added = 0usize;
    for &cid in bucket.iter() {
        if added >= target_added || cards.len() >= 30 {
            break;
        }
        let copies = if target_added - added >= 2 && !rng.next_u32().is_multiple_of(5) {
            2
        } else {
            1
        };
        let before = cards.len();
        push_legal_copies(reg, team, cards, cid, copies);
        added += cards.len() - before;
    }
}

/// Generate a synergistic, upstream-legal 3-character + 30-card deck from `char_whitelist`.
pub fn generate_synergy_deck(
    reg: &RegistryV2,
    char_whitelist: &[OfficialId],
    rng: &mut MinStdRng,
) -> OwnedDeckSpec {
    let raw_pool = if char_whitelist.len() >= 3 {
        char_whitelist
    } else {
        VERIFIED_CHAR_IDS
    };
    let pool: Vec<OfficialId> = raw_pool
        .iter()
        .copied()
        .filter(|&cid| reg.find_char(cid).is_some() && official_to_share_id(cid).is_some())
        .collect();
    let pool = if pool.len() >= 3 {
        pool
    } else {
        VERIFIED_CHAR_IDS.to_vec()
    };

    let mode = rng.next_bound(100);
    let want_elem_res = mode < 45;
    let want_faction_res = (45..65).contains(&mode);

    let c0 = pool[rng.next_bound(pool.len())];
    let ch0 = &reg.characters[reg.find_char(c0).unwrap() as usize];
    let e0 = tag_bit::element_from_tags(ch0.tags);
    let c0_res_tags = RESONANCE_FACTION_TAGS
        .iter()
        .copied()
        .fold(0u128, |acc, bit| acc | (ch0.tags & bit));

    let mut c1 = c0;
    for _ in 0..96 {
        let cand = pool[rng.next_bound(pool.len())];
        if cand == c0 {
            continue;
        }
        let chc = &reg.characters[reg.find_char(cand).unwrap() as usize];
        let ec = tag_bit::element_from_tags(chc.tags);
        let matched = if want_elem_res {
            ec == e0
        } else if want_faction_res && c0_res_tags != 0 {
            (chc.tags & c0_res_tags) != 0
        } else {
            ec != e0
        };
        if matched {
            c1 = cand;
            break;
        }
    }
    if c1 == c0 {
        c1 = pool.iter().copied().find(|&id| id != c0).unwrap_or(1101);
    }

    let mut c2 = c0;
    for _ in 0..96 {
        let cand = pool[rng.next_bound(pool.len())];
        if cand == c0 || cand == c1 {
            continue;
        }
        let chc = &reg.characters[reg.find_char(cand).unwrap() as usize];
        if tag_bit::element_from_tags(chc.tags) != e0 {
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
    let team = TeamProfile::from_characters(reg, characters);

    let mut blessings = Vec::new();
    let mut legends = Vec::new();
    let mut tag_resonances = Vec::new();
    let mut talents = Vec::new();
    let mut weapons = Vec::new();
    let mut artifacts = Vec::new();
    let mut techniques = Vec::new();
    let mut foods = Vec::new();
    let mut supports = Vec::new();
    let mut events = Vec::new();

    for ed in reg.entities {
        if !team.is_card_legal(ed) {
            continue;
        }
        match classify_card(ed) {
            CardCategory::Blessing => blessings.push(ed.official_id),
            CardCategory::Legend => legends.push(ed.official_id),
            CardCategory::ElementalResonance => {}
            CardCategory::TagResonance => tag_resonances.push(ed.official_id),
            CardCategory::Talent => talents.push(ed.official_id),
            CardCategory::Weapon => {
                if (ed.tags & team.weapon_mask) != 0 {
                    weapons.push(ed.official_id);
                }
            }
            CardCategory::Artifact => artifacts.push(ed.official_id),
            CardCategory::Technique => techniques.push(ed.official_id),
            CardCategory::Food => foods.push(ed.official_id),
            CardCategory::Support => supports.push(ed.official_id),
            CardCategory::Event => events.push(ed.official_id),
        }
    }

    let mut cards: Vec<OfficialId> = Vec::with_capacity(30);

    if !blessings.is_empty() && rng.next_bound(100) < 25 {
        let b = blessings[rng.next_bound(blessings.len())];
        push_legal_copies(reg, &team, &mut cards, b, 1);
    }
    if !legends.is_empty() && rng.next_bound(100) < 80 {
        let l = legends[rng.next_bound(legends.len())];
        push_legal_copies(reg, &team, &mut cards, l, 1);
    }

    let res_elem = if team.elems[0] == team.elems[1] || team.elems[0] == team.elems[2] {
        Some(team.elems[0])
    } else if team.elems[1] == team.elems[2] {
        Some(team.elems[1])
    } else {
        None
    };
    if let Some(re) = res_elem
        && let Some((woven, effect)) = elemental_resonance_cards(re)
    {
        push_legal_copies(reg, &team, &mut cards, woven, 2);
        push_legal_copies(reg, &team, &mut cards, effect, 2);
    }

    if !tag_resonances.is_empty() {
        add_from_bucket(reg, &team, &mut cards, &mut tag_resonances, rng, 2);
    }
    if !talents.is_empty() {
        let want_talents = 2 + 2 * rng.next_bound(2);
        add_from_bucket(reg, &team, &mut cards, &mut talents, rng, want_talents);
    }
    if !weapons.is_empty() {
        let want_weapons = 2 + 2 * rng.next_bound(2);
        add_from_bucket(reg, &team, &mut cards, &mut weapons, rng, want_weapons);
    }
    if rng.next_bound(2) == 0
        && let Some(art) = elemental_artifact_card(team.elems[0])
    {
        push_legal_copies(reg, &team, &mut cards, art, 2);
    }
    if !artifacts.is_empty() {
        add_from_bucket(reg, &team, &mut cards, &mut artifacts, rng, 2);
    }
    if !techniques.is_empty() && rng.next_bound(3) == 0 {
        add_from_bucket(reg, &team, &mut cards, &mut techniques, rng, 2);
    }

    let want_food = 2 + rng.next_bound(3);
    add_from_bucket(reg, &team, &mut cards, &mut foods, rng, want_food);

    let want_supports = 6 + rng.next_bound(4);
    add_from_bucket(reg, &team, &mut cards, &mut supports, rng, want_supports);

    let rem = 30usize.saturating_sub(cards.len());
    add_from_bucket(reg, &team, &mut cards, &mut events, rng, rem);

    if cards.len() < 30 {
        let mut overflow = Vec::new();
        overflow.extend_from_slice(&supports);
        overflow.extend_from_slice(&foods);
        overflow.extend_from_slice(&artifacts);
        let rem = 30usize.saturating_sub(cards.len());
        add_from_bucket(reg, &team, &mut cards, &mut overflow, rng, rem);
    }

    if cards.len() < 30 {
        for ed in reg.entities {
            if cards.len() >= 30 {
                break;
            }
            push_legal_copies(reg, &team, &mut cards, ed.official_id, card_max_copies(ed));
        }
    }

    let mut card_arr = [0u32; 30];
    card_arr.copy_from_slice(&cards[..30]);
    let deck = OwnedDeckSpec {
        name: format!("Synergy-{c0}-{c1}-{c2}"),
        characters,
        cards: card_arr,
        weight: 1.0,
        tags: vec!["synergy".to_string()],
    };
    debug_assert!(
        verify_deck(reg, &deck).is_ok(),
        "generated synergy deck failed verify_deck: {:?}",
        verify_deck(reg, &deck)
    );
    deck
}

/// Archetype tier for zero-alloc [`generate_synth_deck_v2`] deck synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthTier {
    Tempo,
    Midrange,
    Control,
    Brew,
}

const SYNTH_WEAPON_BITS: [u128; 5] = [
    tag_bit::BOW,
    tag_bit::CATALYST,
    tag_bit::CLAYMORE,
    tag_bit::POLE,
    tag_bit::SWORD,
];

struct SynthCatalog {
    chars: Vec<OfficialId>,
    char_elems: Vec<u8>,
    char_tags: Vec<u128>,
    char_weapon_mask: Vec<u128>,
    chars_by_elem: [Vec<usize>; 8],
    chars_by_faction: [Vec<usize>; 9],
    #[allow(dead_code)]
    chars_by_weapon: [Vec<usize>; 5],
    talents_by_char_idx: Vec<Vec<OfficialId>>,
    blessings: Vec<OfficialId>,
    legends: Vec<OfficialId>,
    elem_res: [Vec<OfficialId>; 8],
    faction_res: [Vec<OfficialId>; 9],
    weapons_by_type: [Vec<OfficialId>; 5],
    artifacts_by_elem: [Vec<OfficialId>; 8],
    artifacts_generic: Vec<OfficialId>,
    techniques: Vec<OfficialId>,
    foods: Vec<OfficialId>,
    supports_low: Vec<OfficialId>,
    supports_high: Vec<OfficialId>,
    supports_all: Vec<OfficialId>,
    events_low: Vec<OfficialId>,
    events_high: Vec<OfficialId>,
    events_all: Vec<OfficialId>,
    all_generic_cards: Vec<OfficialId>,
}

impl SynthCatalog {
    fn build(reg: &RegistryV2) -> Self {
        let mut chars = Vec::with_capacity(VERIFIED_CHAR_IDS.len());
        let mut char_elems = Vec::with_capacity(VERIFIED_CHAR_IDS.len());
        let mut char_tags = Vec::with_capacity(VERIFIED_CHAR_IDS.len());
        let mut char_weapon_mask = Vec::with_capacity(VERIFIED_CHAR_IDS.len());
        let mut chars_by_elem: [Vec<usize>; 8] = std::array::from_fn(|_| Vec::new());
        let mut chars_by_faction: [Vec<usize>; 9] = std::array::from_fn(|_| Vec::new());
        let mut chars_by_weapon: [Vec<usize>; 5] = std::array::from_fn(|_| Vec::new());
        let mut char_id_to_idx: HashMap<OfficialId, usize> =
            HashMap::with_capacity(VERIFIED_CHAR_IDS.len());

        for &cid in VERIFIED_CHAR_IDS {
            let Some(cidx) = reg.find_char(cid) else {
                continue;
            };
            if official_to_share_id(cid).is_none() {
                continue;
            }
            let ch = &reg.characters[cidx as usize];
            let idx = chars.len();
            let elem = tag_bit::element_from_tags(ch.tags) as usize;
            let wmask = ch.tags & tag_bit::WEAPON_MASK;
            chars.push(cid);
            char_elems.push(elem as u8);
            char_tags.push(ch.tags);
            char_weapon_mask.push(wmask);
            char_id_to_idx.insert(cid, idx);
            if elem < 8 {
                chars_by_elem[elem].push(idx);
            }
            for (fi, &fbit) in RESONANCE_FACTION_TAGS.iter().enumerate() {
                if (ch.tags & fbit) != 0 {
                    chars_by_faction[fi].push(idx);
                }
            }
            for (wi, &wbit) in SYNTH_WEAPON_BITS.iter().enumerate() {
                if (wmask & wbit) != 0 {
                    chars_by_weapon[wi].push(idx);
                }
            }
        }

        let mut talents_by_char_idx = vec![Vec::new(); chars.len()];
        let mut blessings = Vec::new();
        let mut legends = Vec::new();
        let mut elem_res: [Vec<OfficialId>; 8] = std::array::from_fn(|_| Vec::new());
        let mut faction_res: [Vec<OfficialId>; 9] = std::array::from_fn(|_| Vec::new());
        let mut weapons_by_type: [Vec<OfficialId>; 5] = std::array::from_fn(|_| Vec::new());
        let mut artifacts_by_elem: [Vec<OfficialId>; 8] = std::array::from_fn(|_| Vec::new());
        let mut artifacts_generic = Vec::new();
        let mut techniques = Vec::new();
        let mut foods = Vec::new();
        let mut supports_low = Vec::new();
        let mut supports_high = Vec::new();
        let mut supports_all = Vec::new();
        let mut events_low = Vec::new();
        let mut events_high = Vec::new();
        let mut events_all = Vec::new();
        let mut all_generic_cards = Vec::new();

        for ed in reg.entities {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            let cid = ed.official_id;
            let cost = entity_base_dice_cost(reg, ed);
            let cat = classify_card(ed);
            let req_talent = talent_required_char_id(ed);
            let req_elem = card_required_element(cid);
            let req_faction = card_required_char_tag(cid);
            let mut placed_special = false;

            match cat {
                CardCategory::Blessing => {
                    blessings.push(cid);
                    placed_special = true;
                }
                CardCategory::Legend => {
                    legends.push(cid);
                    placed_special = true;
                }
                CardCategory::ElementalResonance => {
                    if let Some(el) = req_elem {
                        let ei = el as usize;
                        if ei < 8 {
                            elem_res[ei].push(cid);
                            placed_special = true;
                        }
                    }
                }
                CardCategory::TagResonance => {
                    if let Some((fbit, _)) = req_faction
                        && let Some(fi) = RESONANCE_FACTION_TAGS.iter().position(|&b| b == fbit)
                    {
                        faction_res[fi].push(cid);
                        placed_special = true;
                    }
                }
                CardCategory::Talent => {
                    if let Some(req_char) = req_talent
                        && let Some(&ci) = char_id_to_idx.get(&req_char)
                    {
                        talents_by_char_idx[ci].push(cid);
                        placed_special = true;
                    }
                }
                CardCategory::Weapon => {
                    for (wi, &wbit) in SYNTH_WEAPON_BITS.iter().enumerate() {
                        if (ed.tags & wbit) != 0 {
                            weapons_by_type[wi].push(cid);
                            placed_special = true;
                        }
                    }
                }
                CardCategory::Artifact => {
                    let prefix = cid / 100;
                    if (3121..=3127).contains(&prefix) {
                        artifacts_by_elem[(prefix - 3120) as usize].push(cid);
                    } else {
                        artifacts_generic.push(cid);
                    }
                }
                CardCategory::Technique => techniques.push(cid),
                CardCategory::Food => foods.push(cid),
                CardCategory::Support => {
                    supports_all.push(cid);
                    if cost <= 1 {
                        supports_low.push(cid);
                    } else {
                        supports_high.push(cid);
                    }
                }
                CardCategory::Event => {
                    events_all.push(cid);
                    if cost <= 1 {
                        events_low.push(cid);
                    } else {
                        events_high.push(cid);
                    }
                }
            }

            let is_unrestricted = req_talent.is_none()
                && req_elem.is_none()
                && req_faction.is_none()
                && !matches!(
                    cat,
                    CardCategory::Legend | CardCategory::Blessing | CardCategory::Weapon
                );
            if is_unrestricted
                || (!placed_special
                    && matches!(
                        cat,
                        CardCategory::Talent | CardCategory::TagResonance | CardCategory::Weapon
                    ))
            {
                all_generic_cards.push(cid);
            }
        }

        Self {
            chars,
            char_elems,
            char_tags,
            char_weapon_mask,
            chars_by_elem,
            chars_by_faction,
            chars_by_weapon,
            talents_by_char_idx,
            blessings,
            legends,
            elem_res,
            faction_res,
            weapons_by_type,
            artifacts_by_elem,
            artifacts_generic,
            techniques,
            foods,
            supports_low,
            supports_high,
            supports_all,
            events_low,
            events_high,
            events_all,
            all_generic_cards,
        }
    }
}

static SYNTH_CATALOG: LazyLock<SynthCatalog> = LazyLock::new(|| SynthCatalog::build(&REGISTRY_V2));

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_stack_copies(
    cards: &mut [OfficialId; 30],
    len: &mut usize,
    has_legend: &mut bool,
    has_blessing: &mut bool,
    cid: OfficialId,
    desired: usize,
    is_legend: bool,
    is_blessing: bool,
) -> usize {
    if *len >= 30 {
        return 0;
    }
    if is_legend && *has_legend {
        return 0;
    }
    if is_blessing && *has_blessing {
        return 0;
    }
    let max_copies: usize = if is_legend || is_blessing { 1 } else { 2 };
    let mut existing = 0usize;
    for &c in &cards[..*len] {
        if c == cid {
            existing += 1;
        }
    }
    let can_add = max_copies
        .saturating_sub(existing)
        .min(desired)
        .min(30usize.saturating_sub(*len));
    for _ in 0..can_add {
        cards[*len] = cid;
        *len += 1;
    }
    if can_add > 0 {
        if is_legend {
            *has_legend = true;
        }
        if is_blessing {
            *has_blessing = true;
        }
    }
    can_add
}

#[inline]
fn sample_bucket_stack(
    cards: &mut [OfficialId; 30],
    len: &mut usize,
    has_legend: &mut bool,
    has_blessing: &mut bool,
    bucket: &[OfficialId],
    rng: &mut MinStdRng,
    target_added: usize,
) -> usize {
    if bucket.is_empty() || *len >= 30 || target_added == 0 {
        return 0;
    }
    let mut added = 0usize;
    let max_probes = (target_added * 4).max(8);
    for _ in 0..max_probes {
        if added >= target_added || *len >= 30 {
            break;
        }
        let cid = bucket[rng.next_bound(bucket.len())];
        let copies = if target_added - added >= 2 && !rng.next_u32().is_multiple_of(5) {
            2
        } else {
            1
        };
        added += push_stack_copies(
            cards,
            len,
            has_legend,
            has_blessing,
            cid,
            copies,
            false,
            false,
        );
    }
    added
}

/// Zero-heap-allocation stack deck generator covering all 149 playable characters and all 493
/// obtainable action cards across 4 archetype tiers (`Tempo`, `Midrange`, `Control`, `Brew`).
/// Guarantees `verify_deck_strict` by construction (global `<= 1` legend & `<= 1` blessing).
pub fn generate_synth_deck_v2(
    rng: &mut MinStdRng,
    tier: SynthTier,
) -> ([OfficialId; 3], [OfficialId; 30]) {
    let cat = &*SYNTH_CATALOG;
    let n_chars = cat.chars.len();
    let i0 = rng.next_bound(n_chars);
    let e0 = cat.char_elems[i0] as usize;
    let t0 = cat.char_tags[i0];

    let mut i1 = i0;
    if tier == SynthTier::Brew {
        for _ in 0..64 {
            let cand = rng.next_bound(n_chars);
            if cand != i0 {
                i1 = cand;
                break;
            }
        }
    } else {
        let mode = rng.next_bound(100);
        if mode < 45 && e0 < 8 && cat.chars_by_elem[e0].len() >= 2 {
            let grp = &cat.chars_by_elem[e0];
            for _ in 0..32 {
                let cand = grp[rng.next_bound(grp.len())];
                if cand != i0 {
                    i1 = cand;
                    break;
                }
            }
        } else if (45..70).contains(&mode) {
            let mut matching_factions = [0usize; 9];
            let mut nf = 0usize;
            for (fi, &fbit) in RESONANCE_FACTION_TAGS.iter().enumerate() {
                if (t0 & fbit) != 0 && cat.chars_by_faction[fi].len() >= 2 {
                    matching_factions[nf] = fi;
                    nf += 1;
                }
            }
            if nf > 0 {
                let fi = matching_factions[rng.next_bound(nf)];
                let grp = &cat.chars_by_faction[fi];
                for _ in 0..32 {
                    let cand = grp[rng.next_bound(grp.len())];
                    if cand != i0 {
                        i1 = cand;
                        break;
                    }
                }
            }
        } else {
            for _ in 0..48 {
                let cand = rng.next_bound(n_chars);
                if cand != i0 && (cat.char_elems[cand] as usize) != e0 {
                    i1 = cand;
                    break;
                }
            }
        }
    }
    if i1 == i0 {
        i1 = (i0 + 1) % n_chars;
    }

    let e1 = cat.char_elems[i1] as usize;
    let mut i2 = i0;
    if tier == SynthTier::Brew {
        for _ in 0..64 {
            let cand = rng.next_bound(n_chars);
            if cand != i0 && cand != i1 {
                i2 = cand;
                break;
            }
        }
    } else {
        for _ in 0..64 {
            let cand = rng.next_bound(n_chars);
            if cand == i0 || cand == i1 {
                continue;
            }
            let ec = cat.char_elems[cand] as usize;
            if ec != e0 && ec != e1 {
                i2 = cand;
                break;
            }
        }
    }
    if i2 == i0 || i2 == i1 {
        for cand in 0..n_chars {
            if cand != i0 && cand != i1 {
                i2 = cand;
                break;
            }
        }
    }

    let char_idxs = [i0, i1, i2];
    let characters = [cat.chars[i0], cat.chars[i1], cat.chars[i2]];
    let team_weapon_mask =
        cat.char_weapon_mask[i0] | cat.char_weapon_mask[i1] | cat.char_weapon_mask[i2];
    let team_elems = [
        cat.char_elems[i0] as usize,
        cat.char_elems[i1] as usize,
        cat.char_elems[i2] as usize,
    ];
    let team_tags = [cat.char_tags[i0], cat.char_tags[i1], cat.char_tags[i2]];

    let mut cards = [0u32; 30];
    let mut len = 0usize;
    let mut has_legend = false;
    let mut has_blessing = false;

    let (legend_pct, blessing_pct, want_talents, want_weapons, want_artifacts, want_food, want_sup) =
        match tier {
            SynthTier::Tempo => (
                70,
                25,
                2 * rng.next_bound(3),
                2 + 2 * rng.next_bound(2),
                2 * rng.next_bound(2),
                2 + rng.next_bound(3),
                4 + rng.next_bound(4),
            ),
            SynthTier::Midrange => (
                80,
                25,
                2 + 2 * rng.next_bound(2),
                2 + 2 * rng.next_bound(2),
                2 + 2 * rng.next_bound(2),
                2 + rng.next_bound(3),
                6 + rng.next_bound(4),
            ),
            SynthTier::Control => (
                85,
                30,
                2 + 2 * rng.next_bound(2),
                2 + 2 * rng.next_bound(2),
                4 + 2 * rng.next_bound(2),
                4 + rng.next_bound(3),
                8 + rng.next_bound(4),
            ),
            SynthTier::Brew => (
                50,
                35,
                2 * rng.next_bound(4),
                2 * rng.next_bound(4),
                2 * rng.next_bound(4),
                rng.next_bound(6),
                3 + rng.next_bound(8),
            ),
        };

    // 10% rare-card exploration (3 slots reserved across legal cards for 493/493 coverage)
    let rare_slots = 3usize;
    if !cat.legends.is_empty() && rng.next_bound(100) < legend_pct {
        let lid = cat.legends[rng.next_bound(cat.legends.len())];
        push_stack_copies(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            lid,
            1,
            true,
            false,
        );
    }
    if !cat.blessings.is_empty() && rng.next_bound(100) < blessing_pct {
        let bid = cat.blessings[rng.next_bound(cat.blessings.len())];
        push_stack_copies(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            bid,
            1,
            false,
            true,
        );
    }

    // Matching Elemental Resonance (>= 2 chars of same element)
    for (elem, res_bucket) in cat.elem_res.iter().enumerate().skip(1) {
        if team_elems.iter().filter(|&&e| e == elem).count() >= 2 && !res_bucket.is_empty() {
            sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                res_bucket,
                rng,
                4,
            );
            break;
        }
    }

    // Matching Nation/Faction Resonance (>= 2 chars sharing tag)
    for (fi, &fbit) in RESONANCE_FACTION_TAGS.iter().enumerate() {
        if !cat.faction_res[fi].is_empty()
            && team_tags.iter().filter(|&&t| (t & fbit) != 0).count() >= 2
        {
            sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                &cat.faction_res[fi],
                rng,
                2,
            );
        }
    }

    // Team-legal Talents (handles dual-talent Hexenzirkel chars cleanly)
    let mut talent_added = 0usize;
    let start_slot = rng.next_bound(3);
    for off in 0..3usize {
        if talent_added >= want_talents || len >= 30 - rare_slots {
            break;
        }
        let ci = char_idxs[(start_slot + off) % 3];
        let tb = &cat.talents_by_char_idx[ci];
        if !tb.is_empty() {
            let need = (want_talents - talent_added).min(2);
            talent_added += sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                tb,
                rng,
                need,
            );
        }
    }

    // Team-legal Weapons
    let mut avail_wtypes = [0usize; 5];
    let mut nw = 0usize;
    for (wi, &wbit) in SYNTH_WEAPON_BITS.iter().enumerate() {
        if (team_weapon_mask & wbit) != 0 && !cat.weapons_by_type[wi].is_empty() {
            avail_wtypes[nw] = wi;
            nw += 1;
        }
    }
    let mut weapon_added = 0usize;
    if nw > 0 {
        let probes = want_weapons.max(2);
        for _ in 0..probes {
            if weapon_added >= want_weapons || len >= 30 - rare_slots {
                break;
            }
            let wi = avail_wtypes[rng.next_bound(nw)];
            let need = (want_weapons - weapon_added).min(2);
            weapon_added += sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                &cat.weapons_by_type[wi],
                rng,
                need,
            );
        }
    }

    // Artifacts (preferring team elements, then generic)
    let mut art_added = 0usize;
    let ae = team_elems[rng.next_bound(3)];
    if ae < 8 && !cat.artifacts_by_elem[ae].is_empty() && rng.next_bound(2) == 0 {
        art_added += sample_bucket_stack(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            &cat.artifacts_by_elem[ae],
            rng,
            want_artifacts.min(2),
        );
    }
    if art_added < want_artifacts && len < 30 - rare_slots {
        let need = (want_artifacts - art_added).min(30 - rare_slots - len);
        sample_bucket_stack(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            &cat.artifacts_generic,
            rng,
            need,
        );
    }

    // Techniques (optional)
    if !cat.techniques.is_empty() && rng.next_bound(3) == 0 && len < 30 - rare_slots {
        let need = 2usize.min(30 - rare_slots - len);
        sample_bucket_stack(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            &cat.techniques,
            rng,
            need,
        );
    }

    // Food
    if len < 30 - rare_slots {
        let need = want_food.min(30 - rare_slots - len);
        sample_bucket_stack(
            &mut cards,
            &mut len,
            &mut has_legend,
            &mut has_blessing,
            &cat.foods,
            rng,
            need,
        );
    }

    // Supports tuned by tier curve
    if len < 30 - rare_slots {
        let need = want_sup.min(30 - rare_slots - len);
        match tier {
            SynthTier::Tempo => {
                let got = sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.supports_low,
                    rng,
                    need,
                );
                if got < need {
                    sample_bucket_stack(
                        &mut cards,
                        &mut len,
                        &mut has_legend,
                        &mut has_blessing,
                        &cat.supports_all,
                        rng,
                        need - got,
                    );
                }
            }
            SynthTier::Control => {
                let hi_need = (need * 2) / 3;
                let got = sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.supports_high,
                    rng,
                    hi_need,
                );
                if got < need {
                    sample_bucket_stack(
                        &mut cards,
                        &mut len,
                        &mut has_legend,
                        &mut has_blessing,
                        &cat.supports_low,
                        rng,
                        need - got,
                    );
                }
            }
            SynthTier::Midrange | SynthTier::Brew => {
                sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.supports_all,
                    rng,
                    need,
                );
            }
        }
    }

    // Events tuned by tier curve up to `30 - rare_slots`
    if len < 30 - rare_slots {
        let need = (30 - rare_slots) - len;
        match tier {
            SynthTier::Tempo => {
                let got = sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.events_low,
                    rng,
                    need,
                );
                if got < need {
                    sample_bucket_stack(
                        &mut cards,
                        &mut len,
                        &mut has_legend,
                        &mut has_blessing,
                        &cat.events_all,
                        rng,
                        need - got,
                    );
                }
            }
            SynthTier::Control => {
                let hi_need = need / 2;
                let got = sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.events_high,
                    rng,
                    hi_need,
                );
                if got < need {
                    sample_bucket_stack(
                        &mut cards,
                        &mut len,
                        &mut has_legend,
                        &mut has_blessing,
                        &cat.events_low,
                        rng,
                        need - got,
                    );
                }
            }
            SynthTier::Midrange | SynthTier::Brew => {
                sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.events_all,
                    rng,
                    need,
                );
            }
        }
    }

    // 10% uniform rare-card exploration (guarantees positive mass across all 493 obtainable cards)
    let mut explore_tries = 0usize;
    while len < 30 && explore_tries < 24 {
        explore_tries += 1;
        let pick = rng.next_bound(100);
        if pick < 75 {
            sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                &cat.all_generic_cards,
                rng,
                1,
            );
        } else if pick < 85 && nw > 0 {
            let wi = avail_wtypes[rng.next_bound(nw)];
            sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                &cat.weapons_by_type[wi],
                rng,
                1,
            );
        } else if pick < 92 {
            let ci = char_idxs[rng.next_bound(3)];
            sample_bucket_stack(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                &cat.talents_by_char_idx[ci],
                rng,
                1,
            );
        } else if pick < 96 {
            let el = team_elems[rng.next_bound(3)];
            if el < 8 {
                sample_bucket_stack(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    &cat.artifacts_by_elem[el],
                    rng,
                    1,
                );
            }
        } else if !has_legend && !cat.legends.is_empty() && rng.next_bound(2) == 0 {
            let lid = cat.legends[rng.next_bound(cat.legends.len())];
            push_stack_copies(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                lid,
                1,
                true,
                false,
            );
        } else if !has_blessing && !cat.blessings.is_empty() {
            let bid = cat.blessings[rng.next_bound(cat.blessings.len())];
            push_stack_copies(
                &mut cards,
                &mut len,
                &mut has_legend,
                &mut has_blessing,
                bid,
                1,
                false,
                true,
            );
        }
    }

    // Deterministic overflow fill guaranteeing exactly 30 legal cards.
    if len < 30 {
        for bucket in [&cat.events_all, &cat.supports_all, &cat.all_generic_cards] {
            for &cid in bucket {
                if len >= 30 {
                    break;
                }
                push_stack_copies(
                    &mut cards,
                    &mut len,
                    &mut has_legend,
                    &mut has_blessing,
                    cid,
                    2,
                    false,
                    false,
                );
            }
        }
    }

    debug_assert_eq!(len, 30, "generate_synth_deck_v2 failed to reach 30 cards");
    debug_assert!(
        verify_deck_strict(&REGISTRY_V2, &characters, &cards).is_ok(),
        "generate_synth_deck_v2 failed verify_deck_strict: {:?}",
        verify_deck_strict(&REGISTRY_V2, &characters, &cards)
    );
    (characters, cards)
}

/// Mutate an existing legal deck by swapping 4–8 card slots with legal same-category / similar-cost
/// replacements from `reg`, guaranteeing the resulting deck passes `verify_deck(reg, &mutated)`.
pub fn mutate_deck(
    reg: &RegistryV2,
    base_deck: &OwnedDeckSpec,
    rng: &mut MinStdRng,
) -> OwnedDeckSpec {
    mutate_deck_tech(reg, base_deck, rng, 4, 8)
}

/// Mutate an existing legal deck by swapping `[min_swaps, max_swaps]` card slots with legal
/// same-category / similar-cost tech replacements while enforcing global legend/blessing caps.
pub fn mutate_deck_tech(
    reg: &RegistryV2,
    base_deck: &OwnedDeckSpec,
    rng: &mut MinStdRng,
    min_swaps: usize,
    max_swaps: usize,
) -> OwnedDeckSpec {
    let team = TeamProfile::from_characters(reg, base_deck.characters);
    let mut cards = base_deck.cards;

    let mut counts: HashMap<OfficialId, usize> = HashMap::with_capacity(30);
    let mut total_legends = 0usize;
    let mut total_blessings = 0usize;
    for &cid in &cards {
        *counts.entry(cid).or_insert(0) += 1;
        if let Some(idx) = reg.find_entity(cid) {
            let tags = reg.entities[idx as usize].tags;
            if (tags & tag_bit::LEGEND) != 0 {
                total_legends += 1;
            }
            if (tags & tag_bit::BLESSING) != 0 {
                total_blessings += 1;
            }
        }
    }

    let legal_cards: Vec<&EntityDefV2> = reg
        .entities
        .iter()
        .filter(|ed| team.is_card_legal(ed))
        .collect();

    let lo = min_swaps.min(30);
    let hi = max_swaps.clamp(lo, 30);
    let target_swaps = lo + rng.next_bound(hi - lo + 1);
    let mut slot_order: [usize; 30] = std::array::from_fn(|i| i);
    rng.shuffle(&mut slot_order);

    let mut swaps_done = 0usize;
    for slot in slot_order {
        if swaps_done >= target_swaps {
            break;
        }
        let old_id = cards[slot];
        let Some(old_idx) = reg.find_entity(old_id) else {
            continue;
        };
        let old_ed = &reg.entities[old_idx as usize];
        let old_cat = classify_card(old_ed);
        let old_cost = i32::from(entity_base_dice_cost(reg, old_ed));
        let old_is_legend = (old_ed.tags & tag_bit::LEGEND) != 0;
        let old_is_blessing = (old_ed.tags & tag_bit::BLESSING) != 0;

        let can_pick = |ed: &EntityDefV2, counts: &HashMap<OfficialId, usize>| -> bool {
            if ed.official_id == old_id {
                return false;
            }
            if matches!(classify_card(ed), CardCategory::Weapon)
                && (ed.tags & team.weapon_mask) == 0
            {
                return false;
            }
            let ed_is_legend = (ed.tags & tag_bit::LEGEND) != 0;
            if ed_is_legend && total_legends.saturating_sub(usize::from(old_is_legend)) >= 1 {
                return false;
            }
            let ed_is_blessing = (ed.tags & tag_bit::BLESSING) != 0;
            if ed_is_blessing && total_blessings.saturating_sub(usize::from(old_is_blessing)) >= 1 {
                return false;
            }
            let cur = counts.get(&ed.official_id).copied().unwrap_or(0);
            cur < card_max_copies(ed)
        };

        let mut candidates: Vec<OfficialId> = legal_cards
            .iter()
            .copied()
            .filter(|ed| {
                can_pick(ed, &counts)
                    && classify_card(ed) == old_cat
                    && (i32::from(entity_base_dice_cost(reg, ed)) - old_cost).abs() <= 1
            })
            .map(|ed| ed.official_id)
            .collect();

        if candidates.is_empty() {
            candidates = legal_cards
                .iter()
                .copied()
                .filter(|ed| can_pick(ed, &counts) && classify_card(ed) == old_cat)
                .map(|ed| ed.official_id)
                .collect();
        }
        if candidates.is_empty() {
            candidates = legal_cards
                .iter()
                .copied()
                .filter(|ed| can_pick(ed, &counts))
                .map(|ed| ed.official_id)
                .collect();
        }
        if candidates.is_empty() {
            continue;
        }

        let new_id = candidates[rng.next_bound(candidates.len())];
        if let Some(cnt) = counts.get_mut(&old_id) {
            *cnt = cnt.saturating_sub(1);
        }
        if old_is_legend {
            total_legends = total_legends.saturating_sub(1);
        }
        if old_is_blessing {
            total_blessings = total_blessings.saturating_sub(1);
        }
        *counts.entry(new_id).or_insert(0) += 1;
        if let Some(new_idx) = reg.find_entity(new_id) {
            let tags = reg.entities[new_idx as usize].tags;
            if (tags & tag_bit::LEGEND) != 0 {
                total_legends += 1;
            }
            if (tags & tag_bit::BLESSING) != 0 {
                total_blessings += 1;
            }
        }
        cards[slot] = new_id;
        swaps_done += 1;
    }

    let mut mutated = base_deck.clone();
    mutated.name = format!("{}-mut", base_deck.name);
    mutated.cards = cards;
    debug_assert!(
        verify_deck(reg, &mutated).is_ok(),
        "mutated deck failed verify_deck: {:?}",
        verify_deck(reg, &mutated)
    );
    mutated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_meta_and_classic_pools_pass_verify_deck() {
        let meta = DeckPool::builtin_meta();
        assert!(!meta.is_empty());
        for d in &meta.decks {
            verify_deck(&REGISTRY_V2, d)
                .unwrap_or_else(|e| panic!("meta deck `{}` invalid: {e}", d.name));
        }
        let classic = DeckPool::builtin_classic();
        assert_eq!(classic.len(), 8);
        for d in &classic.decks {
            verify_deck(&REGISTRY_V2, d)
                .unwrap_or_else(|e| panic!("classic deck `{}` invalid: {e}", d.name));
        }
    }

    #[test]
    fn verify_deck_enforces_copy_limits_talents_and_resonances() {
        let classic = DeckPool::builtin_classic();
        let valid = &classic.decks[0];
        assert!(verify_deck(&REGISTRY_V2, valid).is_ok());

        // Duplicate character rejected
        let mut dup_chars = valid.characters;
        dup_chars[1] = dup_chars[0];
        assert_eq!(
            verify_deck_parts(&REGISTRY_V2, &dup_chars, &valid.cards),
            Err(DeckError::DuplicateCharacter(dup_chars[0]))
        );

        // 3 copies of same card rejected
        let mut three_copies = valid.cards;
        three_copies[0] = 332001;
        three_copies[1] = 332001;
        three_copies[2] = 332001;
        assert!(matches!(
            verify_deck_parts(&REGISTRY_V2, &valid.characters, &three_copies),
            Err(DeckError::CopyLimitExceeded {
                card_id: 332001,
                max: 2,
                ..
            })
        ));

        // 2 copies of Arcane Legend rejected (singleton!)
        let mut two_legends = valid.cards;
        two_legends[0] = 330001;
        two_legends[1] = 330001;
        assert!(matches!(
            verify_deck_parts(&REGISTRY_V2, &valid.characters, &two_legends),
            Err(DeckError::CopyLimitExceeded {
                card_id: 330001,
                max: 1,
                ..
            })
        ));

        // Missing talent character rejected
        let mut bad_talent = valid.cards;
        bad_talent[0] = 211011; // Ganyu talent on non-Ganyu team
        if !valid.characters.contains(&1101) {
            assert_eq!(
                verify_deck_parts(&REGISTRY_V2, &valid.characters, &bad_talent),
                Err(DeckError::MissingTalentCharacter {
                    card_id: 211011,
                    required_char_id: 1101,
                })
            );
        }
    }

    #[test]
    fn synergy_generator_and_mutator_always_produce_valid_decks() {
        let mut rng = MinStdRng::new(202607);
        for _ in 0..32 {
            let d = generate_synergy_deck(&REGISTRY_V2, VERIFIED_CHAR_IDS, &mut rng);
            verify_deck(&REGISTRY_V2, &d).expect("synergy deck must be valid");
            let m = mutate_deck(&REGISTRY_V2, &d, &mut rng);
            verify_deck(&REGISTRY_V2, &m).expect("mutated deck must be valid");
        }
    }

    #[test]
    fn verify_deck_strict_rejects_multiple_legends_and_blessings() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let base = &pool.decks[0];
        let mut legend_ids = Vec::new();
        let mut blessing_ids = Vec::new();
        for ed in REGISTRY_V2.entities {
            if !is_obtainable_action_card(ed) {
                continue;
            }
            if (ed.tags & tag_bit::LEGEND) != 0 && legend_ids.len() < 2 {
                legend_ids.push(ed.official_id);
            }
            if (ed.tags & tag_bit::BLESSING) != 0 && blessing_ids.len() < 2 {
                blessing_ids.push(ed.official_id);
            }
        }
        assert_eq!(legend_ids.len(), 2, "expected >= 2 obtainable legend cards");
        let mut cards = base.cards;
        // Replace first two non-legend/non-blessing slots with two distinct legends.
        let mut replaced = 0usize;
        for slot in &mut cards {
            let is_special = REGISTRY_V2.find_entity(*slot).is_some_and(|i| {
                (REGISTRY_V2.entities[i as usize].tags & (tag_bit::LEGEND | tag_bit::BLESSING)) != 0
            });
            if !is_special {
                *slot = legend_ids[replaced];
                replaced += 1;
                if replaced == 2 {
                    break;
                }
            }
        }
        assert!(
            matches!(
                verify_deck_strict(&REGISTRY_V2, &base.characters, &cards),
                Err(DeckError::TooManyLegends(n)) if n >= 2
            ),
            "deck with multiple distinct legends must fail verify_deck_strict"
        );

        if blessing_ids.len() == 2 {
            let mut bcards = base.cards;
            let mut breplaced = 0usize;
            for slot in &mut bcards {
                let is_special = REGISTRY_V2.find_entity(*slot).is_some_and(|i| {
                    (REGISTRY_V2.entities[i as usize].tags & (tag_bit::LEGEND | tag_bit::BLESSING))
                        != 0
                });
                if !is_special {
                    *slot = blessing_ids[breplaced];
                    breplaced += 1;
                    if breplaced == 2 {
                        break;
                    }
                }
            }
            assert!(
                matches!(
                    verify_deck_strict(&REGISTRY_V2, &base.characters, &bcards),
                    Err(DeckError::TooManyBlessings(n)) if n >= 2
                ),
                "deck with multiple distinct blessings must fail verify_deck_strict"
            );
        }
    }

    #[test]
    fn mutate_deck_enforces_global_singleton_legend_and_blessing_caps() {
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        let mut rng = MinStdRng::new(2026_1224);
        for d in &pool.decks {
            if verify_deck_strict(&REGISTRY_V2, &d.characters, &d.cards).is_err() {
                continue;
            }
            for _ in 0..8 {
                let mut cur = d.clone();
                for _ in 0..5 {
                    cur = mutate_deck(&REGISTRY_V2, &cur, &mut rng);
                    verify_deck_strict(&REGISTRY_V2, &cur.characters, &cur.cards).unwrap_or_else(
                        |e| {
                            panic!(
                                "mutate_deck violated global singleton cap on `{}`: {e}",
                                d.name
                            )
                        },
                    );
                }
            }
        }
        // Server-legal multi-legend base decks must never exceed their initial legend count.
        let count_legends = |cards: &[OfficialId]| -> usize {
            cards
                .iter()
                .filter(|&&c| {
                    REGISTRY_V2.find_entity(c).is_some_and(|i| {
                        (REGISTRY_V2.entities[i as usize].tags & tag_bit::LEGEND) != 0
                    })
                })
                .count()
        };
        for d in &pool.decks {
            let base_l = count_legends(&d.cards);
            if base_l > 1 {
                let mut cur = d.clone();
                for _ in 0..8 {
                    let prev_l = count_legends(&cur.cards);
                    cur = mutate_deck(&REGISTRY_V2, &cur, &mut rng);
                    let next_l = count_legends(&cur.cards);
                    assert!(
                        next_l <= prev_l.max(1),
                        "mutate_deck increased legend count on `{}` ({prev_l} -> {next_l})",
                        d.name
                    );
                }
            }
        }
    }

    #[test]
    fn synth_catalog_covers_all_149_chars_and_all_493_obtainable_cards() {
        use std::collections::BTreeSet;
        let cat = &*SYNTH_CATALOG;
        assert_eq!(cat.chars.len(), 149, "expected 149 verified chars");

        let dual_talent_chars = cat
            .talents_by_char_idx
            .iter()
            .filter(|v| v.len() >= 2)
            .count();
        assert!(
            dual_talent_chars >= 9,
            "expected >= 9 dual-talent Hexenzirkel chars, got {dual_talent_chars}"
        );

        let mut covered = BTreeSet::new();
        for tb in &cat.talents_by_char_idx {
            covered.extend(tb.iter().copied());
        }
        covered.extend(cat.blessings.iter().copied());
        covered.extend(cat.legends.iter().copied());
        for b in &cat.elem_res {
            covered.extend(b.iter().copied());
        }
        for b in &cat.faction_res {
            covered.extend(b.iter().copied());
        }
        for b in &cat.weapons_by_type {
            covered.extend(b.iter().copied());
        }
        for b in &cat.artifacts_by_elem {
            covered.extend(b.iter().copied());
        }
        covered.extend(cat.artifacts_generic.iter().copied());
        covered.extend(cat.techniques.iter().copied());
        covered.extend(cat.foods.iter().copied());
        covered.extend(cat.supports_all.iter().copied());
        covered.extend(cat.events_all.iter().copied());
        covered.extend(cat.all_generic_cards.iter().copied());

        let expected: BTreeSet<OfficialId> = REGISTRY_V2
            .entities
            .iter()
            .filter(|ed| is_obtainable_action_card(ed))
            .map(|ed| ed.official_id)
            .collect();
        assert_eq!(expected.len(), 493, "expected 493 obtainable action cards");
        let missing: Vec<_> = expected.difference(&covered).copied().collect();
        let extra: Vec<_> = covered.difference(&expected).copied().collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "SYNTH_CATALOG mismatch: missing={missing:?} extra={extra:?}"
        );
    }

    #[test]
    fn generate_synth_deck_v2_and_mutate_deck_tech_pass_verify_deck_strict() {
        let mut rng = MinStdRng::new(2026_1225);
        for tier in [
            SynthTier::Tempo,
            SynthTier::Midrange,
            SynthTier::Control,
            SynthTier::Brew,
        ] {
            for k in 0..50 {
                let (chars, cards) = generate_synth_deck_v2(&mut rng, tier);
                verify_deck_strict(&REGISTRY_V2, &chars, &cards).unwrap_or_else(|e| {
                    panic!("SynthDeckV2 tier={tier:?} sample={k} invalid: {e}")
                });
            }
        }
        let pool = DeckPool::from_toml_str(&REGISTRY_V2, "meta", EMBEDDED_META_TOML)
            .expect("embedded meta");
        for d in &pool.decks {
            if verify_deck_strict(&REGISTRY_V2, &d.characters, &d.cards).is_err() {
                continue;
            }
            let m = mutate_deck_tech(&REGISTRY_V2, d, &mut rng, 2, 4);
            verify_deck_strict(&REGISTRY_V2, &m.characters, &m.cards)
                .unwrap_or_else(|e| panic!("mutate_deck_tech(2,4) failed on `{}`: {e}", d.name));
        }
    }

    #[test]
    fn deck_sampling_config_default_is_bit_identical_and_reversible() {
        let mut pool = DeckPool::builtin_meta();
        let baseline_cum = pool.cum_weights.clone();
        let baseline_total = pool.total_weight;
        let baseline_ess = pool.effective_sample_size();

        let mut rng_a = MinStdRng::new(2026_1229);
        let picks_a: Vec<String> = (0..64)
            .map(|_| pool.sample(&mut rng_a).name.clone())
            .collect();

        pool.set_sampling_config(DeckSamplingConfig {
            deck_temp_alpha: 0.5,
            min_char_card_floor: true,
            cross_slice_sharp_prob: 0.25,
        });
        assert_ne!(pool.cum_weights, baseline_cum);

        pool.set_sampling_config(DeckSamplingConfig::default());
        assert_eq!(pool.cum_weights, baseline_cum);
        assert_eq!(pool.total_weight.to_bits(), baseline_total.to_bits());
        assert_eq!(
            pool.effective_sample_size().to_bits(),
            baseline_ess.to_bits()
        );

        let mut rng_b = MinStdRng::new(2026_1229);
        let picks_b: Vec<String> = (0..64)
            .map(|_| pool.sample(&mut rng_b).name.clone())
            .collect();
        assert_eq!(picks_a, picks_b);
    }

    #[test]
    fn deck_temp_alpha_lifts_ess_on_skewed_weights() {
        let base = DeckPool::builtin_meta();
        let mut skewed_decks = base.decks.clone();
        // Create power-law skew: first 2 decks dominate raw probability mass.
        for (i, d) in skewed_decks.iter_mut().enumerate() {
            d.weight = if i == 0 {
                100.0
            } else if i == 1 {
                50.0
            } else {
                1.0
            };
        }
        let mut pool = DeckPool::from_owned("skewed", skewed_decks).expect("skewed pool");
        let ess_raw = pool.effective_sample_size();
        pool.set_sampling_config(DeckSamplingConfig {
            deck_temp_alpha: 0.5,
            ..DeckSamplingConfig::default()
        });
        let ess_tempered = pool.effective_sample_size();
        assert!(
            ess_tempered > ess_raw * 2.0,
            "expected alpha=0.5 to raise ESS substantially: raw={ess_raw:.2} tempered={ess_tempered:.2}"
        );
        // Raw weights must stay untouched.
        assert_eq!(pool.decks[0].weight, 100.0);
        assert_eq!(pool.decks[2].weight, 1.0);
    }

    #[test]
    fn min_char_card_floor_boosts_rare_chars_and_cards_without_hardcoded_ids() {
        use std::collections::BTreeSet;
        let base = DeckPool::builtin_meta();
        let mut decks = base.decks.clone();
        for (i, d) in decks.iter_mut().enumerate() {
            d.weight = if i == 0 { 10_000.0 } else { 0.01 };
        }
        let mut pool = DeckPool::from_owned("floor-test", decks).expect("floor pool");

        let present_chars: BTreeSet<OfficialId> = pool
            .decks
            .iter()
            .flat_map(|d| d.characters.iter().copied())
            .filter(|&cid| REGISTRY_V2.find_char(cid).is_some())
            .collect();
        let present_cards: BTreeSet<OfficialId> = pool
            .decks
            .iter()
            .flat_map(|d| d.cards.iter().copied())
            .filter(|&cid| {
                REGISTRY_V2.find_entity(cid).is_some_and(|idx| {
                    is_obtainable_action_card(&REGISTRY_V2.entities[idx as usize])
                })
            })
            .collect();

        let char_mass_of = |p: &DeckPool| -> HashMap<OfficialId, f64> {
            let eff = p.effective_weights();
            let tot: f64 = eff.iter().map(|&w| f64::from(w)).sum();
            let mut m = HashMap::new();
            for (d, &w) in p.decks.iter().zip(eff.iter()) {
                for &cid in &d.characters {
                    *m.entry(cid).or_insert(0.0) += f64::from(w) / tot;
                }
            }
            m
        };
        let card_mass_of = |p: &DeckPool| -> HashMap<OfficialId, f64> {
            let eff = p.effective_weights();
            let tot: f64 = eff.iter().map(|&w| f64::from(w)).sum();
            let mut m = HashMap::new();
            for (d, &w) in p.decks.iter().zip(eff.iter()) {
                let uniq: BTreeSet<OfficialId> = d.cards.iter().copied().collect();
                for cid in uniq {
                    *m.entry(cid).or_insert(0.0) += f64::from(w) / tot;
                }
            }
            m
        };

        let before_min_char = present_chars
            .iter()
            .map(|cid| char_mass_of(&pool).get(cid).copied().unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);
        let before_min_card = present_cards
            .iter()
            .map(|cid| card_mass_of(&pool).get(cid).copied().unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);

        pool.set_sampling_config(DeckSamplingConfig {
            deck_temp_alpha: 1.0,
            min_char_card_floor: true,
            cross_slice_sharp_prob: 0.0,
        });
        let cm = char_mass_of(&pool);
        let km = card_mass_of(&pool);
        let after_min_char = present_chars
            .iter()
            .map(|cid| cm.get(cid).copied().unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);
        let after_min_card = present_cards
            .iter()
            .map(|cid| km.get(cid).copied().unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);

        assert!(
            after_min_char > before_min_char * 100.0,
            "expected char exposure floor lift: before={before_min_char:.3e} after={after_min_char:.3e}"
        );
        assert!(
            after_min_card > before_min_card * 100.0,
            "expected card exposure floor lift: before={before_min_card:.3e} after={after_min_card:.3e}"
        );
        assert!(after_min_char > 0.0 && after_min_card > 0.0);
    }
}
