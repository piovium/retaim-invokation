// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Canonical official IDs and 8-archetype competitive Meta Deck Pool covering all 7 elements
// (Vaporize, Electro-Charged, Geo Control, Permafrost Freeze, Dendro Quicken, Anemo Swirl,
// National Burst, Hydro-Dendro Bloom), including weapons, artifacts, and talent cards.

use crate::card_def::Registry;
use crate::generated_registry::FULL_REGISTRY;
use crate::types::OfficialId;

/// Default registry pointing to the full 2,023-definition GTS-transpiled static registry.
pub static CORE_REGISTRY: &Registry = &FULL_REGISTRY;

// ---- Built-in elemental reaction IDs ----
pub const STATUS_FROZEN: OfficialId = 106;
pub const STATUS_CRYSTALLIZE_SHIELD: OfficialId = 111;
pub const SUMMON_BURNING_FLAME: OfficialId = 115;
pub const STATUS_DENDRO_CORE: OfficialId = 116;
pub const STATUS_CATALYZE_FIELD: OfficialId = 117;

// ---- Special mechanics official IDs ----
pub const CHAR_MONA: OfficialId = 1203;
pub const SUMMON_REFLECTION: OfficialId = 112031;
pub const STATUS_INSPIRATION_FIELD: OfficialId = 113031;
pub const CARD_TIMMIE: OfficialId = 322007;

/// A deck specification using official `genius-invokation` IDs (3 characters + 30 cards).
#[derive(Clone, Copy, Debug)]
pub struct DeckSpec {
    pub name: &'static str,
    pub characters: [OfficialId; 3],
    pub cards: [OfficialId; 30],
}

/// 0. Pyro Vaporize (Diluc / Xingqiu / Bennett) + Wolf's Gravestone, Sacrificial Sword, Flowing Flame
pub const DECK_PYRO_VAPE: DeckSpec = DeckSpec {
    name: "Diluc-Xingqiu-Bennett",
    characters: [1301, 1202, 1303],
    cards: [
        213011, 213011, // Flowing Flame (Diluc Talent) x2
        311303, 311303, // Wolf's Gravestone x2
        311502, 311502, // Sacrificial Sword x2
        312301, 312301, // Witch's Scorching Hat x2
        332001, 332001, // The Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

/// 1. Electro-Charged Quickswap (Fischl / Keqing / Mona) + Stellar Predator, Skyward Harp, Thundering Fury
pub const DECK_ELECTRO_CHARGED: DeckSpec = DeckSpec {
    name: "Fischl-Keqing-Mona",
    characters: [1401, 1403, 1203],
    cards: [
        214011, 214011, // Stellar Predator (Fischl Talent) x2
        311203, 311203, // Skyward Harp x2
        312402, 312402, // Thundering Fury x2
        312004, 312004, // Gambler's Earrings x2
        332001, 332001, // The Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322007, 322007, // Timmie x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        333003, 333003, // Lotus Flower Crisp x2
    ],
};

/// 2. Geo Shield Control (Zhongli / Fischl / Mona) + Dominance of Earth, Vortex Vanquisher
pub const DECK_GEO_CONTROL: DeckSpec = DeckSpec {
    name: "Zhongli-Fischl-Mona",
    characters: [1603, 1401, 1203],
    cards: [
        216031, 216031, // Dominance of Earth (Zhongli Talent) x2
        311404, 311404, // Vortex Vanquisher x2
        332001, 332001, // The Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        332009, 332009, // Calx's Arts x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        321006, 321006, // Favonius Cathedral x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

/// 3. Permafrost Freeze (Ganyu / Mona / Kamisato Ayaka)
pub const DECK_FREEZE: DeckSpec = DeckSpec {
    name: "Ganyu-Mona-Ayaka",
    characters: [1101, 1203, 1105],
    cards: [
        311203, 311203, // Skyward Harp x2
        311502, 311502, // Sacrificial Sword x2
        332001, 332001, // Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        321004, 321004, // Dawn Winery x2
        333002, 333002, // Adeptus' Temptation x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

/// 4. Dendro Quicken Aggro (Collei / Fischl / Keqing)
pub const DECK_QUICKEN: DeckSpec = DeckSpec {
    name: "Collei-Fischl-Keqing",
    characters: [1701, 1401, 1403],
    cards: [
        214011, 214011, // Stellar Predator x2
        311203, 311203, // Skyward Harp x2
        312402, 312402, // Thundering Fury x2
        332001, 332001, // Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322007, 322007, // Timmie x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        333003, 333003, // Lotus Flower Crisp x2
        333004, 333004, // Northern Smoked Chicken x2
    ],
};

/// 5. Anemo Swirl Overload (Sucrose / Fischl / Xiangling)
pub const DECK_SWIRL: DeckSpec = DeckSpec {
    name: "Sucrose-Fischl-Xiangling",
    characters: [1501, 1401, 1302],
    cards: [
        214011, 214011, // Stellar Predator x2
        332001, 332001, // Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        332009, 332009, // Calx's Arts x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322007, 322007, // Timmie x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        321004, 321004, // Dawn Winery x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

/// 6. National Vaporize (Xiangling / Xingqiu / Bennett)
pub const DECK_NATIONAL: DeckSpec = DeckSpec {
    name: "Xiangling-Xingqiu-Bennett",
    characters: [1302, 1202, 1303],
    cards: [
        311502, 311502, // Sacrificial Sword x2
        311505, 311505, // Favonius Sword x2
        312301, 312301, // Witch's Scorching Hat x2
        332001, 332001, // Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        332009, 332009, // Calx's Arts x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

/// 7. Hydro-Dendro Bloom Sustain (Nilou / Collei / Sangonomiya Kokomi)
pub const DECK_BLOOM: DeckSpec = DeckSpec {
    name: "Nilou-Collei-Kokomi",
    characters: [1208, 1701, 1205],
    cards: [
        311502, 311502, // Sacrificial Sword x2
        332001, 332001, // Bestest Travel Companion x2
        332002, 332002, // Changing Shifts x2
        332004, 332004, // Strategize x2
        332006, 332006, // Leave It to Me x2
        332008, 332008, // Starsigns x2
        332009, 332009, // Calx's Arts x2
        322001, 322001, // Paimon x2
        322002, 322002, // Katheryne x2
        322007, 322007, // Timmie x2
        322008, 322008, // Liben x2
        321001, 321001, // Liyue Harbor Wharf x2
        321006, 321006, // Favonius Cathedral x2
        333003, 333003, // Lotus Flower Crisp x2
        333006, 333006, // Mondstadt Hash Brown x2
    ],
};

pub const META_DECKS: &[DeckSpec] = &[
    DECK_PYRO_VAPE,
    DECK_ELECTRO_CHARGED,
    DECK_GEO_CONTROL,
    DECK_FREEZE,
    DECK_QUICKEN,
    DECK_SWIRL,
    DECK_NATIONAL,
    DECK_BLOOM,
];
