// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v3.5 Zero-Allocation L1d-Resident Packed-u8 LUT Observation Encoder (~26.6 KiB total LUTs)
// over `v2::RegistryV2` + `v2::GameStateV2` for PerceiverIO Entity-Pointer Actor-Critic,
// Decoupled Public Value, and Asymmetric Oracle Critic.
//
// Outputs:
// - `actor_obs`:      [f32; ACTOR_OBS_DIM]      (1328 = 48 globals + 80 x 16 entity tokens)
// - `token_ids`:      [i32; NUM_ENTITY_TOKENS]  (80 embedding IDs in 0..VOCAB_SIZE)
// - `char_equip_ids`: [i32; CHAR_EQUIP_SLOTS]   (24 = 6 chars x [weapon, artifact, talent, technique])
// - `critic_priv`:    [f32; PRIVILEGED_DIM]     (64 permutation-invariant opponent belief targets)
// - `action_mask`:    [bool; ACTION_SPACE_SIZE] or [f32; ACTION_SPACE_SIZE]

use crate::action::ACTION_SPACE_SIZE;
use crate::types::OfficialId;
use crate::v2::defs::{BuiltinSkill, EntityDefV2, RegistryV2, SkillDefV2, ent_flag};
use crate::v2::game::GameV2;
use crate::v2::generated::meta::{VAR_DURATION, VAR_NIGHTSOUL, VAR_SHIELD, VAR_USAGE};
use crate::v2::generated::registry::REGISTRY_V2;
use crate::v2::primitives::{effective_card_cost, is_core_char_var_id};
use crate::v2::rl::{HistoryEntry, MAX_HISTORY};
use crate::v2::state::{
    GameStateV2, MAX_CHARS, MAX_SUMMONS, MAX_SUPPORTS, PlayerStateV2, WaitingV2,
};
use crate::v2::types::{
    DiceKind, EntityKind, INVALID_DEF, INVALID_SKILL, MODIFY_ACTION_BITS, PlungingKind, SkillKind,
    TriggerOn, common_id, lunar_bit, tag_bit,
};

const MODIFY_DAMAGE_BITS: u64 = TriggerOn::ModifyDamage0.bit()
    | TriggerOn::ModifyDamage1.bit()
    | TriggerOn::ModifyDamage2.bit()
    | TriggerOn::ModifyDamage3.bit();

const NUM_V2_CHARS: usize = REGISTRY_V2.characters.len();
const NUM_V2_ENTITIES: usize = REGISTRY_V2.entities.len();
const NUM_V2_SKILLS: usize = REGISTRY_V2.skills.len();

/// Global scalar features (phase, round, turn, dice pools, plunging, lunar flags, shields, flags).
pub const GLOBAL_FEAT_DIM: usize = 48;
/// Number of entity tokens for PerceiverIO encoder:
/// - `[0..3]`   My 3 chars
/// - `[3..6]`   Opp 3 chars
/// - `[6..16]`  My 10 hand cards
/// - `[16..20]` My active character's 4 innate visible skills (Technique has dedicated action index 109)
/// - `[20..28]` My 4 + Opp 4 summons
/// - `[28..36]` My 4 + Opp 4 supports
/// - `[36..46]` My 5 + Opp 5 combat statuses
/// - `[46..59]` My 13 unified character entities (statuses + equipment in trigger order)
/// - `[59..72]` Opp 13 unified character entities (statuses + equipment in trigger order)
/// - `[72..80]` Recent 8 observable action history tokens
pub const NUM_ENTITY_TOKENS: usize = 80;
/// Per-token numeric feature dimension (excluding entity embedding ID).
pub const TOKEN_FEAT_DIM: usize = 16;
/// Number of character equipment sidecar embedding slots: 6 chars x 4 slots [weapon, artifact, talent, technique].
pub const CHAR_EQUIP_SLOTS: usize = 24;
/// Unified entity embedding vocabulary size (`0` pad, `1..200` chars, `200..1600` entities, `1600..5400` skills).
pub const VOCAB_SIZE: usize = 5400;

/// Token layout offsets shared across encoder, neural architecture, and tests.
pub const MY_CHARS_TOK_START: usize = 0;
pub const OPP_CHARS_TOK_START: usize = 3;
pub const MY_HANDS_TOK_START: usize = 6;
pub const ACTIVE_SKILLS_TOK_START: usize = 16;
pub const MY_SUMMONS_TOK_START: usize = 20;
pub const OPP_SUMMONS_TOK_START: usize = 24;
pub const MY_SUPPORTS_TOK_START: usize = 28;
pub const OPP_SUPPORTS_TOK_START: usize = 32;
pub const MY_COMBAT_STATUS_TOK_START: usize = 36;
pub const OPP_COMBAT_STATUS_TOK_START: usize = 41;
pub const MY_CHAR_STATUS_TOK_START: usize = 46;
pub const OPP_CHAR_STATUS_TOK_START: usize = 59;
pub const HISTORY_TOK_START: usize = 72;
pub const MAX_ENCODED_STATUSES_PER_SIDE: usize = 5;
pub const MAX_ENCODED_CHAR_ENTITIES_PER_SIDE: usize = 13;
pub const MAX_ENCODED_HANDS: usize = 10;

/// Embedding namespace bases.
pub const CHAR_ID_BASE: i32 = 1;
pub const ENTITY_ID_BASE: i32 = 200;
pub const CARD_ID_BASE: i32 = ENTITY_ID_BASE;
pub const SUMMON_ID_BASE: i32 = ENTITY_ID_BASE;
pub const STATUS_ID_BASE: i32 = ENTITY_ID_BASE;
pub const SKILL_ID_BASE: i32 = 1600;

/// Compile-time namespace guardrails: prevent silent embedding ID collisions as GI adds entities.
const _: () = assert!(CHAR_ID_BASE as usize + NUM_V2_CHARS < ENTITY_ID_BASE as usize);
const _: () = assert!(ENTITY_ID_BASE as usize + NUM_V2_ENTITIES < SKILL_ID_BASE as usize);
const _: () = assert!(SKILL_ID_BASE as usize + NUM_V2_SKILLS < VOCAB_SIZE);

/// Flat actor observation vector: `GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM` = `1328`.
pub const ACTOR_OBS_DIM: usize = GLOBAL_FEAT_DIM + NUM_ENTITY_TOKENS * TOKEN_FEAT_DIM;

/// Permutation-invariant privileged opponent features for Asymmetric Oracle Critic & Belief Head:
/// `[0..8]` opp dice counts (*0.25), `[8..24]` opp hand bag-of-cards summary,
/// `[24..32]` opp remaining pile summary, `[32..64]` top-32 high-impact staple card presence (0/1).
pub const PRIVILEGED_DIM: usize = 64;
pub const CRITIC_OBS_DIM: usize = ACTOR_OBS_DIM + PRIVILEGED_DIM;

/// Top-32 high-impact competitive GI TCG staple cards tracked in `critic_priv[32..64]`.
pub const TOP_32_STAPLE_IDS: [OfficialId; 32] = [
    332001, // The Bestest Travel Companion!
    332002, // Changing Shifts
    332003, // Toss-Up
    332004, // Strategize
    332005, // I Haven't Lost Yet!
    332006, // Leave It to Me!
    332007, // When the Crane Returned
    332008, // Starsigns
    332009, // Calx's Arts
    332013, // Send Off
    332023, // Pankration!
    332024, // Lyresong
    333002, // Adeptus' Temptation
    333003, // Lotus Flower Crisp
    333004, // Northern Smoked Chicken
    333006, // Mondstadt Hash Brown
    333007, // Mushroom Pizza
    333018, // Puff Pops
    322001, // Paimon
    322002, // Katheryne
    322008, // Liben
    322009, // Chang the Ninth
    322016, // Dunyarzad
    321001, // Liyue Harbor Wharf
    321011, // Vanarana
    321019, // Seirai Island
    312004, // Gambler's Earrings
    312026, // Golden Troupe
    330001, // Ancient Courtyard
    330004, // Fresh Wind of Freedom
    330005, // In Every House a Stove
    330006, // Passing of Judgment
];

// Reciprocal constants to avoid IEEE-754 non-power-of-two `divss` instructions in hot encoding loops.
const INV_3: f32 = 1.0 / 3.0;
const INV_5: f32 = 1.0 / 5.0;
const INV_6: f32 = 1.0 / 6.0;
const INV_10: f32 = 1.0 / 10.0;
const INV_12: f32 = 1.0 / 12.0;
const INV_15: f32 = 1.0 / 15.0;
const INV_30: f32 = 1.0 / 30.0;

// Packed entity flag bits (`ENTITY_PACKED_LUT[i][3]`)
const EF_FAST: u8 = 1 << 0;
const EF_FOOD: u8 = 1 << 1;
const EF_LEGEND: u8 = 1 << 2;
const EF_SHIELD: u8 = 1 << 3;
const EF_END_PHASE: u8 = 1 << 4;
const EF_COST_MOD: u8 = 1 << 5;
const EF_DMG_MOD: u8 = 1 << 6;
const EF_NIGHTSOUL: u8 = 1 << 7;

// Packed entity secondary flag bits (`ENTITY_PACKED_LUT[i][6]`)
const LF_AFTER_SKILL: u8 = 1 << 0;
const LF_SWITCH_MOD: u8 = 1 << 1;
const LF_DISABLE_SKILL: u8 = 1 << 2;
const LF_PREPARED_SKILL: u8 = 1 << 3;
const LF_ONGOING: u8 = 1 << 4;
const LF_IS_PLACE: u8 = 1 << 5;
const LF_HAS_USAGE: u8 = 1 << 6;
const LF_HAS_DURATION: u8 = 1 << 7;

// Extra packed bits in upper nibble of `ENTITY_PACKED_LUT[i][5]` (low nibble = elem 0..=8)
const EF2_ELEM_MASK: u8 = 0x0F;
const EF2_OPP_TARGET: u8 = 1 << 4;
const EF2_DISABLE_TUNING: u8 = 1 << 5;

// Packed skill flag bits (bits `9..15` of `SKILL_PACKED_LUT[i]: u16`)
const SKF_SPECIAL_ENERGY: u8 = 1 << 0;
const SKF_ONCE_PER_ROUND: u8 = 1 << 1;
const SKF_GAIN_ENERGY: u8 = 1 << 2;
const SKF_FAST: u8 = 1 << 3;
const SKF_ALWAYS_CHARGED: u8 = 1 << 4;
const SKF_ALWAYS_PLUNGING: u8 = 1 << 5;

const fn staple_index_const(oid: OfficialId) -> u8 {
    let mut i = 0;
    while i < TOP_32_STAPLE_IDS.len() {
        if TOP_32_STAPLE_IDS[i] == oid {
            return i as u8;
        }
        i += 1;
    }
    255
}

/// Return index `0..32` if `def_idx` is one of `TOP_32_STAPLE_IDS`, else `None`.
#[inline]
pub fn staple_index_for_def(reg: &RegistryV2, def_idx: u16) -> Option<usize> {
    let idx = if core::ptr::eq(reg.entities, REGISTRY_V2.entities) {
        ENTITY_PACKED_LUT.get(def_idx as usize)?[7]
    } else {
        staple_index_const(reg.entities.get(def_idx as usize)?.official_id)
    };
    (idx < 32).then_some(idx as usize)
}

const fn pack_entity_const(reg: &RegistryV2, ed: &EntityDefV2) -> [u8; 10] {
    let mut dice_total = 0u8;
    let mut elem_cost = 0u8;
    let mut void_or_aligned = 0u8;
    let mut flags = 0u8;

    if ed.play_skill != INVALID_SKILL {
        let sk = &reg.skills[ed.play_skill as usize];
        if let Some(ic) = sk.init_cfg {
            dice_total = ic.required_cost.dice_total();
            let mut e = 1usize;
            while e <= 7 {
                elem_cost = elem_cost.saturating_add(ic.required_cost.counts[e]);
                e += 1;
            }
            void_or_aligned = ic.required_cost.counts[0].saturating_add(ic.required_cost.counts[8]);
            if ic.should_fast {
                flags |= EF_FAST;
            }
        }
    }

    if (ed.tags & tag_bit::FOOD) != 0 {
        flags |= EF_FOOD;
    }
    if (ed.tags & tag_bit::LEGEND) != 0 {
        flags |= EF_LEGEND;
    }
    if (ed.tags & (tag_bit::SHIELD | tag_bit::BARRIER)) != 0 {
        flags |= EF_SHIELD;
    }
    if (ed.listen_mask & TriggerOn::OnEndPhase.bit()) != 0 {
        flags |= EF_END_PHASE;
    }
    if (ed.listen_mask & MODIFY_ACTION_BITS) != 0 {
        flags |= EF_COST_MOD;
    }
    if (ed.listen_mask & MODIFY_DAMAGE_BITS) != 0 {
        flags |= EF_DMG_MOD;
    }
    if (ed.tags & tag_bit::NIGHTSOULS_BLESSING) != 0 {
        flags |= EF_NIGHTSOUL;
    }

    // Also inspect attached skills for Shield builtin
    let mut si_i = 0;
    let mut lf = 0u8;
    while si_i < ed.skills.len() {
        let sk = &reg.skills[ed.skills[si_i] as usize];
        if matches!(sk.builtin, BuiltinSkill::Shield { .. }) {
            flags |= EF_SHIELD;
        }
        if matches!(sk.builtin, BuiltinSkill::PrepareReplace { .. }) {
            lf |= LF_PREPARED_SKILL;
        }
        si_i += 1;
    }

    if (ed.listen_mask & TriggerOn::OnUseSkill.bit()) != 0 {
        lf |= LF_AFTER_SKILL;
    }
    if (ed.listen_mask & TriggerOn::OnSwitchActive.bit()) != 0 {
        lf |= LF_SWITCH_MOD;
    }
    if (ed.tags & tag_bit::DISABLE_SKILL) != 0 {
        lf |= LF_DISABLE_SKILL;
    }
    if (ed.tags & tag_bit::PREPARING_SKILL) != 0 {
        lf |= LF_PREPARED_SKILL;
    }
    if ed.listen_mask != 0 {
        lf |= LF_ONGOING;
    }
    if (ed.tags & tag_bit::PLACE) != 0 {
        lf |= LF_IS_PLACE;
    }

    let mut init_val = 0u8;
    let mut vis_slot = 255u8;
    let mut vi = 0;
    while vi < ed.var_configs.len() {
        let vc = ed.var_configs[vi];
        if vc.var_id == ed.visible_var && vis_slot == 255 {
            vis_slot = vi as u8;
            let v = if vc.initial < 0 {
                0
            } else if vc.initial > 255 {
                255
            } else {
                vc.initial
            };
            init_val = v as u8;
        }
        if vc.var_id == VAR_USAGE || vc.var_id == VAR_SHIELD {
            lf |= LF_HAS_USAGE;
            if vis_slot == 255 {
                vis_slot = vi as u8;
                let v = if vc.initial < 0 {
                    0
                } else if vc.initial > 255 {
                    255
                } else {
                    vc.initial
                };
                init_val = v as u8;
            }
        }
        if vc.var_id == VAR_DURATION {
            lf |= LF_HAS_DURATION;
            if vis_slot == 255 {
                vis_slot = vi as u8;
                let v = if vc.initial < 0 {
                    0
                } else if vc.initial > 255 {
                    255
                } else {
                    vc.initial
                };
                init_val = v as u8;
            }
        }
        if vc.var_id == VAR_NIGHTSOUL {
            flags |= EF_NIGHTSOUL;
        }
        vi += 1;
    }

    let kind_bucket = match ed.kind {
        EntityKind::EventCard => 1,
        EntityKind::Equipment => {
            if (ed.tags & tag_bit::WEAPON) != 0 {
                2
            } else if (ed.tags & tag_bit::ARTIFACT) != 0 {
                3
            } else if (ed.tags & tag_bit::TECHNIQUE) != 0 {
                6
            } else {
                4
            }
        }
        EntityKind::Support => 5,
        EntityKind::Summon => 7,
        EntityKind::Status => 8,
        EntityKind::CombatStatus => 9,
        _ => 0,
    };

    let mut elem_and_ext = (tag_bit::element_from_tags(ed.tags) as u8) & EF2_ELEM_MASK;
    if (ed.flags & ent_flag::OPP_TARGET) != 0 {
        elem_and_ext |= EF2_OPP_TARGET;
    }
    if (ed.flags & ent_flag::DISABLE_TUNING) != 0 {
        elem_and_ext |= EF2_DISABLE_TUNING;
    }
    let staple_idx = staple_index_const(ed.official_id);

    [
        dice_total,
        elem_cost,
        void_or_aligned,
        flags,
        kind_bucket,
        elem_and_ext,
        lf,
        staple_idx,
        init_val,
        vis_slot,
    ]
}

/// Pack a skill definition into 15 bits of a `u16`:
/// - bits `0..3`: `dice_total` (0..=7)
/// - bits `3..6`: `energy_cost` (0..=7)
/// - bits `6..9`: `skill_kind` (0..=7)
/// - bits `9..15`: `flags` (6 bits)
const fn pack_skill_const(sk: &SkillDefV2) -> u16 {
    let mut dice_total = 0u8;
    let mut energy_cost = 0u8;
    let mut flags = 0u8;
    if let Some(ic) = sk.init_cfg {
        dice_total = ic.required_cost.dice_total();
        energy_cost = ic.required_cost.counts[DiceKind::Energy as usize];
        if ic.required_cost.counts[DiceKind::SpecialEnergy as usize] > 0 {
            flags |= SKF_SPECIAL_ENERGY;
            if energy_cost == 0 {
                energy_cost = ic.required_cost.counts[DiceKind::SpecialEnergy as usize];
            }
        }
        if ic.gain_energy {
            flags |= SKF_GAIN_ENERGY;
        }
        if ic.should_fast {
            flags |= SKF_FAST;
        }
        if ic.always_charged {
            flags |= SKF_ALWAYS_CHARGED;
        }
        if ic.always_plunging {
            flags |= SKF_ALWAYS_PLUNGING;
        }
    }
    if sk.usage_per_round_var != u8::MAX {
        flags |= SKF_ONCE_PER_ROUND;
    }
    let skind = sk.skill_kind as u8;
    assert!(dice_total < 8, "SKILL_PACKED_LUT dice_total overflow");
    assert!(energy_cost < 8, "SKILL_PACKED_LUT energy_cost overflow");
    assert!(skind < 8, "SKILL_PACKED_LUT skill_kind overflow");
    assert!((flags & !0x3F) == 0, "SKILL_PACKED_LUT flags overflow");
    (dice_total as u16)
        | ((energy_cost as u16) << 3)
        | ((skind as u16) << 6)
        | ((flags as u16) << 9)
}

/// Packed 10-byte entity LUT (`1220 x 10 = 12,200 B`, 11.9 KiB in L1d).
static ENTITY_PACKED_LUT: [[u8; 10]; NUM_V2_ENTITIES] = {
    let mut table = [[0u8; 10]; NUM_V2_ENTITIES];
    let mut i = 0;
    while i < NUM_V2_ENTITIES {
        table[i] = pack_entity_const(&REGISTRY_V2, &REGISTRY_V2.entities[i]);
        i += 1;
    }
    table
};

/// Packed 2-byte skill LUT (`3520 x 2 = 7,040 B`, 6.9 KiB in L1d).
static SKILL_PACKED_LUT: [u16; NUM_V2_SKILLS] = {
    let mut table = [0u16; NUM_V2_SKILLS];
    let mut i = 0;
    while i < NUM_V2_SKILLS {
        table[i] = pack_skill_const(&REGISTRY_V2.skills[i]);
        i += 1;
    }
    table
};

/// Compact 157-byte character LUT in L1d: low nibble = element (0..=8), high nibble = enabled_lunar_mask.
static CHAR_ELEM_LUT: [u8; NUM_V2_CHARS] = {
    let mut table = [0u8; NUM_V2_CHARS];
    let mut i = 0;
    while i < NUM_V2_CHARS {
        let elem = (tag_bit::element_from_tags(REGISTRY_V2.characters[i].tags) as u8) & 0x0F;
        let lunar = REGISTRY_V2.characters[i].enabled_lunar_mask & 0x0F;
        table[i] = elem | (lunar << 4);
        i += 1;
    }
    table
};

/// 256-byte 4-bit nibble LUT for branchless SIMD-friendly `u128 -> [f32; ACTION_SPACE_SIZE]` expansion.
static NIBBLE_F32_LUT: [[f32; 4]; 16] = {
    let mut table = [[0.0f32; 4]; 16];
    let mut n = 0usize;
    while n < 16 {
        table[n] = [
            if (n & 1) != 0 { 1.0 } else { 0.0 },
            if (n & 2) != 0 { 1.0 } else { 0.0 },
            if (n & 4) != 0 { 1.0 } else { 0.0 },
            if (n & 8) != 0 { 1.0 } else { 0.0 },
        ];
        n += 1;
    }
    table
};

/// Precomputed history token templates indexed by `[usize::from(is_me)][kind.min(5)]` (768 B in L1d).
static HISTORY_ROW_LUT: [[[f32; TOKEN_FEAT_DIM]; 6]; 2] = {
    let mut table = [[[0.0f32; TOKEN_FEAT_DIM]; 6]; 2];
    let mut side_i = 0;
    while side_i < 2 {
        let side = if side_i == 1 { 1.0 } else { -1.0 };
        let mut k = 0;
        while k < 6 {
            let mut row = [0.0f32; TOKEN_FEAT_DIM];
            row[0] = 1.0;
            row[1] = side;
            row[2] = (k as f32) * INV_5;
            if k >= 1 && k <= 5 {
                row[6 + (k - 1)] = 1.0;
            }
            table[side_i][k] = row;
            k += 1;
        }
        side_i += 1;
    }
    table
};

/// Total L1d-resident LUT footprint in bytes (compile-time guarded <= 28 KiB).
pub const TOTAL_LUT_BYTES: usize = core::mem::size_of_val(&ENTITY_PACKED_LUT)
    + core::mem::size_of_val(&SKILL_PACKED_LUT)
    + core::mem::size_of_val(&CHAR_ELEM_LUT)
    + core::mem::size_of_val(&HISTORY_ROW_LUT)
    + core::mem::size_of_val(&NIBBLE_F32_LUT);

const _: () = assert!(TOTAL_LUT_BYTES <= 21 * 1024);

/// Hand slot index normalized by `INV_10`.
const HAND_SLOT_LUT: [f32; MAX_ENCODED_HANDS] = [
    0.0 * INV_10,
    1.0 * INV_10,
    2.0 * INV_10,
    3.0 * INV_10,
    4.0 * INV_10,
    5.0 * INV_10,
    6.0 * INV_10,
    7.0 * INV_10,
    8.0 * INV_10,
    9.0 * INV_10,
];

/// Branchless history token-ID namespace offset indexed by `entry.kind & 7`.
const HISTORY_ID_BASE: [i32; 8] = [
    0,
    SKILL_ID_BASE,
    ENTITY_ID_BASE,
    CHAR_ID_BASE,
    ENTITY_ID_BASE,
    0,
    0,
    0,
];

const ZERO_ROW: [f32; TOKEN_FEAT_DIM] = [0.0; TOKEN_FEAT_DIM];

#[inline(always)]
fn bit_f32(flags: u8, mask: u8) -> f32 {
    f32::from(u8::from((flags & mask) != 0))
}

#[inline(always)]
fn entity_packed(reg: &RegistryV2, is_v2_reg: bool, def_idx: u16) -> [u8; 10] {
    if is_v2_reg {
        ENTITY_PACKED_LUT[def_idx as usize]
    } else {
        pack_entity_const(reg, &reg.entities[def_idx as usize])
    }
}

#[inline(always)]
fn skill_packed(reg: &RegistryV2, is_v2_reg: bool, skill_idx: u16) -> u16 {
    if is_v2_reg {
        SKILL_PACKED_LUT[skill_idx as usize]
    } else {
        pack_skill_const(&reg.skills[skill_idx as usize])
    }
}

/// Encode full observation (`actor_obs`, `token_ids`, `char_equip_ids`, `critic_priv`, `bool` mask).
#[inline]
pub fn encode_observation(
    reg: &RegistryV2,
    game: &GameV2,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out: &mut [bool; ACTION_SPACE_SIZE],
) {
    let bits = game.legal_action_bits(reg);
    expand_bits_to_bool(bits, mask_out);
    encode_actor_features(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    encode_critic_priv(reg, &game.state, critic_priv_out);
}

/// Encode observation and write `f32` legal mask (`1.0`/`0.0`) directly for Burn tensor ingestion.
#[inline]
pub fn encode_observation_f32_mask(
    reg: &RegistryV2,
    game: &GameV2,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = game.legal_action_bits(reg);
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    encode_critic_priv(reg, &game.state, critic_priv_out);
    bits
}

/// Fast search-only encoder: omits `critic_priv_out` (unused by `forward_search` / SO-ISMCTS).
#[inline]
pub fn encode_actor_f32_mask(
    reg: &RegistryV2,
    game: &GameV2,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
    let bits = game.legal_action_bits(reg);
    expand_bits_to_f32(bits, mask_out_f32);
    encode_actor_features(
        reg,
        &game.state,
        game.history.as_slice(),
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
    bits
}

#[inline(always)]
pub fn expand_bits_to_bool(bits: u128, out: &mut [bool; ACTION_SPACE_SIZE]) {
    let lo = bits as u64;
    let hi = (bits >> 64) as u64;
    for (i, slot) in out[..64].iter_mut().enumerate() {
        *slot = ((lo >> i) & 1) != 0;
    }
    for (i, slot) in out[64..].iter_mut().enumerate() {
        *slot = ((hi >> i) & 1) != 0;
    }
}

#[inline(always)]
pub fn expand_bits_to_f32(bits: u128, out: &mut [f32; ACTION_SPACE_SIZE]) {
    let lo = bits as u64;
    let hi = (bits >> 64) as u64;
    for i in 0..16usize {
        let nib = ((lo >> (i * 4)) & 0xF) as usize;
        out[i * 4..i * 4 + 4].copy_from_slice(&NIBBLE_F32_LUT[nib]);
    }
    let rem_full = (ACTION_SPACE_SIZE - 64) / 4;
    for i in 0..rem_full {
        let nib = ((hi >> (i * 4)) & 0xF) as usize;
        let base = 64 + i * 4;
        out[base..base + 4].copy_from_slice(&NIBBLE_F32_LUT[nib]);
    }
    let tail_start = 64 + rem_full * 4;
    for (i, slot) in out[tail_start..].iter_mut().enumerate() {
        *slot = ((hi >> (rem_full * 4 + i)) & 1) as u32 as f32;
    }
}

#[inline(always)]
fn norm_var(v: i32) -> f32 {
    (v.clamp(-32, 32) as f32) * 0.25
}

#[inline(always)]
fn read_visible_var(vars: &[i32], vis_slot: u8) -> i32 {
    if vis_slot != 255 {
        vars.get(vis_slot as usize).copied().unwrap_or(0)
    } else {
        vars.first().copied().unwrap_or(0)
    }
}

#[inline(always)]
fn player_total_shield(reg: &RegistryV2, p: &PlayerStateV2, is_v2_reg: bool) -> i32 {
    let mut total = 0i32;
    for cs in p.combat_statuses.as_slice() {
        let pk = entity_packed(reg, is_v2_reg, cs.def_idx);
        if (pk[3] & EF_SHIELD) != 0 {
            total += read_visible_var(&cs.vars, pk[9]).max(0);
        }
    }
    if let Some(act_slot) = p.active_slot() {
        let act = &p.characters[act_slot];
        if act.alive {
            for ce in act.entities.as_slice() {
                let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
                if (pk[3] & EF_SHIELD) != 0 {
                    total += read_visible_var(&ce.vars, pk[9]).max(0);
                }
            }
        }
    }
    total
}

/// Single-source-of-truth public actor feature encoder shared directly by both training (`retaim-ai`)
/// and live server inference (`retaim-proto`) for 0.0 ULP bit-exact train-serve parity.
#[inline]
pub fn encode_actor_features(
    reg: &RegistryV2,
    state: &GameStateV2,
    history: &[HistoryEntry],
    legal_bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
) {
    let me = state.current_actor().unwrap_or(0) as usize;
    let opp = me ^ 1;
    let p_me = &state.players[me];
    let p_opp = &state.players[opp];
    let is_v2_reg = core::ptr::eq(reg.entities, REGISTRY_V2.entities);

    // ---- 1. Global features [0..48] (all 48 floats written directly, zero memset) ----
    actor_out[0] = state.round as f32 * INV_15;
    actor_out[1] = (state.phase as u8) as f32 * INV_5;
    let w_idx: usize = match state.waiting {
        WaitingV2::SwitchHands { .. } => 0,
        WaitingV2::ChooseActive { is_init: true, .. } => 1,
        WaitingV2::RerollDice { .. } => 2,
        WaitingV2::Action { .. } => 3,
        WaitingV2::ChooseActive { is_init: false, .. } => 4,
        WaitingV2::SelectCard { .. } | WaitingV2::SelectOption { .. } => 5,
        WaitingV2::GameOver => 6,
    };
    actor_out[2] = f32::from(u8::from(w_idx == 0));
    actor_out[3] = f32::from(u8::from(w_idx == 1));
    actor_out[4] = f32::from(u8::from(w_idx == 2));
    actor_out[5] = f32::from(u8::from(w_idx == 3));
    actor_out[6] = if w_idx == 4 {
        1.0
    } else if w_idx == 5 {
        -1.0
    } else {
        0.0
    };

    // Dice counts: [7..14] = Cryo..Dendro (lanes 1..=7), [14] = Omni (lane 0)
    for i in 0..7usize {
        actor_out[7 + i] = p_me.dice.count_lane(i + 1) as f32 * 0.125;
    }
    actor_out[14] = p_me.dice.count_lane(0) as f32 * 0.125;
    actor_out[15] = p_me.dice.total() as f32 * 0.0625;
    actor_out[16] = p_opp.dice.total() as f32 * 0.0625;
    actor_out[17] = p_me.hands.len() as f32 * INV_10;
    actor_out[18] = p_opp.hands.len() as f32 * INV_10;
    actor_out[19] = p_me.pile.len() as f32 * INV_30;
    actor_out[20] = p_opp.pile.len() as f32 * INV_30;
    actor_out[21] = f32::from(u8::from(p_me.declared_end));
    actor_out[22] = f32::from(u8::from(p_opp.declared_end));
    actor_out[23] = f32::from(u8::from(p_me.can_charged));
    actor_out[24] = f32::from(u8::from(p_me.legend_used));
    actor_out[25] = f32::from(u8::from(p_opp.legend_used));
    actor_out[26] = f32::from(u8::from(state.first_end_player == me as u8));
    actor_out[27] = f32::from(u8::from(state.first_end_player == opp as u8));
    actor_out[28] = p_me.alive_count() as f32 * INV_3;
    actor_out[29] = p_opp.alive_count() as f32 * INV_3;
    actor_out[30] = p_me.combat_statuses.len() as f32 * 0.125;
    actor_out[31] = p_opp.combat_statuses.len() as f32 * 0.125;

    actor_out[32] = f32::from(u8::from(p_me.plunging == PlungingKind::Eligible));
    actor_out[33] = f32::from(u8::from(p_me.plunging == PlungingKind::Consumed));
    actor_out[34] = f32::from(u8::from(p_opp.plunging == PlungingKind::Eligible));
    actor_out[35] = f32::from(u8::from(p_opp.plunging == PlungingKind::Consumed));

    let (me_lunar, opp_lunar) = if is_v2_reg {
        let mut ml = 0u8;
        let mut ol = 0u8;
        for ch in &p_me.characters {
            if usize::from(ch.def_idx) < NUM_V2_CHARS {
                ml |= CHAR_ELEM_LUT[ch.def_idx as usize] >> 4;
            }
        }
        for ch in &p_opp.characters {
            if usize::from(ch.def_idx) < NUM_V2_CHARS {
                ol |= CHAR_ELEM_LUT[ch.def_idx as usize] >> 4;
            }
        }
        (ml, ol)
    } else {
        (p_me.enabled_lunar_mask(reg), p_opp.enabled_lunar_mask(reg))
    };
    actor_out[36] = bit_f32(me_lunar, lunar_bit::ELECTRO_CHARGED);
    actor_out[37] = bit_f32(me_lunar, lunar_bit::BLOOM);
    actor_out[38] = bit_f32(me_lunar, lunar_bit::CRYSTALLIZE_HYDRO);
    actor_out[39] = bit_f32(opp_lunar, lunar_bit::ELECTRO_CHARGED);
    actor_out[40] = bit_f32(opp_lunar, lunar_bit::BLOOM);
    actor_out[41] = bit_f32(opp_lunar, lunar_bit::CRYSTALLIZE_HYDRO);

    actor_out[42] = player_total_shield(reg, p_me, is_v2_reg).min(64) as f32 * 0.125;
    actor_out[43] = player_total_shield(reg, p_opp, is_v2_reg).min(64) as f32 * 0.125;
    actor_out[44] = f32::from(u8::from(p_me.skip_next_turn));
    actor_out[45] = f32::from(u8::from(p_opp.skip_next_turn));
    actor_out[46] = f32::from(u8::from(p_me.has_defeated));
    actor_out[47] = f32::from(u8::from(p_opp.has_defeated));

    // ---- 2. Entity Tokens (64 x 16) + 24 Character Equipment Sidecar IDs ----
    encode_characters(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        MY_CHARS_TOK_START,
    );
    encode_characters(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        OPP_CHARS_TOK_START,
    );

    // 2b. My 10 hand cards [6..16]
    let my_hands = p_me.hands.as_slice();
    let n_hands = my_hands.len().min(MAX_ENCODED_HANDS);
    let has_attachments = !p_me.attachments.is_empty();
    let conductive_def = reg.common_defs.conductive;
    for (h, hc) in my_hands[..n_hands].iter().enumerate() {
        let tok = MY_HANDS_TOK_START + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(hc.def_idx);
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let flags = pk[3];
        let (cost_delta, no_tune, conductive) = if !has_attachments {
            (0i32, (pk[5] & EF2_DISABLE_TUNING) != 0, 0i32)
        } else {
            let (eff_cost, _, nt, _) =
                effective_card_cost(reg, state, me as u8, hc.uid, hc.def_idx);
            let mut cond = 0i32;
            for att in p_me.attachments.as_slice() {
                if att.host_uid == hc.uid && att.def_idx == conductive_def {
                    cond += att.layer;
                }
            }
            (
                i32::from(eff_cost.dice_total()) - i32::from(pk[0]),
                nt,
                cond,
            )
        };
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            pk[0] as f32 * INV_5,
            pk[1] as f32 * INV_3,
            pk[2] as f32 * INV_3,
            bit_f32(flags, EF_FAST),
            bit_f32(flags, EF_FOOD),
            pk[4] as f32 * INV_6,
            cost_delta as f32 * INV_3,
            HAND_SLOT_LUT[h],
            (pk[5] & EF2_ELEM_MASK) as f32 * INV_5,
            bit_f32(flags, EF_LEGEND),
            bit_f32(flags, EF_COST_MOD),
            bit_f32(flags, EF_DMG_MOD),
            conductive as f32 * 0.25,
            bit_f32(pk[5], EF2_OPP_TARGET),
            f32::from(u8::from(no_tune)),
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for h in n_hands..MAX_ENCODED_HANDS {
        let tok = MY_HANDS_TOK_START + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }

    // 2c. My active character's 4 skills [16..20]
    encode_active_skills(
        reg,
        p_me,
        legal_bits,
        is_v2_reg,
        actor_out,
        token_ids_out,
        ACTIVE_SKILLS_TOK_START,
    );

    // 2d. My 4 + Opp 4 summons [20..28]
    encode_summons(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_SUMMONS_TOK_START,
    );
    encode_summons(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_SUMMONS_TOK_START,
    );

    // 2e. My 4 + Opp 4 supports [28..36]
    encode_supports(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_SUPPORTS_TOK_START,
    );
    encode_supports(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_SUPPORTS_TOK_START,
    );

    // 2f. My 5 + Opp 5 combat statuses [36..46]
    encode_combat_statuses(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_COMBAT_STATUS_TOK_START,
    );
    encode_combat_statuses(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_COMBAT_STATUS_TOK_START,
    );

    // 2g. My 13 + Opp 13 unified character entities (statuses + equipment in trigger order) [46..72]
    encode_char_statuses(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_CHAR_STATUS_TOK_START,
    );
    encode_char_statuses(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_CHAR_STATUS_TOK_START,
    );

    // 2h. Recent 8 observable action history tokens [72..80]
    encode_history(
        history,
        me as u8,
        actor_out,
        token_ids_out,
        HISTORY_TOK_START,
    );
}

/// Encode permutation-invariant opponent privileged vector (`PRIVILEGED_DIM = 64`).
#[inline]
pub fn encode_critic_priv(
    reg: &RegistryV2,
    state: &GameStateV2,
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
) {
    critic_priv_out.fill(0.0);
    let opp = (state.current_actor().unwrap_or(0) as usize) ^ 1;
    let p_opp = &state.players[opp];
    let is_v2_reg = core::ptr::eq(reg.entities, REGISTRY_V2.entities);

    // [0..8]: Opponent's 8 dice counts (* 0.25): [0..7] Cryo..Dendro, [7] Omni
    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(7) {
        *slot = p_opp.dice.count_lane(i + 1) as f32 * 0.25;
    }
    critic_priv_out[7] = p_opp.dice.count_lane(0) as f32 * 0.25;

    // [8..24] + [32..64]: Order-invariant opponent hand bag + top-32 staple presence
    let mut cost_hist = [0u8; 4];
    let mut type_cnt = [0u8; 6];
    let mut mech_cnt = [0u8; 6];
    for hc in p_opp.hands.as_slice() {
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let eff_cost = usize::from(pk[0].min(3));
        cost_hist[eff_cost] += 1;

        match pk[4] {
            1 => type_cnt[0] += 1, // Event
            5 => type_cnt[1] += 1, // Support
            _ => type_cnt[2] += 1, // Equipment
        }
        let flags = pk[3];
        if (flags & EF_FOOD) != 0 {
            type_cnt[3] += 1;
        }
        if (flags & EF_FAST) != 0 {
            type_cnt[4] += 1;
        }
        if (flags & EF_LEGEND) != 0 {
            type_cnt[5] += 1;
        }
        if (flags & EF_END_PHASE) != 0 {
            mech_cnt[0] += 1;
        }
        if (flags & EF_COST_MOD) != 0 {
            mech_cnt[1] += 1;
        }
        if (flags & EF_SHIELD) != 0 {
            mech_cnt[2] += 1;
        }
        if (flags & EF_DMG_MOD) != 0 {
            mech_cnt[3] += 1;
        }
        if (pk[6] & LF_SWITCH_MOD) != 0 {
            mech_cnt[4] += 1;
        }
        if (pk[6] & LF_ONGOING) != 0 {
            mech_cnt[5] += 1;
        }

        let staple_idx = pk[7] as usize;
        if staple_idx < 32 {
            critic_priv_out[32 + staple_idx] = 1.0;
        }
    }

    for i in 0..4 {
        critic_priv_out[8 + i] = cost_hist[i] as f32 * 0.25;
    }
    for i in 0..6 {
        critic_priv_out[12 + i] = type_cnt[i] as f32 * 0.25;
    }
    for i in 0..6 {
        critic_priv_out[18 + i] = mech_cnt[i] as f32 * 0.25;
    }

    // [24..32]: Order-invariant opponent remaining pile summary (8 floats)
    let pile = p_opp.pile.as_slice();
    let plen = pile.len();
    if plen > 0 {
        let mut sum_cost = 0u32;
        let mut p_event = 0u32;
        let mut p_supp = 0u32;
        let mut p_equip = 0u32;
        let mut p_food = 0u32;
        let mut p_fast = 0u32;
        let mut p_ongoing = 0u32;
        for pc in pile {
            let pk = entity_packed(reg, is_v2_reg, pc.def_idx);
            sum_cost += u32::from(pk[0]);
            match pk[4] {
                1 => p_event += 1,
                5 => p_supp += 1,
                _ => p_equip += 1,
            }
            if (pk[3] & EF_FOOD) != 0 {
                p_food += 1;
            }
            if (pk[3] & EF_FAST) != 0 {
                p_fast += 1;
            }
            if (pk[6] & LF_ONGOING) != 0 {
                p_ongoing += 1;
            }
        }
        let inv_n = 1.0 / (plen as f32);
        critic_priv_out[24] = plen as f32 * INV_30;
        critic_priv_out[25] = (sum_cost as f32) * inv_n * INV_3;
        critic_priv_out[26] = (p_event as f32) * inv_n;
        critic_priv_out[27] = (p_supp as f32) * inv_n;
        critic_priv_out[28] = (p_equip as f32) * inv_n;
        critic_priv_out[29] = (p_food as f32) * inv_n;
        critic_priv_out[30] = (p_fast as f32) * inv_n;
        critic_priv_out[31] = (p_ongoing as f32) * inv_n;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_characters(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    for (slot, ch) in p.characters.iter().enumerate() {
        let tok = tok_start + slot;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let valid_def = usize::from(ch.def_idx) < reg.characters.len();
        token_ids_out[tok] = if valid_def {
            CHAR_ID_BASE + i32::from(ch.def_idx)
        } else {
            0
        };

        let mut eq_weapon = 0i32;
        let mut eq_artifact = 0i32;
        let mut eq_talent = 0i32;
        let mut eq_technique = 0i32;
        let mut is_satiated = false;
        let mut is_frozen = false;
        let mut status_cnt = 0u32;
        let mut nightsoul = 0i32;
        let mut bond = 0i32;

        for ce in ch.entities.as_slice() {
            let ed = &reg.entities[ce.def_idx as usize];
            if ed.kind == EntityKind::Equipment {
                let id = ENTITY_ID_BASE + i32::from(ce.def_idx);
                if (ed.tags & tag_bit::WEAPON) != 0 {
                    eq_weapon = id;
                } else if (ed.tags & tag_bit::ARTIFACT) != 0 {
                    eq_artifact = id;
                } else if (ed.tags & tag_bit::TECHNIQUE) != 0 {
                    eq_technique = id;
                } else {
                    eq_talent = id;
                }
            } else {
                status_cnt += 1;
                if ed.official_id == common_id::SATIATED {
                    is_satiated = true;
                }
                if ed.official_id == common_id::FROZEN || (ed.tags & tag_bit::DISABLE_SKILL) != 0 {
                    is_frozen = true;
                }
                if ed.official_id == common_id::BOND_OF_LIFE {
                    bond = ce.vars[0].max(0);
                }
                if (ed.tags & tag_bit::NIGHTSOULS_BLESSING) != 0 {
                    let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
                    nightsoul = read_visible_var(&ce.vars, pk[9]).max(0);
                }
            }
        }

        let eq_base = tok * 4;
        char_equip_ids_out[eq_base] = eq_weapon;
        char_equip_ids_out[eq_base + 1] = eq_artifact;
        char_equip_ids_out[eq_base + 2] = eq_talent;
        char_equip_ids_out[eq_base + 3] = eq_technique;

        let elem = if valid_def {
            if is_v2_reg {
                CHAR_ELEM_LUT[ch.def_idx as usize] & EF2_ELEM_MASK
            } else {
                tag_bit::element_from_tags(reg.characters[ch.def_idx as usize].tags) as u8
            }
        } else {
            0
        };
        let (disp_energy, disp_max_energy) =
            if valid_def && reg.characters[ch.def_idx as usize].special_energy_var != u8::MAX {
                let cdef = &reg.characters[ch.def_idx as usize];
                let mut se = 0i32;
                let mut extra_idx = 0usize;
                for vc in cdef.var_configs {
                    if is_core_char_var_id(vc.var_id) {
                        continue;
                    }
                    if vc.var_id == cdef.special_energy_var {
                        se = ch.extra_vars.get(extra_idx).copied().unwrap_or(0);
                        break;
                    }
                    extra_idx += 1;
                }
                (se, cdef.special_energy_max)
            } else {
                (ch.energy, ch.max_energy)
            };
        let aura = ch.aura as u8;
        let aura_norm = if aura == 113 { 8.0 } else { aura as f32 } * 0.125;

        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            f32::from(u8::from(ch.alive)),
            f32::from(u8::from(ch.uid == p.active_char_uid && ch.uid.is_some())),
            ch.hp as f32 * INV_12,
            ch.max_hp as f32 * INV_12,
            disp_energy as f32 * INV_3,
            disp_max_energy as f32 * INV_3,
            aura_norm,
            f32::from(u8::from(is_satiated)),
            f32::from(u8::from(is_frozen)),
            elem as f32 * 0.125,
            (u8::from(eq_weapon != 0)
                + u8::from(eq_artifact != 0)
                + u8::from(eq_talent != 0)
                + u8::from(eq_technique != 0)) as f32
                * 0.25,
            status_cnt as f32 * 0.25,
            norm_var(nightsoul),
            norm_var(bond),
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
}

#[inline]
fn encode_active_skills(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    legal_bits: u128,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let Some(act_slot) = p.active_slot() else {
        for s in 0..4usize {
            let tok = tok_start + s;
            token_ids_out[tok] = 0;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        }
        return;
    };
    let act = &p.characters[act_slot];
    let cdef = &reg.characters[act.def_idx as usize];
    let mut skill_slots = [INVALID_SKILL; 4];
    let mut n_innate = 0usize;
    for &si in cdef.declared_skills {
        let sk = &reg.skills[si as usize];
        if sk.trigger_on == TriggerOn::Initiative
            && sk.init_cfg.is_some_and(|ic| !ic.hidden)
            && n_innate < 4
        {
            skill_slots[n_innate] = si;
            n_innate += 1;
        }
    }

    for (s, &sidx) in skill_slots.iter().enumerate() {
        let tok = tok_start + s;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        if sidx == INVALID_SKILL {
            token_ids_out[tok] = 0;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
            continue;
        }
        token_ids_out[tok] = SKILL_ID_BASE + i32::from(sidx);
        let pk = skill_packed(reg, is_v2_reg, sidx);
        let dice_total = (pk & 0x7) as u8;
        let energy_cost = ((pk >> 3) & 0x7) as u8;
        let skind = ((pk >> 6) & 0x7) as u8;
        let flags = ((pk >> 9) & 0x3F) as u8;
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            dice_total as f32 * INV_5,
            energy_cost as f32 * INV_3,
            f32::from(u8::from(((legal_bits >> (3 + s)) & 1) != 0)),
            f32::from(u8::from(skind == SkillKind::Normal as u8)),
            f32::from(u8::from(skind == SkillKind::Elemental as u8)),
            f32::from(u8::from(skind == SkillKind::Burst as u8)),
            f32::from(u8::from(skind == SkillKind::Technique as u8)),
            bit_f32(flags, SKF_GAIN_ENERGY),
            bit_f32(flags, SKF_FAST),
            bit_f32(flags, SKF_SPECIAL_ENERGY),
            bit_f32(flags, SKF_ONCE_PER_ROUND),
            bit_f32(flags, SKF_ALWAYS_CHARGED),
            bit_f32(flags, SKF_ALWAYS_PLUNGING),
            (s as f32) * 0.25,
            f32::from(u8::from(act.alive)),
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
}

#[inline]
fn encode_summons(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let summons = p.summons.as_slice();
    for (i, sm) in summons.iter().take(MAX_SUMMONS).enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(sm.def_idx);
        let pk = entity_packed(reg, is_v2_reg, sm.def_idx);
        let vis = read_visible_var(&sm.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            norm_var(vis),
            (pk[5] & EF2_ELEM_MASK) as f32 * 0.125,
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[3], EF_SHIELD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[6], LF_SWITCH_MOD),
            norm_var(sm.vars[0]),
            norm_var(sm.vars[1]),
            (i as f32) * 0.25,
            0.0,
            0.0,
            0.0,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for i in summons.len().min(MAX_SUMMONS)..MAX_SUMMONS {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_supports(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let supports = p.supports.as_slice();
    for (i, sp) in supports.iter().take(MAX_SUPPORTS).enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(sp.def_idx);
        let pk = entity_packed(reg, is_v2_reg, sp.def_idx);
        let vis = read_visible_var(&sp.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            norm_var(vis),
            bit_f32(pk[6], LF_IS_PLACE),
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[6], LF_SWITCH_MOD),
            norm_var(sp.vars[0]),
            norm_var(sp.vars[1]),
            (i as f32) * 0.25,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for i in supports.len().min(MAX_SUPPORTS)..MAX_SUPPORTS {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_combat_statuses(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let statuses = p.combat_statuses.as_slice();
    let n = statuses.len().min(MAX_ENCODED_STATUSES_PER_SIDE);
    for (i, cs) in statuses[..n].iter().enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(cs.def_idx);
        let pk = entity_packed(reg, is_v2_reg, cs.def_idx);
        let vis = read_visible_var(&cs.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            norm_var(vis),
            bit_f32(pk[3], EF_SHIELD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[6], LF_SWITCH_MOD),
            bit_f32(pk[6], LF_HAS_DURATION),
            (pk[5] & EF2_ELEM_MASK) as f32 * 0.125,
            norm_var(cs.vars[0]),
            norm_var(cs.vars[1]),
            (i as f32) * INV_5,
            0.0,
            0.0,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for i in n..MAX_ENCODED_STATUSES_PER_SIDE {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_char_statuses(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let side = if is_me { 1.0 } else { -1.0 };
    let act_slot = p.active_slot().unwrap_or(0);
    let mut written = 0usize;
    let slot_order = [
        act_slot,
        (act_slot + 1) % MAX_CHARS,
        (act_slot + 2) % MAX_CHARS,
    ];
    'outer: for s in slot_order {
        let ch = &p.characters[s];
        let is_act = f32::from(u8::from(ch.uid == p.active_char_uid && ch.uid.is_some()));
        for (ent_idx, ce) in ch.entities.as_slice().iter().enumerate() {
            let ed = &reg.entities[ce.def_idx as usize];
            if written >= MAX_ENCODED_CHAR_ENTITIES_PER_SIDE {
                break 'outer;
            }
            let tok = tok_start + written;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            token_ids_out[tok] = ENTITY_ID_BASE + i32::from(ce.def_idx);
            let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
            let vis = read_visible_var(&ce.vars, pk[9]);
            let is_equip = f32::from(u8::from(ed.kind == EntityKind::Equipment));
            let row: [f32; TOKEN_FEAT_DIM] = [
                1.0,
                side,
                norm_var(vis),
                bit_f32(pk[3], EF_SHIELD),
                bit_f32(pk[3], EF_DMG_MOD),
                bit_f32(pk[3], EF_COST_MOD),
                bit_f32(pk[3], EF_END_PHASE),
                bit_f32(pk[3], EF_NIGHTSOUL),
                bit_f32(pk[6], LF_DISABLE_SKILL),
                bit_f32(pk[6], LF_PREPARED_SKILL),
                bit_f32(pk[6], LF_AFTER_SKILL),
                (s as f32) * INV_3,
                is_act,
                norm_var(ce.vars[0]),
                (ent_idx as f32) * INV_12,
                is_equip,
            ];
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
            written += 1;
        }
    }
    for i in written..MAX_ENCODED_CHAR_ENTITIES_PER_SIDE {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_history(
    history: &[HistoryEntry],
    me: u8,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let n = history.len().min(MAX_HISTORY);
    for (i, h) in history[..n].iter().enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        let is_me = usize::from(h.actor == me);
        let k = usize::from(h.kind.min(5));
        let mut row = HISTORY_ROW_LUT[is_me][k];
        row[3] = (h.param as f32) * 0.25;
        row[4] = (h.dice_spent as f32) * INV_5;
        row[5] = (i as f32) * 0.125;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
        let id_base = HISTORY_ID_BASE[(h.kind & 7) as usize];
        let masked_opp_tune =
            h.kind == crate::v2::rl::history_kind::ELEMENTAL_TUNING && h.actor != me;
        token_ids_out[tok] = if !masked_opp_tune && id_base != 0 && h.def_idx != INVALID_DEF {
            id_base + i32::from(h.def_idx)
        } else {
            0
        };
    }
    for i in n..MAX_HISTORY {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck_pool::DeckPool;
    use crate::v2::state::GameConfigV2;

    #[test]
    fn lut_footprint_and_token_ids_stay_strictly_within_vocab_and_l1d() {
        const { assert!(TOTAL_LUT_BYTES <= 28 * 1024) };
        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            77,
        )
        .unwrap();

        let mut actor = [0.0f32; ACTOR_OBS_DIM];
        let mut tids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        let mut priv_buf = [0.0f32; PRIVILEGED_DIM];
        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
        let bits = encode_observation_f32_mask(
            &REGISTRY_V2,
            &game,
            &mut actor,
            &mut tids,
            &mut eq,
            &mut priv_buf,
            &mut mask,
        );
        assert_ne!(bits, 0);
        assert!(actor.iter().all(|x| x.is_finite()));
        assert!(priv_buf.iter().all(|x| x.is_finite()));
        assert!(tids.iter().all(|&id| (0..VOCAB_SIZE as i32).contains(&id)));
        assert!(eq.iter().all(|&id| (0..VOCAB_SIZE as i32).contains(&id)));
    }

    #[test]
    fn hand_opp_target_flag_routes_dual_bank_pointer_accurately() {
        // Send Off (332013) & Aedon (116121) target opponent zones; food/weapons/supports target own side.
        for oid in [332013u32, 116121u32] {
            let didx = REGISTRY_V2
                .find_entity(oid)
                .expect("opp-target card exists");
            assert_ne!(
                ENTITY_PACKED_LUT[didx as usize][5] & EF2_OPP_TARGET,
                0,
                "card {oid} must set EF2_OPP_TARGET"
            );
        }
        for oid in [311101u32, 322001u32, 333006u32, 332004u32] {
            let didx = REGISTRY_V2.find_entity(oid).expect("self-side card exists");
            assert_eq!(
                ENTITY_PACKED_LUT[didx as usize][5] & EF2_OPP_TARGET,
                0,
                "card {oid} must NOT set EF2_OPP_TARGET"
            );
        }
    }

    #[test]
    fn four_skill_char_and_technique_do_not_collide() {
        use crate::action::{IDX_SKILL_BASE, IDX_TECHNIQUE};
        use crate::v2::state::{CharEntityInst, DicePoolV2};
        use crate::v2::types::{EntryStatusKind, PhaseKind, Uid};

        // Ganyu (1101) has 4 visible innate skills + equipped Technique (e.g. 313001 Koholasaurus)
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2 {
                always_omni: true,
                ..GameConfigV2::default()
            },
            99,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.stack.clear();
        let ganyu_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].active_char_uid = ganyu_uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[0].characters[0].energy = 3;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 10);
        let tech_def = REGISTRY_V2
            .entities
            .iter()
            .position(|e| e.technique_skill != INVALID_SKILL)
            .expect("technique exists") as u16;
        game.state.players[0].characters[0]
            .entities
            .push(CharEntityInst {
                uid: Uid(999),
                def_idx: tech_def,
                entry_status: EntryStatusKind::Settled,
                vars: [2, 0, 0],
            });

        let bits = game.legal_action_bits(&REGISTRY_V2);
        // All 4 innate Ganyu skills (indices 3..=6) AND Technique (index 109) must be simultaneously legal!
        for s in 0..4 {
            assert_ne!(
                (bits >> (IDX_SKILL_BASE + s)) & 1,
                0,
                "Ganyu innate skill slot {s} must remain legal"
            );
        }
        assert_ne!(
            (bits >> IDX_TECHNIQUE) & 1,
            0,
            "Technique must map to dedicated IDX_TECHNIQUE (109)"
        );

        let mut actor = [0.0f32; ACTOR_OBS_DIM];
        let mut tids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            &[],
            bits,
            &mut actor,
            &mut tids,
            &mut eq,
        );
        // Active skill token slot 3 must stay Ganyu's Burst, NOT overwritten by Technique!
        let ganyu_def = REGISTRY_V2.find_char(1101).unwrap();
        let visible_skills: Vec<u16> = REGISTRY_V2.characters[ganyu_def as usize]
            .declared_skills
            .iter()
            .copied()
            .filter(|&si| {
                let sk = &REGISTRY_V2.skills[si as usize];
                sk.trigger_on == TriggerOn::Initiative && sk.init_cfg.is_some_and(|ic| !ic.hidden)
            })
            .collect();
        assert_eq!(visible_skills.len(), 4);
        assert_eq!(
            tids[ACTIVE_SKILLS_TOK_START + 3],
            SKILL_ID_BASE + i32::from(visible_skills[3])
        );
        assert_eq!(eq[3], ENTITY_ID_BASE + i32::from(tech_def));
    }

    #[test]
    fn combat_status_large_vars_stay_f16_safe() {
        use crate::v2::state::CombatStatusInst;
        use crate::v2::types::{EntryStatusKind, Uid};

        let pool = DeckPool::builtin_meta();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            88,
        )
        .unwrap();
        let status_def = REGISTRY_V2
            .entities
            .iter()
            .position(|e| e.kind == EntityKind::Status)
            .expect("status entity exists") as u16;
        game.state.players[0]
            .combat_statuses
            .push(CombatStatusInst {
                uid: Uid(998),
                def_idx: status_def,
                entry_status: EntryStatusKind::Settled,
                vars: [312008, 322006, 0, 0, 0, 0],
            });

        let mut actor = [0.0f32; ACTOR_OBS_DIM];
        let mut tids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        let mut priv_buf = [0.0f32; PRIVILEGED_DIM];
        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
        encode_observation_f32_mask(
            &REGISTRY_V2,
            &game,
            &mut actor,
            &mut tids,
            &mut eq,
            &mut priv_buf,
            &mut mask,
        );
        assert!(actor.iter().all(|v| v.is_finite() && v.abs() <= 16.0));
    }

    #[test]
    fn unified_char_entities_preserve_trigger_order_equipment_vars_and_capacity() {
        use crate::v2::state::CharEntityInst;
        use crate::v2::types::{EntryStatusKind, Uid};

        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            123,
        )
        .unwrap();
        let status_def = REGISTRY_V2
            .entities
            .iter()
            .position(|e| e.kind == EntityKind::Status)
            .expect("status exists") as u16;
        let equip_def = REGISTRY_V2
            .entities
            .iter()
            .position(|e| e.kind == EntityKind::Equipment)
            .expect("equipment exists") as u16;

        game.state.players[0].active_char_uid = game.state.players[0].characters[1].uid;
        let c1 = &mut game.state.players[0].characters[1].entities;
        c1.clear();
        c1.push(CharEntityInst {
            uid: Uid(101),
            def_idx: status_def,
            entry_status: EntryStatusKind::Settled,
            vars: [1, 0, 0],
        });
        c1.push(CharEntityInst {
            uid: Uid(102),
            def_idx: equip_def,
            entry_status: EntryStatusKind::Settled,
            vars: [2, 1, 0],
        });
        c1.push(CharEntityInst {
            uid: Uid(103),
            def_idx: status_def,
            entry_status: EntryStatusKind::Settled,
            vars: [3, 0, 0],
        });
        c1.push(CharEntityInst {
            uid: Uid(104),
            def_idx: equip_def,
            entry_status: EntryStatusKind::Settled,
            vars: [4, 0, 0],
        });

        let c2 = &mut game.state.players[0].characters[2].entities;
        c2.clear();
        for k in 0..5u16 {
            c2.push(CharEntityInst {
                uid: Uid(200 + k),
                def_idx: status_def,
                entry_status: EntryStatusKind::Settled,
                vars: [1, 0, 0],
            });
        }
        game.state.players[0].characters[0].entities.clear();

        let mut actor = [0.0f32; ACTOR_OBS_DIM];
        let mut tids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            &[],
            0,
            &mut actor,
            &mut tids,
            &mut eq,
        );

        let st_id = ENTITY_ID_BASE + i32::from(status_def);
        let eq_id = ENTITY_ID_BASE + i32::from(equip_def);
        let expected = [
            st_id, eq_id, st_id, eq_id, st_id, st_id, st_id, st_id, st_id,
        ];
        assert_eq!(
            &tids[MY_CHAR_STATUS_TOK_START..MY_CHAR_STATUS_TOK_START + 9],
            &expected
        );
        assert_eq!(tids[MY_CHAR_STATUS_TOK_START + 9], 0);

        for i in 0..4usize {
            let base = GLOBAL_FEAT_DIM + (MY_CHAR_STATUS_TOK_START + i) * TOKEN_FEAT_DIM;
            let expected_is_eq = if i % 2 == 1 { 1.0 } else { 0.0 };
            assert_eq!(actor[base + 15], expected_is_eq, "is_equipment at slot {i}");
            assert!(
                (actor[base + 14] - (i as f32) * INV_12).abs() < 1e-6,
                "trigger order at slot {i}"
            );
            assert!(actor[base + 13] > 0.0, "vars[0] preserved at slot {i}");
        }
        let eq1_base = GLOBAL_FEAT_DIM + (MY_CHAR_STATUS_TOK_START + 1) * TOKEN_FEAT_DIM;
        let eq2_base = GLOBAL_FEAT_DIM + (MY_CHAR_STATUS_TOK_START + 3) * TOKEN_FEAT_DIM;
        assert!(actor[eq2_base + 13] > actor[eq1_base + 13]);
    }
}
