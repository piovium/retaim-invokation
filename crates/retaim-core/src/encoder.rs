// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// SOTA v9.0 Zero-Allocation L1d-Resident Packed LUT Observation Encoder (~20.3 KiB CPU LUTs)
// over `v2::RegistryV2` + `v2::GameStateV2` for the `Compact Core 32 + Context 64` Hybrid
// Transformer, 5-bank Card x Target Pointer (`target_bank 0..=5`), HL-Gauss Oracle Critic,
// and 32 universal functional threat buckets.
//
// Outputs:
// - `actor_obs`:      [f32; ACTOR_OBS_DIM]      (2448 = 144 globals + 96 x 24 entity tokens)
// - `token_ids`:      [i32; NUM_ENTITY_TOKENS]  (96 dense engine IDs in 0..DENSE_VOCAB_SIZE; remapped on GPU to 0..8192)
// - `char_equip_ids`: [i32; CHAR_EQUIP_SLOTS]   (24 = 6 chars x [weapon, artifact, talent, technique])
// - `critic_priv`:    [f32; PRIVILEGED_DIM]     (64 permutation-invariant opponent belief targets)
// - `action_mask`:    [bool; ACTION_SPACE_SIZE] or [f32; ACTION_SPACE_SIZE] (122 actions)
//
// Hard-Reject Parity Guardrails (0.0 ULP wire parity vs `genius-invokation` `io.ts` & `proto/*.proto`):
// - NEVER encodes `ExtensionsState::non_initial_played[opp]` (`50311308[opp]`).
// - NEVER encodes raw non-visible `vars[1..2]` on non-character board entities.
// - NEVER encodes hand `vars`.
// - NEVER encodes `WaitingV2::SelectCard.kind`.
// - NEVER encodes `RerollDice.remaining`.

use crate::action::{ACTION_SPACE_SIZE, IDX_PLAY_BASE, IDX_TUNE_BASE, PLAY_TARGETS_PER_CARD};
use crate::v2::defs::{BuiltinSkill, EntityDefV2, RegistryV2, SkillDefV2, ent_flag, target_bank};
use crate::v2::game::GameV2;
use crate::v2::generated::meta::{
    VAR_ATK, VAR_COUNT, VAR_DAMAGEVALUE, VAR_DRAWNCARD, VAR_DURATION, VAR_EFFECT,
    VAR_EXTRAMAXHEALTH, VAR_FEROCITY, VAR_HEALEDPTS, VAR_HINTICON, VAR_NIGHTSOUL, VAR_PLAYEDCARD,
    VAR_SHIELD, VAR_SUMMONS, VAR_SUPPORTS, VAR_USAGE, VAR_USAGEPERROUND, VAR_USAGEPERROUND1,
    VAR_USAGEPERROUND2,
};
use crate::v2::generated::registry::REGISTRY_V2;
use crate::v2::primitives::{effective_card_cost, is_core_char_var_id};
use crate::v2::rl::{HistoryEntry, MAX_HISTORY};
use crate::v2::state::{
    GameStateV2, MAX_CHARS, MAX_SUMMONS, MAX_SUPPORTS, PlayerStateV2, WaitingV2,
};
use crate::v2::types::{
    DiceKind, EntityKind, INVALID_DEF, INVALID_SKILL, MODIFY_ACTION_BITS, PhaseKind, PlungingKind,
    SkillKind, TriggerOn, common_id, lunar_bit, tag_bit,
};

pub use crate::generated_schema::{
    ACTIVE_SKILLS_TOK_START, ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, CONTEXT_TOKENS, CORE_TOKENS,
    CRITIC_OBS_DIM, DENSE_VOCAB_SIZE, GLOBAL_CLS_TOK_IDX, GLOBAL_FEAT_DIM, HAND_BANK_FEAT_END,
    HAND_BANK_FEAT_START, HISTORY_TOK_START, MY_CHAR_STATUS_TOK_START, MY_CHARS_TOK_START,
    MY_COMBAT_STATUS_TOK_START, MY_DECK_TOK_IDX, MY_HANDS_TOK_START, MY_SUMMONS_TOK_START,
    MY_SUPPORTS_TOK_START, NUM_ENTITY_TOKENS, OPP_ACTIVE_SKILLS_TOK_START,
    OPP_CHAR_STATUS_TOK_START, OPP_CHARS_TOK_START, OPP_COMBAT_STATUS_TOK_START, OPP_DECK_TOK_IDX,
    OPP_KNOWN_HAND_TOK_START, OPP_SUMMONS_TOK_START, OPP_SUPPORTS_TOK_START, PRIVILEGED_DIM,
    REGISTER_TOK_IDX, SELECT_CANDS_TOK_START, TOKEN_FEAT_DIM,
};
pub use crate::v2::generated::vocab::{
    STATIC_SEM_DIM, VOCAB_ACTIVE_LEN, VOCAB_HASH, VOCAB_PREFIX_HASH, VOCAB_SIZE,
    build_dense_to_vocab_lut, build_static_sem_table, compute_vocab_prefix_hash,
};

const MODIFY_DAMAGE_BITS: u64 = TriggerOn::ModifyDamage0.bit()
    | TriggerOn::ModifyDamage1.bit()
    | TriggerOn::ModifyDamage2.bit()
    | TriggerOn::ModifyDamage3.bit();

pub(crate) const NUM_V2_CHARS: usize = REGISTRY_V2.characters.len();
pub(crate) const NUM_V2_ENTITIES: usize = REGISTRY_V2.entities.len();
const NUM_V2_SKILLS: usize = REGISTRY_V2.skills.len();

pub const MAX_ENCODED_HANDS: usize = 10;
pub const OPP_HAND_SLOTS: usize = MAX_ENCODED_HANDS;
pub const MAX_ACTIVE_SKILLS: usize = 5;
pub const MAX_OPP_ACTIVE_SKILLS: usize = 4;
pub const MAX_SELECT_CANDS: usize = 5;
pub const MAX_ENCODED_STATUSES_PER_SIDE: usize = 8;
pub const MAX_ENCODED_CHAR_ENTITIES_PER_SIDE: usize =
    crate::generated_schema::MY_CHAR_STATUS_TOK_LEN;
pub const MAX_OPP_KNOWN_HAND: usize = 4;
pub const MY_DECK_SLOTS: usize = 30;
pub const NUM_THREAT_BUCKETS: usize = 32;

/// Exact `[96, 3]` `(prio_side, zone_prio, fifo)` table shared by Burn `model_v9`,
/// native Metal `model_v9`, and PyTorch `model_v9.py::_build_bus96_prio_feat`.
pub const fn build_bus96_prio_feat() -> [f32; NUM_ENTITY_TOKENS * 3] {
    let mut out = [0.0f32; NUM_ENTITY_TOKENS * 3];
    const fn fill(
        out: &mut [f32; NUM_ENTITY_TOKENS * 3],
        start: usize,
        len: usize,
        side: f32,
        zone_prio: f32,
        fifo: bool,
    ) {
        let mut i = 0;
        while i < len {
            let base = (start + i) * 3;
            out[base] = side;
            out[base + 1] = zone_prio;
            out[base + 2] = if fifo && len > 1 {
                (i as f32) / ((len - 1) as f32)
            } else {
                0.0
            };
            i += 1;
        }
    }
    fill(&mut out, MY_CHARS_TOK_START, MAX_CHARS, 1.0, 1.0, true);
    fill(&mut out, OPP_CHARS_TOK_START, MAX_CHARS, -1.0, 1.0, true);
    fill(
        &mut out,
        MY_HANDS_TOK_START,
        MAX_ENCODED_HANDS,
        1.0,
        0.3,
        true,
    );
    fill(
        &mut out,
        ACTIVE_SKILLS_TOK_START,
        MAX_ACTIVE_SKILLS,
        1.0,
        0.9,
        true,
    );
    fill(
        &mut out,
        MY_SUPPORTS_TOK_START,
        MAX_SUPPORTS,
        1.0,
        0.6,
        true,
    );
    fill(
        &mut out,
        OPP_SUMMONS_TOK_START,
        MAX_SUMMONS,
        -1.0,
        0.5,
        true,
    );
    fill(&mut out, GLOBAL_CLS_TOK_IDX, 1, 0.0, 0.0, false);
    fill(&mut out, MY_DECK_TOK_IDX, 1, 1.0, 0.1, false);
    fill(&mut out, REGISTER_TOK_IDX, 1, 0.0, 0.0, false);
    fill(
        &mut out,
        SELECT_CANDS_TOK_START,
        MAX_SELECT_CANDS,
        1.0,
        0.2,
        true,
    );
    fill(&mut out, MY_SUMMONS_TOK_START, MAX_SUMMONS, 1.0, 0.5, true);
    fill(&mut out, OPP_SUPPORTS_TOK_START, 4, -1.0, 0.6, true);
    fill(&mut out, OPP_ACTIVE_SKILLS_TOK_START, 4, -1.0, 0.85, true);
    fill(&mut out, MY_COMBAT_STATUS_TOK_START, 8, 1.0, 0.75, true);
    fill(&mut out, OPP_COMBAT_STATUS_TOK_START, 8, -1.0, 0.75, true);
    fill(&mut out, MY_CHAR_STATUS_TOK_START, 6, 1.0, 0.7, true);
    fill(&mut out, OPP_CHAR_STATUS_TOK_START, 6, -1.0, 0.7, true);
    fill(&mut out, OPP_KNOWN_HAND_TOK_START, 4, -1.0, 0.25, true);
    fill(&mut out, HISTORY_TOK_START, 14, 0.0, -0.2, true);
    fill(&mut out, OPP_DECK_TOK_IDX, 1, -1.0, 0.1, false);
    out
}

/// Compile-time SSOT `[96, 3]` priority feature table for `FullBus96Pass`.
pub const BUS96_PRIO_FEAT: [f32; NUM_ENTITY_TOKENS * 3] = build_bus96_prio_feat();

/// Compile-time layout assertions (exact zero-overlap Core 32 + Context 64 partition).
const _: () = assert!(MY_CHARS_TOK_START + MAX_CHARS == OPP_CHARS_TOK_START);
const _: () = assert!(OPP_CHARS_TOK_START + MAX_CHARS == MY_HANDS_TOK_START);
const _: () = assert!(MY_HANDS_TOK_START + MAX_ENCODED_HANDS == ACTIVE_SKILLS_TOK_START);
const _: () = assert!(ACTIVE_SKILLS_TOK_START + MAX_ACTIVE_SKILLS == MY_SUPPORTS_TOK_START);
const _: () = assert!(MY_SUPPORTS_TOK_START + MAX_SUPPORTS == OPP_SUMMONS_TOK_START);
const _: () = assert!(OPP_SUMMONS_TOK_START + MAX_SUMMONS == GLOBAL_CLS_TOK_IDX);
const _: () = assert!(GLOBAL_CLS_TOK_IDX + 1 == MY_DECK_TOK_IDX);
const _: () = assert!(MY_DECK_TOK_IDX + 1 == REGISTER_TOK_IDX);
const _: () = assert!(REGISTER_TOK_IDX + 1 == CORE_TOKENS);
const _: () = assert!(CORE_TOKENS == SELECT_CANDS_TOK_START);
const _: () = assert!(SELECT_CANDS_TOK_START + MAX_SELECT_CANDS == MY_SUMMONS_TOK_START);
const _: () = assert!(MY_SUMMONS_TOK_START + MAX_SUMMONS == OPP_SUPPORTS_TOK_START);
const _: () = assert!(OPP_SUPPORTS_TOK_START + MAX_SUPPORTS == OPP_ACTIVE_SKILLS_TOK_START);
const _: () =
    assert!(OPP_ACTIVE_SKILLS_TOK_START + MAX_OPP_ACTIVE_SKILLS == MY_COMBAT_STATUS_TOK_START);
const _: () = assert!(
    MY_COMBAT_STATUS_TOK_START + MAX_ENCODED_STATUSES_PER_SIDE == OPP_COMBAT_STATUS_TOK_START
);
const _: () = assert!(
    OPP_COMBAT_STATUS_TOK_START + MAX_ENCODED_STATUSES_PER_SIDE == MY_CHAR_STATUS_TOK_START
);
const _: () = assert!(
    MY_CHAR_STATUS_TOK_START + MAX_ENCODED_CHAR_ENTITIES_PER_SIDE == OPP_CHAR_STATUS_TOK_START
);
const _: () = assert!(
    OPP_CHAR_STATUS_TOK_START + MAX_ENCODED_CHAR_ENTITIES_PER_SIDE == OPP_KNOWN_HAND_TOK_START
);
const _: () = assert!(OPP_KNOWN_HAND_TOK_START + MAX_OPP_KNOWN_HAND == HISTORY_TOK_START);
const _: () = assert!(HISTORY_TOK_START + MAX_HISTORY == OPP_DECK_TOK_IDX);
const _: () = assert!(OPP_DECK_TOK_IDX + 1 == NUM_ENTITY_TOKENS);

/// Dense CPU embedding namespace bases.
pub const CHAR_ID_BASE: i32 = 1;
pub const ENTITY_ID_BASE: i32 = 200;
pub const CARD_ID_BASE: i32 = ENTITY_ID_BASE;
pub const SUMMON_ID_BASE: i32 = ENTITY_ID_BASE;
pub const STATUS_ID_BASE: i32 = ENTITY_ID_BASE;
pub const SKILL_ID_BASE: i32 = 1600;

/// Compile-time namespace guardrails: prevent silent dense ID collisions as GI adds entities.
const _: () = assert!(CHAR_ID_BASE as usize + NUM_V2_CHARS < ENTITY_ID_BASE as usize);
const _: () = assert!(ENTITY_ID_BASE as usize + NUM_V2_ENTITIES < SKILL_ID_BASE as usize);
const _: () = assert!(SKILL_ID_BASE as usize + NUM_V2_SKILLS < DENSE_VOCAB_SIZE);
const _: () = assert!(DENSE_VOCAB_SIZE <= VOCAB_SIZE);
const _: () = assert!(ACTOR_OBS_DIM == 2448);
const _: () = assert!(PRIVILEGED_DIM == 64);

// Reciprocal constants to avoid IEEE-754 non-power-of-two `divss` instructions in hot encoding loops.
pub(crate) const INV_3: f32 = 1.0 / 3.0;
pub(crate) const INV_5: f32 = 1.0 / 5.0;
pub(crate) const INV_6: f32 = 1.0 / 6.0;
pub(crate) const INV_10: f32 = 1.0 / 10.0;
const INV_11: f32 = 1.0 / 11.0;
pub(crate) const INV_12: f32 = 1.0 / 12.0;
const INV_14: f32 = 1.0 / 14.0;
const INV_15: f32 = 1.0 / 15.0;
pub(crate) const INV_30: f32 = 1.0 / 30.0;

// Packed entity flag bits (`ENTITY_PACKED_LUT[i][3]`)
pub(crate) const EF_FAST: u8 = 1 << 0;
pub(crate) const EF_FOOD: u8 = 1 << 1;
pub(crate) const EF_LEGEND: u8 = 1 << 2;
pub(crate) const EF_SHIELD: u8 = 1 << 3;
pub(crate) const EF_END_PHASE: u8 = 1 << 4;
pub(crate) const EF_COST_MOD: u8 = 1 << 5;
pub(crate) const EF_DMG_MOD: u8 = 1 << 6;
const EF_NIGHTSOUL: u8 = 1 << 7;

// Packed entity secondary flag bits (`ENTITY_PACKED_LUT[i][6]`)
const LF_AFTER_SKILL: u8 = 1 << 0;
pub(crate) const LF_SWITCH_MOD: u8 = 1 << 1;
const LF_DISABLE_SKILL: u8 = 1 << 2;
const LF_PREPARED_SKILL: u8 = 1 << 3;
pub(crate) const LF_ONGOING: u8 = 1 << 4;
const LF_IS_PLACE: u8 = 1 << 5;
const LF_HAS_USAGE: u8 = 1 << 6;
const LF_HAS_DURATION: u8 = 1 << 7;

// Packed byte `[4]`: low nibble = kind_bucket (0..=9), upper nibble = target_bank (0..=5)
pub(crate) const KIND_MASK: u8 = 0x0F;
const BANK_SHIFT: u8 = 4;

// Reclaimed packed entity metadata bits (`ENTITY_PACKED_LUT[i][8]`)
pub const PK8_IS_ZERO_VAR_STATIC_EQUIP: u8 = 1 << 0;
pub const PK8_DECK_LEGAL: u8 = 1 << 1;
pub const PK8_IS_WEAPON: u8 = 1 << 2;
pub const PK8_IS_ARTIFACT: u8 = 1 << 3;
pub const PK8_IS_TALENT: u8 = 1 << 4;
pub const PK8_IS_TECHNIQUE: u8 = 1 << 5;
pub const PK8_IS_BLESSING: u8 = 1 << 6;
pub const PK8_IS_RESONANCE: u8 = 1 << 7;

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

/// Return packed `pk[8]` metadata byte (`PK8_*`) for entity `def_idx`.
#[inline]
pub fn entity_pk8(reg: &RegistryV2, def_idx: u16) -> u8 {
    if core::ptr::eq(reg.entities, REGISTRY_V2.entities) {
        ENTITY_PACKED_LUT
            .get(def_idx as usize)
            .map_or(0, |pk| pk[8])
    } else {
        reg.entities
            .get(def_idx as usize)
            .map_or(0, |ed| pack_entity_const(reg, ed)[8])
    }
}

/// Return universal functional threat bucket `0..32` for obtainable card `def_idx`, else `None`.
#[inline]
pub fn threat_bucket_for_def(reg: &RegistryV2, def_idx: u16) -> Option<usize> {
    let idx = if core::ptr::eq(reg.entities, REGISTRY_V2.entities) {
        ENTITY_PACKED_LUT.get(def_idx as usize)?[7]
    } else {
        let ed = reg.entities.get(def_idx as usize)?;
        pack_entity_const(reg, ed)[7]
    };
    (idx < NUM_THREAT_BUCKETS as u8).then_some(idx as usize)
}

/// Backwards-compatible alias returning universal functional threat bucket `0..32`.
#[inline]
pub fn staple_index_for_def(reg: &RegistryV2, def_idx: u16) -> Option<usize> {
    threat_bucket_for_def(reg, def_idx)
}

/// Return compiled 5-bank `target_bank` (`0..=5`) for entity `def_idx`.
#[inline]
pub fn entity_target_bank(reg: &RegistryV2, def_idx: u16) -> u8 {
    if core::ptr::eq(reg.entities, REGISTRY_V2.entities) {
        ENTITY_PACKED_LUT
            .get(def_idx as usize)
            .map_or(target_bank::NONE, |pk| (pk[4] >> BANK_SHIFT) & 0x07)
    } else {
        reg.entities
            .get(def_idx as usize)
            .map_or(target_bank::NONE, |ed| ed.target_bank)
    }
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

    let mut vis_slot = 255u8;
    let mut vi = 0;
    while vi < ed.var_configs.len() {
        let vc = ed.var_configs[vi];
        if vc.var_id == ed.visible_var && ed.visible_var != u8::MAX && vis_slot == 255 {
            vis_slot = vi as u8;
        }
        if vc.var_id == VAR_USAGE || vc.var_id == VAR_SHIELD {
            lf |= LF_HAS_USAGE;
        }
        if vc.var_id == VAR_DURATION {
            lf |= LF_HAS_DURATION;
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

    let bank = ed.target_bank & 0x07;
    let kind_and_bank = (kind_bucket & KIND_MASK) | (bank << BANK_SHIFT);

    let mut elem_and_ext = (tag_bit::element_from_tags(ed.tags) as u8) & EF2_ELEM_MASK;
    if (ed.flags & ent_flag::OPP_TARGET) != 0 {
        elem_and_ext |= EF2_OPP_TARGET;
    }
    if (ed.flags & ent_flag::DISABLE_TUNING) != 0 {
        elem_and_ext |= EF2_DISABLE_TUNING;
    }
    let threat_bucket = if (ed.flags & ent_flag::DECK_LEGAL) != 0 {
        ed.threat_bucket
    } else {
        255
    };
    let mut pk8 = 0u8;
    if matches!(ed.kind, EntityKind::Equipment) && ed.var_configs.is_empty() {
        pk8 |= PK8_IS_ZERO_VAR_STATIC_EQUIP;
    }
    if (ed.flags & ent_flag::DECK_LEGAL) != 0 {
        pk8 |= PK8_DECK_LEGAL;
    }
    if (ed.tags & tag_bit::WEAPON) != 0 {
        pk8 |= PK8_IS_WEAPON;
    }
    if (ed.tags & tag_bit::ARTIFACT) != 0 {
        pk8 |= PK8_IS_ARTIFACT;
    }
    if (ed.tags & tag_bit::TALENT) != 0 {
        pk8 |= PK8_IS_TALENT;
    }
    if (ed.tags & tag_bit::TECHNIQUE) != 0 {
        pk8 |= PK8_IS_TECHNIQUE;
    }
    if (ed.tags & tag_bit::BLESSING) != 0 {
        pk8 |= PK8_IS_BLESSING;
    }
    if (ed.tags & tag_bit::RESONANCE) != 0 {
        pk8 |= PK8_IS_RESONANCE;
    }

    [
        dice_total,
        elem_cost,
        void_or_aligned,
        flags,
        kind_and_bank,
        elem_and_ext,
        lf,
        threat_bucket,
        pk8,
        vis_slot,
    ]
}

/// Bit-packed `u16` per skill (halves L1d LUT footprint vs `[u8; 4]`: `14,080 -> 7,040 B`):
/// - bits `0..3`:  `dice_total` (clamped `0..=7`)
/// - bits `3..6`:  `energy_cost` (clamped `0..=7`)
/// - bits `6..9`:  `skill_kind` (`0..=7`)
/// - bits `9..15`: `flags` (`SKF_SPECIAL_ENERGY..=SKF_ALWAYS_PLUNGING`)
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

    let dice_clamped = if dice_total > 7 { 7 } else { dice_total };
    let energy_clamped = if energy_cost > 7 { 7 } else { energy_cost };
    let skind = sk.skill_kind as u8;
    debug_assert!(skind < 8);
    debug_assert!(flags < 64);

    (dice_clamped as u16)
        | ((energy_clamped as u16) << 3)
        | ((skind as u16) << 6)
        | ((flags as u16) << 9)
}

pub(crate) static ENTITY_PACKED_LUT: [[u8; 10]; NUM_V2_ENTITIES] = {
    let mut table = [[0u8; 10]; NUM_V2_ENTITIES];
    let mut i = 0;
    while i < NUM_V2_ENTITIES {
        table[i] = pack_entity_const(&REGISTRY_V2, &REGISTRY_V2.entities[i]);
        i += 1;
    }
    table
};

pub(crate) static SKILL_PACKED_LUT: [u16; NUM_V2_SKILLS] = {
    let mut table = [0u16; NUM_V2_SKILLS];
    let mut i = 0;
    while i < NUM_V2_SKILLS {
        table[i] = pack_skill_const(&REGISTRY_V2.skills[i]);
        i += 1;
    }
    table
};

pub(crate) static CHAR_ELEM_LUT: [u8; NUM_V2_CHARS] = {
    let mut table = [0u8; NUM_V2_CHARS];
    let mut i = 0;
    while i < NUM_V2_CHARS {
        let ch = &REGISTRY_V2.characters[i];
        let elem = (tag_bit::element_from_tags(ch.tags) as u8) & EF2_ELEM_MASK;
        let lunar = ch.enabled_lunar_mask << 4;
        table[i] = elem | lunar;
        i += 1;
    }
    table
};

/// 256-byte 4-bit nibble LUT for branchless SIMD-friendly `u128 -> [f32; ACTION_SPACE_SIZE]` expansion.
pub(crate) static NIBBLE_F32_LUT: [[f32; 4]; 16] = {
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

/// Precomputed history token templates indexed by `[usize::from(is_me)][kind.min(5)]`.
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

/// Total L1d-resident LUT footprint in bytes (compile-time guarded <= 21 KiB, well under 28 KiB budget).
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
pub(crate) const HISTORY_ID_BASE: [i32; 8] = [
    0,
    SKILL_ID_BASE,
    ENTITY_ID_BASE,
    CHAR_ID_BASE,
    ENTITY_ID_BASE,
    0,
    0,
    0,
];

pub(crate) const ZERO_ROW: [f32; TOKEN_FEAT_DIM] = [0.0; TOKEN_FEAT_DIM];

#[inline(always)]
fn bit_f32(flags: u8, mask: u8) -> f32 {
    f32::from(u8::from((flags & mask) != 0))
}

#[inline(always)]
pub(crate) fn entity_packed(reg: &RegistryV2, is_v2_reg: bool, def_idx: u16) -> [u8; 10] {
    if is_v2_reg {
        ENTITY_PACKED_LUT[def_idx as usize]
    } else {
        pack_entity_const(reg, &reg.entities[def_idx as usize])
    }
}

#[inline(always)]
pub(crate) fn skill_packed(reg: &RegistryV2, is_v2_reg: bool, skill_idx: u16) -> u16 {
    if is_v2_reg {
        SKILL_PACKED_LUT[skill_idx as usize]
    } else {
        pack_skill_const(&reg.skills[skill_idx as usize])
    }
}

#[inline(always)]
fn entity_elem_feat<const V10: bool>(
    reg: &RegistryV2,
    is_v2_reg: bool,
    def_idx: u16,
    pk: [u8; 10],
    v9_scale: f32,
) -> f32 {
    if V10 {
        f32::from(crate::encoder_v10::entity_v10_meta(reg, is_v2_reg, def_idx) & 0x0F) * 0.125
    } else {
        (pk[5] & EF2_ELEM_MASK) as f32 * v9_scale
    }
}

#[inline(always)]
pub fn char_disp_energy(reg: &RegistryV2, ch: &crate::v2::state::CharInst) -> (i32, i32) {
    let valid_def = usize::from(ch.def_idx) < reg.characters.len();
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
    }
}

/// Encode the actor's sorted starting 30-card deck as dense entity vocab IDs (`ENTITY_ID_BASE + def_idx`,
/// zero-padded). Sorted ascending so `GameV2::new_game` (post-shuffle) and `ShadowSession` (share-code order)
/// produce bit-identical `0.0 ULP` ID sequences for `R0-DeckCompiler [30]`.
#[inline]
pub fn encode_my_deck_ids(game: &GameV2, out: &mut [i32; MY_DECK_SLOTS]) {
    out.fill(0);
    let me = usize::from(game.state.current_actor().unwrap_or(0) & 1);
    let defs = game.state.players[me].initial_pile_defs.as_slice();
    let n = defs.len().min(MY_DECK_SLOTS);
    for (i, &d) in defs[..n].iter().enumerate() {
        out[i] = ENTITY_ID_BASE + i32::from(d);
    }
    out[..n].sort_unstable();
}

/// Encode the opponent's hidden hand as up to `OPP_HAND_SLOTS` (10) dense entity vocab IDs
/// (`ENTITY_ID_BASE + def_idx`, zero-padded) strictly for training-time IAAC critic conditioning.
#[inline]
pub fn encode_opp_hand_ids(game: &GameV2, out: &mut [i32; OPP_HAND_SLOTS]) {
    out.fill(0);
    let me = usize::from(game.state.current_actor().unwrap_or(0) & 1);
    let opp = me ^ 1;
    let hands = game.state.players[opp].hands.as_slice();
    let n = hands.len().min(OPP_HAND_SLOTS);
    for (h, hc) in hands[..n].iter().enumerate() {
        out[h] = ENTITY_ID_BASE + i32::from(hc.def_idx);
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

/// Encode observation using a precomputed `legal_action_bits` mask (avoids duplicate legal scan).
#[inline]
pub fn encode_observation_f32_mask_with_bits(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    critic_priv_out: &mut [f32; PRIVILEGED_DIM],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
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
    encode_observation_f32_mask_with_bits(
        reg,
        game,
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        critic_priv_out,
        mask_out_f32,
    )
}

/// Fast search-only encoder using a precomputed `legal_action_bits` mask.
#[inline]
pub fn encode_actor_f32_mask_with_bits(
    reg: &RegistryV2,
    game: &GameV2,
    bits: u128,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &mut [i32; CHAR_EQUIP_SLOTS],
    mask_out_f32: &mut [f32; ACTION_SPACE_SIZE],
) -> u128 {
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
    encode_actor_f32_mask_with_bits(
        reg,
        game,
        bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        mask_out_f32,
    )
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
        0
    }
}

/// Extract ONLY wire-observable fields from a non-character board entity
/// (`visible_var`, boolean `has_usage_per_round`, `hintIcon`, and priority-ordered primary +
/// secondary reconciled `description_dictionary` counters with zero overwrite).
/// Never exposes raw non-visible `vars[1..2]`.
#[inline(always)]
fn wire_safe_entity_vars<const V10: bool>(
    ed: &EntityDefV2,
    vars: &[i32],
    vis_slot: u8,
) -> (f32, f32, f32, f32, f32) {
    let vis = norm_var(read_visible_var(vars, vis_slot));
    let mut has_upr = 0.0f32;
    let mut hint_icon = 0.0f32;
    let mut primary = (u8::MAX, 0.0f32);
    let mut secondary = (u8::MAX, 0.0f32);
    for (slot, vc) in ed.var_configs.iter().enumerate() {
        let Some(&val) = vars.get(slot) else {
            break;
        };
        let prio = match vc.var_id {
            VAR_USAGEPERROUND | VAR_USAGEPERROUND1 | VAR_USAGEPERROUND2 => {
                if val > 0 {
                    has_upr = 1.0;
                }
                continue;
            }
            VAR_HINTICON => {
                hint_icon = if V10 {
                    if (1..=9).contains(&val) {
                        (val as f32) * INV_10
                    } else {
                        0.0
                    }
                } else {
                    norm_var(val)
                };
                continue;
            }
            // Priority mirrors `retaim-proto/src/entity_vars.rs`:
            // 0 = `[GCG_TOKEN_HINT_TEXT]`, 1 = `[GCG_TOKEN_COUNTER]`/`COUNTER_2`, 2 = `[GCG_TOKEN_SHIELD]`.
            VAR_EFFECT | VAR_FEROCITY | VAR_DAMAGEVALUE | VAR_ATK
                if usize::from(vis_slot) != slot =>
            {
                0u8
            }
            VAR_SUPPORTS | VAR_PLAYEDCARD | VAR_DRAWNCARD | VAR_COUNT | VAR_SUMMONS
                if usize::from(vis_slot) != slot =>
            {
                1u8
            }
            VAR_EXTRAMAXHEALTH | VAR_HEALEDPTS | VAR_SHIELD if usize::from(vis_slot) != slot => 2u8,
            _ => continue,
        };
        let nv = norm_var(val);
        if prio < primary.0 {
            secondary = primary;
            primary = (prio, nv);
        } else if prio < secondary.0 {
            secondary = (prio, nv);
        }
    }
    (vis, has_upr, hint_icon, primary.1, secondary.1)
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

#[inline(always)]
fn has_combat_event_effectless(reg: &RegistryV2, p: &PlayerStateV2) -> bool {
    p.combat_statuses
        .as_slice()
        .iter()
        .any(|cs| (reg.entities[cs.def_idx as usize].tags & tag_bit::EVENT_EFFECTLESS) != 0)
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
    encode_actor_features_impl::<false>(
        reg,
        state,
        history,
        legal_bits,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
    );
}

#[inline]
pub(crate) fn encode_actor_features_impl<const V10: bool>(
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
    let ext = &state.extensions;

    // ---- 1. Global features [0..132] (all 132 floats written directly, zero memset) ----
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
    let opp_dice_total = if state.phase == PhaseKind::Roll
        && matches!(state.waiting, WaitingV2::RerollDice { .. })
    {
        state.config.roll_dice_count.clamp(1, 16)
    } else {
        p_opp.dice.total()
    };
    actor_out[16] = opp_dice_total as f32 * 0.0625;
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

    // Safe v5.0 globals [48..64]: Round 1 turn order + wire-safe ExtensionsState
    // NOTE: NEVER read `ext.non_initial_played[opp]` (leaks secret opp.initialPile)!
    actor_out[48] = f32::from(u8::from(state.current_turn == me as u8));
    actor_out[49] = (ext.non_initial_played[me].len().min(32) as f32) * INV_10;
    actor_out[50] = (ext.lunar_reaction_count[me].min(16) as f32) * 0.25;
    actor_out[51] = (ext.lunar_reaction_count[opp].min(16) as f32) * 0.25;
    actor_out[52] = (ext.absorbed[me].len().min(8) as f32) * 0.125;
    actor_out[53] = (ext.absorbed[opp].len().min(8) as f32) * 0.125;
    actor_out[54] = (ext.card_played[me].len().min(32) as f32) * INV_10;
    actor_out[55] = (ext.card_played[opp].len().min(32) as f32) * INV_10;
    actor_out[56] = (ext.techniques_played_count[me].min(16) as f32) * 0.25;
    actor_out[57] = (ext.techniques_played_count[opp].min(16) as f32) * 0.25;
    actor_out[58] = (ext.disposed_support_count[me].min(16) as f32) * 0.25;
    actor_out[59] = (ext.disposed_support_count[opp].min(16) as f32) * 0.25;
    actor_out[60] = (ext.damage_types[me].len().min(10) as f32) * INV_10;
    actor_out[61] = (ext.damage_types[opp].len().min(10) as f32) * INV_10;
    let me_dss = ext.disposed_support_and_summons[me];
    let opp_dss = ext.disposed_support_and_summons[opp];
    actor_out[62] = ((me_dss.0.saturating_add(me_dss.1)).min(32) as f32) * 0.125;
    actor_out[63] = ((opp_dss.0.saturating_add(opp_dss.1)).min(32) as f32) * 0.125;

    // v6.0-final deduplicated globals [64..132]:
    // [64..68] = 4 genuinely new scalars (is_seat_0, is_round_first_player, my_hp_sum, opp_hp_sum)
    actor_out[64] = f32::from(u8::from(me == 0));
    actor_out[65] = f32::from(u8::from(usize::from(state.round_first_player) == me));
    let mut my_hp_sum = 0i32;
    for ch in &p_me.characters {
        if ch.alive {
            my_hp_sum += ch.hp.max(0);
        }
    }
    let mut opp_hp_sum = 0i32;
    for ch in &p_opp.characters {
        if ch.alive {
            opp_hp_sum += ch.hp.max(0);
        }
    }
    actor_out[66] = (my_hp_sum as f32 * INV_30).clamp(0.0, 2.0);
    actor_out[67] = (opp_hp_sum as f32 * INV_30).clamp(0.0, 2.0);

    // [68..100]: Drop-free 32-bucket remaining `my_pile` counts (strictly `me`'s own pile, zero leak).
    let mut my_pile_buckets = [0u8; NUM_THREAT_BUCKETS];
    for pc in p_me.pile.as_slice() {
        let b = entity_packed(reg, is_v2_reg, pc.def_idx)[7] as usize;
        if b < NUM_THREAT_BUCKETS {
            my_pile_buckets[b] = my_pile_buckets[b].saturating_add(1);
        }
    }
    for (b, &cnt) in my_pile_buckets.iter().enumerate() {
        actor_out[68 + b] = (cnt.min(8) as f32) * 0.25;
    }

    // [100..132]: 32-bucket `opp_public_played` counts (strictly PlayCard commits, incl. `EquipOverridden` from hand, excl. `EquipmentReplaced`).
    for (b, &cnt) in state.public_played_buckets[opp].iter().enumerate() {
        actor_out[100 + b] = (cnt.min(8) as f32) * 0.25;
    }

    // [132..144]: 12 wire-safe public cadence, opponent hand-tenure & death-switch globals (0.0 ULP).
    let is_death_switch = matches!(
        state.waiting,
        WaitingV2::ChooseActive { is_init: false, .. }
    ) && p_me
        .active_slot()
        .is_some_and(|s| !p_me.characters[s].alive);
    let opp_hands_len = p_opp.hands.len();
    let mut tenure_sum = 0u32;
    let mut tenure_max = 0u16;
    let mut kept_r0 = 0u32;
    let mut fresh_now = 0u32;
    for i in 0..opp_hands_len.min(crate::v2::state::MAX_HANDS) {
        let er = u16::from(state.opp_pub.hand_entered_round[opp][i]);
        let tenure = state.round.saturating_sub(er).min(8);
        tenure_sum += u32::from(tenure);
        if tenure > tenure_max {
            tenure_max = tenure;
        }
        if er == 0 {
            kept_r0 += 1;
        }
        if er == state.round {
            fresh_now += 1;
        }
    }
    let opp_mull = state.opp_pub.init_mulligan_count[opp];
    let my_active_def = p_me
        .active_slot()
        .map(|s| p_me.characters[s].def_idx)
        .unwrap_or(INVALID_DEF);
    let opp_active_def = p_opp
        .active_slot()
        .map(|s| p_opp.characters[s].def_idx)
        .unwrap_or(INVALID_DEF);
    let mut my_round_skills = 0u32;
    let mut my_active_used = false;
    for entry in p_me.round_skill_log.as_slice() {
        if entry.skill_idx != INVALID_SKILL {
            my_round_skills += 1;
            if entry.char_def_idx == my_active_def {
                my_active_used = true;
            }
        }
    }
    let mut opp_round_skills = 0u32;
    let mut opp_active_used = false;
    for entry in p_opp.round_skill_log.as_slice() {
        if entry.skill_idx != INVALID_SKILL {
            opp_round_skills += 1;
            if entry.char_def_idx == opp_active_def {
                opp_active_used = true;
            }
        }
    }
    actor_out[132] = f32::from(u8::from(is_death_switch));
    actor_out[133] = f32::from(u8::from(
        usize::from(state.opp_pub.init_slot0_slot[opp]) < opp_hands_len,
    ));
    actor_out[134] = if opp_hands_len > 0 {
        (tenure_sum as f32) / (opp_hands_len as f32) * 0.125
    } else {
        0.0
    };
    actor_out[135] = (tenure_max as f32) * 0.125;
    actor_out[136] = (kept_r0 as f32) * INV_10;
    actor_out[137] = (fresh_now as f32) * INV_10;
    actor_out[138] = if opp_mull <= 5 {
        (opp_mull as f32) * INV_5
    } else {
        0.0
    };
    actor_out[139] = (state.opp_pub.tuned_count[opp].min(16) as f32) * 0.125;
    actor_out[140] = (my_round_skills.min(8) as f32) * 0.125;
    actor_out[141] = (opp_round_skills.min(8) as f32) * 0.125;
    actor_out[142] = f32::from(u8::from(my_active_used));
    actor_out[143] = f32::from(u8::from(opp_active_used));

    // ---- 2. Core 32 Tokens [0..32] ----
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

    // 2b. My 10 hand cards [6..16] (with exact 5-bank target_bank one-hot in [14..19])
    let my_hands = p_me.hands.as_slice();
    let n_hands = my_hands.len().min(MAX_ENCODED_HANDS);
    let has_attachments = !p_me.attachments.is_empty();
    let me_combat_event_effectless = has_combat_event_effectless(reg, p_me);
    let opp_combat_event_effectless = has_combat_event_effectless(reg, p_opp);
    let conductive_def = reg.common_defs.conductive;
    for (h, hc) in my_hands[..n_hands].iter().enumerate() {
        let tok = MY_HANDS_TOK_START + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(hc.def_idx);
        let ed = &reg.entities[hc.def_idx as usize];
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let flags = pk[3];
        let kind_bucket = pk[4] & KIND_MASK;
        let bank = (pk[4] >> BANK_SHIFT) & 0x07;
        let (cost_delta, no_tune, conductive, att_effectless, is_empowered) = if !has_attachments {
            (0i32, (pk[5] & EF2_DISABLE_TUNING) != 0, 0i32, false, false)
        } else {
            let (eff_cost, tuning_override, nt, eff_less) =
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
                eff_less,
                tuning_override == DiceKind::OmniOrAligned,
            )
        };
        let will_be_effectless =
            att_effectless || (me_combat_event_effectless && ed.kind == EntityKind::EventCard);
        let play_shift = IDX_PLAY_BASE + h * PLAY_TARGETS_PER_CARD;
        let any_play_legal = ((legal_bits >> play_shift) & 0x1F) != 0;
        let tune_legal = ((legal_bits >> (IDX_TUNE_BASE + h)) & 1) != 0;

        let is_non_initial = if !p_me.initial_pile_defs.is_empty() {
            !p_me.initial_pile_defs.as_slice().contains(&hc.def_idx)
        } else {
            hc.not_initial
        };
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            pk[0] as f32 * INV_5,
            pk[1] as f32 * INV_3,
            pk[2] as f32 * INV_3,
            bit_f32(flags, EF_FAST),
            bit_f32(flags, EF_FOOD),
            kind_bucket as f32 * INV_6,
            cost_delta as f32 * INV_3,
            HAND_SLOT_LUT[h],
            entity_elem_feat::<V10>(reg, is_v2_reg, hc.def_idx, pk, INV_5),
            bit_f32(flags, EF_LEGEND),
            f32::from(u8::from(hc.is_revealed)),
            f32::from(u8::from(is_non_initial)),
            conductive as f32 * 0.25,
            f32::from(u8::from(bank == target_bank::MY_CHARS)),
            f32::from(u8::from(bank == target_bank::OPP_CHARS)),
            f32::from(u8::from(bank == target_bank::MY_SUPPORTS)),
            f32::from(u8::from(bank == target_bank::MY_SUMMONS)),
            f32::from(u8::from(bank == target_bank::OPP_SUMMONS)),
            f32::from(u8::from(no_tune)),
            f32::from(u8::from(will_be_effectless)),
            f32::from(u8::from(is_empowered)),
            f32::from(u8::from(any_play_legal)),
            f32::from(u8::from(tune_legal)),
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for h in n_hands..MAX_ENCODED_HANDS {
        let tok = MY_HANDS_TOK_START + h;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }

    // 2c. My active character's 4 innate skills + slot 4 Technique [16..21]
    let eff_skill_cost_delta =
        crate::v2::game::GameV2::compute_legal_skill_cost_deltas(reg, state, me as u8, legal_bits);
    encode_my_active_skills::<V10>(
        reg,
        p_me,
        legal_bits,
        eff_skill_cost_delta,
        is_v2_reg,
        actor_out,
        token_ids_out,
        ACTIVE_SKILLS_TOK_START,
    );

    // 2d. My 4 supports [21..25]
    encode_supports::<V10>(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_SUPPORTS_TOK_START,
    );

    // 2e. Opp 4 summons [25..29]
    encode_summons::<V10>(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_SUMMONS_TOK_START,
    );

    // 2f. GLOBAL_CLS [29], MY_DECK [30], REGISTER [31]
    {
        let base = GLOBAL_FEAT_DIM + GLOBAL_CLS_TOK_IDX * TOKEN_FEAT_DIM;
        token_ids_out[GLOBAL_CLS_TOK_IDX] = 0;
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            actor_out[48],
            actor_out[0],
            actor_out[1],
            f32::from(u8::from(ext.frostflake_used[me])),
            f32::from(u8::from(ext.frostflake_used[opp])),
            f32::from(u8::from(ext.lyresong_is_first[me])),
            f32::from(u8::from(ext.lyresong_is_first[opp])),
            f32::from(u8::from(ext.rite_of_resurrection_count[me] > 0)),
            f32::from(u8::from(ext.rite_of_resurrection_count[opp] > 0)),
            (ext.radiance_in_flux_count[me].min(16) as f32) * 0.25,
            (ext.radiance_in_flux_count[opp].min(16) as f32) * 0.25,
            (me_dss.0.min(16) as f32) * 0.125,
            (me_dss.1.min(16) as f32) * 0.125,
            (opp_dss.0.min(16) as f32) * 0.125,
            (opp_dss.1.min(16) as f32) * 0.125,
            f32::from(u8::from(matches!(
                state.waiting,
                WaitingV2::SelectCard { .. }
            ))),
            f32::from(u8::from(matches!(
                state.waiting,
                WaitingV2::SelectOption { .. }
            ))),
            f32::from(u8::from(me_combat_event_effectless)),
            f32::from(u8::from(opp_combat_event_effectless)),
            (p_me.summons.len() as f32) * 0.25,
            (p_opp.summons.len() as f32) * 0.25,
            (p_me.supports.len() as f32) * 0.25,
            (p_opp.supports.len() as f32) * 0.25,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }

    encode_deck_summary(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_DECK_TOK_IDX,
    );

    token_ids_out[REGISTER_TOK_IDX] = 0;
    let reg_base = GLOBAL_FEAT_DIM + REGISTER_TOK_IDX * TOKEN_FEAT_DIM;
    actor_out[reg_base..reg_base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);

    // ---- 3. Context 64 Tokens [32..96] ----
    // 3a. SelectCard candidates [32..37] (NEVER encodes SelectCard.kind!)
    encode_select_candidates::<V10>(
        reg,
        state,
        is_v2_reg,
        actor_out,
        token_ids_out,
        SELECT_CANDS_TOK_START,
    );

    // 3b. My 4 summons [37..41] (5th pointer bank!)
    encode_summons::<V10>(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_SUMMONS_TOK_START,
    );

    // 3c. Opp 4 supports [41..45]
    encode_supports::<V10>(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_SUPPORTS_TOK_START,
    );

    // 3d. Opp active character's 4 innate skills [45..49] (REGISTRY_V2 only, NO opp-dice check!)
    encode_opp_active_skills::<V10>(
        reg,
        p_opp,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_ACTIVE_SKILLS_TOK_START,
    );

    // 3e. My 8 + Opp 8 combat statuses [49..65]
    encode_combat_statuses::<V10>(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        MY_COMBAT_STATUS_TOK_START,
    );
    encode_combat_statuses::<V10>(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_COMBAT_STATUS_TOK_START,
    );

    // 3f. My 6 + Opp 6 unified character entities [65..77] (status-first, stateful/unslotted Equipment fallback)
    encode_char_statuses::<V10>(
        reg,
        p_me,
        true,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        MY_CHARS_TOK_START,
        MY_CHAR_STATUS_TOK_START,
    );
    encode_char_statuses::<V10>(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        char_equip_ids_out,
        OPP_CHARS_TOK_START,
        OPP_CHAR_STATUS_TOK_START,
    );

    // 3g. Publicly revealed opponent hand cards [77..81] (strictly `is_revealed == true`, ZERO hand vars)
    encode_opp_known_hand::<V10>(
        reg,
        p_opp,
        state.round,
        &state.opp_pub.hand_entered_round[opp],
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_KNOWN_HAND_TOK_START,
    );

    // 3h. v9: Recent 14 history tokens [81..95]; v10 Option S1a: standby bursts [81..85] + 10 history [85..95]
    if V10 {
        crate::encoder_v10::encode_standby_bursts(
            reg,
            p_me,
            true,
            is_v2_reg,
            actor_out,
            token_ids_out,
            crate::encoder_v10::V10_MY_STANDBY_BURSTS_TOK_START,
        );
        crate::encoder_v10::encode_standby_bursts(
            reg,
            p_opp,
            false,
            is_v2_reg,
            actor_out,
            token_ids_out,
            crate::encoder_v10::V10_OPP_STANDBY_BURSTS_TOK_START,
        );
        crate::encoder_v10::encode_history_v10(
            history,
            me as u8,
            state.round,
            actor_out,
            token_ids_out,
            crate::encoder_v10::V10_HISTORY_TOK_START,
        );
    } else {
        encode_history(
            history,
            me as u8,
            state.round,
            actor_out,
            token_ids_out,
            HISTORY_TOK_START,
        );
    }

    // 3i. Opp deck summary [95] (strictly public: pile len & legend_used — NO hidden pile/removed peek!)
    encode_deck_summary(
        reg,
        p_opp,
        false,
        is_v2_reg,
        actor_out,
        token_ids_out,
        OPP_DECK_TOK_IDX,
    );
}

/// Encode permutation-invariant opponent privileged vector (`PRIVILEGED_DIM = 64`).
/// `[0..8]` opp dice counts (*0.25), `[8..24]` opp hand bag summary, `[24..32]` opp pile summary,
/// `[32..64]` 32 universal functional threat buckets present in opp hand or pile.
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

    for (i, slot) in critic_priv_out.iter_mut().enumerate().take(7) {
        *slot = p_opp.dice.count_lane(i + 1) as f32 * 0.25;
    }
    critic_priv_out[7] = p_opp.dice.count_lane(0) as f32 * 0.25;

    let mut cost_hist = [0u8; 4];
    let mut type_cnt = [0u8; 6];
    let mut mech_cnt = [0u8; 6];
    for hc in p_opp.hands.as_slice() {
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let eff_cost = usize::from(pk[0].min(3));
        cost_hist[eff_cost] += 1;

        match pk[4] & KIND_MASK {
            1 => type_cnt[0] += 1,
            5 => type_cnt[1] += 1,
            _ => type_cnt[2] += 1,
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

        let bucket = pk[7] as usize;
        if bucket < NUM_THREAT_BUCKETS {
            critic_priv_out[32 + bucket] = 1.0;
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
            match pk[4] & KIND_MASK {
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
            let bucket = pk[7] as usize;
            if bucket < NUM_THREAT_BUCKETS && critic_priv_out[32 + bucket] < 0.5 {
                // Distinguish in-pile (0.5) vs in-hand (1.0) threat presence cleanly in [0, 1]
                critic_priv_out[32 + bucket] = 0.5;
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
                    let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
                    bond = read_visible_var(&ce.vars, pk[9]).max(0);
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
        let (disp_energy, disp_max_energy) = char_disp_energy(reg, ch);

        // Multi-hot Aura (`CryoDendro = 113 / 0x71` sets BOTH Cryo and Dendro!)
        let aura = ch.aura as u8;
        let aura_cryo = f32::from(u8::from(aura == 1 || aura == 113));
        let aura_hydro = f32::from(u8::from(aura == 2));
        let aura_pyro = f32::from(u8::from(aura == 3));
        let aura_electro = f32::from(u8::from(aura == 4));
        let aura_dendro = f32::from(u8::from(aura == 7 || aura == 113));

        // Character `extra_vars` (wire-exact; all 157 chars in GI v7.3.0 have at most 3 non-core vars:
        // Skirk 1116 & 6605), leaving slot 23 free for `char_slot_idx` (`slot / 3.0`).
        let ex0 = ch.extra_vars.first().copied().map_or(0.0, norm_var);
        let ex1 = ch.extra_vars.get(1).copied().map_or(0.0, norm_var);
        let ex2 = ch.extra_vars.get(2).copied().map_or(0.0, norm_var);

        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            f32::from(u8::from(ch.alive)),
            f32::from(u8::from(ch.uid == p.active_char_uid && ch.uid.is_some())),
            ch.hp as f32 * INV_12,
            ch.max_hp as f32 * INV_12,
            disp_energy as f32 * INV_3,
            disp_max_energy as f32 * INV_3,
            aura_cryo,
            aura_hydro,
            aura_pyro,
            aura_electro,
            aura_dendro,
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
            ex0,
            ex1,
            ex2,
            (slot as f32) * INV_3,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_skill_token(
    reg: &RegistryV2,
    sidx: u16,
    slot_idx: usize,
    is_me: bool,
    is_legal: bool,
    is_alive: bool,
    eff_cost_delta: i8,
    is_v2_reg: bool,
    suppress_gain_energy: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok: usize,
) {
    let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
    if sidx == INVALID_SKILL {
        token_ids_out[tok] = 0;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        return;
    }
    token_ids_out[tok] = SKILL_ID_BASE + i32::from(sidx);
    let pk = skill_packed(reg, is_v2_reg, sidx);
    let dice_total = (pk & 0x7) as u8;
    let energy_cost = ((pk >> 3) & 0x7) as u8;
    let skind = ((pk >> 6) & 0x7) as u8;
    let flags = ((pk >> 9) & 0x3F) as u8;
    let (elem_cost, void_cost, aligned_cost) =
        reg.skills[sidx as usize]
            .init_cfg
            .map_or((0u8, 0u8, 0u8), |ic| {
                let c = &ic.required_cost.counts;
                let elem = c[1]
                    .saturating_add(c[2])
                    .saturating_add(c[3])
                    .saturating_add(c[4])
                    .saturating_add(c[5])
                    .saturating_add(c[6])
                    .saturating_add(c[7]);
                (elem, c[0], c[8])
            });
    let row: [f32; TOKEN_FEAT_DIM] = [
        1.0,
        if is_me { 1.0 } else { -1.0 },
        dice_total as f32 * INV_5,
        energy_cost as f32 * INV_3,
        f32::from(u8::from(is_legal)),
        f32::from(u8::from(skind == SkillKind::Normal as u8)),
        f32::from(u8::from(skind == SkillKind::Elemental as u8)),
        f32::from(u8::from(skind == SkillKind::Burst as u8)),
        f32::from(u8::from(skind == SkillKind::Technique as u8)),
        if suppress_gain_energy {
            0.0
        } else {
            bit_f32(flags, SKF_GAIN_ENERGY)
        },
        bit_f32(flags, SKF_FAST),
        bit_f32(flags, SKF_SPECIAL_ENERGY),
        bit_f32(flags, SKF_ONCE_PER_ROUND),
        bit_f32(flags, SKF_ALWAYS_CHARGED),
        bit_f32(flags, SKF_ALWAYS_PLUNGING),
        (slot_idx as f32) * 0.25,
        f32::from(u8::from(is_alive)),
        elem_cost as f32 * INV_3,
        void_cost as f32 * INV_3,
        aligned_cost as f32 * INV_3,
        (eff_cost_delta as f32) * INV_3,
        0.0,
        0.0,
        0.0,
    ];
    actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_my_active_skills<const V10: bool>(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    legal_bits: u128,
    eff_skill_cost_delta: [i8; 5],
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let Some(act_slot) = p.active_slot() else {
        for s in 0..MAX_ACTIVE_SKILLS {
            let tok = tok_start + s;
            token_ids_out[tok] = 0;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        }
        return;
    };
    let act = &p.characters[act_slot];
    let cdef = &reg.characters[act.def_idx as usize];
    let has_special_energy = cdef.special_energy_var != u8::MAX;
    let mut skill_slots = [INVALID_SKILL; MAX_ACTIVE_SKILLS];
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
    for ce in act.entities.as_slice() {
        let ts = reg.entities[ce.def_idx as usize].technique_skill;
        if ts != INVALID_SKILL {
            skill_slots[4] = ts;
            break;
        }
    }

    for (s, &sidx) in skill_slots.iter().enumerate() {
        let legal_bit_idx = if s < 4 {
            crate::action::IDX_SKILL_BASE + s
        } else {
            crate::action::IDX_TECHNIQUE
        };
        let is_legal = ((legal_bits >> legal_bit_idx) & 1) != 0;
        let suppress_gain_energy = V10 && (s >= 4 || has_special_energy);
        write_skill_token(
            reg,
            sidx,
            s,
            true,
            is_legal,
            act.alive,
            eff_skill_cost_delta[s],
            is_v2_reg,
            suppress_gain_energy,
            actor_out,
            token_ids_out,
            tok_start + s,
        );
    }
}

/// Encode opponent active character's 4 innate visible skills strictly from `REGISTRY_V2`
/// (zero opponent-dice check -> 0.0 ULP zero-leak parity!).
#[inline]
fn encode_opp_active_skills<const V10: bool>(
    reg: &RegistryV2,
    p_opp: &PlayerStateV2,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let Some(act_slot) = p_opp.active_slot() else {
        for s in 0..MAX_OPP_ACTIVE_SKILLS {
            let tok = tok_start + s;
            token_ids_out[tok] = 0;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        }
        return;
    };
    let act = &p_opp.characters[act_slot];
    let cdef = &reg.characters[act.def_idx as usize];
    let has_special_energy = cdef.special_energy_var != u8::MAX;
    let mut skill_slots = [INVALID_SKILL; MAX_OPP_ACTIVE_SKILLS];
    let mut n_innate = 0usize;
    for &si in cdef.declared_skills {
        let sk = &reg.skills[si as usize];
        if sk.trigger_on == TriggerOn::Initiative
            && sk.init_cfg.is_some_and(|ic| !ic.hidden)
            && n_innate < MAX_OPP_ACTIVE_SKILLS
        {
            skill_slots[n_innate] = si;
            n_innate += 1;
        }
    }

    for (s, &sidx) in skill_slots.iter().enumerate() {
        write_skill_token(
            reg,
            sidx,
            s,
            false,
            false, // NEVER leak opp dice affordability
            act.alive,
            0,
            is_v2_reg,
            V10 && has_special_energy,
            actor_out,
            token_ids_out,
            tok_start + s,
        );
    }
}

/// Encode up to 5 `WaitingV2::SelectCard` candidates (`candidates[0..5]`).
/// NEVER encodes `SelectCard.kind` (hardcoded `0` on wire).
#[inline]
fn encode_select_candidates<const V10: bool>(
    reg: &RegistryV2,
    state: &GameStateV2,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let cands_opt = match state.waiting {
        WaitingV2::SelectCard {
            count, candidates, ..
        } => Some((usize::from(count).min(MAX_SELECT_CANDS), candidates)),
        _ => None,
    };
    let Some((cnt, candidates)) = cands_opt else {
        for i in 0..MAX_SELECT_CANDS {
            let tok = tok_start + i;
            token_ids_out[tok] = 0;
            let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
        }
        return;
    };
    for (i, &def_idx) in candidates.iter().take(cnt).enumerate() {
        let tok = tok_start + i;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        if def_idx == INVALID_DEF || usize::from(def_idx) >= reg.entities.len() {
            token_ids_out[tok] = 0;
            actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
            continue;
        }
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(def_idx);
        let pk = entity_packed(reg, is_v2_reg, def_idx);
        let flags = pk[3];
        let kind_bucket = pk[4] & KIND_MASK;
        let bank = (pk[4] >> BANK_SHIFT) & 0x07;
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            pk[0] as f32 * INV_5,
            pk[1] as f32 * INV_3,
            pk[2] as f32 * INV_3,
            bit_f32(flags, EF_FAST),
            bit_f32(flags, EF_FOOD),
            kind_bucket as f32 * INV_6,
            (i as f32) * INV_5,
            entity_elem_feat::<V10>(reg, is_v2_reg, def_idx, pk, INV_5),
            bit_f32(flags, EF_LEGEND),
            bit_f32(flags, EF_COST_MOD),
            bit_f32(flags, EF_DMG_MOD),
            bit_f32(flags, EF_SHIELD),
            bit_f32(flags, EF_END_PHASE),
            f32::from(u8::from(bank == target_bank::MY_CHARS)),
            f32::from(u8::from(bank == target_bank::OPP_CHARS)),
            f32::from(u8::from(bank == target_bank::MY_SUPPORTS)),
            f32::from(u8::from(bank == target_bank::MY_SUMMONS)),
            f32::from(u8::from(bank == target_bank::OPP_SUMMONS)),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
    }
    for i in cnt..MAX_SELECT_CANDS {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

#[inline]
fn encode_summons<const V10: bool>(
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
        let ed = &reg.entities[sm.def_idx as usize];
        let pk = entity_packed(reg, is_v2_reg, sm.def_idx);
        let (vis, has_upr, hint_icon, desc_counter, desc_secondary) =
            wire_safe_entity_vars::<V10>(ed, &sm.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            vis,
            entity_elem_feat::<V10>(reg, is_v2_reg, sm.def_idx, pk, 0.125),
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[3], EF_SHIELD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[6], LF_SWITCH_MOD),
            has_upr,
            hint_icon,
            desc_counter,
            (i as f32) * 0.25,
            desc_secondary,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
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
fn encode_supports<const V10: bool>(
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
        let ed = &reg.entities[sp.def_idx as usize];
        let pk = entity_packed(reg, is_v2_reg, sp.def_idx);
        let (vis, has_upr, hint_icon, desc_counter, desc_secondary) =
            wire_safe_entity_vars::<V10>(ed, &sp.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            vis,
            bit_f32(pk[6], LF_IS_PLACE),
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[6], LF_SWITCH_MOD),
            has_upr,
            hint_icon,
            desc_counter,
            (i as f32) * 0.25,
            desc_secondary,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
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
fn encode_combat_statuses<const V10: bool>(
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
        let ed = &reg.entities[cs.def_idx as usize];
        let pk = entity_packed(reg, is_v2_reg, cs.def_idx);
        let (vis, has_upr, hint_icon, desc_counter, desc_secondary) =
            wire_safe_entity_vars::<V10>(ed, &cs.vars, pk[9]);
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            side,
            vis,
            bit_f32(pk[3], EF_SHIELD),
            bit_f32(pk[3], EF_DMG_MOD),
            bit_f32(pk[3], EF_COST_MOD),
            bit_f32(pk[3], EF_END_PHASE),
            bit_f32(pk[6], LF_AFTER_SKILL),
            bit_f32(pk[6], LF_SWITCH_MOD),
            bit_f32(pk[6], LF_HAS_DURATION),
            entity_elem_feat::<V10>(reg, is_v2_reg, cs.def_idx, pk, 0.125),
            has_upr,
            hint_icon,
            desc_counter,
            (i as f32) * 0.125,
            desc_secondary,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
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
#[allow(clippy::too_many_arguments)]
fn encode_char_statuses<const V10: bool>(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    char_equip_ids_out: &[i32; CHAR_EQUIP_SLOTS],
    char_tok_base: usize,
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
    // Status-first pass: encode non-Equipment statuses before falling back to stateful or unslotted
    // Equipment (skipping zero-var static equipment already emitted in `char_equip_ids[24]`,
    // while preserving all 168 stateful equipments and all 9 Hexenzirkel dual-Talent chars).
    'outer: for equip_pass in [false, true] {
        for s in slot_order {
            let ch = &p.characters[s];
            let is_act = f32::from(u8::from(ch.uid == p.active_char_uid && ch.uid.is_some()));
            let eq_base = (char_tok_base + s) * 4;
            for (ent_idx, ce) in ch.entities.as_slice().iter().enumerate() {
                let ed = &reg.entities[ce.def_idx as usize];
                let is_eq = ed.kind == EntityKind::Equipment;
                if is_eq != equip_pass {
                    continue;
                }
                let pk = entity_packed(reg, is_v2_reg, ce.def_idx);
                if equip_pass {
                    let eq_id = ENTITY_ID_BASE + i32::from(ce.def_idx);
                    if (pk[8] & PK8_IS_ZERO_VAR_STATIC_EQUIP) != 0
                        && char_equip_ids_out[eq_base..eq_base + 4].contains(&eq_id)
                    {
                        continue;
                    }
                }
                if written >= MAX_ENCODED_CHAR_ENTITIES_PER_SIDE {
                    break 'outer;
                }
                let tok = tok_start + written;
                let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
                token_ids_out[tok] = ENTITY_ID_BASE + i32::from(ce.def_idx);
                let (vis, has_upr, hint_icon, desc_counter, desc_secondary) =
                    wire_safe_entity_vars::<V10>(ed, &ce.vars, pk[9]);
                let row: [f32; TOKEN_FEAT_DIM] = [
                    1.0,
                    side,
                    vis,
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
                    has_upr,
                    (ent_idx as f32) * INV_11,
                    f32::from(u8::from(is_eq)),
                    hint_icon,
                    desc_counter,
                    desc_secondary,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ];
                actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
                written += 1;
            }
        }
    }
    for i in written..MAX_ENCODED_CHAR_ENTITIES_PER_SIDE {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Encode up to 4 publicly revealed opponent hand cards (`card.is_revealed == true`).
/// Zero hidden-info leak: skips all unrevealed cards and NEVER reads hand `vars` or `not_initial`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_opp_known_hand<const V10: bool>(
    reg: &RegistryV2,
    p_opp: &PlayerStateV2,
    cur_round: u16,
    hand_entered_round: &[u8; crate::v2::state::MAX_HANDS],
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok_start: usize,
) {
    let mut written = 0usize;
    for (h, hc) in p_opp.hands.as_slice().iter().enumerate() {
        if !hc.is_revealed || usize::from(hc.def_idx) >= reg.entities.len() {
            continue;
        }
        if written >= MAX_OPP_KNOWN_HAND {
            break;
        }
        let tok = tok_start + written;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        token_ids_out[tok] = ENTITY_ID_BASE + i32::from(hc.def_idx);
        let pk = entity_packed(reg, is_v2_reg, hc.def_idx);
        let flags = pk[3];
        let kind_bucket = pk[4] & KIND_MASK;
        let bank = (pk[4] >> BANK_SHIFT) & 0x07;
        let lf = pk[6];
        let row: [f32; TOKEN_FEAT_DIM] = [
            1.0,
            -1.0,
            pk[0] as f32 * INV_5,
            pk[1] as f32 * INV_3,
            pk[2] as f32 * INV_3,
            bit_f32(flags, EF_FAST),
            bit_f32(flags, EF_FOOD),
            kind_bucket as f32 * INV_6,
            (h as f32) * INV_10,
            entity_elem_feat::<V10>(reg, is_v2_reg, hc.def_idx, pk, INV_5),
            bit_f32(flags, EF_LEGEND),
            bit_f32(flags, EF_COST_MOD),
            bit_f32(flags, EF_DMG_MOD),
            bit_f32(flags, EF_SHIELD),
            f32::from(u8::from(bank == target_bank::MY_CHARS)),
            f32::from(u8::from(bank == target_bank::OPP_CHARS)),
            f32::from(u8::from(bank == target_bank::MY_SUPPORTS)),
            f32::from(u8::from(bank == target_bank::MY_SUMMONS)),
            f32::from(u8::from(bank == target_bank::OPP_SUMMONS)),
            bit_f32(flags, EF_END_PHASE),
            bit_f32(lf, LF_ONGOING),
            (cur_round
                .saturating_sub(u16::from(
                    hand_entered_round[h.min(crate::v2::state::MAX_HANDS - 1)],
                ))
                .min(8) as f32)
                * 0.125,
            0.0,
            0.0,
        ];
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
        written += 1;
    }
    for i in written..MAX_OPP_KNOWN_HAND {
        let tok = tok_start + i;
        token_ids_out[tok] = 0;
        let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
        actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&ZERO_ROW);
    }
}

/// Encode deck summary token (`MY_DECK_TOK_IDX` or `OPP_DECK_TOK_IDX`).
/// Zero hidden-info leak: for `is_me == false`, NEVER inspects `p.pile` card identities or
/// `p.initial_pile_defs` — only pile length and `legend_used`.
/// Also never inspects `p.removed_entities` (absent in live `ShadowSession` and contains secret tuned/discarded IDs).
#[inline]
fn encode_deck_summary(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    is_v2_reg: bool,
    actor_out: &mut [f32; ACTOR_OBS_DIM],
    token_ids_out: &mut [i32; NUM_ENTITY_TOKENS],
    tok: usize,
) {
    token_ids_out[tok] = 0;
    let base = GLOBAL_FEAT_DIM + tok * TOKEN_FEAT_DIM;
    let mut row = ZERO_ROW;
    row[0] = 1.0;
    row[1] = if is_me { 1.0 } else { -1.0 };
    row[2] = p.pile.len() as f32 * INV_30;
    row[3] = f32::from(u8::from(p.legend_used));
    row[4] = p.hands.len() as f32 * INV_10;

    if is_me {
        // Publicly known own remaining pile composition by coarse category
        let mut p_event = 0u32;
        let mut p_equip = 0u32;
        let mut p_supp = 0u32;
        let mut p_food = 0u32;
        let mut p_fast = 0u32;
        let mut p_legend = 0u32;
        let mut p_res = 0u32;
        let mut p_opp_tgt = 0u32;
        let mut sum_cost = 0u32;
        for pc in p.pile.as_slice() {
            let pk = entity_packed(reg, is_v2_reg, pc.def_idx);
            sum_cost += u32::from(pk[0]);
            match pk[4] & KIND_MASK {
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
            if (pk[3] & EF_LEGEND) != 0 {
                p_legend += 1;
            }
            if (reg.entities[pc.def_idx as usize].tags & tag_bit::RESONANCE) != 0 {
                p_res += 1;
            }
            let bank = (pk[4] >> BANK_SHIFT) & 0x07;
            if bank == target_bank::OPP_CHARS || bank == target_bank::OPP_SUMMONS {
                p_opp_tgt += 1;
            }
        }
        row[5] = p_event as f32 * INV_30;
        row[6] = p_equip as f32 * INV_30;
        row[7] = p_supp as f32 * INV_30;
        row[8] = p_food as f32 * INV_10;
        row[9] = p_fast as f32 * INV_10;
        row[10] = p_legend as f32;
        row[11] = p_res as f32 * 0.25;
        row[12] = p_opp_tgt as f32 * 0.25;
        row[13] = if !p.pile.is_empty() {
            (sum_cost as f32) / (p.pile.len() as f32) * INV_3
        } else {
            0.0
        };
        // Explicit wire-exact dice-team alignment features in [14..19] (own deck token only):
        // [active_match, char0_match, char1_match, char2_match, off_team_non_omni] * 0.125.
        let omni = p.dice.count_lane(0);
        let mut char_match = [0u8; 3];
        let mut team_elem_mask = 0u8;
        for (slot, ch) in p.characters.iter().enumerate() {
            if !ch.alive || usize::from(ch.def_idx) >= reg.characters.len() {
                continue;
            }
            let elem = if is_v2_reg {
                CHAR_ELEM_LUT[ch.def_idx as usize] & EF2_ELEM_MASK
            } else {
                tag_bit::element_from_tags(reg.characters[ch.def_idx as usize].tags) as u8
            };
            if (1..=7).contains(&elem) {
                char_match[slot] = omni.saturating_add(p.dice.count_lane(elem as usize));
                team_elem_mask |= 1u8 << elem;
            }
        }
        let mut off_team = 0u8;
        for lane in 1..=7usize {
            if (team_elem_mask & (1u8 << lane)) == 0 {
                off_team = off_team.saturating_add(p.dice.count_lane(lane));
            }
        }
        row[14] = p.active_slot().map_or(0, |s| char_match[s.min(2)]) as f32 * 0.125;
        row[15] = char_match[0] as f32 * 0.125;
        row[16] = char_match[1] as f32 * 0.125;
        row[17] = char_match[2] as f32 * 0.125;
        row[18] = off_team as f32 * 0.125;
    }

    // Note: row[19..24] remain 0.0 (and row[14..24] = 0.0 for opp) — `p.removed_entities`
    // is never populated by live `ShadowSession` and holds real `def_idx` for hidden discards.
    actor_out[base..base + TOKEN_FEAT_DIM].copy_from_slice(&row);
}

#[inline]
fn encode_history(
    history: &[HistoryEntry],
    me: u8,
    cur_round: u16,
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
        row[3] = if h.kind == crate::v2::rl::history_kind::PLAY_CARD {
            // Live `RemoveEntityEm` carries no `target_ids` for EventCards/EquipOverridden,
            // so zero `param` for PLAY_CARD to preserve 0.0 ULP train-serve parity.
            0.0
        } else {
            (h.param as f32) * 0.25
        };
        row[4] = (h.dice_spent as f32) * INV_5;
        row[5] = (i as f32) * INV_14;
        row[11] = (cur_round.saturating_sub(u16::from(h.round)).min(8) as f32) * 0.125;
        row[12] = ((h.meta & HistoryEntry::META_DICE_REM_MASK).min(16) as f32) * 0.0625;
        row[13] = f32::from(u8::from((h.meta & HistoryEntry::META_CAUSED_KO) != 0));
        row[14] = f32::from(u8::from(
            (h.meta & HistoryEntry::META_OPP_DECLARED_END) != 0,
        ));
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
        const { assert!(TOTAL_LUT_BYTES <= 21 * 1024) };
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
        assert!(
            tids.iter()
                .all(|&id| (0..DENSE_VOCAB_SIZE as i32).contains(&id))
        );
        assert!(
            eq.iter()
                .all(|&id| (0..DENSE_VOCAB_SIZE as i32).contains(&id))
        );

        let remap = build_dense_to_vocab_lut();
        assert_eq!(remap.len(), DENSE_VOCAB_SIZE);
        assert!(remap.iter().all(|&id| (0..VOCAB_SIZE as i32).contains(&id)));
        let sem = build_static_sem_table();
        assert_eq!(sem.len(), VOCAB_SIZE * STATIC_SEM_DIM);
        assert!(sem.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn five_bank_target_routing_covers_all_banks_accurately() {
        let cases = [
            (332006u32, target_bank::NONE),
            (332004u32, target_bank::NONE),
            (311101u32, target_bank::MY_CHARS),
            (333006u32, target_bank::MY_CHARS),
            (116121u32, target_bank::OPP_CHARS),
            (322001u32, target_bank::MY_SUPPORTS),
            (332029u32, target_bank::MY_SUPPORTS),
            (332053u32, target_bank::MY_SUPPORTS),
            (332012u32, target_bank::MY_SUMMONS),
            (332054u32, target_bank::MY_SUMMONS),
            (332013u32, target_bank::OPP_SUMMONS),
        ];
        for (oid, expected_bank) in cases {
            let didx = REGISTRY_V2.find_entity(oid).expect("card exists");
            assert_eq!(
                entity_target_bank(&REGISTRY_V2, didx),
                expected_bank,
                "card {oid} target_bank mismatch"
            );
        }
        // Verify hand token one-hot routing slots [14..19]
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            5,
        )
        .unwrap();
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].hands.clear();
        for (i, &(oid, _)) in [
            (311101u32, target_bank::MY_CHARS),
            (116121u32, target_bank::OPP_CHARS),
            (332029u32, target_bank::MY_SUPPORTS),
            (332012u32, target_bank::MY_SUMMONS),
            (332013u32, target_bank::OPP_SUMMONS),
        ]
        .iter()
        .enumerate()
        {
            game.state.players[0]
                .hands
                .push(crate::v2::state::CardInst {
                    uid: crate::v2::types::Uid(500 + i as u16),
                    def_idx: REGISTRY_V2.find_entity(oid).unwrap(),
                    entry_status: crate::v2::types::EntryStatusKind::Settled,
                    vars: [0; 4],
                    not_initial: false,
                    uninit_vars: false,
                    is_revealed: false,
                });
        }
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
        for h in 0..5usize {
            let base = GLOBAL_FEAT_DIM + (MY_HANDS_TOK_START + h) * TOKEN_FEAT_DIM;
            for b in 0..5usize {
                assert_eq!(
                    actor[base + HAND_BANK_FEAT_START + b],
                    if b == h { 1.0 } else { 0.0 },
                    "hand {h} bank bit {b}"
                );
            }
        }
    }

    #[test]
    fn select_candidates_multihot_aura_and_zero_opp_leak_invariants() {
        use crate::v2::types::AuraKind;

        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            17,
        )
        .unwrap();
        let d_a = REGISTRY_V2.find_entity(332012).unwrap();
        let d_b = REGISTRY_V2.find_entity(332013).unwrap();
        game.state.waiting = WaitingV2::SelectCard {
            who: 0,
            count: 2,
            candidates: [d_a, d_b, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            kind: 3,
        };
        game.state.players[0].characters[0].aura = AuraKind::CryoDendro;
        game.state.extensions.non_initial_played[1].push(d_a);
        game.state.extensions.non_initial_played[1].push(d_b);

        let mut actor_a = [0.0f32; ACTOR_OBS_DIM];
        let mut tids_a = [0i32; NUM_ENTITY_TOKENS];
        let mut eq_a = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            &[],
            0,
            &mut actor_a,
            &mut tids_a,
            &mut eq_a,
        );

        // SelectCard candidates encoded accurately
        assert_eq!(
            tids_a[SELECT_CANDS_TOK_START],
            ENTITY_ID_BASE + i32::from(d_a)
        );
        assert_eq!(
            tids_a[SELECT_CANDS_TOK_START + 1],
            ENTITY_ID_BASE + i32::from(d_b)
        );
        assert_eq!(tids_a[SELECT_CANDS_TOK_START + 2], 0);

        // CryoDendro (0x71 = 113) sets both Cryo [8] and Dendro [12]
        let c0_base = GLOBAL_FEAT_DIM + MY_CHARS_TOK_START * TOKEN_FEAT_DIM;
        assert_eq!(actor_a[c0_base + 8], 1.0);
        assert_eq!(actor_a[c0_base + 9], 0.0);
        assert_eq!(actor_a[c0_base + 12], 1.0);

        // Mutating SelectCard.kind, opp non_initial_played, and opp pile contents must NOT change actor_obs!
        game.state.waiting = WaitingV2::SelectCard {
            who: 0,
            count: 2,
            candidates: [d_a, d_b, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            kind: 0,
        };
        game.state.extensions.non_initial_played[1].clear();
        for c in game.state.players[1].pile.as_mut_slice() {
            c.def_idx = d_b;
        }
        let mut actor_b = [0.0f32; ACTOR_OBS_DIM];
        let mut tids_b = [0i32; NUM_ENTITY_TOKENS];
        let mut eq_b = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            &[],
            0,
            &mut actor_b,
            &mut tids_b,
            &mut eq_b,
        );
        assert_eq!(
            actor_a, actor_b,
            "secret opp/kind fields leaked into actor_obs"
        );
        assert_eq!(tids_a, tids_b);
    }

    #[test]
    fn four_skill_char_and_technique_do_not_collide() {
        use crate::action::{IDX_SKILL_BASE, IDX_TECHNIQUE};
        use crate::v2::state::{CharEntityInst, DicePoolV2};
        use crate::v2::types::{EntryStatusKind, PhaseKind, Uid};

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
            "Technique must map to dedicated IDX_TECHNIQUE (121)"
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
        assert_eq!(
            tids[ACTIVE_SKILLS_TOK_START + 4],
            SKILL_ID_BASE + i32::from(REGISTRY_V2.entities[tech_def as usize].technique_skill)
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
    fn unified_char_entities_preserve_trigger_order_and_capacity() {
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
            .position(|e| e.kind == EntityKind::Equipment && !e.var_configs.is_empty())
            .expect("stateful equipment exists") as u16;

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
        // Status-first pass emits statuses before stateful Equipment inside the 6-slot budget
        // (`MY_CHAR_STATUS_TOK_START = 65..71`).
        let expected = [st_id, st_id, st_id, st_id, st_id, st_id];
        assert_eq!(
            &tids[MY_CHAR_STATUS_TOK_START..MY_CHAR_STATUS_TOK_START + 6],
            &expected
        );
        assert_eq!(tids[OPP_CHAR_STATUS_TOK_START], 0);

        let expected_ent_idx = [0usize, 2, 0, 1, 2, 3];
        for (i, &exp_idx) in expected_ent_idx.iter().enumerate() {
            let base = GLOBAL_FEAT_DIM + (MY_CHAR_STATUS_TOK_START + i) * TOKEN_FEAT_DIM;
            assert_eq!(actor[base + 15], 0.0, "is_equipment at slot {i}");
            assert!(
                (actor[base + 14] - (exp_idx as f32) * INV_11).abs() < 1e-6,
                "original trigger order index at slot {i}"
            );
        }

        // Verify stateful equipment still appears when status count < 6, while zero-var static
        // equipment already present in `char_equip_ids` is skipped and Hexenzirkel dual-Talent
        // keeps its overwritten 1st Talent in `MY_CHAR_STATUS`.
        game.state.players[0].characters[2].entities.clear();
        let zero_var_eq = REGISTRY_V2
            .entities
            .iter()
            .position(|e| {
                e.kind == EntityKind::Equipment
                    && e.var_configs.is_empty()
                    && (e.tags & tag_bit::WEAPON) != 0
            })
            .expect("zero-var weapon exists") as u16;
        let talent1 = REGISTRY_V2
            .entities
            .iter()
            .position(|e| {
                e.kind == EntityKind::Equipment
                    && e.var_configs.is_empty()
                    && (e.tags & tag_bit::TALENT) != 0
            })
            .expect("zero-var talent1 exists") as u16;
        let talent2 = REGISTRY_V2
            .entities
            .iter()
            .enumerate()
            .skip(usize::from(talent1) + 1)
            .find(|(_, e)| {
                e.kind == EntityKind::Equipment
                    && e.var_configs.is_empty()
                    && (e.tags & tag_bit::TALENT) != 0
            })
            .map(|(i, _)| i as u16)
            .expect("zero-var talent2 exists");
        let c1 = &mut game.state.players[0].characters[1].entities;
        c1.push(CharEntityInst {
            uid: Uid(105),
            def_idx: zero_var_eq,
            entry_status: EntryStatusKind::Settled,
            vars: [0, 0, 0],
        });
        c1.push(CharEntityInst {
            uid: Uid(106),
            def_idx: talent1,
            entry_status: EntryStatusKind::Settled,
            vars: [0, 0, 0],
        });
        c1.push(CharEntityInst {
            uid: Uid(107),
            def_idx: talent2,
            entry_status: EntryStatusKind::Settled,
            vars: [0, 0, 0],
        });
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            &[],
            0,
            &mut actor,
            &mut tids,
            &mut eq,
        );
        let status_slice = &tids[MY_CHAR_STATUS_TOK_START..MY_CHAR_STATUS_TOK_START + 6];
        let zv_id = ENTITY_ID_BASE + i32::from(zero_var_eq);
        let t1_id = ENTITY_ID_BASE + i32::from(talent1);
        let t2_id = ENTITY_ID_BASE + i32::from(talent2);
        assert!(
            status_slice.contains(&eq_id),
            "stateful equip must remain in CHAR_STATUS"
        );
        assert!(
            !status_slice.contains(&zv_id),
            "zero-var static weapon already in char_equip_ids must be skipped"
        );
        assert!(
            status_slice.contains(&t1_id),
            "overwritten 1st Talent of dual-Talent char must remain in CHAR_STATUS"
        );
        assert!(
            !status_slice.contains(&t2_id),
            "2nd Talent stored in char_equip_ids must be skipped"
        );
    }

    #[test]
    fn v6_final_g132_globals_char_slot_and_opp_known_hand_invariants() {
        let reg = &REGISTRY_V2;
        let strategize = reg.find_entity(332004).expect("332004 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let sweet_madame = reg.find_entity(333005).expect("333005 exists");
        let cards = [332004u32; 30];
        let mut game = GameV2::new_game(
            reg,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            314,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 1 };
        game.state.round = 3;
        game.state.round_first_player = 1;
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].characters[0].hp = 7;
        game.state.players[0].characters[0].hp = 4;

        // Publicly played bucket for seat 0 (opponent of seat 1)
        let paimon_bucket = threat_bucket_for_def(reg, paimon).expect("paimon bucket");
        game.state.public_played_buckets[0][paimon_bucket] = 2;

        // Seat 1's own pile has 1x sweet_madame and rest strategize
        let sm_bucket = threat_bucket_for_def(reg, sweet_madame).expect("sweet madame bucket");
        if let Some(c) = game.state.players[1].pile.as_mut_slice().first_mut() {
            c.def_idx = sweet_madame;
        }

        // Seat 0's hand: slot 0 unrevealed, slot 1 revealed (paimon)
        game.state.players[0].hands.clear();
        game.state.players[0]
            .hands
            .push(crate::v2::state::CardInst {
                uid: crate::v2::types::Uid(701),
                def_idx: strategize,
                entry_status: crate::v2::types::EntryStatusKind::Settled,
                not_initial: false,
                uninit_vars: false,
                is_revealed: false,
                vars: [1, 2, 3, 0],
            });
        game.state.players[0]
            .hands
            .push(crate::v2::state::CardInst {
                uid: crate::v2::types::Uid(702),
                def_idx: paimon,
                entry_status: crate::v2::types::EntryStatusKind::Settled,
                not_initial: true,
                uninit_vars: false,
                is_revealed: true,
                vars: [4, 5, 6, 0],
            });

        let mut a0 = [0.0f32; ACTOR_OBS_DIM];
        let mut t0 = [0i32; NUM_ENTITY_TOKENS];
        let mut e0 = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(reg, &game.state, &[], 0, &mut a0, &mut t0, &mut e0);

        // Seat 1 perspective: is_seat_0 == 0.0, is_round_first_player == 1.0,
        // my_hp_sum = (7+10+10)/30, opp_hp_sum = (4+10+10)/30
        assert_eq!(a0[64], 0.0);
        assert_eq!(a0[65], 1.0);
        assert!((a0[66] - 27.0 * INV_30).abs() < 1e-6);
        assert!((a0[67] - 24.0 * INV_30).abs() < 1e-6);
        assert!((a0[68 + sm_bucket] - 0.25).abs() < 1e-6);
        assert!((a0[100 + paimon_bucket] - 0.5).abs() < 1e-6);

        // Character slot_idx encoded at feature slot 23
        for slot in 0..3usize {
            let base = GLOBAL_FEAT_DIM + (MY_CHARS_TOK_START + slot) * TOKEN_FEAT_DIM;
            assert!((a0[base + 23] - (slot as f32) * INV_3).abs() < 1e-6);
        }

        // Only revealed card (paimon at hand slot 1) is encoded at OPP_KNOWN_HAND_TOK_START (83)
        assert_eq!(
            t0[OPP_KNOWN_HAND_TOK_START],
            ENTITY_ID_BASE + i32::from(paimon)
        );
        assert_eq!(t0[OPP_KNOWN_HAND_TOK_START + 1], 0);
        let kh_base = GLOBAL_FEAT_DIM + OPP_KNOWN_HAND_TOK_START * TOKEN_FEAT_DIM;
        assert_eq!(a0[kh_base], 1.0);
        assert_eq!(a0[kh_base + 1], -1.0);
        assert!((a0[kh_base + 8] - 1.0 * INV_10).abs() < 1e-6);

        // Zero leak: mutating unrevealed card def_idx + revealed card vars/not_initial must NOT alter obs
        game.state.players[0].hands.as_mut_slice()[0].def_idx = sweet_madame;
        game.state.players[0].hands.as_mut_slice()[0].vars = [9, 9, 9, 0];
        game.state.players[0].hands.as_mut_slice()[1].vars = [8, 8, 8, 0];
        game.state.players[0].hands.as_mut_slice()[1].not_initial = false;
        let mut a1 = [0.0f32; ACTOR_OBS_DIM];
        let mut t1 = [0i32; NUM_ENTITY_TOKENS];
        let mut e1 = [0i32; CHAR_EQUIP_SLOTS];
        encode_actor_features(reg, &game.state, &[], 0, &mut a1, &mut t1, &mut e1);
        assert_eq!(a0, a1);
        assert_eq!(t0, t1);
        assert_eq!(e0, e1);
    }

    #[test]
    fn wire_safe_entity_vars_packs_multiple_desc_counters_without_overwrite() {
        use crate::v2::types::{EntityKind, RecreateBehavior, VarConfig};

        let make_ed = |vcs: &'static [VarConfig]| EntityDefV2 {
            official_id: 999999,
            kind: EntityKind::CombatStatus,
            tags: 0,
            listen_mask: 0,
            hand_listen_mask: 0,
            pile_listen_mask: 0,
            flags: 0,
            target_bank: target_bank::NONE,
            threat_bucket: 255,
            hand_order_sensitive: false,
            visible_var: VAR_DURATION,
            associated_ext_idx: 255,
            conflict_with: &[],
            var_configs: vcs,
            skills: &[],
            attachment_mods: &[],
            play_skill: crate::v2::types::INVALID_SKILL,
            technique_skill: crate::v2::types::INVALID_SKILL,
        };
        const FWD: [VarConfig; 3] = [
            VarConfig {
                var_id: VAR_DURATION,
                initial: 2,
                lower: 0,
                upper: 9,
                recreate: RecreateBehavior::Default,
            },
            VarConfig {
                var_id: VAR_DAMAGEVALUE,
                initial: 0,
                lower: 0,
                upper: 9,
                recreate: RecreateBehavior::Default,
            },
            VarConfig {
                var_id: VAR_SHIELD,
                initial: 0,
                lower: 0,
                upper: 9,
                recreate: RecreateBehavior::Default,
            },
        ];
        const REV: [VarConfig; 3] = [FWD[2], FWD[1], FWD[0]];
        let (vis_f, upr_f, hi_f, p_f, s_f) =
            wire_safe_entity_vars::<false>(&make_ed(&FWD), &[2, 4, 7], 0);
        let (vis_r, upr_r, hi_r, p_r, s_r) =
            wire_safe_entity_vars::<false>(&make_ed(&REV), &[7, 4, 2], 2);
        assert_eq!((vis_f, upr_f, hi_f), (0.5, 0.0, 0.0));
        assert_eq!((p_f, s_f), (1.0, 1.75));
        assert_eq!(
            (vis_r, upr_r, hi_r, p_r, s_r),
            (vis_f, upr_f, hi_f, p_f, s_f)
        );

        // Single non-visible counter stays in primary with secondary == 0.0
        const SINGLE: [VarConfig; 2] = [FWD[0], FWD[2]];
        let (_, _, _, p_s, s_s) = wire_safe_entity_vars::<false>(&make_ed(&SINGLE), &[2, 5], 0);
        assert_eq!((p_s, s_s), (1.25, 0.0));

        // Non-desc non-visible var never leaks into either primary or secondary
        const HIDDEN: [VarConfig; 2] = [
            FWD[0],
            VarConfig {
                var_id: 250,
                initial: 0,
                lower: 0,
                upper: 99,
                recreate: RecreateBehavior::Default,
            },
        ];
        let (_, _, _, p_h, s_h) = wire_safe_entity_vars::<false>(&make_ed(&HIDDEN), &[2, 19], 0);
        assert_eq!((p_h, s_h), (0.0, 0.0));
    }

    #[test]
    fn actor_obs_invariant_to_all_hidden_and_non_wire_fields() {
        use crate::v2::rl::{HistoryEntry, history_kind};
        use crate::v2::state::{DicePoolV2, RemovedInst, RngV2, SupportInst};
        use crate::v2::types::{DiceKind, EntryStatusKind, Uid};

        let reg = &REGISTRY_V2;
        let strategize = reg.find_entity(332004).expect("332004 exists");
        let paimon = reg.find_entity(322001).expect("322001 exists");
        let sweet_madame = reg.find_entity(333005).expect("333005 exists");
        let vanarana = reg.find_entity(321011).expect("321011 exists");
        let legend_def = reg
            .entities
            .iter()
            .position(|e| (e.tags & tag_bit::LEGEND) != 0)
            .expect("legend card exists") as u16;
        let cards = [332004u32; 30];
        let mut base = GameV2::new_game(
            reg,
            [1101, 1103, 1501],
            &cards,
            [1201, 1401, 1601],
            &cards,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        base.state.phase = PhaseKind::Action;
        base.state.waiting = WaitingV2::Action { who: 0 };
        base.state.players[0].active_char_uid = base.state.players[0].characters[0].uid;
        base.state.players[1].active_char_uid = base.state.players[1].characters[0].uid;
        base.state.players[0].dice = DicePoolV2::EMPTY;
        base.state.players[0].dice.add(DiceKind::Cryo, 4);
        base.state.players[1].dice = DicePoolV2::EMPTY;
        base.state.players[1].dice.add(DiceKind::Pyro, 2);
        base.state.players[1].dice.add(DiceKind::Hydro, 3);
        // Vanarana (321011): var[0] is visible counter; vars[1..3] are hidden stored dice d1/d2
        base.state.players[1].supports.push(SupportInst {
            uid: Uid(801),
            def_idx: vanarana,
            entry_status: EntryStatusKind::Settled,
            vars: [0, 1, 2, 0],
        });
        let base_hist = [HistoryEntry {
            kind: history_kind::ELEMENTAL_TUNING,
            actor: 1,
            def_idx: strategize,
            param: 1,
            dice_spent: 1,
            round: 2,
            meta: 4,
        }];

        let encode = |st: &GameStateV2, hist: &[HistoryEntry]| {
            let mut a = [0.0f32; ACTOR_OBS_DIM];
            let mut t = [0i32; NUM_ENTITY_TOKENS];
            let mut e = [0i32; CHAR_EQUIP_SLOTS];
            encode_actor_features(reg, st, hist, 0, &mut a, &mut t, &mut e);
            (a, t, e)
        };

        let (a0, t0, e0) = encode(&base.state, &base_hist);

        let mut mut_st = base.state;
        // 1. Both players' removed_entities (Item #1)
        mut_st.players[0].removed_entities.push(RemovedInst {
            uid: Uid(901),
            def_idx: legend_def,
            not_initial: false,
            ..RemovedInst::default()
        });
        mut_st.players[1].removed_entities.push(RemovedInst {
            uid: Uid(902),
            def_idx: sweet_madame,
            not_initial: false,
            ..RemovedInst::default()
        });
        mut_st.players[1].removed_entities.push(RemovedInst {
            uid: Uid(903),
            def_idx: legend_def,
            not_initial: false,
            ..RemovedInst::default()
        });
        // 2. Opponent hand card def_idx / not_initial / uninit_vars / vars (keep len & attachments)
        if let Some(hc) = mut_st.players[1].hands.as_mut_slice().first_mut() {
            hc.def_idx = legend_def;
            hc.not_initial = !hc.not_initial;
            hc.uninit_vars = !hc.uninit_vars;
            hc.vars = [7, 8, 9, 0];
        }
        // 3. Opponent pile card def_idx / not_initial / uninit_vars / vars + initial_pile_defs
        if let Some(pc) = mut_st.players[1].pile.as_mut_slice().first_mut() {
            pc.def_idx = paimon;
            pc.not_initial = !pc.not_initial;
            pc.uninit_vars = !pc.uninit_vars;
            pc.vars = [3, 4, 5, 0];
        }
        mut_st.players[1].initial_pile_defs.clear();
        mut_st.players[1].initial_pile_defs.push(sweet_madame);
        // 4. Own hand vars/uninit_vars & own pile permutation
        if let Some(hc) = mut_st.players[0].hands.as_mut_slice().first_mut() {
            hc.uninit_vars = !hc.uninit_vars;
            hc.vars = [5, 6, 7, 0];
        }
        if mut_st.players[0].pile.len() >= 2 {
            mut_st.players[0].pile.as_mut_slice().swap(0, 1);
        }
        // 5. Opponent dice element breakdown in Action phase (fixed total = 5)
        mut_st.players[1].dice = DicePoolV2::EMPTY;
        mut_st.players[1].dice.add(DiceKind::Dendro, 5);
        // 6. ext.non_initial_played[opp]
        mut_st.extensions.non_initial_played[1].push(888);
        // 7. Non-visible vars[1..3] on non-character entity (Vanarana d1/d2)
        mut_st.players[1].supports.as_mut_slice()[0].vars[1] = 6;
        mut_st.players[1].supports.as_mut_slice()[0].vars[2] = 7;
        // 8. rng, next_uid, step_count, opp can_charged
        mut_st.rng = RngV2::new_exact(999_999);
        mut_st.next_uid = 42_000;
        mut_st.step_count = 77;
        mut_st.players[1].can_charged = !mut_st.players[1].can_charged;

        // 9. Opponent ElementalTuning history entry def_idx
        let mut_hist = [HistoryEntry {
            kind: history_kind::ELEMENTAL_TUNING,
            actor: 1,
            def_idx: legend_def,
            param: 1,
            dice_spent: 1,
            round: 2,
            meta: 4,
        }];

        let (a1, t1, e1) = encode(&mut_st, &mut_hist);
        assert_eq!(a0, a1, "actor_obs leaked hidden/non-wire field");
        assert_eq!(t0, t1, "token_ids leaked hidden/non-wire field");
        assert_eq!(e0, e1, "char_equip_ids leaked hidden/non-wire field");

        // 9b. Verify v9 globals [132..144], MY_HANDS::row[11], ACTIVE_SKILLS::row[20], and HISTORY[14]
        //     are populated cleanly and `encode_my_deck_ids` is invariant to initial_pile_defs order.
        let mut d0 = [0i32; MY_DECK_SLOTS];
        let mut d1 = [0i32; MY_DECK_SLOTS];
        encode_my_deck_ids(&base, &mut d0);
        let mut shuffled_base = base;
        shuffled_base.state.players[0]
            .initial_pile_defs
            .as_mut_slice()
            .reverse();
        encode_my_deck_ids(&shuffled_base, &mut d1);
        assert_eq!(d0, d1, "encode_my_deck_ids must be sorted ascending");
        let h_base = GLOBAL_FEAT_DIM + HISTORY_TOK_START * TOKEN_FEAT_DIM;
        assert_eq!(a0[h_base + 12], 4.0 * 0.0625);
        assert_eq!(a0[132], 0.0);
        assert_eq!(a0[133], 1.0);

        // 10. SelectCard.kind invariance
        let mut sel0 = base.state;
        sel0.waiting = WaitingV2::SelectCard {
            who: 0,
            kind: 0,
            candidates: [strategize, paimon, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            count: 2,
        };
        let mut sel1 = sel0;
        sel1.waiting = WaitingV2::SelectCard {
            who: 0,
            kind: 3,
            candidates: [strategize, paimon, INVALID_DEF, INVALID_DEF, INVALID_DEF],
            count: 2,
        };
        assert_eq!(encode(&sel0, &[]), encode(&sel1, &[]));

        // 11. Roll+RerollDice: opp dice total (0, 1, 9, 16) and remaining must be invariant (8 -> 0.5)
        let mut roll_ref = base.state;
        roll_ref.phase = PhaseKind::Roll;
        roll_ref.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 1,
        };
        roll_ref.players[1].dice = DicePoolV2::EMPTY;
        roll_ref.players[1].dice.add(DiceKind::OmniOrAligned, 8);
        let r_ref = encode(&roll_ref, &[]);
        assert!((r_ref.0[16] - 0.5).abs() < 1e-6);
        for (cnt, rem) in [(0u8, 1u8), (1, 2), (9, 3), (16, 1)] {
            let mut st = roll_ref;
            st.waiting = WaitingV2::RerollDice {
                who: 0,
                remaining: rem,
            };
            st.players[1].dice = DicePoolV2::EMPTY;
            st.players[1].dice.add(DiceKind::Pyro, cnt);
            assert_eq!(
                encode(&st, &[]),
                r_ref,
                "Roll+RerollDice cnt={cnt} rem={rem}"
            );
        }

        // 12. Action+RerollDice (Toss-Up) MUST still expose exact opponent dice count
        let mut act_reroll = base.state;
        act_reroll.phase = PhaseKind::Action;
        act_reroll.waiting = WaitingV2::RerollDice {
            who: 0,
            remaining: 1,
        };
        act_reroll.players[1].dice = DicePoolV2::EMPTY;
        act_reroll.players[1].dice.add(DiceKind::Hydro, 3);
        let (ar, _, _) = encode(&act_reroll, &[]);
        assert!(
            (ar[16] - 3.0 * 0.0625).abs() < 1e-6,
            "Action+RerollDice must expose exact opp dice total (got {})",
            ar[16]
        );

        // 13. Non-wire usagePerRound count (Dawn Winery 321004) & duration (Citlali Nightsoul 111141)
        //     must be invariant while Citlali's real visible_var (vars[1] = nightsoul) IS encoded.
        use crate::v2::state::CharEntityInst;
        let dawn_winery = reg.find_entity(321004).expect("321004 exists");
        let citlali_ns = reg.find_entity(111141).expect("111141 exists");
        let mut vis0 = base.state;
        vis0.players[1].supports.push(SupportInst {
            uid: Uid(810),
            def_idx: dawn_winery,
            entry_status: EntryStatusKind::Settled,
            vars: [2, 0, 0, 0],
        });
        vis0.players[1].characters[0].entities.push(CharEntityInst {
            uid: Uid(811),
            def_idx: citlali_ns,
            entry_status: EntryStatusKind::Settled,
            vars: [2, 1, 0],
        });
        let mut vis1 = vis0;
        vis1.players[1]
            .supports
            .as_mut_slice()
            .last_mut()
            .unwrap()
            .vars[0] = 1;
        vis1.players[1].characters[0]
            .entities
            .as_mut_slice()
            .last_mut()
            .unwrap()
            .vars[0] = 1;
        assert_eq!(
            encode(&vis0, &[]),
            encode(&vis1, &[]),
            "non-wire usagePerRound/duration count must not change actor_obs"
        );
        let mut vis_ns = vis0;
        vis_ns.players[1].characters[0]
            .entities
            .as_mut_slice()
            .last_mut()
            .unwrap()
            .vars[1] = 4;
        assert_ne!(
            encode(&vis0, &[]).0,
            encode(&vis_ns, &[]).0,
            "Citlali Nightsoul visible_var (vars[1]) must be encoded"
        );
    }

    #[test]
    fn hidden_info_mutation_fuzz_is_bit_identical() {
        use crate::v2::generated::registry::REGISTRY_V2;
        use crate::v2::rl::{HistoryEntry, history_kind};
        use crate::v2::state::{
            CardInst, CharEntityInst, CombatStatusInst, GameConfigV2, SupportInst,
        };
        use crate::v2::types::{EntryStatusKind, PhaseKind, Uid};

        let reg = &REGISTRY_V2;
        let alt_card_defs: Vec<u16> = (0..reg.entities.len() as u16)
            .filter(|&d| reg.entities[d as usize].kind == EntityKind::EventCard)
            .take(16)
            .collect();
        assert!(alt_card_defs.len() >= 4);
        let cards = [332001u32; 30];
        let support_def = reg.find_entity(321004).expect("Dawn Winery exists");
        let citlali_ns = reg.find_entity(111141).expect("Citlali Nightsoul exists");
        let status_def = (0..reg.entities.len() as u16)
            .find(|&d| {
                let ed = &reg.entities[d as usize];
                ed.kind == EntityKind::CombatStatus && ed.visible_var == u8::MAX
            })
            .expect("combat status without visible var exists");
        let encode_bits = |st: &GameStateV2, hist: &[HistoryEntry]| {
            let mut obs = [0.0f32; ACTOR_OBS_DIM];
            let mut tok = [0i32; NUM_ENTITY_TOKENS];
            let mut eq = [0i32; CHAR_EQUIP_SLOTS];
            encode_actor_features(reg, st, hist, 0u128, &mut obs, &mut tok, &mut eq);
            let bits: Vec<u32> = obs.into_iter().map(f32::to_bits).collect();
            (bits, tok, eq)
        };

        for seed in 0u32..8 {
            let base = GameV2::new_game(
                reg,
                [1101, 1103, 1501],
                &cards,
                [1201, 1401, 1601],
                &cards,
                GameConfigV2::default(),
                0xA5A5_0000 ^ (seed.wrapping_mul(0x9E37_79B9)),
            )
            .unwrap();
            let mut st = base.state;
            st.phase = PhaseKind::Action;
            st.waiting = WaitingV2::RerollDice {
                who: 0,
                remaining: 1,
            };
            st.players[1].hands.clear();
            for (i, &def_idx) in alt_card_defs.iter().enumerate().take(3) {
                st.players[1].hands.push(CardInst {
                    uid: Uid(900 + i as u16),
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    not_initial: false,
                    uninit_vars: false,
                    is_revealed: false,
                    vars: [i as i32, (i + 1) as i32, (i + 2) as i32, 0],
                });
            }
            st.players[1].supports.push(SupportInst {
                uid: Uid(920),
                def_idx: support_def,
                entry_status: EntryStatusKind::Settled,
                vars: [1, 2, 3, 4],
            });
            st.players[1].combat_statuses.push(CombatStatusInst {
                uid: Uid(921),
                def_idx: status_def,
                entry_status: EntryStatusKind::Settled,
                vars: [1, 2, 3, 4, 5, 6],
            });
            st.players[1].characters[0].entities.push(CharEntityInst {
                uid: Uid(922),
                def_idx: citlali_ns,
                entry_status: EntryStatusKind::Settled,
                vars: [2, 1, 0],
            });
            let hist_base = [HistoryEntry {
                kind: history_kind::ELEMENTAL_TUNING,
                actor: 1,
                def_idx: alt_card_defs[0],
                param: 2,
                dice_spent: 1,
                round: 2,
                meta: 3,
            }];
            let ref_enc = encode_bits(&st, &hist_base);

            // Mutate hidden opp hand IDs/vars, opp pile order/IDs, opp tuning card ID,
            // RerollDice.remaining, and unrevealed non-char vars[1..2] (keeping visible vars intact).
            let mut mut_st = st;
            for (i, hc) in mut_st.players[1]
                .hands
                .as_mut_slice()
                .iter_mut()
                .enumerate()
            {
                if !hc.is_revealed {
                    let pick = ((seed as usize) + i * 3 + 5) % alt_card_defs.len();
                    hc.def_idx = alt_card_defs[pick];
                    hc.vars = [99 + i as i32, -42, 777, 0];
                }
            }
            let pile = mut_st.players[1].pile.as_mut_slice();
            if pile.len() >= 2 {
                pile.reverse();
                pile[0].def_idx = alt_card_defs[((seed as usize) + 7) % alt_card_defs.len()];
                pile[0].vars = [12, 34, 56, 0];
            }
            mut_st.waiting = WaitingV2::RerollDice {
                who: 0,
                remaining: ((seed as u8) % 5).saturating_add(2),
            };
            if let Some(sup) = mut_st.players[1].supports.as_mut_slice().last_mut() {
                sup.vars[1] = 88;
                sup.vars[2] = 99;
            }
            if let Some(cs) = mut_st.players[1].combat_statuses.as_mut_slice().last_mut() {
                cs.vars[1] = 66;
                cs.vars[2] = 77;
            }
            if let Some(ce) = mut_st.players[1].characters[0]
                .entities
                .as_mut_slice()
                .last_mut()
            {
                ce.vars[2] = 55;
            }
            let hist_mut = [HistoryEntry {
                kind: history_kind::ELEMENTAL_TUNING,
                actor: 1,
                def_idx: alt_card_defs[((seed as usize) + 11) % alt_card_defs.len()],
                param: 2,
                dice_spent: 1,
                round: 2,
                meta: 3,
            }];
            let mut_enc = encode_bits(&mut_st, &hist_mut);
            assert_eq!(
                ref_enc, mut_enc,
                "hidden-info mutation leaked into encoded obs/tok/eq for seed={seed}"
            );
        }
    }

    #[test]
    fn encode_opp_hand_ids_matches_opp_hand_and_stays_in_vocab() {
        let reg = &REGISTRY_V2;
        let deck = [332004u32; 30];
        let game = GameV2::new_game(
            reg,
            [1101, 1201, 1301],
            &deck,
            [1401, 1501, 1601],
            &deck,
            crate::v2::state::GameConfigV2::default(),
            7,
        )
        .expect("game");
        let me = usize::from(game.state.current_actor().unwrap_or(0) & 1);
        let opp = me ^ 1;
        let expected_n = game.state.players[opp].hands.len().min(OPP_HAND_SLOTS);
        assert!(expected_n > 0);
        let mut out = [-1i32; OPP_HAND_SLOTS];
        encode_opp_hand_ids(&game, &mut out);
        for (h, &id) in out.iter().enumerate() {
            if h < expected_n {
                let hc = game.state.players[opp].hands.as_slice()[h];
                assert_eq!(id, ENTITY_ID_BASE + i32::from(hc.def_idx));
                assert!(id > 0 && (id as usize) < DENSE_VOCAB_SIZE);
            } else {
                assert_eq!(id, 0);
            }
        }
    }

    #[test]
    fn bus96_prio_feat_matches_zone_boundaries_and_is_finite() {
        assert!(BUS96_PRIO_FEAT.iter().all(|v| v.is_finite()));
        assert_eq!(&BUS96_PRIO_FEAT[0..3], &[1.0, 1.0, 0.0]);
        assert_eq!(
            &BUS96_PRIO_FEAT[OPP_CHARS_TOK_START * 3..(OPP_CHARS_TOK_START + 1) * 3],
            &[-1.0, 1.0, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[MY_HANDS_TOK_START * 3..(MY_HANDS_TOK_START + 1) * 3],
            &[1.0, 0.3, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[(MY_HANDS_TOK_START + 9) * 3..(MY_HANDS_TOK_START + 10) * 3],
            &[1.0, 0.3, 1.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[GLOBAL_CLS_TOK_IDX * 3..(GLOBAL_CLS_TOK_IDX + 1) * 3],
            &[0.0, 0.0, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[MY_DECK_TOK_IDX * 3..(MY_DECK_TOK_IDX + 1) * 3],
            &[1.0, 0.1, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[REGISTER_TOK_IDX * 3..(REGISTER_TOK_IDX + 1) * 3],
            &[0.0, 0.0, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[HISTORY_TOK_START * 3..(HISTORY_TOK_START + 1) * 3],
            &[0.0, -0.2, 0.0]
        );
        assert_eq!(
            &BUS96_PRIO_FEAT[OPP_DECK_TOK_IDX * 3..(OPP_DECK_TOK_IDX + 1) * 3],
            &[-1.0, 0.1, 0.0]
        );
    }
}
