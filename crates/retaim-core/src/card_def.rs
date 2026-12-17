// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Static compile-time card, character, skill, summon, and status definitions.
// All cross-references are pre-resolved to dense `DefIdx` at codegen time for O(1) hot-path indexing.

use crate::dice::DiceCost;
use crate::types::{CardKind, DamageType, DefIdx, DiceType, EquipmentSlot, OfficialId, SkillType};

/// Event subscription bitmask (64-bit). Checked in 1 CPU cycle to short-circuit unsubscribed events.
pub mod event_mask {
    pub const NONE: u64 = 0;
    pub const ON_END_PHASE: u64 = 1 << 0;
    pub const ON_ROUND_START: u64 = 1 << 1;
    pub const ON_INCREASE_DAMAGE: u64 = 1 << 2;
    pub const ON_REDUCE_DAMAGE: u64 = 1 << 3;
    pub const ON_USE_SKILL: u64 = 1 << 4;
    pub const ON_PLAY_CARD: u64 = 1 << 5;
    pub const ON_SWITCH_ACTIVE: u64 = 1 << 6;
    pub const MODIFY_ACTION_COST: u64 = 1 << 7;
    pub const MODIFY_ACTION_FAST: u64 = 1 << 8;
    pub const ON_AFTER_DAMAGE: u64 = 1 << 9;
    pub const ON_BEFORE_ACTION: u64 = 1 << 10;
    pub const ON_DECLARE_END: u64 = 1 << 11;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum CardTargetKind {
    #[default]
    None = 0,
    MyAliveChar = 1,
    MyInjuredChar = 2,
    OppAliveChar = 3,
    MyMatchingChar = 4,
}

/// Pre-resolved O(1) effect primitive executed with zero binary search and zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectOp {
    DamageActive { dmg_type: DamageType, value: i8 },
    DamageOppStandby { dmg_type: DamageType, value: i8 },
    HealTarget { value: i8 },
    HealAllMy { value: i8 },
    DrawCards { count: u8 },
    GenerateDice { dice_type: DiceType, count: u8 },
    GainEnergy { value: u8 },
    GainStandbyEnergy { value: u8 },
    SelfDamage { value: i8, min_hp: i8 },
    CreateSummon { summon_idx: DefIdx },
    AddCombatStatus { status_idx: DefIdx },
    AddCharStatus { status_idx: DefIdx, on_opp: bool },
    ConvertToOmni { count: u8 },
    SwitchNextMyChar,
    ForceSwitchOpp { prev: bool },
    ApplySelfAura { dmg_type: DamageType },
    CreateHandCard { card_idx: DefIdx },
    TriggerSkill { skill_idx: DefIdx },
    GainShield { value: i8 },
    AddShieldToCombatStatus { value: i8 },
    TransferStandbyEnergy,
    IncreaseMaxHp { value: i8 },
    DiscardLowestHand,
}

#[derive(Clone, Copy, Debug)]
pub struct SkillDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub skill_type: SkillType,
    pub cost: DiceCost,
    pub gain_energy: bool,
    pub ops: &'static [EffectOp],
}

#[derive(Clone, Copy, Debug)]
pub struct CharacterDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub element: DiceType,
    pub max_hp: i8,
    pub max_energy: u8,
    pub tags: u32,
    /// Pre-resolved indices into `Registry::skills` (O(1) lookup on hot path).
    pub skill_idxs: &'static [DefIdx],
    pub listen_mask: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum TriggerKind {
    None,
    EndPhaseOps {
        ops: &'static [EffectOp],
    },
    RoundStartOps {
        ops: &'static [EffectOp],
    },
    IncreaseDamage {
        delta: i8,
        skill_filter: Option<SkillType>,
        elem_mask: u16,
        consume_usage: bool,
        per_round_limit: u8,
        min_hp: u8,
        require_shield: bool,
    },
    DoubleDamage {
        consume_usage: bool,
    },
    ReduceDamage {
        delta: i8,
        min_trigger_dmg: i8,
        is_shield: bool,
        consume_usage: bool,
    },
    InfuseNormal {
        dmg_type: DamageType,
    },
    AfterNormalAttack {
        ops: &'static [EffectOp],
    },
    AfterSkillOps {
        skill_filter: Option<SkillType>,
        per_round_limit: u8,
        ops: &'static [EffectOp],
    },
    DisableSkill,
    ModifySwitch {
        cost_reduction: u8,
        make_fast: bool,
        per_round_limit: u8,
        consume_usage: bool,
    },
    ModifyCardOrSkillCost {
        for_skill: bool,
        for_card: bool,
        for_talent: bool,
        elem_filter: DiceType,
        cost_reduction: u8,
        per_round_limit: u8,
        consume_usage: bool,
    },
    LibenCollect,
}

#[derive(Clone, Copy, Debug)]
pub struct SummonDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub initial_usage: u8,
    pub max_usage: u8,
    pub append_usage: bool,
    pub listen_mask: u64,
    pub trigger: TriggerKind,
}

#[derive(Clone, Copy, Debug)]
pub struct StatusDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub initial_usage: u8,
    pub max_usage: u8,
    pub one_duration: bool,
    pub is_combat: bool,
    pub listen_mask: u64,
    pub trigger: TriggerKind,
}

#[derive(Clone, Copy, Debug)]
pub struct CardDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub kind: CardKind,
    pub cost: DiceCost,
    pub is_fast: bool,
    pub is_food: bool,
    pub is_legend: bool,
    pub target_kind: CardTargetKind,
    pub equipment_slot: EquipmentSlot,
    pub weapon_tag: u32,
    pub talent_char_id: OfficialId,
    pub play_ops: &'static [EffectOp],
    pub initial_usage: u8,
    pub listen_mask: u64,
    pub ongoing_triggers: &'static [TriggerKind],
}

/// Static registry sorted by `official_id` with pre-resolved system indices for O(1) execution.
pub struct Registry {
    pub characters: &'static [CharacterDef],
    pub skills: &'static [SkillDef],
    pub cards: &'static [CardDef],
    pub summons: &'static [SummonDef],
    pub statuses: &'static [StatusDef],
    pub frozen_status_idx: DefIdx,
    pub crystallize_shield_idx: DefIdx,
    pub burning_flame_summon_idx: DefIdx,
    pub dendro_core_idx: DefIdx,
    pub catalyze_field_idx: DefIdx,
    pub reflection_summon_idx: DefIdx,
    pub inspiration_field_idx: DefIdx,
    pub ayaka_infusion_idx: DefIdx,
    pub ayaka_senho_idx: DefIdx,
    pub oz_summon_idx: DefIdx,
    pub oz01_summon_idx: DefIdx,
    pub golden_chalice_idx: DefIdx,
    pub bountiful_core_idx: DefIdx,
    pub lingering_aeon_idx: DefIdx,
    pub electro_infusion_idx: DefIdx,
    pub lightning_stiletto_card_idx: DefIdx,
}

impl Registry {
    #[inline]
    pub fn find_character_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.characters
            .binary_search_by_key(&id, |c| c.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_skill_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.skills
            .binary_search_by_key(&id, |s| s.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_card_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.cards
            .binary_search_by_key(&id, |c| c.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_summon_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.summons
            .binary_search_by_key(&id, |s| s.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_status_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.statuses
            .binary_search_by_key(&id, |s| s.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }
}
