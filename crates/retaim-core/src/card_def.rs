// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Static compile-time card, character, skill, summon, and status definitions.
// All tables are sorted by `official_id` for O(log N) binary search with zero heap allocation.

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
    /// Target one of our alive characters (0..3)
    MyAliveChar = 1,
    /// Target one of our injured alive characters (0..3)
    MyInjuredChar = 2,
    /// Target one of opponent's alive characters (0..3)
    OppAliveChar = 3,
    /// Must target a specific friendly character matching weapon tag or talent char ID
    MyMatchingChar = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectOp {
    DamageActive { dmg_type: DamageType, value: i8 },
    DamageOppStandby { dmg_type: DamageType, value: i8 },
    HealTarget { value: i8 },
    HealAllMy { value: i8 },
    DrawCards { count: u8 },
    GenerateDice { dice_type: DiceType, count: u8 },
    GainEnergy { value: u8 },
    CreateSummon { summon_id: OfficialId },
    AddCombatStatus { status_id: OfficialId },
    AddCharStatus { status_id: OfficialId, on_opp: bool },
    ConvertToOmni { count: u8 },
    SwitchNextMyChar,
    ForceSwitchOpp,
    ApplySelfAura { dmg_type: DamageType },
    CreateHandCard { card_id: OfficialId },
    TriggerSkill { skill_id: OfficialId },
    GainShield { value: i8 },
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
    /// Bitmask from `types::char_tag` (weapon type + faction).
    pub tags: u32,
    pub skills: &'static [OfficialId],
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
        elem_filter: Option<DamageType>,
        consume_usage: bool,
        per_round_limit: u8,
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
    /// Required weapon tag bit (`char_tag::SWORD` etc., 0 = any) for weapon cards.
    pub weapon_tag: u32,
    /// If Talent card, official ID of required character (0 = none).
    pub talent_char_id: OfficialId,
    pub play_ops: &'static [EffectOp],
    pub initial_usage: u8,
    pub listen_mask: u64,
    pub ongoing_trigger: Option<TriggerKind>,
}

/// Static registry sorted by `official_id` providing O(log N) binary search and O(1) slice indexing.
pub struct Registry {
    pub characters: &'static [CharacterDef],
    pub skills: &'static [SkillDef],
    pub cards: &'static [CardDef],
    pub summons: &'static [SummonDef],
    pub statuses: &'static [StatusDef],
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
