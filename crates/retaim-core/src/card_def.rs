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
    // Fine-grained hot-path gating bits (0 bytes added to GameState; OR'd into PlayerState::listen_mask).
    pub const HAS_SWITCH_MOD: u64 = 1 << 12;
    pub const HAS_OPP_SWITCH_MOD: u64 = 1 << 13;
    pub const HAS_CARD_COST_MOD: u64 = 1 << 14;
    pub const HAS_SKILL_COST_MOD: u64 = 1 << 15;
    pub const HAS_CUSTOM_BEFORE_ACTION: u64 = 1 << 16;
    pub const HAS_EMPEROR_CHAR: u64 = 1 << 17;
    pub const HAS_DRAW_HOOK: u64 = 1 << 18;
    pub const HAS_MEMENTO_LENS: u64 = 1 << 19;
    pub const HAS_DARK_SHADOW: u64 = 1 << 20;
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
    MyStandbyChar = 5,
    MyDefeatedChar = 6,
    MyMonsterChar = 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum CardPlayFilter {
    #[default]
    None = 0,
    NeedAlive2 = 1,
    NeedActiveEnergyNotFull = 2,
    NeedCalxsArts = 3,
    NeedWeaponOrArtifact = 4,
    NeedZeroDice = 5,
    NeedTwoTalentsR1 = 6,
    NeedThreeElements = 7,
    NeedPyroElectroOnly = 8,
    NeedDendroReaction = 9,
    NeedAllyDefeated = 10,
    NeedEquippedWeapon = 11,
    NeedEquippedArtifact = 12,
    NeedEquippedTechnique = 13,
    NeedMySummon = 14,
    NeedOppSummon = 15,
    NeedTwoTotalSummons = 16,
    NeedMySupport = 17,
    NeedOppEntities4 = 18,
    NeedOppHandsGt5 = 19,
    NeedAnyEnergyNotFull = 20,
    NeedAnyInjured = 21,
    NeedSameAttrPair = 22,
    NeedTargetNoNightsoul = 23,
    NeedHandCost3 = 24,
    NeedAllNotSatiated = 25,
    NeedActiveNeferNotDisabled = 26,
    NeedNoLumiSummon = 27,
    NeedActiveTarget = 28,
    NeedPankration = 29,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DrawFilter {
    Any = 0,
    Food = 1,
    Weapon = 2,
    Artifact = 3,
    Talent = 4,
    Technique = 5,
    Place = 6,
}

/// Pre-resolved O(1) effect primitive executed with zero binary search and zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectOp {
    DamageActive {
        dmg_type: DamageType,
        value: i8,
    },
    /// Deal damage to opponent's next alive character (`$.opp.next`, e.g. Kachina `TurboTwirlyLetItRip`).
    DamageOppNext {
        dmg_type: DamageType,
        value: i8,
    },
    DamageOppStandby {
        dmg_type: DamageType,
        value: i8,
    },
    DamageActiveIfOppEnergyLe {
        dmg_type: DamageType,
        max_energy: u8,
        then_val: i8,
        else_val: i8,
    },
    DamageActiveByTeamElement {
        value: i8,
    },
    DamageActiveIfPlunging {
        dmg_type: DamageType,
        plunging_val: i8,
        normal_val: i8,
    },
    DamageActiveIfSummon {
        summon_idx: DefIdx,
        dmg_type: DamageType,
        value_with: i8,
        value_without: i8,
    },
    GainEnergyIfNoSummon {
        summon_idx: DefIdx,
        value: u8,
    },
    FurinaSalonTick,
    FurinaSingerTick,
    SnappySilhouetteTick,
    HealTarget {
        value: i8,
    },
    HealAllMy {
        value: i8,
    },
    HealStandby {
        value: i8,
    },
    HealMostInjured {
        value: i8,
    },
    HealSelfIfHpLe {
        value: i8,
        max_hp: i8,
    },
    DrawCards {
        count: u8,
    },
    DrawOppCards {
        count: u8,
    },
    DrawFiltered {
        count: u8,
        filter: DrawFilter,
    },
    DrawByDef {
        count: u8,
        card_idx: DefIdx,
    },
    DrawUpTo {
        target: u8,
        both_players: bool,
    },
    GenerateDice {
        dice_type: DiceType,
        count: u8,
    },
    GenerateDiceByTeamElements,
    GenerateTeamElementDice,
    GenerateSelfElementDice {
        count: u8,
    },
    AttachCostReductionRandomHand,
    AttachConductiveOppHand {
        count: u8,
    },
    FrostgroveSkill,
    SeatsSacredToggle,
    DamageActiveFromCounter {
        dmg_type: DamageType,
    },
    TransformTargetChar {
        from_idx: DefIdx,
        to_idx: DefIdx,
    },
    GainSpecialEnergy {
        value: u8,
        max_val: u8,
    },
    GainEnergy {
        value: u8,
    },
    GainStandbyEnergy {
        value: u8,
    },
    GainOneStandbyEnergy {
        value: u8,
    },
    GainFirstNotFullEnergy {
        value: u8,
    },
    GainEnergyIfZero {
        value: u8,
    },
    SelfDamage {
        value: i8,
        min_hp: i8,
    },
    CreateSummon {
        summon_idx: DefIdx,
        on_opp: bool,
    },
    CreateSupport {
        card_idx: DefIdx,
        on_opp: bool,
    },
    AddCombatStatus {
        status_idx: DefIdx,
    },
    AddOppCombatStatus {
        status_idx: DefIdx,
    },
    DamageSelfActive {
        dmg_type: DamageType,
        value: i8,
    },
    AddCharStatus {
        status_idx: DefIdx,
        on_opp: bool,
    },
    ConvertToOmni {
        count: u8,
    },
    SwitchNextMyChar,
    ForceSwitchOpp {
        prev: bool,
    },
    ApplyAura {
        dmg_type: DamageType,
        on_opp: bool,
    },
    CreateHandCard {
        card_idx: DefIdx,
    },
    CreatePileCards {
        card_idx: DefIdx,
        count: u8,
        on_opp: bool,
    },
    CreateRandomHandCards {
        count: u8,
        fallback_card_idx: DefIdx,
    },
    TriggerSkill {
        skill_idx: DefIdx,
    },
    GainShield {
        value: i8,
    },
    AddShieldToCombatStatus {
        value: i8,
    },
    TransferStandbyEnergy,
    IncreaseMaxHp {
        value: i8,
    },
    DiscardLowestHand,
    DiscardHighestHand {
        count: u8,
    },
    UndrawHighestHand {
        count: u8,
    },
    UndrawOppHighestHand {
        count: u8,
    },
    StealOppHighestHand,
    UndrawAndRedrawMin {
        count: u8,
    },
    Adventure,
    WaterAndJustice,
    InEveryHouseAStove,
    AbyssalSummons,
    EremiteTeatime,
    NarzissenkreuzAdventure,
    RouletteSpecial,
    FurinaTalentSkill,
    PlungingStrike,
    TartagliaBurst,
    SethosNormalPassive,
    XilonenBurst,
    SkirkBurst,
    RhodeiaSummon {
        count: u8,
    },
    ChioriSummon,
}

#[derive(Clone, Copy, Debug)]
pub struct SkillDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub skill_type: SkillType,
    pub cost: DiceCost,
    pub gain_energy: bool,
    /// If non-zero, only castable by the character with this exact `official_id`.
    pub only_char_id: OfficialId,
    /// If not `INVALID_DEF`, skill cannot be cast while active character has this status.
    pub forbid_status_idx: DefIdx,
    /// True if skill uses `special_energy` (e.g. Skirk `serpentsSubtlety`, Mavuika `fightingSpirit`).
    pub uses_special_energy: bool,
    /// True if skill has a once-per-round `canE` limit (e.g. Skirk `HavocWarp`).
    pub once_per_round: bool,
    /// True if skill is a `prepared` / `hidden` skill (cannot be cast manually from action menu,
    /// while retaining its real `skill_type` when auto-executed).
    pub is_prepared: bool,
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
    /// Passive `on selfActivated` ops executed when the game starts (after initial actives settle).
    pub init_ops: &'static [EffectOp],
    pub listen_mask: u64,
    pub special_flags: u32,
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
    BeforeActionOps {
        per_round_limit: u8,
        ops: &'static [EffectOp],
    },
    DeclareEndOps {
        switch_to_owner: bool,
        ops: &'static [EffectOp],
    },
    OnSwitchActiveOps {
        per_round_limit: u8,
        ops: &'static [EffectOp],
    },
    OnDamagedOps {
        per_round_limit: u8,
        ops: &'static [EffectOp],
    },
    OnReactionDisposeCreateCard {
        reaction_mask: u32,
        card_idx: DefIdx,
    },
    IncreaseDamage {
        delta: i8,
        skill_filter: Option<SkillType>,
        elem_mask: u16,
        consume_usage: bool,
        per_round_limit: u8,
        min_hp: u8,
        require_shield: bool,
        skill_only: bool,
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
    /// Enemy/self takes increased damage (`on increaseDamaged`, e.g. Xilonen `216113..216117`, Dvalin `125021`).
    IncreaseDamaged {
        delta: i8,
        elem_mask: u16,
        consume_usage: bool,
    },
    InfuseNormal {
        dmg_type: DamageType,
        normal_only: bool,
    },
    AfterNormalAttack {
        ops: &'static [EffectOp],
    },
    AfterSkillOps {
        skill_filter: Option<SkillType>,
        per_round_limit: u8,
        trigger_on_creating_skill: bool,
        charged_only: bool,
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
        charged_only: bool,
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
    pub special_flags: u32,
    pub trigger: TriggerKind,
}

#[derive(Clone, Copy, Debug)]
pub struct StatusDef {
    pub official_id: OfficialId,
    pub name: &'static str,
    pub initial_usage: u8,
    pub max_usage: u8,
    pub append_usage: bool,
    /// Round duration (`0` = no round expiry, `1` = `oneDuration`/`duration 1`, `2+` = `duration N`).
    pub duration: u8,
    pub is_combat: bool,
    pub is_nightsoul: bool,
    /// If not `INVALID_DEF`, active character automatically casts this prepared skill on their next turn.
    pub prepare_skill_idx: DefIdx,
    pub listen_mask: u64,
    pub special_flags: u32,
    pub enter_ops: &'static [EffectOp],
    pub triggers: &'static [TriggerKind],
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
    pub is_place: bool,
    /// `true` for `undiscoverable` / generated token cards (not in initial pile, e.g. blessings/shells/brews).
    pub is_token: bool,
    /// Non-zero for `elementalBlessing A, B` support cards: exact 2-element team bitmask for auto-deploy at Round 1 action phase.
    pub blessing_elem_mask: u8,
    pub target_kind: CardTargetKind,
    pub play_filter: CardPlayFilter,
    pub equipment_slot: EquipmentSlot,
    pub weapon_tag: u32,
    pub talent_char_id: OfficialId,
    pub play_ops: &'static [EffectOp],
    pub initial_usage: u8,
    pub listen_mask: u64,
    pub special_flags: u32,
    pub ongoing_triggers: &'static [TriggerKind],
}

/// Compile-time compactness guardrail: keep every `EffectOp` <= 8 bytes so static `.rodata` slices stay tight.
const _: () = assert!(core::mem::size_of::<EffectOp>() <= 8);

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
