//! Static compile-time card, character, skill, summon, and status definitions.
//!
//! Designed so both built-in canonical decks AND auto-generated GTS tables from `retaim-data-gen`
//! live in static read-only tables with O(1) indexing and zero runtime allocation.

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

/// Target specification required when playing an action card.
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
}

/// Compact declarative effect operation executed by skills / cards / summons / supports.
/// Complex card scripts can emit sequences of these ops with zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectOp {
    /// Deal damage to opponent active character.
    DamageActive { dmg_type: DamageType, value: i8 },
    /// Deal damage to all opponent standby characters (e.g. Fischl Q, Swirl, Superconduct).
    DamageOppStandby { dmg_type: DamageType, value: i8 },
    /// Heal target character (or own active if no target).
    HealTarget { value: i8 },
    /// Heal all alive friendly characters.
    HealAllMy { value: i8 },
    /// Draw N cards from pile.
    DrawCards { count: u8 },
    /// Generate N dice of `dice_type` (DiceType::Unspecified means active character element).
    GenerateDice { dice_type: DiceType, count: u8 },
    /// Gain N energy on target (or active) character.
    GainEnergy { value: u8 },
    /// Create a summon by official summon ID.
    CreateSummon { summon_id: OfficialId },
    /// Add a combat status by official ID.
    AddCombatStatus { status_id: OfficialId },
    /// Add a character status to target (or self active) by official ID.
    AddCharStatus { status_id: OfficialId, on_opp: bool },
    /// Convert up to N non-omni dice to Omni (e.g. Bestest Travel Companion).
    ConvertToOmni { count: u8 },
    /// Switch to next alive character (e.g. Leave It to Me / Katheryne / Return of the Crane).
    SwitchNextMyChar,
    /// Force opponent to switch to next alive character.
    ForceSwitchOpp,
    /// Apply elemental aura to self active character (e.g. Xingqiu E self-Hydro).
    ApplySelfAura { dmg_type: DamageType },
    /// Add a specific card definition ID into player's hand (e.g. Keqing Lightning Stiletto).
    CreateHandCard { card_id: OfficialId },
    /// Trigger an immediate character skill by official skill ID (e.g. Talent cards).
    TriggerSkill { skill_id: OfficialId },
    /// Reroll all dice once more / grant bonus reroll.
    GainShield { value: i8 },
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
    /// Bitmask of character tags (element/weapon/region).
    pub tags: u32,
    /// Up to 4 active skills (Normal, Elemental, optional 2nd Elemental/Passive, Burst).
    pub skills: &'static [OfficialId],
    /// Passive event bitmask.
    pub listen_mask: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum TriggerKind {
    /// End phase: execute `ops` and decrement usage.
    EndPhaseOps { ops: &'static [EffectOp] },
    /// Start of round: execute `ops` and decrement usage.
    RoundStartOps { ops: &'static [EffectOp] },
    /// Increase damage dealt by owner (or team if combat status) by `delta`, optionally filtered by skill/element.
    IncreaseDamage {
        delta: i8,
        skill_filter: Option<SkillType>,
        elem_filter: Option<DamageType>,
        consume_usage: bool,
        per_round_limit: u8,
    },
    /// Multiply/double next damage (e.g. Mona Illusory Bubble).
    DoubleDamage { consume_usage: bool },
    /// Reduce incoming damage by `delta` (or act as shield points if `is_shield`).
    ReduceDamage {
        delta: i8,
        min_trigger_dmg: i8,
        is_shield: bool,
        consume_usage: bool,
    },
    /// Infuse normal attacks to a specific element (e.g. Diluc Pyro Infusion, Keqing Electro Infusion).
    InfuseNormal { dmg_type: DamageType },
    /// Follow-up attack after using a normal attack (e.g. Xingqiu Rainbow Bladework).
    AfterNormalAttack { ops: &'static [EffectOp] },
    /// Disable skills until end of round (Frozen / Petrification).
    DisableSkill,
    /// Reduce next switch cost by 1 and/or make next switch Fast Action (e.g. Leave It to Me, Dawn Winery, Mona passive).
    ModifySwitch {
        cost_reduction: u8,
        make_fast: bool,
        per_round_limit: u8,
        consume_usage: bool,
    },
    /// Reduce next action/skill/card cost by 1.
    ModifyCardOrSkillCost {
        for_skill: bool,
        for_card: bool,
        cost_reduction: u8,
        per_round_limit: u8,
        consume_usage: bool,
    },
    /// Liben-style: collect unused dice at end phase, trigger draw+omni at round start when counter >= 3.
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
    /// If true, expires automatically at end of round.
    pub one_duration: bool,
    /// If true, this is a combat status (team-wide) instead of character status.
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
    /// If Talent card, official ID of required character (0 = none).
    pub talent_char_id: OfficialId,
    /// Immediate effects on playing the card.
    pub play_ops: &'static [EffectOp],
    /// For Support / Equipment cards that remain on board and listen to events.
    pub initial_usage: u8,
    pub listen_mask: u64,
    pub ongoing_trigger: Option<TriggerKind>,
}

/// Static registry providing O(1) lookup by compact index and fast binary/linear lookup by official ID.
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
            .iter()
            .position(|c| c.official_id == id)
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_skill_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.skills
            .iter()
            .position(|s| s.official_id == id)
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_card_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.cards
            .iter()
            .position(|c| c.official_id == id)
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_summon_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.summons
            .iter()
            .position(|s| s.official_id == id)
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_status_idx(&self, id: OfficialId) -> Option<DefIdx> {
        self.statuses
            .iter()
            .position(|s| s.official_id == id)
            .map(|i| i as DefIdx)
    }
}
