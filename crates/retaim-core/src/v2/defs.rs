// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Static definition tables for the v2 GTS-compiled engine.
// Hot/Cold SoA separation keeps active gameplay metadata inside L1d cache.

use super::types::*;

/// Food satiated targeting and eligibility rule from GTS `food` / `food "combat"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoodMode {
    None,
    Single {
        no_satiated: bool,
        injured_only: bool,
    },
    Combat {
        all_not: bool,
    },
}

/// All 14 upstream `vm_impl` builtin skill kinds (1,443 of 3,520 skills in GI v7.3.0!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinSkill {
    None,
    /// Implicit `defeated` cleanup for statuses/equipments with `disposeOnMasterDefeated`.
    DisposeOnMasterDefeated,
    /// Implicit `onRoundEnd` reset of `usagePerRound*` vars and/or `duration` decrement/dispose.
    RoundEndCleanup {
        reset_vars: &'static [VarId],
        decrease_duration: bool,
    },
    /// Equipment `playCard` (`equip(self)` + staged hooks).
    PlayCardEquipment {
        staged_hooks: &'static [HookIdx],
    },
    /// Support `playCard` (replace target if full + `moveEntity("supports")` + staged hooks + optional `onAdventure`).
    PlayCardSupport {
        staged_hooks: &'static [HookIdx],
        is_adventure_spot: bool,
    },
    /// Macro `shield N, max` (`on decreaseDamaged`).
    Shield {
        is_combat_status: bool,
    },
    /// Macro `prepare <skill>` (`on replaceActionBySkill`).
    PrepareReplace {
        /// Prepared skill index (`INVALID_SKILL` when `use_normal` is true).
        skill_idx: SkillIdx,
        /// True when `prepare "normal"` uses master's normal attack.
        use_normal: bool,
        /// Optional `nextStatus` def to attach after prepared skill executes.
        next_status_def: DefIdx,
    },
    /// Macro `prepare <skill>` (`on switchActive` / dispose when master leaves active).
    PrepareSwitch,
    /// Elemental Blessing `on actionPhase` auto-play from hand/pile (`card.ts:434-472`).
    ElementalBlessingAutoPlay {
        dice_type1: DiceKind,
        dice_type2: DiceKind,
    },
    /// Event card `on selfDiscard, "=play"` delegating to the card's own playCard hook.
    SelfDiscardEqualsPlay {
        play_hook: HookIdx,
        abort_preview: bool,
    },
    /// Technique `nightsoul` auto-dispose when master's nightsoul <= 0 (`on beforeAction`).
    TechniqueNightsoulDispose,
    /// Technique `nightsoul` self-dispose disposing master's `nightsoulsBlessing` (`on selfDispose`).
    TechniqueNightsoulSelfDispose,
    /// Macro `hint { dynamicPreset: "swirled" }`.
    HintSwirled,
    /// Macro `nightsoulsBlessing { autoDispose }` (`on beforeAction` when `nightsoul <= 0`).
    NightsoulAutoDispose,
    /// Macro `hint { dynamicPreset: "chpeDamaged" }`.
    HintChpeDamaged,
}

/// Static attachment cost/tuning modifications (all 6 attachments in GI v7.3.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentMod {
    /// `201 CostIncrease`: adds `self.variables.layer` Void cost.
    IncreaseCostByLayer,
    /// `202 CostReduction`: deducts `self.variables.layer` Omni cost.
    DecreaseCostByLayer,
    /// `206 Empowerment`: converts all dice cost to `to_type` (Void).
    ChangeCostType(DiceKind),
    /// `206 Empowerment`: changes elemental tuning target to `Omni`.
    ChangeTuningTarget(DiceKind),
    /// `207 NoTuningAllowed`: disables elemental tuning on host card.
    DisableTuning,
    /// `208 IneffectiveWhenPlayed`: marks play action effectless.
    MakeEffectless,
}

/// Initiative skill / playCard static configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitiativeCfg {
    pub required_cost: ExactCost,
    pub gain_energy: bool,
    pub should_fast: bool,
    pub always_charged: bool,
    pub always_plunging: bool,
    pub hidden: bool,
    pub omit_events: bool,
    /// Target candidate queries (0, 1, or 2 for multi-target cards like Master of Weaponry).
    pub target_queries: &'static [QueryIdx],
    /// Food satiated targeting & filter mode.
    pub food_mode: FoodMode,
    /// Talent character def_ids required as active (empty when not a talent or `requires: "none"`).
    pub talent_active_chars: &'static [DefIdx],
    /// True for normal event cards that dispose themselves (`eventCardPlayed`) before running play hook.
    pub dispose_self_before_play: bool,
}

/// Unified static definition for any of the 3,520 skills in GI v7.3.0.
#[derive(Clone, Copy, Debug)]
pub struct SkillDefV2 {
    pub official_id: OfficialId,
    /// Sub-skill ordinal (`0` for integer IDs, `1..99` for `id + 0.01 * n`).
    pub sub_id: u8,
    pub owner_kind: EntityKind,
    pub skill_kind: SkillKind,
    pub trigger_on: TriggerOn,
    pub detailed_event: DetailedEvent,
    pub listen_to: ListenTo,
    /// Optional custom event ID (`u8::MAX` if not a custom event).
    pub custom_event_id: u8,
    /// Trigger flags (see `skill_flag`).
    pub flags: u16,
    /// `VarId` for non-per-round usage (`u8::MAX` if unused).
    pub usage_var: VarId,
    /// `VarId` for per-round usage (`u8::MAX` if unused).
    pub usage_per_round_var: VarId,
    pub filter_idx: FilterIdx,
    pub hook_idx: HookIdx,
    pub builtin: BuiltinSkill,
    pub init_cfg: Option<InitiativeCfg>,
}

pub mod skill_flag {
    pub const ENABLE_HAND: u16 = 1 << 0;
    pub const ENABLE_PILE: u16 = 1 << 1;
    pub const BYPASS_DEFEATED: u16 = 1 << 2;
    pub const ONLY_SELF_HCI: u16 = 1 << 3;
    pub const AUTO_DEC_USAGE: u16 = 1 << 4;
    pub const AUTO_DEC_USAGE_PER_ROUND: u16 = 1 << 5;
    pub const IS_EXTENSION_MUTATE: u16 = 1 << 6;
    /// AOT-verified pure read-only `ModifyAction` hook: mutates ONLY `ModifyActionArg`
    /// (`cost`/`is_fast`), never touches `GameStateV2` or `EventBatchV2` in its hook body.
    pub const PURE_RO_MODIFY_ACTION: u16 = 1 << 7;
    /// AOT-detected deterministic hand-order-sensitive skill (e.g., `maxCostHands`,
    /// `toSorted`, `orderBy` on hand query, `originalHandIds`).
    pub const HAND_ORDER_SENSITIVE: u16 = 1 << 8;
    /// AOT-detected initiative skill whose RL encoding collapses multiple target choices
    /// (PlayCard with `>= 2` target queries, or non-PlayCard Initiative skill with `>= 1`).
    pub const MULTI_RL_TARGET: u16 = 1 << 9;
}

/// Unified static definition for Characters (dense `DefIdx` `0..157`).
#[derive(Clone, Copy, Debug)]
pub struct CharDefV2 {
    pub official_id: OfficialId,
    pub tags: u128,
    pub max_health: i32,
    pub max_energy: i32,
    pub enabled_lunar_mask: u8,
    /// Special energy variable ID (`u8::MAX` if standard energy).
    pub special_energy_var: VarId,
    pub special_energy_max: i32,
    pub associated_nightsoul_def: DefIdx,
    pub associated_ext_idx: u8,
    pub listen_mask: u64,
    pub var_configs: &'static [VarConfig],
    /// Declared character initiative skill indices (in exact upstream order).
    pub declared_skills: &'static [SkillIdx],
    /// ALL skill indices (initiative + passive + implicit cleanup).
    pub all_skills: &'static [SkillIdx],
    /// True if character has an official `share_id` (playable in decks).
    pub obtainable: bool,
    /// True if this character (or an entity it references) has a hand-order-sensitive skill.
    pub hand_order_sensitive: bool,
}

/// Unified static definition for all non-character entities
/// (EventCards, Equipments, Supports, Summons, Statuses, CombatStatuses, Attachments).
#[derive(Clone, Copy, Debug)]
pub struct EntityDefV2 {
    pub official_id: OfficialId,
    pub kind: EntityKind,
    pub tags: u128,
    pub listen_mask: u64,
    pub hand_listen_mask: u64,
    pub pile_listen_mask: u64,
    pub flags: u8, // bit0=obtainable, bit1=disable_tuning, bit2=dispose_usage_zero, bit3=dispose_master_defeated, bit4=only_self_hci, bit7=deck_legal
    pub target_bank: u8,
    pub visible_var: VarId,
    pub associated_ext_idx: u8,
    /// Compile-time `Constant-Q` 32 threat bucket (`0..32` for `DECK_LEGAL` cards, `255` otherwise).
    /// Fits in existing struct alignment padding (zero size growth).
    pub threat_bucket: u8,
    /// True if this entity (or an entity it references) has a hand-order-sensitive skill.
    pub hand_order_sensitive: bool,
    pub conflict_with: &'static [DefIdx],
    pub var_configs: &'static [VarConfig],
    pub skills: &'static [SkillIdx],
    pub attachment_mods: &'static [AttachmentMod],
    /// PlayCard skill index (`INVALID_SKILL` for non-cards or `onlySelfHci` cards).
    pub play_skill: SkillIdx,
    /// Technique skill index (`INVALID_SKILL` for non-techniques).
    pub technique_skill: SkillIdx,
}

/// Static target-zone bank for play-card pointer routing.
pub mod target_bank {
    pub const NONE: u8 = 0; // untargeted / self
    pub const MY_CHARS: u8 = 1; // own characters [0..3]
    pub const OPP_CHARS: u8 = 2; // opponent characters [0..3]
    pub const MY_SUPPORTS: u8 = 3; // own supports [0..4] (incl. Support replacement & 332029/332053)
    pub const MY_SUMMONS: u8 = 4; // own summons [0..4] (incl. 332012 Quick Knit, 332054 Blessing from "M")
    pub const OPP_SUMMONS: u8 = 5; // opponent summons [0..4] (incl. 332013 Send Off)
}

pub mod ent_flag {
    pub const OBTAINABLE: u8 = 1 << 0;
    pub const DISABLE_TUNING: u8 = 1 << 1;
    pub const DISPOSE_USAGE_ZERO: u8 = 1 << 2;
    pub const DISPOSE_MASTER_DEFEATED: u8 = 1 << 3;
    pub const ONLY_SELF_HCI: u8 = 1 << 4;
    pub const CONFLICT_CROSS_CHAR: u8 = 1 << 5;
    /// Play-card target query targets an opponent zone (e.g., Send Off, Aedon).
    pub const OPP_TARGET: u8 = 1 << 6;
    /// Share-code deck-legal action card (`493` cards in GI v7.3.0; distinct from `OBTAINABLE`).
    pub const DECK_LEGAL: u8 = 1 << 7;
}

/// Static definition for the 12 global Extensions.
#[derive(Clone, Copy, Debug)]
pub struct ExtensionDefV2 {
    pub official_id: OfficialId,
    pub listen_mask: u64,
    pub skills: &'static [SkillIdx],
}

/// Sentinel for AOT deterministic `generateDice("activeElement", ...)` tables.
pub const DICE_GEN_ACTIVE_ELEMENT: u8 = 9;

/// Complete compiled static registry for the v2 micro-kernel.
pub struct RegistryV2 {
    pub characters: &'static [CharDefV2],
    pub entities: &'static [EntityDefV2],
    /// Exact upstream `data.entities` Map insertion order (`allCardDefinitions` iteration order).
    pub entity_insertion_order: &'static [DefIdx],
    pub skills: &'static [SkillDefV2],
    pub extensions: &'static [ExtensionDefV2],
    pub var_names: &'static [&'static str],
    pub custom_event_names: &'static [&'static str],
    /// Pre-resolved dense `DefIdx` for the 17 `commons.gts` universal entities.
    pub common_defs: CommonDefsV2,
    /// AOT-compiled mapping `skill_official_id -> &[DefIdx]` of literal hand cards
    /// created via `:createHandCard` / `:selectAndCreateHandCard` (sorted by `OfficialId`).
    pub generated_hand_cards_by_skill: &'static [(OfficialId, &'static [DefIdx])],
    /// AOT-compiled mapping `caller_official_id -> &[DefIdx]` for entity/equipment/status
    /// hooks that create hand cards (sorted by `OfficialId`).
    pub generated_hand_cards_by_caller: &'static [(OfficialId, &'static [DefIdx])],
    /// AOT-compiled mapping `skill_official_id -> dice_kind` (`1..=8` or
    /// `DICE_GEN_ACTIVE_ELEMENT`) for unambiguous deterministic `generateDice` hooks.
    pub generated_dice_kind_by_skill: &'static [(OfficialId, u8)],
    /// AOT-compiled mapping `caller_official_id -> dice_kind` (`1..=8` or
    /// `DICE_GEN_ACTIVE_ELEMENT`) for unambiguous deterministic `generateDice` hooks.
    pub generated_dice_kind_by_caller: &'static [(OfficialId, u8)],
    /// Sorted `skill_official_id`s whose `convertDice` hooks unambiguously pass `"all"`.
    pub convert_all_dice_by_skill: &'static [OfficialId],
    /// Sorted `caller_official_id`s whose `convertDice` hooks unambiguously pass `"all"`.
    pub convert_all_dice_by_caller: &'static [OfficialId],
}

#[derive(Clone, Copy, Debug)]
pub struct CommonDefsV2 {
    pub frozen: DefIdx,
    pub crystallize: DefIdx,
    pub burning_flame: DefIdx,
    pub dendro_core: DefIdx,
    pub catalyzing_field: DefIdx,
    pub bond_of_life: DefIdx,
    pub adventure_completed: DefIdx,
    pub cost_increase: DefIdx,
    pub cost_reduction: DefIdx,
    pub shield_status: DefIdx,
    pub conductive: DefIdx,
    pub thundercloud: DefIdx,
    pub empowerment: DefIdx,
    pub no_tuning_allowed: DefIdx,
    pub ineffective_when_played: DefIdx,
    pub lunar_symphony: DefIdx,
    pub satiated: DefIdx,
}

impl RegistryV2 {
    #[inline]
    pub fn find_char(&self, official_id: OfficialId) -> Option<DefIdx> {
        self.characters
            .binary_search_by_key(&official_id, |c| c.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_entity(&self, official_id: OfficialId) -> Option<DefIdx> {
        self.entities
            .binary_search_by_key(&official_id, |e| e.official_id)
            .ok()
            .map(|i| i as DefIdx)
    }

    #[inline]
    pub fn find_skill(&self, official_id: OfficialId, sub_id: u8) -> Option<SkillIdx> {
        self.skills
            .binary_search_by_key(&(official_id, sub_id), |s| (s.official_id, s.sub_id))
            .ok()
            .map(|i| i as SkillIdx)
    }

    /// Safely fetch a skill definition, returning `None` for `INVALID_SKILL` or out-of-range indices.
    #[inline]
    pub fn skill(&self, idx: SkillIdx) -> Option<&SkillDefV2> {
        if idx == INVALID_SKILL {
            None
        } else {
            self.skills.get(idx as usize)
        }
    }

    /// Safely fetch a skill's `OfficialId`, returning `0` for `INVALID_SKILL`.
    #[inline]
    pub fn skill_official_id(&self, idx: SkillIdx) -> OfficialId {
        self.skill(idx).map_or(0, |s| s.official_id)
    }

    #[inline]
    pub fn generated_hand_cards_for(
        &self,
        skill_id: OfficialId,
        caller_id: OfficialId,
    ) -> &'static [DefIdx] {
        if skill_id != 0
            && let Ok(i) = self
                .generated_hand_cards_by_skill
                .binary_search_by_key(&skill_id, |&(id, _)| id)
        {
            return self.generated_hand_cards_by_skill[i].1;
        }
        if caller_id != 0
            && let Ok(i) = self
                .generated_hand_cards_by_caller
                .binary_search_by_key(&caller_id, |&(id, _)| id)
        {
            return self.generated_hand_cards_by_caller[i].1;
        }
        &[]
    }

    #[inline]
    pub fn generated_dice_kind_for(
        &self,
        skill_id: OfficialId,
        caller_id: OfficialId,
    ) -> Option<u8> {
        if skill_id != 0
            && let Ok(i) = self
                .generated_dice_kind_by_skill
                .binary_search_by_key(&skill_id, |&(id, _)| id)
        {
            return Some(self.generated_dice_kind_by_skill[i].1);
        }
        if caller_id != 0
            && let Ok(i) = self
                .generated_dice_kind_by_caller
                .binary_search_by_key(&caller_id, |&(id, _)| id)
        {
            return Some(self.generated_dice_kind_by_caller[i].1);
        }
        None
    }

    #[inline]
    pub fn converts_all_dice_for(&self, skill_id: OfficialId, caller_id: OfficialId) -> bool {
        if skill_id != 0
            && self
                .convert_all_dice_by_skill
                .binary_search(&skill_id)
                .is_ok()
        {
            return true;
        }
        if caller_id != 0
            && self
                .convert_all_dice_by_caller
                .binary_search(&caller_id)
                .is_ok()
        {
            return true;
        }
        false
    }

    #[inline]
    pub fn find_var_id(&self, name: &str) -> Option<VarId> {
        self.var_names.binary_search(&name).ok().map(|i| i as VarId)
    }

    #[inline]
    pub fn find_custom_event_id(&self, name: &str) -> Option<u8> {
        self.custom_event_names
            .binary_search(&name)
            .ok()
            .map(|i| i as u8)
    }
}
