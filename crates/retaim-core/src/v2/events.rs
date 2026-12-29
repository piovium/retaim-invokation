// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation `Copy` event payloads, EventBatch damage drafts, and explicit
// DFS continuation stack (replacing JS async/await & thread_local hacks).

use super::types::*;
use crate::fixed_vec::FixedVec;

/// Reference to a skill invocation (`caller` + `skill_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkillRef {
    pub caller_uid: Uid,
    pub caller_area: EntityArea,
    pub caller_def_idx: DefIdx,
    pub skill_idx: SkillIdx,
    pub owner_kind: EntityKind,
    pub skill_kind: SkillKind,
    /// When triggered via `:useSkill(...)` (e.g. talent card / `LightningStiletto`), the outer caller.
    pub request_by_caller_uid: Uid,
    pub request_by_caller_def: DefIdx,
    pub request_by_owner_kind: EntityKind,
}

impl Default for SkillRef {
    #[inline]
    fn default() -> Self {
        Self {
            caller_uid: Uid::NONE,
            caller_area: EntityArea::default(),
            caller_def_idx: INVALID_DEF,
            skill_idx: INVALID_SKILL,
            owner_kind: EntityKind::Character,
            skill_kind: SkillKind::default(),
            request_by_caller_uid: Uid::NONE,
            request_by_caller_def: INVALID_DEF,
            request_by_owner_kind: EntityKind::Character,
        }
    }
}

/// Compact recorded single damage hit inside an `EventBatch` (24 bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RecordedDamageV2 {
    pub via: SkillRef,
    pub value: i16,
    /// `0` = no reaction triggered by this hit, otherwise `ReactionKind as u16`.
    pub reaction: u16,
    /// `0` = direct damage, otherwise the `ReactionKind as u16` that spawned this hit.
    pub from_reaction: u16,
    pub dmg_type: DamageKind,
}

impl RecordedDamageV2 {
    #[inline(always)]
    pub const fn reaction_kind(self) -> Option<ReactionKind> {
        ReactionKind::from_u16(self.reaction)
    }
}

/// Accumulated damage set for one character slot across an `EventBatch` (persists across `eventBoundary`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DamageSetV2 {
    pub target_uid: Uid,
    pub target_who: u8,
    pub target_slot: u8,
    pub total_value: i32,
    pub dmg_types_mask: u16,
    pub reactions_mask: u32,
    pub count: u8,
    /// True if any recorded hit in this set originated from an elemental reaction
    /// (persists even if `count >= hits.len()`).
    pub any_from_reaction: bool,
    pub hits: [RecordedDamageV2; 4],
}

impl DamageSetV2 {
    #[inline]
    pub fn push_hit(
        &mut self,
        target_uid: Uid,
        target_who: u8,
        target_slot: u8,
        hit: RecordedDamageV2,
    ) {
        self.target_uid = target_uid;
        self.target_who = target_who;
        self.target_slot = target_slot;
        self.total_value += i32::from(hit.value);
        self.dmg_types_mask |= 1u16 << (hit.dmg_type as u8);
        if let Some(r) = hit.reaction_kind() {
            self.reactions_mask |= reaction_to_bit(r);
        }
        if hit.from_reaction != 0 {
            self.any_from_reaction = true;
        }
        if (self.count as usize) < self.hits.len() {
            self.hits[self.count as usize] = hit;
            self.count += 1;
        }
    }

    #[inline(always)]
    pub fn has_reaction(&self) -> bool {
        self.reactions_mask != 0
    }

    #[inline(always)]
    pub fn first_source(&self) -> Option<SkillRef> {
        if self.count > 0 {
            Some(self.hits[0].via)
        } else {
            None
        }
    }
}

#[inline(always)]
pub const fn reaction_to_bit(r: ReactionKind) -> u32 {
    match r {
        ReactionKind::Melt => 1 << 0,
        ReactionKind::Vaporize => 1 << 1,
        ReactionKind::Overloaded => 1 << 2,
        ReactionKind::Superconduct => 1 << 3,
        ReactionKind::ElectroCharged => 1 << 4,
        ReactionKind::Frozen => 1 << 5,
        ReactionKind::SwirlCryo => 1 << 6,
        ReactionKind::SwirlHydro => 1 << 7,
        ReactionKind::SwirlPyro => 1 << 8,
        ReactionKind::SwirlElectro => 1 << 9,
        ReactionKind::CrystallizeCryo => 1 << 10,
        ReactionKind::CrystallizeHydro => 1 << 11,
        ReactionKind::CrystallizePyro => 1 << 12,
        ReactionKind::CrystallizeElectro => 1 << 13,
        ReactionKind::Burning => 1 << 14,
        ReactionKind::Bloom => 1 << 15,
        ReactionKind::Quicken => 1 << 16,
        ReactionKind::LunarElectroCharged => 1 << 17,
        ReactionKind::LunarBloom => 1 << 18,
        ReactionKind::LunarCrystallizeHydro => 1 << 19,
    }
}

/// Compact `Copy` payload for `:emitCustomEvent(ev, arg?)` and `:handleCustomEventInline(ev, arg?)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CustomArgV2 {
    #[default]
    None,
    Int(i32),
    Uid(Uid),
    DamageSet(DamageSetV2, bool),
}

/// Mutable inline event state (modified directly by inline `modify*` listeners!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineEventArg {
    ModifyDamage {
        target_uid: Uid,
        target_area: EntityArea,
        via: SkillRef,
        dmg_type: DamageKind,
        base_value: i32,
        increased: i32,
        /// Additive multiplier accumulator (0 = unmultiplied -> factor 1).
        multiplied: i32,
        /// Multiplicative divider (starts at 1).
        divider: i32,
        decreased: i32,
        from_reaction: Option<ReactionKind>,
        reaction: Option<ReactionKind>,
        is_self_debuff: bool,
    },
    ModifyHeal {
        target_uid: Uid,
        target_area: EntityArea,
        via: SkillRef,
        kind: HealKind,
        expected_value: i32,
        value: i32,
        cancelled: bool,
    },
    ModifyZeroHealth {
        target_uid: Uid,
        target_area: EntityArea,
        via: SkillRef,
        immune_heal: Option<i32>,
    },
    ModifyChangeVariable {
        entity_uid: Uid,
        entity_area: EntityArea,
        var_id: VarId,
        old_value: i32,
        new_value: i32,
        diff_value: i32,
        via: SkillRef,
        cancelled: bool,
    },
    ModifyReaction {
        target_uid: Uid,
        target_area: EntityArea,
        via: SkillRef,
        reaction: ReactionKind,
        from_damage: bool,
        cancel_apply_aura: bool,
        cancel_core_effects: bool,
    },
    CustomInline {
        custom_event_id: u8,
        who: u8,
        entity_uid: Uid,
        entity_area: EntityArea,
        arg: CustomArgV2,
    },
}

/// Mutable action-cost modification event (`modifyAction0..4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModifyActionArg {
    pub who: u8,
    /// 0 = SwitchActive, 1 = PlayCard, 2 = UseSkill, 3 = UseTechnique, 4 = ElementalTuning
    pub action_kind: u8,
    pub card_or_skill_uid: Uid,
    pub card_or_skill_def: DefIdx,
    pub skill_idx: SkillIdx,
    pub caller_uid: Uid,
    pub caller_area: EntityArea,
    pub target_uid: Uid,
    pub target_area: EntityArea,
    pub cost: ExactCost,
    pub is_fast: bool,
    pub is_charged: bool,
    pub is_plunging: bool,
    pub snapshot_dice_cost: u8,
}

impl ModifyActionArg {
    #[inline(always)]
    pub fn set_fast_action(&mut self) {
        self.is_fast = true;
    }

    #[inline(always)]
    pub fn deduct_omni_cost(&mut self, n: u8) {
        self.cost.deduct_omni(n);
    }

    #[inline(always)]
    pub fn deduct_void_cost(&mut self, n: u8) {
        self.cost.deduct_void(n);
    }

    #[inline(always)]
    pub fn deduct_cost(&mut self, kind: DiceKind, n: u8) {
        match kind {
            DiceKind::Void => {
                let _ = self.cost.deduct_void(n);
            }
            DiceKind::OmniOrAligned => {
                let _ = self.cost.deduct_omni(n);
            }
            _ => {
                let _ = self.cost.deduct_elem(kind, n);
            }
        }
    }

    #[inline(always)]
    pub fn add_cost(&mut self, kind: DiceKind, n: u8) {
        if kind == DiceKind::OmniOrAligned {
            self.cost.append_cost(n);
        } else {
            self.cost.add(kind, n);
        }
    }
}

/// Mutable roll modification event (`modifyRoll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModifyRollArg {
    pub who: u8,
    pub fixed_dice: FixedVec<DiceKind, 8>,
    pub reroll_count: u8,
}

/// Queued event or request entry inside `EventBatch` / `ResumeStack` (`Copy`, zero heap!).
/// Target resolution strategy for `requestPlayCard` / `:selectAndPlay(cards, target)`
/// (`packages/core/src/engine/skill_resolver.ts:602-635`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PlayTargetMode {
    #[default]
    SkipIfRequired,
    First,
    Random,
    Explicit([Uid; 2], u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuedEventV2 {
    SimplePhase {
        trigger: TriggerOn,
        who: u8,
    },
    Action {
        who: u8,
        action_kind: u8,
        card_or_skill_uid: Uid,
        card_or_skill_def: DefIdx,
        skill_idx: SkillIdx,
        is_fast: bool,
        snapshot_dice_cost: u8,
    },
    UseSkill {
        trigger: TriggerOn, // OnBeforeUseSkill | OnUseSkill
        who: u8,
        via: SkillRef,
        target_uid: Uid,
        is_charged: bool,
        is_plunging: bool,
    },
    PlayCard {
        trigger: TriggerOn, // OnBeforePlayCard | OnPlayCard
        who: u8,
        card_uid: Uid,
        card_def: DefIdx,
        target_uid: Uid,
        target_area: EntityArea,
        snapshot_dice_cost: u8,
    },
    SwitchActive {
        who: u8,
        from_uid: Uid,
        to_uid: Uid,
        fast: bool,
        from_reaction: Option<ReactionKind>,
        via: Option<SkillRef>,
    },
    Reaction {
        target_uid: Uid,
        target_area: EntityArea,
        via: SkillRef,
        reaction: ReactionKind,
        from_damage: bool,
    },
    GenerateDice {
        who: u8,
        dice_kind: DiceKind,
        via: SkillRef,
    },
    ChangeVariable {
        entity_uid: Uid,
        entity_area: EntityArea,
        var_id: VarId,
        old_value: i32,
        new_value: i32,
        diff_value: i32,
        via: SkillRef,
    },
    DamageOrHeal {
        is_heal: bool,
        target_uid: Uid,
        target_area: EntityArea,
        heal_value: i32,
        heal_kind: HealKind,
        heal_via: SkillRef,
        damage_set: DamageSetV2,
        cause_defeated: bool,
    },
    Enter {
        entity_uid: Uid,
        entity_area: EntityArea,
        entity_def: DefIdx,
        overridden: bool,
        overridden_vars: [i32; 6],
        via: SkillRef,
    },
    Dispose {
        entity_uid: Uid,
        entity_area: EntityArea,
        entity_def: DefIdx,
        reason: DisposeReason,
        snapshot_dice_cost: u8,
        via: SkillRef,
    },
    EntrySettled {
        entity_uid: Uid,
        entity_area: EntityArea,
        entity_def: DefIdx,
        from_drawn: bool,
        from_transform: bool,
        overflowed: bool,
    },
    SelectCardDone {
        who: u8,
        chosen_def: DefIdx,
        via: SkillRef,
    },
    SelectOptionDone {
        who: u8,
        chosen_idx: u8,
        via: SkillRef,
    },
    Adventure {
        who: u8,
        via: SkillRef,
    },
    Custom {
        custom_event_id: u8,
        who: u8,
        entity_uid: Uid,
        entity_area: EntityArea,
        arg: CustomArgV2,
        via: SkillRef,
    },
    // Async-interruptible requests
    RequestSelectCard {
        who: u8,
        count: u8,
        candidates: [DefIdx; 5],
        kind: u8,
        target_mode: PlayTargetMode,
        via: SkillRef,
    },
    RequestSelectOption {
        who: u8,
        count: u8,
        via: SkillRef,
    },
    RequestSwitchHands {
        who: u8,
        via: SkillRef,
    },
    RequestReroll {
        who: u8,
        times: u8,
        via: SkillRef,
    },
    RequestTriggerEndPhaseSkill {
        target_uid: Uid,
        via: SkillRef,
    },
    RequestUseSkill {
        caller_uid: Uid,
        skill_idx: SkillIdx,
        target_uid: Uid,
        via: SkillRef,
    },
    RequestPlayCard {
        who: u8,
        card_uid: Uid,
        via_select: bool,
        target_mode: PlayTargetMode,
        via: SkillRef,
    },
}

impl Default for QueuedEventV2 {
    fn default() -> Self {
        Self::SimplePhase {
            trigger: TriggerOn::Initiative,
            who: 0,
        }
    }
}

/// Snapshot of a single triggered listener collected when an event begins resolving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TriggerEntry {
    pub caller_uid: Uid,
    pub skill_idx: SkillIdx,
}

/// Explicit DFS continuation frame (allows pausing mid-event-resolution on any RPC and resuming losslessly!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContFrame {
    InitHands {
        next_who: u8,
    },
    InitActives {
        chosen: [u8; 2],
        next_who: u8,
    },
    RollPhase {
        next_who: u8,
        rerolls_left: [u8; 2],
    },
    ResolveEvents {
        ev_start: u8,
        ev_cur: u8,
        ev_end: u8,
    },
    IterTriggers {
        event: QueuedEventV2,
        trig_start: u16,
        trig_cur: u16,
        trig_end: u16,
        post_clear_plunging_who: u8, // 0, 1, or 255
    },
    PostSkillDefeated {
        caused_defeat: bool,
        saved_flags: u8,
        pending_mask: u8,
        chosen_slot: [u8; 2],
    },
    AfterAction {
        who: u8,
        fast: bool,
        action_event: QueuedEventV2,
    },
    EndPhase {
        step: u8,
    },
}

/// Stack-allocated `EventBatch` for one skill execution (persists `#damage_by_target` across `eventBoundary`).
#[derive(Clone, Copy, Debug)]
pub struct EventBatchV2 {
    pub pending_events: FixedVec<QueuedEventV2, 16>,
    pub events_to_resolve: FixedVec<QueuedEventV2, 24>,
    /// Bitmask of character slots `(who * 3 + slot)` damaged since last `settle_boundary`.
    pub pending_damage_mask: u8,
    /// Bitmask of character slots whose HP crossed `> 0 -> == 0` since last `settle_boundary`.
    /// Per upstream #1232, `zeroHealth` / `causeDefeated` is scoped per boundary, NOT shared
    /// across `eventBoundary()` calls inside `damage_by_slot`.
    pub pending_zero_health_mask: u8,
    /// Insertion order of damaged slots since last `settle_boundary`.
    pub pending_damage_order: FixedVec<u8, 6>,
    /// Persistent per-slot damage records across explicit `eventBoundary()` calls within one skill.
    pub damage_by_slot: [DamageSetV2; 6],
    /// Index in `players[who].phase_damage_log` of the first settled entry per slot (255 = none).
    pub settled_phase_log_idx: [u8; 6],
    /// Index in `events_to_resolve` of the first settled `DamageOrHeal` per slot (255 = none).
    pub settled_event_idx: [u8; 6],
    /// Bitmask of character slots whose `damage_by_slot`/`settled_*` entries were touched
    /// since the last `reset()`, allowing O(1) sparse reset without zeroing ~8 KiB.
    pub touched_damage_mask: u8,
    pub has_main_damage: bool,
    pub caused_defeat: bool,
}

impl EventBatchV2 {
    /// Reset this batch to an empty state in O(1) without zeroing unused `FixedVec` backing slots.
    #[inline]
    pub fn reset(&mut self) {
        self.pending_events.clear();
        self.events_to_resolve.clear();
        self.pending_damage_mask = 0;
        self.pending_zero_health_mask = 0;
        self.pending_damage_order.clear();
        let mut m = self.touched_damage_mask;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            self.damage_by_slot[s] = DamageSetV2::default();
            self.settled_phase_log_idx[s] = 255;
            self.settled_event_idx[s] = 255;
        }
        self.touched_damage_mask = 0;
        self.has_main_damage = false;
        self.caused_defeat = false;
    }
}

impl Default for EventBatchV2 {
    fn default() -> Self {
        Self {
            pending_events: FixedVec::new(),
            events_to_resolve: FixedVec::new(),
            pending_damage_mask: 0,
            pending_zero_health_mask: 0,
            pending_damage_order: FixedVec::new(),
            damage_by_slot: [DamageSetV2::default(); 6],
            settled_phase_log_idx: [255; 6],
            settled_event_idx: [255; 6],
            touched_damage_mask: 0,
            has_main_damage: false,
            caused_defeat: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_cost_omni_uses_append_cost_priority() {
        let mut hydro = ExactCost::ZERO;
        hydro.add(DiceKind::Hydro, 5);
        let mut arg = ModifyActionArg {
            who: 0,
            action_kind: 2,
            card_or_skill_uid: Uid::NONE,
            card_or_skill_def: INVALID_DEF,
            skill_idx: 0,
            caller_uid: Uid::NONE,
            caller_area: EntityArea::NONE,
            target_uid: Uid::NONE,
            target_area: EntityArea::NONE,
            cost: hydro,
            is_fast: false,
            is_charged: false,
            is_plunging: false,
            snapshot_dice_cost: 5,
        };
        arg.add_cost(DiceKind::OmniOrAligned, 1);
        assert_eq!(arg.cost.counts[DiceKind::Hydro as usize], 6);
        assert_eq!(arg.cost.counts[DiceKind::OmniOrAligned as usize], 0);

        arg.cost = ExactCost::ZERO;
        arg.add_cost(DiceKind::OmniOrAligned, 1);
        assert_eq!(arg.cost.counts[DiceKind::OmniOrAligned as usize], 1);
    }
}
