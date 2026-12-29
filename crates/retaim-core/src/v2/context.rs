// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Execution context (`EngineCtx`) for the v2 GTS-compiled micro-kernel.
// Mirrors upstream `SkillContext`, `detailedEventDictionary`, `reaction_skills`,
// and all 14 `vm_impl` builtin skill handlers with ZERO card-specific special cases.

use super::defs::*;
use super::events::*;
use super::generated::filters::run_compiled_filter;
use super::generated::hooks::{run_compiled_hook, run_compiled_snippet};
use super::generated::meta::*;
use super::generated::queries::run_compiled_query;
use super::primitives::*;
use super::query_rt::*;
use super::state::*;
use super::types::*;
use crate::fixed_vec::FixedVec;

/// Event currently being evaluated by a filter or triggered hook.
#[derive(Debug)]
pub enum CurrentEvent<'a> {
    None,
    Queued(&'a QueuedEventV2),
    Inline(&'a mut InlineEventArg),
    ModifyAction(&'a mut ModifyActionArg),
    ModifyRoll(&'a mut ModifyRollArg),
    SnippetArg(Uid),
}

/// Zero-copy read-only view of [`CurrentEvent`] for filter evaluation (`FilterCtx`).
#[derive(Clone, Copy, Debug)]
pub enum CurrentEventRo<'a> {
    None,
    Queued(&'a QueuedEventV2),
    Inline(&'a InlineEventArg),
    ModifyAction(&'a ModifyActionArg),
    ModifyRoll(&'a ModifyRollArg),
    SnippetArg(Uid),
}

impl<'a> CurrentEvent<'a> {
    #[inline(always)]
    pub fn as_ro(&self) -> CurrentEventRo<'_> {
        match self {
            Self::None => CurrentEventRo::None,
            Self::Queued(q) => CurrentEventRo::Queued(q),
            Self::Inline(i) => CurrentEventRo::Inline(i),
            Self::ModifyAction(a) => CurrentEventRo::ModifyAction(a),
            Self::ModifyRoll(r) => CurrentEventRo::ModifyRoll(r),
            Self::SnippetArg(u) => CurrentEventRo::SnippetArg(*u),
        }
    }
}

/// Lightweight zero-copy, zero-batch read-only execution context for filter evaluation
/// (`eval_skill_filter` / `generated/filters.rs`). Never clones `GameStateV2` or `EventBatchV2`.
#[derive(Clone, Copy)]
pub struct FilterCtx<'a> {
    pub reg: &'a RegistryV2,
    pub state: &'a GameStateV2,
    pub skill_ref: SkillRef,
    pub self_uid: Uid,
    pub self_who: u8,
    pub targets: [Uid; 2],
    pub target_len: u8,
    pub event: CurrentEventRo<'a>,
    pub from_reaction: Option<ReactionKind>,
    pub is_charged_use: bool,
    pub is_plunging_use: bool,
    pub is_preview: bool,
}

/// Complete mutable execution context passed to every compiled AOT hook.
pub struct EngineCtx<'a> {
    pub reg: &'a RegistryV2,
    pub state: &'a mut GameStateV2,
    pub batch: &'a mut EventBatchV2,
    pub fast_op_nums: &'a super::generated::hooks::FastOpNums,
    pub skill_ref: SkillRef,
    pub self_uid: Uid,
    pub self_who: u8,
    pub targets: [Uid; 2],
    pub target_len: u8,
    pub event: CurrentEvent<'a>,
    pub from_reaction: Option<ReactionKind>,
    pub is_charged_use: bool,
    pub is_plunging_use: bool,
    pub is_preview: bool,
    pub preview_aborted: bool,
}

impl<'a> EngineCtx<'a> {
    #[inline(always)]
    pub fn as_filter_ctx(&self) -> FilterCtx<'_> {
        FilterCtx {
            reg: self.reg,
            state: self.state,
            skill_ref: self.skill_ref,
            self_uid: self.self_uid,
            self_who: self.self_who,
            targets: self.targets,
            target_len: self.target_len,
            event: self.event.as_ro(),
            from_reaction: self.from_reaction,
            is_charged_use: self.is_charged_use,
            is_plunging_use: self.is_plunging_use,
            is_preview: self.is_preview,
        }
    }
}

/// Exact upstream `checkRelative(callerArea, targetArea, listenTo)` (`runtime/skill.ts`).
#[inline]
pub fn check_relative(
    caller_uid: Uid,
    caller_area: EntityArea,
    target_uid: Uid,
    target_area: EntityArea,
    listen: ListenTo,
) -> bool {
    match listen {
        ListenTo::All => true,
        ListenTo::Myself => caller_uid == target_uid && target_uid.is_some(),
        ListenTo::SamePlayer => caller_area.who == target_area.who,
        ListenTo::SameArea => {
            if caller_area.kind == AreaKind::Characters {
                let caller_ch = if caller_area.host_uid.is_some() {
                    caller_area.host_uid
                } else {
                    caller_uid
                };
                let target_ch = if target_area.host_uid.is_some() {
                    target_area.host_uid
                } else if target_area.kind == AreaKind::Characters {
                    target_uid
                } else {
                    Uid::NONE
                };
                caller_ch.is_some() && caller_ch == target_ch
            } else {
                caller_area.who == target_area.who
            }
        }
    }
}

/// Fast specialized `eval_detailed_event` for `ModifyActionArg` (used by zero-copy `ModifyActionCache`).
#[inline]
pub fn eval_detailed_event_modify_action(
    skill: &SkillDefV2,
    caller_uid: Uid,
    caller_area: EntityArea,
    a: &ModifyActionArg,
) -> bool {
    let listen = skill.listen_to;
    match skill.detailed_event {
        DetailedEvent::Raw => true,
        DetailedEvent::AddDice | DetailedEvent::DeductElementDice => {
            listen == ListenTo::All || caller_area.who == a.who
        }
        DetailedEvent::DeductOmniDice => {
            a.cost.dice_total() > 0 && (listen == ListenTo::All || caller_area.who == a.who)
        }
        DetailedEvent::DeductOmniDiceSwitch => {
            a.action_kind == 0
                && a.cost.dice_total() > 0
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        DetailedEvent::BeforeFastSwitch => {
            a.action_kind == 0
                && !a.is_fast
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        DetailedEvent::DeductOmniDiceCard | DetailedEvent::DeductAllDiceCard => {
            a.action_kind == 1
                && a.cost.dice_total() > 0
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        DetailedEvent::DeductVoidDiceSkill => {
            a.action_kind == 2
                && a.cost.counts[DiceKind::Void as usize] > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        DetailedEvent::DeductElementDiceSkill => {
            a.action_kind == 2
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        DetailedEvent::DeductOmniDiceSkill => {
            a.action_kind == 2
                && a.cost.dice_total() > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        DetailedEvent::DeductOmniDiceTechnique => {
            a.action_kind == 3
                && a.cost.dice_total() > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        _ => false,
    }
}

/// Evaluate all 63 high-level GTS trigger predicates (`detailedEventDictionary` in `runtime/skill.ts`).
pub fn eval_detailed_event(
    reg: &RegistryV2,
    state: &GameStateV2,
    skill: &SkillDefV2,
    caller_uid: Uid,
    caller_area: EntityArea,
    ev: CurrentEventRo<'_>,
) -> bool {
    let listen = skill.listen_to;
    if let CurrentEventRo::ModifyAction(a) = ev {
        return eval_detailed_event_modify_action(skill, caller_uid, caller_area, a);
    }
    match (skill.detailed_event, ev) {
        (DetailedEvent::Raw, _) => true,
        (
            DetailedEvent::CustomEvent,
            CurrentEventRo::Queued(QueuedEventV2::Custom {
                custom_event_id,
                who,
                entity_uid,
                entity_area,
                ..
            }),
        ) => {
            if *custom_event_id != skill.custom_event_id {
                return false;
            }
            let area = if entity_uid.is_some() {
                *entity_area
            } else {
                EntityArea {
                    who: *who,
                    kind: AreaKind::Supports,
                    host_uid: Uid::NONE,
                }
            };
            check_relative(caller_uid, caller_area, *entity_uid, area, listen)
        }
        (
            DetailedEvent::CustomEvent,
            CurrentEventRo::Inline(InlineEventArg::CustomInline {
                custom_event_id,
                who,
                entity_uid,
                entity_area,
                ..
            }),
        ) => {
            if *custom_event_id != skill.custom_event_id {
                return false;
            }
            let area = if entity_uid.is_some() {
                *entity_area
            } else {
                EntityArea {
                    who: *who,
                    kind: AreaKind::Supports,
                    host_uid: Uid::NONE,
                }
            };
            check_relative(caller_uid, caller_area, *entity_uid, area, listen)
        }
        // Roll
        (DetailedEvent::Roll, CurrentEventRo::ModifyRoll(r)) => {
            listen == ListenTo::All || caller_area.who == r.who
        }
        // Action cost/fast modifiers (`runtime/skill.ts:241-304`)
        (
            DetailedEvent::AddDice | DetailedEvent::DeductElementDice,
            CurrentEventRo::ModifyAction(a),
        ) => listen == ListenTo::All || caller_area.who == a.who,
        (DetailedEvent::DeductOmniDice, CurrentEventRo::ModifyAction(a)) => {
            a.cost.dice_total() > 0 && (listen == ListenTo::All || caller_area.who == a.who)
        }
        (DetailedEvent::DeductOmniDiceSwitch, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 0
                && a.cost.dice_total() > 0
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        (DetailedEvent::BeforeFastSwitch, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 0
                && !a.is_fast
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        (
            DetailedEvent::DeductOmniDiceCard | DetailedEvent::DeductAllDiceCard,
            CurrentEventRo::ModifyAction(a),
        ) => {
            a.action_kind == 1
                && a.cost.dice_total() > 0
                && (listen == ListenTo::All || caller_area.who == a.who)
        }
        (DetailedEvent::DeductVoidDiceSkill, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 2
                && a.cost.counts[DiceKind::Void as usize] > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        (DetailedEvent::DeductElementDiceSkill, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 2
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        (DetailedEvent::DeductOmniDiceSkill, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 2
                && a.cost.dice_total() > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        (DetailedEvent::DeductOmniDiceTechnique, CurrentEventRo::ModifyAction(a)) => {
            a.action_kind == 3
                && a.cost.dice_total() > 0
                && check_relative(caller_uid, caller_area, a.caller_uid, a.caller_area, listen)
        }
        // Damage / Heal / ZeroHealth inline modifiers (`runtime/skill.ts:305-381`)
        (
            DetailedEvent::ModifySkillDamageType,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                via, from_reaction, ..
            }),
        ) => {
            from_reaction.is_none()
                && via.owner_kind == EntityKind::Character
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::IncreaseDamage,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                via,
                target_area,
                is_self_debuff,
                ..
            }),
        ) => {
            !*is_self_debuff
                && via.caller_area.who != target_area.who
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::IncreaseSkillDamage | DetailedEvent::MultiplySkillDamage,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                via,
                from_reaction,
                is_self_debuff,
                ..
            }),
        ) => {
            !*is_self_debuff
                && from_reaction.is_none()
                && via.owner_kind == EntityKind::Character
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::IncreaseTechniqueDamage,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                via,
                from_reaction,
                is_self_debuff,
                ..
            }),
        ) => {
            !*is_self_debuff
                && from_reaction.is_none()
                && via.skill_kind == SkillKind::Technique
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::IncreaseDamaged | DetailedEvent::MultiplyDamaged,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::DecreaseDamaged,
            CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                target_uid,
                target_area,
                base_value,
                increased,
                multiplied,
                divider,
                decreased,
                ..
            }),
        ) => {
            finalize_modified_damage(*base_value, *increased, *multiplied, *divider, *decreased) > 0
                && check_relative(caller_uid, caller_area, *target_uid, *target_area, listen)
        }
        (
            DetailedEvent::CancelHealed | DetailedEvent::DecreaseHealed,
            CurrentEventRo::Inline(InlineEventArg::ModifyHeal {
                target_uid,
                target_area,
                kind,
                cancelled,
                ..
            }),
        ) => {
            !matches!(*kind, HealKind::Revive | HealKind::ImmuneDefeated)
                && !*cancelled
                && check_relative(caller_uid, caller_area, *target_uid, *target_area, listen)
        }
        (
            DetailedEvent::BeforeDefeated,
            CurrentEventRo::Inline(InlineEventArg::ModifyZeroHealth {
                target_uid,
                target_area,
                immune_heal,
                ..
            }),
        ) => {
            immune_heal.is_none()
                && check_relative(caller_uid, caller_area, *target_uid, *target_area, listen)
        }
        (
            DetailedEvent::ModifyReaction,
            CurrentEventRo::Inline(InlineEventArg::ModifyReaction {
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::CancelConsumeNightsoul,
            CurrentEventRo::Inline(InlineEventArg::ModifyChangeVariable {
                entity_uid,
                entity_area,
                var_id,
                diff_value,
                cancelled,
                ..
            }),
        ) => {
            reg.var_names[*var_id as usize] == "nightsoul"
                && *diff_value < 0
                && !*cancelled
                && check_relative(caller_uid, caller_area, *entity_uid, *entity_area, listen)
        }
        // Global phase events fire for BOTH players regardless of `who` (`runtime/skill.ts`)
        (
            DetailedEvent::RoundBegin
            | DetailedEvent::RoundEnd
            | DetailedEvent::ActionPhase
            | DetailedEvent::EndPhase,
            CurrentEventRo::Queued(QueuedEventV2::SimplePhase { .. }),
        ) => true,
        (
            DetailedEvent::BeforeAction | DetailedEvent::DeclareEnd,
            CurrentEventRo::Queued(QueuedEventV2::SimplePhase { who, .. }),
        ) => listen == ListenTo::All || caller_area.who == *who,
        (
            DetailedEvent::ReplaceActionBySkill,
            CurrentEventRo::Queued(QueuedEventV2::SimplePhase { who, .. }),
        ) => {
            let p = &state.players[*who as usize];
            // Match runtime/skill.ts: a disabled skill cannot replace the turn.
            // Rejecting only the subsequent skill request leaves the replacement live.
            if p.active_slot()
                .is_none_or(|slot| super::resolver::is_skill_disabled(reg, &p.characters[slot]))
            {
                return false;
            }
            let act_uid = p.active_char_uid;
            let act_area = EntityArea {
                who: *who,
                kind: AreaKind::Characters,
                host_uid: Uid::NONE,
            };
            check_relative(caller_uid, caller_area, act_uid, act_area, listen)
        }
        (DetailedEvent::Action, CurrentEventRo::Queued(QueuedEventV2::Action { who, .. })) => {
            listen == ListenTo::All || caller_area.who == *who
        }
        (DetailedEvent::PlayCard, CurrentEventRo::Queued(QueuedEventV2::PlayCard { who, .. })) => {
            listen == ListenTo::All || caller_area.who == *who
        }
        (
            DetailedEvent::BeforeSkill | DetailedEvent::UseSkill,
            CurrentEventRo::Queued(QueuedEventV2::UseSkill { via, .. }),
        ) => {
            !reg.skill(via.skill_idx)
                .and_then(|s| s.init_cfg)
                .is_some_and(|ic| ic.omit_events)
                && via.skill_kind.is_character_initiative(false)
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::BeforeTechnique | DetailedEvent::UseTechnique,
            CurrentEventRo::Queued(QueuedEventV2::UseSkill { via, .. }),
        ) => {
            !reg.skill(via.skill_idx)
                .and_then(|s| s.init_cfg)
                .is_some_and(|ic| ic.omit_events)
                && via.skill_kind == SkillKind::Technique
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::UseSkillOrTechnique,
            CurrentEventRo::Queued(QueuedEventV2::UseSkill { via, .. }),
        ) => {
            !reg.skill(via.skill_idx)
                .and_then(|s| s.init_cfg)
                .is_some_and(|ic| ic.omit_events)
                && via.skill_kind.is_character_initiative(true)
                && check_relative(
                    caller_uid,
                    caller_area,
                    via.caller_uid,
                    via.caller_area,
                    listen,
                )
        }
        (
            DetailedEvent::SwitchActive,
            CurrentEventRo::Queued(QueuedEventV2::SwitchActive {
                who,
                from_uid,
                to_uid,
                ..
            }),
        ) => {
            let char_area = EntityArea {
                who: *who,
                kind: AreaKind::Characters,
                host_uid: Uid::NONE,
            };
            (from_uid.is_some()
                && check_relative(caller_uid, caller_area, *from_uid, char_area, listen))
                || check_relative(caller_uid, caller_area, *to_uid, char_area, listen)
        }
        // Cards & Lifecycle (`runtime/skill.ts:453-604`)
        (
            DetailedEvent::Discard,
            CurrentEventRo::Queued(QueuedEventV2::Dispose {
                entity_area,
                reason,
                ..
            }),
        ) => {
            matches!(*reason, DisposeReason::Discard | DisposeReason::Overflow)
                && (listen == ListenTo::All || caller_area.who == entity_area.who)
        }
        (
            DetailedEvent::DiscardOrTuneCard,
            CurrentEventRo::Queued(QueuedEventV2::Dispose {
                entity_area,
                reason,
                ..
            }),
        ) => {
            matches!(
                *reason,
                DisposeReason::Discard | DisposeReason::Overflow | DisposeReason::ElementalTuning
            ) && (listen == ListenTo::All || caller_area.who == entity_area.who)
        }
        (
            DetailedEvent::SelfDiscard,
            CurrentEventRo::Queued(QueuedEventV2::Dispose {
                entity_uid, reason, ..
            }),
        ) => {
            *entity_uid == caller_uid
                && matches!(*reason, DisposeReason::Discard | DisposeReason::Overflow)
        }
        (
            DetailedEvent::SelfEnter,
            CurrentEventRo::Queued(QueuedEventV2::Enter { entity_uid, .. }),
        ) => *entity_uid == caller_uid,
        (
            DetailedEvent::EntityEnter,
            CurrentEventRo::Queued(QueuedEventV2::Enter {
                entity_uid,
                entity_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *entity_uid, *entity_area, listen),
        (
            DetailedEvent::SelfDispose,
            CurrentEventRo::Queued(QueuedEventV2::Dispose { entity_uid, .. }),
        ) => *entity_uid == caller_uid,
        (
            DetailedEvent::EntityDispose,
            CurrentEventRo::Queued(QueuedEventV2::Dispose {
                entity_uid,
                entity_area,
                reason,
                ..
            }),
        ) => {
            !matches!(
                *reason,
                DisposeReason::Discard | DisposeReason::Overflow | DisposeReason::ElementalTuning
            ) && check_relative(caller_uid, caller_area, *entity_uid, *entity_area, listen)
        }
        (
            DetailedEvent::SelfActivated,
            CurrentEventRo::Queued(QueuedEventV2::EntrySettled { entity_uid, .. }),
        ) => *entity_uid == caller_uid,
        (
            DetailedEvent::SelfHandCardInserted,
            CurrentEventRo::Queued(QueuedEventV2::EntrySettled {
                entity_uid,
                entity_area,
                from_transform,
                ..
            }),
        ) => {
            *entity_uid == caller_uid
                && !*from_transform
                && caller_area.kind != AreaKind::Pile
                && matches!(
                    entity_area.kind,
                    AreaKind::Hands | AreaKind::RemovedEntities
                )
        }
        (
            DetailedEvent::HandCardInserted,
            CurrentEventRo::Queued(QueuedEventV2::EntrySettled {
                entity_uid,
                entity_area,
                from_transform,
                overflowed,
                ..
            }),
        ) => {
            !*from_transform
                && matches!(
                    entity_area.kind,
                    AreaKind::Hands | AreaKind::RemovedEntities
                )
                && !*overflowed
                && (listen == ListenTo::All || caller_area.who == entity_area.who)
                && find_entity_info(reg, state, *entity_uid)
                    .is_some_and(|ci| ci.area.who == entity_area.who)
        }
        (
            DetailedEvent::DrawCard,
            CurrentEventRo::Queued(QueuedEventV2::EntrySettled {
                entity_uid,
                entity_area,
                from_drawn,
                from_transform,
                overflowed,
                ..
            }),
        ) => {
            *from_drawn
                && !*from_transform
                && matches!(
                    entity_area.kind,
                    AreaKind::Hands | AreaKind::RemovedEntities
                )
                && (listen == ListenTo::All || caller_area.who == entity_area.who)
                && (*overflowed
                    || find_entity_info(reg, state, *entity_uid)
                        .is_some_and(|ci| ci.area.kind == AreaKind::Hands))
        }
        // Damage / Heal / Defeated queued events
        (
            DetailedEvent::DealDamage,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                damage_set,
                ..
            }),
        ) => damage_set.first_source().is_some_and(|src| {
            check_relative(
                caller_uid,
                caller_area,
                src.caller_uid,
                src.caller_area,
                listen,
            )
        }),
        (
            DetailedEvent::SkillDamage,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                damage_set,
                ..
            }),
        ) => damage_set.first_source().is_some_and(|src| {
            // Match upstream runtime/skill.ts: firstSource is a character and no hit is from a reaction.
            src.owner_kind == EntityKind::Character
                && !damage_set.any_from_reaction
                && check_relative(
                    caller_uid,
                    caller_area,
                    src.caller_uid,
                    src.caller_area,
                    listen,
                )
        }),
        (
            DetailedEvent::Damaged,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::Healed,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: true,
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::DamagedOrHealed,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::Defeated,
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                target_uid,
                target_area,
                cause_defeated,
                ..
            }),
        ) => {
            *cause_defeated
                && check_relative(caller_uid, caller_area, *target_uid, *target_area, listen)
        }
        (
            DetailedEvent::Reaction,
            CurrentEventRo::Queued(QueuedEventV2::Reaction {
                target_uid,
                target_area,
                ..
            }),
        ) => check_relative(caller_uid, caller_area, *target_uid, *target_area, listen),
        (
            DetailedEvent::DealReaction,
            CurrentEventRo::Queued(QueuedEventV2::Reaction { via, .. }),
        ) => check_relative(
            caller_uid,
            caller_area,
            via.caller_uid,
            via.caller_area,
            listen,
        ),
        // Resources & Variables
        (
            DetailedEvent::GenerateDice,
            CurrentEventRo::Queued(QueuedEventV2::GenerateDice { who, .. }),
        ) => listen == ListenTo::All || caller_area.who == *who,
        (
            DetailedEvent::ConsumeNightsoul
            | DetailedEvent::GainNightsoul
            | DetailedEvent::ConsumeUsage
            | DetailedEvent::GainUsage
            | DetailedEvent::ConsumeEffect
            | DetailedEvent::GainEffect,
            CurrentEventRo::Queued(QueuedEventV2::ChangeVariable {
                entity_uid,
                entity_area,
                var_id,
                diff_value,
                ..
            }),
        ) => {
            let vname = reg.var_names[*var_id as usize];
            let ok = match skill.detailed_event {
                DetailedEvent::ConsumeNightsoul => vname == "nightsoul" && *diff_value < 0,
                DetailedEvent::GainNightsoul => vname == "nightsoul" && *diff_value >= 0,
                DetailedEvent::ConsumeUsage => vname == "usage" && *diff_value < 0,
                DetailedEvent::GainUsage => vname == "usage" && *diff_value >= 0,
                DetailedEvent::ConsumeEffect => vname == "effect" && *diff_value < 0,
                DetailedEvent::GainEffect => vname == "effect" && *diff_value >= 0,
                _ => false,
            };
            ok && check_relative(caller_uid, caller_area, *entity_uid, *entity_area, listen)
        }
        (
            DetailedEvent::SelectCard,
            CurrentEventRo::Queued(QueuedEventV2::SelectCardDone { who, .. }),
        ) => listen == ListenTo::All || caller_area.who == *who,
        (
            DetailedEvent::SelectOption,
            CurrentEventRo::Queued(QueuedEventV2::SelectOptionDone { via, .. }),
        ) => check_relative(
            caller_uid,
            caller_area,
            via.caller_uid,
            via.caller_area,
            listen,
        ),
        (
            DetailedEvent::Adventure,
            CurrentEventRo::Queued(QueuedEventV2::Adventure { who, .. }),
        ) => listen == ListenTo::All || caller_area.who == *who,
        _ => false,
    }
}

impl<'a> EngineCtx<'a> {
    #[inline]
    pub fn query_as(&self, who: u8, query_id: QueryIdx, params: &[i32]) -> EntityList {
        run_compiled_query(self.reg, self.state, who, query_id, params)
    }

    #[inline]
    pub fn query(&self, query_id: QueryIdx, params: &[i32]) -> EntityList {
        run_compiled_query(self.reg, self.state, self.self_who, query_id, params)
    }

    #[inline]
    pub fn query_one(&self, query_id: QueryIdx, params: &[i32]) -> Option<Uid> {
        self.query(query_id, params).as_slice().first().copied()
    }

    #[inline]
    pub fn var_get(&self, uid: Uid, var_id: VarId) -> i32 {
        get_var_raw(self.reg, self.state, uid, var_id).unwrap_or(0)
    }

    #[inline]
    pub fn var_set(&mut self, uid: Uid, var_id: VarId, val: i32) {
        if let Some(old) = get_var_raw(self.reg, self.state, uid, var_id)
            && old != val
        {
            ensure_listen_masks(self.reg, self.state);
            let mask = self.state.players[0].listen_mask | self.state.players[1].listen_mask;
            if (mask & TriggerOn::ModifyChangeVariable.bit()) != 0
                && let Some(info) = find_entity_info(self.reg, self.state, uid)
            {
                let mut mod_arg = InlineEventArg::ModifyChangeVariable {
                    entity_uid: uid,
                    entity_area: info.area,
                    var_id,
                    old_value: old,
                    new_value: val,
                    diff_value: val - old,
                    via: self.skill_ref,
                    cancelled: false,
                };
                self.dispatch_inline_event(TriggerOn::ModifyChangeVariable, &mut mod_arg);
                if let InlineEventArg::ModifyChangeVariable {
                    cancelled: true, ..
                } = mod_arg
                {
                    return;
                }
            }
        }
        if let Some((old, new_v, area)) = write_var_raw(self.reg, self.state, uid, var_id, val)
            && (old != new_v || matches!(var_id, VAR_USAGE | VAR_NIGHTSOUL | VAR_EFFECT))
        {
            self.batch
                .pending_events
                .push(QueuedEventV2::ChangeVariable {
                    entity_uid: uid,
                    entity_area: area,
                    var_id,
                    old_value: old,
                    new_value: new_v,
                    diff_value: new_v - old,
                    via: self.skill_ref,
                });
        }
    }

    #[inline]
    pub fn var_add(&mut self, uid: Uid, var_id: VarId, delta: i32) {
        let cur = self.var_get(uid, var_id);
        self.var_set(uid, var_id, cur.saturating_add(delta));
    }

    /// Direct raw variable mutation (`applyMutation("modifyEntityVar")`: writes variable without
    /// firing `ModifyChangeVariable` or `QueuedEventV2::ChangeVariable`).
    #[inline]
    pub fn mutate_entity_var_raw(&mut self, uid: Uid, var_name: &str, val: i32) {
        if let Some(vid) = self.reg.find_var_id(var_name) {
            let _ = write_var_raw(self.reg, self.state, uid, vid, val);
        }
    }

    /// Consume 1 usage (auto-disposes if `usage <= 0 && disposeWhenUsageIsZero`).
    pub fn consume_usage(&mut self, uid: Uid, amount: i32) {
        let cur = self.var_get(uid, VAR_USAGE);
        let next = cur - amount;
        self.var_set(uid, VAR_USAGE, next);
        if next <= 0
            && let Some(info) = find_entity_info(self.reg, self.state, uid)
            && info.kind != EntityKind::Character
            && (self.reg.entities[info.def_idx as usize].flags & ent_flag::DISPOSE_USAGE_ZERO) != 0
        {
            self.dispose(uid, DisposeReason::UsageZero, true);
        }
    }

    /// Dispose an entity (exact upstream `PrimitiveOperations::dispose`).
    pub fn dispose(&mut self, uid: Uid, reason: DisposeReason, direct: bool) {
        if !direct
            && let Some(info) = find_entity_info(self.reg, self.state, uid)
            && info.kind != EntityKind::Character
            && (self.reg.entities[info.def_idx as usize].flags & ent_flag::DISPOSE_USAGE_ZERO) != 0
        {
            let u = self.var_get(uid, VAR_USAGE);
            if u > 0 {
                self.var_set(uid, VAR_USAGE, 0);
            }
        }
        if let Some((area, def_idx, snap_cost)) =
            remove_entity_to_graveyard(self.reg, self.state, uid)
        {
            self.batch.pending_events.push(QueuedEventV2::Dispose {
                entity_uid: uid,
                entity_area: area,
                entity_def: def_idx,
                reason,
                snapshot_dice_cost: snap_cost,
                via: self.skill_ref,
            });
        }
    }

    /// Exact upstream `SkillContext::generateDice("randomElement", count, opt)` (`skill_context.ts:1351-1380`).
    /// Note exact alphabetical order: `[Anemo(5), Cryo(1), Dendro(7), Electro(4), Geo(6), Hydro(2), Pyro(3)]`.
    pub fn generate_random_element_dice(
        &mut self,
        who: u8,
        count: u8,
        include_omni: bool,
        allow_duplicate: bool,
    ) {
        let max_cnt =
            MAX_DICE.saturating_sub(self.state.players[who as usize].dice.total()) as usize;
        let n = (count as usize).min(max_cnt);
        if n == 0 {
            return;
        }
        let mut pool = FixedVec::<DiceKind, 8>::new();
        for dk in [
            DiceKind::Anemo,
            DiceKind::Cryo,
            DiceKind::Dendro,
            DiceKind::Electro,
            DiceKind::Geo,
            DiceKind::Hydro,
            DiceKind::Pyro,
        ] {
            pool.push(dk);
        }
        if include_omni {
            pool.push(DiceKind::OmniOrAligned);
        }
        // Upstream `skill_context.ts:1364-1370`: each iteration calls `this.random(diceTypes)`
        // and `diceTypes.splice(idx, 1)` (order-preserving removal!) when `!randomAllowDuplicate`.
        for _ in 0..n {
            if pool.is_empty() {
                break;
            }
            let idx = self.state.rng.next_bound(pool.len());
            let dk = if allow_duplicate {
                pool.as_slice()[idx]
            } else {
                pool.remove(idx)
            };
            self.generate_dice(who, dk, 1);
        }
    }

    /// Generate dice (`onGenerateDice` emitted per generated die).
    pub fn generate_dice(&mut self, who: u8, kind: DiceKind, count: u8) {
        for _ in 0..count {
            let p = &mut self.state.players[who as usize];
            if p.dice.total() >= MAX_DICE {
                break;
            }
            p.dice.add(kind, 1);
            self.batch.pending_events.push(QueuedEventV2::GenerateDice {
                who,
                dice_kind: kind,
                via: self.skill_ref,
            });
        }
    }

    /// Gain energy on target character (respecting `max_energy`).
    pub fn gain_energy(&mut self, target_uid: Uid, amount: i32) {
        for p in &mut self.state.players {
            for ch in &mut p.characters {
                if ch.uid == target_uid && ch.alive {
                    ch.energy = (ch.energy + amount).clamp(0, ch.max_energy);
                    return;
                }
            }
        }
    }

    /// Exact upstream `SkillContext::increaseMaxHealth` (`skill_context.ts:760-782`):
    /// increases `maxHealth`, then heals by `delta` via `heal_single` (triggering `on damagedOrHealed`).
    pub fn increase_max_health(&mut self, target_uid: Uid, delta: i32) {
        let mut alive = false;
        for p in &mut self.state.players {
            for ch in &mut p.characters {
                if ch.uid == target_uid && ch.alive {
                    ch.max_hp = (ch.max_hp + delta).max(1);
                    if delta <= 0 {
                        ch.hp = ch.hp.min(ch.max_hp).max(1);
                    }
                    alive = true;
                    break;
                }
            }
        }
        if alive && delta > 0 {
            self.heal_single(delta, target_uid, HealKind::Normal);
        }
    }

    /// Clean elemental aura on target character (`skill_context.ts:837-868`).
    /// `what == None` means `"all"`; `Some(w)` strips `w` (preserving the other aura on `CryoDendro`).
    pub fn clean_aura(&mut self, what: Option<AuraKind>, target_uid: Uid) {
        for p in &mut self.state.players {
            for ch in &mut p.characters {
                if ch.uid == target_uid {
                    ch.aura = match (what, ch.aura) {
                        (None, _) => AuraKind::None,
                        (Some(w), cur) if cur == w => AuraKind::None,
                        (Some(AuraKind::Cryo), AuraKind::CryoDendro) => AuraKind::Dendro,
                        (Some(AuraKind::Dendro), AuraKind::CryoDendro) => AuraKind::Cryo,
                        (_, cur) => cur,
                    };
                    return;
                }
            }
        }
    }

    /// Continue next turn (`players[who ^ 1].skip_next_turn = true`).
    pub fn continue_next_turn(&mut self, who: u8) {
        let opp = who ^ 1;
        if !self.state.players[opp as usize].declared_end {
            self.state.players[opp as usize].skip_next_turn = true;
        }
    }

    /// Insert summon, combat status, or character status on stage (`PrimitiveOperations::insertEntityOnStage`).
    pub fn insert_entity_on_stage(
        &mut self,
        def_idx: DefIdx,
        who: u8,
        host_char_uid: Uid,
        overrides: &[(VarId, i32)],
        modify_overridden_only: bool,
    ) -> Option<Uid> {
        let edef = &self.reg.entities[def_idx as usize];
        // Check conflictWith first (dispose conflicting entities in same zone;
        // NEVER dispose the same definition on the same target area so override refresh works;
        // for `CONFLICT_CROSS_CHAR`, scan all characters of `who` including same def on OTHER chars!).
        if !edef.conflict_with.is_empty() {
            let mut to_dispose = FixedVec::<Uid, 8>::new();
            let cross_char = (edef.flags & ent_flag::CONFLICT_CROSS_CHAR) != 0;
            let p = &self.state.players[who as usize];
            match edef.kind {
                EntityKind::Status => {
                    if cross_char {
                        for ch in &p.characters {
                            let same_host = ch.uid == host_char_uid;
                            for ce in ch.entities.iter() {
                                if edef.conflict_with.contains(&ce.def_idx)
                                    && (!same_host || ce.def_idx != def_idx)
                                {
                                    to_dispose.push(ce.uid);
                                }
                            }
                        }
                    } else if let Some(ch) = p.characters.iter().find(|c| c.uid == host_char_uid) {
                        for ce in ch.entities.iter() {
                            if ce.def_idx != def_idx && edef.conflict_with.contains(&ce.def_idx) {
                                to_dispose.push(ce.uid);
                            }
                        }
                    }
                }
                EntityKind::CombatStatus => {
                    for cs in p.combat_statuses.iter() {
                        if cs.def_idx != def_idx && edef.conflict_with.contains(&cs.def_idx) {
                            to_dispose.push(cs.uid);
                        }
                    }
                }
                EntityKind::Summon => {
                    for sm in p.summons.iter() {
                        if sm.def_idx != def_idx && edef.conflict_with.contains(&sm.def_idx) {
                            to_dispose.push(sm.uid);
                        }
                    }
                }
                _ => {}
            }
            for &u in to_dispose.iter() {
                self.dispose(u, DisposeReason::Conflict, true);
            }
        }

        match edef.kind {
            EntityKind::Status => {
                // Check immuneControl vs disableSkill
                let p = &self.state.players[who as usize];
                let ch_slot = p
                    .characters
                    .iter()
                    .position(|c| c.uid == host_char_uid && c.alive)?;
                if (edef.tags & tag_bit::DISABLE_SKILL) != 0 {
                    let ch = &p.characters[ch_slot];
                    let immune = (self.reg.characters[ch.def_idx as usize].tags
                        & tag_bit::IMMUNE_CONTROL)
                        != 0
                        || ch.entities.iter().any(|e| {
                            (self.reg.entities[e.def_idx as usize].tags & tag_bit::IMMUNE_CONTROL)
                                != 0
                        });
                    if immune {
                        return None;
                    }
                }
                if should_enter_override(edef.kind)
                    && let Some(pos) = self.state.players[who as usize].characters[ch_slot]
                        .entities
                        .iter()
                        .position(|e| e.def_idx == def_idx)
                {
                    let old_vars = self.state.players[who as usize].characters[ch_slot]
                        .entities
                        .as_slice()[pos]
                        .vars;
                    let merged = compute_inserted_vars::<3>(
                        edef.var_configs,
                        Some(&old_vars),
                        overrides,
                        modify_overridden_only,
                    );
                    let e_mut = self.state.players[who as usize].characters[ch_slot]
                        .entities
                        .get_mut(pos)
                        .unwrap();
                    e_mut.vars = merged;
                    let uid = e_mut.uid;
                    let mut ov6 = [0i32; 6];
                    ov6[..3].copy_from_slice(&old_vars);
                    self.batch.pending_events.push(QueuedEventV2::Enter {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: host_char_uid,
                        },
                        entity_def: def_idx,
                        overridden: true,
                        overridden_vars: ov6,
                        via: self.skill_ref,
                    });
                    return Some(uid);
                }
                if self.state.players[who as usize].characters[ch_slot]
                    .entities
                    .len()
                    >= MAX_CHAR_ENTITIES
                {
                    return None;
                }
                let uid = self.state.alloc_uid();
                let vars = compute_inserted_vars::<3>(edef.var_configs, None, overrides, false);
                let p = &mut self.state.players[who as usize];
                p.characters[ch_slot].entities.push(CharEntityInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
                p.listen_mask |= edef.listen_mask;
                self.batch.pending_events.push(QueuedEventV2::Enter {
                    entity_uid: uid,
                    entity_area: EntityArea {
                        who,
                        kind: AreaKind::Characters,
                        host_uid: host_char_uid,
                    },
                    entity_def: def_idx,
                    overridden: false,
                    overridden_vars: [0; 6],
                    via: self.skill_ref,
                });
                Some(uid)
            }
            EntityKind::CombatStatus => {
                if should_enter_override(edef.kind)
                    && let Some(pos) = self.state.players[who as usize]
                        .combat_statuses
                        .iter()
                        .position(|e| e.def_idx == def_idx)
                {
                    let old_vars =
                        self.state.players[who as usize].combat_statuses.as_slice()[pos].vars;
                    let merged = compute_inserted_vars::<6>(
                        edef.var_configs,
                        Some(&old_vars),
                        overrides,
                        modify_overridden_only,
                    );
                    let e_mut = self.state.players[who as usize]
                        .combat_statuses
                        .get_mut(pos)
                        .unwrap();
                    e_mut.vars = merged;
                    let uid = e_mut.uid;
                    self.batch.pending_events.push(QueuedEventV2::Enter {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::CombatStatuses,
                            host_uid: Uid::NONE,
                        },
                        entity_def: def_idx,
                        overridden: true,
                        overridden_vars: old_vars,
                        via: self.skill_ref,
                    });
                    return Some(uid);
                }
                if self.state.players[who as usize].combat_statuses.len() >= MAX_COMBAT_STATUSES {
                    return None;
                }
                let uid = self.state.alloc_uid();
                let vars = compute_inserted_vars::<6>(edef.var_configs, None, overrides, false);
                let p = &mut self.state.players[who as usize];
                p.combat_statuses.push(CombatStatusInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
                p.listen_mask |= edef.listen_mask;
                self.batch.pending_events.push(QueuedEventV2::Enter {
                    entity_uid: uid,
                    entity_area: EntityArea {
                        who,
                        kind: AreaKind::CombatStatuses,
                        host_uid: Uid::NONE,
                    },
                    entity_def: def_idx,
                    overridden: false,
                    overridden_vars: [0; 6],
                    via: self.skill_ref,
                });
                Some(uid)
            }
            EntityKind::Summon => {
                if should_enter_override(edef.kind)
                    && let Some(pos) = self.state.players[who as usize]
                        .summons
                        .iter()
                        .position(|e| e.def_idx == def_idx)
                {
                    let old_vars = self.state.players[who as usize].summons.as_slice()[pos].vars;
                    let merged = compute_inserted_vars::<4>(
                        edef.var_configs,
                        Some(&old_vars),
                        overrides,
                        modify_overridden_only,
                    );
                    let e_mut = self.state.players[who as usize]
                        .summons
                        .get_mut(pos)
                        .unwrap();
                    e_mut.vars = merged;
                    let uid = e_mut.uid;
                    let mut ov6 = [0i32; 6];
                    ov6[..4].copy_from_slice(&old_vars);
                    self.batch.pending_events.push(QueuedEventV2::Enter {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::Summons,
                            host_uid: Uid::NONE,
                        },
                        entity_def: def_idx,
                        overridden: true,
                        overridden_vars: ov6,
                        via: self.skill_ref,
                    });
                    return Some(uid);
                }
                if self.state.players[who as usize].summons.len() >= MAX_SUMMONS {
                    return None;
                }
                let uid = self.state.alloc_uid();
                let vars = compute_inserted_vars::<4>(edef.var_configs, None, overrides, false);
                let p = &mut self.state.players[who as usize];
                p.summons.push(SummonInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
                p.listen_mask |= edef.listen_mask;
                self.batch.pending_events.push(QueuedEventV2::Enter {
                    entity_uid: uid,
                    entity_area: EntityArea {
                        who,
                        kind: AreaKind::Summons,
                        host_uid: Uid::NONE,
                    },
                    entity_def: def_idx,
                    overridden: false,
                    overridden_vars: [0; 6],
                    via: self.skill_ref,
                });
                Some(uid)
            }
            EntityKind::Support => {
                if self.state.players[who as usize].supports.len() >= MAX_SUPPORTS {
                    return None;
                }
                let uid = self.state.alloc_uid();
                let vars = compute_inserted_vars::<4>(edef.var_configs, None, overrides, false);
                let p = &mut self.state.players[who as usize];
                p.supports.push(SupportInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars,
                });
                p.listen_mask |= edef.listen_mask;
                self.batch.pending_events.push(QueuedEventV2::Enter {
                    entity_uid: uid,
                    entity_area: EntityArea {
                        who,
                        kind: AreaKind::Supports,
                        host_uid: Uid::NONE,
                    },
                    entity_def: def_idx,
                    overridden: false,
                    overridden_vars: [0; 6],
                    via: self.skill_ref,
                });
                Some(uid)
            }
            _ => None,
        }
    }

    /// Execute any of the 14 upstream `vm_impl` builtin skills (`BuiltinSkill`).
    pub fn run_builtin_skill(&mut self, builtin: BuiltinSkill) {
        match builtin {
            BuiltinSkill::None => {}
            BuiltinSkill::DisposeOnMasterDefeated => {
                self.dispose(self.self_uid, DisposeReason::MasterDefeated, true);
            }
            BuiltinSkill::RoundEndCleanup {
                reset_vars,
                decrease_duration,
            } => {
                if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid) {
                    let configs = if info.kind == EntityKind::Character {
                        self.reg.characters[info.def_idx as usize].var_configs
                    } else {
                        self.reg.entities[info.def_idx as usize].var_configs
                    };
                    for &vid in reset_vars {
                        if let Some(vc) = configs.iter().find(|c| c.var_id == vid) {
                            let _ =
                                write_var_raw(self.reg, self.state, self.self_uid, vid, vc.initial);
                        }
                    }
                    if decrease_duration {
                        let cur = self.var_get(self.self_uid, VAR_DURATION);
                        let next = cur - 1;
                        self.var_set(self.self_uid, VAR_DURATION, next);
                        if next <= 0 {
                            self.dispose(self.self_uid, DisposeReason::DurationZero, true);
                        }
                    }
                }
            }
            BuiltinSkill::Shield { is_combat_status } => {
                let shield_val = self.var_get(self.self_uid, VAR_SHIELD);
                if shield_val <= 0 {
                    return;
                }
                let mut dec = 0i32;
                let mut should_dispose = false;
                if let CurrentEvent::Inline(InlineEventArg::ModifyDamage {
                    target_uid,
                    target_area,
                    base_value,
                    increased,
                    multiplied,
                    divider,
                    decreased,
                    ..
                }) = &mut self.event
                {
                    if is_combat_status
                        && self.state.players[target_area.who as usize].active_char_uid
                            != *target_uid
                    {
                        return;
                    }
                    let cur_dmg = finalize_modified_damage(
                        *base_value,
                        *increased,
                        *multiplied,
                        *divider,
                        *decreased,
                    );
                    dec = shield_val.min(cur_dmg);
                    if dec > 0 {
                        *decreased += dec;
                        should_dispose = shield_val <= cur_dmg;
                    }
                }
                if dec > 0 {
                    self.var_set(self.self_uid, VAR_SHIELD, shield_val - dec);
                    if should_dispose {
                        self.dispose(self.self_uid, DisposeReason::UsageZero, true);
                    }
                }
            }
            BuiltinSkill::NightsoulAutoDispose => {
                if self.var_get(self.self_uid, VAR_NIGHTSOUL) <= 0 {
                    self.dispose(self.self_uid, DisposeReason::UsageZero, true);
                }
            }
            BuiltinSkill::TechniqueNightsoulDispose => {
                // Upstream `vm_impl/technique.ts:258-263`: ONLY dispose if master HAS a
                // `nightsoulsBlessing` status whose `nightsoul` variable is `<= 0`.
                if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid) {
                    let host = info.area.host_uid;
                    let p = &self.state.players[info.area.who as usize];
                    let zero_ns = p
                        .characters
                        .iter()
                        .find(|c| c.uid == host)
                        .is_some_and(|ch| {
                            ch.entities.iter().any(|e| {
                                (self.reg.entities[e.def_idx as usize].tags
                                    & tag_bit::NIGHTSOULS_BLESSING)
                                    != 0
                                    && get_var_raw(self.reg, self.state, e.uid, VAR_NIGHTSOUL)
                                        .unwrap_or(0)
                                        <= 0
                            })
                        });
                    if zero_ns {
                        self.dispose(self.self_uid, DisposeReason::UsageZero, true);
                    }
                }
            }
            BuiltinSkill::TechniqueNightsoulSelfDispose => {
                if let CurrentEvent::Queued(QueuedEventV2::Dispose { entity_area, .. }) = self.event
                {
                    let host = entity_area.host_uid;
                    let mut ns_uid = Uid::NONE;
                    if let Some(ch) = self.state.players[entity_area.who as usize]
                        .characters
                        .iter()
                        .find(|c| c.uid == host)
                    {
                        for e in ch.entities.iter() {
                            if (self.reg.entities[e.def_idx as usize].tags
                                & tag_bit::NIGHTSOULS_BLESSING)
                                != 0
                            {
                                ns_uid = e.uid;
                                break;
                            }
                        }
                    }
                    if ns_uid.is_some() {
                        self.dispose(ns_uid, DisposeReason::Generic, true);
                    }
                }
            }
            BuiltinSkill::PrepareSwitch => {
                self.dispose(self.self_uid, DisposeReason::Generic, true);
            }
            BuiltinSkill::HintSwirled => {
                let mut elem: Option<DamageKind> = None;
                if let CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) = self.event
                {
                    for hit in &damage_set.hits[..damage_set.count as usize] {
                        if matches!(
                            hit.via.owner_kind,
                            EntityKind::Character | EntityKind::Summon
                        ) && let Some(r) = hit.reaction_kind()
                            && let Some(se) = r.swirled_element()
                        {
                            elem = Some(se);
                            break;
                        }
                    }
                }
                if let Some(se) = elem {
                    self.var_set(self.self_uid, VAR_HINTICON, se as i32);
                }
            }
            BuiltinSkill::HintChpeDamaged => {
                let mut elem: Option<DamageKind> = None;
                if let CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) = self.event
                {
                    for hit in &damage_set.hits[..damage_set.count as usize] {
                        if hit.dmg_type.is_swirlable() {
                            elem = Some(hit.dmg_type);
                            break;
                        }
                    }
                }
                if let Some(se) = elem {
                    self.var_set(self.self_uid, VAR_HINTICON, se as i32);
                }
            }
            BuiltinSkill::ElementalBlessingAutoPlay {
                dice_type1,
                dice_type2,
            } => {
                if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid) {
                    if info.area.kind == AreaKind::Pile {
                        self.draw_specific_card(self.self_who, self.self_uid);
                    }
                    if let Some(after) = find_entity_info(self.reg, self.state, self.self_uid)
                        && after.area.kind == AreaKind::Hands
                    {
                        let def_idx = after.def_idx;
                        let who = after.area.who;
                        let mut to_discard = FixedVec::<Uid, 16>::new();
                        let p = &self.state.players[who as usize];
                        for c in p.hands.iter() {
                            if c.def_idx == def_idx {
                                to_discard.push(c.uid);
                            }
                        }
                        for c in p.pile.iter() {
                            if c.def_idx == def_idx {
                                to_discard.push(c.uid);
                            }
                        }
                        for &u in to_discard.iter() {
                            self.discard(u);
                        }
                        self.insert_entity_on_stage(def_idx, who, Uid::NONE, &[], false);
                        self.convert_dice(who, dice_type1, 2);
                        self.convert_dice(who, dice_type2, 2);
                    }
                }
            }
            BuiltinSkill::PlayCardEquipment { staged_hooks } => {
                if self.target_len > 0 {
                    let target_uid = self.targets[0];
                    self.equip_existing(self.self_uid, target_uid);
                }
                for &hk in staged_hooks {
                    if hk != INVALID_HOOK {
                        run_compiled_hook(self, hk);
                    }
                }
            }
            BuiltinSkill::PlayCardSupport {
                staged_hooks,
                is_adventure_spot,
            } => {
                if self.target_len > 0 {
                    let replace_uid = self.targets[0];
                    if find_entity_info(self.reg, self.state, replace_uid).is_some() {
                        self.dispose(replace_uid, DisposeReason::ReplaceSupport, true);
                    }
                }
                let moved = self.move_card_to_supports(self.self_uid, self.self_who);
                if moved {
                    for &hk in staged_hooks {
                        if hk != INVALID_HOOK {
                            run_compiled_hook(self, hk);
                        }
                    }
                    if is_adventure_spot {
                        self.batch.pending_events.push(QueuedEventV2::Adventure {
                            who: self.self_who,
                            via: self.skill_ref,
                        });
                    }
                } else {
                    self.dispose(self.self_uid, DisposeReason::Overflow, true);
                }
            }
            BuiltinSkill::PrepareReplace {
                skill_idx,
                use_normal,
                next_status_def,
            } => {
                let host = find_entity_info(self.reg, self.state, self.self_uid)
                    .map_or(Uid::NONE, |i| i.area.host_uid);
                if next_status_def != INVALID_DEF && host.is_some() {
                    self.insert_entity_on_stage(next_status_def, self.self_who, host, &[], false);
                }
                let target_sk = if use_normal {
                    self.find_char_normal_skill(host)
                } else {
                    Some(skill_idx)
                };
                if let Some(sk) = target_sk
                    && sk != INVALID_SKILL
                {
                    self.batch
                        .pending_events
                        .push(QueuedEventV2::RequestUseSkill {
                            caller_uid: host,
                            skill_idx: sk,
                            target_uid: Uid::NONE,
                            via: self.skill_ref,
                        });
                }
            }
            BuiltinSkill::SelfDiscardEqualsPlay {
                play_hook,
                abort_preview,
            } => {
                if abort_preview && self.is_preview {
                    self.preview_aborted = true;
                    return;
                }
                if play_hook != INVALID_HOOK {
                    run_compiled_hook(self, play_hook);
                }
            }
        }
    }

    /// Find the first `SkillKind::Normal` declared skill of a character.
    pub fn find_char_normal_skill(&self, char_uid: Uid) -> Option<SkillIdx> {
        let info = find_entity_info(self.reg, self.state, char_uid)?;
        if info.kind != EntityKind::Character {
            return None;
        }
        let cd = &self.reg.characters[info.def_idx as usize];
        cd.declared_skills
            .iter()
            .copied()
            .find(|&si| self.reg.skills[si as usize].skill_kind == SkillKind::Normal)
    }

    // -------------------------------------------------------------------------
    // Complete Primitive Operations (1:1 with upstream `primitive_operations.ts`)
    // -------------------------------------------------------------------------

    /// Exact upstream `damage()` pipeline:
    /// `modifyDamage0 -> $REACTION -> modifyDamage1 -> modifyDamage2 -> modifyDamage3`
    /// -> `recordDamage` -> update HP -> elemental `apply()` (`modifyReaction` -> aura -> `reaction_skills`).
    pub fn damage_single(
        &mut self,
        dmg_type: DamageKind,
        base_value: i32,
        target_uid: Uid,
        from_reaction: Option<ReactionKind>,
        is_self_debuff: bool,
    ) {
        let Some((target_who, target_slot)) = self.find_char_pos(target_uid) else {
            return;
        };
        let target_ch = &self.state.players[target_who as usize].characters[target_slot];
        if !target_ch.alive {
            return;
        }
        let target_area = EntityArea {
            who: target_who,
            kind: AreaKind::Characters,
            host_uid: Uid::NONE,
        };
        let enabled_lunar =
            self.state.players[(target_who ^ 1) as usize].enabled_lunar_mask(self.reg);
        let mut final_type = dmg_type;
        let mut final_val = base_value.max(0);
        let mut dmg_reaction: Option<ReactionKind> = None;

        if dmg_type != DamageKind::Piercing {
            let mut mod_arg = InlineEventArg::ModifyDamage {
                target_uid,
                target_area,
                via: self.skill_ref,
                dmg_type,
                base_value,
                increased: 0,
                multiplied: 0,
                divider: 1,
                decreased: 0,
                from_reaction,
                reaction: None,
                is_self_debuff,
            };
            self.dispatch_inline_event(TriggerOn::ModifyDamage0, &mut mod_arg);
            // $REACTION step between modifyDamage0 and modifyDamage1
            if let InlineEventArg::ModifyDamage {
                dmg_type: dt,
                increased,
                reaction: rx_slot,
                ..
            } = &mut mod_arg
            {
                let cur_aura = self.state.players[target_who as usize].characters[target_slot].aura;
                let (_, rx) = resolve_reaction_v2(cur_aura, *dt, enabled_lunar);
                if let Some(r) = rx {
                    *rx_slot = Some(r);
                    *increased += r.bonus_damage();
                    self.record_reaction(target_uid, target_area, r, true);
                }
            }
            self.dispatch_inline_event(TriggerOn::ModifyDamage1, &mut mod_arg);
            self.dispatch_inline_event(TriggerOn::ModifyDamage2, &mut mod_arg);
            self.dispatch_inline_event(TriggerOn::ModifyDamage3, &mut mod_arg);
            if let InlineEventArg::ModifyDamage {
                dmg_type: dt,
                base_value: bv,
                increased,
                multiplied,
                divider,
                decreased,
                reaction,
                ..
            } = mod_arg
            {
                final_type = dt;
                final_val = finalize_modified_damage(bv, increased, multiplied, divider, decreased);
                dmg_reaction = reaction;
            }
        }

        // Record damage & update character health
        let ch = &mut self.state.players[target_who as usize].characters[target_slot];
        let old_hp = ch.hp;
        let new_hp = (old_hp - final_val).max(0);
        let (_new_aura, actual_rx) =
            if final_type != DamageKind::Physical && final_type != DamageKind::Piercing {
                resolve_reaction_v2(ch.aura, final_type, enabled_lunar)
            } else {
                (ch.aura, dmg_reaction)
            };
        ch.hp = new_hp;

        let is_main = !self.batch.has_main_damage
            && self.skill_ref.skill_kind.is_character_initiative(true)
            && from_reaction.is_none()
            && final_type != DamageKind::Piercing;
        if is_main {
            self.batch.has_main_damage = true;
        }
        let slot_idx = (target_who as usize) * 3 + target_slot;
        let hit = RecordedDamageV2 {
            via: self.skill_ref,
            value: final_val.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            reaction: actual_rx.map_or(0, |r| r as u16),
            from_reaction: from_reaction.map_or(0, |r| r as u16),
            dmg_type: final_type,
        };
        self.batch.damage_by_slot[slot_idx].push_hit(
            target_uid,
            target_who,
            target_slot as u8,
            hit,
        );
        let bit = 1u8 << slot_idx;
        self.batch.touched_damage_mask |= bit;
        if old_hp > 0 && new_hp == 0 {
            self.batch.pending_zero_health_mask |= bit;
        }
        if (self.batch.pending_damage_mask & bit) == 0 {
            self.batch.pending_damage_mask |= bit;
            self.batch.pending_damage_order.push(slot_idx as u8);
        }

        // Elemental aura application + core reaction effects
        if final_type != DamageKind::Physical && final_type != DamageKind::Piercing {
            self.apply_aura(target_uid, final_type, true);
        }
    }

    pub fn damage_targets(&mut self, dmg_type: DamageKind, base_value: i32, targets: &[Uid]) {
        let from_rx = self.from_reaction;
        for &u in targets {
            self.damage_single(dmg_type, base_value, u, from_rx, false);
        }
    }

    pub fn damage_default(&mut self, dmg_type: DamageKind, base_value: i32) {
        let opp_act = self.state.players[(self.self_who ^ 1) as usize].active_char_uid;
        if opp_act.is_some() {
            let from_rx = self.from_reaction;
            self.damage_single(dmg_type, base_value, opp_act, from_rx, false);
        }
    }

    fn record_reaction(
        &mut self,
        target_uid: Uid,
        target_area: EntityArea,
        reaction: ReactionKind,
        from_damage: bool,
    ) {
        let slot = self.find_char_pos(target_uid).map_or(0, |(_, s)| s as u8);
        let caller_def_id = if self.skill_ref.caller_def_idx != INVALID_DEF {
            if self.skill_ref.owner_kind == EntityKind::Character {
                self.reg.characters[self.skill_ref.caller_def_idx as usize].official_id
            } else {
                self.reg.entities[self.skill_ref.caller_def_idx as usize].official_id
            }
        } else {
            0
        };
        let rec = PhaseReactionRecord {
            via_who: self.skill_ref.caller_area.who,
            target_who: target_area.who,
            target_slot: slot,
            from_damage,
            reaction: reaction as u16,
            caller_def_id,
        };
        self.state.players[self.skill_ref.caller_area.who as usize]
            .phase_reaction_log
            .push(rec);
        self.batch.pending_events.push(QueuedEventV2::Reaction {
            target_uid,
            target_area,
            via: self.skill_ref,
            reaction,
            from_damage,
        });
    }

    /// Exact upstream `PrimitiveOperations::apply()` (`primitive_operations.ts:305-377`).
    pub fn apply_aura(&mut self, target_uid: Uid, dmg_type: DamageKind, from_damage: bool) {
        let Some((target_who, target_slot)) = self.find_char_pos(target_uid) else {
            return;
        };
        let target_ch = &self.state.players[target_who as usize].characters[target_slot];
        if !target_ch.alive {
            return;
        }
        let target_area = EntityArea {
            who: target_who,
            kind: AreaKind::Characters,
            host_uid: Uid::NONE,
        };
        let enabled_lunar =
            self.state.players[(target_who ^ 1) as usize].enabled_lunar_mask(self.reg);
        let (new_aura, reaction) = resolve_reaction_v2(target_ch.aura, dmg_type, enabled_lunar);

        if let Some(rx) = reaction {
            if !from_damage {
                self.record_reaction(target_uid, target_area, rx, false);
            }
            let mut mod_rx = InlineEventArg::ModifyReaction {
                target_uid,
                target_area,
                via: self.skill_ref,
                reaction: rx,
                from_damage,
                cancel_apply_aura: false,
                cancel_core_effects: false,
            };
            self.dispatch_inline_event(TriggerOn::ModifyReaction, &mut mod_rx);
            let (cancel_aura, cancel_core) = match mod_rx {
                InlineEventArg::ModifyReaction {
                    cancel_apply_aura,
                    cancel_core_effects,
                    ..
                } => (cancel_apply_aura, cancel_core_effects),
                _ => (false, false),
            };
            if !cancel_aura {
                self.state.players[target_who as usize].characters[target_slot].aura = new_aura;
            }
            if !cancel_core {
                self.run_reaction_skill(rx, target_uid, target_who, from_damage);
            }
        } else {
            self.state.players[target_who as usize].characters[target_slot].aura = new_aura;
        }
    }

    /// Exact upstream `runtime/reaction_skills.ts` (all 20 reactions!).
    fn run_reaction_skill(
        &mut self,
        reaction: ReactionKind,
        target_uid: Uid,
        target_who: u8,
        from_damage: bool,
    ) {
        let prev_rx = self.from_reaction;
        self.from_reaction = Some(reaction);
        // Exact upstream `ModifyReactionEventArg` (`base/skill.ts:1222-1223`):
        // `where` is always `target_who`, `here` is always `target_who ^ 1` (even for self-reactions!).
        let here_who = target_who ^ 1;
        let cd = self.reg.common_defs;

        // Upstream `reaction_skills.ts:73-77`: `$.my.character` / `$.opp.character` starts from the
        // active character and wraps around, then excludes `target_uid`.
        let mut other_chars = FixedVec::<Uid, 3>::new();
        let tp = &self.state.players[target_who as usize];
        let start_slot = tp.active_slot().unwrap_or(0);
        for step in 0..MAX_CHARS {
            let ch = &tp.characters[(start_slot + step) % MAX_CHARS];
            if ch.alive && ch.uid != target_uid {
                other_chars.push(ch.uid);
            }
        }

        match reaction {
            ReactionKind::Overloaded => {
                if self.state.players[target_who as usize].active_char_uid == target_uid {
                    let p = &self.state.players[target_who as usize];
                    if let Some(cur_slot) = p.active_slot() {
                        for step in 1..MAX_CHARS {
                            let next_slot = (cur_slot + step) % MAX_CHARS;
                            if p.characters[next_slot].alive {
                                let next_uid = p.characters[next_slot].uid;
                                self.switch_active(
                                    target_who,
                                    next_uid,
                                    None,
                                    Some(ReactionKind::Overloaded),
                                    true,
                                );
                                break;
                            }
                        }
                    }
                }
            }
            ReactionKind::Superconduct | ReactionKind::ElectroCharged => {
                if from_damage {
                    for &u in other_chars.iter() {
                        self.damage_single(DamageKind::Piercing, 1, u, Some(reaction), false);
                    }
                }
            }
            ReactionKind::Frozen => {
                self.insert_entity_on_stage(cd.frozen, target_who, target_uid, &[], false);
            }
            ReactionKind::SwirlCryo
            | ReactionKind::SwirlHydro
            | ReactionKind::SwirlPyro
            | ReactionKind::SwirlElectro => {
                if let Some(se) = reaction.swirled_element() {
                    for &u in other_chars.iter() {
                        self.damage_single(se, 1, u, Some(reaction), false);
                    }
                }
            }
            ReactionKind::CrystallizeCryo
            | ReactionKind::CrystallizeHydro
            | ReactionKind::CrystallizePyro
            | ReactionKind::CrystallizeElectro => {
                self.insert_entity_on_stage(cd.crystallize, here_who, Uid::NONE, &[], false);
            }
            ReactionKind::Burning => {
                self.insert_entity_on_stage(cd.burning_flame, here_who, Uid::NONE, &[], false);
            }
            ReactionKind::Bloom => {
                self.insert_entity_on_stage(cd.dendro_core, here_who, Uid::NONE, &[], false);
            }
            ReactionKind::Quicken => {
                self.insert_entity_on_stage(cd.catalyzing_field, here_who, Uid::NONE, &[], false);
            }
            ReactionKind::LunarElectroCharged => {
                self.insert_entity_on_stage(cd.thundercloud, here_who, Uid::NONE, &[], false);
            }
            ReactionKind::LunarBloom => {
                let mut candidates = FixedVec::<Uid, MAX_HANDS>::new();
                for c in self.state.players[here_who as usize].hands.iter() {
                    let (cost, _, _, _) =
                        effective_card_cost(self.reg, self.state, here_who, c.uid, c.def_idx);
                    if cost.dice_total() > 0 {
                        candidates.push(c.uid);
                    }
                }
                if !candidates.is_empty() {
                    let idx = self.state.rng.next_bound(candidates.len());
                    let chosen = candidates.as_slice()[idx];
                    self.attach_cost_reduction(chosen, 1);
                }
            }
            ReactionKind::LunarCrystallizeHydro => {
                self.create_hand_card(here_who, cd.lunar_symphony, false);
            }
            ReactionKind::Melt | ReactionKind::Vaporize => {}
        }

        self.from_reaction = prev_rx;
    }

    /// Exact upstream `PrimitiveOperations::heal()` (`primitive_operations.ts:379-470`).
    pub fn heal_single(&mut self, value: i32, target_uid: Uid, kind: HealKind) {
        let Some((target_who, target_slot)) = self.find_char_pos(target_uid) else {
            return;
        };
        let ch = &mut self.state.players[target_who as usize].characters[target_slot];
        let revived_from_dead = !ch.alive;
        let prev_entry_status = ch.entry_status;
        if revived_from_dead {
            if kind == HealKind::Revive {
                ch.alive = true;
                ch.entry_status = EntryStatusKind::Pending;
            } else {
                return;
            }
        }
        let injury = (ch.max_hp - ch.hp).max(0);
        let init_val = value.min(injury).max(0);
        let target_area = EntityArea {
            who: target_who,
            kind: AreaKind::Characters,
            host_uid: Uid::NONE,
        };
        let mut mod_arg = InlineEventArg::ModifyHeal {
            target_uid,
            target_area,
            via: self.skill_ref,
            kind,
            expected_value: value,
            value: init_val,
            cancelled: false,
        };
        self.dispatch_inline_event(TriggerOn::ModifyHeal0, &mut mod_arg);
        self.dispatch_inline_event(TriggerOn::ModifyHeal1, &mut mod_arg);
        let (final_val, cancelled) = match mod_arg {
            InlineEventArg::ModifyHeal {
                value: v,
                cancelled: c,
                ..
            } => (v.max(0), c),
            _ => (0, true),
        };
        if cancelled {
            if revived_from_dead {
                let ch = &mut self.state.players[target_who as usize].characters[target_slot];
                ch.alive = false;
                ch.entry_status = prev_entry_status;
            }
            return;
        }
        let ch = &mut self.state.players[target_who as usize].characters[target_slot];
        let new_hp = if kind == HealKind::ImmuneDefeated {
            final_val.min(ch.max_hp)
        } else {
            (ch.hp + final_val).min(ch.max_hp)
        };
        ch.hp = new_hp;
        self.batch.pending_events.push(QueuedEventV2::DamageOrHeal {
            is_heal: true,
            target_uid,
            target_area,
            heal_value: final_val,
            heal_kind: kind,
            heal_via: self.skill_ref,
            damage_set: DamageSetV2::default(),
            cause_defeated: false,
        });
    }

    pub fn heal_targets(&mut self, value: i32, targets: &[Uid], kind: HealKind) {
        for &u in targets {
            self.heal_single(value, u, kind);
        }
    }

    /// Exact upstream `EventBatch::settleBoundary()` (`event_batch.ts:165-229`).
    pub fn settle_boundary(&mut self) {
        let mut safe_events = FixedVec::<(u8, QueuedEventV2), 6>::new();
        let mut crit_events = FixedVec::<(u8, QueuedEventV2), 6>::new();
        let order = self.batch.pending_damage_order;
        let zero_mask = self.batch.pending_zero_health_mask;
        self.batch.pending_damage_order.clear();
        self.batch.pending_damage_mask = 0;
        self.batch.pending_zero_health_mask = 0;

        for &slot_idx in order.iter() {
            let s = slot_idx as usize;
            let bit = 1u8 << s;
            let who = (s / 3) as u8;
            let cslot = s % 3;
            let target_uid = self.state.players[who as usize].characters[cslot].uid;
            let target_def_idx = self.state.players[who as usize].characters[cslot].def_idx;
            let target_area = EntityArea {
                who,
                kind: AreaKind::Characters,
                host_uid: Uid::NONE,
            };
            let mut cause_defeated = false;
            if (zero_mask & bit) != 0 {
                let mut zero_arg = InlineEventArg::ModifyZeroHealth {
                    target_uid,
                    target_area,
                    via: self.skill_ref,
                    immune_heal: None,
                };
                self.dispatch_inline_event(TriggerOn::ModifyZeroHealth, &mut zero_arg);
                let immune_heal = match zero_arg {
                    InlineEventArg::ModifyZeroHealth { immune_heal, .. } => immune_heal,
                    _ => None,
                };
                if let Some(heal_v) = immune_heal {
                    self.heal_single(heal_v, target_uid, HealKind::ImmuneDefeated);
                } else {
                    defeat_character_v2(self.reg, self.state, who, cslot);
                    cause_defeated = true;
                    self.batch.caused_defeat = true;
                }
            }
            let dmg_set = self.batch.damage_by_slot[s];
            let mut hits = FixedVec::<PhaseDamageHit, 4>::new();
            for h in &dmg_set.hits[..dmg_set.count as usize] {
                let src_def = if h.via.caller_def_idx != INVALID_DEF {
                    if h.via.owner_kind == EntityKind::Character {
                        self.reg.characters[h.via.caller_def_idx as usize].official_id
                    } else {
                        self.reg.entities[h.via.caller_def_idx as usize].official_id
                    }
                } else {
                    0
                };
                hits.push(PhaseDamageHit {
                    source_def_id: src_def,
                    dmg_type: h.dmg_type as u8,
                    value: h.value,
                    reaction: h.reaction,
                });
            }
            let rec = PhaseDamageRecord {
                target_uid,
                target_def_idx,
                target_who: who,
                flags: u8::from(cause_defeated) | (u8::from(dmg_set.has_reaction()) << 1),
                dmg_types_mask: dmg_set.dmg_types_mask,
                total_value: dmg_set.total_value.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                hits,
            };
            // Exact upstream `EventBatch` shared `DamageRecordDraft` across `eventBoundary()`,
            // while keeping `causeDefeated` scoped strictly per boundary (#1232).
            let prev_log = self.batch.settled_phase_log_idx[s];
            if prev_log != 255
                && let Some(slot_rec) = self.state.players[who as usize]
                    .phase_damage_log
                    .get_mut(prev_log as usize)
            {
                let prev_cd = slot_rec.flags & 1;
                let prev_def = slot_rec.target_def_idx;
                *slot_rec = PhaseDamageRecord {
                    target_def_idx: prev_def,
                    flags: prev_cd | (u8::from(dmg_set.has_reaction()) << 1),
                    ..rec
                };
            }
            let prev_ev = self.batch.settled_event_idx[s];
            if prev_ev != 255
                && let Some(QueuedEventV2::DamageOrHeal {
                    damage_set: old_ds, ..
                }) = self.batch.events_to_resolve.get_mut(prev_ev as usize)
            {
                *old_ds = dmg_set;
            }
            let new_log_idx = self.state.players[who as usize].phase_damage_log.len() as u8;
            if prev_log == 255 {
                self.batch.settled_phase_log_idx[s] = new_log_idx;
            }
            self.state.players[who as usize].phase_damage_log.push(rec);
            let ev = QueuedEventV2::DamageOrHeal {
                is_heal: false,
                target_uid,
                target_area,
                heal_value: 0,
                heal_kind: HealKind::Normal,
                heal_via: SkillRef::default(),
                damage_set: dmg_set,
                cause_defeated,
            };
            if cause_defeated {
                crit_events.push((s as u8, ev));
            } else {
                safe_events.push((s as u8, ev));
            }
        }

        self.settle_entry(false);
        let _ = check_game_end_v2(self.state);

        for ev in self.batch.pending_events.iter().copied() {
            self.batch.events_to_resolve.push(ev);
        }
        self.batch.pending_events.clear();
        for (slot_idx, ev) in safe_events.iter().copied() {
            let idx = self.batch.events_to_resolve.len() as u8;
            if self.batch.settled_event_idx[slot_idx as usize] == 255 {
                self.batch.settled_event_idx[slot_idx as usize] = idx;
            }
            self.batch.events_to_resolve.push(ev);
        }
        for (slot_idx, ev) in crit_events.iter().copied() {
            let idx = self.batch.events_to_resolve.len() as u8;
            if self.batch.settled_event_idx[slot_idx as usize] == 255 {
                self.batch.settled_event_idx[slot_idx as usize] = idx;
            }
            self.batch.events_to_resolve.push(ev);
        }
    }

    /// Exact upstream `PrimitiveOperations::settleEntry()` (`primitive_operations.ts:951-981`).
    pub fn settle_entry(&mut self, is_battle_begin: bool) {
        if matches!(
            self.state.phase,
            PhaseKind::InitHands | PhaseKind::InitActives | PhaseKind::Roll
        ) {
            return;
        }
        let host = self.state.config.host_who;
        for who in [host, host ^ 1] {
            // Characters
            for ch in &mut self.state.players[who as usize].characters {
                if ch.entry_status != EntryStatusKind::Settled {
                    let from_transform = ch.entry_status == EntryStatusKind::PendingFromTransform;
                    let uid = ch.uid;
                    let def_idx = ch.def_idx;
                    ch.entry_status = EntryStatusKind::Settled;
                    self.batch.pending_events.push(QueuedEventV2::EntrySettled {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::Characters,
                            host_uid: Uid::NONE,
                        },
                        entity_def: def_idx,
                        from_drawn: false,
                        from_transform,
                        overflowed: is_battle_begin,
                    });
                }
            }
            // Hands
            for c in self.state.players[who as usize].hands.as_mut_slice() {
                if c.entry_status != EntryStatusKind::Settled {
                    let from_drawn = c.entry_status == EntryStatusKind::PendingFromDrawn;
                    let from_transform = c.entry_status == EntryStatusKind::PendingFromTransform;
                    let uid = c.uid;
                    let def_idx = c.def_idx;
                    c.entry_status = EntryStatusKind::Settled;
                    self.batch.pending_events.push(QueuedEventV2::EntrySettled {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::Hands,
                            host_uid: Uid::NONE,
                        },
                        entity_def: def_idx,
                        from_drawn,
                        from_transform,
                        overflowed: false,
                    });
                }
            }
            // RemovedEntities (overflowed cards retain Pending/PendingFromDrawn/PendingFromTransform!)
            for rm in self.state.players[who as usize]
                .removed_entities
                .as_mut_slice()
            {
                if rm.entry_status != EntryStatusKind::Settled {
                    let from_drawn = rm.entry_status == EntryStatusKind::PendingFromDrawn;
                    let from_transform = rm.entry_status == EntryStatusKind::PendingFromTransform;
                    let uid = rm.uid;
                    let def_idx = rm.def_idx;
                    rm.entry_status = EntryStatusKind::Settled;
                    self.batch.pending_events.push(QueuedEventV2::EntrySettled {
                        entity_uid: uid,
                        entity_area: EntityArea {
                            who,
                            kind: AreaKind::RemovedEntities,
                            host_uid: Uid::NONE,
                        },
                        entity_def: def_idx,
                        from_drawn,
                        from_transform,
                        overflowed: true,
                    });
                }
            }
        }
    }

    /// Dispatch an inline event synchronously (`modifyDamage0..3`, `modifyHeal0..1`,
    /// `modifyZeroHealth`, `modifyReaction`, `modifyChangeVariable`, `onCustomEventInline`).
    pub fn dispatch_inline_event(&mut self, trigger: TriggerOn, inline_arg: &mut InlineEventArg) {
        let listeners = collect_all_skills_v2(self.reg, self.state, trigger);
        for entry in listeners.iter() {
            let caller_who = if entry.caller_uid.is_none() {
                0
            } else {
                find_entity_info(self.reg, self.state, entry.caller_uid).map_or(0, |i| i.area.who)
            };
            let sk = &self.reg.skills[entry.skill_idx as usize];
            let caller_area = if entry.caller_uid.is_none() {
                EntityArea {
                    who: 0,
                    kind: AreaKind::Extensions,
                    host_uid: Uid::NONE,
                }
            } else {
                find_entity_info(self.reg, self.state, entry.caller_uid)
                    .map_or(EntityArea::default(), |i| i.area)
            };
            let skill_ref = SkillRef {
                caller_uid: entry.caller_uid,
                caller_area,
                caller_def_idx: find_entity_info(self.reg, self.state, entry.caller_uid)
                    .map_or(INVALID_DEF, |i| i.def_idx),
                skill_idx: entry.skill_idx,
                owner_kind: sk.owner_kind,
                skill_kind: sk.skill_kind,
                ..SkillRef::default()
            };
            let mut sub = EngineCtx {
                reg: self.reg,
                state: self.state,
                batch: self.batch,
                fast_op_nums: self.fast_op_nums,
                skill_ref,
                self_uid: entry.caller_uid,
                self_who: caller_who,
                targets: [Uid::NONE; 2],
                target_len: 0,
                event: CurrentEvent::Inline(inline_arg),
                from_reaction: self.from_reaction,
                is_charged_use: self.is_charged_use,
                is_plunging_use: self.is_plunging_use,
                is_preview: self.is_preview,
                preview_aborted: false,
            };
            if sub.eval_skill_filter(entry.skill_idx) {
                sub.run_skill_with_lifecycle(entry.skill_idx);
            }
            if sub.preview_aborted {
                self.preview_aborted = true;
            }
        }
    }

    /// Evaluate all built-in + user filters for a skill (`TriggeredSkillModel.buildFilter`).
    #[inline]
    pub fn eval_skill_filter(&self, skill_idx: SkillIdx) -> bool {
        self.as_filter_ctx().eval_skill_filter(skill_idx)
    }
}

impl<'a> FilterCtx<'a> {
    #[inline]
    pub fn query(&self, query_id: QueryIdx, params: &[i32]) -> EntityList {
        run_compiled_query(self.reg, self.state, self.self_who, query_id, params)
    }

    #[inline]
    pub fn var_get(&self, uid: Uid, var_id: VarId) -> i32 {
        get_var_raw(self.reg, self.state, uid, var_id).unwrap_or(0)
    }

    #[inline]
    pub fn find_char_pos(&self, uid: Uid) -> Option<(u8, usize)> {
        if uid.is_none() {
            return None;
        }
        for who in 0..2u8 {
            for (slot, ch) in self.state.players[who as usize]
                .characters
                .iter()
                .enumerate()
            {
                if ch.uid == uid {
                    return Some((who, slot));
                }
            }
        }
        None
    }

    pub fn self_char_official_id(&self) -> u32 {
        if let Some((who, slot)) = self.find_char_pos(self.self_uid) {
            let didx = self.state.players[who as usize].characters[slot].def_idx;
            return self.reg.characters[didx as usize].official_id;
        }
        if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid)
            && info.area.host_uid.is_some()
            && let Some((who, slot)) = self.find_char_pos(info.area.host_uid)
        {
            let didx = self.state.players[who as usize].characters[slot].def_idx;
            return self.reg.characters[didx as usize].official_id;
        }
        0
    }

    pub fn count_of_skill_by_def(&self, char_official_id: u32, skill_official_id: u32) -> i32 {
        let Some(char_def) = self.reg.find_char(char_official_id) else {
            return 0;
        };
        let mut cnt = 0i32;
        for entry in self.state.players[self.self_who as usize]
            .round_skill_log
            .iter()
        {
            if entry.char_def_idx == char_def
                && entry.skill_idx != INVALID_SKILL
                && (skill_official_id == 0
                    || self.reg.skills[entry.skill_idx as usize].official_id == skill_official_id)
            {
                cnt += 1;
            }
        }
        cnt
    }

    pub fn is_in_initial_pile(&self, who: u8, card_uid: Uid) -> bool {
        let def_opt = find_entity_info(self.reg, self.state, card_uid)
            .map(|i| i.def_idx)
            .or_else(|| {
                self.state
                    .players
                    .iter()
                    .find_map(|p| p.removed_entities.iter().find(|r| r.uid == card_uid))
                    .map(|r| r.def_idx)
            });
        def_opt.is_some_and(|didx| {
            self.state.players[who as usize]
                .initial_pile_defs
                .as_slice()
                .contains(&didx)
        })
    }

    #[inline]
    pub fn check_is_charged(&self) -> bool {
        if self.is_charged_use {
            return true;
        }
        match self.event {
            CurrentEventRo::ModifyAction(a) => a.is_charged,
            CurrentEventRo::Queued(QueuedEventV2::UseSkill { is_charged, .. }) => *is_charged,
            _ => false,
        }
    }

    #[inline]
    pub fn check_is_plunging(&self) -> bool {
        if self.is_plunging_use {
            return true;
        }
        match self.event {
            CurrentEventRo::ModifyAction(a) => a.is_plunging,
            CurrentEventRo::Queued(QueuedEventV2::UseSkill { is_plunging, .. }) => *is_plunging,
            _ => false,
        }
    }

    #[inline]
    pub fn check_is_used_plunging(&self) -> bool {
        if let CurrentEventRo::Queued(QueuedEventV2::UseSkill { who, via, .. }) = self.event {
            return super::resolver::is_charged_plunging(
                self.reg,
                self.state,
                *who,
                via.skill_idx,
                PlungingKind::Consumed,
            )
            .1;
        }
        self.check_is_plunging()
    }

    pub fn is_self_dispose_caused_by_defeated(&self) -> bool {
        if let CurrentEventRo::Queued(QueuedEventV2::Dispose { entity_area, .. }) = self.event {
            let host = entity_area.host_uid;
            if host.is_some() {
                return self.state.players[entity_area.who as usize]
                    .phase_damage_log
                    .iter()
                    .any(|r| r.target_uid == host && (r.flags & 1) != 0);
            }
        }
        false
    }

    pub fn remaining_support_count(&self, who: u8) -> i32 {
        (MAX_SUPPORTS - self.state.players[who as usize].supports.len()) as i32
    }

    pub fn current_event_as_custom_arg(&self) -> CustomArgV2 {
        match self.event {
            CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                damage_set,
                cause_defeated,
                ..
            }) => CustomArgV2::DamageSet(*damage_set, *cause_defeated),
            CurrentEventRo::Queued(QueuedEventV2::Dispose { entity_uid, .. })
            | CurrentEventRo::Queued(QueuedEventV2::Enter { entity_uid, .. })
            | CurrentEventRo::Queued(QueuedEventV2::EntrySettled { entity_uid, .. }) => {
                CustomArgV2::Uid(*entity_uid)
            }
            _ => CustomArgV2::None,
        }
    }

    /// Evaluate all built-in + user filters for a skill (`TriggeredSkillModel.buildFilter`).
    pub fn eval_skill_filter(&self, skill_idx: SkillIdx) -> bool {
        let sk = &self.reg.skills[skill_idx as usize];
        // Extension mutator skills always fire when extension is active
        if (sk.flags & skill_flag::IS_EXTENSION_MUTATE) != 0 {
            return true;
        }
        // Check entity presence, zone, and alive rules for non-initiative triggered skills
        if sk.trigger_on != TriggerOn::Initiative {
            let info_opt = find_entity_info(self.reg, self.state, self.self_uid);
            let allow_removed = matches!(
                sk.detailed_event,
                DetailedEvent::SelfDiscard
                    | DetailedEvent::SelfDispose
                    | DetailedEvent::SelfHandCardInserted
            );
            let caller_area = if let Some(info) = info_opt {
                if info.area.kind == AreaKind::RemovedEntities && !allow_removed {
                    return false;
                }
                if info.area.kind == AreaKind::Hands && (sk.flags & skill_flag::ENABLE_HAND) == 0 {
                    return false;
                }
                if info.area.kind == AreaKind::Pile && (sk.flags & skill_flag::ENABLE_PILE) == 0 {
                    return false;
                }
                if (sk.flags & skill_flag::BYPASS_DEFEATED) == 0 {
                    if sk.owner_kind == EntityKind::Character
                        && sk.detailed_event != DetailedEvent::Defeated
                        && !info.alive
                    {
                        return false;
                    }
                    if matches!(sk.owner_kind, EntityKind::Status | EntityKind::Equipment)
                        && info.area.kind == AreaKind::Characters
                        && info.area.host_uid.is_some()
                    {
                        let master_alive =
                            find_entity_info(self.reg, self.state, info.area.host_uid)
                                .is_some_and(|mi| mi.alive);
                        if !master_alive {
                            return false;
                        }
                    }
                }
                info.area
            } else if allow_removed {
                // Find in removed_entities
                let mut found = None;
                for (w, p) in self.state.players.iter().enumerate() {
                    if p.removed_entities.iter().any(|r| r.uid == self.self_uid) {
                        found = Some(EntityArea {
                            who: w as u8,
                            kind: AreaKind::RemovedEntities,
                            host_uid: Uid::NONE,
                        });
                        break;
                    }
                }
                match found {
                    Some(a) => a,
                    None => return false,
                }
            } else {
                return false;
            };

            // Builtin detailedEvent + listenTo check
            if !eval_detailed_event(
                self.reg,
                self.state,
                sk,
                self.self_uid,
                caller_area,
                self.event,
            ) {
                return false;
            }
        }

        // Usage / usagePerRound > 0 filter
        if sk.usage_var != u8::MAX && self.var_get(self.self_uid, sk.usage_var) <= 0 {
            return false;
        }
        if sk.usage_per_round_var != u8::MAX
            && self.var_get(self.self_uid, sk.usage_per_round_var) <= 0
        {
            return false;
        }

        // Builtin-specific filters
        match sk.builtin {
            BuiltinSkill::Shield { is_combat_status } if is_combat_status => {
                if let CurrentEventRo::Inline(InlineEventArg::ModifyDamage {
                    target_uid,
                    target_area,
                    ..
                }) = self.event
                    && self.state.players[target_area.who as usize].active_char_uid != *target_uid
                {
                    return false;
                }
            }
            BuiltinSkill::PrepareSwitch => {
                let master = find_entity_info(self.reg, self.state, self.self_uid)
                    .map_or(Uid::NONE, |i| i.area.host_uid);
                if let CurrentEventRo::Queued(QueuedEventV2::SwitchActive { from_uid, .. }) =
                    self.event
                {
                    if *from_uid != master {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            BuiltinSkill::HintSwirled => {
                let ok = if let CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) = self.event
                {
                    damage_set.hits[..damage_set.count as usize]
                        .iter()
                        .any(|h| {
                            matches!(h.via.owner_kind, EntityKind::Character | EntityKind::Summon)
                                && h.reaction_kind()
                                    .and_then(ReactionKind::swirled_element)
                                    .is_some()
                        })
                } else {
                    false
                };
                if !ok {
                    return false;
                }
            }
            BuiltinSkill::HintChpeDamaged => {
                let ok = if let CurrentEventRo::Queued(QueuedEventV2::DamageOrHeal {
                    is_heal: false,
                    damage_set,
                    ..
                }) = self.event
                {
                    damage_set.hits[..damage_set.count as usize]
                        .iter()
                        .any(|h| h.dmg_type.is_swirlable())
                } else {
                    false
                };
                if !ok {
                    return false;
                }
            }
            BuiltinSkill::NightsoulAutoDispose => {
                if self.var_get(self.self_uid, VAR_NIGHTSOUL) > 0 {
                    return false;
                }
            }
            BuiltinSkill::ElementalBlessingAutoPlay {
                dice_type1,
                dice_type2,
            } => {
                if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid) {
                    if info.area.kind == AreaKind::Supports {
                        return false;
                    }
                    let mut mask = 0u8;
                    for ch in &self.state.players[info.area.who as usize].characters {
                        let e = tag_bit::element_from_tags(
                            self.reg.characters[ch.def_idx as usize].tags,
                        );
                        if e.is_basic_elem() {
                            mask |= 1 << (e as u8);
                        }
                    }
                    let want = (1u8 << (dice_type1 as u8)) | (1u8 << (dice_type2 as u8));
                    if mask != want || mask.count_ones() != 2 {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            _ => {}
        }

        // InitiativeCfg talent & combatFood filters
        if let Some(ic) = sk.init_cfg {
            if !ic.talent_active_chars.is_empty() {
                let p = &self.state.players[self.self_who as usize];
                let ok = p
                    .active_slot()
                    .is_some_and(|s| ic.talent_active_chars.contains(&p.characters[s].def_idx));
                if !ok {
                    return false;
                }
            }
            if let FoodMode::Combat { all_not } = ic.food_mode {
                let sat = self.reg.common_defs.satiated;
                let p = &self.state.players[self.self_who as usize];
                if all_not {
                    if p.characters
                        .iter()
                        .any(|c| c.alive && c.entities.iter().any(|e| e.def_idx == sat))
                    {
                        return false;
                    }
                } else if !p
                    .characters
                    .iter()
                    .any(|c| c.alive && !c.entities.iter().any(|e| e.def_idx == sat))
                {
                    return false;
                }
            }
        }

        // Compiled GTS user `when` / `filter` predicate
        sk.filter_idx == INVALID_FILTER || run_compiled_filter(self, sk.filter_idx)
    }
}

impl<'a> EngineCtx<'a> {
    /// Execute skill preOperations -> builtin/hook -> postOperations (exact `SkillModel.buildAction`).
    pub fn run_skill_with_lifecycle(&mut self, skill_idx: SkillIdx) {
        let sk = self.reg.skills[skill_idx as usize];
        // PreOperation: eventCard playCard disposes self (`eventCardPlayed`, direct)
        if let Some(ic) = sk.init_cfg
            && ic.dispose_self_before_play
        {
            self.dispose(self.self_uid, DisposeReason::EventCardPlayed, true);
        }

        // Main body: builtin or compiled AOT hook
        if sk.builtin != BuiltinSkill::None {
            self.run_builtin_skill(sk.builtin);
        } else if sk.hook_idx != INVALID_HOOK {
            run_compiled_hook(self, sk.hook_idx);
        }

        // PostOperations: food satiated, onlySelfHci auto-dispose, usagePerRound/usage auto-decrement
        if let Some(ic) = sk.init_cfg {
            let sat = self.reg.common_defs.satiated;
            match ic.food_mode {
                FoodMode::Single {
                    no_satiated: false, ..
                } => {
                    if self.target_len > 0 {
                        self.insert_entity_on_stage(
                            sat,
                            self.self_who,
                            self.targets[0],
                            &[],
                            false,
                        );
                    }
                }
                FoodMode::Combat { .. } => {
                    let mut targets = FixedVec::<Uid, 3>::new();
                    for ch in &self.state.players[self.self_who as usize].characters {
                        if ch.alive && !ch.entities.iter().any(|e| e.def_idx == sat) {
                            targets.push(ch.uid);
                        }
                    }
                    for &t in targets.iter() {
                        self.insert_entity_on_stage(sat, self.self_who, t, &[], false);
                    }
                }
                _ => {}
            }
        }

        if (sk.flags & skill_flag::ONLY_SELF_HCI) != 0
            && find_entity_info(self.reg, self.state, self.self_uid).is_some()
        {
            self.dispose(self.self_uid, DisposeReason::EventCardDrawn, true);
        }

        if (sk.flags & skill_flag::AUTO_DEC_USAGE_PER_ROUND) != 0
            && sk.usage_per_round_var != u8::MAX
        {
            self.var_add(self.self_uid, sk.usage_per_round_var, -1);
        }

        if (sk.flags & skill_flag::AUTO_DEC_USAGE) != 0 && sk.usage_var != u8::MAX {
            if sk.usage_var == VAR_USAGE {
                self.consume_usage(self.self_uid, 1);
            } else {
                self.var_add(self.self_uid, sk.usage_var, -1);
            }
        }
    }

    pub fn call_snippet(&mut self, snippet_id: u16, arg: Option<Uid>) {
        if let Some(u) = arg {
            let saved = core::mem::replace(&mut self.event, CurrentEvent::SnippetArg(u));
            run_compiled_snippet(self, snippet_id);
            self.event = saved;
        } else {
            run_compiled_snippet(self, snippet_id);
        }
    }

    // -------------------------------------------------------------------------
    // Card, Deck, Dice, Equipment, Switch, and Request Primitives
    // -------------------------------------------------------------------------

    pub fn find_char_pos(&self, uid: Uid) -> Option<(u8, usize)> {
        for (w, p) in self.state.players.iter().enumerate() {
            for (s, ch) in p.characters.iter().enumerate() {
                if ch.uid == uid {
                    return Some((w as u8, s));
                }
            }
        }
        None
    }

    pub fn draw_cards(&mut self, who: u8, count: usize) -> FixedVec<Uid, 12> {
        let mut drawn = FixedVec::<Uid, 12>::new();
        for _ in 0..count {
            if self.state.players[who as usize].pile.is_empty() {
                break;
            }
            let card = self.state.players[who as usize].pile.remove(0);
            let uid = card.uid;
            drawn.push(uid);
            self.insert_card_into_hands(who, card, EntryStatusKind::PendingFromDrawn, false);
        }
        drawn
    }

    pub fn draw_specific_card(&mut self, who: u8, card_uid: Uid) -> bool {
        let pos = self.state.players[who as usize]
            .pile
            .iter()
            .position(|c| c.uid == card_uid);
        if let Some(idx) = pos {
            let card = self.state.players[who as usize].pile.remove(idx);
            self.insert_card_into_hands(who, card, EntryStatusKind::PendingFromDrawn, false);
            true
        } else {
            false
        }
    }

    pub fn create_hand_card(&mut self, who: u8, def_idx: DefIdx, for_immediate_play: bool) -> Uid {
        let ed = &self.reg.entities[def_idx as usize];
        let uid = self.state.alloc_uid();
        let vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
        let card = CardInst {
            uid,
            def_idx,
            entry_status: if for_immediate_play {
                EntryStatusKind::Settled
            } else {
                EntryStatusKind::Pending
            },
            not_initial: true,
            uninit_vars: false,
            is_revealed: false,
            vars,
        };
        self.insert_card_into_hands(who, card, card.entry_status, for_immediate_play);
        uid
    }

    fn insert_card_into_hands(
        &mut self,
        who: u8,
        mut card: CardInst,
        entry_status: EntryStatusKind,
        for_immediate_play: bool,
    ) {
        card.entry_status = entry_status;
        let ed_lmask = self.reg.entities[card.def_idx as usize].hand_listen_mask;
        let p = &mut self.state.players[who as usize];
        let slot = p.hands.len();
        p.hands.push(card);
        p.listen_mask |= ed_lmask;
        p.hand_pile_listen_mask |= ed_lmask;
        if !for_immediate_play && p.hands.len() > 10 {
            let overflowed = p.hands.pop().unwrap();
            let (cost, _, _, _) = effective_card_cost(
                self.reg,
                self.state,
                who,
                overflowed.uid,
                overflowed.def_idx,
            );
            strip_card_attachments(self.state, who, overflowed.uid);
            let mut vars6 = [0i32; 6];
            vars6[..4].copy_from_slice(&overflowed.vars);
            self.state.players[who as usize]
                .removed_entities
                .push(RemovedInst {
                    uid: overflowed.uid,
                    def_idx: overflowed.def_idx,
                    entry_status: overflowed.entry_status, // KEEP Pending/PendingFromDrawn for overflow HCI!
                    not_initial: overflowed.not_initial,
                    snapshot_dice_cost: cost.dice_total(),
                    vars: vars6,
                });
            self.state.players[who as usize].listen_dirty = true;
        } else {
            self.state.opp_pub.on_hand_push(who, slot, self.state.round);
        }
    }

    pub fn create_pile_cards(&mut self, who: u8, def_idx: DefIdx, count: usize, strategy: &str) {
        let max_add = MAX_PILE.saturating_sub(self.state.players[who as usize].pile.len());
        let n = count.min(max_add);
        if n == 0 {
            return;
        }
        let mut cards = Vec::with_capacity(n);
        let ed = &self.reg.entities[def_idx as usize];
        for _ in 0..n {
            let uid = self.state.alloc_uid();
            let vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
            cards.push(CardInst {
                uid,
                def_idx,
                entry_status: EntryStatusKind::Settled,
                not_initial: true,
                uninit_vars: false,
                is_revealed: false,
                vars,
            });
        }
        self.insert_cards_into_pile(who, cards, strategy);
    }

    pub fn undraw_cards(&mut self, who: u8, card_uids: &[Uid], strategy: &str) {
        let mut cards = Vec::new();
        for &u in card_uids {
            if let Some(pos) = self.state.players[who as usize]
                .hands
                .iter()
                .position(|c| c.uid == u)
            {
                let mut c = self.state.players[who as usize].hands.remove(pos);
                let new_len = self.state.players[who as usize].hands.len();
                self.state.opp_pub.on_hand_remove(who, pos, new_len);
                c.entry_status = EntryStatusKind::Settled;
                c.is_revealed = false;
                cards.push(c);
            }
        }
        self.state.players[who as usize].listen_dirty = true;
        self.insert_cards_into_pile(who, cards, strategy);
    }

    fn insert_cards_into_pile(&mut self, who: u8, cards: Vec<CardInst>, strategy: &str) {
        let count = cards.len();
        if count == 0 {
            return;
        }
        let initial_len = self.state.players[who as usize].pile.len();
        match strategy {
            "top" => {
                for c in cards {
                    insert_into_fixed(&mut self.state.players[who as usize].pile, 0, c);
                }
            }
            "bottom" => {
                // Upstream `primitive_operations.ts:640,662`: `player` is an Immer snapshot before
                // the loop, so `targetIndex = initial_len` for every card in the batch!
                for c in cards {
                    insert_into_fixed(&mut self.state.players[who as usize].pile, initial_len, c);
                }
            }
            "random" => {
                // Upstream `primitive_operations.ts:640,673`: `player.pile.length` is the frozen
                // Immer snapshot length (`initial_len`) for every card in the batch!
                for c in cards {
                    let idx = self.state.rng.next_bound(initial_len + 1);
                    insert_into_fixed(&mut self.state.players[who as usize].pile, idx, c);
                }
            }
            "spaceAround" => {
                let len = self.state.players[who as usize].pile.len();
                let spaces = count + 1;
                let step = len / spaces;
                let rest = len % spaces;
                let mut j = step;
                for (i, c) in cards.into_iter().enumerate() {
                    if i < rest {
                        j += 1;
                    }
                    let idx = (i + j).min(self.state.players[who as usize].pile.len());
                    insert_into_fixed(&mut self.state.players[who as usize].pile, idx, c);
                    j += step;
                }
            }
            s if s.starts_with("topRange") => {
                let r = s[8..].parse::<usize>().unwrap_or(1).max(1);
                let range = r.min(self.state.players[who as usize].pile.len()).max(1);
                for c in cards {
                    let idx = self.state.rng.next_bound(range);
                    let clamped = idx.min(self.state.players[who as usize].pile.len());
                    insert_into_fixed(&mut self.state.players[who as usize].pile, clamped, c);
                }
            }
            s if s.starts_with("topIndex") => {
                let idx = s[8..].parse::<usize>().unwrap_or(0);
                for c in cards {
                    let clamped = idx.min(self.state.players[who as usize].pile.len());
                    insert_into_fixed(&mut self.state.players[who as usize].pile, clamped, c);
                }
            }
            _ => {
                for c in cards {
                    self.state.players[who as usize].pile.push(c);
                }
            }
        }
        self.state.players[who as usize].listen_dirty = true;
    }

    pub fn discard(&mut self, card_uid: Uid) {
        self.dispose(card_uid, DisposeReason::Discard, true);
    }

    /// Upstream `SkillContext::costSortedHands` (`skill_context.ts:524-538`):
    /// returns all hand cards stable-sorted by descending effective dice cost.
    pub fn cost_sorted_hands(&self, who: u8) -> EntityList {
        let mut pairs = FixedVec::<(Uid, u8), 32>::new();
        for c in self.state.players[who as usize].hands.iter() {
            let (cost, _, _, _) = effective_card_cost(self.reg, self.state, who, c.uid, c.def_idx);
            pairs.push((c.uid, cost.dice_total()));
        }
        // Stable sort descending by cost (matches JS `toSortedBy` preserving hand order on ties)
        pairs.as_mut_slice().sort_by_key(|a| std::cmp::Reverse(a.1));
        let mut out = EntityList::new();
        for &(uid, _) in pairs.iter() {
            out.push(uid);
        }
        out
    }

    /// Upstream `SkillContext::maxCostHands(count, { who })` (`skill_context.ts:541-546`).
    pub fn max_cost_hands(&self, who: u8, count: usize) -> EntityList {
        let sorted = self.cost_sorted_hands(who);
        let mut out = EntityList::new();
        for &u in sorted.as_slice().iter().take(count) {
            out.push(u);
        }
        out
    }

    /// Upstream `SkillContext::discardMaxCostHands` (`skill_context.ts:1638-1666`):
    /// each iteration filters hands tied at max cost and picks `this.random(candidates)`.
    pub fn discard_max_cost_hands(&mut self, who: u8, count: usize) -> FixedVec<Uid, 12> {
        let mut discarded = FixedVec::<Uid, 12>::new();
        for _ in 0..count {
            let mut max_cost = 0u8;
            let mut cands = FixedVec::<Uid, MAX_HANDS>::new();
            for c in self.state.players[who as usize].hands.iter() {
                let (cost, _, _, _) =
                    effective_card_cost(self.reg, self.state, who, c.uid, c.def_idx);
                let t = cost.dice_total();
                if cands.is_empty() || t > max_cost {
                    max_cost = t;
                    cands.clear();
                    cands.push(c.uid);
                } else if t == max_cost {
                    cands.push(c.uid);
                }
            }
            if cands.is_empty() {
                break;
            }
            let idx = self.state.rng.next_bound(cands.len());
            let pick = cands.as_slice()[idx];
            discarded.push(pick);
            self.discard(pick);
        }
        discarded
    }

    pub fn steal_hand_card(&mut self, from_who: u8, to_who: u8, card_uid: Uid) -> Option<Uid> {
        let pos = self.state.players[from_who as usize]
            .hands
            .iter()
            .position(|c| c.uid == card_uid)?;
        let mut card = self.state.players[from_who as usize].hands.remove(pos);
        let new_len = self.state.players[from_who as usize].hands.len();
        self.state.opp_pub.on_hand_remove(from_who, pos, new_len);
        // Stolen hand cards are publicly known to both players (exact ShadowSession parity).
        card.is_revealed = true;
        // Move card's attachments to new owner too
        let mut moved_atts = FixedVec::<AttachmentInst, 8>::new();
        let mut i = 0;
        while i < self.state.players[from_who as usize].attachments.len() {
            if self.state.players[from_who as usize].attachments.as_slice()[i].host_uid == card_uid
            {
                moved_atts.push(self.state.players[from_who as usize].attachments.remove(i));
            } else {
                i += 1;
            }
        }
        for a in moved_atts.iter().copied() {
            if self.state.players[to_who as usize].attachments.len() < MAX_ATTACHMENTS_PER_PLAYER {
                self.state.players[to_who as usize].attachments.push(a);
                let am = self.reg.entities[a.def_idx as usize].listen_mask;
                self.state.players[to_who as usize].listen_mask |= am;
                self.state.players[to_who as usize].hand_pile_listen_mask |= am;
            }
        }
        self.state.players[from_who as usize].listen_dirty = true;
        self.insert_card_into_hands(to_who, card, EntryStatusKind::Pending, false);
        Some(card_uid)
    }

    pub fn swap_player_hand_cards(&mut self) {
        let mut h0 = self.state.players[0].hands;
        let mut h1 = self.state.players[1].hands;
        // Swapped hand cards were previously held by the opponent, so mark publicly revealed.
        for c in h0.as_mut_slice() {
            c.is_revealed = true;
        }
        for c in h1.as_mut_slice() {
            c.is_revealed = true;
        }
        // Only swap attachments hosted on hand cards — keep pile-hosted attachments with their owner!
        let mut new_a0 = FixedVec::<AttachmentInst, MAX_ATTACHMENTS_PER_PLAYER>::new();
        let mut new_a1 = FixedVec::<AttachmentInst, MAX_ATTACHMENTS_PER_PLAYER>::new();
        for &a in self.state.players[0].attachments.as_slice() {
            if h0.iter().any(|c| c.uid == a.host_uid) {
                let _ = new_a1.push(a);
            } else {
                let _ = new_a0.push(a);
            }
        }
        for &a in self.state.players[1].attachments.as_slice() {
            if h1.iter().any(|c| c.uid == a.host_uid) {
                let _ = new_a0.push(a);
            } else {
                let _ = new_a1.push(a);
            }
        }
        let n0 = h1.len();
        let n1 = h0.len();
        self.state.players[0].hands = h1;
        self.state.players[1].hands = h0;
        self.state.opp_pub.on_hand_swap(n0, n1, self.state.round);
        self.state.players[0].attachments = new_a0;
        self.state.players[1].attachments = new_a1;
        self.state.players[0].invalidate_listen();
        self.state.players[1].invalidate_listen();
    }

    pub fn swap_character_position(&mut self, who: u8, uid_a: Uid, uid_b: Uid) {
        let p = &mut self.state.players[who as usize];
        let a = p.characters.iter().position(|c| c.uid == uid_a);
        let b = p.characters.iter().position(|c| c.uid == uid_b);
        if let (Some(ia), Some(ib)) = (a, b) {
            p.characters.swap(ia, ib);
        }
    }

    pub fn switch_active(
        &mut self,
        who: u8,
        target_uid: Uid,
        fast: Option<bool>,
        from_reaction: Option<ReactionKind>,
        is_via: bool,
    ) {
        let from_uid = self.state.players[who as usize].active_char_uid;
        if from_uid == target_uid || target_uid.is_none() {
            return;
        }
        // Check target is alive
        if !self.state.players[who as usize]
            .characters
            .iter()
            .any(|c| c.uid == target_uid && c.alive)
        {
            return;
        }
        // Check immuneControl on `from` when switched via a skill/reaction
        if is_via && from_uid.is_some() {
            let immune = self.state.players[who as usize]
                .characters
                .iter()
                .find(|c| c.uid == from_uid)
                .is_some_and(|ch| {
                    ch.entities.iter().any(|e| {
                        (self.reg.entities[e.def_idx as usize].tags & tag_bit::IMMUNE_CONTROL) != 0
                    })
                });
            if immune {
                return;
            }
        }
        let p = &mut self.state.players[who as usize];
        p.active_char_uid = target_uid;
        self.batch.pending_events.push(QueuedEventV2::SwitchActive {
            who,
            from_uid,
            to_uid: target_uid,
            fast: fast.unwrap_or(false),
            from_reaction,
            via: if is_via { Some(self.skill_ref) } else { None },
        });
    }

    /// Exact upstream `computeConvertDice(player, target, count)` (`utils.ts:1105-1133`):
    /// Protects `Omni` and `target_kind`; sorts remaining dice by `[+useful, count(d), diceIndex(d)]`
    /// ascending, converts the first `count` dice to `target_kind`.
    pub fn convert_dice(&mut self, who: u8, target_kind: DiceKind, count: u8) {
        let useful = self.state.players[who as usize].useful_elem_mask(self.reg);
        let pool = self.state.players[who as usize].dice;
        let mut order: [(u8, u8, u8, u8); 7] = [(0, 0, 0, 0); 7];
        let mut n_elems = 0usize;
        for e in 1..=7u8 {
            let dk = DiceKind::from_u8(e);
            if dk == target_kind {
                continue;
            }
            let c = pool.count(dk);
            if c > 0 {
                let is_useful = u8::from((useful & (1 << e)) != 0);
                order[n_elems] = (is_useful, c, dk.dice_index(), e);
                n_elems += 1;
            }
        }
        order[..n_elems].sort_unstable();
        let mut left = count;
        for &(_, c, _, e) in &order[..n_elems] {
            if left == 0 {
                break;
            }
            let take = c.min(left);
            let dk = DiceKind::from_u8(e);
            self.state.players[who as usize].dice.remove(dk, take);
            self.state.players[who as usize].dice.add(target_kind, take);
            left -= take;
        }
    }

    /// Exact upstream `SkillContext::absorbDice(strategy, count)` (`skill_context.ts:1252-1312`).
    pub fn absorb_dice_mode(
        &mut self,
        who: u8,
        diff_mode: bool,
        count: u8,
    ) -> FixedVec<DiceKind, 16> {
        let pool = self.state.players[who as usize].dice;
        let mut counts = [0u8; 9];
        let mut all = FixedVec::<DiceKind, 16>::new();
        for dk in [
            DiceKind::OmniOrAligned,
            DiceKind::Cryo,
            DiceKind::Hydro,
            DiceKind::Pyro,
            DiceKind::Electro,
            DiceKind::Anemo,
            DiceKind::Geo,
            DiceKind::Dendro,
        ] {
            let c = pool.count(dk);
            counts[dk as usize] = c;
            for _ in 0..c {
                if all.len() < 16 {
                    all.push(dk);
                }
            }
        }
        // Sort key: [+(dice === Omni), -count(dice), diceIndex(dice)]
        all.as_mut_slice().sort_by_key(|&d| {
            let omni_last = u8::from(d == DiceKind::OmniOrAligned);
            let neg_cnt = -(counts[d as usize] as i8);
            let d_idx = d.dice_index();
            (omni_last, neg_cnt, d_idx)
        });

        let mut absorbed = FixedVec::<DiceKind, 16>::new();
        if !diff_mode {
            let take = (count as usize).min(all.len());
            for &d in &all.as_slice()[..take] {
                absorbed.push(d);
                self.state.players[who as usize].dice.remove(d, 1);
            }
        } else {
            let mut rem = all;
            for _ in 0..count {
                let mut picked = None;
                for i in 0..rem.len() {
                    let d = rem.as_slice()[i];
                    if d == DiceKind::OmniOrAligned || !absorbed.as_slice().contains(&d) {
                        picked = Some(i);
                        break;
                    }
                }
                if let Some(i) = picked {
                    let d = rem.remove(i);
                    absorbed.push(d);
                    self.state.players[who as usize].dice.remove(d, 1);
                } else {
                    break;
                }
            }
        }
        absorbed
    }

    pub fn attach(
        &mut self,
        host_uid: Uid,
        att_def_idx: DefIdx,
        overrides: &[(VarId, i32)],
    ) -> Option<Uid> {
        let info = find_entity_info(self.reg, self.state, host_uid)?;
        if !matches!(info.area.kind, AreaKind::Hands | AreaKind::Pile) {
            return None;
        }
        let who = info.area.who;
        let ed = &self.reg.entities[att_def_idx as usize];
        // Check override existing same-def attachment on same host
        if let Some(pos) = self.state.players[who as usize]
            .attachments
            .iter()
            .position(|a| a.host_uid == host_uid && a.def_idx == att_def_idx)
        {
            let cur_layer = self.state.players[who as usize].attachments.as_slice()[pos].layer;
            let merged =
                compute_inserted_vars::<1>(ed.var_configs, Some(&[cur_layer]), overrides, false);
            let att = self.state.players[who as usize]
                .attachments
                .get_mut(pos)
                .unwrap();
            att.layer = merged[0];
            let uid = att.uid;
            let mut ov6 = [0i32; 6];
            ov6[0] = cur_layer;
            self.batch.pending_events.push(QueuedEventV2::Enter {
                entity_uid: uid,
                entity_area: EntityArea {
                    who,
                    kind: info.area.kind,
                    host_uid,
                },
                entity_def: att_def_idx,
                overridden: true,
                overridden_vars: ov6,
                via: self.skill_ref,
            });
            return Some(uid);
        }
        if self.state.players[who as usize].attachments.len() >= MAX_ATTACHMENTS_PER_PLAYER {
            return None;
        }
        let uid = self.state.alloc_uid();
        let vars = compute_inserted_vars::<1>(ed.var_configs, None, overrides, false);
        let p = &mut self.state.players[who as usize];
        p.attachments.push(AttachmentInst {
            uid,
            host_uid,
            def_idx: att_def_idx,
            entry_status: EntryStatusKind::Settled,
            layer: vars[0],
        });
        p.add_hand_pile_listen(ed.listen_mask);
        self.batch
            .pending_events
            .push_checked(QueuedEventV2::Enter {
                entity_uid: uid,
                entity_area: EntityArea {
                    who,
                    kind: info.area.kind,
                    host_uid,
                },
                entity_def: att_def_idx,
                overridden: false,
                overridden_vars: [0; 6],
                via: self.skill_ref,
            });
        Some(uid)
    }

    fn attach_cost_change(&mut self, host_uid: Uid, mut value: i32, is_increase: bool) {
        let (consume_def, incoming_def) = if is_increase {
            (
                self.reg.common_defs.cost_reduction,
                self.reg.common_defs.cost_increase,
            )
        } else {
            (
                self.reg.common_defs.cost_increase,
                self.reg.common_defs.cost_reduction,
            )
        };
        if let Some(info) = find_entity_info(self.reg, self.state, host_uid) {
            let who = info.area.who as usize;
            let existed = self.state.players[who]
                .attachments
                .iter()
                .position(|a| a.host_uid == host_uid && a.def_idx == consume_def);
            if let Some(pos) = existed {
                let att_uid = self.state.players[who].attachments.as_slice()[pos].uid;
                let existed_layer = self.state.players[who].attachments.as_slice()[pos].layer;
                if existed_layer > value {
                    self.var_set(att_uid, VAR_LAYER, existed_layer - value);
                } else {
                    self.state.players[who].attachments.remove(pos);
                    self.state.players[who].listen_dirty = true;
                }
                value -= existed_layer;
            }
        }
        if value > 0 {
            self.attach(host_uid, incoming_def, &[(VAR_LAYER, value)]);
        }
    }

    pub fn attach_cost_reduction(&mut self, host_uid: Uid, amount: i32) {
        self.attach_cost_change(host_uid, amount, false);
    }

    pub fn attach_cost_increase(&mut self, host_uid: Uid, amount: i32) {
        self.attach_cost_change(host_uid, amount, true);
    }

    /// Create & equip a brand-new equipment entity from a `DefIdx` (e.g. Mualani `:equip(BiteyShark, :self)`).
    pub fn equip_from_def(
        &mut self,
        def_idx: DefIdx,
        target_char_uid: Uid,
        overrides: &[(VarId, i32)],
    ) -> Option<Uid> {
        let (target_who, target_slot) = self.find_char_pos(target_char_uid)?;
        let ed = &self.reg.entities[def_idx as usize];
        for tag in [tag_bit::ARTIFACT, tag_bit::WEAPON, tag_bit::TECHNIQUE] {
            if (ed.tags & tag) != 0 {
                let mut existing = Uid::NONE;
                for ce in self.state.players[target_who as usize].characters[target_slot]
                    .entities
                    .iter()
                {
                    let ced = &self.reg.entities[ce.def_idx as usize];
                    if ced.kind == EntityKind::Equipment && (ced.tags & tag) != 0 {
                        existing = ce.uid;
                        break;
                    }
                }
                if existing.is_some() {
                    self.dispose(existing, DisposeReason::EquipOverridden, true);
                }
            }
        }
        // Check same-definition override (`primitive_operations.ts:801-847`, e.g. Talent dup-equip).
        if let Some(pos) = self.state.players[target_who as usize].characters[target_slot]
            .entities
            .iter()
            .position(|e| e.def_idx == def_idx)
        {
            let old_vars = self.state.players[target_who as usize].characters[target_slot]
                .entities
                .as_slice()[pos]
                .vars;
            let merged =
                compute_inserted_vars::<3>(ed.var_configs, Some(&old_vars), overrides, false);
            let e_mut = self.state.players[target_who as usize].characters[target_slot]
                .entities
                .get_mut(pos)
                .unwrap();
            e_mut.vars = merged;
            let uid = e_mut.uid;
            let mut ov6 = [0i32; 6];
            ov6[..3].copy_from_slice(&old_vars);
            self.batch.pending_events.push(QueuedEventV2::Enter {
                entity_uid: uid,
                entity_area: EntityArea {
                    who: target_who,
                    kind: AreaKind::Characters,
                    host_uid: target_char_uid,
                },
                entity_def: def_idx,
                overridden: true,
                overridden_vars: ov6,
                via: self.skill_ref,
            });
            return Some(uid);
        }
        if self.state.players[target_who as usize].characters[target_slot]
            .entities
            .len()
            >= MAX_CHAR_ENTITIES
        {
            return None;
        }
        let uid = self.state.alloc_uid();
        let vars = compute_inserted_vars::<3>(ed.var_configs, None, overrides, false);
        let p = &mut self.state.players[target_who as usize];
        p.characters[target_slot].entities.push(CharEntityInst {
            uid,
            def_idx,
            entry_status: EntryStatusKind::Settled,
            vars,
        });
        p.add_on_stage_listen(ed.listen_mask);
        self.batch
            .pending_events
            .push_checked(QueuedEventV2::Enter {
                entity_uid: uid,
                entity_area: EntityArea {
                    who: target_who,
                    kind: AreaKind::Characters,
                    host_uid: target_char_uid,
                },
                entity_def: def_idx,
                overridden: false,
                overridden_vars: [0; 6],
                via: self.skill_ref,
            });
        Some(uid)
    }

    pub fn equip_existing(&mut self, card_uid: Uid, target_char_uid: Uid) -> Option<Uid> {
        let card_info = find_entity_info(self.reg, self.state, card_uid)?;
        let (target_who, target_slot) = self.find_char_pos(target_char_uid)?;
        let ed = &self.reg.entities[card_info.def_idx as usize];
        // Dispose replaced weapon / artifact / technique on target char
        for tag in [tag_bit::ARTIFACT, tag_bit::WEAPON, tag_bit::TECHNIQUE] {
            if (ed.tags & tag) != 0 {
                let mut existing = Uid::NONE;
                for ce in self.state.players[target_who as usize].characters[target_slot]
                    .entities
                    .iter()
                {
                    let ced = &self.reg.entities[ce.def_idx as usize];
                    if ced.kind == EntityKind::Equipment && (ced.tags & tag) != 0 {
                        existing = ce.uid;
                        break;
                    }
                }
                if existing.is_some() {
                    self.dispose(existing, DisposeReason::EquipOverridden, true);
                }
            }
        }
        // Check same-definition override on target character (`primitive_operations.ts:801-847`).
        if let Some(existing_pos) = self.state.players[target_who as usize].characters[target_slot]
            .entities
            .iter()
            .position(|e| e.def_idx == card_info.def_idx)
        {
            let _ = remove_entity_to_graveyard(self.reg, self.state, card_uid);
            let old_vars = self.state.players[target_who as usize].characters[target_slot]
                .entities
                .as_slice()[existing_pos]
                .vars;
            let merged = compute_inserted_vars::<3>(ed.var_configs, Some(&old_vars), &[], false);
            let e_mut = self.state.players[target_who as usize].characters[target_slot]
                .entities
                .get_mut(existing_pos)
                .unwrap();
            e_mut.vars = merged;
            let uid = e_mut.uid;
            self.state.players[card_info.area.who as usize].listen_dirty = true;
            return Some(uid);
        }
        // Check destination capacity BEFORE removing from source zone (no silent entity erasure!).
        if self.state.players[target_who as usize].characters[target_slot]
            .entities
            .len()
            >= MAX_CHAR_ENTITIES
        {
            return None;
        }
        // Remove card from its source zone (hand / pile / other char) without emitting onDispose
        let mut vars3 = [0i32; 3];
        let mut removed_ok = false;
        let src_who = card_info.area.who as usize;
        match card_info.area.kind {
            AreaKind::Hands => {
                if let Some(pos) = self.state.players[src_who]
                    .hands
                    .iter()
                    .position(|c| c.uid == card_uid)
                {
                    let c = self.state.players[src_who].hands.remove(pos);
                    let new_len = self.state.players[src_who].hands.len();
                    self.state
                        .opp_pub
                        .on_hand_remove(card_info.area.who, pos, new_len);
                    vars3.copy_from_slice(&c.vars[..3]);
                    strip_card_attachments(self.state, card_info.area.who, card_uid);
                    removed_ok = true;
                }
            }
            AreaKind::Characters => {
                for ch in &mut self.state.players[src_who].characters {
                    if let Some(pos) = ch.entities.iter().position(|e| e.uid == card_uid) {
                        let e = ch.entities.remove(pos);
                        vars3 = e.vars;
                        removed_ok = true;
                        break;
                    }
                }
            }
            _ => {}
        }
        if !removed_ok {
            return None;
        }
        let vars = compute_inserted_vars::<3>(ed.var_configs, None, &[], false);
        let final_vars = if card_info.area.kind == AreaKind::Characters {
            vars3
        } else {
            vars
        };
        let p = &mut self.state.players[target_who as usize];
        p.characters[target_slot].entities.push(CharEntityInst {
            uid: card_uid,
            def_idx: card_info.def_idx,
            entry_status: EntryStatusKind::Settled,
            vars: final_vars,
        });
        p.add_on_stage_listen(ed.listen_mask);
        self.state.players[src_who].invalidate_listen();
        Some(card_uid)
    }

    /// Exact upstream `SkillContext::unequip()` (`skill_context.ts:998-1017`):
    /// resets all entity variables to initial values and moves equipment from character back to `hands`.
    pub fn unequip(&mut self, eq_uid: Uid) -> bool {
        let Some(info) = find_entity_info(self.reg, self.state, eq_uid) else {
            return false;
        };
        if info.area.kind != AreaKind::Characters {
            return false;
        }
        let who = info.area.who;
        let mut removed: Option<CharEntityInst> = None;
        for ch in &mut self.state.players[who as usize].characters {
            if let Some(pos) = ch.entities.iter().position(|e| e.uid == eq_uid) {
                removed = Some(ch.entities.remove(pos));
                break;
            }
        }
        let Some(ent) = removed else {
            return false;
        };
        let ed = &self.reg.entities[ent.def_idx as usize];
        let reset_vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
        let in_init = self.state.players[who as usize]
            .initial_pile_defs
            .as_slice()
            .contains(&ent.def_idx);
        let card = CardInst {
            uid: ent.uid,
            def_idx: ent.def_idx,
            entry_status: EntryStatusKind::Pending,
            not_initial: !in_init,
            uninit_vars: false,
            is_revealed: true,
            vars: reset_vars,
        };
        self.state.players[who as usize].listen_dirty = true;
        self.insert_card_into_hands(who, card, EntryStatusKind::Pending, false);
        true
    }

    /// Exact upstream `moveEntity(entity, area)` (`base/mutation.ts` `moveEntity`):
    /// moves an entity between zones (characters / supports / hands / summons / combatStatuses)
    /// without emitting `onDispose` or `onEnter`.
    pub fn move_entity_to_area(
        &mut self,
        uid: Uid,
        target_kind: AreaKind,
        target_who: u8,
        target_host_uid: Uid,
    ) -> bool {
        let Some(info) = find_entity_info(self.reg, self.state, uid) else {
            return false;
        };
        let src_who = info.area.who as usize;
        let def_idx = info.def_idx;
        let dst = target_who as usize;
        // Validate destination zone & capacity BEFORE removing from source zone!
        let target_char_slot = match target_kind {
            AreaKind::Characters => {
                let Some((_, slot)) = self.find_char_pos(target_host_uid) else {
                    return false;
                };
                if self.state.players[dst].characters[slot].entities.len() >= MAX_CHAR_ENTITIES {
                    return false;
                }
                Some(slot)
            }
            AreaKind::Supports => {
                if self.state.players[dst].supports.len() >= MAX_SUPPORTS {
                    return false;
                }
                None
            }
            AreaKind::Hands => None,
            _ => return false,
        };
        let mut vars6 = [0i32; 6];
        let mut removed = false;
        let mut prev_is_revealed = false;
        match info.area.kind {
            AreaKind::Characters => {
                for ch in &mut self.state.players[src_who].characters {
                    if let Some(pos) = ch.entities.iter().position(|e| e.uid == uid) {
                        let e = ch.entities.remove(pos);
                        vars6[..3].copy_from_slice(&e.vars);
                        removed = true;
                        break;
                    }
                }
            }
            AreaKind::Supports => {
                if let Some(pos) = self.state.players[src_who]
                    .supports
                    .iter()
                    .position(|s| s.uid == uid)
                {
                    let s = self.state.players[src_who].supports.remove(pos);
                    vars6[..4].copy_from_slice(&s.vars);
                    removed = true;
                }
            }
            AreaKind::Summons => {
                if let Some(pos) = self.state.players[src_who]
                    .summons
                    .iter()
                    .position(|s| s.uid == uid)
                {
                    let s = self.state.players[src_who].summons.remove(pos);
                    vars6[..4].copy_from_slice(&s.vars);
                    removed = true;
                }
            }
            AreaKind::CombatStatuses => {
                if let Some(pos) = self.state.players[src_who]
                    .combat_statuses
                    .iter()
                    .position(|s| s.uid == uid)
                {
                    let s = self.state.players[src_who].combat_statuses.remove(pos);
                    vars6 = s.vars;
                    removed = true;
                }
            }
            AreaKind::Hands => {
                if let Some(pos) = self.state.players[src_who]
                    .hands
                    .iter()
                    .position(|c| c.uid == uid)
                {
                    let c = self.state.players[src_who].hands.remove(pos);
                    let new_len = self.state.players[src_who].hands.len();
                    self.state
                        .opp_pub
                        .on_hand_remove(info.area.who, pos, new_len);
                    prev_is_revealed = c.is_revealed;
                    vars6[..4].copy_from_slice(&c.vars);
                    strip_card_attachments(self.state, info.area.who, uid);
                    removed = true;
                }
            }
            _ => {}
        }
        if !removed {
            return false;
        }
        self.state.players[src_who].invalidate_listen();
        let ed = &self.reg.entities[def_idx as usize];
        match target_kind {
            AreaKind::Characters => {
                let slot = target_char_slot.unwrap();
                let p = &mut self.state.players[dst];
                let mut v3 = [0i32; 3];
                v3.copy_from_slice(&vars6[..3]);
                p.characters[slot].entities.push(CharEntityInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars: v3,
                });
                p.add_on_stage_listen(ed.listen_mask);
                p.invalidate_listen();
                true
            }
            AreaKind::Supports => {
                let p = &mut self.state.players[dst];
                let mut v4 = [0i32; 4];
                v4.copy_from_slice(&vars6[..4]);
                p.supports.push(SupportInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Settled,
                    vars: v4,
                });
                p.add_on_stage_listen(ed.listen_mask);
                p.invalidate_listen();
                true
            }
            AreaKind::Hands => {
                let mut v4 = [0i32; 4];
                v4.copy_from_slice(&vars6[..4]);
                let in_init = self.state.players[dst]
                    .initial_pile_defs
                    .as_slice()
                    .contains(&def_idx);
                let is_revealed = src_who != dst
                    || matches!(
                        info.area.kind,
                        AreaKind::Characters
                            | AreaKind::Supports
                            | AreaKind::Summons
                            | AreaKind::CombatStatuses
                    )
                    || prev_is_revealed;
                let card = CardInst {
                    uid,
                    def_idx,
                    entry_status: EntryStatusKind::Pending,
                    not_initial: !in_init,
                    uninit_vars: false,
                    is_revealed,
                    vars: v4,
                };
                self.insert_card_into_hands(target_who, card, EntryStatusKind::Pending, false);
                true
            }
            _ => false,
        }
    }

    pub fn move_card_to_supports(&mut self, card_uid: Uid, who: u8) -> bool {
        if self.state.players[who as usize].supports.len() >= MAX_SUPPORTS {
            return false;
        }
        let pos = self.state.players[who as usize]
            .hands
            .iter()
            .position(|c| c.uid == card_uid);
        let Some(idx) = pos else {
            return false;
        };
        let c = self.state.players[who as usize].hands.remove(idx);
        let new_len = self.state.players[who as usize].hands.len();
        self.state.opp_pub.on_hand_remove(who, idx, new_len);
        strip_card_attachments(self.state, who, card_uid);
        let ed = &self.reg.entities[c.def_idx as usize];
        let vars = compute_inserted_vars::<4>(ed.var_configs, None, &[], false);
        let p = &mut self.state.players[who as usize];
        p.supports.push(SupportInst {
            uid: c.uid,
            def_idx: c.def_idx,
            entry_status: EntryStatusKind::Settled,
            vars,
        });
        p.add_on_stage_listen(ed.listen_mask);
        p.invalidate_listen();
        true
    }

    pub fn transform_definition(&mut self, uid: Uid, new_official_id: u32) {
        if let Some((who, slot)) = self.find_char_pos(uid) {
            if let Some(new_didx) = self.reg.find_char(new_official_id) {
                let cd = &self.reg.characters[new_didx as usize];
                let p = &mut self.state.players[who as usize];
                let old_didx = p.characters[slot].def_idx;
                p.characters[slot].def_idx = new_didx;
                p.characters[slot].max_energy = cd.max_energy;
                p.characters[slot].entry_status = EntryStatusKind::PendingFromTransform;
                // Exact upstream `base/mutation.ts:514-522`: move roundSkillLog entries to newDef,
                // inserting an empty sentinel entry if oldDef had none.
                let mut moved = false;
                for entry in p.round_skill_log.as_mut_slice() {
                    if entry.char_def_idx == old_didx {
                        entry.char_def_idx = new_didx;
                        moved = true;
                    }
                }
                if !moved && p.round_skill_log.len() < MAX_ROUND_SKILL_LOG {
                    p.round_skill_log.push(RoundSkillEntry {
                        char_def_idx: new_didx,
                        skill_idx: INVALID_SKILL,
                    });
                }
                p.listen_dirty = true;
            }
            return;
        }
        if let Some(new_didx) = self.reg.find_entity(new_official_id) {
            for p in &mut self.state.players {
                for ch in &mut p.characters {
                    for e in ch.entities.as_mut_slice() {
                        if e.uid == uid {
                            e.def_idx = new_didx;
                            e.entry_status = EntryStatusKind::PendingFromTransform;
                            p.listen_dirty = true;
                            return;
                        }
                    }
                }
                for cs in p.combat_statuses.as_mut_slice() {
                    if cs.uid == uid {
                        cs.def_idx = new_didx;
                        cs.entry_status = EntryStatusKind::PendingFromTransform;
                        p.listen_dirty = true;
                        return;
                    }
                }
                for sm in p.summons.as_mut_slice() {
                    if sm.uid == uid {
                        sm.def_idx = new_didx;
                        sm.entry_status = EntryStatusKind::PendingFromTransform;
                        p.listen_dirty = true;
                        return;
                    }
                }
                for sp in p.supports.as_mut_slice() {
                    if sp.uid == uid {
                        sp.def_idx = new_didx;
                        sp.entry_status = EntryStatusKind::PendingFromTransform;
                        p.listen_dirty = true;
                        return;
                    }
                }
                for hc in p.hands.as_mut_slice() {
                    if hc.uid == uid {
                        hc.def_idx = new_didx;
                        hc.entry_status = EntryStatusKind::PendingFromTransform;
                        p.listen_dirty = true;
                        return;
                    }
                }
                for pc in p.pile.as_mut_slice() {
                    if pc.uid == uid {
                        pc.def_idx = new_didx;
                        pc.entry_status = EntryStatusKind::PendingFromTransform;
                        p.listen_dirty = true;
                        return;
                    }
                }
            }
        }
    }

    pub fn gain_nightsoul(&mut self, target_char_uid: Uid, amount: i32) {
        if let Some((who, slot)) = self.find_char_pos(target_char_uid) {
            let ch = &self.state.players[who as usize].characters[slot];
            let ns_def = self.reg.characters[ch.def_idx as usize].associated_nightsoul_def;
            if let Some(existing) = ch.entities.iter().find(|e| {
                (self.reg.entities[e.def_idx as usize].tags & tag_bit::NIGHTSOULS_BLESSING) != 0
            }) {
                let uid = existing.uid;
                self.var_add(uid, VAR_NIGHTSOUL, amount);
            } else if ns_def != INVALID_DEF {
                // Upstream `skill_context.ts:1697-1721`: create with `nightsoul = 0`, then
                // `addVariable("nightsoul", amount)` so `on gainNightsoul` listeners fire!
                if let Some(uid) = self.insert_entity_on_stage(
                    ns_def,
                    who,
                    target_char_uid,
                    &[(VAR_NIGHTSOUL, 0)],
                    false,
                ) {
                    self.var_add(uid, VAR_NIGHTSOUL, amount);
                }
            }
        }
    }

    pub fn consume_nightsoul(&mut self, target_char_uid: Uid, amount: i32) {
        if let Some((who, slot)) = self.find_char_pos(target_char_uid)
            && let Some(existing) = self.state.players[who as usize].characters[slot]
                .entities
                .iter()
                .find(|e| {
                    (self.reg.entities[e.def_idx as usize].tags & tag_bit::NIGHTSOULS_BLESSING) != 0
                })
        {
            let uid = existing.uid;
            let cur = self.var_get(uid, VAR_NIGHTSOUL);
            let next = (cur - amount).max(0);
            self.var_set(uid, VAR_NIGHTSOUL, next);
        }
    }

    // Inline event mutators (`:e.*`)
    pub fn e_increase_damage(&mut self, delta: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyDamage { increased, .. }) =
            &mut self.event
        {
            *increased += delta;
        }
    }
    pub fn e_decrease_damage(&mut self, delta: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyDamage { decreased, .. }) =
            &mut self.event
        {
            *decreased += delta;
        }
    }
    pub fn e_multiply_damage(&mut self, factor: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyDamage { multiplied, .. }) =
            &mut self.event
        {
            *multiplied += factor;
        }
    }
    pub fn e_divide_damage(&mut self, div: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyDamage { divider, .. }) = &mut self.event
        {
            *divider = (*divider).saturating_mul(div.max(1));
        }
    }
    pub fn e_change_damage_type(&mut self, dt: DamageKind) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyDamage { dmg_type, .. }) = &mut self.event
        {
            *dmg_type = dt;
        }
    }
    pub fn e_decrease_heal(&mut self, delta: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyHeal {
            target_uid,
            expected_value,
            value,
            cancelled,
            ..
        }) = &mut self.event
            && !*cancelled
        {
            let target_uid = *target_uid;
            let new_expected = (*expected_value - delta).max(0);
            *expected_value = new_expected;
            let injury = self
                .state
                .players
                .iter()
                .flat_map(|p| p.characters.iter())
                .find(|c| c.uid == target_uid)
                .map_or(new_expected, |c| (c.max_hp - c.hp).max(0));
            *value = new_expected.min(injury);
        }
    }
    pub fn e_cancel(&mut self) {
        match &mut self.event {
            CurrentEvent::Inline(InlineEventArg::ModifyHeal { cancelled, .. }) => *cancelled = true,
            CurrentEvent::Inline(InlineEventArg::ModifyChangeVariable { cancelled, .. }) => {
                *cancelled = true;
            }
            _ => {}
        }
    }
    pub fn e_cancel_apply_aura(&mut self) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyReaction {
            cancel_apply_aura, ..
        }) = &mut self.event
        {
            *cancel_apply_aura = true;
        }
    }
    pub fn e_cancel_core_effects(&mut self) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyReaction {
            cancel_core_effects,
            ..
        }) = &mut self.event
        {
            *cancel_core_effects = true;
        }
    }
    pub fn e_set_fast_action(&mut self) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            a.is_fast = true;
        }
    }
    pub fn e_deduct_omni_cost(&mut self, n: u8) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            a.cost.deduct_omni(n);
        }
    }
    pub fn e_deduct_void_cost(&mut self, n: u8) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            a.cost.deduct_void(n);
        }
    }
    pub fn e_deduct_cost(&mut self, kind: DiceKind, n: u8) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            match kind {
                DiceKind::Void => {
                    let _ = a.cost.deduct_void(n);
                }
                DiceKind::OmniOrAligned => {
                    let _ = a.cost.deduct_omni(n);
                }
                _ => {
                    let _ = a.cost.deduct_elem(kind, n);
                }
            }
        }
    }
    pub fn e_deduct_all_cost(&mut self) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            a.cost = ExactCost::ZERO;
        }
    }
    pub fn e_add_cost(&mut self, kind: DiceKind, n: u8) {
        if let CurrentEvent::ModifyAction(a) = &mut self.event {
            a.add_cost(kind, n);
        }
    }
    pub fn e_fix_dice(&mut self, kind: DiceKind, count: u8) {
        let max_dice = usize::from(self.state.config.roll_dice_count.clamp(1, 16));
        if let CurrentEvent::ModifyRoll(r) = &mut self.event {
            for _ in 0..count {
                if r.fixed_dice.len() < max_dice {
                    r.fixed_dice.push(kind);
                }
            }
        }
    }
    pub fn e_add_reroll_count(&mut self, n: u8) {
        if let CurrentEvent::ModifyRoll(r) = &mut self.event {
            r.reroll_count = r.reroll_count.saturating_add(n);
        }
    }
    pub fn immune(&mut self, heal_val: i32) {
        if let CurrentEvent::Inline(InlineEventArg::ModifyZeroHealth { immune_heal, .. }) =
            &mut self.event
        {
            *immune_heal = Some(heal_val);
        }
    }
    pub fn abort_preview(&mut self) {
        if self.is_preview {
            self.preview_aborted = true;
        }
    }

    // Request enqueuers (`:selectAndCreateHandCard`, `:useSkill`, `:adventure`, `:rerollDice`, etc.)
    pub fn enqueue_select_card(
        &mut self,
        who: u8,
        def_ids: &[u32],
        kind: u8,
        target_mode: PlayTargetMode,
    ) {
        let mut cands = [INVALID_DEF; 5];
        let mut cnt = 0usize;
        for &off in def_ids {
            if cnt >= 5 {
                break;
            }
            if let Some(didx) = self.reg.find_entity(off) {
                cands[cnt] = didx;
                cnt += 1;
            }
        }
        if cnt > 0 {
            self.batch
                .pending_events
                .push(QueuedEventV2::RequestSelectCard {
                    who,
                    count: cnt as u8,
                    candidates: cands,
                    kind,
                    target_mode,
                    via: self.skill_ref,
                });
        }
    }

    pub fn enqueue_use_skill(&mut self, who: u8, skill_official_id: u32) {
        let caller_uid = self.state.players[who as usize].active_char_uid;
        if let Some(sidx) = self.reg.find_skill(skill_official_id, 0) {
            self.batch
                .pending_events
                .push(QueuedEventV2::RequestUseSkill {
                    caller_uid,
                    skill_idx: sidx,
                    target_uid: Uid::NONE,
                    via: self.skill_ref,
                });
        }
    }

    pub fn enqueue_use_skill_by_kind(&mut self, who: u8, kind: SkillKind) {
        let p = &self.state.players[who as usize];
        let Some(act_slot) = p.active_slot() else {
            return;
        };
        let ch = &p.characters[act_slot];
        let cd = &self.reg.characters[ch.def_idx as usize];
        if let Some(&sidx) = cd
            .declared_skills
            .iter()
            .find(|&&si| self.reg.skills[si as usize].skill_kind == kind)
        {
            self.batch
                .pending_events
                .push(QueuedEventV2::RequestUseSkill {
                    caller_uid: ch.uid,
                    skill_idx: sidx,
                    target_uid: Uid::NONE,
                    via: self.skill_ref,
                });
        }
    }

    pub fn enqueue_play_card(
        &mut self,
        who: u8,
        card_uid: Uid,
        via_select: bool,
        target_mode: PlayTargetMode,
    ) {
        self.batch
            .pending_events
            .push(QueuedEventV2::RequestPlayCard {
                who,
                card_uid,
                via_select,
                target_mode,
                via: self.skill_ref,
            });
    }

    pub fn enqueue_reroll(&mut self, who: u8, times: u8) {
        self.batch
            .pending_events
            .push(QueuedEventV2::RequestReroll {
                who,
                times,
                via: self.skill_ref,
            });
    }

    pub fn enqueue_switch_hands(&mut self, who: u8) {
        self.batch
            .pending_events
            .push(QueuedEventV2::RequestSwitchHands {
                who,
                via: self.skill_ref,
            });
    }

    pub fn enqueue_trigger_end_phase_skill(&mut self, target_uid: Uid) {
        self.batch
            .pending_events
            .push(QueuedEventV2::RequestTriggerEndPhaseSkill {
                target_uid,
                via: self.skill_ref,
            });
    }

    pub fn enqueue_adventure(&mut self, who: u8) {
        self.batch.pending_events.push(QueuedEventV2::Adventure {
            who,
            via: self.skill_ref,
        });
    }

    pub fn finish_adventure(&mut self, who: u8) {
        let mut spot_uid = Uid::NONE;
        for sp in self.state.players[who as usize].supports.iter() {
            if (self.reg.entities[sp.def_idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0 {
                spot_uid = sp.uid;
                break;
            }
        }
        if spot_uid.is_some() {
            self.dispose(spot_uid, DisposeReason::Generic, true);
            let done_def = self.reg.common_defs.adventure_completed;
            self.insert_entity_on_stage(done_def, who, Uid::NONE, &[], false);
        }
    }

    pub fn current_event_as_custom_arg(&self) -> CustomArgV2 {
        match &self.event {
            CurrentEvent::Queued(QueuedEventV2::DamageOrHeal {
                is_heal: false,
                damage_set,
                cause_defeated,
                ..
            }) => CustomArgV2::DamageSet(*damage_set, *cause_defeated),
            CurrentEvent::Queued(QueuedEventV2::Dispose { entity_uid, .. })
            | CurrentEvent::Queued(QueuedEventV2::Enter { entity_uid, .. })
            | CurrentEvent::Queued(QueuedEventV2::EntrySettled { entity_uid, .. }) => {
                CustomArgV2::Uid(*entity_uid)
            }
            _ => CustomArgV2::None,
        }
    }

    pub fn emit_custom_event(&mut self, custom_event_id: u8, entity_uid: Uid, arg: CustomArgV2) {
        let area = if entity_uid.is_some() {
            find_entity_info(self.reg, self.state, entity_uid)
                .map_or(EntityArea::default(), |i| i.area)
        } else {
            self.skill_ref.caller_area
        };
        self.batch.pending_events.push(QueuedEventV2::Custom {
            custom_event_id,
            who: self.self_who,
            entity_uid,
            entity_area: area,
            arg,
            via: self.skill_ref,
        });
    }

    pub fn handle_custom_event_inline(
        &mut self,
        custom_event_id: u8,
        entity_uid: Uid,
        arg: CustomArgV2,
    ) {
        let area = if entity_uid.is_some() {
            find_entity_info(self.reg, self.state, entity_uid)
                .map_or(EntityArea::default(), |i| i.area)
        } else {
            self.skill_ref.caller_area
        };
        let mut inline_arg = InlineEventArg::CustomInline {
            custom_event_id,
            who: self.self_who,
            entity_uid,
            entity_area: area,
            arg,
        };
        self.dispatch_inline_event(TriggerOn::OnCustomEventInline, &mut inline_arg);
    }

    // Read-only context queries (`:countOfSkill`, `:hasPhaseDamage`, `:hasPhaseReaction`, etc.)
    pub fn self_char_official_id(&self) -> u32 {
        if let Some((who, slot)) = self.find_char_pos(self.self_uid) {
            let didx = self.state.players[who as usize].characters[slot].def_idx;
            return self.reg.characters[didx as usize].official_id;
        }
        if let Some(info) = find_entity_info(self.reg, self.state, self.self_uid)
            && info.area.host_uid.is_some()
            && let Some((who, slot)) = self.find_char_pos(info.area.host_uid)
        {
            let didx = self.state.players[who as usize].characters[slot].def_idx;
            return self.reg.characters[didx as usize].official_id;
        }
        0
    }

    /// Upstream `SkillContext::countOfSkill(characterId?, skillId?)` (`skill_context.ts:459-467`).
    pub fn count_of_skill_by_def(&self, char_official_id: u32, skill_official_id: u32) -> i32 {
        let Some(char_def) = self.reg.find_char(char_official_id) else {
            return 0;
        };
        let mut cnt = 0i32;
        for entry in self.state.players[self.self_who as usize]
            .round_skill_log
            .iter()
        {
            if entry.char_def_idx == char_def
                && entry.skill_idx != INVALID_SKILL
                && (skill_official_id == 0
                    || self.reg.skills[entry.skill_idx as usize].official_id == skill_official_id)
            {
                cnt += 1;
            }
        }
        cnt
    }

    pub fn has_phase_damage(&self, who: u8) -> bool {
        !self.state.players[who as usize].phase_damage_log.is_empty()
    }

    pub fn has_phase_reaction(&self, who: u8, reaction_filter: Option<i32>) -> bool {
        let log = &self.state.players[who as usize].phase_reaction_log;
        match reaction_filter {
            None => !log.is_empty(),
            Some(r) => log.iter().any(|rec| i32::from(rec.reaction) == r),
        }
    }

    pub fn is_in_initial_pile(&self, who: u8, card_uid: Uid) -> bool {
        let def_opt = find_entity_info(self.reg, self.state, card_uid)
            .map(|i| i.def_idx)
            .or_else(|| {
                self.state
                    .players
                    .iter()
                    .find_map(|p| p.removed_entities.iter().find(|r| r.uid == card_uid))
                    .map(|r| r.def_idx)
            });
        def_opt.is_some_and(|didx| {
            self.state.players[who as usize]
                .initial_pile_defs
                .as_slice()
                .contains(&didx)
        })
    }

    #[inline]
    pub fn check_is_charged(&self) -> bool {
        if self.is_charged_use {
            return true;
        }
        match &self.event {
            CurrentEvent::ModifyAction(a) => a.is_charged,
            CurrentEvent::Queued(QueuedEventV2::UseSkill { is_charged, .. }) => *is_charged,
            _ => false,
        }
    }

    #[inline]
    pub fn check_is_plunging(&self) -> bool {
        if self.is_plunging_use {
            return true;
        }
        match &self.event {
            CurrentEvent::ModifyAction(a) => a.is_plunging,
            CurrentEvent::Queued(QueuedEventV2::UseSkill { is_plunging, .. }) => *is_plunging,
            _ => false,
        }
    }

    /// Exact upstream `SkillContext::isUsedPlungingSkill` (`skill_context.ts:515-518`):
    /// checks LIVE `player.plunging === PlungingKind::Consumed` (so switches during `onUseSkill`
    /// that reset `plunging` to `Eligible` defer plunging detection!).
    #[inline]
    pub fn check_is_used_plunging(&self) -> bool {
        if let CurrentEvent::Queued(QueuedEventV2::UseSkill { who, via, .. }) = &self.event {
            return super::resolver::is_charged_plunging(
                self.reg,
                self.state,
                *who,
                via.skill_idx,
                PlungingKind::Consumed,
            )
            .1;
        }
        self.check_is_plunging()
    }

    pub fn is_self_dispose_caused_by_defeated(&self) -> bool {
        if let CurrentEvent::Queued(QueuedEventV2::Dispose { entity_area, .. }) = self.event {
            let host = entity_area.host_uid;
            if host.is_some() {
                return self.state.players[entity_area.who as usize]
                    .phase_damage_log
                    .iter()
                    .any(|r| r.target_uid == host && (r.flags & 1) != 0);
            }
        }
        false
    }

    pub fn remaining_support_count(&self, who: u8) -> i32 {
        (MAX_SUPPORTS - self.state.players[who as usize].supports.len()) as i32
    }
}

fn insert_into_fixed<T: Copy + Default, const N: usize>(
    v: &mut FixedVec<T, N>,
    idx: usize,
    val: T,
) {
    if v.len() >= N {
        return;
    }
    let pos = idx.min(v.len());
    v.push(val);
    let s = v.as_mut_slice();
    s[pos..].rotate_right(1);
}

/// Exact upstream `allSkills(state, triggerOn)` (`packages/core/src/utils.ts:240-433`):
/// 1. Active global extensions first (when currentTurn has an active character).
/// 2. Defeated characters (both players `[cur, cur^1]`, rotated from active).
/// 3. For each player `[cur, cur^1]`: living active char -> `combatStatuses` ->
///    living standby chars -> `summons` -> `supports` -> `hands` (+attachments) ->
///    `pile` in reverse order (+attachments).
///
/// Gated per player by `listen_mask` for O(1) skip when no entity listens to `trigger`.
pub fn collect_all_skills_v2(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    trigger: TriggerOn,
) -> FixedVec<TriggerEntry, 64> {
    ensure_listen_masks(reg, state);
    let mut out = FixedVec::<TriggerEntry, 64>::new();
    let bit = trigger.bit();
    let cur = state.current_turn;

    // 1. Active global extensions FIRST (`utils.ts:411-424`)
    let ext_mask = state.extensions.active_mask;
    if ext_mask != 0 && state.players[cur as usize].active_char_uid.is_some() {
        for (ei, ext) in reg.extensions.iter().enumerate() {
            if (ext_mask & (1 << ei)) != 0 && (ext.listen_mask & bit) != 0 {
                for &si in ext.skills {
                    if reg.skills[si as usize].trigger_on == trigger {
                        out.push(TriggerEntry {
                            caller_uid: Uid::NONE,
                            skill_idx: si,
                        });
                    }
                }
            }
        }
    }

    let push_char_skills = |out: &mut FixedVec<TriggerEntry, 64>, ch: &CharInst| {
        let cd = &reg.characters[ch.def_idx as usize];
        if (cd.listen_mask & bit) != 0 {
            for &si in cd.all_skills {
                if reg.skills[si as usize].trigger_on == trigger {
                    out.push(TriggerEntry {
                        caller_uid: ch.uid,
                        skill_idx: si,
                    });
                }
            }
        }
        for ce in ch.entities.iter() {
            let ed = &reg.entities[ce.def_idx as usize];
            if (ed.listen_mask & bit) != 0 {
                for &si in ed.skills {
                    if reg.skills[si as usize].trigger_on == trigger {
                        out.push(TriggerEntry {
                            caller_uid: ce.uid,
                            skill_idx: si,
                        });
                    }
                }
            }
        }
    };

    let rotated_slots = |p: &PlayerStateV2| -> [usize; MAX_CHARS] {
        let act = p.active_slot().unwrap_or(0);
        [act, (act + 1) % MAX_CHARS, (act + 2) % MAX_CHARS]
    };

    // 2. Defeated characters (both players `[cur, cur^1]`, rotated from active)
    for who in [cur, cur ^ 1] {
        let p = &state.players[who as usize];
        if (p.listen_mask & bit) == 0 {
            continue;
        }
        for s in rotated_slots(p) {
            let ch = &p.characters[s];
            if !ch.alive {
                push_char_skills(&mut out, ch);
            }
        }
    }

    // 3. Per-player live zones in exact `getAllEntities` order
    for who in [cur, cur ^ 1] {
        let p = &state.players[who as usize];
        if (p.listen_mask & bit) == 0 {
            continue;
        }
        let slots = rotated_slots(p);
        // Active living character
        if p.characters[slots[0]].alive {
            push_char_skills(&mut out, &p.characters[slots[0]]);
        }
        // Combat statuses (between active and standby!)
        for cs in p.combat_statuses.iter() {
            let ed = &reg.entities[cs.def_idx as usize];
            if (ed.listen_mask & bit) != 0 {
                for &si in ed.skills {
                    if reg.skills[si as usize].trigger_on == trigger {
                        out.push(TriggerEntry {
                            caller_uid: cs.uid,
                            skill_idx: si,
                        });
                    }
                }
            }
        }
        // Standby living characters
        for &s in &slots[1..] {
            if p.characters[s].alive {
                push_char_skills(&mut out, &p.characters[s]);
            }
        }
        // Summons
        for sm in p.summons.iter() {
            let ed = &reg.entities[sm.def_idx as usize];
            if (ed.listen_mask & bit) != 0 {
                for &si in ed.skills {
                    if reg.skills[si as usize].trigger_on == trigger {
                        out.push(TriggerEntry {
                            caller_uid: sm.uid,
                            skill_idx: si,
                        });
                    }
                }
            }
        }
        // Supports
        for sp in p.supports.iter() {
            let ed = &reg.entities[sp.def_idx as usize];
            if (ed.listen_mask & bit) != 0 {
                for &si in ed.skills {
                    if reg.skills[si as usize].trigger_on == trigger {
                        out.push(TriggerEntry {
                            caller_uid: sp.uid,
                            skill_idx: si,
                        });
                    }
                }
            }
        }
        // Hands + Pile + Attachments: O(1) skip when player has no hand/pile/attachment listeners!
        if (p.hand_pile_listen_mask & bit) != 0 {
            let has_atts = !p.attachments.is_empty();
            // Hands + each card's attachments
            for c in p.hands.iter() {
                let ed = &reg.entities[c.def_idx as usize];
                if (ed.hand_listen_mask & bit) != 0 {
                    for &si in ed.skills {
                        let sk = &reg.skills[si as usize];
                        if sk.trigger_on == trigger && (sk.flags & skill_flag::ENABLE_HAND) != 0 {
                            out.push(TriggerEntry {
                                caller_uid: c.uid,
                                skill_idx: si,
                            });
                        }
                    }
                }
                if has_atts {
                    for a in p.attachments.iter() {
                        if a.host_uid == c.uid {
                            let aed = &reg.entities[a.def_idx as usize];
                            if (aed.listen_mask & bit) != 0 {
                                for &si in aed.skills {
                                    if reg.skills[si as usize].trigger_on == trigger {
                                        out.push(TriggerEntry {
                                            caller_uid: a.uid,
                                            skill_idx: si,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Pile in REVERSE order (`pile.toReversed()`) + each card's attachments
            for c in p.pile.as_slice().iter().rev() {
                let ed = &reg.entities[c.def_idx as usize];
                if (ed.pile_listen_mask & bit) != 0 {
                    for &si in ed.skills {
                        let sk = &reg.skills[si as usize];
                        if sk.trigger_on == trigger && (sk.flags & skill_flag::ENABLE_PILE) != 0 {
                            out.push(TriggerEntry {
                                caller_uid: c.uid,
                                skill_idx: si,
                            });
                        }
                    }
                }
                if has_atts {
                    for a in p.attachments.iter() {
                        if a.host_uid == c.uid {
                            let aed = &reg.entities[a.def_idx as usize];
                            if (aed.listen_mask & bit) != 0 {
                                for &si in aed.skills {
                                    if reg.skills[si as usize].trigger_on == trigger {
                                        out.push(TriggerEntry {
                                            caller_uid: a.uid,
                                            skill_idx: si,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod parity_twin_tests {
    use super::*;
    use crate::v2::generated::registry::REGISTRY_V2;

    fn char_area(who: u8) -> EntityArea {
        EntityArea {
            who,
            kind: AreaKind::Characters,
            host_uid: Uid::NONE,
        }
    }

    fn skill_with(
        reg: &RegistryV2,
        detailed_event: DetailedEvent,
        listen_to: ListenTo,
    ) -> SkillDefV2 {
        let mut sk = reg.skills[0];
        sk.detailed_event = detailed_event;
        sk.listen_to = listen_to;
        sk
    }

    #[test]
    fn skill_damage_requires_character_owner_and_no_reaction_hit() {
        let reg = &REGISTRY_V2;
        let state = GameStateV2::default();
        let sk = skill_with(reg, DetailedEvent::SkillDamage, ListenTo::Myself);
        let src_char = SkillRef {
            caller_uid: Uid(10),
            caller_area: char_area(0),
            owner_kind: EntityKind::Character,
            skill_kind: SkillKind::Elemental,
            ..SkillRef::default()
        };
        let mut ds_clean = DamageSetV2::default();
        ds_clean.push_hit(
            Uid(20),
            1,
            0,
            RecordedDamageV2 {
                via: src_char,
                value: 2,
                reaction: 0,
                from_reaction: 0,
                dmg_type: DamageKind::Pyro,
            },
        );
        let ev_clean = QueuedEventV2::DamageOrHeal {
            is_heal: false,
            target_uid: Uid(20),
            target_area: char_area(1),
            heal_value: 0,
            heal_kind: HealKind::Normal,
            heal_via: SkillRef::default(),
            damage_set: ds_clean,
            cause_defeated: false,
        };
        assert!(eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Queued(&ev_clean),
        ));

        // Reaction-originated hit must NOT match DetailedEvent::SkillDamage (fixes 2104/2701/1606/Nefer).
        let mut ds_rx = ds_clean;
        ds_rx.push_hit(
            Uid(20),
            1,
            0,
            RecordedDamageV2 {
                via: src_char,
                value: 1,
                reaction: 0,
                from_reaction: ReactionKind::SwirlPyro as u16,
                dmg_type: DamageKind::Pyro,
            },
        );
        let ev_rx = QueuedEventV2::DamageOrHeal {
            is_heal: false,
            target_uid: Uid(20),
            target_area: char_area(1),
            heal_value: 0,
            heal_kind: HealKind::Normal,
            heal_via: SkillRef::default(),
            damage_set: ds_rx,
            cause_defeated: false,
        };
        assert!(!eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Queued(&ev_rx),
        ));

        // Non-character owner (e.g. summon) must NOT match DetailedEvent::SkillDamage.
        let mut ds_summon = DamageSetV2::default();
        ds_summon.push_hit(
            Uid(20),
            1,
            0,
            RecordedDamageV2 {
                via: SkillRef {
                    owner_kind: EntityKind::Summon,
                    ..src_char
                },
                value: 2,
                reaction: 0,
                from_reaction: 0,
                dmg_type: DamageKind::Pyro,
            },
        );
        let ev_summon = QueuedEventV2::DamageOrHeal {
            is_heal: false,
            target_uid: Uid(20),
            target_area: char_area(1),
            heal_value: 0,
            heal_kind: HealKind::Normal,
            heal_via: SkillRef::default(),
            damage_set: ds_summon,
            cause_defeated: false,
        };
        assert!(!eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Queued(&ev_summon),
        ));
    }

    #[test]
    fn cancel_consume_nightsoul_skips_when_already_cancelled() {
        let reg = &REGISTRY_V2;
        let state = GameStateV2::default();
        let sk = skill_with(reg, DetailedEvent::CancelConsumeNightsoul, ListenTo::Myself);
        let var_id = reg
            .var_names
            .iter()
            .position(|&n| n == "nightsoul")
            .expect("nightsoul var") as u8;
        let ev_active = InlineEventArg::ModifyChangeVariable {
            entity_uid: Uid(10),
            entity_area: char_area(0),
            var_id,
            old_value: 2,
            new_value: 1,
            diff_value: -1,
            via: SkillRef::default(),
            cancelled: false,
        };
        let ev_cancelled = InlineEventArg::ModifyChangeVariable {
            entity_uid: Uid(10),
            entity_area: char_area(0),
            var_id,
            old_value: 2,
            new_value: 1,
            diff_value: -1,
            via: SkillRef::default(),
            cancelled: true,
        };
        assert!(eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Inline(&ev_active),
        ));
        assert!(!eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Inline(&ev_cancelled),
        ));
    }

    #[test]
    fn select_option_matches_via_caller_not_who() {
        let reg = &REGISTRY_V2;
        let state = GameStateV2::default();
        let sk = skill_with(reg, DetailedEvent::SelectOption, ListenTo::Myself);
        let ev = QueuedEventV2::SelectOptionDone {
            who: 0,
            chosen_idx: 0,
            via: SkillRef {
                caller_uid: Uid(99),
                caller_area: char_area(1),
                ..SkillRef::default()
            },
        };
        assert!(!eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(10),
            char_area(0),
            CurrentEventRo::Queued(&ev),
        ));
        assert!(eval_detailed_event(
            reg,
            &state,
            &sk,
            Uid(99),
            char_area(1),
            CurrentEventRo::Queued(&ev),
        ));
    }
}
