// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Stackless DFS skill & event resolver (`ContStack`) for the v2 GTS-compiled micro-kernel.
// Exact 1:1 port of upstream `packages/core/src/engine/skill_resolver.ts` with ZERO async/await,
// ZERO thread_local, and ZERO heap allocations in the hot loop.

use crate::fixed_vec::FixedVec;

use super::context::{CurrentEvent, CurrentEventRo, EngineCtx, FilterCtx, collect_all_skills_v2};
use super::defs::{FoodMode, RegistryV2};
use super::events::{
    ContFrame, EventBatchV2, PlayTargetMode, QueuedEventV2, SkillRef, TriggerEntry,
};
use super::generated::hooks::FastOpNums;
use super::generated::meta::VAR_EXP;
use super::generated::queries::run_compiled_query;
use super::primitives::{
    effective_card_cost, get_var_raw, remove_entity_to_graveyard, strip_card_attachments,
    write_var_raw,
};
use super::query_rt::find_entity_info;
use super::state::{
    CardInst, CharInst, DicePoolV2, GameStateV2, MAX_CHARS, MAX_HANDS, MAX_PILE, MAX_SUPPORTS,
    RoundSkillEntry, WaitingV2,
};
use super::types::{
    AreaKind, DefIdx, DiceKind, EntityArea, EntityKind, INVALID_DEF, INVALID_SKILL, PlungingKind,
    SkillIdx, SkillKind, TriggerOn, Uid, tag_bit,
};

pub const MAX_CONT_FRAMES: usize = 32;
pub const MAX_EVENT_ARENA: usize = 96;
pub const MAX_TRIGGER_ARENA: usize = 256;
pub const MAX_DEFERRED_STEPS: usize = 16;

const DUMMY_FRAME: ContFrame = ContFrame::EndPhase { step: 0 };
const DUMMY_DEFERRED: DeferredEntry = DeferredEntry {
    at_depth: 0,
    step: DeferredStep::FinishReplacedAction,
};

/// Active mid-resolution RPC request awaiting a player response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingRequestCtx {
    Reroll {
        who: u8,
        remaining: u8,
    },
    SwitchHands {
        who: u8,
    },
    SelectCard {
        who: u8,
        count: u8,
        candidates: [DefIdx; 5],
        kind: u8,
        target_mode: PlayTargetMode,
        via: SkillRef,
    },
    SelectOption {
        who: u8,
        via: SkillRef,
    },
}

/// Deferred continuation action executed once the frame stack unwinds back to `at_depth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredStep {
    RestoreDefeatedSwitching {
        saved_flags: u8,
    },
    SwitchActiveImmediate {
        who: u8,
        slot: u8,
        fast: Option<bool>,
    },
    EmitSingleEvent(QueuedEventV2),
    AfterRequestBeforeUseSkill {
        who: u8,
        skill_ref: SkillRef,
        target_uid: Uid,
        is_charged: bool,
        is_plunging: bool,
    },
    AfterRequestBeforePlayCard {
        who: u8,
        card_uid: Uid,
        card_def: DefIdx,
        play_skill: SkillIdx,
        targets: [Uid; 2],
        target_len: u8,
        will_be_effectless: bool,
        snapshot_dice_cost: u8,
    },
    AfterActionBeforeUseSkill {
        who: u8,
        skill_ref: SkillRef,
        targets: [Uid; 2],
        target_len: u8,
        is_charged: bool,
        is_plunging: bool,
    },
    AfterActionBeforePlayCard {
        who: u8,
        card_uid: Uid,
        card_def: DefIdx,
        play_skill: SkillIdx,
        targets: [Uid; 2],
        target_len: u8,
        will_be_effectless: bool,
        snapshot_dice_cost: u8,
    },
    FinishActionTurn {
        fast: bool,
    },
    FinishReplacedAction,
    AfterRoundBegin,
    EnterActionTurn,
    AfterBeforeAction {
        who: u8,
    },
    AfterInitActivesSwitch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeferredEntry {
    pub at_depth: u8,
    pub step: DeferredStep,
}

/// Zero-allocation `Copy` continuation stack and event/trigger arenas for DFS resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContStack {
    frames: [ContFrame; MAX_CONT_FRAMES],
    frames_len: u8,
    events: [QueuedEventV2; MAX_EVENT_ARENA],
    events_len: u8,
    triggers: [TriggerEntry; MAX_TRIGGER_ARENA],
    triggers_len: u16,
    deferred: [DeferredEntry; MAX_DEFERRED_STEPS],
    deferred_len: u8,
    pub pending_request: Option<PendingRequestCtx>,
}

impl Default for ContStack {
    fn default() -> Self {
        Self::new()
    }
}

impl ContStack {
    #[inline]
    pub fn new() -> Self {
        Self {
            frames: [DUMMY_FRAME; MAX_CONT_FRAMES],
            frames_len: 0,
            events: [QueuedEventV2::default(); MAX_EVENT_ARENA],
            events_len: 0,
            triggers: [TriggerEntry::default(); MAX_TRIGGER_ARENA],
            triggers_len: 0,
            deferred: [DUMMY_DEFERRED; MAX_DEFERRED_STEPS],
            deferred_len: 0,
            pending_request: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.frames_len = 0;
        self.events_len = 0;
        self.triggers_len = 0;
        self.deferred_len = 0;
        self.pending_request = None;
    }

    #[inline]
    pub const fn frames_len(&self) -> usize {
        self.frames_len as usize
    }

    #[inline]
    pub const fn pending_request_tag(&self) -> u8 {
        match self.pending_request {
            None => 0,
            Some(PendingRequestCtx::SwitchHands { .. }) => 1,
            Some(PendingRequestCtx::Reroll { .. }) => 2,
            Some(PendingRequestCtx::SelectCard { .. }) => 3,
            Some(PendingRequestCtx::SelectOption { .. }) => 4,
        }
    }

    /// Copy ONLY the active prefixes of `ContStack` into `dst` (0 B of arena arrays copied when
    /// paused at `WaitingV2::Action`, avoiding 22 KiB of dead memcpy per search branch!).
    #[inline]
    pub fn copy_active_into(&self, dst: &mut Self) {
        dst.frames_len = self.frames_len;
        if self.frames_len > 0 {
            let n = self.frames_len as usize;
            dst.frames[..n].copy_from_slice(&self.frames[..n]);
        }
        dst.events_len = self.events_len;
        if self.events_len > 0 {
            let n = self.events_len as usize;
            dst.events[..n].copy_from_slice(&self.events[..n]);
        }
        dst.triggers_len = self.triggers_len;
        if self.triggers_len > 0 {
            let n = self.triggers_len as usize;
            dst.triggers[..n].copy_from_slice(&self.triggers[..n]);
        }
        dst.deferred_len = self.deferred_len;
        if self.deferred_len > 0 {
            let n = self.deferred_len as usize;
            dst.deferred[..n].copy_from_slice(&self.deferred[..n]);
        }
        dst.pending_request = self.pending_request;
    }

    #[inline(always)]
    pub const fn frame_depth(&self) -> u8 {
        self.frames_len
    }

    #[inline(always)]
    pub fn active_frames(&self) -> &[ContFrame] {
        &self.frames[..self.frames_len as usize]
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.frames_len == 0 && self.deferred_len == 0
    }

    #[inline]
    pub fn push_frame(&mut self, frame: ContFrame) -> bool {
        let idx = self.frames_len as usize;
        if idx >= MAX_CONT_FRAMES {
            return false;
        }
        self.frames[idx] = frame;
        self.frames_len += 1;
        true
    }

    #[inline]
    pub fn pop_frame(&mut self) -> Option<ContFrame> {
        if self.frames_len == 0 {
            return None;
        }
        self.frames_len -= 1;
        Some(self.frames[self.frames_len as usize])
    }

    #[inline]
    pub fn top_frame(&self) -> Option<&ContFrame> {
        if self.frames_len == 0 {
            None
        } else {
            Some(&self.frames[(self.frames_len - 1) as usize])
        }
    }

    #[inline]
    pub fn top_frame_mut(&mut self) -> Option<&mut ContFrame> {
        if self.frames_len == 0 {
            None
        } else {
            Some(&mut self.frames[(self.frames_len - 1) as usize])
        }
    }

    #[inline]
    pub fn push_deferred(&mut self, step: DeferredStep) -> bool {
        let idx = self.deferred_len as usize;
        if idx >= MAX_DEFERRED_STEPS {
            return false;
        }
        self.deferred[idx] = DeferredEntry {
            at_depth: self.frames_len,
            step,
        };
        self.deferred_len += 1;
        true
    }

    #[inline]
    pub fn pop_deferred_ready(&mut self) -> Option<DeferredStep> {
        if self.deferred_len == 0 {
            return None;
        }
        let top = self.deferred[(self.deferred_len - 1) as usize];
        if top.at_depth == self.frames_len {
            self.deferred_len -= 1;
            Some(top.step)
        } else {
            None
        }
    }

    /// Push a batch of events onto the event arena and push a `ResolveEvents` frame.
    pub fn push_events_slice(&mut self, slice: &[QueuedEventV2]) {
        if slice.is_empty() {
            return;
        }
        if (self.frames_len as usize) >= MAX_CONT_FRAMES {
            debug_assert!(false, "ContStack frame arena overflow in push_events_slice");
            return;
        }
        let start = self.events_len;
        let mut cur = start as usize;
        for &ev in slice {
            if cur >= MAX_EVENT_ARENA {
                debug_assert!(false, "ContStack event arena overflow");
                break;
            }
            self.events[cur] = ev;
            cur += 1;
        }
        let end = cur as u8;
        if end > start
            && self.push_frame(ContFrame::ResolveEvents {
                ev_start: start,
                ev_cur: start,
                ev_end: end,
            })
        {
            self.events_len = end;
        }
    }

    #[inline]
    pub fn push_single_event(&mut self, ev: QueuedEventV2) {
        self.push_events_slice(&[ev]);
    }

    /// Push triggered skills onto the trigger arena and push an `IterTriggers` frame.
    pub fn push_triggers(
        &mut self,
        event: QueuedEventV2,
        entries: &[TriggerEntry],
        post_clear_plunging_who: u8,
    ) {
        if (self.frames_len as usize) >= MAX_CONT_FRAMES {
            debug_assert!(false, "ContStack frame arena overflow in push_triggers");
            return;
        }
        let start = self.triggers_len;
        let mut cur = start as usize;
        for &tr in entries {
            if cur >= MAX_TRIGGER_ARENA {
                debug_assert!(false, "ContStack trigger arena overflow");
                break;
            }
            self.triggers[cur] = tr;
            cur += 1;
        }
        let end = cur as u16;
        if self.push_frame(ContFrame::IterTriggers {
            event,
            trig_start: start,
            trig_cur: start,
            trig_end: end,
            post_clear_plunging_who,
        }) {
            self.triggers_len = end;
        }
    }
}

/// Step outcome returned by `step_resolver_frame` to the outer `GameV2::drive` loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolverStep {
    /// Resolver made internal progress; keep driving.
    Continue,
    /// Waiting for external player RPC input (or game over).
    Paused,
    /// A game-level deferred step is ready to execute at the current stack depth.
    Deferred(DeferredStep),
    /// The top frame belongs to `GameV2` phase orchestration (`InitHands`, `InitActives`, `RollPhase`, `AfterAction`, `EndPhase`, or empty).
    YieldToGame,
}

/// Exact upstream `isSkillDisabled(character)` (`packages/core/src/utils.ts:569`).
#[inline]
pub fn is_skill_disabled(reg: &RegistryV2, ch: &CharInst) -> bool {
    ch.entities
        .iter()
        .any(|e| (reg.entities[e.def_idx as usize].tags & tag_bit::DISABLE_SKILL) != 0)
}

/// Exact upstream `isChargedPlunging(skill, player, plungingStatus)` (`utils.ts:692-713`).
pub fn is_charged_plunging(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    skill_idx: SkillIdx,
    expected_plunging: PlungingKind,
) -> (bool, bool) {
    let sk = &reg.skills[skill_idx as usize];
    let Some(ic) = sk.init_cfg else {
        return (false, false);
    };
    let mut charged = ic.always_charged;
    let mut plunging = ic.always_plunging;
    if sk.skill_kind != SkillKind::Normal {
        return (charged, plunging);
    }
    let p = &state.players[who as usize];
    let as_plunging = p.active_slot().is_some_and(|slot| {
        p.characters[slot]
            .entities
            .iter()
            .any(|e| (reg.entities[e.def_idx as usize].tags & tag_bit::NORMAL_AS_PLUNGING) != 0)
    });
    charged |= p.can_charged;
    plunging |= p.plunging == expected_plunging || as_plunging;
    (charged, plunging)
}

/// Exact upstream `initiativeSkillsOfPlayer(player, includesHidden)` (`utils.ts:360-395`).
/// Returns `(caller_uid, caller_def_idx, skill_idx, is_technique)` with equipped Techniques FIRST,
/// followed by innate character skills.
pub fn initiative_skills_of_player(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    include_hidden: bool,
) -> FixedVec<(Uid, DefIdx, SkillIdx, bool), 16> {
    let mut out = FixedVec::<(Uid, DefIdx, SkillIdx, bool), 16>::new();
    let p = &state.players[who as usize];
    let Some(act_slot) = p.active_slot() else {
        return out;
    };
    let active_ch = &p.characters[act_slot];

    // 1. Equipped Technique / entity initiative skills come BEFORE innate skills.
    for ce in active_ch.entities.iter() {
        let ed = &reg.entities[ce.def_idx as usize];
        for &si in ed.skills {
            let sk = &reg.skills[si as usize];
            if sk.trigger_on == TriggerOn::Initiative
                && sk.skill_kind != SkillKind::PlayCard
                && (include_hidden || !sk.init_cfg.is_some_and(|c| c.hidden))
            {
                out.push((ce.uid, ce.def_idx, si, true));
            }
        }
    }

    // 2. Active character's innate initiative skills.
    let cd = &reg.characters[active_ch.def_idx as usize];
    for &si in cd.declared_skills {
        let sk = &reg.skills[si as usize];
        if sk.trigger_on == TriggerOn::Initiative
            && (include_hidden || !sk.init_cfg.is_some_and(|c| c.hidden))
        {
            out.push((active_ch.uid, active_ch.def_idx, si, false));
        }
    }
    out
}

/// Collect living friendly characters in canonical query order (active first, then standby cyclic).
fn living_my_chars_cyclic(state: &GameStateV2, who: u8) -> FixedVec<Uid, 3> {
    let mut out = FixedVec::<Uid, 3>::new();
    let p = &state.players[who as usize];
    let act = p.active_slot().unwrap_or(0);
    for off in 0..MAX_CHARS {
        let idx = (act + off) % MAX_CHARS;
        let ch = &p.characters[idx];
        if ch.alive && ch.uid.is_some() {
            out.push(ch.uid);
        }
    }
    out
}

/// Evaluate `target_queries` (0, 1, or 2 queries) into candidate `([Uid; 2], len)` tuples.
pub fn get_skill_target_candidates(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    skill_idx: SkillIdx,
) -> FixedVec<([Uid; 2], u8), 32> {
    let mut out = FixedVec::<([Uid; 2], u8), 32>::new();
    let Some(ic) = reg.skills[skill_idx as usize].init_cfg else {
        out.push(([Uid::NONE; 2], 0));
        return out;
    };
    match ic.target_queries.len() {
        0 => {
            out.push(([Uid::NONE; 2], 0));
        }
        1 => {
            let q0 = ic.target_queries[0];
            let list = run_compiled_query(reg, state, who, q0, &[]);
            for &u in list.iter() {
                out.push(([u, Uid::NONE], 1));
            }
        }
        _ => {
            let q0 = ic.target_queries[0];
            let q1 = ic.target_queries[1];
            let list0 = run_compiled_query(reg, state, who, q0, &[]);
            for &u0 in list0.iter() {
                let p0 = i32::from(u0.0);
                let list1 = run_compiled_query(reg, state, who, q1, &[p0, p0]);
                for &u1 in list1.iter() {
                    if u1 != u0 {
                        out.push(([u0, u1], 2));
                    }
                }
            }
        }
    }
    out
}

/// Exact upstream `getPlayCardTargetCandidates(ops, who, skillInfo)` (`utils.ts:805-822`).
/// Handles support replacement when `supports.len() == MAX_SUPPORTS`, compiled `target_queries`,
/// `FoodMode::Single`, and equipment targeting (weapon / artifact / technique / talent).
pub fn get_play_card_target_candidates(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    card_def: DefIdx,
    play_skill: SkillIdx,
) -> FixedVec<([Uid; 2], u8), 32> {
    let mut out = FixedVec::<([Uid; 2], u8), 32>::new();
    let ed = &reg.entities[card_def as usize];
    let p = &state.players[who as usize];

    // Full support zone: targets are the 4 existing supports to replace.
    if ed.kind == EntityKind::Support && p.supports.len() == MAX_SUPPORTS {
        for sp in p.supports.iter() {
            out.push(([sp.uid, Uid::NONE], 1));
        }
        return out;
    }

    let Some(ic) = reg.skills[play_skill as usize].init_cfg else {
        out.push(([Uid::NONE; 2], 0));
        return out;
    };

    // FoodMode::Single (v7.3.0: `foodOmitInjuredOnly = true`, excludes satiated characters).
    // Checked BEFORE `target_queries` because legacy `injuredOnly` compiles into a target query.
    if matches!(ic.food_mode, FoodMode::Single { .. }) {
        let sat = reg.common_defs.satiated;
        for &uid in living_my_chars_cyclic(state, who).iter() {
            let is_satiated = p
                .characters
                .iter()
                .find(|c| c.uid == uid)
                .is_some_and(|ch| ch.entities.iter().any(|e| e.def_idx == sat));
            if !is_satiated {
                out.push(([uid, Uid::NONE], 1));
            }
        }
        return out;
    }

    // If the compiler emitted explicit target queries, execute them directly.
    if !ic.target_queries.is_empty() {
        return get_skill_target_candidates(reg, state, who, play_skill);
    }

    // Talent card target fallback if target_queries was empty.
    if !ic.talent_active_chars.is_empty() {
        let check_not_disabled = ed.kind == EntityKind::Equipment && !ic.should_fast;
        for &uid in living_my_chars_cyclic(state, who).iter() {
            if let Some(ch) = p.characters.iter().find(|c| c.uid == uid)
                && ic.talent_active_chars.contains(&ch.def_idx)
                && (!check_not_disabled || !is_skill_disabled(reg, ch))
            {
                out.push(([uid, Uid::NONE], 1));
            }
        }
        return out;
    }

    // Equipment default target fallback (weapon / artifact / technique).
    if ed.kind == EntityKind::Equipment {
        let req_weapon = ed.tags & tag_bit::WEAPON_MASK;
        for &uid in living_my_chars_cyclic(state, who).iter() {
            if let Some(ch) = p.characters.iter().find(|c| c.uid == uid) {
                let ctags = reg.characters[ch.def_idx as usize].tags;
                if req_weapon == 0 || (ctags & req_weapon) != 0 {
                    out.push(([uid, Uid::NONE], 1));
                }
            }
        }
        return out;
    }

    out.push(([Uid::NONE; 2], 0));
    out
}

/// Map a queued event to its corresponding `TriggerOn` (returns `None` for async requests).
#[inline]
pub const fn event_trigger_on(ev: &QueuedEventV2) -> Option<TriggerOn> {
    match *ev {
        QueuedEventV2::SimplePhase { trigger, .. } => Some(trigger),
        QueuedEventV2::Action { .. } => Some(TriggerOn::OnAction),
        QueuedEventV2::UseSkill { trigger, .. } => Some(trigger),
        QueuedEventV2::PlayCard { trigger, .. } => Some(trigger),
        QueuedEventV2::SwitchActive { .. } => Some(TriggerOn::OnSwitchActive),
        QueuedEventV2::Reaction { .. } => Some(TriggerOn::OnReaction),
        QueuedEventV2::GenerateDice { .. } => Some(TriggerOn::OnGenerateDice),
        QueuedEventV2::ChangeVariable { .. } => Some(TriggerOn::OnChangeVariable),
        QueuedEventV2::DamageOrHeal { .. } => Some(TriggerOn::OnDamageOrHeal),
        QueuedEventV2::Enter { .. } => Some(TriggerOn::OnEnter),
        QueuedEventV2::Dispose { .. } => Some(TriggerOn::OnDispose),
        QueuedEventV2::EntrySettled { .. } => Some(TriggerOn::OnEntrySettled),
        QueuedEventV2::SelectCardDone { .. } => Some(TriggerOn::OnSelectCard),
        QueuedEventV2::SelectOptionDone { .. } => Some(TriggerOn::OnSelectOption),
        QueuedEventV2::Adventure { .. } => Some(TriggerOn::OnAdventure),
        QueuedEventV2::Custom { .. } => Some(TriggerOn::OnCustomEvent),
        QueuedEventV2::RequestSelectCard { .. }
        | QueuedEventV2::RequestSelectOption { .. }
        | QueuedEventV2::RequestSwitchHands { .. }
        | QueuedEventV2::RequestReroll { .. }
        | QueuedEventV2::RequestTriggerEndPhaseSkill { .. }
        | QueuedEventV2::RequestUseSkill { .. }
        | QueuedEventV2::RequestPlayCard { .. } => None,
    }
}

/// Exact upstream `collectTriggeredSkills(event)` (`skill_resolver.ts:255-271`):
/// For `Dispose`, prepends the disposed entity's own `OnDispose` skills BEFORE `collect_all_skills_v2`.
pub fn collect_triggered_skills(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    event: &QueuedEventV2,
    trigger: TriggerOn,
) -> FixedVec<TriggerEntry, 64> {
    let mut out = FixedVec::<TriggerEntry, 64>::new();
    if let QueuedEventV2::Dispose {
        entity_uid,
        entity_def,
        ..
    } = *event
        && entity_def != INVALID_DEF
    {
        let ed = &reg.entities[entity_def as usize];
        for &si in ed.skills {
            if reg.skills[si as usize].trigger_on == trigger {
                out.push(TriggerEntry {
                    caller_uid: entity_uid,
                    skill_idx: si,
                });
            }
        }
    }
    let others = collect_all_skills_v2(reg, state, trigger);
    for &tr in others.iter() {
        out.push(tr);
    }
    out
}

/// Build a `SkillRef` for a listener `TriggerEntry` against the current state.
pub fn build_listener_skill_ref(
    reg: &RegistryV2,
    state: &GameStateV2,
    entry: TriggerEntry,
    event_opt: Option<&QueuedEventV2>,
) -> SkillRef {
    let sk = &reg.skills[entry.skill_idx as usize];
    if entry.caller_uid.is_none() {
        // Global extension skill
        return SkillRef {
            caller_uid: Uid::NONE,
            caller_area: EntityArea {
                who: state.current_turn,
                kind: AreaKind::Extensions,
                host_uid: Uid::NONE,
            },
            caller_def_idx: INVALID_DEF,
            skill_idx: entry.skill_idx,
            owner_kind: sk.owner_kind,
            skill_kind: sk.skill_kind,
            ..SkillRef::default()
        };
    }
    if let Some(info) = find_entity_info(reg, state, entry.caller_uid) {
        // For self-dispose on a removed entity, preserve the pre-dispose area from the Dispose event.
        let area = if info.area.kind == AreaKind::RemovedEntities
            && let Some(QueuedEventV2::Dispose {
                entity_uid,
                entity_area,
                ..
            }) = event_opt
            && *entity_uid == entry.caller_uid
        {
            *entity_area
        } else {
            info.area
        };
        return SkillRef {
            caller_uid: entry.caller_uid,
            caller_area: area,
            caller_def_idx: info.def_idx,
            skill_idx: entry.skill_idx,
            owner_kind: sk.owner_kind,
            skill_kind: sk.skill_kind,
            ..SkillRef::default()
        };
    }
    // Fallback if caller was removed and evicted from graveyard
    if let Some(QueuedEventV2::Dispose {
        entity_uid,
        entity_area,
        entity_def,
        ..
    }) = event_opt
        && *entity_uid == entry.caller_uid
    {
        return SkillRef {
            caller_uid: entry.caller_uid,
            caller_area: *entity_area,
            caller_def_idx: *entity_def,
            skill_idx: entry.skill_idx,
            owner_kind: sk.owner_kind,
            skill_kind: sk.skill_kind,
            ..SkillRef::default()
        };
    }
    SkillRef {
        caller_uid: entry.caller_uid,
        caller_area: EntityArea::NONE,
        caller_def_idx: INVALID_DEF,
        skill_idx: entry.skill_idx,
        owner_kind: sk.owner_kind,
        skill_kind: sk.skill_kind,
        ..SkillRef::default()
    }
}

/// Exact upstream `SkillResolver::findReplacementSkill(eventArg)` (`skill_resolver.ts:234-253`).
pub fn find_replacement_skill(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    who: u8,
) -> Option<SkillRef> {
    let listeners = collect_all_skills_v2(reg, state, TriggerOn::ReplaceAction);
    if listeners.is_empty() {
        return None;
    }
    let ev = QueuedEventV2::SimplePhase {
        trigger: TriggerOn::ReplaceAction,
        who,
    };
    for &entry in listeners.iter() {
        let skill_ref = build_listener_skill_ref(reg, state, entry, Some(&ev));
        let ctx = FilterCtx {
            reg,
            state,
            skill_ref,
            self_uid: skill_ref.caller_uid,
            self_who: skill_ref.caller_area.who,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEventRo::Queued(&ev),
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
        };
        if ctx.eval_skill_filter(entry.skill_idx) {
            return Some(skill_ref);
        }
    }
    None
}

/// Invoke one skill synchronously inside an `EventBatchV2`, apply post-invocation character
/// logging/energy/plunging rules, and push `PostSkillDefeated` + `ResolveEvents` onto `stack`.
/// Exact port of `SkillResolver::invokeSkill` + `resolveSkill` (`skill_resolver.ts:91-189`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_skill_into_stack(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch_slot: &mut Option<EventBatchV2>,
    skill_ref: SkillRef,
    targets: [Uid; 2],
    target_len: u8,
    event: Option<&QueuedEventV2>,
    is_charged: bool,
    is_plunging: bool,
) {
    if state.is_terminal() {
        return;
    }

    // Fallback caller def_idx if character disappears before round skill log (#1253).
    let pre_caller_def = skill_ref.caller_def_idx;
    let caller_who = skill_ref.caller_area.who;

    let batch = batch_slot.get_or_insert_with(EventBatchV2::default);
    batch.reset();
    {
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: nums,
            state,
            batch,
            skill_ref,
            self_uid: skill_ref.caller_uid,
            self_who: caller_who,
            targets,
            target_len,
            event: match event {
                Some(ev) => CurrentEvent::Queued(ev),
                None => CurrentEvent::None,
            },
            from_reaction: None,
            is_charged_use: is_charged,
            is_plunging_use: is_plunging,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.run_skill_with_lifecycle(skill_ref.skill_idx);
        ctx.settle_boundary();
    }

    // Update plunging status after character initiative skill (Normal / Elemental / Burst only).
    if reg.skills[skill_ref.skill_idx as usize].trigger_on == TriggerOn::Initiative
        && skill_ref.skill_kind.is_character_initiative(false)
        && caller_who < 2
    {
        let p = &mut state.players[caller_who as usize];
        p.plunging = if p.plunging == PlungingKind::Eligible {
            PlungingKind::Consumed
        } else {
            PlungingKind::None
        };
    }

    if state.is_terminal() {
        return;
    }

    let sk = &reg.skills[skill_ref.skill_idx as usize];
    if skill_ref.owner_kind == EntityKind::Character
        && sk.trigger_on == TriggerOn::Initiative
        && caller_who < 2
    {
        // Push round skill log using post-skill definition (upstream skill_resolver.ts:154, #1253).
        let p = &mut state.players[caller_who as usize];
        let post_caller_def = p
            .characters
            .iter()
            .find(|c| c.uid == skill_ref.caller_uid)
            .map_or(pre_caller_def, |c| c.def_idx);
        p.round_skill_log.push(RoundSkillEntry {
            char_def_idx: post_caller_def,
            skill_idx: skill_ref.skill_idx,
        });

        // Gain +1 energy if configured, character is still alive, and has standard energy.
        if sk.init_cfg.is_some_and(|c| c.gain_energy)
            && let Some(ch) = p
                .characters
                .iter_mut()
                .find(|c| c.uid == skill_ref.caller_uid)
            && ch.alive
            && reg.characters[ch.def_idx as usize].special_energy_var == u8::MAX
        {
            ch.energy = (ch.energy + 1).min(ch.max_energy);
        }
    }

    // Push PostSkillDefeated BEFORE ResolveEvents so ResolveEvents runs first (DFS).
    if batch.caused_defeat {
        stack.push_frame(ContFrame::PostSkillDefeated {
            caused_defeat: true,
            saved_flags: 0xFF, // sentinel: initialize flags on first pop
            pending_mask: 0,
            chosen_slot: [255, 255],
        });
    }

    if !batch.events_to_resolve.is_empty() {
        stack.push_events_slice(batch.events_to_resolve.as_slice());
    }
}

/// Immediate `switchActive` operation (`imOps.switchActive`) pushing its resulting events to `stack`.
pub fn run_switch_active_immediate(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch_slot: &mut Option<EventBatchV2>,
    who: u8,
    target_uid: Uid,
    fast: Option<bool>,
) {
    let batch = batch_slot.get_or_insert_with(EventBatchV2::default);
    batch.reset();
    {
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: nums,
            state,
            batch,
            skill_ref: SkillRef::default(),
            self_uid: Uid::NONE,
            self_who: who,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        ctx.switch_active(who, target_uid, fast, None, false);
        ctx.settle_boundary();
    }
    if !batch.events_to_resolve.is_empty() {
        stack.push_events_slice(batch.events_to_resolve.as_slice());
    }
}

/// Insert a card into `pile` at `idx` without heap allocation (via `push` + `rotate_right`).
#[inline]
fn pile_insert_at(pile: &mut FixedVec<CardInst, MAX_PILE>, idx: usize, card: CardInst) {
    let len = pile.len();
    if len >= MAX_PILE {
        return;
    }
    let pos = idx.min(len);
    pile.push(card);
    pile.as_mut_slice()[pos..=len].rotate_right(1);
}

/// Exact upstream `PrimitiveOperations::switchHandsByPlayer` (`primitive_operations.ts:1175-1230`):
/// 1. For each selected hand card in ascending index order: remove from hand, insert into `pile`
///    at `rng.step() % (pile.len() + 1)`.
/// 2. Redraw the same count from top of `pile`, skipping cards whose `def_idx` matches any
///    swapped-in card (falling back to index 0 if every remaining pile card matched).
pub fn perform_switch_hands(state: &mut GameStateV2, who: u8, mask: u16, mark_pending: bool) {
    let mut swap_in = FixedVec::<CardInst, MAX_HANDS>::new();
    let mut swap_in_defs = FixedVec::<DefIdx, MAX_HANDS>::new();

    {
        let p = &mut state.players[who as usize];
        let old_len = p.hands.len();
        let mut kept = FixedVec::<CardInst, MAX_HANDS>::new();
        for (i, &c) in p.hands.iter().enumerate() {
            if i < 16 && (mask & (1u16 << i)) != 0 {
                swap_in.push(c);
                swap_in_defs.push(c.def_idx);
            } else {
                kept.push(c);
            }
        }
        p.hands = kept;
        state.opp_pub.on_switch_hands_keep(who, mask, old_len);
    }

    let count = swap_in.len();
    if count == 0 {
        return;
    }

    let drawn_status = if mark_pending {
        super::types::EntryStatusKind::PendingFromDrawn
    } else {
        super::types::EntryStatusKind::Settled
    };

    for &card in swap_in.iter() {
        let pile_len = state.players[who as usize].pile.len();
        let idx = (state.rng.step() as usize) % (pile_len + 1);
        let mut moved = card;
        moved.entry_status = super::types::EntryStatusKind::Settled;
        moved.is_revealed = false;
        pile_insert_at(&mut state.players[who as usize].pile, idx, moved);
    }

    let p = &mut state.players[who as usize];
    let mut top_idx = 0usize;
    for _ in 0..count {
        if p.pile.is_empty() {
            break;
        }
        while top_idx < p.pile.len()
            && swap_in_defs
                .as_slice()
                .contains(&p.pile.as_slice()[top_idx].def_idx)
        {
            top_idx += 1;
        }
        let draw_idx = if top_idx >= p.pile.len() { 0 } else { top_idx };
        let mut drawn = p.pile.remove(draw_idx);
        drawn.entry_status = drawn_status;
        let slot = p.hands.len();
        p.hands.push(drawn);
        state.opp_pub.on_hand_push(who, slot, state.round);
    }
    state.players[who as usize].listen_dirty = true;
}

/// Apply one reroll step (`primitive_operations.ts:1142-1168`).
/// Returns `true` if dice were actually rerolled, `false` if `reroll` was empty (early stop).
pub fn perform_reroll_dice(state: &mut GameStateV2, who: u8, reroll: DicePoolV2) -> bool {
    let total = reroll.total();
    if total == 0 {
        return false;
    }
    let mut removed = 0u8;
    {
        let p = &mut state.players[who as usize];
        for lane in 0..8usize {
            let dk = if lane == 0 {
                DiceKind::OmniOrAligned
            } else {
                DiceKind::from_u8(lane as u8)
            };
            let req = reroll.count(dk);
            if req > 0 {
                removed = removed.saturating_add(p.dice.remove(dk, req));
            }
        }
    }
    for _ in 0..removed {
        let dk = DiceKind::from_u8(((state.rng.step() % 8) + 1) as u8);
        state.players[who as usize].dice.add(dk, 1);
    }
    true
}

/// Apply the player's `SelectCard` choice (`primitive_operations.ts:1251-1295` + `skill_resolver.ts:343-347`).
pub fn apply_select_card_choice(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    who: u8,
    chosen_def: DefIdx,
    kind: u8,
    target_mode: PlayTargetMode,
    via: SkillRef,
) {
    let mut batch = EventBatchV2::default();
    if chosen_def != INVALID_DEF {
        let mut ctx = EngineCtx {
            reg,
            fast_op_nums: nums,
            state,
            batch: &mut batch,
            skill_ref: via,
            self_uid: via.caller_uid,
            self_who: who,
            targets: [Uid::NONE; 2],
            target_len: 0,
            event: CurrentEvent::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
            preview_aborted: false,
        };
        match kind {
            // 0 = summon (`createEntity`)
            0 => {
                ctx.insert_entity_on_stage(chosen_def, who, Uid::NONE, &[], false);
            }
            // 1 = createHandCard
            1 => {
                ctx.create_hand_card(who, chosen_def, false);
            }
            // 2 = playCard, 3 = adventureSpot (`requestPlayCard` viaSelect)
            2 | 3 => {
                let card_uid = ctx.create_hand_card(who, chosen_def, true);
                ctx.enqueue_play_card(who, card_uid, true, target_mode);
            }
            _ => {}
        }
        ctx.settle_boundary();
    }

    // `onSelectCard` resolves AFTER the immediate selectCard batch (`skill_resolver.ts:343-347`).
    stack.push_deferred(DeferredStep::EmitSingleEvent(
        QueuedEventV2::SelectCardDone {
            who,
            chosen_def,
            via,
        },
    ));
    if !batch.events_to_resolve.is_empty() {
        stack.push_events_slice(batch.events_to_resolve.as_slice());
    }
}

/// Advance the stackless continuation machine by one resolver step.
pub fn step_resolver_frame(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch: &mut Option<EventBatchV2>,
) -> ResolverStep {
    if state.is_terminal() {
        stack.clear();
        state.waiting = WaitingV2::GameOver;
        return ResolverStep::Paused;
    }

    if stack.pending_request.is_some() {
        return ResolverStep::Paused;
    }

    // Check if a deferred step is ready at the current frame depth.
    if let Some(step) = stack.pop_deferred_ready() {
        return handle_internal_deferred(reg, nums, state, stack, batch, step);
    }

    let Some(top) = stack.top_frame().copied() else {
        return ResolverStep::YieldToGame;
    };

    match top {
        ContFrame::ResolveEvents {
            ev_start,
            ev_cur,
            ev_end,
        } => {
            if ev_cur >= ev_end {
                stack.pop_frame();
                stack.events_len = ev_start;
                return ResolverStep::Continue;
            }
            let event = stack.events[ev_cur as usize];
            if let Some(ContFrame::ResolveEvents {
                ev_cur: cur_ref, ..
            }) = stack.top_frame_mut()
            {
                *cur_ref = ev_cur + 1;
            }
            dispatch_queued_event(reg, nums, state, stack, batch, event)
        }
        ContFrame::IterTriggers {
            event,
            trig_start,
            trig_cur,
            trig_end,
            post_clear_plunging_who,
        } => {
            if trig_cur >= trig_end {
                stack.pop_frame();
                stack.triggers_len = trig_start;
                if post_clear_plunging_who < 2 {
                    state.players[post_clear_plunging_who as usize].plunging =
                        PlungingKind::Eligible;
                }
                return ResolverStep::Continue;
            }
            let entry = stack.triggers[trig_cur as usize];
            if let Some(ContFrame::IterTriggers {
                trig_cur: cur_ref, ..
            }) = stack.top_frame_mut()
            {
                *cur_ref = trig_cur + 1;
            }
            let skill_ref = build_listener_skill_ref(reg, state, entry, Some(&event));
            let passes = FilterCtx {
                reg,
                state,
                skill_ref,
                self_uid: skill_ref.caller_uid,
                self_who: skill_ref.caller_area.who,
                targets: [Uid::NONE; 2],
                target_len: 0,
                event: CurrentEventRo::Queued(&event),
                from_reaction: None,
                is_charged_use: false,
                is_plunging_use: false,
                is_preview: false,
            }
            .eval_skill_filter(entry.skill_idx);
            if passes {
                resolve_skill_into_stack(
                    reg,
                    nums,
                    state,
                    stack,
                    batch,
                    skill_ref,
                    [Uid::NONE; 2],
                    0,
                    Some(&event),
                    false,
                    false,
                );
            }
            ResolverStep::Continue
        }
        ContFrame::PostSkillDefeated {
            caused_defeat,
            saved_flags,
            pending_mask,
            chosen_slot,
        } => {
            if !caused_defeat {
                stack.pop_frame();
                return ResolverStep::Continue;
            }
            // First entry into PostSkillDefeated (`saved_flags == 0xFF`).
            if saved_flags == 0xFF {
                let saved = u8::from(state.players[0].defeated_switching)
                    | (u8::from(state.players[1].defeated_switching) << 1);
                let mut mask = 0u8;
                for who in 0..2u8 {
                    let p = &mut state.players[who as usize];
                    let active_dead = p.active_slot().is_some_and(|s| !p.characters[s].alive);
                    if active_dead && p.alive_count() > 0 {
                        p.defeated_switching = true;
                        mask |= 1u8 << who;
                    }
                }
                if mask == 0 {
                    stack.pop_frame();
                    return ResolverStep::Continue;
                }
                if let Some(ContFrame::PostSkillDefeated {
                    saved_flags: sf,
                    pending_mask: pm,
                    chosen_slot: cs,
                    ..
                }) = stack.top_frame_mut()
                {
                    *sf = saved;
                    *pm = mask;
                    *cs = [255, 255];
                }
                let first_who = if (mask & 1) != 0 { 0 } else { 1 };
                state.waiting = WaitingV2::ChooseActive {
                    who: first_who,
                    is_init: false,
                };
                return ResolverStep::Paused;
            }

            // Still waiting on a defeated player to pick their replacement active.
            if pending_mask != 0 {
                let next_who = if (pending_mask & 1) != 0 { 0 } else { 1 };
                state.waiting = WaitingV2::ChooseActive {
                    who: next_who,
                    is_init: false,
                };
                return ResolverStep::Paused;
            }

            // Both (or single) defeated players have chosen: switch in `[current_turn, flip]` order.
            stack.pop_frame();
            stack.push_deferred(DeferredStep::RestoreDefeatedSwitching { saved_flags });
            let cur = state.current_turn & 1;
            let other = cur ^ 1;
            if chosen_slot[other as usize] != 255 {
                stack.push_deferred(DeferredStep::SwitchActiveImmediate {
                    who: other,
                    slot: chosen_slot[other as usize],
                    fast: None,
                });
            }
            if chosen_slot[cur as usize] != 255 {
                let target_uid =
                    state.players[cur as usize].characters[chosen_slot[cur as usize] as usize].uid;
                run_switch_active_immediate(reg, nums, state, stack, batch, cur, target_uid, None);
            }
            ResolverStep::Continue
        }
        ContFrame::InitHands { .. }
        | ContFrame::InitActives { .. }
        | ContFrame::RollPhase { .. }
        | ContFrame::AfterAction { .. }
        | ContFrame::EndPhase { .. } => ResolverStep::YieldToGame,
    }
}

fn handle_internal_deferred(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch: &mut Option<EventBatchV2>,
    step: DeferredStep,
) -> ResolverStep {
    match step {
        DeferredStep::RestoreDefeatedSwitching { saved_flags } => {
            state.players[0].defeated_switching = (saved_flags & 1) != 0;
            state.players[1].defeated_switching = (saved_flags & 2) != 0;
            ResolverStep::Continue
        }
        DeferredStep::SwitchActiveImmediate { who, slot, fast } => {
            let target_uid = state.players[who as usize].characters[slot as usize].uid;
            run_switch_active_immediate(reg, nums, state, stack, batch, who, target_uid, fast);
            ResolverStep::Continue
        }
        DeferredStep::EmitSingleEvent(ev) => {
            stack.push_single_event(ev);
            ResolverStep::Continue
        }
        DeferredStep::AfterRequestBeforeUseSkill {
            who,
            skill_ref,
            target_uid,
            is_charged,
            is_plunging,
        } => {
            let (targets, target_len) = if target_uid.is_some() {
                ([target_uid, Uid::NONE], 1)
            } else {
                ([Uid::NONE; 2], 0)
            };
            stack.push_deferred(DeferredStep::EmitSingleEvent(QueuedEventV2::UseSkill {
                trigger: TriggerOn::OnUseSkill,
                who,
                via: skill_ref,
                target_uid,
                is_charged,
                is_plunging,
            }));
            resolve_skill_into_stack(
                reg,
                nums,
                state,
                stack,
                batch,
                skill_ref,
                targets,
                target_len,
                None,
                is_charged,
                is_plunging,
            );
            ResolverStep::Continue
        }
        DeferredStep::AfterRequestBeforePlayCard {
            who,
            card_uid,
            card_def,
            play_skill,
            targets,
            target_len,
            will_be_effectless,
            snapshot_dice_cost,
        } => {
            if let Some(bucket) = crate::encoder::threat_bucket_for_def(reg, card_def) {
                let slot = &mut state.public_played_buckets[(who as usize) & 1][bucket];
                *slot = slot.saturating_add(1);
            }
            let target_uid = if target_len > 0 {
                targets[0]
            } else {
                Uid::NONE
            };
            let target_area =
                find_entity_info(reg, state, target_uid).map_or(EntityArea::NONE, |i| i.area);
            stack.push_deferred(DeferredStep::EmitSingleEvent(QueuedEventV2::PlayCard {
                trigger: TriggerOn::OnPlayCard,
                who,
                card_uid,
                card_def,
                target_uid,
                target_area,
                snapshot_dice_cost,
            }));
            execute_play_card_body(
                reg,
                nums,
                state,
                stack,
                batch,
                who,
                card_uid,
                card_def,
                play_skill,
                targets,
                target_len,
                will_be_effectless,
            );
            ResolverStep::Continue
        }
        other => ResolverStep::Deferred(other),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn execute_play_card_body(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch: &mut Option<EventBatchV2>,
    who: u8,
    card_uid: Uid,
    card_def: DefIdx,
    play_skill: SkillIdx,
    targets: [Uid; 2],
    target_len: u8,
    will_be_effectless: bool,
) {
    if will_be_effectless {
        strip_card_attachments(state, who, card_uid);
        let _ = remove_entity_to_graveyard(reg, state, card_uid);
        return;
    }
    let sk = &reg.skills[play_skill as usize];
    let skill_ref = SkillRef {
        caller_uid: card_uid,
        caller_area: EntityArea {
            who,
            kind: AreaKind::Hands,
            host_uid: Uid::NONE,
        },
        caller_def_idx: card_def,
        skill_idx: play_skill,
        owner_kind: sk.owner_kind,
        skill_kind: sk.skill_kind,
        ..SkillRef::default()
    };
    resolve_skill_into_stack(
        reg, nums, state, stack, batch, skill_ref, targets, target_len, None, false, false,
    );
}

fn dispatch_queued_event(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch: &mut Option<EventBatchV2>,
    event: QueuedEventV2,
) -> ResolverStep {
    match event {
        QueuedEventV2::RequestReroll { who, times, .. } => {
            if times == 0 {
                return ResolverStep::Continue;
            }
            stack.pending_request = Some(PendingRequestCtx::Reroll {
                who,
                remaining: times,
            });
            state.waiting = WaitingV2::RerollDice {
                who,
                remaining: times,
            };
            ResolverStep::Paused
        }
        QueuedEventV2::RequestSwitchHands { who, .. } => {
            stack.pending_request = Some(PendingRequestCtx::SwitchHands { who });
            state.waiting = WaitingV2::SwitchHands { who };
            ResolverStep::Paused
        }
        QueuedEventV2::RequestSelectOption { who, count, via } => {
            stack.pending_request = Some(PendingRequestCtx::SelectOption { who, via });
            state.waiting = WaitingV2::SelectOption { who, count };
            ResolverStep::Paused
        }
        QueuedEventV2::RequestSelectCard {
            who,
            count,
            candidates,
            kind,
            target_mode,
            via,
        } => {
            if count == 0 {
                return ResolverStep::Continue;
            }
            stack.pending_request = Some(PendingRequestCtx::SelectCard {
                who,
                count,
                candidates,
                kind,
                target_mode,
                via,
            });
            state.waiting = WaitingV2::SelectCard {
                who,
                count,
                candidates,
                kind,
            };
            ResolverStep::Paused
        }
        QueuedEventV2::RequestUseSkill {
            caller_uid,
            skill_idx,
            target_uid,
            via,
        } => {
            handle_request_use_skill(reg, state, stack, caller_uid, skill_idx, target_uid, via);
            ResolverStep::Continue
        }
        QueuedEventV2::RequestPlayCard {
            who,
            card_uid,
            via_select,
            target_mode,
            ..
        } => {
            handle_request_play_card(
                reg,
                nums,
                state,
                stack,
                batch,
                who,
                card_uid,
                via_select,
                target_mode,
            );
            ResolverStep::Continue
        }
        QueuedEventV2::RequestTriggerEndPhaseSkill { target_uid, .. } => {
            if let Some(info) = find_entity_info(reg, state, target_uid)
                && info.area.kind != AreaKind::RemovedEntities
            {
                let skills_slice = if info.kind == EntityKind::Character {
                    reg.characters[info.def_idx as usize].all_skills
                } else {
                    reg.entities[info.def_idx as usize].skills
                };
                let mut entries = FixedVec::<TriggerEntry, 16>::new();
                for &si in skills_slice {
                    if reg.skills[si as usize].trigger_on == TriggerOn::OnEndPhase {
                        entries.push(TriggerEntry {
                            caller_uid: target_uid,
                            skill_idx: si,
                        });
                    }
                }
                if !entries.is_empty() {
                    let ev = QueuedEventV2::SimplePhase {
                        trigger: TriggerOn::OnEndPhase,
                        who: state.current_turn,
                    };
                    stack.push_triggers(ev, entries.as_slice(), 255);
                }
            }
            ResolverStep::Continue
        }
        QueuedEventV2::Adventure { who, via } => {
            // Distinguish `PlayCardSupport` post-play `onAdventure` from `:adventure()` (`requestAdventure`).
            let is_direct_on_adventure = via.skill_kind == SkillKind::PlayCard
                && via.caller_def_idx != INVALID_DEF
                && (reg.entities[via.caller_def_idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0;

            if !is_direct_on_adventure {
                let existing_spot = state.players[who as usize]
                    .supports
                    .iter()
                    .find(|sp| {
                        (reg.entities[sp.def_idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0
                    })
                    .map(|sp| sp.uid);

                if let Some(spot_uid) = existing_spot {
                    let cur = get_var_raw(reg, state, spot_uid, VAR_EXP).unwrap_or(0);
                    let _ = write_var_raw(reg, state, spot_uid, VAR_EXP, cur + 1);
                    // Proceed below to dispatch `TriggerOn::OnAdventure`.
                } else {
                    // Pick 5 random adventureSpot defs (`skill_resolver.ts:516-532`).
                    let mut spots = FixedVec::<DefIdx, 32>::new();
                    for &idx in reg.entity_insertion_order {
                        if (reg.entities[idx as usize].tags & tag_bit::ADVENTURE_SPOT) != 0 {
                            spots.push(idx);
                        }
                    }
                    if !spots.is_empty() {
                        let pick_n = 5usize.min(spots.len());
                        let stop = state.rng.shuffle_tail(spots.as_mut_slice(), pick_n);
                        let mut cands = [INVALID_DEF; 5];
                        for (i, &d) in spots.as_slice()[stop..].iter().enumerate() {
                            cands[i] = d;
                        }
                        let count = pick_n as u8;
                        stack.pending_request = Some(PendingRequestCtx::SelectCard {
                            who,
                            count,
                            candidates: cands,
                            kind: 3,
                            target_mode: PlayTargetMode::SkipIfRequired,
                            via,
                        });
                        state.waiting = WaitingV2::SelectCard {
                            who,
                            count,
                            candidates: cands,
                            kind: 3,
                        };
                        return ResolverStep::Paused;
                    }
                    return ResolverStep::Continue;
                }
            }

            let triggers = collect_triggered_skills(reg, state, &event, TriggerOn::OnAdventure);
            if !triggers.is_empty() {
                stack.push_triggers(event, triggers.as_slice(), 255);
            }
            ResolverStep::Continue
        }
        _ => {
            let Some(trigger) = event_trigger_on(&event) else {
                return ResolverStep::Continue;
            };
            let post_clear = match event {
                QueuedEventV2::SwitchActive { who, .. } => who,
                _ => 255,
            };
            let triggers = collect_triggered_skills(reg, state, &event, trigger);
            if !triggers.is_empty() || post_clear < 2 {
                stack.push_triggers(event, triggers.as_slice(), post_clear);
            }
            ResolverStep::Continue
        }
    }
}

fn handle_request_use_skill(
    reg: &RegistryV2,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    caller_uid: Uid,
    skill_idx: SkillIdx,
    target_uid: Uid,
    via: SkillRef,
) {
    let who = find_entity_info(reg, state, caller_uid).map_or(via.caller_area.who, |i| i.area.who);
    if who >= 2 {
        return;
    }
    let p = &state.players[who as usize];
    let Some(act_slot) = p.active_slot() else {
        return;
    };
    let active_ch = &p.characters[act_slot];
    if is_skill_disabled(reg, active_ch) {
        return;
    }

    let req_off_id = reg.skills[skill_idx as usize].official_id;
    let avail = initiative_skills_of_player(reg, state, who, true);
    let found = avail.iter().copied().find(|&(_, _, si, _)| {
        si == skill_idx || reg.skills[si as usize].official_id == req_off_id
    });
    let Some((actual_caller_uid, actual_def_idx, actual_skill_idx, is_tech)) = found else {
        return;
    };

    let caller_area = EntityArea {
        who,
        kind: AreaKind::Characters,
        host_uid: if is_tech { active_ch.uid } else { Uid::NONE },
    };
    let sk = &reg.skills[actual_skill_idx as usize];
    let skill_ref = SkillRef {
        caller_uid: actual_caller_uid,
        caller_area,
        caller_def_idx: actual_def_idx,
        skill_idx: actual_skill_idx,
        owner_kind: sk.owner_kind,
        skill_kind: sk.skill_kind,
        request_by_caller_uid: via.caller_uid,
        request_by_caller_def: via.caller_def_idx,
        request_by_owner_kind: via.owner_kind,
    };
    let (is_charged, is_plunging) =
        is_charged_plunging(reg, state, who, actual_skill_idx, PlungingKind::Eligible);

    stack.push_deferred(DeferredStep::AfterRequestBeforeUseSkill {
        who,
        skill_ref,
        target_uid,
        is_charged,
        is_plunging,
    });
    stack.push_single_event(QueuedEventV2::UseSkill {
        trigger: TriggerOn::OnBeforeUseSkill,
        who,
        via: skill_ref,
        target_uid,
        is_charged,
        is_plunging,
    });
}

#[allow(clippy::too_many_arguments)]
fn handle_request_play_card(
    reg: &RegistryV2,
    nums: &FastOpNums,
    state: &mut GameStateV2,
    stack: &mut ContStack,
    batch: &mut Option<EventBatchV2>,
    who: u8,
    card_uid: Uid,
    via_select: bool,
    target_mode: PlayTargetMode,
) {
    let Some(hand_pos) = state.players[who as usize]
        .hands
        .iter()
        .position(|c| c.uid == card_uid)
    else {
        return;
    };
    let card_def = state.players[who as usize].hands.as_slice()[hand_pos].def_idx;
    let ed = &reg.entities[card_def as usize];
    let play_skill = ed.play_skill;
    if play_skill == INVALID_SKILL {
        if via_select {
            strip_card_attachments(state, who, card_uid);
            let _ = remove_entity_to_graveyard(reg, state, card_uid);
        }
        return;
    }

    // Resolve valid targets matching filter (`skill_resolver.ts:602-635`).
    let sk = &reg.skills[play_skill as usize];
    let skill_ref = SkillRef {
        caller_uid: card_uid,
        caller_area: EntityArea {
            who,
            kind: AreaKind::Hands,
            host_uid: Uid::NONE,
        },
        caller_def_idx: card_def,
        skill_idx: play_skill,
        owner_kind: sk.owner_kind,
        skill_kind: sk.skill_kind,
        ..SkillRef::default()
    };

    let chosen_target = if let PlayTargetMode::Explicit(t_uids, t_len) = target_mode {
        let ctx = FilterCtx {
            reg,
            state,
            skill_ref,
            self_uid: card_uid,
            self_who: who,
            targets: t_uids,
            target_len: t_len,
            event: CurrentEventRo::None,
            from_reaction: None,
            is_charged_use: false,
            is_plunging_use: false,
            is_preview: false,
        };
        if ctx.eval_skill_filter(play_skill) {
            Some((t_uids, t_len))
        } else {
            None
        }
    } else {
        let candidates = get_play_card_target_candidates(reg, state, who, card_def, play_skill);
        let mut valid_cands = FixedVec::<([Uid; 2], u8), 32>::new();
        for &(t_uids, t_len) in candidates.iter() {
            let ctx = FilterCtx {
                reg,
                state,
                skill_ref,
                self_uid: card_uid,
                self_who: who,
                targets: t_uids,
                target_len: t_len,
                event: CurrentEventRo::None,
                from_reaction: None,
                is_charged_use: false,
                is_plunging_use: false,
                is_preview: false,
            };
            if ctx.eval_skill_filter(play_skill) {
                valid_cands.push((t_uids, t_len));
            }
        }
        match target_mode {
            PlayTargetMode::SkipIfRequired => {
                valid_cands.iter().copied().find(|&(_, len)| len == 0)
            }
            PlayTargetMode::First => valid_cands.as_slice().first().copied(),
            PlayTargetMode::Random => {
                if valid_cands.is_empty() {
                    None
                } else {
                    let idx = (state.rng.step() as usize) % valid_cands.len();
                    Some(valid_cands.as_slice()[idx])
                }
            }
            PlayTargetMode::Explicit(..) => unreachable!(),
        }
    };

    let Some((targets, target_len)) = chosen_target else {
        if via_select {
            strip_card_attachments(state, who, card_uid);
            let _ = remove_entity_to_graveyard(reg, state, card_uid);
        }
        return;
    };

    let (cost, _, _, att_effectless) = effective_card_cost(reg, state, who, card_uid, card_def);
    let combat_effectless = ed.kind == EntityKind::EventCard
        && state.players[who as usize]
            .combat_statuses
            .iter()
            .any(|cs| (reg.entities[cs.def_idx as usize].tags & tag_bit::EVENT_EFFECTLESS) != 0);
    let will_be_effectless = att_effectless || combat_effectless;
    let snapshot_dice_cost = cost.dice_total();

    if via_select {
        if let Some(bucket) = crate::encoder::threat_bucket_for_def(reg, card_def) {
            let slot = &mut state.public_played_buckets[(who as usize) & 1][bucket];
            *slot = slot.saturating_add(1);
        }
        execute_play_card_body(
            reg,
            nums,
            state,
            stack,
            batch,
            who,
            card_uid,
            card_def,
            play_skill,
            targets,
            target_len,
            will_be_effectless,
        );
    } else {
        let target_uid = if target_len > 0 {
            targets[0]
        } else {
            Uid::NONE
        };
        let target_area =
            find_entity_info(reg, state, target_uid).map_or(EntityArea::NONE, |i| i.area);
        stack.push_deferred(DeferredStep::AfterRequestBeforePlayCard {
            who,
            card_uid,
            card_def,
            play_skill,
            targets,
            target_len,
            will_be_effectless,
            snapshot_dice_cost,
        });
        stack.push_single_event(QueuedEventV2::PlayCard {
            trigger: TriggerOn::OnBeforePlayCard,
            who,
            card_uid,
            card_def,
            target_uid,
            target_area,
            snapshot_dice_cost,
        });
    }
}
