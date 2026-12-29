// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation RL / AI / Search interface directly over the v2 GTS-compiled micro-kernel.

use crate::action::{
    ACTION_SPACE_SIZE, Action, ActionBuf, IDX_DECLARE_END, IDX_MULLIGAN_BASE, IDX_PLAY_BASE,
    IDX_REROLL_BASE, IDX_SELECT_BASE, IDX_SKILL_BASE, IDX_SWITCH_BASE, IDX_TECHNIQUE,
    IDX_TUNE_BASE, NUM_REROLL_PRESETS, PLAY_TARGETS_PER_CARD,
};
use crate::fixed_vec::FixedVec;
use crate::rng::MinStdRng;

use super::defs::RegistryV2;
use super::game::{GameV2, LegalActionV2};
use super::generated::hooks::{DEFAULT_FAST_OP_NUMS, FastOpNums};
use super::state::{CoreActionV2, DicePoolV2, GameStateV2, MAX_HANDS, MAX_PILE, WaitingV2};
use super::types::{DiceKind, INVALID_DEF, Uid, tag_bit};

pub const MAX_HISTORY: usize = crate::generated_schema::HISTORY_TOK_LEN;

/// Observable action history event kinds (newest-first ring buffer on `GameV2`).
pub mod history_kind {
    pub const NONE: u8 = 0;
    pub const USE_SKILL: u8 = 1;
    pub const PLAY_CARD: u8 = 2;
    pub const SWITCH_ACTIVE: u8 = 3;
    pub const ELEMENTAL_TUNING: u8 = 4;
    pub const DECLARE_END: u8 = 5;
}

/// Compact 8-byte observable action history record shared by `GameV2` and `retaim-proto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HistoryEntry {
    pub kind: u8,
    pub actor: u8,
    /// Skill index (`USE_SKILL`), entity def index (`PLAY_CARD`/`ELEMENTAL_TUNING`), or char def index (`SWITCH_ACTIVE`).
    pub def_idx: u16,
    pub param: u8,
    pub dice_spent: u8,
    /// Match round at action start (clamped to `0..=255`).
    pub round: u8,
    /// Packed action metadata: bits `0..5` = `post_pay_dice_rem` (`0..=16`),
    /// bit `5` = `caused_ko`, bit `6` = `opp_had_declared_end`.
    pub meta: u8,
}

impl HistoryEntry {
    pub const META_DICE_REM_MASK: u8 = 0x1F;
    pub const META_CAUSED_KO: u8 = 1 << 5;
    pub const META_OPP_DECLARED_END: u8 = 1 << 6;
}

const _: () = assert!(core::mem::size_of::<HistoryEntry>() == 8);

/// Fixed newest-first ring buffer of the last 14 observable actions (114 bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryBuf {
    pub entries: [HistoryEntry; MAX_HISTORY],
    pub len: u8,
}

impl Default for HistoryBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryBuf {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            entries: [HistoryEntry {
                kind: 0,
                actor: 0,
                def_idx: INVALID_DEF,
                param: 0,
                dice_spent: 0,
                round: 0,
                meta: 0,
            }; MAX_HISTORY],
            len: 0,
        }
    }

    #[inline]
    pub fn push_front(&mut self, entry: HistoryEntry) {
        self.entries.copy_within(0..MAX_HISTORY - 1, 1);
        self.entries[0] = entry;
        if (self.len as usize) < MAX_HISTORY {
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[HistoryEntry] {
        &self.entries[..self.len as usize]
    }
}

/// Step outcome returned by `GameV2::step_rl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub terminal: bool,
    pub winner: u8,
}

/// Convert an RL reroll preset (`0..16`) into a 7-bit element keep mask (`bit i = keep DiceKind(i+1)`).
/// Shared identically by `GameV2::step_rl` and `retaim-proto::bridge::rl_index_to_pb_response`
/// to guarantee 0.0 ULP train-serve parity!
#[inline]
pub fn reroll_preset_to_keep_mask_v2(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    preset: u8,
) -> u8 {
    let p = &state.players[(who & 1) as usize];
    let mut team_mask = 0u8;
    let mut standby_mask = 0u8;
    let mut active_bit = 0u8;
    let mut slot_bits = [0u8; 3];
    for (ci, ch) in p.characters.iter().enumerate() {
        let elem = tag_bit::element_from_tags(reg.characters[ch.def_idx as usize].tags);
        if elem.is_basic_elem() {
            let bit = 1u8 << ((elem as u8) - 1);
            slot_bits[ci] = bit;
            if ch.alive {
                team_mask |= bit;
                if ch.uid != p.active_char_uid {
                    standby_mask |= bit;
                }
            }
            if ch.uid == p.active_char_uid {
                active_bit = bit;
            }
        }
    }
    match preset {
        0 => 0x7F,
        1 => active_bit,
        2 => team_mask,
        3 => {
            let mut m = team_mask;
            for idx in 0..7usize {
                if p.dice.count_lane(idx + 1) >= 2 {
                    m |= 1u8 << idx;
                }
            }
            m
        }
        4 => active_bit | slot_bits[0],
        5 => active_bit | slot_bits[1],
        6 => active_bit | slot_bits[2],
        7..=13 => 1u8 << (preset - 7),
        14 => 0x00,
        15 => standby_mask,
        _ => team_mask,
    }
}

/// Convert a 7-bit element keep mask into the exact `DicePoolV2` to reroll (Omni is always kept).
#[inline]
pub fn reroll_keep_mask_to_pool(dice: DicePoolV2, keep_mask: u8) -> DicePoolV2 {
    let mut reroll = DicePoolV2::EMPTY;
    for e in 1..=7u8 {
        if (keep_mask & (1u8 << (e - 1))) == 0 {
            let c = dice.count_lane(e as usize);
            if c > 0 {
                reroll.add_uncapped(DiceKind::from_u8(e), c);
            }
        }
    }
    reroll
}

/// Map a `LegalActionV2` target UID into RL `target_slot` (`0` = none/self/fallback, `1..=3` = char slot `0..=2`, `1..=4` = support/summon slot `0..=3`).
#[inline]
pub(crate) fn target_uid_to_rl_slot(
    state: &GameStateV2,
    who: u8,
    targets: [Uid; 2],
    target_len: u8,
) -> u8 {
    if target_len == 0 || targets[0].is_none() {
        return 0;
    }
    let tid = targets[0];
    let p_me = &state.players[(who & 1) as usize];
    let p_opp = &state.players[((who ^ 1) & 1) as usize];
    if let Some(pos) = p_me.characters.iter().position(|c| c.uid == tid) {
        return (pos + 1).min(3) as u8;
    }
    if let Some(pos) = p_opp.characters.iter().position(|c| c.uid == tid) {
        return (pos + 1).min(3) as u8;
    }
    if let Some(pos) = p_me.supports.iter().position(|s| s.uid == tid) {
        return (pos + 1).min(4) as u8;
    }
    if let Some(pos) = p_opp.summons.iter().position(|s| s.uid == tid) {
        return (pos + 1).min(4) as u8;
    }
    if let Some(pos) = p_me.summons.iter().position(|s| s.uid == tid) {
        return (pos + 1).min(4) as u8;
    }
    if let Some(pos) = p_opp.supports.iter().position(|s| s.uid == tid) {
        return (pos + 1).min(4) as u8;
    }
    0
}

/// Select the canonical `LegalActionV2` matching `target_idx` from a materialized legal slice.
/// Matches `resolve_single_rl_action_with_nums` and live `action_map.rs` `is_self_skill`
/// (preferring the first non-self target for single-target innate `UseSkill`s, with self fallback).
#[inline]
fn select_rl_legal_action(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    legal: &[LegalActionV2],
    target_idx: usize,
    sub_target: u8,
) -> Option<LegalActionV2> {
    use super::defs::skill_flag;
    let active_uid = state.players[(who & 1) as usize]
        .active_slot()
        .map_or(Uid::NONE, |s| {
            state.players[(who & 1) as usize].characters[s].uid
        });
    if sub_target != 0 {
        for &la in legal {
            if legal_action_v2_to_rl_index(state, who, &la) != Some(target_idx) {
                continue;
            }
            let matched = match la {
                LegalActionV2::UseSkill {
                    skill_idx,
                    targets,
                    target_len,
                    ..
                } => {
                    (reg.skills[usize::from(skill_idx)].flags & skill_flag::MULTI_RL_TARGET) != 0
                        && target_len >= 1
                        && target_uid_to_rl_slot(state, who, targets, 1) == sub_target
                }
                LegalActionV2::PlayCard {
                    play_skill,
                    targets,
                    target_len,
                    ..
                } => {
                    (reg.skills[usize::from(play_skill)].flags & skill_flag::MULTI_RL_TARGET) != 0
                        && target_len >= 2
                        && target_uid_to_rl_slot(state, who, [targets[1], Uid::NONE], 1)
                            == sub_target
                }
                _ => false,
            };
            if matched {
                return Some(la);
            }
        }
    }
    let mut self_fallback: Option<LegalActionV2> = None;
    for &la in legal {
        if legal_action_v2_to_rl_index(state, who, &la) != Some(target_idx) {
            continue;
        }
        if matches!(
            la,
            LegalActionV2::UseSkill {
                is_technique: false,
                target_len: 1,
                targets,
                ..
            } if targets[0] == active_uid
        ) {
            if self_fallback.is_none() {
                self_fallback = Some(la);
            }
            continue;
        }
        return Some(la);
    }
    self_fallback
}

/// Map a `LegalActionV2` into its unified RL action index `0..ACTION_SPACE_SIZE`.
#[inline]
pub fn legal_action_v2_to_rl_index(
    state: &GameStateV2,
    who: u8,
    la: &LegalActionV2,
) -> Option<usize> {
    match *la {
        LegalActionV2::SwitchActive { target_slot, .. } if target_slot < 3 => {
            Some(IDX_SWITCH_BASE + target_slot as usize)
        }
        LegalActionV2::UseSkill {
            is_technique,
            skill_slot,
            ..
        } => {
            if is_technique {
                Some(IDX_TECHNIQUE)
            } else {
                (skill_slot < 4).then_some(IDX_SKILL_BASE + skill_slot as usize)
            }
        }
        LegalActionV2::PlayCard {
            hand_idx,
            targets,
            target_len,
            ..
        } if hand_idx < 10 => {
            let tslot = target_uid_to_rl_slot(state, who, targets, target_len);
            Some(IDX_PLAY_BASE + (hand_idx as usize) * PLAY_TARGETS_PER_CARD + (tslot as usize))
        }
        LegalActionV2::ElementalTuning { hand_idx, .. } if hand_idx < 10 => {
            Some(IDX_TUNE_BASE + hand_idx as usize)
        }
        LegalActionV2::DeclareEnd { .. } => Some(IDX_DECLARE_END),
        _ => None,
    }
}

impl GameV2 {
    /// Compact `u128` legal RL action bitmask (`bits >> idx & 1 == 1` iff RL index `idx` is legal).
    pub fn legal_action_bits(&self, reg: &RegistryV2) -> u128 {
        self.legal_action_bits_with_nums(reg, &DEFAULT_FAST_OP_NUMS)
    }

    /// Compact `u128` legal RL action bitmask evaluated under a caller-supplied `FastOpNums` override table.
    pub fn legal_action_bits_with_nums(&self, reg: &RegistryV2, nums: &FastOpNums) -> u128 {
        match self.state.waiting {
            WaitingV2::GameOver => 0,
            WaitingV2::SwitchHands { who } => {
                let n = self.state.players[(who & 1) as usize].hands.len().min(5);
                ((1u128 << (1usize << n)) - 1) << IDX_MULLIGAN_BASE
            }
            WaitingV2::ChooseActive { who, .. } => {
                let p = &self.state.players[(who & 1) as usize];
                let mut bits = 0u128;
                for (slot, ch) in p.characters.iter().enumerate() {
                    if ch.alive {
                        bits |= 1u128 << (IDX_SWITCH_BASE + slot);
                    }
                }
                bits
            }
            WaitingV2::RerollDice { .. } => ((1u128 << NUM_REROLL_PRESETS) - 1) << IDX_REROLL_BASE,
            WaitingV2::SelectCard { count, .. } | WaitingV2::SelectOption { count, .. } => {
                let n = usize::from(count).clamp(1, 5);
                ((1u128 << n) - 1) << IDX_SELECT_BASE
            }
            WaitingV2::Action { who } => {
                let mut bits = 0u128;
                let mut legal = FixedVec::<LegalActionV2, 128>::new();
                self.legal_actions_into_with_nums(reg, nums, &mut legal);
                for la in legal.as_slice() {
                    if let Some(idx) = legal_action_v2_to_rl_index(&self.state, who, la) {
                        bits |= 1u128 << idx;
                    }
                }
                bits
            }
        }
    }

    /// Fill `out` with all legal RL `Action`s for the current state (sorted by RL index).
    pub fn legal_rl_actions(&self, reg: &RegistryV2, out: &mut ActionBuf) {
        out.clear();
        let bits = self.legal_action_bits(reg);
        let is_choose = self.state.waiting.is_choose_active();
        let mut rem_lo = bits as u64;
        while rem_lo != 0 {
            let idx = rem_lo.trailing_zeros() as usize;
            rem_lo &= rem_lo - 1;
            if let Some(act) = Action::from_index(idx, is_choose) {
                out.push(act);
            }
        }
        let mut rem_hi = (bits >> 64) as u64;
        while rem_hi != 0 {
            let idx = 64 + rem_hi.trailing_zeros() as usize;
            rem_hi &= rem_hi - 1;
            if idx < ACTION_SPACE_SIZE
                && let Some(act) = Action::from_index(idx, is_choose)
            {
                out.push(act);
            }
        }
    }

    /// Step the match using a unified RL `Action`, recording observable action history and
    /// guaranteeing safe fallback to a legal action if an out-of-mask action is passed.
    pub fn step_rl(&mut self, reg: &RegistryV2, action: Action) -> StepOutcome {
        self.step_rl_with_nums_sub(reg, &DEFAULT_FAST_OP_NUMS, action, 0)
    }

    /// Step the match using a unified RL `Action` plus an optional concrete `sub_target`
    /// (`1..=4` for `MULTI_RL_TARGET` actions; `0` = canonical default).
    pub fn step_rl_sub(&mut self, reg: &RegistryV2, action: Action, sub_target: u8) -> StepOutcome {
        self.step_rl_with_nums_sub_dice(reg, &DEFAULT_FAST_OP_NUMS, action, sub_target, None)
    }

    /// Step the match using a unified RL `Action`, optional `sub_target`, and exact paid
    /// `used_dice` multiset (used by `ShadowSession` replay so `dice_opt` payments stay exact).
    pub fn step_rl_sub_with_dice(
        &mut self,
        reg: &RegistryV2,
        action: Action,
        sub_target: u8,
        used_dice: Option<DicePoolV2>,
    ) -> StepOutcome {
        self.step_rl_with_nums_sub_dice(reg, &DEFAULT_FAST_OP_NUMS, action, sub_target, used_dice)
    }

    /// Step the match using a unified RL `Action` under a caller-supplied `FastOpNums` override table.
    pub fn step_rl_with_nums(
        &mut self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        action: Action,
    ) -> StepOutcome {
        self.step_rl_with_nums_sub_dice(reg, nums, action, 0, None)
    }

    /// Step the match using a unified RL `Action`, `FastOpNums`, and optional `sub_target`.
    pub fn step_rl_with_nums_sub(
        &mut self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        action: Action,
        sub_target: u8,
    ) -> StepOutcome {
        self.step_rl_with_nums_sub_dice(reg, nums, action, sub_target, None)
    }

    /// Step the match using a unified RL `Action`, `FastOpNums`, optional `sub_target`, and
    /// optional exact paid `used_dice` multiset.
    pub fn step_rl_with_nums_sub_dice(
        &mut self,
        reg: &RegistryV2,
        nums: &FastOpNums,
        action: Action,
        sub_target: u8,
        used_dice: Option<DicePoolV2>,
    ) -> StepOutcome {
        if self.state.is_terminal() {
            return StepOutcome {
                terminal: true,
                winner: self.state.winner,
            };
        }

        let core_action = match self.state.waiting {
            WaitingV2::GameOver => {
                return StepOutcome {
                    terminal: true,
                    winner: self.state.winner,
                };
            }
            WaitingV2::SwitchHands { .. } => {
                let mask = match action {
                    Action::SwitchHands(m) => u16::from(m & 0x1F),
                    _ => 0,
                };
                CoreActionV2::SwitchHands { mask }
            }
            WaitingV2::ChooseActive { who, .. } => {
                let p = &self.state.players[(who & 1) as usize];
                let slot = match action {
                    Action::ChooseActive(s) | Action::SwitchActive(s)
                        if (s as usize) < 3 && p.characters[s as usize].alive =>
                    {
                        s
                    }
                    _ => p.characters.iter().position(|c| c.alive).unwrap_or(0) as u8,
                };
                CoreActionV2::ChooseActive { slot }
            }
            WaitingV2::RerollDice { who, .. } => {
                let dice = self.state.players[(who & 1) as usize].dice;
                let keep_mask = match action {
                    Action::RerollPreset(p) => {
                        reroll_preset_to_keep_mask_v2(reg, &self.state, who, p)
                    }
                    Action::RerollKeepMask(m) => m,
                    _ => 0x7F,
                };
                CoreActionV2::RerollDice {
                    reroll: reroll_keep_mask_to_pool(dice, keep_mask),
                }
            }
            WaitingV2::SelectCard { count, .. } => {
                let idx = match action {
                    Action::SelectChoice(c) if c < count => c,
                    _ => 0,
                };
                CoreActionV2::SelectCard { candidate_idx: idx }
            }
            WaitingV2::SelectOption { count, .. } => {
                let idx = match action {
                    Action::SelectChoice(c) if c < count => c,
                    _ => 0,
                };
                CoreActionV2::SelectOption { option_idx: idx }
            }
            WaitingV2::Action { who } => {
                let pre_round = self.state.round.min(255) as u8;
                let opp_dec_end = self.state.players[(who ^ 1) as usize].declared_end;
                let pre_dice = self.state.players[who as usize].dice.total();
                let make_meta = |dice_spent: u8| -> u8 {
                    pre_dice.saturating_sub(dice_spent).min(16)
                        | if opp_dec_end {
                            HistoryEntry::META_OPP_DECLARED_END
                        } else {
                            0
                        }
                };
                if matches!(action, Action::DeclareEnd) {
                    self.history.push_front(HistoryEntry {
                        kind: history_kind::DECLARE_END,
                        actor: who,
                        def_idx: INVALID_DEF,
                        param: 0,
                        dice_spent: 0,
                        round: pre_round,
                        meta: make_meta(0),
                    });
                    CoreActionV2::DeclareEnd
                } else {
                    let target_idx = action.to_index().unwrap_or(IDX_DECLARE_END);
                    let chosen = self
                        .resolve_single_rl_action_with_nums_sub(
                            reg, nums, who, target_idx, sub_target,
                        )
                        .or_else(|| {
                            let mut legal = FixedVec::<LegalActionV2, 128>::new();
                            self.legal_actions_into_with_nums(reg, nums, &mut legal);
                            select_rl_legal_action(
                                reg,
                                &self.state,
                                who,
                                legal.as_slice(),
                                target_idx,
                                sub_target,
                            )
                            .or_else(|| legal.as_slice().last().copied())
                        });
                    match chosen {
                        Some(LegalActionV2::UseSkill {
                            is_technique,
                            skill_slot,
                            skill_idx,
                            targets,
                            target_len,
                            cost,
                            ..
                        }) => {
                            let ds = cost.dice_total();
                            self.history.push_front(HistoryEntry {
                                kind: history_kind::USE_SKILL,
                                actor: who,
                                def_idx: skill_idx,
                                param: if is_technique { 4 } else { skill_slot },
                                dice_spent: ds,
                                round: pre_round,
                                meta: make_meta(ds),
                            });
                            CoreActionV2::UseSkill {
                                skill_slot: if is_technique { u8::MAX } else { skill_slot },
                                target_uid: if target_len > 0 {
                                    targets[0]
                                } else {
                                    Uid::NONE
                                },
                                used_dice,
                            }
                        }
                        Some(LegalActionV2::PlayCard {
                            hand_idx,
                            card_def_idx,
                            targets,
                            target_len,
                            cost,
                            ..
                        }) => {
                            let tslot =
                                target_uid_to_rl_slot(&self.state, who, targets, target_len);
                            let ds = cost.dice_total();
                            self.history.push_front(HistoryEntry {
                                kind: history_kind::PLAY_CARD,
                                actor: who,
                                def_idx: card_def_idx,
                                param: tslot,
                                dice_spent: ds,
                                round: pre_round,
                                meta: make_meta(ds),
                            });
                            CoreActionV2::PlayCard {
                                hand_idx,
                                targets,
                                target_len,
                                used_dice,
                            }
                        }
                        Some(LegalActionV2::ElementalTuning {
                            hand_idx,
                            card_def_idx,
                            target_dice,
                            allow_tuning_any_dice,
                            cost,
                            ..
                        }) => {
                            let p = &self.state.players[(who & 1) as usize];
                            let burn_die = match action {
                                Action::ElementalTuning { burn_die, .. }
                                    if burn_die != crate::types::DiceType::Unspecified =>
                                {
                                    DiceKind::from_u8(burn_die as u8)
                                }
                                _ => {
                                    let single_used_die = used_dice
                                        .filter(|pool| pool.total() == 1)
                                        .and_then(|pool| {
                                            (0..8usize).find_map(|lane| {
                                                (pool.count_lane(lane) == 1).then_some(
                                                    if lane == 0 {
                                                        DiceKind::OmniOrAligned
                                                    } else {
                                                        DiceKind::from_u8(lane as u8)
                                                    },
                                                )
                                            })
                                        });
                                    if let Some(dk) = single_used_die {
                                        dk
                                    } else {
                                        let useful = p.useful_elem_mask(reg);
                                        let active_elem_mask = p
                                            .active_slot()
                                            .map(|s| {
                                                let cdef = &reg.characters
                                                    [p.characters[s].def_idx as usize];
                                                let e = tag_bit::element_from_tags(cdef.tags) as u8;
                                                if (1..=7).contains(&e) { 1u8 << e } else { 0 }
                                            })
                                            .unwrap_or(0);
                                        super::game::pick_auto_tuning_die(
                                            p.dice,
                                            target_dice,
                                            allow_tuning_any_dice,
                                            useful,
                                            active_elem_mask,
                                        )
                                        .unwrap_or(DiceKind::Void)
                                    }
                                }
                            };
                            let ds = cost.dice_total();
                            self.history.push_front(HistoryEntry {
                                kind: history_kind::ELEMENTAL_TUNING,
                                actor: who,
                                def_idx: card_def_idx,
                                param: target_dice as u8,
                                dice_spent: ds,
                                round: pre_round,
                                meta: make_meta(ds),
                            });
                            CoreActionV2::ElementalTuning { hand_idx, burn_die }
                        }
                        Some(LegalActionV2::SwitchActive {
                            target_slot,
                            char_def_idx,
                            cost,
                            ..
                        }) => {
                            let ds = cost.dice_total();
                            self.history.push_front(HistoryEntry {
                                kind: history_kind::SWITCH_ACTIVE,
                                actor: who,
                                def_idx: char_def_idx,
                                param: target_slot,
                                dice_spent: ds,
                                round: pre_round,
                                meta: make_meta(ds),
                            });
                            CoreActionV2::SwitchActive {
                                slot: target_slot,
                                used_dice,
                            }
                        }
                        _ => {
                            self.history.push_front(HistoryEntry {
                                kind: history_kind::DECLARE_END,
                                actor: who,
                                def_idx: INVALID_DEF,
                                param: 0,
                                dice_spent: 0,
                                round: pre_round,
                                meta: make_meta(0),
                            });
                            CoreActionV2::DeclareEnd
                        }
                    }
                }
            }
        };

        if matches!(self.state.waiting, WaitingV2::Action { .. })
            && !matches!(core_action, CoreActionV2::DeclareEnd)
        {
            self.in_action_window = true;
            self.state.opp_pub.action_caused_ko = false;
        }
        let res = self.step_with_nums(reg, nums, core_action);
        self.flush_action_caused_ko();
        debug_assert!(res.is_ok(), "step_rl internal error: {res:?}");
        if res.is_err() && matches!(self.state.waiting, WaitingV2::Action { .. }) {
            let _ = self.step_with_nums(reg, nums, CoreActionV2::DeclareEnd);
        }
        StepOutcome {
            terminal: self.state.is_terminal(),
            winner: self.state.winner,
        }
    }

    /// Determinize hidden opponent information (opponent hand + pile order) consistent with
    /// public information from `observer`'s perspective for SO-ISMCTS rollouts.
    pub fn determinize_for_observer(&mut self, observer: u8, rng: &mut MinStdRng) {
        let opp = ((observer & 1) ^ 1) as usize;
        let p = &mut self.state.players[opp];
        let hand_n = p.hands.len();
        let pile_n = p.pile.len();
        let total = hand_n + pile_n;
        if total > 1 {
            // Preserve cards that host attachments in their zone so attached UIDs never teleport.
            let mut pool = [super::state::CardInst::default(); MAX_HANDS + MAX_PILE];
            let mut pool_n = 0usize;
            let mut hand_attached = [false; MAX_HANDS];
            let mut pile_attached = [false; MAX_PILE];
            for (i, &c) in p.hands.as_slice().iter().enumerate() {
                let has_att = p.attachments.iter().any(|a| a.host_uid == c.uid);
                let pinned = has_att || c.is_revealed;
                hand_attached[i] = pinned;
                if !pinned {
                    pool[pool_n] = c;
                    pool_n += 1;
                }
            }
            for (i, &c) in p.pile.as_slice().iter().enumerate() {
                let has_att = p.attachments.iter().any(|a| a.host_uid == c.uid);
                pile_attached[i] = has_att;
                if !has_att {
                    pool[pool_n] = c;
                    pool_n += 1;
                }
            }
            for i in (1..pool_n).rev() {
                let j = rng.next_bound(i + 1);
                pool.swap(i, j);
            }
            let mut cursor = 0usize;
            for (i, slot) in p.hands.as_mut_slice().iter_mut().enumerate() {
                if !hand_attached[i] {
                    *slot = pool[cursor];
                    cursor += 1;
                }
            }
            for (i, slot) in p.pile.as_mut_slice().iter_mut().enumerate() {
                if !pile_attached[i] {
                    *slot = pool[cursor];
                    cursor += 1;
                }
            }
            p.listen_dirty = true;
        }
        // Also randomize own pile order (hidden to both players) and reseed RNG
        let my_p = &mut self.state.players[(observer & 1) as usize];
        let my_pile = my_p.pile.as_mut_slice();
        for i in (1..my_pile.len()).rev() {
            let j = rng.next_bound(i + 1);
            my_pile.swap(i, j);
        }
        self.state.rng = super::state::RngV2::new_exact(rng.next_u32().max(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::events::{DamageSetV2, EventBatchV2, QueuedEventV2};
    use crate::v2::generated::registry::REGISTRY_V2;
    use crate::v2::query_rt::recent_opp_from;
    use crate::v2::resolver::ContStack;
    use crate::v2::state::{GameConfigV2, PlayerStateV2};

    #[test]
    fn recent_opp_from_matches_upstream_both_layouts() {
        let reg = &REGISTRY_V2;
        let p0_chars = [1301, 1103, 1501]; // Diluc, Kaeya, Sucrose
        let p1_chars = [1201, 1401, 1601]; // Barbara, Fischl, Ningguang
        let cards = [332001u32; 30];
        let mut game = GameV2::new_game(
            reg,
            p0_chars,
            &cards,
            p1_chars,
            &cards,
            GameConfigV2::default(),
            42,
        )
        .expect("new_game");

        let p0_uids = [
            game.state.players[0].characters[0].uid,
            game.state.players[0].characters[1].uid,
            game.state.players[0].characters[2].uid,
        ];
        let p1_uids = [
            game.state.players[1].characters[0].uid,
            game.state.players[1].characters[1].uid,
            game.state.players[1].characters[2].uid,
        ];

        // Exact Layout 1 from `query_recent_opp_from.test.tsx`:
        // opp: [alive (expected), alive, dead], my: [alive, alive, alive (active)]
        // Circular distance puts (opp[0], 3) ahead of (opp[1], 1) on tie |3-2| == |1-2| == 1!
        game.state.players[0].active_char_uid = p0_uids[2];
        game.state.players[1].characters[0].alive = true;
        game.state.players[1].characters[1].alive = true;
        game.state.players[1].characters[2].alive = false;
        assert_eq!(
            recent_opp_from(&game.state, p0_uids[2]).as_slice(),
            &[p1_uids[0]]
        );

        // Exact Layout 2 from `query_recent_opp_from.test.tsx`:
        // opp: [dead, alive (active), alive (expected)], my: [dead, alive, alive (active)]
        game.state.players[0].characters[0].alive = false;
        game.state.players[0].active_char_uid = p0_uids[2];
        game.state.players[1].characters[0].alive = false;
        game.state.players[1].characters[1].alive = true;
        game.state.players[1].characters[2].alive = true;
        game.state.players[1].active_char_uid = p1_uids[1];
        assert_eq!(
            recent_opp_from(&game.state, p0_uids[2]).as_slice(),
            &[p1_uids[2]]
        );
    }

    #[test]
    fn v2_struct_sizes_and_rl_rollout_smoke() {
        eprintln!(
            "v2 sizes: GameV2={} B | GameStateV2={} B | PlayerStateV2={} B | ContStack={} B | EventBatchV2={} B | QueuedEventV2={} B | DamageSetV2={} B",
            core::mem::size_of::<GameV2>(),
            core::mem::size_of::<GameStateV2>(),
            core::mem::size_of::<PlayerStateV2>(),
            core::mem::size_of::<ContStack>(),
            core::mem::size_of::<EventBatchV2>(),
            core::mem::size_of::<QueuedEventV2>(),
            core::mem::size_of::<DamageSetV2>(),
        );

        let reg = &REGISTRY_V2;
        let p0_chars = [1301, 1103, 1501];
        let p1_chars = [1201, 1401, 1601];
        let cards = [332001u32; 30];
        let mut rng = MinStdRng::new(12345);
        for g in 0..5u32 {
            let mut game = GameV2::new_game(
                reg,
                p0_chars,
                &cards,
                p1_chars,
                &cards,
                GameConfigV2::default(),
                g + 1,
            )
            .expect("new_game");
            let mut steps = 0usize;
            while !game.state.is_terminal() && steps < 400 {
                let bits = game.legal_action_bits(reg);
                assert_ne!(bits, 0, "non-terminal game must have >= 1 legal RL action");
                let count = bits.count_ones() as usize;
                let mut k = rng.next_bound(count);
                let mut chosen = IDX_DECLARE_END;
                for idx in 0..ACTION_SPACE_SIZE {
                    if ((bits >> idx) & 1) != 0 {
                        if k == 0 {
                            chosen = idx;
                            break;
                        }
                        k -= 1;
                    }
                }
                let act = Action::from_index(chosen, game.state.waiting.is_choose_active())
                    .expect("valid RL action");
                game.step_rl(reg, act);
                steps += 1;
            }
            assert!(
                game.state.is_terminal(),
                "game {g} did not finish in 400 steps"
            );
        }
    }

    #[test]
    fn resolve_single_rl_action_matches_legal_actions_into_exact() {
        let reg = &REGISTRY_V2;
        let pool = crate::deck_pool::DeckPool::from_file(
            reg,
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../decks/meta.toml"
            )),
        )
        .expect("meta.toml");
        let mut rng = MinStdRng::new(20261223);
        let mut action_states_checked = 0usize;
        let mut legal_buf = FixedVec::<LegalActionV2, 128>::new();
        for g in 0..40usize {
            let d0 = &pool.decks[g % pool.decks.len()];
            let d1 = &pool.decks[(g + 3) % pool.decks.len()];
            let mut game = GameV2::new_game(
                reg,
                d0.characters,
                &d0.cards,
                d1.characters,
                &d1.cards,
                GameConfigV2::default(),
                (g as u32) + 101,
            )
            .expect("new_game");
            let mut steps = 0usize;
            while !game.state.is_terminal() && steps < 300 {
                if let WaitingV2::Action { who } = game.state.waiting {
                    game.legal_actions_into(reg, &mut legal_buf);
                    let mut checked_any = false;
                    for idx in 0..ACTION_SPACE_SIZE {
                        let via_scan = select_rl_legal_action(
                            reg,
                            &game.state,
                            who,
                            legal_buf.as_slice(),
                            idx,
                            0,
                        );
                        let via_direct = game.resolve_single_rl_action(reg, who, idx);
                        assert_eq!(
                            via_direct, via_scan,
                            "mismatch at game={g} step={steps} who={who} idx={idx}"
                        );
                        checked_any = true;
                    }
                    if checked_any {
                        action_states_checked += 1;
                    }
                    // Also check clone_into == full state copy.
                    let mut cloned = game;
                    cloned.state.players[0].hands.clear();
                    game.clone_into(&mut cloned);
                    assert_eq!(cloned.state, game.state);
                    assert_eq!(cloned.history, game.history);
                }
                let bits = game.legal_action_bits(reg);
                let count = bits.count_ones() as usize;
                let mut k = rng.next_bound(count.max(1));
                let mut chosen = IDX_DECLARE_END;
                for idx in 0..ACTION_SPACE_SIZE {
                    if ((bits >> idx) & 1) != 0 {
                        if k == 0 {
                            chosen = idx;
                            break;
                        }
                        k -= 1;
                    }
                }
                let act = Action::from_index(chosen, game.state.waiting.is_choose_active())
                    .expect("valid RL action");
                game.step_rl(reg, act);
                steps += 1;
            }
        }
        assert!(
            action_states_checked >= 1000,
            "expected >= 1000 action states, got {action_states_checked}"
        );
    }
}
