// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compact `Action` representation and unified AI action-index bijection.
//!
//! Action index layout (`ACTION_SPACE_SIZE = 122`):
//! - `0..3`:     ChooseActive(0..3) / SwitchActive(0..3) / DefeatedSwitch(0..3)
//! - `3..7`:     UseSkill(slot 0..4) — active character's 0..4 innate visible skills
//! - `7..57`:    PlayCard(hand_idx 0..10, target_slot 0..5)  [index = 7 + hand_idx * 5 + target_slot]
//! - `57..67`:   ElementalTuning(hand_idx 0..10) — automatically spends canonical worst non-matching die
//! - `67`:       DeclareEnd
//! - `68..100`:  SwitchHands(5-bit mask 0..32)
//! - `100..116`: RerollPreset(0..16) — compact structured dice keep/reroll presets for RL:
//!   0=keep all, 1=keep active elem only, 2=keep team elems, 3=keep pairs(>=2) & team,
//!   4=keep active + slot0, 5=keep active + slot1, 6=keep active + slot2,
//!   7..14=keep single element idx (0..7), 14=reroll all non-Omni dice,
//!   15=keep alive non-active (standby) character elements
//! - `116..121`: SelectChoice(0..5) — SelectCard (up to 5 candidates) / SelectOption (up to 3 options)
//! - `121`:      UseSkill(4) — equipped Technique skill (dedicated slot, zero collision on 4-skill chars)

use crate::fixed_vec::FixedVec;
use crate::types::DiceType;

pub const ACTION_SPACE_SIZE: usize = 122;
pub const MAX_LEGAL_ACTIONS: usize = 80;
pub const PLAY_TARGETS_PER_CARD: usize = 5;
pub const NUM_REROLL_PRESETS: usize = 16;

pub const IDX_SWITCH_BASE: usize = 0;
pub const IDX_SKILL_BASE: usize = 3;
pub const IDX_PLAY_BASE: usize = 7;
pub const IDX_TUNE_BASE: usize = 57;
pub const IDX_DECLARE_END: usize = 67;
pub const IDX_MULLIGAN_BASE: usize = 68;
pub const IDX_REROLL_BASE: usize = 100;
pub const IDX_SELECT_BASE: usize = 116;
pub const IDX_TECHNIQUE: usize = 121;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Action {
    ChooseActive(u8),
    SwitchHands(u8),
    /// Bitmask of kept elements (0..7 = Cryo..Dendro; Omni always kept).
    RerollKeepMask(u8),
    /// Structured reroll preset index 0..16 (used by RL action space).
    RerollPreset(u8),
    /// `0..4` = active character innate skill slot; `4` = equipped Technique.
    UseSkill(u8),
    PlayCard {
        hand_idx: u8,
        /// 0 = no target / self, 1..=3 = character slot 0..=2, 1..=4 = support/summon slot 0..=3
        target_slot: u8,
    },
    ElementalTuning {
        hand_idx: u8,
        /// Specific die to burn (DiceType::Unspecified = engine picks canonical worst die)
        burn_die: DiceType,
    },
    SwitchActive(u8),
    #[default]
    DeclareEnd,
    /// Candidate/option choice `0..5` during `SelectCard` or `SelectOption` prompts.
    SelectChoice(u8),
}

impl Action {
    /// Map action to unified fixed discrete index `0..ACTION_SPACE_SIZE` for RL policy heads.
    #[inline]
    pub const fn to_index(self) -> Option<usize> {
        match self {
            Action::ChooseActive(c) | Action::SwitchActive(c) if c < 3 => {
                Some(IDX_SWITCH_BASE + c as usize)
            }
            Action::UseSkill(s) if s < 4 => Some(IDX_SKILL_BASE + s as usize),
            Action::UseSkill(4) => Some(IDX_TECHNIQUE),
            Action::PlayCard {
                hand_idx,
                target_slot,
            } if hand_idx < 10 && (target_slot as usize) < PLAY_TARGETS_PER_CARD => Some(
                IDX_PLAY_BASE
                    + (hand_idx as usize) * PLAY_TARGETS_PER_CARD
                    + (target_slot as usize),
            ),
            Action::ElementalTuning { hand_idx, .. } if hand_idx < 10 => {
                Some(IDX_TUNE_BASE + hand_idx as usize)
            }
            Action::DeclareEnd => Some(IDX_DECLARE_END),
            Action::SwitchHands(mask) if mask < 32 => Some(IDX_MULLIGAN_BASE + mask as usize),
            Action::RerollPreset(p) if (p as usize) < NUM_REROLL_PRESETS => {
                Some(IDX_REROLL_BASE + p as usize)
            }
            Action::SelectChoice(c) if c < 5 => Some(IDX_SELECT_BASE + c as usize),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_index(idx: usize, is_choose_active: bool) -> Option<Self> {
        const SWITCH_END: usize = IDX_SKILL_BASE - 1;
        const SKILL_END: usize = IDX_PLAY_BASE - 1;
        const PLAY_END: usize = IDX_TUNE_BASE - 1;
        const TUNE_END: usize = IDX_DECLARE_END - 1;
        const MULLIGAN_END: usize = IDX_REROLL_BASE - 1;
        const REROLL_END: usize = IDX_SELECT_BASE - 1;
        const SELECT_END: usize = IDX_TECHNIQUE - 1;
        match idx {
            IDX_SWITCH_BASE..=SWITCH_END => Some(if is_choose_active {
                Action::ChooseActive((idx - IDX_SWITCH_BASE) as u8)
            } else {
                Action::SwitchActive((idx - IDX_SWITCH_BASE) as u8)
            }),
            IDX_SKILL_BASE..=SKILL_END => Some(Action::UseSkill((idx - IDX_SKILL_BASE) as u8)),
            IDX_PLAY_BASE..=PLAY_END => {
                let rel = idx - IDX_PLAY_BASE;
                Some(Action::PlayCard {
                    hand_idx: (rel / PLAY_TARGETS_PER_CARD) as u8,
                    target_slot: (rel % PLAY_TARGETS_PER_CARD) as u8,
                })
            }
            IDX_TUNE_BASE..=TUNE_END => Some(Action::ElementalTuning {
                hand_idx: (idx - IDX_TUNE_BASE) as u8,
                burn_die: DiceType::Unspecified,
            }),
            IDX_DECLARE_END => Some(Action::DeclareEnd),
            IDX_MULLIGAN_BASE..=MULLIGAN_END => {
                Some(Action::SwitchHands((idx - IDX_MULLIGAN_BASE) as u8))
            }
            IDX_REROLL_BASE..=REROLL_END => {
                Some(Action::RerollPreset((idx - IDX_REROLL_BASE) as u8))
            }
            IDX_SELECT_BASE..=SELECT_END => {
                Some(Action::SelectChoice((idx - IDX_SELECT_BASE) as u8))
            }
            IDX_TECHNIQUE => Some(Action::UseSkill(4)),
            _ => None,
        }
    }
}

pub type ActionBuf = FixedVec<Action, MAX_LEGAL_ACTIONS>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_index_exhaustive_bijection_and_bounds() {
        for idx in 0..ACTION_SPACE_SIZE {
            let act_choose = Action::from_index(idx, true).expect("valid index (choose=true)");
            assert_eq!(act_choose.to_index(), Some(idx));
            let act_switch = Action::from_index(idx, false).expect("valid index (choose=false)");
            assert_eq!(act_switch.to_index(), Some(idx));
            if idx < IDX_SKILL_BASE {
                assert_eq!(act_choose, Action::ChooseActive(idx as u8));
                assert_eq!(act_switch, Action::SwitchActive(idx as u8));
            } else {
                assert_eq!(act_choose, act_switch);
            }
        }
        for hand_idx in 0..10u8 {
            for target_slot in 0..PLAY_TARGETS_PER_CARD as u8 {
                let act = Action::PlayCard {
                    hand_idx,
                    target_slot,
                };
                let expected = IDX_PLAY_BASE
                    + (hand_idx as usize) * PLAY_TARGETS_PER_CARD
                    + (target_slot as usize);
                assert_eq!(act.to_index(), Some(expected));
                assert_eq!(Action::from_index(expected, false), Some(act));
            }
            assert_eq!(
                Action::PlayCard {
                    hand_idx,
                    target_slot: PLAY_TARGETS_PER_CARD as u8,
                }
                .to_index(),
                None
            );
        }
        for preset in 0..NUM_REROLL_PRESETS as u8 {
            let act = Action::RerollPreset(preset);
            let expected = IDX_REROLL_BASE + preset as usize;
            assert_eq!(act.to_index(), Some(expected));
            assert_eq!(Action::from_index(expected, false), Some(act));
        }
        assert_eq!(Action::UseSkill(4).to_index(), Some(IDX_TECHNIQUE));
        assert_eq!(
            Action::from_index(IDX_TECHNIQUE, false),
            Some(Action::UseSkill(4))
        );
        assert_eq!(Action::from_index(ACTION_SPACE_SIZE, false), None);
        assert_eq!(Action::from_index(usize::MAX, true), None);
        assert_eq!(Action::ChooseActive(3).to_index(), None);
        assert_eq!(Action::UseSkill(5).to_index(), None);
        assert_eq!(
            Action::PlayCard {
                hand_idx: 10,
                target_slot: 0
            }
            .to_index(),
            None
        );
        assert_eq!(
            Action::ElementalTuning {
                hand_idx: 10,
                burn_die: DiceType::Unspecified
            }
            .to_index(),
            None
        );
        assert_eq!(Action::SwitchHands(32).to_index(), None);
        assert_eq!(
            Action::RerollPreset(NUM_REROLL_PRESETS as u8).to_index(),
            None
        );
        assert_eq!(Action::SelectChoice(5).to_index(), None);
        assert_eq!(Action::RerollKeepMask(0x7F).to_index(), None);
    }
}
