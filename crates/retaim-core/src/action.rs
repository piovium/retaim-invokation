// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compact `Action` representation and unified AI action-index bijection.
//!
//! Action index layout (`ACTION_SPACE_SIZE = 110`):
//! - `0..3`:     ChooseActive(0..3) / SwitchActive(0..3) / DefeatedSwitch(0..3)
//! - `3..7`:     UseSkill(slot 0..4) — active character's 0..4 innate visible skills
//! - `7..47`:    PlayCard(hand_idx 0..10, target_slot 0..4)  [index = 7 + hand_idx * 4 + target_slot]
//! - `47..57`:   ElementalTuning(hand_idx 0..10) — automatically spends canonical worst non-matching die
//! - `57`:       DeclareEnd
//! - `58..90`:   SwitchHands(5-bit mask 0..32)
//! - `90..104`:  RerollPreset(0..14) — compact structured dice keep/reroll presets for RL:
//!   0=keep all, 1=keep active elem only, 2=keep team elems, 3=keep pairs(>=2) & team,
//!   4=keep active + slot0, 5=keep active + slot1, 6=keep active + slot2,
//!   7..14=keep single element idx (0..7)
//! - `104..109`: SelectChoice(0..5) — SelectCard (up to 5 candidates) / SelectOption (up to 3 options)
//! - `109`:      UseSkill(4) — equipped Technique skill (dedicated slot, zero collision on 4-skill chars)

use crate::fixed_vec::FixedVec;
use crate::types::DiceType;

pub const ACTION_SPACE_SIZE: usize = 110;
pub const MAX_LEGAL_ACTIONS: usize = 64;

pub const IDX_SWITCH_BASE: usize = 0;
pub const IDX_SKILL_BASE: usize = 3;
pub const IDX_PLAY_BASE: usize = 7;
pub const IDX_TUNE_BASE: usize = 47;
pub const IDX_DECLARE_END: usize = 57;
pub const IDX_MULLIGAN_BASE: usize = 58;
pub const IDX_REROLL_BASE: usize = 90;
pub const IDX_SELECT_BASE: usize = 104;
pub const IDX_TECHNIQUE: usize = 109;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Action {
    ChooseActive(u8),
    SwitchHands(u8),
    /// Bitmask of kept elements (0..7 = Cryo..Dendro; Omni always kept).
    RerollKeepMask(u8),
    /// Structured reroll preset index 0..14 (used by RL action space).
    RerollPreset(u8),
    /// `0..4` = active character innate skill slot; `4` = equipped Technique.
    UseSkill(u8),
    PlayCard {
        hand_idx: u8,
        /// 0 = no target / self, 1..=3 = character/entity slot 0..=2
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
            } if hand_idx < 10 && target_slot < 4 => {
                Some(IDX_PLAY_BASE + (hand_idx as usize) * 4 + (target_slot as usize))
            }
            Action::ElementalTuning { hand_idx, .. } if hand_idx < 10 => {
                Some(IDX_TUNE_BASE + hand_idx as usize)
            }
            Action::DeclareEnd => Some(IDX_DECLARE_END),
            Action::SwitchHands(mask) if mask < 32 => Some(IDX_MULLIGAN_BASE + mask as usize),
            Action::RerollPreset(p) if p < 14 => Some(IDX_REROLL_BASE + p as usize),
            Action::SelectChoice(c) if c < 5 => Some(IDX_SELECT_BASE + c as usize),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_index(idx: usize, is_choose_active: bool) -> Option<Self> {
        match idx {
            0..=2 => Some(if is_choose_active {
                Action::ChooseActive((idx - IDX_SWITCH_BASE) as u8)
            } else {
                Action::SwitchActive((idx - IDX_SWITCH_BASE) as u8)
            }),
            3..=6 => Some(Action::UseSkill((idx - IDX_SKILL_BASE) as u8)),
            7..=46 => {
                let rel = idx - IDX_PLAY_BASE;
                Some(Action::PlayCard {
                    hand_idx: (rel / 4) as u8,
                    target_slot: (rel % 4) as u8,
                })
            }
            47..=56 => Some(Action::ElementalTuning {
                hand_idx: (idx - IDX_TUNE_BASE) as u8,
                burn_die: DiceType::Unspecified,
            }),
            IDX_DECLARE_END => Some(Action::DeclareEnd),
            58..=89 => Some(Action::SwitchHands((idx - IDX_MULLIGAN_BASE) as u8)),
            90..=103 => Some(Action::RerollPreset((idx - IDX_REROLL_BASE) as u8)),
            104..=108 => Some(Action::SelectChoice((idx - IDX_SELECT_BASE) as u8)),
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
            if idx < 3 {
                assert_eq!(act_choose, Action::ChooseActive(idx as u8));
                assert_eq!(act_switch, Action::SwitchActive(idx as u8));
            } else {
                assert_eq!(act_choose, act_switch);
            }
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
        assert_eq!(Action::SwitchHands(32).to_index(), None);
        assert_eq!(Action::RerollPreset(14).to_index(), None);
        assert_eq!(Action::RerollKeepMask(0x7F).to_index(), None);
    }
}
