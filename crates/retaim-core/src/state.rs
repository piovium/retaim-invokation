// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-allocation `#[derive(Clone, Copy)]` GameState with explicit decision state machine.
//!
//! Cloning the entire match state for MCTS/Expectimax is a single flat `memcpy` (~1 KB, <= 16 cache lines).

use crate::dice::DicePool;
use crate::fixed_vec::FixedVec;
use crate::rng::MinStdRng;
use crate::types::{Aura, DefIdx, INVALID_DEF, LunarFlags, Phase, PlungingStatus, SkillType};

pub const MAX_CHARS: usize = 3;
pub const MAX_HANDS: usize = 10;
pub const MAX_PILE: usize = 34;
pub const MAX_SUMMONS: usize = 4;
pub const MAX_SUPPORTS: usize = 4;
pub const MAX_CHAR_STATUSES: usize = 8;
pub const MAX_COMBAT_STATUSES: usize = 8;
pub const MAX_ROUNDS: u8 = 15;
pub const MAX_HISTORY: usize = 8;
/// Sentinel player index meaning "no player / draw / empty slot".
pub const NO_PLAYER: u8 = 255;
/// Sentinel usage count meaning "unlimited / infinite usage".
pub const INFINITE_USAGE: u8 = 255;

/// Compact 2-byte pile entry encoding a 15-bit card `DefIdx` plus bit 15 (`not_initial`).
/// Guarantees `not_initial` stays attached across all `MAX_PILE = 34` slots during `remove`, `rotate`, and `shuffle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PileCard(u16);

impl PileCard {
    const NOT_INITIAL_BIT: u16 = 0x8000;
    const DEF_MASK: u16 = 0x7FFF;

    #[inline(always)]
    pub const fn initial(def_idx: DefIdx) -> Self {
        debug_assert!(def_idx <= Self::DEF_MASK);
        Self(def_idx & Self::DEF_MASK)
    }

    #[inline(always)]
    pub const fn generated(def_idx: DefIdx) -> Self {
        debug_assert!(def_idx <= Self::DEF_MASK);
        Self((def_idx & Self::DEF_MASK) | Self::NOT_INITIAL_BIT)
    }

    #[inline(always)]
    pub const fn new(def_idx: DefIdx, not_initial: bool) -> Self {
        if not_initial {
            Self::generated(def_idx)
        } else {
            Self::initial(def_idx)
        }
    }

    #[inline(always)]
    pub const fn def_idx(self) -> DefIdx {
        self.0 & Self::DEF_MASK
    }

    #[inline(always)]
    pub const fn not_initial(self) -> bool {
        (self.0 & Self::NOT_INITIAL_BIT) != 0
    }
}

/// Observable action kinds stored in the `GameState` history ring buffer.
pub mod history_kind {
    pub const NONE: u8 = 0;
    pub const USE_SKILL: u8 = 1;
    pub const PLAY_CARD: u8 = 2;
    pub const SWITCH_ACTIVE: u8 = 3;
    pub const ELEMENTAL_TUNING: u8 = 4;
    pub const DECLARE_END: u8 = 5;
}

/// Compact 6-byte record of an observable match action for history-aware Transformer modeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryEntry {
    /// Acting player (0 or 1), or 255 for empty slot.
    pub who: u8,
    /// See `history_kind::*`.
    pub kind: u8,
    /// Round number when executed.
    pub round: u8,
    /// Extra metadata: dice spent or target slot.
    pub meta: u8,
    /// Entity DefIdx (skill_idx for UseSkill, card_idx for PlayCard, char_def_idx for SwitchActive).
    pub def_idx: DefIdx,
}

impl Default for HistoryEntry {
    #[inline(always)]
    fn default() -> Self {
        Self {
            who: 255,
            kind: history_kind::NONE,
            round: 0,
            meta: 0,
            def_idx: INVALID_DEF,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct StatusInst {
    pub def_idx: DefIdx,
    pub usage: u8,
    pub round_used: u8,
    pub duration: u8,
    pub counter: i8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SummonInst {
    pub def_idx: DefIdx,
    pub usage: u8,
    pub round_used: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SupportInst {
    pub def_idx: DefIdx,
    pub usage: u8,
    pub round_used: u8,
    pub counter: u8,
}

/// High bit of `HandCard::conductive` indicates `NoTuningAllowed` (attachment 207 / `disableTuning`).
pub const NO_TUNING_BIT: u8 = 0x80;
/// Bit 6 of `HandCard::conductive` indicates the card was created/generated (not in initial pile).
pub const NOT_IN_INITIAL_PILE_BIT: u8 = 0x40;
/// Lower 6 bits of `HandCard::conductive` store Conductive (204) piercing layer count.
pub const CONDUCTIVE_MASK: u8 = 0x3F;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HandCard {
    pub def_idx: DefIdx,
    /// Temporary cost modifier from attachments (signed: -1 means 1 less dice).
    pub cost_delta: i8,
    /// Conductive attachment layers (`& CONDUCTIVE_MASK`) + `NO_TUNING_BIT` flag.
    pub conductive: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CharacterState {
    pub def_idx: DefIdx,
    pub hp: i8,
    pub max_hp: i8,
    pub energy: u8,
    pub max_energy: u8,
    pub aura: Aura,
    pub alive: bool,
    pub satiated: bool,
    pub technique_usage: u8,
    pub weapon_idx: DefIdx,
    pub artifact_idx: DefIdx,
    pub talent_idx: DefIdx,
    pub technique_idx: DefIdx,
    pub weapon_round_used: u8,
    pub artifact_round_used: u8,
    pub artifact_match_used: u8,
    pub talent_round_used: u8,
    pub elem_skill_used_round: u8,
    pub special_energy: u8,
    pub statuses: FixedVec<StatusInst, MAX_CHAR_STATUSES>,
}

impl CharacterState {
    #[inline(always)]
    pub const fn is_alive(&self) -> bool {
        self.alive && self.hp > 0
    }
}

pub mod special_flag {
    pub const NONE: u32 = 0;
    pub const HAS_DILUC_TALENT: u32 = 1 << 0;
    pub const HAS_SEVENPHASE_FLASH: u32 = 1 << 1;
    pub const HAS_ALBEDO_TALENT: u32 = 1 << 2;
    pub const HAS_SOLAR_ISOTOMA: u32 = 1 << 3;
    pub const HAS_GLADIATOR: u32 = 1 << 4;
    pub const HAS_EXPLOSIVE_SPARK: u32 = 1 << 5;
    pub const HAS_ANCIENT_COURTYARD: u32 = 1 << 6;
    pub const HAS_FLOATING_DREAMS: u32 = 1 << 7;
    pub const HAS_VETERANS_VISAGE: u32 = 1 << 8;
    pub const HAS_FLINS: u32 = 1 << 9;
    pub const HAS_COLUMBINA_TALENT: u32 = 1 << 10;
    pub const HAS_JADE_CHAMBER: u32 = 1 << 11;
    pub const HAS_ARTIFACT_ROUND_START: u32 = 1 << 12;
    pub const HAS_BOUNTIFUL_CORE: u32 = 1 << 13;
    pub const HAS_GAMBLERS: u32 = 1 << 14;
    pub const HAS_HAND_CONDUCTIVE: u32 = 1 << 15;
    pub const HAS_MUTUAL_MENTORSHIP: u32 = 1 << 16;
    pub const HAS_AYAKA: u32 = 1 << 17;
    pub const HAS_FROZEN_OR_DISABLE: u32 = 1 << 18;
    pub const HAS_PREPARED_SKILL: u32 = 1 << 19;
    pub const HAS_GOLDEN_TROUPE: u32 = 1 << 20;
    pub const HAS_CITLALI_ITZPAPA: u32 = 1 << 21;
    pub const HAS_GILDED_DREAMS: u32 = 1 << 22;
    pub const HAS_CONDUCTORS_TOP_HAT: u32 = 1 << 23;
    pub const HAS_NEFER: u32 = 1 << 24;
    pub const HAS_SKIRK: u32 = 1 << 25;
    pub const HAS_MAVUIKA: u32 = 1 << 26;
    pub const HAS_FLAMES_OF_WAR: u32 = 1 << 27;
    pub const HAS_MAMERE: u32 = 1 << 28;
    pub const HAS_ESCOFFIER_MEK: u32 = 1 << 29;
    pub const HAS_INEFFA: u32 = 1 << 30;
    pub const HAS_SEIRAI_ISLAND: u32 = 1 << 31;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PlayerState {
    pub characters: [CharacterState; MAX_CHARS],
    pub active_idx: u8,
    pub dice: DicePool,
    pub hands: FixedVec<HandCard, MAX_HANDS>,
    /// Lazy pile: stores compact 2-byte `PileCard` (15-bit `DefIdx` + `not_initial` bit).
    pub pile: FixedVec<PileCard, MAX_PILE>,
    pub summons: FixedVec<SummonInst, MAX_SUMMONS>,
    pub supports: FixedVec<SupportInst, MAX_SUPPORTS>,
    pub combat_statuses: FixedVec<StatusInst, MAX_COMBAT_STATUSES>,
    pub declared_end: bool,
    pub legend_used: bool,
    pub can_charged: bool,
    pub plunging: PlungingStatus,
    pub mona_passive_used: bool,
    pub lunar_flags: LunarFlags,
    /// Packed byte: bits 0..3 = `initial_talent_kinds` (0..=7), bit 3 = `has_defeated_this_round`,
    /// bits 4..8 = signed 4-bit `pile_top_cost_delta` (-8..=+7).
    pub misc_packed: u8,
    /// Cached bitmask of special board/hand effects for 1-cycle fast-path short-circuiting.
    pub special_flags: u32,
    /// Cached bitmask of all events subscribed by this player's active board entities.
    pub listen_mask: u64,
    /// Stored `def_idx + 1` (0 = empty) of up to 3 hand cards discarded by `TheReturn` (`300012`).
    pub the_return_cards: [DefIdx; 3],
}

impl PlayerState {
    #[inline(always)]
    pub const fn initial_talent_kinds(&self) -> u8 {
        self.misc_packed & 0x07
    }

    #[inline(always)]
    pub fn set_initial_talent_kinds(&mut self, n: u8) {
        self.misc_packed = (self.misc_packed & !0x07) | (n.min(7) & 0x07);
    }

    #[inline(always)]
    pub const fn has_defeated_this_round(&self) -> bool {
        (self.misc_packed & 0x08) != 0
    }

    #[inline(always)]
    pub fn set_has_defeated_this_round(&mut self, v: bool) {
        if v {
            self.misc_packed |= 0x08;
        } else {
            self.misc_packed &= !0x08;
        }
    }

    #[inline(always)]
    pub const fn pile_top_cost_delta(&self) -> i8 {
        (self.misc_packed as i8) >> 4
    }

    #[inline(always)]
    pub fn set_pile_top_cost_delta(&mut self, delta: i8) {
        let clamped = delta.clamp(-8, 7) as u8;
        self.misc_packed = (self.misc_packed & 0x0F) | (clamped << 4);
    }

    #[inline(always)]
    pub fn active(&self) -> &CharacterState {
        debug_assert!((self.active_idx as usize) < MAX_CHARS);
        &self.characters[self.active_idx as usize]
    }

    #[inline(always)]
    pub fn active_mut(&mut self) -> &mut CharacterState {
        debug_assert!((self.active_idx as usize) < MAX_CHARS);
        &mut self.characters[self.active_idx as usize]
    }

    #[inline]
    pub fn alive_count(&self) -> u8 {
        self.characters.iter().filter(|c| c.is_alive()).count() as u8
    }

    #[inline]
    pub fn next_alive_idx(&self, from: u8) -> Option<u8> {
        for offset in 1..=MAX_CHARS {
            let idx = ((from as usize) + offset) % MAX_CHARS;
            if self.characters[idx].is_alive() {
                return Some(idx as u8);
            }
        }
        None
    }

    #[inline]
    pub fn prev_alive_idx(&self, from: u8) -> Option<u8> {
        for offset in 1..=MAX_CHARS {
            let idx = ((from as usize) + MAX_CHARS - offset) % MAX_CHARS;
            if self.characters[idx].is_alive() {
                return Some(idx as u8);
            }
        }
        None
    }
}

/// Explicit pull-based decision state machine (no `async/await` stack frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitingFor {
    InitHands { who: u8 },
    InitActive { who: u8 },
    Reroll { who: u8, remaining: u8 },
    Action { who: u8 },
    DefeatedSwitch { who: u8, next_turn_after: u8 },
    GameOver,
}

impl WaitingFor {
    /// True when action indices `0..=2` map to `Action::ChooseActive` (initial or post-KO switch).
    #[inline(always)]
    pub const fn is_choose_active(self) -> bool {
        matches!(self, Self::InitActive { .. } | Self::DefeatedSwitch { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameConfig {
    pub always_omni: bool,
    pub max_rounds: u8,
    pub host_who: u8,
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            always_omni: false,
            max_rounds: MAX_ROUNDS,
            host_who: 0,
        }
    }
}

/// Deferred post-skill continuation (`gain_energy` + `on useSkill` triggers)
/// resumed right after `DefeatedSwitch` when a skill KOs the enemy active character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingPostSkill {
    pub caster: u8,
    pub caster_char_idx: u8,
    pub skill_type: SkillType,
    pub gain_energy: bool,
    pub was_charged: bool,
    pub was_plunging: bool,
    pub pre_combat_len: u8,
    pub skill_idx: DefIdx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameState {
    pub config: GameConfig,
    pub rng: MinStdRng,
    pub phase: Phase,
    pub round: u8,
    pub current_turn: u8,
    /// Who declared end first in this round (gains first turn next round). 255 = nobody yet.
    pub first_end_player: u8,
    /// Winner: 0, 1, or 255 for none / draw.
    pub winner: u8,
    pub waiting: WaitingFor,
    pub pending_post_skill: Option<PendingPostSkill>,
    /// Resume cursor when paused mid-End-Phase for `DefeatedSwitch`.
    pub end_phase_order_idx: u8,
    pub end_phase_summon_idx: u8,
    pub end_phase_summon_limit: u8,
    /// Snapshot of hand slots holding `Conductive` before End Phase begins (newly attached ones wait until next round).
    pub end_phase_cond_mask: [u16; 2],
    pub players: [PlayerState; 2],
    pub history: [HistoryEntry; MAX_HISTORY],
    pub history_head: u8,
    pub history_len: u8,
    /// Bitmask of elements involved in reactions during the current skill resolution (`1 << DamageType::*`).
    pub phase_reaction_mask: u8,
    /// Bitmask of players whose next action turn is skipped (`continueNextTurn`, e.g. FreshWindOfFreedom / Heizou).
    pub skip_next_turn_mask: u8,
    pub step_count: u16,
}

impl GameState {
    #[inline(always)]
    pub fn push_history(&mut self, who: u8, kind: u8, meta: u8, def_idx: DefIdx) {
        let idx = self.history_head as usize;
        self.history[idx] = HistoryEntry {
            who,
            kind,
            round: self.round,
            meta,
            def_idx,
        };
        self.history_head = ((idx + 1) & (MAX_HISTORY - 1)) as u8;
        if (self.history_len as usize) < MAX_HISTORY {
            self.history_len += 1;
        }
    }

    /// Fetch the `age`-th most recent history entry (`age = 0` is newest, up to `history_len - 1`).
    #[inline(always)]
    pub fn history_newest(&self, age: usize) -> Option<HistoryEntry> {
        if age >= self.history_len as usize {
            return None;
        }
        let idx = (self.history_head as usize + MAX_HISTORY - 1 - age) & (MAX_HISTORY - 1);
        Some(self.history[idx])
    }
    #[inline(always)]
    pub const fn is_terminal(&self) -> bool {
        matches!(self.waiting, WaitingFor::GameOver)
    }

    #[inline(always)]
    pub const fn current_actor(&self) -> Option<u8> {
        match self.waiting {
            WaitingFor::InitHands { who }
            | WaitingFor::InitActive { who }
            | WaitingFor::Reroll { who, .. }
            | WaitingFor::Action { who }
            | WaitingFor::DefeatedSwitch { who, .. } => Some(who),
            WaitingFor::GameOver => None,
        }
    }

    #[inline(always)]
    pub const fn winner_opt(&self) -> Option<u8> {
        if self.winner <= 1 {
            Some(self.winner)
        } else {
            None
        }
    }

    /// TigerStyle paired invariant check (debug builds & tests): verify state consistency across players.
    pub fn debug_assert_invariants(&self) {
        debug_assert!(self.current_turn <= 1);
        debug_assert!(self.first_end_player <= 1 || self.first_end_player == NO_PLAYER);
        debug_assert!(self.winner <= 1 || self.winner == NO_PLAYER);
        debug_assert!((self.history_head as usize) < MAX_HISTORY);
        debug_assert!((self.history_len as usize) <= MAX_HISTORY);
        for (pi, p) in self.players.iter().enumerate() {
            debug_assert!(
                (p.active_idx as usize) < MAX_CHARS,
                "p{pi} active_idx out of bounds: {}",
                p.active_idx
            );
            p.dice.debug_assert_invariants();
            debug_assert!(p.hands.len() <= MAX_HANDS);
            debug_assert!(p.pile.len() <= MAX_PILE);
            debug_assert!(p.summons.len() <= MAX_SUMMONS);
            debug_assert!(p.supports.len() <= MAX_SUPPORTS);
            debug_assert!(p.combat_statuses.len() <= MAX_COMBAT_STATUSES);
            for (ci, ch) in p.characters.iter().enumerate() {
                debug_assert!(
                    ch.max_hp > 0 && ch.hp <= ch.max_hp,
                    "p{pi}.c{ci} invalid hp/max_hp: {}/{}",
                    ch.hp,
                    ch.max_hp
                );
                debug_assert!(
                    ch.energy <= ch.max_energy,
                    "p{pi}.c{ci} energy overflow: {}/{}",
                    ch.energy,
                    ch.max_energy
                );
                debug_assert!(
                    !ch.alive || ch.hp > 0,
                    "p{pi}.c{ci} alive=true with hp={}",
                    ch.hp
                );
            }
        }
    }
}

pub fn default_char(def_idx: DefIdx, max_hp: i8, max_energy: u8) -> CharacterState {
    CharacterState {
        def_idx,
        hp: max_hp,
        max_hp,
        energy: 0,
        max_energy,
        aura: Aura::None,
        alive: true,
        satiated: false,
        technique_usage: 0,
        weapon_idx: INVALID_DEF,
        artifact_idx: INVALID_DEF,
        talent_idx: INVALID_DEF,
        technique_idx: INVALID_DEF,
        weapon_round_used: 0,
        artifact_round_used: 0,
        artifact_match_used: 0,
        talent_round_used: 0,
        elem_skill_used_round: 0,
        special_energy: 0,
        statuses: FixedVec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_state_is_compact_and_copy() {
        let sz = core::mem::size_of::<GameState>();
        // Keep GameState <= 1024 bytes (16 cache lines) for L1 cache & ~100ns memcpy
        assert!(sz <= 1024, "GameState unexpectedly large: {sz} bytes");
    }
}
