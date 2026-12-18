// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation synchronous Genius Invokation TCG engine supporting the full 2,023-entry
// GTS-transpiled registry (157 characters, 612 skills, 640 action cards, 112 summons, 502 statuses).

use crate::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use crate::card_def::{
    CardPlayFilter, CardTargetKind, DrawFilter, EffectOp, Registry, TriggerKind, event_mask,
};
use crate::cards::{CARD_TIMMIE, CHAR_MONA, CORE_REGISTRY, DeckSpec};
use crate::dice::{DiceCost, DicePool};
use crate::fixed_vec::FixedVec;
use crate::reaction::{reaction_bonus_damage, resolve_reaction};
use crate::rng::MinStdRng;
use crate::state::{
    CONDUCTIVE_MASK, GameConfig, GameState, HandCard, HistoryEntry, INFINITE_USAGE, MAX_CHARS,
    MAX_HANDS, MAX_HISTORY, MAX_PILE, MAX_SUMMONS, MAX_SUPPORTS, NO_TUNING_BIT,
    NOT_IN_INITIAL_PILE_BIT, PendingPostSkill, PileCard, PlayerState, StatusInst, SummonInst,
    SupportInst, WaitingFor, default_char, history_kind, special_flag,
};
use crate::types::{
    Aura, CardKind, DamageType, DefIdx, DiceType, EquipmentSlot, INVALID_DEF, LunarFlags,
    OfficialId, Phase, PlungingStatus, Reaction, SkillType,
};

mod action_play;
mod damage;
mod end_phase;
mod hooks;
mod legal;
mod modifiers;
mod ops;
mod post_skill;
mod round;
mod skills;

use action_play::*;
use damage::*;
use end_phase::*;
use hooks::*;
use legal::pick_canonical_tuning_die;
pub use legal::{legal_action_bits, legal_action_mask, legal_actions, reroll_preset_to_keep_mask};
use modifiers::*;
use ops::*;
use post_skill::*;
use round::*;
use skills::*;

const INITIAL_HANDS: usize = 5;
const INITIAL_DICE: u8 = 8;

/// Result of a single synchronous `step()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub terminal: bool,
    /// Winner: 0, 1, or 255 (ongoing or draw).
    pub winner: u8,
}

/// Create a new match from two `DeckSpec`s against any `Registry`.
pub fn new_game(
    reg: &Registry,
    deck0: &DeckSpec,
    deck1: &DeckSpec,
    seed: u32,
    config: GameConfig,
) -> GameState {
    new_game_from_ids(
        reg,
        &deck0.characters,
        &deck0.cards,
        &deck1.characters,
        &deck1.cards,
        seed,
        config,
    )
}

/// Create a new match from raw official character/card IDs (compatible with any official deck).
pub fn new_game_from_ids(
    reg: &Registry,
    chars0: &[OfficialId; 3],
    cards0: &[OfficialId],
    chars1: &[OfficialId; 3],
    cards1: &[OfficialId],
    seed: u32,
    config: GameConfig,
) -> GameState {
    let mut rng = MinStdRng::new(seed);
    let p0 = init_player(reg, chars0, cards0, &mut rng);
    let p1 = init_player(reg, chars1, cards1, &mut rng);

    let host = config.host_who & 1;
    let mut state = GameState {
        config,
        rng,
        phase: Phase::InitHands,
        round: 0,
        current_turn: host,
        first_end_player: 255,
        winner: 255,
        waiting: WaitingFor::InitHands { who: host },
        pending_post_skill: None,
        end_phase_order_idx: 0,
        end_phase_summon_idx: 0,
        end_phase_summon_limit: 0,
        end_phase_cond_mask: [0; 2],
        players: [p0, p1],
        history: [HistoryEntry::default(); MAX_HISTORY],
        history_head: 0,
        history_len: 0,
        phase_reaction_mask: 0,
        skip_next_turn_mask: 0,
        step_count: 0,
    };

    draw_cards(&mut state.players[0], INITIAL_HANDS);
    draw_cards(&mut state.players[1], INITIAL_HANDS);
    state
}

/// Information-set consistent determinization for Belief-PUCT / ISMCTS search.
///
/// Preserves every piece of public information and `observer`'s own hand, while randomly
/// re-dealing opponent's unobserved `hands ∪ pile`, shuffling `observer`'s own deck order,
/// and reseeding RNG so search never cheats by peeking at hidden cards or future rolls.
pub fn determinize_for_observer(state: &GameState, observer: u8, rng: &mut MinStdRng) -> GameState {
    let mut det = *state;
    let me = (observer & 1) as usize;
    let opp = me ^ 1;

    // 1. Shuffle opponent's hidden cards (hands ∪ pile) preserving exact hand_len and pile_len
    let opp_hand_len = det.players[opp].hands.len();
    let opp_pile_len = det.players[opp].pile.len();
    let total_opp = opp_hand_len + opp_pile_len;
    if total_opp > 1 {
        let mut pool = [INVALID_DEF; MAX_HANDS + MAX_PILE];
        for (i, hc) in det.players[opp].hands.as_slice().iter().enumerate() {
            pool[i] = hc.def_idx;
        }
        for (i, &pc) in det.players[opp].pile.as_slice().iter().enumerate() {
            pool[opp_hand_len + i] = pc.def_idx();
        }
        rng.shuffle(&mut pool[..total_opp]);
        det.players[opp].hands.clear();
        for &cid in &pool[..opp_hand_len] {
            det.players[opp].hands.push(HandCard {
                def_idx: cid,
                cost_delta: 0,
                conductive: 0,
            });
        }
        det.players[opp].pile.clear();
        for &cid in &pool[opp_hand_len..total_opp] {
            det.players[opp].pile.push(PileCard::initial(cid));
        }
    }

    // 2. Shuffle observer's own draw pile so search cannot peek at topdecks
    rng.shuffle(det.players[me].pile.as_mut_slice());

    // 3. Reseed RNG for independent future dice rolls
    let new_seed = rng.next_u32().max(1);
    det.rng = MinStdRng::new(new_seed);
    det
}

fn init_player(
    reg: &Registry,
    chars: &[OfficialId; 3],
    cards: &[OfficialId],
    rng: &mut MinStdRng,
) -> PlayerState {
    let mut p = PlayerState::default();
    let mut listen_mask = 0u64;
    for (i, &char_id) in chars.iter().enumerate() {
        let def_idx = reg
            .find_character_idx(char_id)
            .expect("character ID must exist in registry");
        let cdef = &reg.characters[def_idx as usize];
        p.characters[i] = default_char(def_idx, cdef.max_hp, cdef.max_energy);
        listen_mask |= cdef.listen_mask;
        match cdef.official_id {
            1417 | 1418 => p.lunar_flags.0 |= LunarFlags::ELECTRO_CHARGED,
            1711 | 1712 => p.lunar_flags.0 |= LunarFlags::BLOOM,
            1614 => p.lunar_flags.0 |= LunarFlags::CRYSTALLIZE_HYDRO,
            1217 => {
                p.lunar_flags.0 |=
                    LunarFlags::ELECTRO_CHARGED | LunarFlags::BLOOM | LunarFlags::CRYSTALLIZE_HYDRO;
            }
            _ => {}
        }
    }
    p.listen_mask = listen_mask;

    let mut seen_talents = [INVALID_DEF; 8];
    let mut n_talents = 0usize;
    for &card_id in cards.iter().take(40) {
        if let Some(def_idx) = reg.find_card_idx(card_id) {
            let cd = &reg.cards[def_idx as usize];
            if cd.talent_char_id != 0
                && !seen_talents[..n_talents].contains(&def_idx)
                && n_talents < seen_talents.len()
            {
                seen_talents[n_talents] = def_idx;
                n_talents += 1;
            }
            p.pile.push(PileCard::initial(def_idx));
        }
    }
    p.set_initial_talent_kinds(n_talents as u8);
    recompute_listen_mask(reg, &mut p);
    rng.shuffle(p.pile.as_mut_slice());

    // Official rule (`game.ts`): Arcane Legend cards are moved to the top (pop-end) of the initial pile
    let len = p.pile.len();
    let mut placed = 0usize;
    for i in (0..len).rev() {
        if placed >= INITIAL_HANDS {
            break;
        }
        let d = p.pile.as_slice()[i].def_idx();
        if reg.cards[d as usize].is_legend {
            let dst = len - 1 - placed;
            p.pile.as_mut_slice().swap(i, dst);
            placed += 1;
        }
    }

    p
}

/// Recompute a player's `listen_mask` and `special_flags` from all active board entities.
pub fn recompute_player_masks(reg: &Registry, p: &mut PlayerState) {
    recompute_listen_mask(reg, p);
}

/// Recompute a player's `listen_mask` and `special_flags` from data-gen-baked entity masks.
/// Single source of truth (`generated_registry.rs`): zero runtime ID matching, zero mask drift.
fn recompute_listen_mask(reg: &Registry, p: &mut PlayerState) {
    let mut mask = 0u64;
    let mut sflags = p.special_flags
        & (special_flag::HAS_HAND_CONDUCTIVE
            | special_flag::HAS_MUTUAL_MENTORSHIP
            | special_flag::HAS_SEIRAI_ISLAND);
    for ch in &p.characters {
        if ch.is_alive() {
            let cdef = &reg.characters[ch.def_idx as usize];
            mask |= cdef.listen_mask;
            sflags |= cdef.special_flags;
            if ch.weapon_idx != INVALID_DEF {
                let wc = &reg.cards[ch.weapon_idx as usize];
                mask |= wc.listen_mask;
                sflags |= wc.special_flags;
            }
            if ch.artifact_idx != INVALID_DEF {
                let ac = &reg.cards[ch.artifact_idx as usize];
                mask |= ac.listen_mask;
                sflags |= ac.special_flags;
            }
            if ch.talent_idx != INVALID_DEF {
                let tc = &reg.cards[ch.talent_idx as usize];
                mask |= tc.listen_mask;
                sflags |= tc.special_flags;
            }
            if ch.technique_idx != INVALID_DEF {
                let tq = &reg.cards[ch.technique_idx as usize];
                mask |= tq.listen_mask;
                sflags |= tq.special_flags;
            }
            for st in ch.statuses.iter() {
                let sd = &reg.statuses[st.def_idx as usize];
                mask |= sd.listen_mask;
                sflags |= sd.special_flags;
            }
        }
    }
    for s in p.summons.iter() {
        let sd = &reg.summons[s.def_idx as usize];
        mask |= sd.listen_mask;
        sflags |= sd.special_flags;
    }
    for sp in p.supports.iter() {
        let sc = &reg.cards[sp.def_idx as usize];
        mask |= sc.listen_mask;
        sflags |= sc.special_flags;
    }
    for st in p.combat_statuses.iter() {
        let sd = &reg.statuses[st.def_idx as usize];
        mask |= sd.listen_mask;
        sflags |= sd.special_flags;
    }
    if p.hands
        .iter()
        .any(|h| (h.conductive & CONDUCTIVE_MASK) != 0)
    {
        sflags |= special_flag::HAS_HAND_CONDUCTIVE;
    }
    p.listen_mask = mask;
    p.special_flags = sflags;
}

/// Recompute cached `listen_mask` and `special_flags` for both players after external state hydration.
pub fn refresh_listen_masks(reg: &Registry, state: &mut GameState) {
    recompute_listen_mask(reg, &mut state.players[0]);
    recompute_listen_mask(reg, &mut state.players[1]);
}

#[inline]
fn team_elem_mask(reg: &Registry, p: &PlayerState) -> u8 {
    let mut m = 0u8;
    for ch in &p.characters {
        if ch.is_alive() {
            let elem = reg.characters[ch.def_idx as usize].element;
            if !matches!(elem, DiceType::Unspecified | DiceType::Omni) {
                m |= 1 << elem.idx();
            }
        }
    }
    m
}

/// Convert up to `count` non-Omni, non-`target` dice to `target`, matching official TS `computeConvertDice`.
fn convert_dice_to(reg: &Registry, p: &mut PlayerState, target: DiceType, count: u8) {
    let tmask = team_elem_mask(reg, p);
    let mut order = [
        DiceType::Cryo,
        DiceType::Hydro,
        DiceType::Pyro,
        DiceType::Electro,
        DiceType::Geo,
        DiceType::Dendro,
        DiceType::Anemo,
    ];
    order.sort_by_key(|&dt| {
        let useful = u8::from((tmask & (1 << dt.idx())) != 0);
        let cnt = p.dice.count(dt);
        (useful, cnt, dt.idx())
    });
    let mut rem = count;
    for dt in order {
        if rem == 0 {
            break;
        }
        if dt == target {
            continue;
        }
        let have = p.dice.count(dt);
        if have > 0 {
            let take = have.min(rem);
            p.dice.remove(dt, take);
            p.dice.add(target, take);
            rem -= take;
        }
    }
}

#[inline]
fn is_skill_disabled(reg: &Registry, ch: &crate::state::CharacterState) -> bool {
    for st in ch.statuses.iter() {
        if reg.statuses[st.def_idx as usize]
            .triggers
            .iter()
            .any(|t| matches!(t, TriggerKind::DisableSkill))
        {
            return true;
        }
    }
    false
}

/// Check whether a character slot `c` is a legal target for a `CardTargetKind::MyMatchingChar` equipment card.
const SUMMON_LARGE_WIND_SPIRIT: OfficialId = 115011;
const CHAR_AYAKA: OfficialId = 1105;
const CHAR_FISCHL: OfficialId = 1401;
const SKILL_SEARING_ONSLAUGHT: OfficialId = 13012;
const SKILL_DANCE_OF_HAFTKARSVAR: OfficialId = 12082;
const SKILL_STELLAR_RESTORATION: OfficialId = 14032;
const SKILL_PYRONADO: OfficialId = 13023;
const STATUS_PYRONADO: OfficialId = 113022;
const SKILL_SUCROSE_BURST: OfficialId = 15013;
const CARD_FLOWING_FLAME: OfficialId = 213011;
const CARD_STELLAR_PREDATOR: OfficialId = 214011;
const CARD_DOMINANCE_OF_EARTH: OfficialId = 216031;
const CARD_WOLFS_GRAVESTONE: OfficialId = 311303;
const CARD_GAMBLERS_EARRINGS: OfficialId = 312004;
const CARD_LIGHTNING_STILETTO: OfficialId = 114031;

pub fn step(reg: &Registry, state: &mut GameState, action: Action) -> StepOutcome {
    state.step_count = state.step_count.saturating_add(1);
    match state.waiting {
        WaitingFor::GameOver => {
            return StepOutcome {
                terminal: true,
                winner: state.winner,
            };
        }
        WaitingFor::InitHands { who } => {
            if let Action::SwitchHands(mask) = action {
                let p = &mut state.players[who as usize];
                let mut returned = FixedVec::<DefIdx, INITIAL_HANDS>::new();
                for i in (0..p.hands.len()).rev() {
                    if i < 5 && (mask & (1 << i)) != 0 {
                        let hc = p.hands.remove(i);
                        returned.push(hc.def_idx);
                    }
                }
                let need = returned.len();
                draw_cards(p, need);
                for &d in returned.iter() {
                    p.pile.push(PileCard::initial(d));
                }
                state.rng.shuffle(p.pile.as_mut_slice());
            }
            let host = state.config.host_who & 1;
            if who == host {
                state.waiting = WaitingFor::InitHands { who: host ^ 1 };
            } else {
                state.phase = Phase::InitActives;
                state.waiting = WaitingFor::InitActive { who: host };
            }
        }
        WaitingFor::InitActive { who } => {
            if let Action::ChooseActive(c) = action
                && (c as usize) < MAX_CHARS
            {
                state.players[who as usize].active_idx = c;
                state.players[who as usize].plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
            }
            let host = state.config.host_who & 1;
            if who == host {
                state.waiting = WaitingFor::InitActive { who: host ^ 1 };
            } else {
                // `selfActivated` (`onEntrySettled`) fires for all 6 characters once initial actives settle.
                for w in [host, host ^ 1] {
                    for slot in 0..MAX_CHARS {
                        let cdef_idx = state.players[w as usize].characters[slot].def_idx as usize;
                        let init_ops = reg.characters[cdef_idx].init_ops;
                        if !init_ops.is_empty() {
                            execute_ops(
                                reg,
                                state,
                                w,
                                (slot + 1) as u8,
                                init_ops,
                                SkillType::Passive,
                            );
                        }
                    }
                }
                start_new_round(reg, state);
            }
        }
        WaitingFor::Reroll { who, remaining } => {
            let keep_mask = match action {
                Action::RerollKeepMask(m) => m,
                Action::RerollPreset(preset) => {
                    reroll_preset_to_keep_mask(reg, &state.players[who as usize], preset)
                }
                _ => 0x7F,
            };
            let always_omni = state.config.always_omni;
            state.players[who as usize]
                .dice
                .reroll_unkept(keep_mask, &mut state.rng, always_omni);
            if remaining > 1 {
                state.waiting = WaitingFor::Reroll {
                    who,
                    remaining: remaining - 1,
                };
            } else {
                let first = state.current_turn;
                if who == first {
                    state.waiting = WaitingFor::Reroll {
                        who: first ^ 1,
                        remaining: 1,
                    };
                } else {
                    enter_action_phase_from_roll(reg, state, first, false);
                }
            }
        }
        WaitingFor::DefeatedSwitch {
            who,
            next_turn_after,
        } => {
            if let Action::ChooseActive(c) = action
                && (c as usize) < MAX_CHARS
                && state.players[who as usize].characters[c as usize].is_alive()
            {
                let prev_act = state.players[who as usize].active_idx as usize;
                state.players[who as usize].active_idx = c;
                state.players[who as usize].plunging = PlungingStatus::Eligible;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
                IN_DEFEATED_SWITCH.with(|f| f.set(true));
                fire_on_switch_active_hooks(reg, state, who, prev_act, c as usize);
                IN_DEFEATED_SWITCH.with(|f| f.set(false));
            }
            if check_winner(state) {
                return StepOutcome {
                    terminal: true,
                    winner: state.winner,
                };
            }
            let other = who ^ 1;
            if !state.players[who as usize].active().is_alive()
                && state.players[who as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who,
                    next_turn_after,
                };
            } else if !state.players[other as usize].active().is_alive()
                && state.players[other as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: other,
                    next_turn_after,
                };
            } else if state.phase == Phase::End {
                continue_end_phase(reg, state);
            } else {
                if let Some(pending) = state.pending_post_skill.take() {
                    finish_post_skill(reg, state, pending);
                    if check_winner(state) {
                        return StepOutcome {
                            terminal: true,
                            winner: state.winner,
                        };
                    }
                    let opp = pending.caster ^ 1;
                    if !state.players[opp as usize].active().is_alive()
                        && state.players[opp as usize].alive_count() > 0
                    {
                        state.waiting = WaitingFor::DefeatedSwitch {
                            who: opp,
                            next_turn_after,
                        };
                        return StepOutcome {
                            terminal: false,
                            winner: 255,
                        };
                    }
                }
                enter_action_turn(reg, state, next_turn_after);
            }
        }
        WaitingFor::Action { who } => {
            execute_action_phase_step(reg, state, who, action);
        }
    }

    StepOutcome {
        terminal: state.is_terminal(),
        winner: state.winner,
    }
}

/// Trigger `onActionPhase` startup hooks + first turn entry (for hydrated test states).
pub fn run_action_phase_start(reg: &Registry, state: &mut GameState) {
    let first = state.current_turn;
    enter_action_phase_from_roll(reg, state, first, true);
}

/// Trigger `onBeforeAction` turn entry without `onActionPhase` (for hydrated `phase="action", prevPhase=null` tests).
pub fn enter_action_turn_pub(reg: &Registry, state: &mut GameState) {
    let first = state.current_turn;
    enter_action_turn(reg, state, first);
}

/// Advance a hydrated state starting in `Phase::End` through End Phase -> next round Action Phase.
pub fn advance_from_end_phase(reg: &Registry, state: &mut GameState) {
    run_end_phase(reg, state);
    while matches!(state.waiting, WaitingFor::Reroll { .. }) {
        step(reg, state, Action::RerollPreset(0));
    }
}

#[inline]
fn check_winner(state: &mut GameState) -> bool {
    let alive0 = state.players[0].alive_count();
    let alive1 = state.players[1].alive_count();
    if alive0 == 0 || alive1 == 0 {
        state.winner = if alive0 > 0 {
            0
        } else if alive1 > 0 {
            1
        } else {
            state.current_turn
        };
        state.phase = Phase::GameEnd;
        state.waiting = WaitingFor::GameOver;
        return true;
    }
    false
}

#[inline]
pub fn step_core(state: &mut GameState, action: Action) -> StepOutcome {
    step(CORE_REGISTRY, state, action)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::META_DECKS;

    #[test]
    fn all_eight_meta_decks_play_cleanly() {
        let mut buf = ActionBuf::new();
        for (i, d0) in META_DECKS.iter().enumerate() {
            for (j, d1) in META_DECKS.iter().enumerate() {
                let seed = ((i * 17 + j * 31 + 1) as u32) * 13;
                let mut state = new_game(CORE_REGISTRY, d0, d1, seed, GameConfig::default());
                let mut rng = MinStdRng::new(seed * 7 + 3);
                let mut steps = 0;
                while !state.is_terminal() && steps < 2500 {
                    legal_actions(CORE_REGISTRY, &state, &mut buf);
                    assert!(!buf.is_empty(), "deck {i} vs {j} had no legal actions");
                    let choice = buf.as_slice()[rng.next_bound(buf.len())];
                    step(CORE_REGISTRY, &mut state, choice);
                    state.debug_assert_invariants();
                    steps += 1;
                }
                assert!(state.is_terminal(), "deck {i} vs {j} did not terminate");
            }
        }
    }

    #[test]
    fn random_teams_from_all_157_characters_play_cleanly() {
        let mut buf = ActionBuf::new();
        let all_chars = CORE_REGISTRY.characters;
        assert!(all_chars.len() >= 150);
        let default_cards = META_DECKS[0].cards;

        for t in 0..20usize {
            let c0 = [
                all_chars[(t * 3) % all_chars.len()].official_id,
                all_chars[(t * 3 + 1) % all_chars.len()].official_id,
                all_chars[(t * 3 + 2) % all_chars.len()].official_id,
            ];
            let c1 = [
                all_chars[(t * 5 + 7) % all_chars.len()].official_id,
                all_chars[(t * 5 + 8) % all_chars.len()].official_id,
                all_chars[(t * 5 + 9) % all_chars.len()].official_id,
            ];
            let mut state = new_game_from_ids(
                CORE_REGISTRY,
                &c0,
                &default_cards,
                &c1,
                &default_cards,
                (t as u32) + 501,
                GameConfig::default(),
            );
            let mut rng = MinStdRng::new((t as u32) * 991 + 11);
            let mut steps = 0;
            while !state.is_terminal() && steps < 2500 {
                legal_actions(CORE_REGISTRY, &state, &mut buf);
                assert!(!buf.is_empty());
                let choice = buf.as_slice()[rng.next_bound(buf.len())];
                step(CORE_REGISTRY, &mut state, choice);
                state.debug_assert_invariants();
                steps += 1;
            }
            assert!(
                state.is_terminal(),
                "random 157-char match {t} failed to terminate"
            );
        }
    }
}
