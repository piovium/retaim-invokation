// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation synchronous Genius Invokation TCG engine supporting the full 1,998-entry
// GTS-transpiled registry (156 characters, 607 skills, 628 action cards, 107 summons, 500 statuses).

use crate::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use crate::card_def::{CardTargetKind, EffectOp, Registry, TriggerKind, event_mask};
use crate::cards::{CARD_TIMMIE, CHAR_MONA, CORE_REGISTRY, DeckSpec};
use crate::dice::{DiceCost, DicePool};
use crate::fixed_vec::FixedVec;
use crate::reaction::{reaction_bonus_damage, resolve_reaction};
use crate::rng::MinStdRng;
use crate::state::{
    GameConfig, GameState, HandCard, HistoryEntry, MAX_CHARS, MAX_HANDS, MAX_HISTORY, MAX_PILE,
    MAX_SUMMONS, MAX_SUPPORTS, PendingPostSkill, PlayerState, StatusInst, SummonInst, SupportInst,
    WaitingFor, default_char, history_kind,
};
use crate::types::{
    Aura, CardKind, DamageType, DefIdx, DiceType, EquipmentSlot, INVALID_DEF, OfficialId, Phase,
    PlungingStatus, Reaction, SkillType,
};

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
        players: [p0, p1],
        history: [HistoryEntry::default(); MAX_HISTORY],
        history_head: 0,
        history_len: 0,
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
        for (i, &cid) in det.players[opp].pile.as_slice().iter().enumerate() {
            pool[opp_hand_len + i] = cid;
        }
        rng.shuffle(&mut pool[..total_opp]);
        det.players[opp].hands.clear();
        for &cid in &pool[..opp_hand_len] {
            det.players[opp].hands.push(HandCard {
                def_idx: cid,
                cost_delta: 0,
            });
        }
        det.players[opp].pile.clear();
        for &cid in &pool[opp_hand_len..total_opp] {
            det.players[opp].pile.push(cid);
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
    }
    p.listen_mask = listen_mask;

    for &card_id in cards.iter().take(40) {
        if let Some(def_idx) = reg.find_card_idx(card_id) {
            p.pile.push(def_idx);
        }
    }
    rng.shuffle(p.pile.as_mut_slice());

    // Official rule (`game.ts`): Arcane Legend cards are moved to the top (pop-end) of the initial pile
    let len = p.pile.len();
    let mut placed = 0usize;
    for i in (0..len).rev() {
        if placed >= INITIAL_HANDS {
            break;
        }
        let d = p.pile.as_slice()[i];
        if reg.cards[d as usize].is_legend {
            let dst = len - 1 - placed;
            p.pile.as_mut_slice().swap(i, dst);
            placed += 1;
        }
    }

    p
}

#[inline]
fn draw_cards(p: &mut PlayerState, count: usize) {
    for _ in 0..count {
        if let Some(def_idx) = p.pile.pop() {
            if p.hands.len() < MAX_HANDS {
                p.hands.push(HandCard {
                    def_idx,
                    cost_delta: 0,
                });
            }
        } else {
            break;
        }
    }
}

/// Recompute a player's `listen_mask` from all active board entities (including equipped gear).
fn recompute_listen_mask(reg: &Registry, p: &mut PlayerState) {
    let mut mask = 0u64;
    for ch in &p.characters {
        if ch.is_alive() {
            mask |= reg.characters[ch.def_idx as usize].listen_mask;
            if ch.weapon_idx != INVALID_DEF {
                mask |= reg.cards[ch.weapon_idx as usize].listen_mask;
            }
            if ch.artifact_idx != INVALID_DEF {
                mask |= reg.cards[ch.artifact_idx as usize].listen_mask;
            }
            if ch.talent_idx != INVALID_DEF {
                mask |= reg.cards[ch.talent_idx as usize].listen_mask;
            }
            for st in ch.statuses.iter() {
                mask |= reg.statuses[st.def_idx as usize].listen_mask;
            }
        }
    }
    for s in p.summons.iter() {
        mask |= reg.summons[s.def_idx as usize].listen_mask;
    }
    for sp in p.supports.iter() {
        mask |= reg.cards[sp.def_idx as usize].listen_mask;
    }
    for st in p.combat_statuses.iter() {
        mask |= reg.statuses[st.def_idx as usize].listen_mask;
    }
    p.listen_mask = mask;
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

#[inline]
fn is_skill_disabled(reg: &Registry, ch: &crate::state::CharacterState) -> bool {
    for st in ch.statuses.iter() {
        if matches!(
            reg.statuses[st.def_idx as usize].trigger,
            TriggerKind::DisableSkill
        ) {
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
const CARD_CHANGING_SHIFTS: OfficialId = 332002;
const CARD_LEAVE_IT_TO_ME: OfficialId = 332006;
const CARD_STARSIGNS: OfficialId = 332008;
const CARD_CALXS_ARTS: OfficialId = 332009;
const CARD_FLOWING_FLAME: OfficialId = 213011;
const CARD_STELLAR_PREDATOR: OfficialId = 214011;
const CARD_DOMINANCE_OF_EARTH: OfficialId = 216031;
const CARD_WOLFS_GRAVESTONE: OfficialId = 311303;
const CARD_GAMBLERS_EARRINGS: OfficialId = 312004;
const CARD_LIGHTNING_STILETTO: OfficialId = 114031;

/// Trigger passive switch-in effects (e.g. Kamisato Ayaka Cryo Infusion + Senho +1 normal dmg).
fn on_char_become_active(reg: &Registry, p: &mut PlayerState, char_idx: usize) {
    let ch_id = reg.characters[p.characters[char_idx].def_idx as usize].official_id;
    if ch_id == CHAR_AYAKA && p.characters[char_idx].is_alive() {
        add_char_status(reg, p, char_idx, reg.ayaka_infusion_idx);
        let already = p.characters[char_idx]
            .statuses
            .iter()
            .any(|s| s.def_idx == reg.ayaka_senho_idx);
        if !already {
            add_char_status(reg, p, char_idx, reg.ayaka_senho_idx);
        }
    }
}

fn card_passes_filter(p: &PlayerState, cdef: &crate::card_def::CardDef) -> bool {
    match cdef.official_id {
        CARD_CHANGING_SHIFTS | CARD_LEAVE_IT_TO_ME => p.alive_count() >= 2,
        CARD_STARSIGNS => {
            let act = p.active();
            act.is_alive() && act.energy < act.max_energy
        }
        CARD_CALXS_ARTS => {
            let act = p.active();
            act.is_alive()
                && act.energy < act.max_energy
                && p.characters
                    .iter()
                    .enumerate()
                    .any(|(i, c)| i != p.active_idx as usize && c.is_alive() && c.energy > 0)
        }
        _ => true,
    }
}

fn compute_card_cost_for_target(
    reg: &Registry,
    p: &PlayerState,
    hc: HandCard,
    target_slot: u8,
) -> DiceCost {
    let cdef = &reg.cards[hc.def_idx as usize];
    let mut cost = cdef.cost;
    if hc.cost_delta < 0 {
        cost = cost.reduce((-hc.cost_delta) as u8, false);
    }
    // Artifact talent cost reduction (e.g. Thundering Fury / Witch's Scorching Hat on Talent cards)
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) != 0
        && (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_talent: true,
                    elem_filter,
                    cost_reduction,
                    per_round_limit,
                    ..
                } = *tr
                    && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified || cost.elem_type == elem_filter)
                    && cost.elem_count > 0
                {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                }
            }
        }
    }
    cost
}

fn consume_card_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    cdef: &crate::card_def::CardDef,
    target_slot: u8,
) {
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    if (cdef.talent_char_id != 0 || cdef.official_id == CARD_LIGHTNING_STILETTO)
        && target_slot >= 1
        && (target_slot as usize) <= MAX_CHARS
    {
        let ch = &mut p.characters[(target_slot - 1) as usize];
        if ch.artifact_idx != INVALID_DEF {
            for tr in reg.cards[ch.artifact_idx as usize].ongoing_triggers {
                if let TriggerKind::ModifyCardOrSkillCost {
                    for_talent: true,
                    elem_filter,
                    per_round_limit,
                    ..
                } = *tr
                    && (per_round_limit == 0 || ch.artifact_round_used < per_round_limit)
                    && (elem_filter == DiceType::Unspecified || cdef.cost.elem_type == elem_filter)
                    && cdef.cost.elem_count > 0
                {
                    ch.artifact_round_used += 1;
                    break;
                }
            }
        }
    }
}

fn char_matches_equipment(
    reg: &Registry,
    p: &PlayerState,
    char_idx: usize,
    card_def: &crate::card_def::CardDef,
) -> bool {
    let ch = &p.characters[char_idx];
    if !ch.is_alive() {
        return false;
    }
    let ch_def = &reg.characters[ch.def_idx as usize];
    if card_def.weapon_tag != 0 && (ch_def.tags & card_def.weapon_tag) == 0 {
        return false;
    }
    if card_def.talent_char_id != 0 {
        if ch_def.official_id != card_def.talent_char_id {
            return false;
        }
        // Combat-action equipment talent requires active non-frozen character;
        // Lightning Stiletto (Event) can target any alive non-frozen Keqing.
        if !card_def.is_fast {
            if is_skill_disabled(reg, ch) {
                return false;
            }
            if card_def.kind == CardKind::Equipment && p.active_idx as usize != char_idx {
                return false;
            }
        }
    }
    true
}

fn compute_switch_modifiers(reg: &Registry, p: &PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    let active_def = &reg.characters[p.active().def_idx as usize];
    if active_def.official_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
    }

    for st in p.combat_statuses.iter() {
        if let TriggerKind::ModifySwitch {
            cost_reduction,
            make_fast,
            per_round_limit,
            ..
        } = reg.statuses[st.def_idx as usize].trigger
            && (per_round_limit == 0 || st.round_used < per_round_limit)
        {
            if cost_reduction > 0 {
                cost = cost.reduce(cost_reduction, false);
            }
            if make_fast {
                fast = true;
            }
        }
    }

    for sp in p.supports.iter() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    (cost, fast)
}

fn consume_switch_modifiers(reg: &Registry, p: &mut PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    let active_def_id = reg.characters[p.active().def_idx as usize].official_id;
    if active_def_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
        p.mona_passive_used = true;
    }

    let mut removed_any = false;
    let mut i = 0;
    while i < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[i];
        let mut remove = false;
        if let TriggerKind::ModifySwitch {
            cost_reduction,
            make_fast,
            per_round_limit,
            consume_usage,
        } = reg.statuses[st.def_idx as usize].trigger
            && (per_round_limit == 0 || st.round_used < per_round_limit)
        {
            let mut triggered = false;
            if cost_reduction > 0 && cost.total_dice() > 0 {
                cost = cost.reduce(cost_reduction, false);
                triggered = true;
            }
            if make_fast && !fast {
                fast = true;
                triggered = true;
            }
            if triggered {
                let st_mut = p.combat_statuses.get_mut(i).unwrap();
                st_mut.round_used += 1;
                if consume_usage {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
        }
        if remove {
            p.combat_statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    for sp in p.supports.iter_mut() {
        for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifySwitch {
                cost_reduction,
                make_fast,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || sp.round_used < per_round_limit)
            {
                let mut triggered = false;
                if cost_reduction > 0 && cost.total_dice() > 0 {
                    cost = cost.reduce(cost_reduction, false);
                    triggered = true;
                }
                if make_fast && !fast {
                    fast = true;
                    triggered = true;
                }
                if triggered {
                    sp.round_used += 1;
                }
            }
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    (cost, fast)
}

/// Compute effective skill cost (handles food buffs + equipped artifacts/talents).
fn compute_skill_cost(
    reg: &Registry,
    p: &PlayerState,
    sdef: &crate::card_def::SkillDef,
) -> DiceCost {
    let mut cost = sdef.cost;
    let active = p.active();

    // Diluc Flowing Flame (213011): 2nd & 3rd Searing Onslaught per round cost 1 less Pyro
    if sdef.official_id == SKILL_SEARING_ONSLAUGHT
        && active.talent_idx != INVALID_DEF
        && reg.cards[active.talent_idx as usize].official_id == CARD_FLOWING_FLAME
        && matches!(active.elem_skill_used_round, 1 | 2)
        && cost.elem_type == DiceType::Pyro
        && cost.elem_count > 0
    {
        cost = cost.reduce(1, false);
    }

    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return cost;
    }

    // Artifact skill cost reduction (e.g. Witch's Scorching Hat / Thundering Fury, once per round).
    // Official GI-TCG `canDeductCostOfType(E)`: matches `elem_type == E` OR `void > 0`!
    if active.artifact_idx != INVALID_DEF {
        for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                elem_filter,
                cost_reduction,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
            {
                if elem_filter == DiceType::Unspecified {
                    cost = cost.reduce(cost_reduction, false);
                    break;
                } else if (cost.elem_type == elem_filter && cost.elem_count > 0) || cost.void > 0 {
                    cost = cost.reduce_elem(elem_filter, cost_reduction);
                    break;
                }
            }
        }
    }

    // Character status cost reduction (Northern Smoked Chicken etc.)
    if sdef.skill_type == SkillType::Normal {
        for st in active.statuses.iter() {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                cost_reduction,
                ..
            } = reg.statuses[st.def_idx as usize].trigger
            {
                cost = cost.reduce(cost_reduction, true);
            }
        }
    }
    cost
}

fn consume_skill_cost_modifiers(
    reg: &Registry,
    p: &mut PlayerState,
    skill_type: SkillType,
    base_cost: DiceCost,
) {
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return;
    }
    let active = p.active_mut();
    if active.artifact_idx != INVALID_DEF {
        for tr in reg.cards[active.artifact_idx as usize].ongoing_triggers {
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                elem_filter,
                per_round_limit,
                ..
            } = *tr
                && (per_round_limit == 0 || active.artifact_round_used < per_round_limit)
                && (elem_filter == DiceType::Unspecified
                    || (base_cost.elem_type == elem_filter && base_cost.elem_count > 0)
                    || base_cost.void > 0)
            {
                active.artifact_round_used += 1;
                break;
            }
        }
    }

    let mut removed_any = false;
    if skill_type == SkillType::Normal {
        let mut i = 0;
        while i < active.statuses.len() {
            let st = active.statuses.as_slice()[i];
            let mut remove = false;
            if let TriggerKind::ModifyCardOrSkillCost {
                for_skill: true,
                consume_usage: true,
                ..
            } = reg.statuses[st.def_idx as usize].trigger
            {
                let st_mut = active.statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
            if remove {
                active.statuses.remove(i);
                removed_any = true;
            } else {
                i += 1;
            }
        }
    }
    if removed_any {
        recompute_listen_mask(reg, p);
    }
}

#[inline]
pub fn reroll_preset_to_keep_mask(reg: &Registry, p: &PlayerState, preset: u8) -> u8 {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_bit = 1u8 << active_elem.idx();
    let team_mask = team_elem_mask(reg, p);
    match preset {
        0 => 0x7F,
        1 => active_bit,
        2 => team_mask,
        3 => {
            let mut m = team_mask;
            for idx in 0..7 {
                if p.dice.count_idx(idx) >= 2 {
                    m |= 1 << idx;
                }
            }
            m
        }
        4 => {
            active_bit
                | (1 << reg.characters[p.characters[0].def_idx as usize]
                    .element
                    .idx())
        }
        5 => {
            active_bit
                | (1 << reg.characters[p.characters[1].def_idx as usize]
                    .element
                    .idx())
        }
        6 => {
            active_bit
                | (1 << reg.characters[p.characters[2].def_idx as usize]
                    .element
                    .idx())
        }
        7..=13 => 1u8 << (preset - 7),
        _ => team_mask,
    }
}

/// Populate `out` with all legal actions for the current decision point (zero allocation).
pub fn legal_actions(reg: &Registry, state: &GameState, out: &mut ActionBuf) {
    out.clear();
    match state.waiting {
        WaitingFor::GameOver => {}
        WaitingFor::InitHands { .. } => {
            for mask in 0..32u8 {
                out.push(Action::SwitchHands(mask));
            }
        }
        WaitingFor::InitActive { .. } => {
            for idx in 0..MAX_CHARS as u8 {
                out.push(Action::ChooseActive(idx));
            }
        }
        WaitingFor::DefeatedSwitch { who, .. } => {
            let p = &state.players[who as usize];
            for idx in 0..MAX_CHARS as u8 {
                if p.characters[idx as usize].is_alive() {
                    out.push(Action::ChooseActive(idx));
                }
            }
        }
        WaitingFor::Reroll { who, .. } => {
            let p = &state.players[who as usize];
            let mut seen_masks = [false; 128];
            let present_mask = {
                let mut pm = 0u8;
                for idx in 0..7 {
                    if p.dice.count_idx(idx) > 0 {
                        pm |= 1 << idx;
                    }
                }
                pm
            };
            for preset in 0..14u8 {
                let eff = (reroll_preset_to_keep_mask(reg, p, preset) & present_mask) as usize;
                if !seen_masks[eff] {
                    seen_masks[eff] = true;
                    out.push(Action::RerollPreset(preset));
                }
            }
        }
        WaitingFor::Action { who } => {
            let p = &state.players[who as usize];
            let active = p.active();
            let active_def = &reg.characters[active.def_idx as usize];
            let active_elem = active_def.element;

            // 1. Active character skills (O(1) pre-resolved DefIdx lookup)
            if !is_skill_disabled(reg, active) {
                for (slot, &sidx) in active_def.skill_idxs.iter().take(4).enumerate() {
                    let sdef = &reg.skills[sidx as usize];
                    if sdef.skill_type == SkillType::Passive {
                        continue;
                    }
                    let eff_cost = compute_skill_cost(reg, p, sdef);
                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                        out.push(Action::UseSkill(slot as u8));
                    }
                }
            }

            // 2. Hand cards & Elemental Tuning
            let has_tunable_die = {
                let mut ok = false;
                let active_idx = active_elem.idx();
                for idx in 0..7 {
                    if idx != active_idx && p.dice.count_idx(idx) > 0 {
                        ok = true;
                        break;
                    }
                }
                ok
            };

            for (hand_idx, hc) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[hc.def_idx as usize];
                if card_passes_filter(p, cdef) {
                    match cdef.target_kind {
                        CardTargetKind::None => {
                            let eff_cost = compute_card_cost_for_target(reg, p, *hc, 0);
                            if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                out.push(Action::PlayCard {
                                    hand_idx: hand_idx as u8,
                                    target_slot: 0,
                                });
                            }
                        }
                        CardTargetKind::MyAliveChar => {
                            for (c, ch) in p.characters.iter().enumerate() {
                                if ch.is_alive() && (!cdef.is_food || !ch.satiated) {
                                    let t = (c + 1) as u8;
                                    let eff_cost = compute_card_cost_for_target(reg, p, *hc, t);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        out.push(Action::PlayCard {
                                            hand_idx: hand_idx as u8,
                                            target_slot: t,
                                        });
                                    }
                                }
                            }
                        }
                        CardTargetKind::MyInjuredChar => {
                            for (c, ch) in p.characters.iter().enumerate() {
                                if ch.is_alive()
                                    && ch.hp < ch.max_hp
                                    && (!cdef.is_food || !ch.satiated)
                                {
                                    let t = (c + 1) as u8;
                                    let eff_cost = compute_card_cost_for_target(reg, p, *hc, t);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        out.push(Action::PlayCard {
                                            hand_idx: hand_idx as u8,
                                            target_slot: t,
                                        });
                                    }
                                }
                            }
                        }
                        CardTargetKind::MyMatchingChar => {
                            for c in 0..MAX_CHARS {
                                if char_matches_equipment(reg, p, c, cdef) {
                                    let t = (c + 1) as u8;
                                    let eff_cost = compute_card_cost_for_target(reg, p, *hc, t);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        out.push(Action::PlayCard {
                                            hand_idx: hand_idx as u8,
                                            target_slot: t,
                                        });
                                    }
                                }
                            }
                        }
                        CardTargetKind::OppAliveChar => {
                            let opp = &state.players[(who ^ 1) as usize];
                            for (c, ch) in opp.characters.iter().enumerate() {
                                if ch.is_alive() {
                                    let t = (c + 1) as u8;
                                    let eff_cost = compute_card_cost_for_target(reg, p, *hc, t);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        out.push(Action::PlayCard {
                                            hand_idx: hand_idx as u8,
                                            target_slot: t,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                if has_tunable_die {
                    out.push(Action::ElementalTuning {
                        hand_idx: hand_idx as u8,
                        burn_die: DiceType::Unspecified,
                    });
                }
            }

            // 3. Switch Active
            let (sw_cost, _) = compute_switch_modifiers(reg, p);
            if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
                for c in 0..MAX_CHARS as u8 {
                    if c != p.active_idx && p.characters[c as usize].is_alive() {
                        out.push(Action::SwitchActive(c));
                    }
                }
            }

            // 4. Declare End
            out.push(Action::DeclareEnd);
        }
    }
}

/// Fill a flat `[bool; ACTION_SPACE_SIZE]` mask directly without allocating an intermediate `ActionBuf`.
#[inline]
pub fn legal_action_mask(reg: &Registry, state: &GameState, mask: &mut [bool; ACTION_SPACE_SIZE]) {
    mask.fill(false);
    match state.waiting {
        WaitingFor::GameOver => {}
        WaitingFor::InitHands { .. } => {
            mask[58..90].fill(true);
        }
        WaitingFor::InitActive { .. } => {
            mask[0..3].fill(true);
        }
        WaitingFor::DefeatedSwitch { who, .. } => {
            let p = &state.players[who as usize];
            for (ch, slot) in p.characters.iter().zip(mask.iter_mut()) {
                if ch.is_alive() {
                    *slot = true;
                }
            }
        }
        WaitingFor::Reroll { who, .. } => {
            let p = &state.players[who as usize];
            let mut seen = 0u128;
            let mut present = 0u8;
            for idx in 0..7 {
                if p.dice.count_idx(idx) > 0 {
                    present |= 1 << idx;
                }
            }
            for preset in 0..14u8 {
                let bit = 1u128 << (reroll_preset_to_keep_mask(reg, p, preset) & present);
                if (seen & bit) == 0 {
                    seen |= bit;
                    mask[90 + preset as usize] = true;
                }
            }
        }
        WaitingFor::Action { who } => {
            let p = &state.players[who as usize];
            let active = p.active();
            let active_def = &reg.characters[active.def_idx as usize];
            let active_elem = active_def.element;

            if !is_skill_disabled(reg, active) {
                for (slot, &sidx) in active_def.skill_idxs.iter().take(4).enumerate() {
                    let sdef = &reg.skills[sidx as usize];
                    if sdef.skill_type != SkillType::Passive {
                        let eff_cost = compute_skill_cost(reg, p, sdef);
                        if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                            mask[3 + slot] = true;
                        }
                    }
                }
            }

            let active_idx = active_elem.idx();
            let has_tunable = (0..7).any(|i| i != active_idx && p.dice.count_idx(i) > 0);
            let opp = &state.players[(who ^ 1) as usize];

            for (hand_idx, hc) in p.hands.iter().enumerate() {
                let cdef = &reg.cards[hc.def_idx as usize];
                if card_passes_filter(p, cdef) {
                    let base = 7 + hand_idx * 4;
                    match cdef.target_kind {
                        CardTargetKind::None => {
                            let eff_cost = compute_card_cost_for_target(reg, p, *hc, 0);
                            if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                mask[base] = true;
                            }
                        }
                        CardTargetKind::MyAliveChar => {
                            for (c, ch) in p.characters.iter().enumerate() {
                                if ch.is_alive() && (!cdef.is_food || !ch.satiated) {
                                    let eff_cost =
                                        compute_card_cost_for_target(reg, p, *hc, (c + 1) as u8);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                        }
                        CardTargetKind::MyInjuredChar => {
                            for (c, ch) in p.characters.iter().enumerate() {
                                if ch.is_alive()
                                    && ch.hp < ch.max_hp
                                    && (!cdef.is_food || !ch.satiated)
                                {
                                    let eff_cost =
                                        compute_card_cost_for_target(reg, p, *hc, (c + 1) as u8);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                        }
                        CardTargetKind::MyMatchingChar => {
                            for c in 0..MAX_CHARS {
                                if char_matches_equipment(reg, p, c, cdef) {
                                    let eff_cost =
                                        compute_card_cost_for_target(reg, p, *hc, (c + 1) as u8);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                        }
                        CardTargetKind::OppAliveChar => {
                            for (c, ch) in opp.characters.iter().enumerate() {
                                if ch.is_alive() {
                                    let eff_cost =
                                        compute_card_cost_for_target(reg, p, *hc, (c + 1) as u8);
                                    if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                                        mask[base + c + 1] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if has_tunable {
                    mask[47 + hand_idx] = true;
                }
            }

            let (sw_cost, _) = compute_switch_modifiers(reg, p);
            if p.dice.can_pay(sw_cost, active.energy, p.legend_used) {
                for (c, (ch, slot)) in p.characters.iter().zip(mask.iter_mut()).enumerate() {
                    if c != p.active_idx as usize && ch.is_alive() {
                        *slot = true;
                    }
                }
            }
            mask[57] = true;
        }
    }
}

fn pick_canonical_tuning_die(reg: &Registry, p: &PlayerState) -> Option<DiceType> {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_idx = active_elem.idx();
    let tmask = team_elem_mask(reg, p);

    for idx in 0..7 {
        if idx != active_idx && (tmask & (1 << idx)) == 0 && p.dice.count_idx(idx) > 0 {
            return Some(DiceType::from_idx(idx));
        }
    }
    let mut best: Option<(usize, u8)> = None;
    for idx in 0..7 {
        let c = p.dice.count_idx(idx);
        if idx != active_idx && c > 0 && (best.is_none() || c < best.unwrap().1) {
            best = Some((idx, c));
        }
    }
    best.map(|(idx, _)| DiceType::from_idx(idx))
}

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
                    p.pile.push(d);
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
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
            }
            let host = state.config.host_who & 1;
            if who == host {
                state.waiting = WaitingFor::InitActive { who: host ^ 1 };
            } else {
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
                    state.phase = Phase::Action;
                    enter_action_turn(reg, state, first);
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
                state.players[who as usize].active_idx = c;
                on_char_become_active(reg, &mut state.players[who as usize], c as usize);
            }
            let other = who ^ 1;
            if !state.players[other as usize].active().is_alive()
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

fn start_new_round(reg: &Registry, state: &mut GameState) {
    state.round = state.round.saturating_add(1);
    if state.round > state.config.max_rounds {
        let hp0: i32 = state.players[0]
            .characters
            .iter()
            .map(|c| c.hp.max(0) as i32)
            .sum();
        let hp1: i32 = state.players[1]
            .characters
            .iter()
            .map(|c| c.hp.max(0) as i32)
            .sum();
        state.winner = if hp0 > hp1 {
            0
        } else if hp1 > hp0 {
            1
        } else {
            255
        };
        state.phase = Phase::GameEnd;
        state.waiting = WaitingFor::GameOver;
        return;
    }

    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    state.current_turn = first;
    state.first_end_player = 255;

    for p in &mut state.players {
        p.declared_end = false;
        p.plunging = PlungingStatus::None;
        p.skills_used_this_round = 0;
        p.mona_passive_used = false;
        for ch in &mut p.characters {
            ch.satiated = false;
            ch.weapon_round_used = 0;
            ch.artifact_round_used = 0;
            ch.talent_round_used = 0;
            ch.elem_skill_used_round = 0;
            for st in ch.statuses.iter_mut() {
                st.round_used = 0;
            }
        }
        for st in p.combat_statuses.iter_mut() {
            st.round_used = 0;
        }
        for sp in p.supports.iter_mut() {
            sp.round_used = 0;
        }
        for sm in p.summons.iter_mut() {
            if reg.summons[sm.def_idx as usize].official_id != SUMMON_LARGE_WIND_SPIRIT {
                sm.round_used = 0;
            }
        }
    }

    let always_omni = state.config.always_omni;
    state.players[0].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);
    state.players[1].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);

    let order = [first, first ^ 1];
    for who in order {
        trigger_round_start_supports(reg, state, who);
    }

    state.phase = Phase::Roll;
    state.waiting = WaitingFor::Reroll {
        who: first,
        remaining: 1,
    };
}

fn trigger_round_start_supports(reg: &Registry, state: &mut GameState, who: u8) {
    if (state.players[who as usize].listen_mask & event_mask::ON_ROUND_START) == 0 {
        return;
    }
    let mut i = 0;
    while i < state.players[who as usize].supports.len() {
        let sp = state.players[who as usize].supports.as_slice()[i];
        let mut remove = false;
        for trigger in reg.cards[sp.def_idx as usize].ongoing_triggers {
            match *trigger {
                TriggerKind::RoundStartOps { ops } => {
                    let cdef = &reg.cards[sp.def_idx as usize];
                    let sp_mut = state.players[who as usize].supports.get_mut(i).unwrap();
                    if cdef.official_id == CARD_TIMMIE {
                        sp_mut.counter += 1;
                        if sp_mut.counter >= 3 {
                            remove = true;
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
                    } else {
                        if sp_mut.usage != 255 {
                            sp_mut.usage = sp_mut.usage.saturating_sub(1);
                            if sp_mut.usage == 0 {
                                remove = true;
                            }
                        }
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
                TriggerKind::LibenCollect if sp.counter >= 3 => {
                    draw_cards(&mut state.players[who as usize], 2);
                    state.players[who as usize].dice.add(DiceType::Omni, 2);
                    remove = true;
                }
                _ => {}
            }
        }
        if remove && i < state.players[who as usize].supports.len() {
            state.players[who as usize].supports.remove(i);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        } else {
            i += 1;
        }
    }
}

fn enter_action_turn(reg: &Registry, state: &mut GameState, who: u8) {
    if check_winner(state) {
        return;
    }
    if state.players[0].declared_end && state.players[1].declared_end {
        run_end_phase(reg, state);
        return;
    }
    let actor = if state.players[who as usize].declared_end {
        who ^ 1
    } else {
        who
    };
    state.current_turn = actor;
    let p = &mut state.players[actor as usize];
    p.can_charged = p.dice.total().is_multiple_of(2);
    state.waiting = WaitingFor::Action { who: actor };
}

fn execute_action_phase_step(reg: &Registry, state: &mut GameState, who: u8, action: Action) {
    let mut ends_turn = true;
    match action {
        Action::DeclareEnd => {
            state.players[who as usize].declared_end = true;
            if state.first_end_player > 1 {
                state.first_end_player = who;
            }
            state.push_history(who, history_kind::DECLARE_END, 0, INVALID_DEF);
            // Bountiful Core (`112082`): on declareEnd, if usage >= 2, deal 2 Dendro & consume 1 usage
            if let Some(pos) = state.players[who as usize]
                .summons
                .iter()
                .position(|s| s.def_idx == reg.bountiful_core_idx && s.usage >= 2)
            {
                if let Some(sm) = state.players[who as usize].summons.get_mut(pos) {
                    sm.usage -= 1;
                }
                let opp = who ^ 1;
                let def_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg,
                    state,
                    who,
                    opp,
                    def_idx,
                    DamageType::Dendro,
                    2,
                    SkillType::Passive,
                );
            }
        }
        Action::ElementalTuning { hand_idx, burn_die } => {
            ends_turn = false;
            let p = &mut state.players[who as usize];
            if (hand_idx as usize) < p.hands.len() {
                let die_to_burn = if matches!(burn_die, DiceType::Unspecified) {
                    pick_canonical_tuning_die(reg, p)
                } else {
                    Some(burn_die)
                };
                if let Some(d) = die_to_burn {
                    let active_elem = reg.characters[p.active().def_idx as usize].element;
                    if p.dice.remove(d, 1) {
                        let tuned_card = p.hands.remove(hand_idx as usize);
                        p.dice.add(active_elem, 1);
                        state.push_history(
                            who,
                            history_kind::ELEMENTAL_TUNING,
                            1,
                            tuned_card.def_idx,
                        );
                    }
                }
            }
        }
        Action::SwitchActive(target_idx) => {
            let p = &mut state.players[who as usize];
            if (target_idx as usize) < MAX_CHARS
                && target_idx != p.active_idx
                && p.characters[target_idx as usize].is_alive()
            {
                let (cost, fast) = consume_switch_modifiers(reg, p);
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    p.dice.subtract_pool(used);
                    p.active_idx = target_idx;
                    p.plunging = PlungingStatus::Eligible;
                    on_char_become_active(reg, p, target_idx as usize);
                    let char_def_idx = p.characters[target_idx as usize].def_idx;
                    let spent = used.total();
                    ends_turn = !fast;
                    state.push_history(who, history_kind::SWITCH_ACTIVE, spent, char_def_idx);
                }
            }
        }
        Action::PlayCard {
            hand_idx,
            target_slot,
        } => {
            let p = &mut state.players[who as usize];
            if (hand_idx as usize) >= p.hands.len() {
                ends_turn = false;
            } else {
                let hc = p.hands.as_slice()[hand_idx as usize];
                let cdef = &reg.cards[hc.def_idx as usize];
                let cost = compute_card_cost_for_target(reg, p, hc, target_slot);
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    p.dice.subtract_pool(used);
                    if cost.energy > 0 {
                        let act = p.active_mut();
                        act.energy = act.energy.saturating_sub(cost.energy);
                    }
                    if cost.legend > 0 {
                        p.legend_used = true;
                    }
                    consume_card_cost_modifiers(reg, p, cdef, target_slot);
                    p.hands.remove(hand_idx as usize);
                    let spent = used.total();
                    ends_turn = !cdef.is_fast;

                    if cdef.is_food && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                        p.characters[(target_slot - 1) as usize].satiated = true;
                    }

                    match cdef.kind {
                        CardKind::Support => {
                            if p.supports.len() >= MAX_SUPPORTS {
                                p.supports.remove(0);
                            }
                            p.supports.push(SupportInst {
                                def_idx: hc.def_idx,
                                usage: cdef.initial_usage,
                                round_used: 0,
                                counter: 0,
                            });
                            recompute_listen_mask(reg, p);
                            if !cdef.play_ops.is_empty() {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                        CardKind::Equipment => {
                            let c_idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                                (target_slot - 1) as usize
                            } else {
                                p.active_idx as usize
                            };
                            let ch = &mut p.characters[c_idx];
                            match cdef.equipment_slot {
                                EquipmentSlot::Weapon => {
                                    ch.weapon_idx = hc.def_idx;
                                    ch.weapon_round_used = 0;
                                }
                                EquipmentSlot::Artifact => {
                                    ch.artifact_idx = hc.def_idx;
                                    ch.artifact_round_used = 0;
                                    ch.artifact_match_used = 0;
                                }
                                EquipmentSlot::Talent | EquipmentSlot::Technique => {
                                    ch.talent_idx = hc.def_idx;
                                    ch.talent_round_used = 0;
                                }
                            }
                            recompute_listen_mask(reg, p);
                            if !cdef.play_ops.is_empty() {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                        CardKind::Event => {
                            if cdef.official_id == CARD_LIGHTNING_STILETTO
                                && target_slot >= 1
                                && (target_slot as usize) <= MAX_CHARS
                            {
                                let t_idx = (target_slot - 1) as usize;
                                if p.active_idx as usize != t_idx && p.characters[t_idx].is_alive()
                                {
                                    p.active_idx = t_idx as u8;
                                    on_char_become_active(reg, p, t_idx);
                                }
                                // Lightning Stiletto triggers Stellar Restoration with Electro Infusion (no new Stiletto)
                                let pre_combat_len =
                                    state.players[who as usize].combat_statuses.len();
                                let opp = who ^ 1;
                                let def_idx = state.players[opp as usize].active_idx as usize;
                                apply_damage(
                                    reg,
                                    state,
                                    who,
                                    opp,
                                    def_idx,
                                    DamageType::Electro,
                                    3,
                                    SkillType::Elemental,
                                );
                                let act_idx = state.players[who as usize].active_idx as usize;
                                add_char_status(
                                    reg,
                                    &mut state.players[who as usize],
                                    act_idx,
                                    reg.electro_infusion_idx,
                                );
                                state.pending_post_skill = Some(PendingPostSkill {
                                    caster: who,
                                    skill_type: SkillType::Elemental,
                                    gain_energy: true,
                                    pre_combat_len: pre_combat_len as u8,
                                    skill_idx: INVALID_DEF,
                                });
                            } else {
                                execute_ops(
                                    reg,
                                    state,
                                    who,
                                    target_slot,
                                    cdef.play_ops,
                                    SkillType::Passive,
                                );
                            }
                        }
                    }
                    state.push_history(who, history_kind::PLAY_CARD, spent, hc.def_idx);
                } else {
                    ends_turn = false;
                }
            }
        }
        Action::UseSkill(slot) => {
            let active_def_idx = state.players[who as usize].active().def_idx;
            let active_def = &reg.characters[active_def_idx as usize];
            if let Some(&sidx) = active_def.skill_idxs.get(slot as usize) {
                let sdef = &reg.skills[sidx as usize];
                let eff_cost = compute_skill_cost(reg, &state.players[who as usize], sdef);
                let active_elem = active_def.element;
                let tmask = team_elem_mask(reg, &state.players[who as usize]);
                let pay_opt = state.players[who as usize].dice.canonical_payment(
                    eff_cost,
                    active_elem,
                    tmask,
                );
                if let Some(used) = pay_opt {
                    let p = &mut state.players[who as usize];
                    p.dice.subtract_pool(used);
                    if eff_cost.energy > 0 {
                        let act = p.active_mut();
                        act.energy = act.energy.saturating_sub(eff_cost.energy);
                    }
                    consume_skill_cost_modifiers(reg, p, sdef.skill_type, sdef.cost);
                    p.skills_used_this_round = p.skills_used_this_round.saturating_add(1);
                    if p.plunging == PlungingStatus::Eligible {
                        p.plunging = PlungingStatus::Consumed;
                    } else {
                        p.plunging = PlungingStatus::None;
                    }

                    let pre_combat_len = p.combat_statuses.len();
                    execute_skill_body(reg, state, who, 0, sdef);
                    state.push_history(who, history_kind::USE_SKILL, used.total(), sidx);
                    state.pending_post_skill = Some(PendingPostSkill {
                        caster: who,
                        skill_type: sdef.skill_type,
                        gain_energy: sdef.gain_energy,
                        pre_combat_len: pre_combat_len as u8,
                        skill_idx: sidx,
                    });
                }
            }
        }
        _ => {
            ends_turn = false;
        }
    }

    if check_winner(state) {
        state.pending_post_skill = None;
        return;
    }

    // Official GI-TCG ordering: `gainEnergy` happens after damage/gameEnd check, BEFORE `DefeatedSwitch`,
    // while `on useSkill` triggers (`SacrificialSword`, `RainbowBladework`, etc.) happen AFTER `DefeatedSwitch`.
    if let Some(ref mut pending) = state.pending_post_skill
        && pending.gain_energy
    {
        pending.gain_energy = false;
        let act = state.players[pending.caster as usize].active_mut();
        if act.is_alive() && act.energy < act.max_energy {
            act.energy += 1;
        }
    }

    let next_turn = if ends_turn { who ^ 1 } else { who };

    let opp = who ^ 1;
    if !state.players[opp as usize].active().is_alive()
        && state.players[opp as usize].alive_count() > 0
    {
        state.waiting = WaitingFor::DefeatedSwitch {
            who: opp,
            next_turn_after: next_turn,
        };
        return;
    }
    if !state.players[who as usize].active().is_alive()
        && state.players[who as usize].alive_count() > 0
    {
        state.waiting = WaitingFor::DefeatedSwitch {
            who,
            next_turn_after: next_turn,
        };
        return;
    }

    // No active KO -> finish post-skill immediately (gainEnergy + on useSkill triggers)
    if let Some(pending) = state.pending_post_skill.take() {
        finish_post_skill(reg, state, pending);
        if check_winner(state) {
            return;
        }
        if !state.players[opp as usize].active().is_alive()
            && state.players[opp as usize].alive_count() > 0
        {
            state.waiting = WaitingFor::DefeatedSwitch {
                who: opp,
                next_turn_after: next_turn,
            };
            return;
        }
        if !state.players[who as usize].active().is_alive()
            && state.players[who as usize].alive_count() > 0
        {
            state.waiting = WaitingFor::DefeatedSwitch {
                who,
                next_turn_after: next_turn,
            };
            return;
        }
    }

    enter_action_turn(reg, state, next_turn);
}

fn finish_post_skill(reg: &Registry, state: &mut GameState, pending: PendingPostSkill) {
    if pending.gain_energy {
        let act = state.players[pending.caster as usize].active_mut();
        if act.is_alive() && act.energy < act.max_energy {
            act.energy += 1;
        }
    }
    let skill_official_id = if pending.skill_idx != INVALID_DEF {
        reg.skills[pending.skill_idx as usize].official_id
    } else {
        0
    };
    trigger_after_skill(
        reg,
        state,
        pending.caster,
        pending.skill_type,
        pending.pre_combat_len as usize,
        skill_official_id,
    );
}

fn trigger_after_skill(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    skill_type: SkillType,
    pre_combat_len: usize,
    skill_official_id: OfficialId,
) {
    // 0. Fischl Oz01 (Stellar Predator) follow-up after Fischl's Normal Attack
    if skill_type == SkillType::Normal {
        let active_def_id =
            reg.characters[state.players[who as usize].active().def_idx as usize].official_id;
        if active_def_id == CHAR_FISCHL
            && let Some(oz_pos) = state.players[who as usize]
                .summons
                .iter()
                .position(|s| s.def_idx == reg.oz01_summon_idx)
        {
            let mut remove_oz = false;
            if let Some(sm) = state.players[who as usize].summons.get_mut(oz_pos) {
                sm.usage = sm.usage.saturating_sub(1);
                if sm.usage == 0 {
                    remove_oz = true;
                }
            }
            if remove_oz {
                state.players[who as usize].summons.remove(oz_pos);
                recompute_listen_mask(reg, &mut state.players[who as usize]);
            }
            let opp = who ^ 1;
            let def_idx = state.players[opp as usize].active_idx as usize;
            apply_damage(
                reg,
                state,
                who,
                opp,
                def_idx,
                DamageType::Electro,
                2,
                SkillType::Passive,
            );
        }
    }

    // 0b. Bennett Inspiration Field (`113031`) post-skill heal when active HP <= 6
    if state.players[who as usize]
        .combat_statuses
        .iter()
        .any(|s| s.def_idx == reg.inspiration_field_idx)
    {
        let act = state.players[who as usize].active_mut();
        if act.is_alive() && act.hp <= 6 {
            act.hp = (act.hp + 2).min(act.max_hp);
        }
    }

    if (state.players[who as usize].listen_mask & event_mask::ON_USE_SKILL) == 0 {
        return;
    }

    // 1. Equipped weapon `AfterSkillOps` (e.g. Sacrificial Sword generates 1 die on Elemental Skill,
    //    Vortex Vanquisher replenishes +1 shield on Elemental Skill)
    let active_idx = state.players[who as usize].active_idx as usize;
    let w_idx = state.players[who as usize].characters[active_idx].weapon_idx;
    if w_idx != INVALID_DEF {
        for tr in reg.cards[w_idx as usize].ongoing_triggers {
            if let TriggerKind::AfterSkillOps {
                skill_filter,
                per_round_limit,
                ops,
            } = *tr
            {
                let used = state.players[who as usize].characters[active_idx].weapon_round_used;
                if skill_filter.is_none_or(|sf| sf == skill_type)
                    && (per_round_limit == 0 || used < per_round_limit)
                {
                    state.players[who as usize].characters[active_idx].weapon_round_used += 1;
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                }
            }
        }
    }

    // 2. Pre-existing combat statuses (e.g. Xingqiu Rainbow Bladework, Xiangling Pyronado)
    // Statuses created during this skill itself (`idx >= pre_combat_len`) do NOT trigger immediately.
    let mut i = 0;
    let mut limit = pre_combat_len.min(state.players[who as usize].combat_statuses.len());
    while i < limit {
        let st = state.players[who as usize].combat_statuses.as_slice()[i];
        let mut remove = false;
        match reg.statuses[st.def_idx as usize].trigger {
            TriggerKind::AfterNormalAttack { ops } if skill_type == SkillType::Normal => {
                if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i) {
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    state.players[who as usize].combat_statuses.remove(i);
                    limit = limit.saturating_sub(1);
                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                }
                execute_ops(reg, state, who, 0, ops, SkillType::Passive);
            }
            TriggerKind::AfterSkillOps {
                skill_filter,
                per_round_limit,
                ops,
            } if !(reg.statuses[st.def_idx as usize].official_id == STATUS_PYRONADO
                && skill_official_id == SKILL_PYRONADO)
                && skill_filter.is_none_or(|sf| sf == skill_type)
                && (per_round_limit == 0 || st.round_used < per_round_limit) =>
            {
                if let Some(st_mut) = state.players[who as usize].combat_statuses.get_mut(i) {
                    st_mut.round_used += 1;
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    state.players[who as usize].combat_statuses.remove(i);
                    limit = limit.saturating_sub(1);
                    recompute_listen_mask(reg, &mut state.players[who as usize]);
                }
                execute_ops(reg, state, who, 0, ops, SkillType::Passive);
            }
            _ => {}
        }
        if !remove {
            i += 1;
        }
    }
}

fn execute_skill_body(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    sdef: &crate::card_def::SkillDef,
) {
    let opp = who ^ 1;
    if sdef.official_id == SKILL_SEARING_ONSLAUGHT {
        let count = state.players[who as usize].active().elem_skill_used_round;
        let base_dmg = if count == 2 { 5 } else { 3 };
        state.players[who as usize]
            .active_mut()
            .elem_skill_used_round = count.saturating_add(1);
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Pyro,
            base_dmg,
            sdef.skill_type,
        );
        return;
    }
    if sdef.official_id == SKILL_STELLAR_RESTORATION {
        let def_idx = state.players[opp as usize].active_idx as usize;
        apply_damage(
            reg,
            state,
            who,
            opp,
            def_idx,
            DamageType::Electro,
            3,
            sdef.skill_type,
        );
        let stiletto_pos = state.players[who as usize]
            .hands
            .iter()
            .position(|h| h.def_idx == reg.lightning_stiletto_card_idx);
        if let Some(pos) = stiletto_pos {
            state.players[who as usize].hands.remove(pos);
            let act_idx = state.players[who as usize].active_idx as usize;
            add_char_status(
                reg,
                &mut state.players[who as usize],
                act_idx,
                reg.electro_infusion_idx,
            );
        } else if state.players[who as usize].hands.len() < MAX_HANDS {
            state.players[who as usize].hands.push(HandCard {
                def_idx: reg.lightning_stiletto_card_idx,
                cost_delta: 0,
            });
        }
        return;
    }
    let pre_opp_aura = state.players[opp as usize].active().aura;
    execute_ops(reg, state, who, target_slot, sdef.ops, sdef.skill_type);
    if sdef.official_id == SKILL_SUCROSE_BURST {
        // Large Wind Spirit (`115011`) absorbs the element Swirled by Sucrose's Burst itself
        let absorbed = match pre_opp_aura {
            Aura::Cryo | Aura::CryoDendro => DamageType::Cryo as u8,
            Aura::Hydro => DamageType::Hydro as u8,
            Aura::Pyro => DamageType::Pyro as u8,
            Aura::Electro => DamageType::Electro as u8,
            _ => 0,
        };
        if absorbed != 0 {
            for sm in state.players[who as usize].summons.iter_mut() {
                if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                    && sm.round_used == 0
                {
                    sm.round_used = absorbed;
                }
            }
        }
    }
    if sdef.official_id == SKILL_DANCE_OF_HAFTKARSVAR {
        let p = &mut state.players[who as usize];
        let mut has_hydro = false;
        let mut has_dendro = false;
        let mut has_other = false;
        for ch in &p.characters {
            match reg.characters[ch.def_idx as usize].element {
                DiceType::Hydro => has_hydro = true,
                DiceType::Dendro => has_dendro = true,
                _ => has_other = true,
            }
        }
        if has_hydro && has_dendro && !has_other {
            add_combat_status(reg, p, reg.golden_chalice_idx);
        }
    } else if sdef.official_id == 12083 {
        // Nilou Burst (`12083`): also applies Lingering Aeon to `$.opp.next` (in addition to `$.opp.active`)
        let opp_p = &mut state.players[opp as usize];
        if let Some(next_idx) = opp_p.next_alive_idx(opp_p.active_idx)
            && next_idx != opp_p.active_idx
        {
            add_char_status(reg, opp_p, next_idx as usize, reg.lingering_aeon_idx);
        }
    }
}

fn execute_ops(
    reg: &Registry,
    state: &mut GameState,
    who: u8,
    target_slot: u8,
    ops: &[EffectOp],
    skill_type: SkillType,
) {
    let opp = who ^ 1;
    for &op in ops {
        if check_winner(state) {
            return;
        }
        match op {
            EffectOp::DamageActive {
                mut dmg_type,
                value,
            } => {
                if skill_type == SkillType::Normal && dmg_type == DamageType::Physical {
                    let act = state.players[who as usize].active();
                    for st in act.statuses.iter() {
                        if let TriggerKind::InfuseNormal { dmg_type: infused } =
                            reg.statuses[st.def_idx as usize].trigger
                        {
                            dmg_type = infused;
                            break;
                        }
                    }
                }
                let target_idx = state.players[opp as usize].active_idx as usize;
                apply_damage(
                    reg, state, who, opp, target_idx, dmg_type, value, skill_type,
                );
            }
            EffectOp::DamageOppStandby { dmg_type, value } => {
                let opp_active = state.players[opp as usize].active_idx as usize;
                for c in 0..MAX_CHARS {
                    if c != opp_active && state.players[opp as usize].characters[c].is_alive() {
                        apply_damage(reg, state, who, opp, c, dmg_type, value, SkillType::Passive);
                    }
                }
            }
            EffectOp::HealTarget { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.hp = (ch.hp + value).min(ch.max_hp);
                }
            }
            EffectOp::HealAllMy { value } => {
                for ch in &mut state.players[who as usize].characters {
                    if ch.is_alive() {
                        ch.hp = (ch.hp + value).min(ch.max_hp);
                    }
                }
            }
            EffectOp::DrawCards { count } => {
                draw_cards(&mut state.players[who as usize], count as usize);
            }
            EffectOp::GenerateDice { dice_type, count } => {
                let p = &mut state.players[who as usize];
                let d = if matches!(dice_type, DiceType::Unspecified) {
                    reg.characters[p.active().def_idx as usize].element
                } else {
                    dice_type
                };
                p.dice.add(d, count);
            }
            EffectOp::GainEnergy { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.energy = (ch.energy + value).min(ch.max_energy);
                }
            }
            EffectOp::GainStandbyEnergy { value } => {
                let p = &mut state.players[who as usize];
                let act = p.active_idx as usize;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != act && ch.is_alive() {
                        ch.energy = (ch.energy + value).min(ch.max_energy);
                    }
                }
            }
            EffectOp::SelfDamage { value, min_hp } => {
                let act = state.players[who as usize].active_idx as usize;
                let ch = state.players[who as usize].characters[act];
                if ch.is_alive() && ch.hp >= min_hp {
                    apply_damage(
                        reg,
                        state,
                        who,
                        who,
                        act,
                        DamageType::Piercing,
                        value,
                        SkillType::Passive,
                    );
                }
            }
            EffectOp::CreateSummon { summon_idx } => {
                let mut resolved_idx = summon_idx;
                if summon_idx == reg.oz_summon_idx {
                    let active = state.players[who as usize].active();
                    if active.talent_idx != INVALID_DEF
                        && reg.cards[active.talent_idx as usize].official_id
                            == CARD_STELLAR_PREDATOR
                    {
                        resolved_idx = reg.oz01_summon_idx;
                    }
                }
                add_summon(reg, &mut state.players[who as usize], resolved_idx);
            }
            EffectOp::AddCombatStatus { status_idx } => {
                add_combat_status(reg, &mut state.players[who as usize], status_idx);
            }
            EffectOp::AddCharStatus { status_idx, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let char_idx = if !on_opp && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS
                {
                    (target_slot - 1) as usize
                } else {
                    state.players[owner as usize].active_idx as usize
                };
                add_char_status(
                    reg,
                    &mut state.players[owner as usize],
                    char_idx,
                    status_idx,
                );
            }
            EffectOp::ConvertToOmni { count } => {
                let p = &mut state.players[who as usize];
                let mut left = count;
                for idx in 0..7 {
                    if left == 0 {
                        break;
                    }
                    let take = p.dice.count_idx(idx).min(left);
                    if take > 0 {
                        p.dice.remove(DiceType::from_idx(idx), take);
                        p.dice.add(DiceType::Omni, take);
                        left -= take;
                    }
                }
            }
            EffectOp::SwitchNextMyChar => {
                let p = &mut state.players[who as usize];
                if let Some(next) = p.next_alive_idx(p.active_idx) {
                    p.active_idx = next;
                    on_char_become_active(reg, p, next as usize);
                }
            }
            EffectOp::ForceSwitchOpp { prev } => {
                let p = &mut state.players[opp as usize];
                let next_opt = if prev {
                    p.prev_alive_idx(p.active_idx)
                } else {
                    p.next_alive_idx(p.active_idx)
                };
                if let Some(next) = next_opt
                    && next != p.active_idx
                {
                    p.active_idx = next;
                    on_char_become_active(reg, p, next as usize);
                }
            }
            EffectOp::ApplySelfAura { dmg_type } => {
                let lunar = state.players[who as usize].lunar_flags;
                let act_idx = state.players[who as usize].active_idx as usize;
                if state.players[who as usize].characters[act_idx].is_alive() {
                    let (new_aura, reaction) = resolve_reaction(
                        state.players[who as usize].characters[act_idx].aura,
                        dmg_type,
                        lunar,
                    );
                    state.players[who as usize].characters[act_idx].aura = new_aura;
                    match reaction {
                        Some(Reaction::Frozen) => {
                            add_char_status(
                                reg,
                                &mut state.players[who as usize],
                                act_idx,
                                reg.frozen_status_idx,
                            );
                        }
                        Some(Reaction::Bloom | Reaction::LunarBloom) => {
                            let opp_has_bounty = state.players[opp as usize]
                                .combat_statuses
                                .iter()
                                .any(|s| s.def_idx == reg.golden_chalice_idx);
                            if opp_has_bounty {
                                add_summon(
                                    reg,
                                    &mut state.players[opp as usize],
                                    reg.bountiful_core_idx,
                                );
                            } else {
                                add_combat_status(
                                    reg,
                                    &mut state.players[opp as usize],
                                    reg.dendro_core_idx,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            EffectOp::CreateHandCard { card_idx } => {
                let p = &mut state.players[who as usize];
                let already_has = p.hands.iter().any(|h| h.def_idx == card_idx);
                if !already_has && p.hands.len() < MAX_HANDS {
                    p.hands.push(HandCard {
                        def_idx: card_idx,
                        cost_delta: 0,
                    });
                }
            }
            EffectOp::TriggerSkill { skill_idx } => {
                let sdef = &reg.skills[skill_idx as usize];
                let pre_combat_len = state.players[who as usize].combat_statuses.len();
                execute_skill_body(reg, state, who, target_slot, sdef);
                state.pending_post_skill = Some(PendingPostSkill {
                    caster: who,
                    skill_type: sdef.skill_type,
                    gain_energy: sdef.gain_energy,
                    pre_combat_len: pre_combat_len as u8,
                    skill_idx,
                });
            }
            EffectOp::GainShield { .. } => {
                add_combat_status(
                    reg,
                    &mut state.players[who as usize],
                    reg.crystallize_shield_idx,
                );
            }
            EffectOp::AddShieldToCombatStatus { value } => {
                let p = &mut state.players[who as usize];
                for st in p.combat_statuses.iter_mut() {
                    if matches!(
                        reg.statuses[st.def_idx as usize].trigger,
                        TriggerKind::ReduceDamage {
                            is_shield: true,
                            ..
                        }
                    ) {
                        st.usage = st.usage.saturating_add(value.max(0) as u8);
                        break;
                    }
                }
            }
            EffectOp::TransferStandbyEnergy => {
                let p = &mut state.players[who as usize];
                let active_idx = p.active_idx as usize;
                let mut gained = 0u8;
                for (i, ch) in p.characters.iter_mut().enumerate() {
                    if i != active_idx && gained < 2 && ch.is_alive() && ch.energy > 0 {
                        ch.energy -= 1;
                        gained += 1;
                    }
                }
                if gained > 0 && p.characters[active_idx].is_alive() {
                    let max_e = p.characters[active_idx].max_energy;
                    p.characters[active_idx].energy =
                        (p.characters[active_idx].energy + gained).min(max_e);
                }
            }
            EffectOp::IncreaseMaxHp { value } => {
                let p = &mut state.players[who as usize];
                let idx = if target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    p.active_idx as usize
                };
                let ch = &mut p.characters[idx];
                if ch.is_alive() {
                    ch.max_hp = ch.max_hp.saturating_add(value).min(30);
                    ch.hp = ch.hp.saturating_add(value).min(ch.max_hp);
                }
            }
            EffectOp::DiscardLowestHand => {
                let p = &mut state.players[who as usize];
                if !p.hands.is_empty() {
                    let mut best_i = 0usize;
                    let mut min_cost = u8::MAX;
                    for (i, h) in p.hands.iter().enumerate() {
                        let c = reg.cards[h.def_idx as usize].cost.total_dice();
                        if c < min_cost {
                            min_cost = c;
                            best_i = i;
                        }
                    }
                    p.hands.remove(best_i);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_damage(
    reg: &Registry,
    state: &mut GameState,
    attacker: u8,
    defender: u8,
    target_idx: usize,
    dmg_type: DamageType,
    base_value: i8,
    skill_type: SkillType,
) {
    if !state.players[defender as usize].characters[target_idx].is_alive() {
        return;
    }
    let mut dmg = base_value;

    let target_aura = state.players[defender as usize].characters[target_idx].aura;
    let lunar = state.players[attacker as usize].lunar_flags;
    let (new_aura, reaction) = resolve_reaction(target_aura, dmg_type, lunar);
    state.players[defender as usize].characters[target_idx].aura = new_aura;

    if let Some(r) = reaction {
        dmg += reaction_bonus_damage(r);
    }

    // Frozen Shatter: Physical or Pyro damage against a Frozen target deals +2 and removes Frozen
    if matches!(dmg_type, DamageType::Physical | DamageType::Pyro)
        && let Some(fpos) = state.players[defender as usize].characters[target_idx]
            .statuses
            .iter()
            .position(|s| s.def_idx == reg.frozen_status_idx)
    {
        state.players[defender as usize].characters[target_idx]
            .statuses
            .remove(fpos);
        dmg += 2;
    }

    let defender_hp = state.players[defender as usize].characters[target_idx].hp;
    if dmg_type != DamageType::Piercing
        && (state.players[attacker as usize].listen_mask & event_mask::ON_INCREASE_DAMAGE) != 0
    {
        dmg = apply_increase_damage_hooks(
            reg,
            &mut state.players[attacker as usize],
            dmg,
            dmg_type,
            skill_type,
            defender_hp,
        );
    }

    let is_defender_active = state.players[defender as usize].active_idx as usize == target_idx;
    if dmg_type != DamageType::Piercing
        && dmg > 0
        && (state.players[defender as usize].listen_mask & event_mask::ON_REDUCE_DAMAGE) != 0
    {
        dmg = apply_reduce_damage_hooks(
            reg,
            &mut state.players[defender as usize],
            target_idx,
            is_defender_active,
            dmg,
        );
    }

    let mut defeated_now = false;
    if dmg > 0 {
        let ch = &mut state.players[defender as usize].characters[target_idx];
        let was_alive = ch.is_alive();
        ch.hp = (ch.hp - dmg).max(0);
        if was_alive && ch.hp == 0 {
            defeated_now = true;
            ch.alive = false;
            ch.aura = Aura::None;
            ch.energy = 0;
            ch.statuses.clear();
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
    }
    if defeated_now {
        // Gambler's Earrings (`312004`): active character gains +2 Omni on enemy KO (max 3/match)
        let att = &mut state.players[attacker as usize];
        let a_idx = att.active_idx as usize;
        let art = att.characters[a_idx].artifact_idx;
        if art != INVALID_DEF
            && reg.cards[art as usize].official_id == CARD_GAMBLERS_EARRINGS
            && att.characters[a_idx].is_alive()
            && att.characters[a_idx].artifact_match_used < 3
        {
            att.characters[a_idx].artifact_match_used += 1;
            att.dice.add(DiceType::Omni, 2);
        }
    }

    if let Some(r) = reaction {
        match r {
            Reaction::Overloaded => {
                if is_defender_active && state.players[defender as usize].alive_count() > 0 {
                    let p = &mut state.players[defender as usize];
                    if let Some(next) = p.next_alive_idx(p.active_idx)
                        && next != p.active_idx
                    {
                        p.active_idx = next;
                        on_char_become_active(reg, p, next as usize);
                    }
                }
            }
            Reaction::Superconduct | Reaction::ElectroCharged | Reaction::LunarElectroCharged => {
                for c in 0..MAX_CHARS {
                    if c != target_idx && state.players[defender as usize].characters[c].is_alive()
                    {
                        apply_damage(
                            reg,
                            state,
                            attacker,
                            defender,
                            c,
                            DamageType::Piercing,
                            1,
                            SkillType::Passive,
                        );
                    }
                }
            }
            Reaction::Frozen => {
                if state.players[defender as usize].characters[target_idx].is_alive() {
                    add_char_status(
                        reg,
                        &mut state.players[defender as usize],
                        target_idx,
                        reg.frozen_status_idx,
                    );
                }
            }
            Reaction::SwirlCryo
            | Reaction::SwirlHydro
            | Reaction::SwirlPyro
            | Reaction::SwirlElectro => {
                if let Some(swirl_elem) = r.swirl_damage_type() {
                    // Large Wind Spirit (`115011`): absorbs first Swirled element (stored in `round_used`)
                    for sm in state.players[attacker as usize].summons.iter_mut() {
                        if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                            && sm.round_used == 0
                        {
                            sm.round_used = swirl_elem as u8;
                        }
                    }
                    for c in 0..MAX_CHARS {
                        if c != target_idx
                            && state.players[defender as usize].characters[c].is_alive()
                        {
                            apply_damage(
                                reg,
                                state,
                                attacker,
                                defender,
                                c,
                                swirl_elem,
                                1,
                                SkillType::Passive,
                            );
                        }
                    }
                }
            }
            Reaction::CrystallizeCryo
            | Reaction::CrystallizeHydro
            | Reaction::CrystallizePyro
            | Reaction::CrystallizeElectro
            | Reaction::LunarCrystallizeHydro => {
                add_combat_status(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.crystallize_shield_idx,
                );
            }
            Reaction::Burning => {
                add_summon(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.burning_flame_summon_idx,
                );
            }
            Reaction::Bloom | Reaction::LunarBloom => {
                let has_bounty = state.players[attacker as usize]
                    .combat_statuses
                    .iter()
                    .any(|s| s.def_idx == reg.golden_chalice_idx);
                if has_bounty {
                    add_summon(
                        reg,
                        &mut state.players[attacker as usize],
                        reg.bountiful_core_idx,
                    );
                } else {
                    add_combat_status(
                        reg,
                        &mut state.players[attacker as usize],
                        reg.dendro_core_idx,
                    );
                }
            }
            Reaction::Quicken => {
                add_combat_status(
                    reg,
                    &mut state.players[attacker as usize],
                    reg.catalyze_field_idx,
                );
            }
            Reaction::Melt | Reaction::Vaporize => {}
        }
    }
}

fn apply_increase_damage_hooks(
    reg: &Registry,
    p: &mut PlayerState,
    mut dmg: i8,
    dmg_type: DamageType,
    skill_type: SkillType,
    defender_hp: i8,
) -> i8 {
    let active_idx = p.active_idx as usize;
    let active_hp = p.characters[active_idx].hp.max(0) as u8;
    let has_shield = p.combat_statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].trigger,
            TriggerKind::ReduceDamage {
                is_shield: true,
                ..
            }
        )
    }) || p.characters[active_idx].statuses.iter().any(|st| {
        matches!(
            reg.statuses[st.def_idx as usize].trigger,
            TriggerKind::ReduceDamage {
                is_shield: true,
                ..
            }
        )
    });

    // 0. Dominance of Earth (`216031`) boosts friendly Geo summon damage when Zhongli has HP >= 7
    if skill_type == SkillType::Passive && dmg_type == DamageType::Geo {
        for ch in &mut p.characters {
            if ch.is_alive()
                && ch.hp >= 7
                && ch.talent_idx != INVALID_DEF
                && reg.cards[ch.talent_idx as usize].official_id == CARD_DOMINANCE_OF_EARTH
                && ch.talent_round_used < 3
            {
                dmg += 1;
                ch.talent_round_used += 1;
                break;
            }
        }
    }

    // 1. Equipped Weapon / Talent damage bonus (e.g. Wolf's Gravestone / Skyward Harp / Vortex Vanquisher / Dominance of Earth)
    if skill_type != SkillType::Passive {
        let w_idx = p.characters[active_idx].weapon_idx;
        if w_idx != INVALID_DEF {
            if reg.cards[w_idx as usize].official_id == CARD_WOLFS_GRAVESTONE && defender_hp <= 6 {
                // Wolf's Gravestone deals +3 total (+1 base + 2 bonus) against targets with HP <= 6
                dmg += 2;
            }
            for tr in reg.cards[w_idx as usize].ongoing_triggers {
                if let TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    per_round_limit,
                    min_hp,
                    require_shield,
                    ..
                } = *tr
                {
                    let used = p.characters[active_idx].weapon_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && (per_round_limit == 0 || used < per_round_limit)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        dmg += delta;
                        if per_round_limit > 0 {
                            p.characters[active_idx].weapon_round_used += 1;
                        }
                    }
                }
            }
        }
        let t_idx = p.characters[active_idx].talent_idx;
        if t_idx != INVALID_DEF {
            for tr in reg.cards[t_idx as usize].ongoing_triggers {
                if let TriggerKind::IncreaseDamage {
                    delta,
                    skill_filter,
                    elem_mask,
                    per_round_limit,
                    min_hp,
                    require_shield,
                    ..
                } = *tr
                {
                    let used = p.characters[active_idx].talent_round_used;
                    if skill_filter.is_none_or(|sf| sf == skill_type)
                        && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                        && (per_round_limit == 0 || used < per_round_limit)
                        && active_hp >= min_hp
                        && (!require_shield || has_shield)
                    {
                        dmg += delta;
                        if per_round_limit > 0 {
                            p.characters[active_idx].talent_round_used += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Active character statuses
    let mut removed_any = false;
    let mut i = 0;
    while i < p.characters[active_idx].statuses.len() {
        let st = p.characters[active_idx].statuses.as_slice()[i];
        let mut remove = false;
        if let TriggerKind::IncreaseDamage {
            delta,
            skill_filter,
            elem_mask,
            consume_usage,
            ..
        } = reg.statuses[st.def_idx as usize].trigger
            && skill_filter.is_none_or(|sf| sf == skill_type)
            && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
        {
            dmg += delta;
            if consume_usage {
                let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
        }
        if remove {
            p.characters[active_idx].statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    // 3. Combat statuses
    let mut double_triggered = false;
    let mut j = 0;
    while j < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        match reg.statuses[st.def_idx as usize].trigger {
            TriggerKind::IncreaseDamage {
                delta,
                skill_filter,
                elem_mask,
                consume_usage,
                min_hp,
                require_shield,
                ..
            } => {
                let skill_ok = if st.def_idx == reg.inspiration_field_idx {
                    skill_type != SkillType::Passive
                } else {
                    skill_filter.is_none_or(|sf| sf == skill_type)
                };
                if skill_ok
                    && (elem_mask == 0 || (elem_mask & (1u16 << (dmg_type as u8))) != 0)
                    && active_hp >= min_hp
                    && (!require_shield || has_shield)
                {
                    dmg += delta;
                    if consume_usage {
                        let st_mut = p.combat_statuses.get_mut(j).unwrap();
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                }
            }
            TriggerKind::DoubleDamage { consume_usage } if skill_type != SkillType::Passive => {
                double_triggered = true;
                if consume_usage {
                    let st_mut = p.combat_statuses.get_mut(j).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
            _ => {}
        }
        if remove {
            p.combat_statuses.remove(j);
            removed_any = true;
        } else {
            j += 1;
        }
    }
    if double_triggered {
        dmg = dmg.saturating_mul(2);
    }
    if removed_any {
        recompute_listen_mask(reg, p);
    }
    dmg
}

fn apply_reduce_damage_hooks(
    reg: &Registry,
    p: &mut PlayerState,
    target_idx: usize,
    is_active: bool,
    mut dmg: i8,
) -> i8 {
    let mut removed_any = false;
    let mut i = 0;
    while i < p.characters[target_idx].statuses.len() && dmg > 0 {
        let st = p.characters[target_idx].statuses.as_slice()[i];
        let mut remove = false;
        if let TriggerKind::ReduceDamage {
            delta,
            min_trigger_dmg,
            consume_usage,
            ..
        } = reg.statuses[st.def_idx as usize].trigger
            && dmg >= min_trigger_dmg
        {
            dmg = (dmg - delta).max(0);
            if consume_usage {
                let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
        }
        if remove {
            p.characters[target_idx].statuses.remove(i);
            removed_any = true;
        } else {
            i += 1;
        }
    }

    if !is_active || dmg <= 0 {
        if removed_any {
            recompute_listen_mask(reg, p);
        }
        return dmg;
    }

    let mut s = 0;
    while s < p.summons.len() && dmg > 0 {
        let sm = p.summons.as_slice()[s];
        if sm.def_idx == reg.reflection_summon_idx && sm.round_used == 0 {
            dmg = (dmg - 1).max(0);
            p.summons.get_mut(s).unwrap().round_used = 1;
        }
        s += 1;
    }

    let mut j = 0;
    while j < p.combat_statuses.len() && dmg > 0 {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        if let TriggerKind::ReduceDamage {
            delta,
            min_trigger_dmg,
            is_shield,
            consume_usage,
        } = reg.statuses[st.def_idx as usize].trigger
            && dmg >= min_trigger_dmg
        {
            if is_shield {
                let absorb = (st.usage as i8).min(dmg);
                dmg -= absorb;
                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                st_mut.usage -= absorb as u8;
                if st_mut.usage == 0 {
                    remove = true;
                }
            } else {
                dmg = (dmg - delta).max(0);
                if consume_usage {
                    let st_mut = p.combat_statuses.get_mut(j).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
        }
        if remove {
            p.combat_statuses.remove(j);
            removed_any = true;
        } else {
            j += 1;
        }
    }

    if removed_any {
        recompute_listen_mask(reg, p);
    }
    dmg
}

#[inline]
fn add_summon(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.summons[def_idx as usize];
    // Oz01 (`114012`) conflicts with & replaces base Oz (`114011`)
    if def_idx == reg.oz01_summon_idx
        && let Some(pos) = p
            .summons
            .iter()
            .position(|s| s.def_idx == reg.oz_summon_idx)
    {
        p.summons.remove(pos);
    } else if def_idx == reg.oz_summon_idx
        && let Some(sm) = p
            .summons
            .iter_mut()
            .find(|s| s.def_idx == reg.oz01_summon_idx)
    {
        sm.usage = sm.usage.max(sdef.initial_usage).min(sdef.max_usage);
        return;
    }
    for sm in p.summons.iter_mut() {
        if sm.def_idx == def_idx {
            if sdef.append_usage {
                sm.usage = sm
                    .usage
                    .saturating_add(sdef.initial_usage)
                    .min(sdef.max_usage);
            } else {
                sm.usage = sm.usage.max(sdef.initial_usage).min(sdef.max_usage);
            }
            if def_idx == reg.reflection_summon_idx {
                sm.round_used = 0;
            }
            return;
        }
    }
    if p.summons.len() < MAX_SUMMONS {
        p.summons.push(SummonInst {
            def_idx,
            usage: sdef.initial_usage,
            round_used: 0,
        });
        p.listen_mask |= sdef.listen_mask;
    }
}

#[inline]
fn add_combat_status(reg: &Registry, p: &mut PlayerState, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    for st in p.combat_statuses.iter_mut() {
        if st.def_idx == def_idx {
            if def_idx == reg.crystallize_shield_idx {
                st.usage = st.usage.saturating_add(1).min(2);
            } else {
                // Take max without clamping down shields boosted above initial_usage (e.g. Vortex Vanquisher)
                st.usage = st.usage.max(sdef.initial_usage);
            }
            return;
        }
    }
    p.combat_statuses.push(StatusInst {
        def_idx,
        usage: sdef.initial_usage,
        round_used: 0,
        duration: if sdef.one_duration { 1 } else { 0 },
        counter: 0,
    });
    p.listen_mask |= sdef.listen_mask;
}

#[inline]
fn add_char_status(reg: &Registry, p: &mut PlayerState, char_idx: usize, def_idx: DefIdx) {
    let sdef = &reg.statuses[def_idx as usize];
    let ch = &mut p.characters[char_idx];
    for st in ch.statuses.iter_mut() {
        if st.def_idx == def_idx {
            st.usage = st.usage.max(sdef.initial_usage).min(sdef.max_usage);
            return;
        }
    }
    ch.statuses.push(StatusInst {
        def_idx,
        usage: sdef.initial_usage,
        round_used: 0,
        duration: if sdef.one_duration { 1 } else { 0 },
        counter: 0,
    });
    p.listen_mask |= sdef.listen_mask;
}

fn run_end_phase(reg: &Registry, state: &mut GameState) {
    state.phase = Phase::End;
    for p in &mut state.players {
        p.declared_end = false;
    }
    state.end_phase_order_idx = 0;
    state.end_phase_summon_idx = 0;
    state.end_phase_summon_limit = 0;
    continue_end_phase(reg, state);
}

fn continue_end_phase(reg: &Registry, state: &mut GameState) {
    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    let order = [first, first ^ 1];

    while (state.end_phase_order_idx as usize) < 2 {
        if check_winner(state) {
            return;
        }
        let o_idx = state.end_phase_order_idx;
        let who = order[o_idx as usize];
        let opp = who ^ 1;

        if (state.players[who as usize].listen_mask & event_mask::ON_END_PHASE) != 0 {
            // 0. Character end-phase debuffs/statuses on `who` (e.g. Nilou's Lingering Aeon)
            if state.end_phase_summon_idx == 0 {
                for c_idx in 0..MAX_CHARS {
                    if check_winner(state) {
                        return;
                    }
                    let mut k = 0;
                    while k < state.players[who as usize].characters[c_idx].statuses.len() {
                        let st = state.players[who as usize].characters[c_idx]
                            .statuses
                            .as_slice()[k];
                        let mut remove = false;
                        if st.def_idx == reg.lingering_aeon_idx {
                            if let Some(st_mut) = state.players[who as usize].characters[c_idx]
                                .statuses
                                .get_mut(k)
                            {
                                st_mut.usage = st_mut.usage.saturating_sub(1);
                                if st_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            if remove {
                                state.players[who as usize].characters[c_idx]
                                    .statuses
                                    .remove(k);
                            }
                            if state.players[who as usize].characters[c_idx].is_alive() {
                                apply_damage(
                                    reg,
                                    state,
                                    opp,
                                    who,
                                    c_idx,
                                    DamageType::Hydro,
                                    2,
                                    SkillType::Passive,
                                );
                            }
                        }
                        if !remove {
                            k += 1;
                        }
                    }
                }
                state.end_phase_summon_idx = 1;
                state.end_phase_summon_limit = state.players[who as usize].summons.len() as u8;
                if check_winner(state) {
                    return;
                }
                if !state.players[who as usize].active().is_alive()
                    && state.players[who as usize].alive_count() > 0
                {
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // 1. Pre-existing summons belonging to `who` (summons spawned DURING End Phase wait until next round)
            let mut i = state.end_phase_summon_idx.saturating_sub(1) as usize;
            let mut limit = (state.end_phase_summon_limit as usize)
                .min(state.players[who as usize].summons.len());
            while i < limit {
                if check_winner(state) {
                    return;
                }
                let sm = state.players[who as usize].summons.as_slice()[i];
                let mut remove = false;
                if let TriggerKind::EndPhaseOps { ops } = reg.summons[sm.def_idx as usize].trigger {
                    if let Some(sm_mut) = state.players[who as usize].summons.get_mut(i) {
                        sm_mut.usage = sm_mut.usage.saturating_sub(1);
                        if sm_mut.usage == 0 {
                            remove = true;
                        }
                    }
                    if remove {
                        state.players[who as usize].summons.remove(i);
                        limit = limit.saturating_sub(1);
                    }
                    if reg.summons[sm.def_idx as usize].official_id == SUMMON_LARGE_WIND_SPIRIT
                        && sm.round_used != 0
                    {
                        let absorbed = match sm.round_used {
                            1 => DamageType::Cryo,
                            2 => DamageType::Hydro,
                            3 => DamageType::Pyro,
                            4 => DamageType::Electro,
                            _ => DamageType::Anemo,
                        };
                        let def_idx = state.players[opp as usize].active_idx as usize;
                        apply_damage(
                            reg,
                            state,
                            who,
                            opp,
                            def_idx,
                            absorbed,
                            2,
                            SkillType::Passive,
                        );
                    } else {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    }
                }
                if !remove {
                    i += 1;
                }
                if check_winner(state) {
                    return;
                }
                if !state.players[opp as usize].active().is_alive()
                    && state.players[opp as usize].alive_count() > 0
                {
                    state.end_phase_summon_idx = (i + 1) as u8;
                    state.end_phase_summon_limit = limit as u8;
                    state.waiting = WaitingFor::DefeatedSwitch {
                        who: opp,
                        next_turn_after: first,
                    };
                    return;
                }
            }

            // 2. Supports belonging to `who`
            let mut j = 0;
            while j < state.players[who as usize].supports.len() {
                let sp = state.players[who as usize].supports.as_slice()[j];
                let mut remove = false;
                for tr in reg.cards[sp.def_idx as usize].ongoing_triggers {
                    match *tr {
                        TriggerKind::EndPhaseOps { ops } => {
                            if let Some(sp_mut) = state.players[who as usize].supports.get_mut(j)
                                && sp_mut.usage != 255
                            {
                                sp_mut.usage = sp_mut.usage.saturating_sub(1);
                                if sp_mut.usage == 0 {
                                    remove = true;
                                }
                            }
                            if remove {
                                state.players[who as usize].supports.remove(j);
                            }
                            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        }
                        TriggerKind::LibenCollect => {
                            let p = &mut state.players[who as usize];
                            let mut collected = 0u8;
                            for idx in 0..8 {
                                if sp.counter + collected >= 3 {
                                    break;
                                }
                                if p.dice.count_idx(idx) > 0 {
                                    p.dice.remove(DiceType::from_idx(idx), 1);
                                    collected += 1;
                                }
                            }
                            if collected > 0
                                && let Some(sp_mut) = p.supports.get_mut(j)
                            {
                                sp_mut.counter += collected;
                            }
                        }
                        _ => {}
                    }
                }
                if !remove {
                    j += 1;
                }
            }
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }

        state.end_phase_order_idx += 1;
        state.end_phase_summon_idx = 0;
    }

    if check_winner(state) {
        return;
    }

    finish_end_phase_and_next_round(reg, state);
}

fn finish_end_phase_and_next_round(reg: &Registry, state: &mut GameState) {
    for p in &mut state.players {
        for ch in &mut p.characters {
            let mut i = 0;
            while i < ch.statuses.len() {
                let st = ch.statuses.as_slice()[i];
                let sdef = &reg.statuses[st.def_idx as usize];
                let mut remove = sdef.one_duration;
                if matches!(sdef.trigger, TriggerKind::InfuseNormal { .. }) {
                    let st_mut = ch.statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    ch.statuses.remove(i);
                } else {
                    i += 1;
                }
            }
        }
        let mut j = 0;
        while j < p.combat_statuses.len() {
            let st = p.combat_statuses.as_slice()[j];
            let sdef = &reg.statuses[st.def_idx as usize];
            let mut remove = sdef.one_duration;
            if st.def_idx == reg.inspiration_field_idx {
                let st_mut = p.combat_statuses.get_mut(j).unwrap();
                st_mut.usage = st_mut.usage.saturating_sub(1);
                if st_mut.usage == 0 {
                    remove = true;
                }
            }
            if remove {
                p.combat_statuses.remove(j);
            } else {
                j += 1;
            }
        }
        recompute_listen_mask(reg, p);
        draw_cards(p, 2);
    }

    start_new_round(reg, state);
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
                    steps += 1;
                }
                assert!(state.is_terminal(), "deck {i} vs {j} did not terminate");
            }
        }
    }

    #[test]
    fn random_teams_from_all_156_characters_play_cleanly() {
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
                steps += 1;
            }
            assert!(
                state.is_terminal(),
                "random 156-char match {t} failed to terminate"
            );
        }
    }
}
