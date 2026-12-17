// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-allocation synchronous Genius Invokation TCG engine.
// Supports O(1) state cloning, event-bitmask short-circuiting, and pull-based step().

use crate::action::{ACTION_SPACE_SIZE, Action, ActionBuf};
use crate::card_def::{
    CardTargetKind, EffectOp, Registry, TriggerKind, event_mask,
};
use crate::cards::{
    CHAR_MONA, CORE_REGISTRY, DeckSpec, STATUS_CATALYZE_FIELD, STATUS_CRYSTALLIZE_SHIELD,
    STATUS_DENDRO_CORE, STATUS_FROZEN, SUMMON_BURNING_FLAME, SUMMON_REFLECTION,
};
use crate::dice::{DiceCost, DicePool};
use crate::fixed_vec::FixedVec;
use crate::reaction::{reaction_bonus_damage, resolve_reaction};
use crate::rng::MinStdRng;
use crate::state::{
    GameConfig, GameState, HandCard, MAX_CHARS, MAX_HANDS, MAX_SUMMONS, MAX_SUPPORTS, PlayerState,
    StatusInst, SummonInst, SupportInst, WaitingFor, default_char,
};
use crate::types::{
    Aura, CardKind, DamageType, DefIdx, DiceType, OfficialId, Phase, PlungingStatus, Reaction,
    SkillType,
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

/// Helper to create a new match state from two `DeckSpec`s.
pub fn new_game(
    reg: &Registry,
    deck0: &DeckSpec,
    deck1: &DeckSpec,
    seed: u32,
    config: GameConfig,
) -> GameState {
    let mut rng = MinStdRng::new(seed);
    let p0 = init_player(reg, deck0, &mut rng);
    let p1 = init_player(reg, deck1, &mut rng);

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
        players: [p0, p1],
        step_count: 0,
    };

    // Draw initial 5 hands for both players
    draw_cards(&mut state.players[0], INITIAL_HANDS);
    draw_cards(&mut state.players[1], INITIAL_HANDS);
    state
}

fn init_player(reg: &Registry, deck: &DeckSpec, rng: &mut MinStdRng) -> PlayerState {
    let mut p = PlayerState::default();
    let mut listen_mask = 0u64;
    for i in 0..MAX_CHARS {
        let def_idx = reg
            .find_character_idx(deck.characters[i])
            .expect("character must exist in registry");
        let cdef = &reg.characters[def_idx as usize];
        p.characters[i] = default_char(def_idx, cdef.max_hp, cdef.max_energy);
        listen_mask |= cdef.listen_mask;
    }
    p.listen_mask = listen_mask;

    // Populate and shuffle 30-card pile
    for &card_id in &deck.cards {
        let def_idx = reg
            .find_card_idx(card_id)
            .expect("card must exist in registry");
        p.pile.push(def_idx);
    }
    rng.shuffle(p.pile.as_mut_slice());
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

/// Recompute a player's `listen_mask` from all active board entities.
fn recompute_listen_mask(reg: &Registry, p: &mut PlayerState) {
    let mut mask = 0u64;
    for ch in &p.characters {
        if ch.is_alive() {
            mask |= reg.characters[ch.def_idx as usize].listen_mask;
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

/// Bitmask of alive character elements (bits 0..7 = Cryo..Dendro).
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

/// Evaluate effective switch cost & fast flag (short-circuited by `listen_mask`).
fn compute_switch_modifiers(reg: &Registry, p: &PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    // Mona passive: once per round when Mona is active, switch is Fast Action
    let active_def = &reg.characters[p.active().def_idx as usize];
    if active_def.official_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
    }

    // Combat statuses (Changing Shifts / Leave It to Me)
    for st in p.combat_statuses.iter() {
        if let TriggerKind::ModifySwitch {
            cost_reduction,
            make_fast,
            per_round_limit,
            ..
        } = reg.statuses[st.def_idx as usize].trigger
        {
            if per_round_limit == 0 || st.round_used < per_round_limit {
                if cost_reduction > 0 {
                    cost = cost.reduce(cost_reduction, false);
                }
                if make_fast {
                    fast = true;
                }
            }
        }
    }

    // Supports (Katheryne / Dawn Winery)
    for sp in p.supports.iter() {
        if let Some(TriggerKind::ModifySwitch {
            cost_reduction,
            make_fast,
            per_round_limit,
            ..
        }) = reg.cards[sp.def_idx as usize].ongoing_trigger
        {
            if per_round_limit == 0 || sp.round_used < per_round_limit {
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

/// Consume switch modifiers when a switch actually executes.
fn consume_switch_modifiers(reg: &Registry, p: &mut PlayerState) -> (DiceCost, bool) {
    let mut cost = DiceCost::ONE_VOID;
    let mut fast = false;
    if (p.listen_mask & (event_mask::MODIFY_ACTION_COST | event_mask::MODIFY_ACTION_FAST)) == 0 {
        return (cost, fast);
    }

    // Mona passive
    let active_def_id = reg.characters[p.active().def_idx as usize].official_id;
    if active_def_id == CHAR_MONA && !p.mona_passive_used {
        fast = true;
        p.mona_passive_used = true;
    }

    // Combat statuses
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
        {
            if per_round_limit == 0 || st.round_used < per_round_limit {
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
        }
        if remove {
            p.combat_statuses.remove(i);
        } else {
            i += 1;
        }
    }

    // Supports
    for sp in p.supports.iter_mut() {
        if let Some(TriggerKind::ModifySwitch {
            cost_reduction,
            make_fast,
            per_round_limit,
            ..
        }) = reg.cards[sp.def_idx as usize].ongoing_trigger
        {
            if per_round_limit == 0 || sp.round_used < per_round_limit {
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

    recompute_listen_mask(reg, p);
    (cost, fast)
}

/// Compute effective skill cost (handles Northern Smoked Chicken etc.).
fn compute_skill_cost(reg: &Registry, p: &PlayerState, skill_type: SkillType, base: DiceCost) -> DiceCost {
    let mut cost = base;
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 {
        return cost;
    }
    if skill_type == SkillType::Normal {
        for st in p.active().statuses.iter() {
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

fn consume_skill_cost_modifiers(reg: &Registry, p: &mut PlayerState, skill_type: SkillType) {
    if (p.listen_mask & event_mask::MODIFY_ACTION_COST) == 0 || skill_type != SkillType::Normal {
        return;
    }
    let active = p.active_mut();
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
        } else {
            i += 1;
        }
    }
    recompute_listen_mask(reg, p);
}

/// Map a structured RL RerollPreset(0..14) into a concrete element keep bitmask (bits 0..7).
#[inline]
pub fn reroll_preset_to_keep_mask(reg: &Registry, p: &PlayerState, preset: u8) -> u8 {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_bit = 1u8 << active_elem.idx();
    let team_mask = team_elem_mask(reg, p);
    match preset {
        0 => 0x7F,       // keep all
        1 => active_bit, // keep active elem only
        2 => team_mask,  // keep all team elements
        3 => {
            // keep team elements + any element with count >= 2 (good for aligned costs)
            let mut m = team_mask;
            for idx in 0..7 {
                if p.dice.count_idx(idx) >= 2 {
                    m |= 1 << idx;
                }
            }
            m
        }
        4 => active_bit | (1 << reg.characters[p.characters[0].def_idx as usize].element.idx()),
        5 => active_bit | (1 << reg.characters[p.characters[1].def_idx as usize].element.idx()),
        6 => active_bit | (1 << reg.characters[p.characters[2].def_idx as usize].element.idx()),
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
            // All 32 subsets of 5 initial hands (bit i = 1 means replace hand i)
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
            // Deduplicate presets that produce the exact same keep mask for current dice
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

            // 1. Active character skills
            if !is_skill_disabled(reg, active) {
                for (slot, &skill_id) in active_def.skills.iter().enumerate() {
                    if let Some(sidx) = reg.find_skill_idx(skill_id) {
                        let sdef = &reg.skills[sidx as usize];
                        let eff_cost = compute_skill_cost(reg, p, sdef.skill_type, sdef.cost);
                        if p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                            out.push(Action::UseSkill(slot as u8));
                        }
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
                let mut eff_cost = cdef.cost;
                if hc.cost_delta < 0 {
                    eff_cost = eff_cost.reduce((-hc.cost_delta) as u8, false);
                }

                // Check support zone capacity (if full, still playable in GI-TCG by replacing slot 0 for simplicity,
                // or restrict when full — here allow play if < MAX_SUPPORTS to keep action space clean)
                let support_ok = cdef.kind != CardKind::Support || p.supports.len() < MAX_SUPPORTS;
                if support_ok && p.dice.can_pay(eff_cost, active.energy, p.legend_used) {
                    match cdef.target_kind {
                        CardTargetKind::None => {
                            out.push(Action::PlayCard {
                                hand_idx: hand_idx as u8,
                                target_slot: 0,
                            });
                        }
                        CardTargetKind::MyAliveChar => {
                            for c in 0..MAX_CHARS {
                                let ch = &p.characters[c];
                                if ch.is_alive() && (!cdef.is_food || !ch.satiated) {
                                    out.push(Action::PlayCard {
                                        hand_idx: hand_idx as u8,
                                        target_slot: (c + 1) as u8,
                                    });
                                }
                            }
                        }
                        CardTargetKind::MyInjuredChar => {
                            for c in 0..MAX_CHARS {
                                let ch = &p.characters[c];
                                if ch.is_alive()
                                    && ch.hp < ch.max_hp
                                    && (!cdef.is_food || !ch.satiated)
                                {
                                    out.push(Action::PlayCard {
                                        hand_idx: hand_idx as u8,
                                        target_slot: (c + 1) as u8,
                                    });
                                }
                            }
                        }
                        CardTargetKind::OppAliveChar => {
                            let opp = &state.players[(who ^ 1) as usize];
                            for c in 0..MAX_CHARS {
                                if opp.characters[c].is_alive() {
                                    out.push(Action::PlayCard {
                                        hand_idx: hand_idx as u8,
                                        target_slot: (c + 1) as u8,
                                    });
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

            // 4. Declare End (always legal)
            out.push(Action::DeclareEnd);
        }
    }
}

/// Fill a flat `[bool; ACTION_SPACE_SIZE]` mask directly for RL policy masking.
#[inline]
pub fn legal_action_mask(reg: &Registry, state: &GameState, mask: &mut [bool; ACTION_SPACE_SIZE]) {
    mask.fill(false);
    let mut buf = ActionBuf::new();
    legal_actions(reg, state, &mut buf);
    for a in buf.iter() {
        if let Some(idx) = a.to_index() {
            mask[idx] = true;
        }
    }
}

/// Pick canonical die to burn for Elemental Tuning (worst non-team non-active die first).
fn pick_canonical_tuning_die(reg: &Registry, p: &PlayerState) -> Option<DiceType> {
    let active_elem = reg.characters[p.active().def_idx as usize].element;
    let active_idx = active_elem.idx();
    let tmask = team_elem_mask(reg, p);

    // 1. Prefer non-team element
    for idx in 0..7 {
        if idx != active_idx && (tmask & (1 << idx)) == 0 && p.dice.count_idx(idx) > 0 {
            return Some(DiceType::from_idx(idx));
        }
    }
    // 2. Fallback to standby team element (prefer lowest count)
    let mut best: Option<(usize, u8)> = None;
    for idx in 0..7 {
        let c = p.dice.count_idx(idx);
        if idx != active_idx && c > 0 {
            if best.is_none() || c < best.unwrap().1 {
                best = Some((idx, c));
            }
        }
    }
    best.map(|(idx, _)| DiceType::from_idx(idx))
}

/// Advance the game state by a single synchronous action. Zero heap allocation.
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
            if let Action::ChooseActive(c) = action {
                if (c as usize) < MAX_CHARS {
                    state.players[who as usize].active_idx = c;
                }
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
            state.players[who as usize].dice.reroll_unkept(
                keep_mask,
                &mut state.rng,
                always_omni,
            );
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
            if let Action::ChooseActive(c) = action {
                if (c as usize) < MAX_CHARS && state.players[who as usize].characters[c as usize].is_alive() {
                    state.players[who as usize].active_idx = c;
                }
            }
            // Check if the other player also needs a defeated switch
            let other = who ^ 1;
            if !state.players[other as usize].active().is_alive()
                && state.players[other as usize].alive_count() > 0
            {
                state.waiting = WaitingFor::DefeatedSwitch {
                    who: other,
                    next_turn_after,
                };
            } else if state.phase == Phase::End {
                // Defeated during End phase (summon kill): continue finishing round
                finish_end_phase_and_next_round(reg, state);
            } else {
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

/// Start a new round: increment round counter, reset per-round flags, run RoundStart supports, roll dice.
fn start_new_round(reg: &Registry, state: &mut GameState) {
    state.round = state.round.saturating_add(1);
    if state.round > state.config.max_rounds {
        // Draw / tiebreak by total remaining HP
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

    for p_idx in 0..2 {
        let p = &mut state.players[p_idx];
        p.declared_end = false;
        p.plunging = PlungingStatus::None;
        p.skills_used_this_round = 0;
        p.mona_passive_used = false;
        for ch in &mut p.characters {
            ch.satiated = false;
            ch.weapon_round_used = 0;
            ch.artifact_round_used = 0;
            ch.talent_round_used = 0;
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
            sm.round_used = 0;
        }
    }

    // Roll 8 dice for both players
    let always_omni = state.config.always_omni;
    state.players[0].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);
    state.players[1].dice = DicePool::roll_random(INITIAL_DICE, &mut state.rng, always_omni);

    // Trigger RoundStart supports (Paimon, Timmie, Liben) in turn order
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
        let trigger = reg.cards[sp.def_idx as usize].ongoing_trigger;
        let mut remove = false;
        match trigger {
            Some(TriggerKind::RoundStartOps { ops }) => {
                // Timmie triggers when counter reaches 3, Paimon triggers every round
                let cdef = &reg.cards[sp.def_idx as usize];
                if cdef.official_id == 322007 {
                    // Timmie: gain 1 pigeon per round, at 3 draw 1 + 1 omni and discard
                    let sp_mut = state.players[who as usize].supports.get_mut(i).unwrap();
                    sp_mut.counter += 1;
                    if sp_mut.counter >= 3 {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        remove = true;
                    }
                } else {
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    let sp_mut = state.players[who as usize].supports.get_mut(i).unwrap();
                    if sp_mut.usage != 255 {
                        sp_mut.usage = sp_mut.usage.saturating_sub(1);
                        if sp_mut.usage == 0 {
                            remove = true;
                        }
                    }
                }
            }
            Some(TriggerKind::LibenCollect) => {
                if sp.counter >= 3 {
                    draw_cards(&mut state.players[who as usize], 2);
                    state.players[who as usize].dice.add(DiceType::Omni, 2);
                    remove = true;
                }
            }
            _ => {}
        }
        if remove {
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
    p.can_charged = (p.dice.total() % 2) == 0;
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
                        p.hands.remove(hand_idx as usize);
                        p.dice.add(active_elem, 1);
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
                    ends_turn = !fast;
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
                let mut cost = cdef.cost;
                if hc.cost_delta < 0 {
                    cost = cost.reduce((-hc.cost_delta) as u8, false);
                }
                let active_elem = reg.characters[p.active().def_idx as usize].element;
                let tmask = team_elem_mask(reg, p);
                if let Some(used) = p.dice.canonical_payment(cost, active_elem, tmask) {
                    p.dice.subtract_pool(used);
                    if cost.legend > 0 {
                        p.legend_used = true;
                    }
                    p.hands.remove(hand_idx as usize);
                    ends_turn = !cdef.is_fast;

                    // Mark food satiated on target character
                    if cdef.is_food && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                        p.characters[(target_slot - 1) as usize].satiated = true;
                    }

                    match cdef.kind {
                        CardKind::Support => {
                            if p.supports.len() < MAX_SUPPORTS {
                                p.supports.push(SupportInst {
                                    def_idx: hc.def_idx,
                                    usage: cdef.initial_usage,
                                    round_used: 0,
                                    counter: 0,
                                });
                                recompute_listen_mask(reg, p);
                            }
                        }
                        CardKind::Event | CardKind::Equipment => {
                            execute_ops(reg, state, who, target_slot, cdef.play_ops, SkillType::Passive);
                        }
                    }
                } else {
                    ends_turn = false;
                }
            }
        }
        Action::UseSkill(slot) => {
            let active_def_idx = state.players[who as usize].active().def_idx;
            let active_def = &reg.characters[active_def_idx as usize];
            if let Some(&skill_id) = active_def.skills.get(slot as usize) {
                if let Some(sidx) = reg.find_skill_idx(skill_id) {
                    let sdef = &reg.skills[sidx as usize];
                    let eff_cost = compute_skill_cost(
                        reg,
                        &state.players[who as usize],
                        sdef.skill_type,
                        sdef.cost,
                    );
                    let active_elem = active_def.element;
                    let tmask = team_elem_mask(reg, &state.players[who as usize]);
                    let pay_opt = state.players[who as usize]
                        .dice
                        .canonical_payment(eff_cost, active_elem, tmask);
                    if let Some(used) = pay_opt {
                        let p = &mut state.players[who as usize];
                        p.dice.subtract_pool(used);
                        if eff_cost.energy > 0 {
                            let act = p.active_mut();
                            act.energy = act.energy.saturating_sub(eff_cost.energy);
                        }
                        consume_skill_cost_modifiers(reg, p, sdef.skill_type);
                        p.skills_used_this_round = p.skills_used_this_round.saturating_add(1);
                        if p.plunging == PlungingStatus::Eligible {
                            p.plunging = PlungingStatus::Consumed;
                        } else {
                            p.plunging = PlungingStatus::None;
                        }

                        // Execute skill ops
                        execute_ops(reg, state, who, 0, sdef.ops, sdef.skill_type);

                        // Gain energy after skill if alive
                        if sdef.gain_energy {
                            let act = state.players[who as usize].active_mut();
                            if act.is_alive() && act.energy < act.max_energy {
                                act.energy += 1;
                            }
                        }

                        // Trigger ON_USE_SKILL hooks (e.g. Xingqiu Rainbow Bladework after Normal Attack)
                        if sdef.skill_type == SkillType::Normal {
                            trigger_after_normal_attack(reg, state, who);
                        }
                    }
                }
            }
        }
        _ => {
            ends_turn = false;
        }
    }

    if check_winner(state) {
        return;
    }

    let next_turn = if ends_turn { who ^ 1 } else { who };

    // Handle defeated active character forced switch (opponent checked first after attack)
    let opp = who ^ 1;
    if !state.players[opp as usize].active().is_alive() && state.players[opp as usize].alive_count() > 0 {
        state.waiting = WaitingFor::DefeatedSwitch {
            who: opp,
            next_turn_after: next_turn,
        };
        return;
    }
    if !state.players[who as usize].active().is_alive() && state.players[who as usize].alive_count() > 0 {
        state.waiting = WaitingFor::DefeatedSwitch {
            who,
            next_turn_after: next_turn,
        };
        return;
    }

    enter_action_turn(reg, state, next_turn);
}

fn trigger_after_normal_attack(reg: &Registry, state: &mut GameState, who: u8) {
    if (state.players[who as usize].listen_mask & event_mask::ON_USE_SKILL) == 0 {
        return;
    }
    let mut i = 0;
    while i < state.players[who as usize].combat_statuses.len() {
        let st = state.players[who as usize].combat_statuses.as_slice()[i];
        let mut remove = false;
        if let TriggerKind::AfterNormalAttack { ops } = reg.statuses[st.def_idx as usize].trigger {
            execute_ops(reg, state, who, 0, ops, SkillType::Passive);
            let st_mut = state.players[who as usize].combat_statuses.get_mut(i).unwrap();
            st_mut.usage = st_mut.usage.saturating_sub(1);
            if st_mut.usage == 0 {
                remove = true;
            }
        }
        if remove {
            state.players[who as usize].combat_statuses.remove(i);
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        } else {
            i += 1;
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
            EffectOp::DamageActive { mut dmg_type, value } => {
                // Handle normal attack elemental infusion (Diluc Pyro / Keqing Electro)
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
                apply_damage(reg, state, who, opp, target_idx, dmg_type, value, skill_type);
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
            EffectOp::CreateSummon { summon_id } => {
                add_summon(reg, &mut state.players[who as usize], summon_id);
            }
            EffectOp::AddCombatStatus { status_id } => {
                add_combat_status(reg, &mut state.players[who as usize], status_id);
            }
            EffectOp::AddCharStatus { status_id, on_opp } => {
                let owner = if on_opp { opp } else { who };
                let char_idx = if !on_opp && target_slot >= 1 && (target_slot as usize) <= MAX_CHARS {
                    (target_slot - 1) as usize
                } else {
                    state.players[owner as usize].active_idx as usize
                };
                add_char_status(reg, &mut state.players[owner as usize], char_idx, status_id);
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
                }
            }
            EffectOp::ForceSwitchOpp => {
                let p = &mut state.players[opp as usize];
                if let Some(next) = p.next_alive_idx(p.active_idx) {
                    p.active_idx = next;
                }
            }
            EffectOp::ApplySelfAura { dmg_type } => {
                let p = &mut state.players[who as usize];
                let lunar = p.lunar_flags;
                let ch = p.active_mut();
                if ch.is_alive() {
                    let (new_aura, _reaction) = resolve_reaction(ch.aura, dmg_type, lunar);
                    ch.aura = new_aura;
                }
            }
            EffectOp::CreateHandCard { card_id } => {
                if let Some(cidx) = reg.find_card_idx(card_id) {
                    let p = &mut state.players[who as usize];
                    // Keqing Lightning Stiletto is unique in hand
                    let already_has = p.hands.iter().any(|h| h.def_idx == cidx);
                    if !already_has && p.hands.len() < MAX_HANDS {
                        p.hands.push(HandCard {
                            def_idx: cidx,
                            cost_delta: 0,
                        });
                    }
                }
            }
            EffectOp::TriggerSkill { skill_id } => {
                if let Some(sidx) = reg.find_skill_idx(skill_id) {
                    let sdef = &reg.skills[sidx as usize];
                    execute_ops(reg, state, who, target_slot, sdef.ops, sdef.skill_type);
                }
            }
            EffectOp::GainShield { .. } => {
                add_combat_status(reg, &mut state.players[who as usize], STATUS_CRYSTALLIZE_SHIELD);
            }
        }
    }
}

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

    // 1. Elemental reaction check (skipped for Physical / Piercing)
    let target_aura = state.players[defender as usize].characters[target_idx].aura;
    let lunar = state.players[attacker as usize].lunar_flags;
    let (new_aura, reaction) = resolve_reaction(target_aura, dmg_type, lunar);
    state.players[defender as usize].characters[target_idx].aura = new_aura;

    if let Some(r) = reaction {
        dmg += reaction_bonus_damage(r);
    }

    // 2. Attacker ON_INCREASE_DAMAGE hooks (non-piercing only)
    if dmg_type != DamageType::Piercing
        && (state.players[attacker as usize].listen_mask & event_mask::ON_INCREASE_DAMAGE) != 0
    {
        dmg = apply_increase_damage_hooks(reg, &mut state.players[attacker as usize], dmg, dmg_type, skill_type);
    }

    // 3. Defender ON_REDUCE_DAMAGE hooks & Shields (non-piercing only, active character only)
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

    // 4. Subtract HP
    if dmg > 0 {
        let ch = &mut state.players[defender as usize].characters[target_idx];
        ch.hp = (ch.hp - dmg).max(0);
        if ch.hp == 0 {
            ch.alive = false;
            ch.aura = Aura::None;
            ch.energy = 0;
            ch.statuses.clear();
            recompute_listen_mask(reg, &mut state.players[defender as usize]);
        }
    }

    // 5. Reaction side effects (Swirl standby, Overloaded switch, Superconduct/EC piercing, Crystallize shield, Frozen, Burning, Bloom, Quicken)
    if let Some(r) = reaction {
        match r {
            Reaction::Overloaded => {
                if is_defender_active && state.players[defender as usize].characters[target_idx].is_alive() {
                    let p = &mut state.players[defender as usize];
                    if let Some(next) = p.next_alive_idx(p.active_idx) {
                        p.active_idx = next;
                    }
                }
            }
            Reaction::Superconduct | Reaction::ElectroCharged | Reaction::LunarElectroCharged => {
                for c in 0..MAX_CHARS {
                    if c != target_idx && state.players[defender as usize].characters[c].is_alive() {
                        apply_damage(reg, state, attacker, defender, c, DamageType::Piercing, 1, SkillType::Passive);
                    }
                }
            }
            Reaction::Frozen => {
                if state.players[defender as usize].characters[target_idx].is_alive() {
                    add_char_status(reg, &mut state.players[defender as usize], target_idx, STATUS_FROZEN);
                }
            }
            Reaction::SwirlCryo
            | Reaction::SwirlHydro
            | Reaction::SwirlPyro
            | Reaction::SwirlElectro => {
                if let Some(swirl_elem) = r.swirl_damage_type() {
                    for c in 0..MAX_CHARS {
                        if c != target_idx && state.players[defender as usize].characters[c].is_alive() {
                            apply_damage(reg, state, attacker, defender, c, swirl_elem, 1, SkillType::Passive);
                        }
                    }
                }
            }
            Reaction::CrystallizeCryo
            | Reaction::CrystallizeHydro
            | Reaction::CrystallizePyro
            | Reaction::CrystallizeElectro
            | Reaction::LunarCrystallizeHydro => {
                add_combat_status(reg, &mut state.players[attacker as usize], STATUS_CRYSTALLIZE_SHIELD);
            }
            Reaction::Burning => {
                add_summon(reg, &mut state.players[attacker as usize], SUMMON_BURNING_FLAME);
            }
            Reaction::Bloom | Reaction::LunarBloom => {
                add_combat_status(reg, &mut state.players[attacker as usize], STATUS_DENDRO_CORE);
            }
            Reaction::Quicken => {
                add_combat_status(reg, &mut state.players[attacker as usize], STATUS_CATALYZE_FIELD);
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
) -> i8 {
    // Active character statuses (food buffs like Jueyun Guoba / Adeptus Temptation)
    let active_idx = p.active_idx as usize;
    let mut i = 0;
    while i < p.characters[active_idx].statuses.len() {
        let st = p.characters[active_idx].statuses.as_slice()[i];
        let mut remove = false;
        if let TriggerKind::IncreaseDamage {
            delta,
            skill_filter,
            elem_filter,
            consume_usage,
            ..
        } = reg.statuses[st.def_idx as usize].trigger
        {
            let skill_ok = skill_filter.is_none_or(|sf| sf == skill_type);
            let elem_ok = elem_filter.is_none_or(|ef| ef == dmg_type);
            if skill_ok && elem_ok {
                dmg += delta;
                if consume_usage {
                    let st_mut = p.characters[active_idx].statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
        }
        if remove {
            p.characters[active_idx].statuses.remove(i);
        } else {
            i += 1;
        }
    }

    // Combat statuses (Inspiration Field, Illusory Bubble, Dendro Core, Catalyzing Field)
    let mut double_triggered = false;
    let mut j = 0;
    while j < p.combat_statuses.len() {
        let st = p.combat_statuses.as_slice()[j];
        let mut remove = false;
        match reg.statuses[st.def_idx as usize].trigger {
            TriggerKind::IncreaseDamage {
                delta,
                skill_filter,
                elem_filter,
                consume_usage,
                ..
            } => {
                let skill_ok = skill_filter.is_none_or(|sf| sf == skill_type);
                let elem_ok = elem_filter.is_none_or(|ef| ef == dmg_type);
                if skill_ok && elem_ok {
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
            TriggerKind::DoubleDamage { consume_usage } => {
                if skill_type != SkillType::Passive {
                    double_triggered = true;
                    if consume_usage {
                        let st_mut = p.combat_statuses.get_mut(j).unwrap();
                        st_mut.usage = st_mut.usage.saturating_sub(1);
                        if st_mut.usage == 0 {
                            remove = true;
                        }
                    }
                }
            }
            _ => {}
        }
        if remove {
            p.combat_statuses.remove(j);
        } else {
            j += 1;
        }
    }
    if double_triggered {
        dmg = dmg.saturating_mul(2);
    }
    recompute_listen_mask(reg, p);
    dmg
}

fn apply_reduce_damage_hooks(
    reg: &Registry,
    p: &mut PlayerState,
    target_idx: usize,
    is_active: bool,
    mut dmg: i8,
) -> i8 {
    // 1. Character status reductions (Lotus Flower Crisp)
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
        {
            if dmg >= min_trigger_dmg {
                dmg = (dmg - delta).max(0);
                if consume_usage {
                    let st_mut = p.characters[target_idx].statuses.get_mut(i).unwrap();
                    st_mut.usage = st_mut.usage.saturating_sub(1);
                    if st_mut.usage == 0 {
                        remove = true;
                    }
                }
            }
        }
        if remove {
            p.characters[target_idx].statuses.remove(i);
        } else {
            i += 1;
        }
    }

    if !is_active || dmg <= 0 {
        recompute_listen_mask(reg, p);
        return dmg;
    }

    // 2. Mona Reflection summon (reduces active damage by 1 once)
    let mut s = 0;
    while s < p.summons.len() && dmg > 0 {
        let sm = p.summons.as_slice()[s];
        if reg.summons[sm.def_idx as usize].official_id == SUMMON_REFLECTION && sm.round_used == 0 {
            dmg = (dmg - 1).max(0);
            let sm_mut = p.summons.get_mut(s).unwrap();
            sm_mut.round_used = 1;
        }
        s += 1;
    }

    // 3. Combat status reductions & shields (Rain Sword, Jade Shield, Crystallize Shield)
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
        {
            if dmg >= min_trigger_dmg {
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
        }
        if remove {
            p.combat_statuses.remove(j);
        } else {
            j += 1;
        }
    }

    recompute_listen_mask(reg, p);
    dmg
}

fn add_summon(reg: &Registry, p: &mut PlayerState, summon_id: OfficialId) {
    let Some(def_idx) = reg.find_summon_idx(summon_id) else {
        return;
    };
    let sdef = &reg.summons[def_idx as usize];
    for sm in p.summons.iter_mut() {
        if sm.def_idx == def_idx {
            sm.usage = sm.usage.max(sdef.initial_usage).min(sdef.max_usage);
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

fn add_combat_status(reg: &Registry, p: &mut PlayerState, status_id: OfficialId) {
    let Some(def_idx) = reg.find_status_idx(status_id) else {
        return;
    };
    let sdef = &reg.statuses[def_idx as usize];
    for st in p.combat_statuses.iter_mut() {
        if st.def_idx == def_idx {
            if matches!(sdef.trigger, TriggerKind::ReduceDamage { is_shield: true, .. }) {
                st.usage = (st.usage + sdef.initial_usage).min(sdef.max_usage);
            } else {
                st.usage = st.usage.max(sdef.initial_usage).min(sdef.max_usage);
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

fn add_char_status(reg: &Registry, p: &mut PlayerState, char_idx: usize, status_id: OfficialId) {
    let Some(def_idx) = reg.find_status_idx(status_id) else {
        return;
    };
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
    let first = if state.first_end_player <= 1 {
        state.first_end_player
    } else {
        state.config.host_who & 1
    };
    let order = [first, first ^ 1];

    // 1. Trigger end-phase summons and supports in first-end-player order
    for who in order {
        if check_winner(state) {
            return;
        }
        if (state.players[who as usize].listen_mask & event_mask::ON_END_PHASE) != 0 {
            // Summons
            let mut i = 0;
            while i < state.players[who as usize].summons.len() {
                if check_winner(state) {
                    return;
                }
                let sm = state.players[who as usize].summons.as_slice()[i];
                let mut remove = false;
                if let TriggerKind::EndPhaseOps { ops } = reg.summons[sm.def_idx as usize].trigger {
                    execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                    let sm_mut = state.players[who as usize].summons.get_mut(i).unwrap();
                    sm_mut.usage = sm_mut.usage.saturating_sub(1);
                    if sm_mut.usage == 0 {
                        remove = true;
                    }
                }
                if remove {
                    state.players[who as usize].summons.remove(i);
                } else {
                    i += 1;
                }
            }

            // Supports (Liyue Harbor Wharf, Favonius Cathedral, Liben)
            let mut j = 0;
            while j < state.players[who as usize].supports.len() {
                let sp = state.players[who as usize].supports.as_slice()[j];
                let mut remove = false;
                match reg.cards[sp.def_idx as usize].ongoing_trigger {
                    Some(TriggerKind::EndPhaseOps { ops }) => {
                        execute_ops(reg, state, who, 0, ops, SkillType::Passive);
                        let sp_mut = state.players[who as usize].supports.get_mut(j).unwrap();
                        if sp_mut.usage != 255 {
                            sp_mut.usage = sp_mut.usage.saturating_sub(1);
                            if sp_mut.usage == 0 {
                                remove = true;
                            }
                        }
                    }
                    Some(TriggerKind::LibenCollect) => {
                        // Collect up to 3 distinct remaining element dice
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
                        if collected > 0 {
                            p.supports.get_mut(j).unwrap().counter += collected;
                        }
                    }
                    _ => {}
                }
                if remove {
                    state.players[who as usize].supports.remove(j);
                } else {
                    j += 1;
                }
            }
            recompute_listen_mask(reg, &mut state.players[who as usize]);
        }
    }

    if check_winner(state) {
        return;
    }

    // Check if either player's active character died during end phase
    for who in order {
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

    finish_end_phase_and_next_round(reg, state);
}

fn finish_end_phase_and_next_round(reg: &Registry, state: &mut GameState) {
    // Clear one-duration statuses & tick round-based statuses (Pyro/Electro Infusion, Inspiration Field)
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
            if sdef.official_id == crate::cards::STATUS_INSPIRATION_FIELD {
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
        // Each player draws 2 cards at end of round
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
            state.current_turn // simultaneous KO: active player wins
        };
        state.phase = Phase::GameEnd;
        state.waiting = WaitingFor::GameOver;
        return true;
    }
    false
}

/// Convenience function using `CORE_REGISTRY`.
#[inline]
pub fn step_core(state: &mut GameState, action: Action) -> StepOutcome {
    step(&CORE_REGISTRY, state, action)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};

    #[test]
    fn full_random_games_complete_cleanly() {
        let mut buf = ActionBuf::new();
        for seed in 1..=50u32 {
            let mut state = new_game(
                &CORE_REGISTRY,
                &DECK_PYRO_VAPE,
                &DECK_ELECTRO_CHARGED,
                seed,
                GameConfig::default(),
            );
            let mut rng = MinStdRng::new(seed * 1337 + 7);
            let mut steps = 0;
            while !state.is_terminal() && steps < 2000 {
                legal_actions(&CORE_REGISTRY, &state, &mut buf);
                assert!(!buf.is_empty(), "must always have >=1 legal action");
                let choice = buf.as_slice()[rng.next_bound(buf.len())];
                step(&CORE_REGISTRY, &mut state, choice);
                steps += 1;
            }
            assert!(state.is_terminal(), "game {seed} failed to terminate");
        }
    }
}
