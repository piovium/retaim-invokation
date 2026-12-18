// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Fast heuristic evaluator + Alpha-Beta / Beam tactical search baseline.
// Used both as an Elo benchmark against RL models and for inference-time lethal calculation.

use crate::action::{Action, ActionBuf};
use crate::card_def::Registry;
use crate::engine::{legal_actions, step};
use crate::state::GameState;

/// Fast static board heuristic from `perspective` player's point of view.
#[inline]
pub fn evaluate_heuristic(state: &GameState, perspective: u8) -> f32 {
    if state.is_terminal() {
        return if state.winner == perspective {
            1000.0
        } else if state.winner == (perspective ^ 1) {
            -1000.0
        } else {
            0.0
        };
    }

    let me = &state.players[perspective as usize];
    let opp = &state.players[(perspective ^ 1) as usize];

    let score_player = |p: &crate::state::PlayerState| -> f32 {
        let mut s = 0.0f32;
        for ch in &p.characters {
            if ch.is_alive() {
                s += 12.0; // survival bonus
                s += (ch.hp as f32) * 3.0;
                s += (ch.energy as f32) * 2.5;
            }
        }
        s += (p.dice.total() as f32) * 1.4;
        s += (p.dice.omni() as f32) * 0.6;
        s += (p.hands.len() as f32) * 0.9;
        s += (p.summons.len() as f32) * 3.5;
        s += (p.supports.len() as f32) * 2.5;
        s += (p.combat_statuses.len() as f32) * 2.0;
        s
    };

    score_player(me) - score_player(opp)
}

#[inline(always)]
fn action_order_priority(act: Action) -> u8 {
    match act {
        Action::UseSkill(s) => 40u8.saturating_add(s),
        Action::PlayCard { .. } => 30,
        Action::SwitchActive(_) | Action::ChooseActive(_) => 20,
        Action::ElementalTuning { .. } => 10,
        Action::DeclareEnd => 1,
        Action::SwitchHands(_) | Action::RerollKeepMask(_) | Action::RerollPreset(_) => 5,
    }
}

/// Depth-limited negamax search with alpha-beta pruning (for deterministic action-phase tactics).
/// Because `GameState` is `Copy` (~1KB), branching is a flat memcpy with zero heap allocations.
pub fn search_best_action(reg: &Registry, state: &GameState, depth: u8) -> (Action, f32) {
    let mut actions = ActionBuf::new();
    legal_actions(reg, state, &mut actions);
    let root_actor = state.current_actor().unwrap_or(0);
    if actions.is_empty() {
        return (Action::DeclareEnd, evaluate_heuristic(state, root_actor));
    }
    if actions.len() == 1 || depth == 0 {
        return (actions.as_slice()[0], evaluate_heuristic(state, root_actor));
    }

    // Simple tactical move ordering (Skills -> Cards -> Switches -> Tuning -> End) boosts alpha-beta cutoffs.
    // Insertion sort over <=64 actions avoids pulling in 25 KB of std::slice::quicksort.
    let slice = actions.as_mut_slice();
    for i in 1..slice.len() {
        let key = slice[i];
        let key_p = action_order_priority(key);
        let mut j = i;
        while j > 0 && action_order_priority(slice[j - 1]) < key_p {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }

    let mut best_action = actions.as_slice()[0];
    let mut best_val = f32::NEG_INFINITY;
    let mut alpha = f32::NEG_INFINITY;
    let beta = f32::INFINITY;

    for &act in actions.iter() {
        let mut child = *state;
        step(reg, &mut child, act);
        let val = alphabeta(reg, &child, depth - 1, alpha, beta, root_actor);
        if val > best_val {
            best_val = val;
            best_action = act;
        }
        if best_val > alpha {
            alpha = best_val;
        }
    }
    (best_action, best_val)
}

fn alphabeta(
    reg: &Registry,
    state: &GameState,
    depth: u8,
    mut alpha: f32,
    mut beta: f32,
    root_actor: u8,
) -> f32 {
    if depth == 0 || state.is_terminal() {
        return evaluate_heuristic(state, root_actor);
    }
    let actor = state.current_actor().unwrap_or(root_actor);
    let maximizing = actor == root_actor;

    let mut actions = ActionBuf::new();
    legal_actions(reg, state, &mut actions);
    if actions.is_empty() {
        return evaluate_heuristic(state, root_actor);
    }

    if maximizing {
        let mut value = f32::NEG_INFINITY;
        for &act in actions.iter() {
            let mut child = *state;
            step(reg, &mut child, act);
            value = value.max(alphabeta(reg, &child, depth - 1, alpha, beta, root_actor));
            alpha = alpha.max(value);
            if alpha >= beta {
                break;
            }
        }
        value
    } else {
        let mut value = f32::INFINITY;
        for &act in actions.iter() {
            let mut child = *state;
            step(reg, &mut child, act);
            value = value.min(alphabeta(reg, &child, depth - 1, alpha, beta, root_actor));
            beta = beta.min(value);
            if beta <= alpha {
                break;
            }
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};
    use crate::dice::DicePool;
    use crate::engine::{legal_actions, new_game, step};
    use crate::state::{GameConfig, WaitingFor};
    use crate::types::{DiceType, Phase};

    #[test]
    fn evaluate_heuristic_is_antisymmetric_and_handles_terminal() {
        let mut state = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            42,
            GameConfig::default(),
        );
        let h0 = evaluate_heuristic(&state, 0);
        let h1 = evaluate_heuristic(&state, 1);
        assert!((h0 + h1).abs() < 1e-4);

        state.waiting = WaitingFor::GameOver;
        state.winner = 0;
        assert_eq!(evaluate_heuristic(&state, 0), 1000.0);
        assert_eq!(evaluate_heuristic(&state, 1), -1000.0);
        state.winner = 255;
        assert_eq!(evaluate_heuristic(&state, 0), 0.0);
    }

    #[test]
    fn search_best_action_finds_immediate_lethal_and_returns_legal_action() {
        let mut state = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            7,
            GameConfig {
                always_omni: true,
                ..GameConfig::default()
            },
        );
        state.phase = Phase::Action;
        state.waiting = WaitingFor::Action { who: 0 };
        state.players[0].active_idx = 0;
        state.players[0].dice = DicePool::empty();
        state.players[0].dice.add(DiceType::Omni, 8);
        state.players[0].hands.clear();
        state.players[1].active_idx = 0;
        // Opponent has only 1 alive character at 2 HP -> any skill is immediate lethal!
        state.players[1].characters[0].hp = 2;
        state.players[1].characters[1].hp = 0;
        state.players[1].characters[1].alive = false;
        state.players[1].characters[2].hp = 0;
        state.players[1].characters[2].alive = false;

        let (best, val) = search_best_action(CORE_REGISTRY, &state, 2);
        let mut legal = ActionBuf::new();
        legal_actions(CORE_REGISTRY, &state, &mut legal);
        assert!(legal.as_slice().contains(&best));
        assert!(
            matches!(best, Action::UseSkill(_)),
            "expected lethal skill, got {best:?}"
        );
        assert_eq!(val, 1000.0);

        let mut next = state;
        let out = step(CORE_REGISTRY, &mut next, best);
        assert!(out.terminal && out.winner == 0);

        // Terminal state safely returns DeclareEnd with exact terminal heuristic (1000.0 for p0 win)
        let (term_act, term_val) = search_best_action(CORE_REGISTRY, &next, 2);
        assert_eq!(term_act, Action::DeclareEnd);
        assert_eq!(term_val, evaluate_heuristic(&next, 0));

        // Depth-0 returns the static heuristic instead of a placeholder 0.0
        let (_, d0_val) = search_best_action(CORE_REGISTRY, &state, 0);
        assert_eq!(d0_val, evaluate_heuristic(&state, 0));
    }
}
