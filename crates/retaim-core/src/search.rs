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

/// Depth-limited negamax search with alpha-beta pruning (for deterministic action-phase tactics).
/// Because `GameState` is `Copy` (~2.5KB), branching is a flat memcpy with zero heap allocations.
pub fn search_best_action(reg: &Registry, state: &GameState, depth: u8) -> (Action, f32) {
    let mut actions = ActionBuf::new();
    legal_actions(reg, state, &mut actions);
    if actions.is_empty() {
        return (Action::DeclareEnd, 0.0);
    }
    if actions.len() == 1 || depth == 0 {
        return (actions.as_slice()[0], 0.0);
    }

    let root_actor = state.current_actor().unwrap_or(0);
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
