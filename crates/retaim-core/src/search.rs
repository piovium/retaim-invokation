// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Fast heuristic evaluator + Alpha-Beta tactical search baseline over `v2::GameV2`.
// Used both as an Elo benchmark against RL models and for inference-time lethal calculation.

use crate::action::{Action, ActionBuf};
use crate::v2::defs::RegistryV2;
use crate::v2::game::GameV2;
use crate::v2::state::{GameStateV2, PlayerStateV2};

/// Fast static board heuristic from `perspective` player's point of view.
#[inline]
pub fn evaluate_heuristic(state: &GameStateV2, perspective: u8) -> f32 {
    if state.is_terminal() {
        return if state.winner == perspective {
            1000.0
        } else if state.winner == (perspective ^ 1) {
            -1000.0
        } else {
            0.0
        };
    }

    let me = &state.players[(perspective & 1) as usize];
    let opp = &state.players[((perspective ^ 1) & 1) as usize];

    let score_player = |p: &PlayerStateV2| -> f32 {
        let mut s = 0.0f32;
        for ch in &p.characters {
            if ch.alive {
                s += 12.0; // survival bonus
                s += (ch.hp as f32) * 3.0;
                s += (ch.energy as f32) * 2.5;
            }
        }
        s += (p.dice.total() as f32) * 1.4;
        s += (p.dice.count_lane(0) as f32) * 0.6;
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
        Action::SelectChoice(_) => 25,
        Action::SwitchActive(_) | Action::ChooseActive(_) => 20,
        Action::ElementalTuning { .. } => 10,
        Action::DeclareEnd => 1,
        Action::SwitchHands(_) | Action::RerollKeepMask(_) | Action::RerollPreset(_) => 5,
    }
}

/// Depth-limited negamax search with alpha-beta pruning directly over `GameV2`.
pub fn search_best_action(reg: &RegistryV2, game: &GameV2, depth: u8) -> (Action, f32) {
    let mut actions = ActionBuf::new();
    game.legal_rl_actions(reg, &mut actions);
    let root_actor = game.state.current_actor().unwrap_or(0);
    if actions.is_empty() {
        return (
            Action::DeclareEnd,
            evaluate_heuristic(&game.state, root_actor),
        );
    }
    if actions.len() == 1 || depth == 0 {
        return (
            actions.as_slice()[0],
            evaluate_heuristic(&game.state, root_actor),
        );
    }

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
    let mut child = *game;
    let has_multi = game.has_multi_rl_target_action(reg, root_actor);

    for &act in actions.iter() {
        let mut subs = [0u8; 4];
        let n_subs = if has_multi && let Some(idx) = act.to_index() {
            game.legal_sub_targets_for_rl_action(reg, root_actor, idx, &mut subs)
        } else {
            0
        };
        let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
        for &sub in sub_slice {
            game.clone_into(&mut child);
            child.step_rl_sub(reg, act, sub);
            let val = alphabeta(reg, &child, depth - 1, alpha, beta, root_actor);
            if val > best_val {
                best_val = val;
                best_action = act;
            }
            if best_val > alpha {
                alpha = best_val;
            }
        }
    }
    (best_action, best_val)
}

fn alphabeta(
    reg: &RegistryV2,
    game: &GameV2,
    depth: u8,
    mut alpha: f32,
    mut beta: f32,
    root_actor: u8,
) -> f32 {
    if depth == 0 || game.state.is_terminal() {
        return evaluate_heuristic(&game.state, root_actor);
    }
    let actor = game.state.current_actor().unwrap_or(root_actor);
    let maximizing = actor == root_actor;

    let mut actions = ActionBuf::new();
    game.legal_rl_actions(reg, &mut actions);
    if actions.is_empty() {
        return evaluate_heuristic(&game.state, root_actor);
    }

    let mut child = *game;
    let has_multi = game.has_multi_rl_target_action(reg, actor);
    if maximizing {
        let mut value = f32::NEG_INFINITY;
        'outer_max: for &act in actions.iter() {
            let mut subs = [0u8; 4];
            let n_subs = if has_multi && let Some(idx) = act.to_index() {
                game.legal_sub_targets_for_rl_action(reg, actor, idx, &mut subs)
            } else {
                0
            };
            let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
            for &sub in sub_slice {
                game.clone_into(&mut child);
                child.step_rl_sub(reg, act, sub);
                value = value.max(alphabeta(reg, &child, depth - 1, alpha, beta, root_actor));
                alpha = alpha.max(value);
                if alpha >= beta {
                    break 'outer_max;
                }
            }
        }
        value
    } else {
        let mut value = f32::INFINITY;
        'outer_min: for &act in actions.iter() {
            let mut subs = [0u8; 4];
            let n_subs = if has_multi && let Some(idx) = act.to_index() {
                game.legal_sub_targets_for_rl_action(reg, actor, idx, &mut subs)
            } else {
                0
            };
            let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
            for &sub in sub_slice {
                game.clone_into(&mut child);
                child.step_rl_sub(reg, act, sub);
                value = value.min(alphabeta(reg, &child, depth - 1, alpha, beta, root_actor));
                beta = beta.min(value);
                if beta <= alpha {
                    break 'outer_min;
                }
            }
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck_pool::DeckPool;
    use crate::v2::generated::registry::REGISTRY_V2;
    use crate::v2::state::{DicePoolV2, GameConfigV2, WaitingV2};
    use crate::v2::types::{DiceKind, PhaseKind};

    #[test]
    fn evaluate_heuristic_is_antisymmetric_and_handles_terminal() {
        let pool = DeckPool::builtin_classic();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        let h0 = evaluate_heuristic(&game.state, 0);
        let h1 = evaluate_heuristic(&game.state, 1);
        assert!((h0 + h1).abs() < 1e-4);

        game.state.phase = PhaseKind::GameEnd;
        game.state.waiting = WaitingV2::GameOver;
        game.state.winner = 0;
        assert_eq!(evaluate_heuristic(&game.state, 0), 1000.0);
        assert_eq!(evaluate_heuristic(&game.state, 1), -1000.0);
        game.state.winner = 255;
        assert_eq!(evaluate_heuristic(&game.state, 0), 0.0);
    }

    #[test]
    fn search_best_action_finds_immediate_lethal_and_returns_legal_action() {
        let pool = DeckPool::builtin_classic();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2 {
                always_omni: true,
                ..GameConfigV2::default()
            },
            7,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.stack.clear();
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 8);
        game.state.players[0].hands.clear();
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].characters[0].hp = 2;
        game.state.players[1].characters[1].hp = 0;
        game.state.players[1].characters[1].alive = false;
        game.state.players[1].characters[2].hp = 0;
        game.state.players[1].characters[2].alive = false;

        let (best, val) = search_best_action(&REGISTRY_V2, &game, 2);
        let mut legal = ActionBuf::new();
        game.legal_rl_actions(&REGISTRY_V2, &mut legal);
        assert!(legal.as_slice().contains(&best));
        assert!(
            matches!(best, Action::UseSkill(_)),
            "expected lethal skill, got {best:?}"
        );
        assert_eq!(val, 1000.0);

        let mut next = game;
        let out = next.step_rl(&REGISTRY_V2, best);
        assert!(out.terminal && out.winner == 0);

        let (term_act, term_val) = search_best_action(&REGISTRY_V2, &next, 2);
        assert_eq!(term_act, Action::DeclareEnd);
        assert_eq!(term_val, evaluate_heuristic(&next.state, 0));

        let (_, d0_val) = search_best_action(&REGISTRY_V2, &game, 0);
        assert_eq!(d0_val, evaluate_heuristic(&game.state, 0));
    }
}
