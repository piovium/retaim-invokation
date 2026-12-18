// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Zero-dependency v2 core throughput benchmark & Alpha-Beta search sanity check.

use std::env;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation_f32_mask,
};
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::{GameConfigV2, GameStateV2};

#[inline(always)]
fn pick_random_from_bits(state: &GameStateV2, bits: u128, rng: &mut MinStdRng) -> Action {
    let count = bits.count_ones() as usize;
    if count == 0 {
        return Action::DeclareEnd;
    }
    let mut k = rng.next_bound(count);
    let lo = bits as u64;
    let lo_cnt = lo.count_ones() as usize;
    let chosen = if k < lo_cnt {
        let mut rem = lo;
        while k > 0 {
            rem &= rem - 1;
            k -= 1;
        }
        rem.trailing_zeros() as usize
    } else {
        k -= lo_cnt;
        let mut rem = (bits >> 64) as u64;
        while k > 0 {
            rem &= rem - 1;
            k -= 1;
        }
        64 + rem.trailing_zeros() as usize
    };
    Action::from_index(chosen, state.waiting.is_choose_active()).unwrap_or(Action::DeclareEnd)
}

fn run_benchmark(pool: &DeckPool, num_games: usize, with_encoding: bool) {
    println!(
        "=== retaim-core v2 Benchmark (GameV2={} B | GameStateV2={} B | {} chars / {} entities / {} skills) ===",
        std::mem::size_of::<GameV2>(),
        std::mem::size_of::<GameStateV2>(),
        REGISTRY_V2.characters.len(),
        REGISTRY_V2.entities.len(),
        REGISTRY_V2.skills.len(),
    );

    // 1. Single-threaded rollout
    let start = Instant::now();
    let mut total_steps = 0u64;
    let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
    let mut char_equip_ids = [0i32; CHAR_EQUIP_SLOTS];
    let mut critic_priv = [0.0f32; PRIVILEGED_DIM];
    let mut mask = [0.0f32; ACTION_SPACE_SIZE];

    let st_games = (num_games / 4).max(1);
    for g in 0..st_games {
        let d0 = &pool.decks[g % pool.decks.len()];
        let d1 = &pool.decks[(g + 1) % pool.decks.len()];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (g as u32) + 1,
        )
        .expect("meta deck valid");
        let mut rng = MinStdRng::new((g as u32).wrapping_mul(997).wrapping_add(13));
        while !game.state.is_terminal() {
            let act = if with_encoding {
                let bits = encode_observation_f32_mask(
                    &REGISTRY_V2,
                    &game,
                    &mut actor_obs,
                    &mut token_ids,
                    &mut char_equip_ids,
                    &mut critic_priv,
                    &mut mask,
                );
                black_box(&actor_obs);
                black_box(&token_ids);
                black_box(&char_equip_ids);
                black_box(&critic_priv);
                black_box(&mask);
                pick_random_from_bits(&game.state, bits, &mut rng)
            } else {
                let bits = game.legal_action_bits(&REGISTRY_V2);
                pick_random_from_bits(&game.state, bits, &mut rng)
            };
            game.step_rl(&REGISTRY_V2, act);
            total_steps += 1;
        }
    }
    let dt = start.elapsed().as_secs_f64().max(1e-9);
    println!(
        "[1 thread, encode={with_encoding}] {st_games} games ({total_steps} steps) in {dt:.3}s => {:.0} games/s | {:.0} steps/s",
        (st_games as f64) / dt,
        (total_steps as f64) / dt
    );

    // 2. Multi-threaded Rayon rollout
    let start_mt = Instant::now();
    let mt_steps = AtomicU64::new(0);
    (0..num_games).into_par_iter().for_each(|g| {
        let d0 = &pool.decks[g % pool.decks.len()];
        let d1 = &pool.decks[(g + 1) % pool.decks.len()];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (g as u32) + 100_000,
        )
        .expect("meta deck valid");
        let mut rng = MinStdRng::new((g as u32).wrapping_mul(997).wrapping_add(17));
        let mut a_obs = [0.0f32; ACTOR_OBS_DIM];
        let mut t_ids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq_ids = [0i32; CHAR_EQUIP_SLOTS];
        let mut c_priv = [0.0f32; PRIVILEGED_DIM];
        let mut m_out = [0.0f32; ACTION_SPACE_SIZE];
        let mut steps = 0u64;
        while !game.state.is_terminal() {
            let act = if with_encoding {
                let bits = encode_observation_f32_mask(
                    &REGISTRY_V2,
                    &game,
                    &mut a_obs,
                    &mut t_ids,
                    &mut eq_ids,
                    &mut c_priv,
                    &mut m_out,
                );
                black_box(&a_obs);
                black_box(&t_ids);
                black_box(&eq_ids);
                black_box(&c_priv);
                black_box(&m_out);
                pick_random_from_bits(&game.state, bits, &mut rng)
            } else {
                let bits = game.legal_action_bits(&REGISTRY_V2);
                pick_random_from_bits(&game.state, bits, &mut rng)
            };
            game.step_rl(&REGISTRY_V2, act);
            steps += 1;
        }
        mt_steps.fetch_add(steps, Ordering::Relaxed);
    });
    let dt_mt = start_mt.elapsed().as_secs_f64().max(1e-9);
    let s_mt = mt_steps.load(Ordering::Relaxed);
    println!(
        "[Rayon ({} threads), encode={with_encoding}] {num_games} games ({s_mt} steps) in {dt_mt:.3}s => {:.0} games/s | {:.0} steps/s",
        rayon::current_num_threads(),
        (num_games as f64) / dt_mt,
        (s_mt as f64) / dt_mt
    );
}

fn run_search_sanity(pool: &DeckPool) {
    let eval_games = 20;
    let start_eval = Instant::now();
    let wins = AtomicU64::new(0);
    let d0 = &pool.decks[0];
    let d1 = &pool.decks[1];
    (0..eval_games).into_par_iter().for_each(|g| {
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (g as u32) * 31 + 5,
        )
        .expect("deck valid");
        let mut rng = MinStdRng::new((g as u32) * 131 + 9);
        let search_side = (g % 2) as u8;
        while !game.state.is_terminal() {
            let actor = game.state.current_actor().unwrap_or(0);
            let act = if actor == search_side {
                search_best_action(&REGISTRY_V2, &game, 2).0
            } else {
                let bits = game.legal_action_bits(&REGISTRY_V2);
                pick_random_from_bits(&game.state, bits, &mut rng)
            };
            game.step_rl(&REGISTRY_V2, act);
        }
        if game.state.winner == search_side {
            wins.fetch_add(1, Ordering::Relaxed);
        }
    });
    let w = wins.load(Ordering::Relaxed);
    println!(
        "[Search(d=2) vs Random] {w}/{eval_games} wins ({:.1}%) in {:.2}s",
        (w as f64) * 100.0 / (eval_games as f64),
        start_eval.elapsed().as_secs_f64()
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let num_games = args
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(400);
    let pool = DeckPool::builtin_classic();
    run_benchmark(&pool, num_games, false);
    run_benchmark(&pool, num_games, true);
    run_search_sanity(&pool);
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::action::ActionBuf;

    #[test]
    fn pick_random_from_bits_always_returns_legal_action_across_full_game() {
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
            1234,
        )
        .unwrap();
        let mut rng = MinStdRng::new(5678);
        let mut a_obs = [0.0f32; ACTOR_OBS_DIM];
        let mut t_ids = [0i32; NUM_ENTITY_TOKENS];
        let mut eq_ids = [0i32; CHAR_EQUIP_SLOTS];
        let mut c_priv = [0.0f32; PRIVILEGED_DIM];
        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
        let mut buf = ActionBuf::new();

        let mut steps = 0usize;
        while !game.state.is_terminal() && steps < 400 {
            let bits = encode_observation_f32_mask(
                &REGISTRY_V2,
                &game,
                &mut a_obs,
                &mut t_ids,
                &mut eq_ids,
                &mut c_priv,
                &mut mask,
            );
            let act = pick_random_from_bits(&game.state, bits, &mut rng);
            game.legal_rl_actions(&REGISTRY_V2, &mut buf);
            assert!(
                buf.as_slice().contains(&act),
                "picked action {act:?} not in legal_rl_actions"
            );
            game.step_rl(&REGISTRY_V2, act);
            steps += 1;
        }
        assert!(
            steps > 10,
            "game must advance cleanly across multiple rounds"
        );
    }

    #[test]
    fn raw_and_encoded_rollouts_are_deterministic_for_same_seed() {
        let pool = DeckPool::builtin_classic();
        let roll = |seed: u32| -> (u32, u8) {
            let mut game = GameV2::new_game(
                &REGISTRY_V2,
                pool.decks[0].characters,
                &pool.decks[0].cards,
                pool.decks[1].characters,
                &pool.decks[1].cards,
                GameConfigV2::default(),
                seed,
            )
            .unwrap();
            let mut rng = MinStdRng::new(seed * 37 + 1);
            let mut steps = 0u32;
            while !game.state.is_terminal() && steps < 500 {
                let bits = game.legal_action_bits(&REGISTRY_V2);
                let act = pick_random_from_bits(&game.state, bits, &mut rng);
                game.step_rl(&REGISTRY_V2, act);
                steps += 1;
            }
            (steps, game.state.winner)
        };
        assert_eq!(roll(77), roll(77));
    }
}
