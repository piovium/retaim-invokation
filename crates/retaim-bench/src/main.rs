// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Throughput benchmark + Search-vs-Random Elo sanity check + Live Server Heuristic Bot CLI.

use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, ActionBuf};
use retaim_core::cards::{CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE, META_DECKS};
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM, encode_observation};
use retaim_core::engine::{legal_actions, new_game, step};
use retaim_core::generated_catalog::FULL_CATALOG;
use retaim_core::rng::MinStdRng;
use retaim_core::search::search_best_action;
use retaim_core::state::{GameConfig, GameState};
use retaim_proto::bridge::choose_heuristic_response;
use retaim_proto::client::{DeckPayload, ServerBotClient};

fn run_benchmark(num_games: usize, with_encoding: bool) {
    println!(
        "=== retaim-core Benchmark (size_of::<GameState> = {} bytes, catalog = {} defs) ===",
        std::mem::size_of::<GameState>(),
        FULL_CATALOG.len()
    );

    // 1. Single-threaded raw rollout
    let start = Instant::now();
    let mut total_steps = 0u64;
    let mut buf = ActionBuf::new();
    let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
    let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
    let mut critic_priv = [0.0f32; PRIVILEGED_DIM];
    let mut mask = [false; ACTION_SPACE_SIZE];

    let st_games = (num_games / 4).max(200);
    for g in 0..st_games {
        let d0 = &META_DECKS[g % META_DECKS.len()];
        let d1 = &META_DECKS[(g + 1) % META_DECKS.len()];
        let mut state = new_game(
            &CORE_REGISTRY,
            d0,
            d1,
            (g as u32) + 1,
            GameConfig::default(),
        );
        let mut rng = MinStdRng::new((g as u32) * 997 + 13);
        while !state.is_terminal() {
            if with_encoding {
                encode_observation(
                    &CORE_REGISTRY,
                    &state,
                    &mut actor_obs,
                    &mut token_ids,
                    &mut critic_priv,
                    &mut mask,
                );
            }
            legal_actions(&CORE_REGISTRY, &state, &mut buf);
            let act = buf.as_slice()[rng.next_bound(buf.len())];
            step(&CORE_REGISTRY, &mut state, act);
            total_steps += 1;
        }
    }
    let dt = start.elapsed().as_secs_f64();
    println!(
        "[1 thread, encode={with_encoding}] {st_games} games ({total_steps} steps) in {dt:.3}s => {:.0} games/s | {:.0} steps/s",
        (st_games as f64) / dt,
        (total_steps as f64) / dt
    );

    // 2. Multi-threaded Rayon rollout
    let start_mt = Instant::now();
    let mt_steps = AtomicU64::new(0);
    (0..num_games).into_par_iter().for_each(|g| {
        let d0 = &META_DECKS[g % META_DECKS.len()];
        let d1 = &META_DECKS[(g + 1) % META_DECKS.len()];
        let mut state = new_game(
            &CORE_REGISTRY,
            d0,
            d1,
            (g as u32) + 100_000,
            GameConfig::default(),
        );
        let mut rng = MinStdRng::new((g as u32) * 997 + 17);
        let mut local_buf = ActionBuf::new();
        let mut a_obs = [0.0f32; ACTOR_OBS_DIM];
        let mut t_ids = [0i32; NUM_ENTITY_TOKENS];
        let mut c_priv = [0.0f32; PRIVILEGED_DIM];
        let mut m_out = [false; ACTION_SPACE_SIZE];
        let mut steps = 0u64;
        while !state.is_terminal() {
            if with_encoding {
                encode_observation(
                    &CORE_REGISTRY,
                    &state,
                    &mut a_obs,
                    &mut t_ids,
                    &mut c_priv,
                    &mut m_out,
                );
            }
            legal_actions(&CORE_REGISTRY, &state, &mut local_buf);
            let act = local_buf.as_slice()[rng.next_bound(local_buf.len())];
            step(&CORE_REGISTRY, &mut state, act);
            steps += 1;
        }
        mt_steps.fetch_add(steps, Ordering::Relaxed);
    });
    let dt_mt = start_mt.elapsed().as_secs_f64();
    let s_mt = mt_steps.load(Ordering::Relaxed);
    println!(
        "[Rayon ({} threads), encode={with_encoding}] {num_games} games ({s_mt} steps) in {dt_mt:.3}s => {:.0} games/s | {:.0} steps/s",
        rayon::current_num_threads(),
        (num_games as f64) / dt_mt,
        (s_mt as f64) / dt_mt
    );

    // 3. Search(depth=2) vs Random win-rate sanity check
    let eval_games = 40;
    let start_eval = Instant::now();
    let wins = AtomicU64::new(0);
    (0..eval_games).into_par_iter().for_each(|g| {
        let mut state = new_game(
            &CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            (g as u32) * 31 + 5,
            GameConfig::default(),
        );
        let mut rng = MinStdRng::new((g as u32) * 131 + 9);
        let mut local_buf = ActionBuf::new();
        let search_side = (g % 2) as u8;
        while !state.is_terminal() {
            let actor = state.current_actor().unwrap_or(0);
            let act = if actor == search_side {
                search_best_action(&CORE_REGISTRY, &state, 2).0
            } else {
                legal_actions(&CORE_REGISTRY, &state, &mut local_buf);
                local_buf.as_slice()[rng.next_bound(local_buf.len())]
            };
            step(&CORE_REGISTRY, &mut state, act);
        }
        if state.winner == search_side {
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

fn run_server_bot(server_url: &str, room_id: Option<i64>) {
    let deck = DeckPayload {
        characters: DECK_PYRO_VAPE.characters.to_vec(),
        cards: DECK_PYRO_VAPE.cards.to_vec(),
    };
    let client = match room_id {
        Some(rid) => {
            println!("Joining room {rid} on {server_url}...");
            ServerBotClient::join_room(server_url, rid, "RetaimBot", &deck)
                .expect("failed to join room")
        }
        None => {
            let (c, rid) = ServerBotClient::create_room(server_url, "RetaimBot", &deck)
                .expect("failed to create room");
            println!("Created room {rid} on {server_url}, waiting for opponent...");
            c
        }
    };
    let winner = client
        .run_match(|state, my_who, req| choose_heuristic_response(state, my_who, req))
        .expect("match error");
    println!("Match finished! Winner: {winner:?}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("bot") {
        let url = args
            .get(2)
            .map(|s| s.as_str())
            .unwrap_or("http://localhost:3000");
        let room_id = args.get(3).and_then(|s| s.parse::<i64>().ok());
        run_server_bot(url, room_id);
        return;
    }

    let num_games = args
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4000);
    run_benchmark(num_games, false);
    run_benchmark(num_games, true);
}
