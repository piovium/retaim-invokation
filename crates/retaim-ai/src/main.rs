// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Single-binary Pure-Rust AI Trainer, Arena Evaluator & Live Server Bot (Burn 0.22 + CubeCL).
//
// Backends selected via Cargo feature (or `BURN_DEVICE` env var):
//   - default (`flex`):   Burn Flex pure-Rust SIMD CPU backend
//   - `--features metal`: Apple Silicon (M4 Mac) native Metal GPU + CubeCL Fusion
//   - `--features cuda`:  GCP NVIDIA L4 / A100 CUDA + CubeCL Fusion
//   - `--features wgpu`:  Cross-platform WebGPU / Vulkan / Metal

mod model;
mod ppo;
mod vec_env;

use std::env;

use burn::prelude::*;
use burn::tensor::TensorData;
use retaim_core::action::ACTION_SPACE_SIZE;
use retaim_core::cards::DECK_PYRO_VAPE;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
use retaim_proto::bridge::{choose_heuristic_response, encode_pb_state, rl_index_to_pb_response};
use retaim_proto::client::{DeckPayload, ServerBotClient};

use crate::model::{RetaimNet, RetaimNetConfig};
use crate::ppo::{PpoConfig, evaluate_net, load_checkpoint, run_ppo_training};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn run_neural_server_bot(
    net: &RetaimNet,
    device: &Device,
    server_url: &str,
    room_id: Option<i64>,
    name: &str,
) {
    let deck = DeckPayload {
        characters: DECK_PYRO_VAPE.characters.to_vec(),
        cards: DECK_PYRO_VAPE.cards.to_vec(),
    };
    let client = match room_id {
        Some(rid) => {
            println!("[RetaimAI] Joining room {rid} on {server_url}...");
            ServerBotClient::join_room(server_url, rid, name, &deck).expect("failed to join room")
        }
        None => {
            let (c, rid) = ServerBotClient::create_room(server_url, name, &deck)
                .expect("failed to create room");
            println!("[RetaimAI] Created room {rid} on {server_url}, waiting for opponent...");
            c
        }
    };

    let mut rpc_count = 0usize;
    let winner = client
        .run_match(|state, my_who, req| {
            rpc_count += 1;
            let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
            let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
            let mut bool_mask = [false; ACTION_SPACE_SIZE];
            encode_pb_state(
                state,
                my_who,
                Some(req),
                &mut actor_obs,
                &mut token_ids,
                &mut bool_mask,
            );

            let any_valid = bool_mask.iter().any(|&b| b);
            let chosen_idx = if any_valid {
                let mask_f32: Vec<f32> = bool_mask
                    .iter()
                    .map(|&b| if b { 1.0 } else { 0.0 })
                    .collect();
                let obs_t = Tensor::<2>::from_data(
                    TensorData::new(actor_obs.to_vec(), [1, ACTOR_OBS_DIM]),
                    device,
                );
                let tok_t = Tensor::<2, Int>::from_data(
                    TensorData::new(token_ids.to_vec(), [1, NUM_ENTITY_TOKENS]),
                    device,
                );
                let msk_t = Tensor::<2>::from_data(
                    TensorData::new(mask_f32, [1, ACTION_SPACE_SIZE]),
                    device,
                );
                let (lp_t, _) = net.forward_policy(obs_t, tok_t, msk_t);
                let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
                let mut best_i = 57usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, (&lp, &ok)) in lp_vec.iter().zip(bool_mask.iter()).enumerate() {
                    if ok && lp > best_v {
                        best_v = lp;
                        best_i = i;
                    }
                }
                best_i
            } else {
                999
            };

            rl_index_to_pb_response(state, my_who, req, chosen_idx)
        })
        .expect("match error");

    println!("[RetaimAI] Match finished after {rpc_count} neural RPCs! Winner: {winner:?}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("train");
    // Burn 0.22 picks enabled GPU (CUDA/Metal/WGPU) before CPU (Flex), or respects `BURN_DEVICE`.
    let device = Device::default();

    let d_model = arg_val(&args, "--d-model")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128usize);
    let n_heads = arg_val(&args, "--heads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4usize);
    let n_layers = arg_val(&args, "--layers")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3usize);

    match cmd {
        "train" => {
            let mut cfg = PpoConfig {
                d_model,
                n_heads,
                n_layers,
                ..PpoConfig::default()
            };
            if let Some(v) = arg_val(&args, "--num-envs").and_then(|s| s.parse().ok()) {
                cfg.num_envs = v;
            }
            if let Some(v) = arg_val(&args, "--rollout-steps").and_then(|s| s.parse().ok()) {
                cfg.rollout_steps = v;
            }
            if let Some(v) = arg_val(&args, "--updates").and_then(|s| s.parse().ok()) {
                cfg.total_updates = v;
            }
            if let Some(v) = arg_val(&args, "--minibatch").and_then(|s| s.parse().ok()) {
                cfg.minibatch_size = v;
            }
            if let Some(v) = arg_val(&args, "--epochs").and_then(|s| s.parse().ok()) {
                cfg.ppo_epochs = v;
            }
            if let Some(v) = arg_val(&args, "--eval-every").and_then(|s| s.parse().ok()) {
                cfg.eval_every = v;
            }
            if let Some(v) = arg_val(&args, "--log-every").and_then(|s| s.parse().ok()) {
                cfg.log_every = v;
            }
            if let Some(v) = arg_val(&args, "--save") {
                cfg.save_path = v;
            }
            run_ppo_training(&cfg, &device);
        }
        "eval" => {
            let ckpt = arg_val(&args, "--checkpoint")
                .unwrap_or_else(|| "checkpoints/burn_latest".to_string());
            let games = arg_val(&args, "--games")
                .and_then(|s| s.parse().ok())
                .unwrap_or(32usize);
            let net_cfg = RetaimNetConfig::new()
                .with_d_model(d_model)
                .with_n_heads(n_heads)
                .with_n_layers(n_layers);
            let net = load_checkpoint(&net_cfg, &ckpt, &device);
            let wr_rnd = evaluate_net(&net, &device, false, games, 0);
            let wr_d2 = evaluate_net(&net, &device, true, games.min(24), 2);
            println!(
                "[RetaimAI Eval] ckpt={ckpt} | vs Random: {:.1}% | vs Search(d=2): {:.1}%",
                wr_rnd * 100.0,
                wr_d2 * 100.0
            );
        }
        "bot" => {
            let server =
                arg_val(&args, "--server").unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
            let room_id = arg_val(&args, "--room").and_then(|s| s.parse::<i64>().ok());
            let name = arg_val(&args, "--name").unwrap_or_else(|| "RetaimBurnAI".to_string());
            if args.iter().any(|a| a == "--heuristic") {
                let deck = DeckPayload {
                    characters: DECK_PYRO_VAPE.characters.to_vec(),
                    cards: DECK_PYRO_VAPE.cards.to_vec(),
                };
                let client = match room_id {
                    Some(rid) => {
                        println!("[RetaimAI] Joining room {rid} on {server} (heuristic)...");
                        ServerBotClient::join_room(&server, rid, &name, &deck)
                            .expect("failed to join room")
                    }
                    None => {
                        let (c, rid) = ServerBotClient::create_room(&server, &name, &deck)
                            .expect("failed to create room");
                        println!("[RetaimAI] Created room {rid} on {server} (heuristic)...");
                        c
                    }
                };
                let winner = client
                    .run_match(choose_heuristic_response)
                    .expect("match error");
                println!("[RetaimAI] Match finished! Winner: {winner:?}");
            } else {
                let net_cfg = RetaimNetConfig::new()
                    .with_d_model(d_model)
                    .with_n_heads(n_heads)
                    .with_n_layers(n_layers);
                let net = match arg_val(&args, "--checkpoint") {
                    Some(ckpt) => load_checkpoint(&net_cfg, &ckpt, &device),
                    None => net_cfg.init(&device),
                };
                run_neural_server_bot(&net, &device, &server, room_id, &name);
            }
        }
        _ => {
            eprintln!("Usage: retaim-ai <train|eval|bot> [options]");
            std::process::exit(1);
        }
    }
}
