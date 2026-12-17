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

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn::prelude::*;
    use retaim_core::action::ACTION_SPACE_SIZE;
    use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS, PRIVILEGED_DIM};

    use crate::model::RetaimNetConfig;
    use crate::ppo::{load_checkpoint, save_checkpoint};
    use crate::vec_env::{RustBatchEnv, StepBatchOut};

    #[test]
    fn batch_env_zero_alloc_step_and_auto_reset() {
        let n = 4usize;
        let mut env = RustBatchEnv::new(n, 123, 0.01);
        let mut out = StepBatchOut::new(n);
        env.reset_all_into(&mut out);

        let mut total_dones = 0usize;
        let mut chosen = vec![0usize; n];
        for _ in 0..400 {
            for (i, slot) in chosen.iter_mut().enumerate().take(n) {
                let mrow = &out.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                *slot = mrow
                    .iter()
                    .position(|&m| m > 0.5)
                    .expect("every env must have >= 1 legal action");
            }
            env.step_batch_into(&chosen, &mut out);
            assert!(out.actor_obs.iter().all(|v| v.is_finite()));
            assert!(out.critic_priv.iter().all(|v| v.is_finite()));
            assert!(out.rewards.iter().all(|v| v.is_finite()));
            total_dones += out.dones.iter().filter(|&&d| d).count();
        }
        assert!(
            total_dones >= n,
            "expected all {n} envs to complete & auto-reset within 400 steps, got {total_dones}"
        );
    }

    #[test]
    fn net_forward_masks_illegal_actions_and_produces_finite_outputs() {
        let device = Device::default();
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let net = cfg.init(&device);

        let n = 2usize;
        let mut env = RustBatchEnv::new(n, 77, 0.0);
        let mut out = StepBatchOut::new(n);
        env.reset_all_into(&mut out);

        let obs_t =
            Tensor::<1>::from_data(out.actor_obs.as_slice(), &device).reshape([n, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), &device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), &device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let (lp_t, val_t, belief_t) = net.forward_all(obs_t, tok_t, priv_t, msk_t);
        assert_eq!(lp_t.dims(), [n, ACTION_SPACE_SIZE]);
        assert_eq!(val_t.dims(), [n]);
        assert_eq!(belief_t.dims(), [n, PRIVILEGED_DIM]);

        let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
        let val_vec: Vec<f32> = val_t.into_data().try_to_vec().unwrap();
        let belief_vec: Vec<f32> = belief_t.into_data().try_to_vec().unwrap();
        assert!(lp_vec.iter().all(|v| v.is_finite()));
        assert!(val_vec.iter().all(|v| v.is_finite()));
        assert!(belief_vec.iter().all(|v| v.is_finite()));

        // Verify probabilities sum to ~1 on legal actions and ~0 on masked illegal actions
        for i in 0..n {
            let mut legal_prob_sum = 0.0f32;
            for a in 0..ACTION_SPACE_SIZE {
                let p = lp_vec[i * ACTION_SPACE_SIZE + a].exp();
                let is_legal = out.action_mask_f32[i * ACTION_SPACE_SIZE + a] > 0.5;
                if is_legal {
                    legal_prob_sum += p;
                } else {
                    assert!(p < 1e-6, "illegal action {a} had non-zero probability {p}");
                }
            }
            assert!(
                (legal_prob_sum - 1.0).abs() < 1e-4,
                "legal probs must sum to 1.0, got {legal_prob_sum}"
            );
        }
    }

    #[test]
    fn autodiff_backward_step_and_checkpoint_roundtrip() {
        let infer_device = Device::default();
        let train_device = Device::autodiff(infer_device.clone());
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let model = cfg.init(&train_device);
        let mut optim = AdamWConfig::new().init();

        let n = 2usize;
        let mut env = RustBatchEnv::new(n, 555, 0.0);
        let mut out = StepBatchOut::new(n);
        env.reset_all_into(&mut out);

        let obs_t = Tensor::<1>::from_data(out.actor_obs.as_slice(), &train_device)
            .reshape([n, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), &train_device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), &train_device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &train_device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let (lp0, v0, b0) =
            model.forward_all(obs_t.clone(), tok_t.clone(), priv_t.clone(), msk_t.clone());
        let before_vals: Vec<f32> = v0.clone().into_data().try_to_vec().unwrap();

        // Single autodiff backward + AdamW update
        let loss =
            (v0.clone() * v0).mean() + (b0.clone() * b0).mean() - (lp0 * msk_t.clone()).mean();
        let loss_val: f32 = loss.clone().into_scalar::<f32>();
        assert!(loss_val.is_finite());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = optim.step(1e-2, model, grads);

        let infer_net = updated.valid().to_device(&infer_device);
        let obs_i = Tensor::<1>::from_data(out.actor_obs.as_slice(), &infer_device)
            .reshape([n, ACTOR_OBS_DIM]);
        let tok_i = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), &infer_device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let priv_i = Tensor::<1>::from_data(out.critic_priv.as_slice(), &infer_device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_i = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &infer_device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let (lp_saved, v_after, _) =
            infer_net.forward_all(obs_i.clone(), tok_i.clone(), priv_i.clone(), msk_i.clone());
        let after_vals: Vec<f32> = v_after.into_data().try_to_vec().unwrap();
        assert!(after_vals.iter().all(|v| v.is_finite()));
        assert_ne!(
            before_vals, after_vals,
            "AdamW update must change network predictions"
        );

        // Checkpoint save & reload produces identical logits within 1e-5
        let ckpt_path = std::env::temp_dir().join("retaim_ai_unit_test_ckpt.mpk");
        let ckpt_str = ckpt_path.to_str().unwrap();
        save_checkpoint(&infer_net, ckpt_str);
        let reloaded = load_checkpoint(&cfg, ckpt_str, &infer_device);
        let (lp_reloaded, _) = reloaded.forward_policy(obs_i, tok_i, msk_i);

        let a: Vec<f32> = lp_saved.into_data().try_to_vec().unwrap();
        let b: Vec<f32> = lp_reloaded.into_data().try_to_vec().unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x - y).abs() < 1e-5,
                "checkpoint logit mismatch: {x} vs {y}"
            );
        }
        let _ = std::fs::remove_file(&ckpt_path);
    }
}
