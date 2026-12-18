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
mod search_nn;
mod vec_env;

use std::env;

use burn::prelude::*;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::cards::CORE_REGISTRY;
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::{ACTOR_OBS_DIM, NUM_ENTITY_TOKENS};
use retaim_core::engine::{legal_action_mask, new_game_from_ids, step};
use retaim_core::search::search_best_action;
use retaim_core::share_code::decode_share_code;
use retaim_core::state::GameConfig;
use retaim_proto::bridge::{
    LiveHistoryTracker, choose_heuristic_response, encode_pb_state_with_history,
    reconstruct_shadow_game_state, rl_index_to_pb_response,
};
use retaim_proto::client::{DeckPayload, ServerBotClient};

use crate::model::{RetaimNet, RetaimNetConfig};
use crate::ppo::{
    PpoConfig, evaluate_net_with_pool, load_checkpoint, parse_precision_dtype, resolve_deck_pool,
    run_ppo_training,
};
use crate::search_nn::{BeliefSearchConfig, belief_puct_search};

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str) -> Option<T>
where
    T::Err: std::fmt::Display,
{
    arg_val(args, flag).map(|raw| {
        raw.parse::<T>()
            .unwrap_or_else(|e| panic!("invalid value for {flag} (`{raw}`): {e}"))
    })
}

fn validate_model_dims(d_model: usize, n_heads: usize, n_layers: usize) {
    assert!(d_model > 0, "--d-model must be > 0");
    assert!(n_heads > 0, "--heads must be > 0");
    assert!(n_layers > 0, "--layers must be > 0");
    assert_eq!(
        d_model % n_heads,
        0,
        "--d-model ({d_model}) must be divisible by --heads ({n_heads})"
    );
}

fn resolve_bot_deck(deck_code: Option<&str>, decks_arg: Option<&str>) -> DeckPayload {
    if let Some(code) = deck_code {
        let (chars, cards) = decode_share_code(CORE_REGISTRY, code)
            .unwrap_or_else(|e| panic!("invalid --deck-code: {e}"));
        return DeckPayload {
            characters: chars.to_vec(),
            cards: cards.to_vec(),
        };
    }
    let pool = resolve_deck_pool(decks_arg);
    let first = pool
        .decks
        .first()
        .expect("resolved deck pool must contain at least one deck");
    DeckPayload {
        characters: first.characters.to_vec(),
        cards: first.cards.to_vec(),
    }
}

fn run_neural_server_bot(
    net: &RetaimNet,
    device: &Device,
    server_url: &str,
    room_id: Option<i64>,
    name: &str,
    deck: &DeckPayload,
    search_cfg: Option<BeliefSearchConfig>,
) {
    let client = match room_id {
        Some(rid) => {
            println!("[RetaimAI] Joining room {rid} on {server_url}...");
            ServerBotClient::join_room(server_url, rid, name, deck).expect("failed to join room")
        }
        None => {
            let (c, rid) = ServerBotClient::create_room(server_url, name, deck)
                .expect("failed to create room");
            println!("[RetaimAI] Created room {rid} on {server_url}, waiting for opponent...");
            c
        }
    };

    let mut rpc_count = 0usize;
    let history = std::cell::RefCell::new(LiveHistoryTracker::new());
    let winner = client
        .run_match_with_observer(
            |state, my_who, req| {
                rpc_count += 1;
                let mut hist = history.borrow_mut();
                hist.observe(state);
                let mut actor_obs = [0.0f32; ACTOR_OBS_DIM];
                let mut token_ids = [0i32; NUM_ENTITY_TOKENS];
                let mut bool_mask = [false; ACTION_SPACE_SIZE];
                encode_pb_state_with_history(
                    state,
                    my_who,
                    Some(req),
                    hist.newest_first(),
                    &mut actor_obs,
                    &mut token_ids,
                    &mut bool_mask,
                );

                let any_valid = bool_mask.iter().any(|&b| b);
                let chosen_idx = if any_valid {
                    // Optional test-time Belief-PUCT lookahead on shadow state
                    let search_choice = search_cfg.and_then(|scfg| {
                        let shadow = reconstruct_shadow_game_state(state, my_who, req, &hist)?;
                        let idx = belief_puct_search(
                            CORE_REGISTRY,
                            &shadow,
                            net,
                            device,
                            scfg,
                            (rpc_count as u32).wrapping_mul(997).wrapping_add(13),
                        );
                        (idx < ACTION_SPACE_SIZE && bool_mask[idx]).then_some(idx)
                    });

                    if let Some(idx) = search_choice {
                        idx
                    } else {
                        let mut mask_f32 = [0.0f32; ACTION_SPACE_SIZE];
                        for (dst, &ok) in mask_f32.iter_mut().zip(bool_mask.iter()) {
                            *dst = if ok { 1.0 } else { 0.0 };
                        }
                        let obs_t = Tensor::<1>::from_data(actor_obs.as_slice(), device)
                            .reshape([1, ACTOR_OBS_DIM]);
                        let tok_t = Tensor::<1, Int>::from_data(token_ids.as_slice(), device)
                            .reshape([1, NUM_ENTITY_TOKENS]);
                        let msk_t = Tensor::<1>::from_data(mask_f32.as_slice(), device)
                            .reshape([1, ACTION_SPACE_SIZE]);
                        let (lp_t, _) = net.forward_policy(obs_t, tok_t, msk_t);
                        let lp_vec: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
                        ppo::argmax_masked(&lp_vec, &mask_f32)
                    }
                } else {
                    999
                };

                rl_index_to_pb_response(state, my_who, req, chosen_idx)
            },
            |state, _my_who| {
                history.borrow_mut().observe(state);
            },
        )
        .expect("match error");

    println!("[RetaimAI] Match finished after {rpc_count} neural RPCs! Winner: {winner:?}");
}

fn evaluate_belief_puct_vs_search(
    net: &RetaimNet,
    device: &Device,
    scfg: BeliefSearchConfig,
    num_games: usize,
    opp_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    let mut wins = 0usize;
    let mut mask = [false; ACTION_SPACE_SIZE];
    for g in 0..num_games {
        let d0 = &deck_pool.decks[g % deck_pool.len()];
        let d1 = &deck_pool.decks[(g + 1) % deck_pool.len()];
        let mut st = new_game_from_ids(
            CORE_REGISTRY,
            &d0.characters,
            &d0.cards,
            &d1.characters,
            &d1.cards,
            (g as u32).wrapping_mul(131).wrapping_add(7),
            GameConfig::default(),
        );
        let model_seat = (g % 2) as u8;
        let mut step_i = 0u32;
        while !st.is_terminal() && step_i < 1200 {
            let actor = st.current_actor().unwrap_or(0);
            let act = if actor == model_seat {
                let idx = belief_puct_search(
                    CORE_REGISTRY,
                    &st,
                    net,
                    device,
                    scfg,
                    (g as u32)
                        .wrapping_mul(1009)
                        .wrapping_add(step_i)
                        .wrapping_add(1),
                );
                legal_action_mask(CORE_REGISTRY, &st, &mut mask);
                let safe_idx = if idx < ACTION_SPACE_SIZE && mask[idx] {
                    idx
                } else {
                    mask.iter().position(|&m| m).unwrap_or(57)
                };
                Action::from_index(safe_idx, st.waiting.is_choose_active())
                    .unwrap_or(Action::DeclareEnd)
            } else {
                search_best_action(CORE_REGISTRY, &st, opp_depth).0
            };
            step(CORE_REGISTRY, &mut st, act);
            step_i += 1;
        }
        if st.winner == model_seat {
            wins += 1;
        }
    }
    (wins as f32) / (num_games.max(1) as f32)
}

fn init_optimal_device() -> Device {
    #[cfg(feature = "metal")]
    {
        // Force native Apple Metal Shading Language (MSL), adaptive sub-slice unified memory pool,
        // and aggregate up to 128 CubeCL kernels per Metal command buffer for M1-M4 GPUs.
        Device::wgpu_options()
            .graphics_api(burn::tensor::wgpu::WgpuBackend::Metal)
            .memory_config(burn::tensor::wgpu::MemoryConfiguration::Adaptive)
            .tasks_max(128)
            .init()
            .unwrap_or_else(|_| Device::default())
    }
    #[cfg(not(feature = "metal"))]
    {
        Device::default()
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("train");
    let device = init_optimal_device();

    let d_model_arg: Option<usize> = parse_arg(&args, "--d-model");
    let n_heads_arg: Option<usize> = parse_arg(&args, "--heads");
    let n_layers_arg: Option<usize> = parse_arg(&args, "--layers");

    match cmd {
        "train" => {
            let mut cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PpoConfig::from_preset(p),
                None => PpoConfig::default(),
            };
            if let Some(v) = d_model_arg {
                cfg.d_model = v;
            }
            if let Some(v) = n_heads_arg {
                cfg.n_heads = v;
            }
            if let Some(v) = n_layers_arg {
                cfg.n_layers = v;
            }
            validate_model_dims(cfg.d_model, cfg.n_heads, cfg.n_layers);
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
            if let Some(v) = arg_val(&args, "--lr").and_then(|s| s.parse().ok()) {
                cfg.lr = v;
            }
            if let Some(v) = arg_val(&args, "--seed").and_then(|s| s.parse().ok()) {
                cfg.seed = v;
            }
            if let Some(v) = arg_val(&args, "--eval-every").and_then(|s| s.parse().ok()) {
                cfg.eval_every = v;
            }
            if let Some(v) = arg_val(&args, "--log-every").and_then(|s| s.parse().ok()) {
                cfg.log_every = v;
            }
            if let Some(v) = arg_val(&args, "--save-every").and_then(|s| s.parse().ok()) {
                cfg.save_every = v;
            }
            if let Some(v) = arg_val(&args, "--rnad-eta").and_then(|s| s.parse().ok()) {
                cfg.rnad_eta = v;
            }
            if let Some(v) = arg_val(&args, "--rnad-sync").and_then(|s| s.parse().ok()) {
                cfg.rnad_sync_every = v;
            }
            if let Some(v) = arg_val(&args, "--save") {
                cfg.save_path = v;
            }
            if let Some(v) = arg_val(&args, "--resume") {
                cfg.resume_path = Some(v);
            }
            if let Some(v) = arg_val(&args, "--decks") {
                cfg.decks_path = Some(v);
            }
            if let Some(v) = arg_val(&args, "--mix-random").and_then(|s| s.parse().ok()) {
                cfg.mix_random = v;
            }
            if let Some(v) = arg_val(&args, "--precision") {
                cfg.infer_dtype = parse_precision_dtype(&v);
            }
            run_ppo_training(&cfg, &device);
        }
        "eval" => {
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PpoConfig::from_preset(p),
                None => PpoConfig::default(),
            };
            let deck_pool = resolve_deck_pool(arg_val(&args, "--decks").as_deref());
            let d_model = d_model_arg.unwrap_or(preset_cfg.d_model);
            let n_heads = n_heads_arg.unwrap_or(preset_cfg.n_heads);
            let n_layers = n_layers_arg.unwrap_or(preset_cfg.n_layers);
            let ckpt =
                arg_val(&args, "--checkpoint").unwrap_or_else(|| preset_cfg.save_path.clone());
            let games = arg_val(&args, "--games")
                .and_then(|s| s.parse().ok())
                .unwrap_or(32usize);
            let search_sims = arg_val(&args, "--search-sims")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0usize);
            let search_worlds = arg_val(&args, "--search-worlds")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8usize);
            let net_cfg = RetaimNetConfig::new()
                .with_d_model(d_model)
                .with_n_heads(n_heads)
                .with_n_layers(n_layers);
            let net = load_checkpoint(&net_cfg, &ckpt, &device);
            let wr_rnd = evaluate_net_with_pool(&net, &device, false, games, 0, &deck_pool);
            let wr_d2 = evaluate_net_with_pool(&net, &device, true, games.min(24), 2, &deck_pool);
            if search_sims > 0 {
                let scfg = BeliefSearchConfig {
                    num_worlds: search_worlds,
                    sims_per_world: search_sims,
                    ..BeliefSearchConfig::default()
                };
                let wr_puct = evaluate_belief_puct_vs_search(
                    &net,
                    &device,
                    scfg,
                    games.min(16),
                    2,
                    &deck_pool,
                );
                println!(
                    "[RetaimAI Eval] ckpt={ckpt} decks={} | Policy vs Random: {:.1}% | Policy vs Search(d=2): {:.1}% | Belief-PUCT({}x{}) vs Search(d=2): {:.1}%",
                    deck_pool.source,
                    wr_rnd * 100.0,
                    wr_d2 * 100.0,
                    search_worlds,
                    search_sims,
                    wr_puct * 100.0,
                );
            } else {
                println!(
                    "[RetaimAI Eval] ckpt={ckpt} decks={} | vs Random: {:.1}% | vs Search(d=2): {:.1}%",
                    deck_pool.source,
                    wr_rnd * 100.0,
                    wr_d2 * 100.0
                );
            }
        }
        "bot" => {
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PpoConfig::from_preset(p),
                None => PpoConfig::default(),
            };
            let d_model = d_model_arg.unwrap_or(preset_cfg.d_model);
            let n_heads = n_heads_arg.unwrap_or(preset_cfg.n_heads);
            let n_layers = n_layers_arg.unwrap_or(preset_cfg.n_layers);
            let server =
                arg_val(&args, "--server").unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
            let room_id = arg_val(&args, "--room").and_then(|s| s.parse::<i64>().ok());
            let name = arg_val(&args, "--name").unwrap_or_else(|| "RetaimBurnAI".to_string());
            let deck = resolve_bot_deck(
                arg_val(&args, "--deck-code").as_deref(),
                arg_val(&args, "--decks").as_deref(),
            );
            if args.iter().any(|a| a == "--heuristic") {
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
                let search_sims = arg_val(&args, "--search-sims")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0usize);
                let search_worlds = arg_val(&args, "--search-worlds")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(8usize);
                let search_cfg = (search_sims > 0).then_some(BeliefSearchConfig {
                    num_worlds: search_worlds,
                    sims_per_world: search_sims,
                    ..BeliefSearchConfig::default()
                });
                run_neural_server_bot(&net, &device, &server, room_id, &name, &deck, search_cfg);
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
    use retaim_core::state::WaitingFor;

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

        let (lp_t, val_t, belief_t) =
            net.forward_all(obs_t.clone(), tok_t.clone(), priv_t.clone(), msk_t.clone());
        assert_eq!(lp_t.dims(), [n, ACTION_SPACE_SIZE]);
        assert_eq!(val_t.dims(), [n]);
        assert_eq!(belief_t.dims(), [n, PRIVILEGED_DIM]);

        // Verify FP16 cast + rollout-only path stays finite and preserves exact legal masking
        let net_f16 = net.cast_float_dtype(burn::tensor::FloatDType::F16);
        let (lp_f16, val_f16) = net_f16.forward_rollout(obs_t, tok_t, priv_t, msk_t);
        let lp_f16_vec: Vec<f32> = lp_f16.into_data().try_to_vec().unwrap();
        let val_f16_vec: Vec<f32> = val_f16.into_data().try_to_vec().unwrap();
        assert!(lp_f16_vec.iter().all(|v| v.is_finite()));
        assert!(val_f16_vec.iter().all(|v| v.is_finite()));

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

    #[test]
    fn belief_puct_search_finds_immediate_lethal_and_respects_legality() {
        use retaim_core::cards::{CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};
        use retaim_core::dice::DicePool;
        use retaim_core::engine::{legal_action_mask, new_game, step};
        use retaim_core::state::GameConfig;
        use retaim_core::types::DiceType;

        use crate::search_nn::{BeliefSearchConfig, belief_puct_search};

        let device = Device::default();
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let net = cfg.init(&device);

        // Set up Action phase where Diluc Elemental Skill (slot 1 -> RL idx 4) wins immediately!
        let mut st = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            42,
            GameConfig {
                always_omni: true,
                ..GameConfig::default()
            },
        );
        while !matches!(st.waiting, WaitingFor::Action { .. }) {
            match st.waiting {
                WaitingFor::InitHands { .. } => {
                    step(
                        CORE_REGISTRY,
                        &mut st,
                        retaim_core::action::Action::SwitchHands(0),
                    );
                }
                WaitingFor::InitActive { .. } => {
                    step(
                        CORE_REGISTRY,
                        &mut st,
                        retaim_core::action::Action::ChooseActive(0),
                    );
                }
                WaitingFor::Reroll { .. } => {
                    step(
                        CORE_REGISTRY,
                        &mut st,
                        retaim_core::action::Action::RerollPreset(0),
                    );
                }
                _ => break,
            }
        }
        st.players[0].dice = DicePool::empty();
        st.players[0].dice.add(DiceType::Omni, 6);
        st.players[0].hands.clear();
        // Opponent has 1 alive character at 3 HP -> Diluc skill 1 deals 3 Pyro = immediate win!
        st.players[1].characters[0].hp = 3;
        st.players[1].characters[1].hp = 0;
        st.players[1].characters[1].alive = false;
        st.players[1].characters[2].hp = 0;
        st.players[1].characters[2].alive = false;

        let chosen = belief_puct_search(
            CORE_REGISTRY,
            &st,
            &net,
            &device,
            BeliefSearchConfig {
                num_worlds: 4,
                sims_per_world: 24,
                c_puct: 1.5,
            },
            99,
        );
        let mut mask = [false; ACTION_SPACE_SIZE];
        legal_action_mask(CORE_REGISTRY, &st, &mut mask);
        assert!(
            mask[chosen],
            "Belief-PUCT must return a strictly legal action"
        );
        assert_eq!(
            chosen, 4,
            "Belief-PUCT must discover immediate winning lethal skill (RL idx 4)"
        );
    }

    #[test]
    fn rnad_ppo_weighted_pfsp_training_smoke_runs_end_to_end() {
        use crate::ppo::{PpoConfig, run_ppo_training};

        let device = Device::default();
        let stem = std::env::temp_dir().join(format!("retaim_sota_v2_rnad_{}", std::process::id()));
        let ckpt_path = stem.with_extension("mpk");
        let cfg = PpoConfig {
            num_envs: 4,
            rollout_steps: 8,
            total_updates: 2,
            minibatch_size: 16,
            ppo_epochs: 1,
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            rnad_eta: 0.05,
            rnad_sync_every: 1,
            pfsp_pool_size: 2,
            pfsp_snapshot_every: 1,
            log_every: 0,
            eval_every: 0,
            save_every: 0,
            save_path: ckpt_path.to_str().unwrap().to_string(),
            ..PpoConfig::default()
        };
        run_ppo_training(&cfg, &device);
        assert!(
            ckpt_path.exists(),
            "R-NaD training must write final checkpoint"
        );
        let meta_path = format!("{}.meta.json", stem.to_str().unwrap());
        assert!(
            std::path::Path::new(&meta_path).exists(),
            "R-NaD training must write .meta.json alongside checkpoint"
        );
        // Verify checkpoint resume path works cleanly
        let resume_cfg = PpoConfig {
            total_updates: 1,
            resume_path: Some(ckpt_path.to_str().unwrap().to_string()),
            ..cfg
        };
        run_ppo_training(&resume_cfg, &device);
        let _ = std::fs::remove_file(&ckpt_path);
        let _ = std::fs::remove_file(&meta_path);
    }

    #[test]
    fn presets_precision_deck_pool_argmax_and_range_step_equivalence() {
        use crate::ppo::{
            PpoConfig, argmax_masked, evaluate_net_with_pool, parse_precision_dtype,
            resolve_deck_pool,
        };
        use burn::tensor::FloatDType;

        // 1. All 4 hardware presets (`m4`, `m4-pro`, `l4`, `cpu`) produce exact expected configs
        for (name, exp_envs, exp_d) in [
            ("m4", 128, 128),
            ("m4-pro", 256, 192),
            ("l4", 1024, 256),
            ("cpu", 32, 64),
        ] {
            let c = PpoConfig::from_preset(name);
            assert_eq!(c.num_envs, exp_envs);
            assert_eq!(c.d_model, exp_d);
            assert!(c.num_envs >= 2 && c.num_envs.is_multiple_of(2));
            assert!(c.rollout_steps >= 16);
            assert!(c.d_model > 0 && c.d_model.is_multiple_of(c.n_heads));
        }
        #[cfg(feature = "metal")]
        assert_eq!(PpoConfig::from_preset("m4").infer_dtype, FloatDType::F16);
        #[cfg(feature = "cuda")]
        assert_eq!(PpoConfig::from_preset("l4").infer_dtype, FloatDType::BF16);
        #[cfg(not(any(feature = "metal", feature = "cuda")))]
        assert_eq!(PpoConfig::from_preset("m4").infer_dtype, FloatDType::F32);

        // 2. Precision parser
        assert_eq!(parse_precision_dtype("f16"), FloatDType::F16);
        assert_eq!(parse_precision_dtype("FP16"), FloatDType::F16);
        assert_eq!(parse_precision_dtype("bf16"), FloatDType::BF16);
        assert_eq!(parse_precision_dtype("f32"), FloatDType::F32);
        assert_eq!(parse_precision_dtype("unknown"), FloatDType::F32);

        // 3. Deck pool resolver
        assert_eq!(resolve_deck_pool(None).len(), 16);
        assert_eq!(resolve_deck_pool(Some("v7.3")).len(), 16);
        assert_eq!(resolve_deck_pool(Some("classic")).len(), 8);

        // 4. Masked argmax respects illegal mask
        let mut lp = vec![-5.0f32; ACTION_SPACE_SIZE];
        let mut mask = vec![0.0f32; ACTION_SPACE_SIZE];
        lp[3] = 10.0; // illegal
        lp[4] = -1.2; // legal best
        lp[57] = -2.5; // legal worse
        mask[4] = 1.0;
        mask[57] = 1.0;
        assert_eq!(argmax_masked(&lp, &mask), 4);

        // 5. Double-buffered `step_range_into` produces bit-exact results vs `step_batch_into`
        let mut env_full = RustBatchEnv::new(4, 2026, 0.01);
        let mut env_split = RustBatchEnv::new(4, 2026, 0.01);
        let mut full_out = StepBatchOut::new(4);
        let mut out0 = StepBatchOut::new(2);
        let mut out1 = StepBatchOut::new(2);
        env_full.reset_all_into(&mut full_out);
        env_split.reset_range_into(0..2, &mut out0);
        env_split.reset_range_into(2..4, &mut out1);
        assert_eq!(
            &full_out.actor_obs[..2 * ACTOR_OBS_DIM],
            out0.actor_obs.as_slice()
        );
        assert_eq!(
            &full_out.actor_obs[2 * ACTOR_OBS_DIM..],
            out1.actor_obs.as_slice()
        );

        let acts = vec![58usize, 59, 60, 61];
        env_full.step_batch_into(&acts, &mut full_out);
        env_split.step_range_into(0..2, &acts[0..2], &mut out0);
        env_split.step_range_into(2..4, &acts[2..4], &mut out1);
        assert_eq!(
            &full_out.actor_obs[..2 * ACTOR_OBS_DIM],
            out0.actor_obs.as_slice()
        );
        assert_eq!(
            &full_out.actor_obs[2 * ACTOR_OBS_DIM..],
            out1.actor_obs.as_slice()
        );
        assert_eq!(&full_out.rewards[0..2], out0.rewards.as_slice());
        assert_eq!(&full_out.rewards[2..4], out1.rewards.as_slice());

        // 6. Evaluator smoke test
        let device = Device::default();
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let wr = evaluate_net_with_pool(
            &net,
            &device,
            false,
            2,
            1,
            &resolve_deck_pool(Some("classic")),
        );
        assert!((0.0..=1.0).contains(&wr));
    }

    #[test]
    fn edge_cases_single_env_zero_rnad_invalid_action_and_terminal_puct() {
        use crate::ppo::{PpoConfig, run_ppo_training};
        use crate::search_nn::{BeliefSearchConfig, belief_puct_search};
        use retaim_core::cards::{CORE_REGISTRY, DECK_ELECTRO_CHARGED, DECK_PYRO_VAPE};
        use retaim_core::engine::new_game;
        use retaim_core::state::GameConfig;

        // 1. num_envs=1 (single-half h1=0), rnad_eta=0.0, pfsp_pool_size=0, minibatch_size=0 clamped
        let device = Device::default();
        let ckpt = std::env::temp_dir().join("retaim_edge_single_env.mpk");
        let cfg = PpoConfig {
            num_envs: 1,
            rollout_steps: 4,
            total_updates: 1,
            minibatch_size: 0, // must safely clamp to >= 1
            ppo_epochs: 1,
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            rnad_eta: 0.0,
            pfsp_pool_size: 0,
            mix_random: 1.5, // must safely clamp to 1.0
            log_every: 0,
            eval_every: 0,
            save_every: 0,
            save_path: ckpt.to_str().unwrap().to_string(),
            ..PpoConfig::default()
        };
        run_ppo_training(&cfg, &device);
        let _ = std::fs::remove_file(&ckpt);
        let _ = std::fs::remove_file(format!("{}.meta.json", ckpt.to_str().unwrap()));

        // 2. Invalid out-of-range action index (999) in RustBatchEnv safely falls back to legal action
        let mut env = RustBatchEnv::new(1, 11, 0.0);
        let mut out = StepBatchOut::new(1);
        env.reset_all_into(&mut out);
        env.step_batch_into(&[999], &mut out);
        assert!(out.actor_obs.iter().all(|v| v.is_finite()));

        // 3. Belief-PUCT on terminal state safely returns 57 (DeclareEnd) without panicking
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let mut term = new_game(
            CORE_REGISTRY,
            &DECK_PYRO_VAPE,
            &DECK_ELECTRO_CHARGED,
            1,
            GameConfig::default(),
        );
        term.waiting = WaitingFor::GameOver;
        term.winner = 0;
        let act = belief_puct_search(
            CORE_REGISTRY,
            &term,
            &net,
            &device,
            BeliefSearchConfig {
                num_worlds: 2,
                sims_per_world: 2,
                c_puct: 1.5,
            },
            1,
        );
        assert_eq!(act, 57);
    }
}
