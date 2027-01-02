// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust Burn 0.22 + CubeCL Inference, Search, Arena Evaluator & Live Server Bot.
// Training lives exclusively in `train/` (PyTorch CUDA trainer).
//
// Backends selected via Cargo feature:
//   - default (`flex`):   Burn Flex pure-Rust SIMD CPU backend
//   - `--features metal`: Apple Silicon (M4 Mac) native Metal GPU + CubeCL Fusion
//   - `--features amx`:   Apple Silicon AMX/SME matrix coprocessor (low-latency bot/search)
//   - `--features cuda`:  GCP NVIDIA Blackwell / L4 / A100 / H100 CUDA + CubeCL Fusion
//   - `--features wgpu`:  Cross-platform WebGPU / Vulkan / Metal

mod arena;
mod bot_service;
mod checkpoint;
mod cli_util;
mod diag_v12;
mod inference;
mod koth;
mod koth_core;
mod live_match;
#[cfg(feature = "burn-infer")]
mod model;
#[cfg(feature = "burn-infer")]
mod model_v7;
#[cfg(feature = "burn-infer")]
mod model_v9;
mod replay;
mod safetensors_io;
#[cfg(feature = "burn-infer")]
mod search_nn;
mod stdio_bot;

use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(feature = "burn-infer")]
use burn::prelude::*;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::DeckPool;
use retaim_core::encoder::MY_DECK_SLOTS;
use retaim_core::search::search_best_action;
use retaim_core::share_code::decode_share_code;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::GameConfigV2;
use retaim_proto::bridge::choose_heuristic_response;
use retaim_proto::client::{
    CreateRoomOptions, DeckPayload, DeleteRoomOutcome, RoomCleanupHandle, ServerBotClient,
};
use retaim_search::search_nn::{
    BeliefSearchConfig, belief_puct_search_detailed_masked_with_evidence_eval,
};

#[cfg(feature = "burn-infer")]
use crate::arena::run_arena;
use crate::arena::{ArenaConfig, ArenaSideConfig, run_arena_with_eval, run_arena_with_eval_mt};
use crate::checkpoint::{
    PresetConfig, evaluate_generalization_suite_eval, evaluate_net_with_pool_eval,
    resolve_deck_pool,
};
#[cfg(feature = "burn-infer")]
use crate::checkpoint::{
    ResolvedModelConfig, SavedArchCfg, evaluate_generalization_suite, evaluate_net_with_pool,
    load_meta_net_cfg, load_model_for_inference,
};
#[cfg(all(test, feature = "burn-infer"))]
use crate::inference::warmup_net;
#[cfg(feature = "burn-infer")]
use crate::inference::{DirectEvaluator, TwoTierDirectEvaluator};
use crate::inference::{InferenceServer, SearchEvaluator, warmup_native_metal};
#[cfg(feature = "burn-infer")]
use crate::model::RetaimNetConfig;
#[cfg(feature = "burn-infer")]
use crate::model_v7::{ARCH_V7_NAME, BurnSearchModel, LoadedModel, RetaimNetV7Config};
#[cfg(feature = "burn-infer")]
use crate::model_v9::{ARCH_V9_NAME, RetaimNetV9Config};
use crate::safetensors_io::{
    read_safetensors_header, read_safetensors_tensor_f32, read_safetensors_tensor_i32,
    safetensors_metadata,
};
#[cfg(feature = "burn-infer")]
use crate::search_nn::belief_puct_search_detailed;
use retaim_infer_metal::MetalBatchEvaluator;
use retaim_search::generated_cli;

pub(crate) use crate::cli_util::{
    arg_val, has_help_flag, parse_arg, parse_search_cfg_with_defaults, print_top_usage,
    validate_cli_flags,
};
pub(crate) use crate::live_match::{
    LiveMatchOutcome, LiveRoomConfig, MatchOutcome, build_live_pb_response_with_pv_sub_and_lethal,
    civil_from_days, extract_same_round_pv_followup, run_live_client_match, run_live_room_once,
    save_official_game_log, utc_timestamp_compact,
};

fn parse_arena_side_cfg(
    args: &[String],
    suffix: &str,
    c_puct: f32,
    deadline_ms: Option<u64>,
    raw_tactical_flag: &str,
) -> ArenaSideConfig {
    let mut cfg = BeliefSearchConfig {
        num_worlds: 16,
        sims_per_world: 0,
        max_considered_actions: 16,
        c_puct,
        deadline_ms,
        ..BeliefSearchConfig::default()
    };
    let (value_flags, bool_flags) = match suffix {
        "-a" => (
            generated_cli::SEARCH_VALUE_FLAGS_A,
            generated_cli::SEARCH_BOOL_FLAGS_A,
        ),
        "-b" => (
            generated_cli::SEARCH_VALUE_FLAGS_B,
            generated_cli::SEARCH_BOOL_FLAGS_B,
        ),
        _ => panic!("unexpected arena side suffix `{suffix}`"),
    };
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if value_flags.contains(&flag) {
            let val = args.get(i + 1).map(String::as_str);
            generated_cli::apply_search_flag(&mut cfg, flag, suffix, val)
                .unwrap_or_else(|e| panic!("retaim-ai arena: {e}"));
            i += 2;
            continue;
        }
        if bool_flags.contains(&flag) {
            generated_cli::apply_search_flag(&mut cfg, flag, suffix, None)
                .unwrap_or_else(|e| panic!("retaim-ai arena: {e}"));
        }
        i += 1;
    }
    ArenaSideConfig {
        num_worlds: cfg.num_worlds,
        sims_per_world: cfg.sims_per_world,
        max_considered_actions: cfg.max_considered_actions,
        c_puct: cfg.c_puct,
        deadline_ms: cfg.deadline_ms,
        use_opp_oracle_leaf: cfg.use_opp_oracle_leaf,
        ood_tail_threshold: cfg.ood_tail_threshold,
        root_min_keep: cfg.root_min_keep.max(2),
        opp_burst_tilt: cfg.opp_burst_tilt,
        opp_tech_floor: cfg.opp_tech_floor,
        adaptive_budget: cfg.adaptive_budget,
        belief_hand_order: cfg.belief_hand_order,
        weight_opp_templates: cfg.weight_opp_templates,
        raw_tactical: args.iter().any(|a| a == raw_tactical_flag),
        meucci_ep: cfg.meucci_ep,
        rpo_mcts: cfg.rpo_mcts,
        dro_beta: cfg.dro_beta,
        mg_round_cutoff: cfg.mg_round_cutoff,
        na_st_mpc_rho: cfg.na_st_mpc_rho,
        quantal_eps_pool: cfg.quantal_eps_pool,
        mps_prior_weight: cfg.mps_prior_weight,
        mps_prior_path: cfg.mps_prior_path,
        public_obs_merge: cfg.public_obs_merge,
        stratified_roll_crn: cfg.stratified_roll_crn,
        use_sym_oracle_leaf: cfg.use_sym_oracle_leaf,
        legacy_search: args
            .iter()
            .any(|a| a == &format!("--legacy-search{suffix}")),
    }
}

#[cfg(feature = "burn-infer")]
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
        let (chars, cards) = decode_share_code(&REGISTRY_V2, code)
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

/// Returns `true` when it is safe to exit immediately (no active room or room was deleted/404),
/// and `false` when the room is already playing/finished (`409`) or cleanup failed transiently.
fn try_reclaim_empty_room(
    active_room: &Arc<Mutex<Option<RoomCleanupHandle>>>,
    reason: &str,
) -> bool {
    let handle = active_room.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(h) = handle else {
        return true;
    };
    let rid = h.room_id();
    let safe_to_exit = match h.delete_if_waiting() {
        Ok(DeleteRoomOutcome::Deleted) => {
            println!("[RetaimAI] {reason}; deleted empty waiting room {rid}.");
            true
        }
        Ok(DeleteRoomOutcome::NotFound) => {
            println!("[RetaimAI] {reason}; room {rid} already closed.");
            true
        }
        Ok(DeleteRoomOutcome::NotWaiting) => {
            println!(
                "[RetaimAI] {reason}; room {rid} already playing or finished; letting match conclude."
            );
            false
        }
        Err(e) => {
            println!("[RetaimAI] {reason}; failed to delete room {rid}: {e}");
            false
        }
    };
    let _ = std::io::stdout().flush();
    safe_to_exit
}

fn install_room_cleanup_handler(
    active_room: Arc<Mutex<Option<RoomCleanupHandle>>>,
    in_match: Arc<AtomicBool>,
    shutdown_requested: Arc<AtomicBool>,
) {
    let _ = ctrlc::set_handler(move || {
        if shutdown_requested.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
        if !in_match.load(Ordering::SeqCst) {
            let safe_to_exit = try_reclaim_empty_room(&active_room, "Shutdown signal received");
            if safe_to_exit && !in_match.load(Ordering::SeqCst) {
                std::process::exit(0);
            }
            println!(
                "[RetaimAI] Match already starting/active; will exit after match ends (signal again to force exit)."
            );
            let _ = std::io::stdout().flush();
        } else {
            println!(
                "[RetaimAI] Shutdown signal received during active match; will exit after match ends (signal again to force exit)."
            );
            let _ = std::io::stdout().flush();
        }
    });
}

#[cfg(all(test, feature = "burn-infer"))]
fn warmup_inference_net<M: BurnSearchModel>(net: &M, device: &Device) {
    warmup_net(net, device);
}

#[cfg(feature = "burn-infer")]
#[allow(clippy::too_many_arguments)]
fn run_neural_server_bot<M: BurnSearchModel>(
    net: &M,
    device: &Device,
    server_url: &str,
    room_id: Option<i64>,
    name: &str,
    deck: &DeckPayload,
    search_cfg: Option<BeliefSearchConfig>,
    checkpoint: Option<&str>,
    is_private: bool,
    loop_rooms: bool,
    duration_mins: Option<u64>,
    log_dir: Option<&Path>,
) {
    inference::warmup_net_opts(
        net,
        device,
        search_cfg
            .as_ref()
            .is_some_and(|c| c.use_opp_oracle_leaf || c.use_sym_oracle_leaf),
    );
    let eval = DirectEvaluator(net, device);
    run_neural_server_bot_with_eval(
        &eval,
        server_url,
        room_id,
        name,
        deck,
        search_cfg,
        checkpoint,
        is_private,
        loop_rooms,
        duration_mins,
        log_dir,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_neural_server_bot_with_eval<E: SearchEvaluator>(
    eval: &E,
    server_url: &str,
    room_id: Option<i64>,
    name: &str,
    deck: &DeckPayload,
    search_cfg: Option<BeliefSearchConfig>,
    checkpoint: Option<&str>,
    is_private: bool,
    loop_rooms: bool,
    duration_mins: Option<u64>,
    log_dir: Option<&Path>,
) {
    let in_match = Arc::new(AtomicBool::new(false));
    let shutdown_requested = Arc::new(AtomicBool::new(false));
    let active_room: Arc<Mutex<Option<RoomCleanupHandle>>> = Arc::new(Mutex::new(None));
    if room_id.is_none() {
        install_room_cleanup_handler(
            Arc::clone(&active_room),
            Arc::clone(&in_match),
            Arc::clone(&shutdown_requested),
        );
    }
    let stop_at = duration_mins.filter(|&m| m > 0).map(|mins| {
        let secs = mins * 60;
        let deadline = Instant::now() + Duration::from_secs(secs);
        let in_match_bg = Arc::clone(&in_match);
        let active_room_bg = Arc::clone(&active_room);
        let shutdown_bg = Arc::clone(&shutdown_requested);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(secs));
            shutdown_bg.store(true, Ordering::SeqCst);
            while in_match_bg.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(5));
            }
            let safe_to_exit = try_reclaim_empty_room(
                &active_room_bg,
                &format!("Reached {mins}m duration while idle"),
            );
            if safe_to_exit && !in_match_bg.load(Ordering::SeqCst) {
                println!("[RetaimAI] Reached {mins}m duration while idle; exiting cleanly.");
                let _ = std::io::stdout().flush();
                std::thread::sleep(Duration::from_millis(200));
                std::process::exit(0);
            }
            println!(
                "[RetaimAI] Reached {mins}m duration while match starting/active; will exit after match ends."
            );
            let _ = std::io::stdout().flush();
        });
        deadline
    });

    let mut match_no = 0usize;
    loop {
        if shutdown_requested.load(Ordering::SeqCst) {
            println!("[RetaimAI] Shutdown requested; stopping.");
            let _ = std::io::stdout().flush();
            break;
        }
        if stop_at.is_some_and(|t| Instant::now() >= t) {
            println!("[RetaimAI] Reached configured duration; stopping.");
            let _ = std::io::stdout().flush();
            break;
        }
        match_no += 1;
        let room_cfg = LiveRoomConfig {
            server_url,
            room_id,
            name,
            deck,
            search_cfg: search_cfg.clone(),
            checkpoint,
            checkpoint_arch: None,
            checkpoint_update: None,
            deck_source: None,
            tag: None,
            is_private,
            log_dir,
            match_no,
            log_prefix: None,
        };
        let res = run_live_room_once(
            eval,
            &room_cfg,
            &in_match,
            &shutdown_requested,
            |handle, _rid| {
                let displaced = active_room
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .replace(handle);
                if let Some(old_handle) = displaced {
                    let _ = old_handle.delete_if_waiting();
                }
            },
            || {
                let _ = active_room.lock().unwrap_or_else(|e| e.into_inner()).take();
            },
        );

        if !res.exit_ok {
            let e = res.error.unwrap_or_else(|| "unknown error".to_string());
            if res.room_id.is_none() {
                if loop_rooms && room_id.is_none() {
                    println!("[RetaimAI] create_room failed ({e}); retrying in 5s...");
                    let _ = std::io::stdout().flush();
                    std::thread::sleep(Duration::from_secs(5));
                    continue;
                }
                eprintln!("[RetaimAI] failed to create/join room: {e}");
                std::process::exit(1);
            }
            if room_id.is_none() && (loop_rooms || !res.was_in_match) {
                if shutdown_requested.load(Ordering::SeqCst)
                    || stop_at.is_some_and(|t| Instant::now() >= t)
                {
                    println!("[RetaimAI] Stopping after room disconnect ({e}).");
                    let _ = std::io::stdout().flush();
                    break;
                }
                println!("[RetaimAI] Room closed/reclaimed ({e}); recreating room in 3s...");
                let _ = std::io::stdout().flush();
                std::thread::sleep(Duration::from_secs(3));
                continue;
            }
            eprintln!("[RetaimAI] match error: {e}");
            std::process::exit(1);
        }

        if !loop_rooms || room_id.is_some() || shutdown_requested.load(Ordering::SeqCst) {
            break;
        }
        if stop_at.is_some_and(|t| Instant::now() >= t) {
            println!("[RetaimAI] Reached configured duration; stopping.");
            let _ = std::io::stdout().flush();
            break;
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

#[cfg(feature = "burn-infer")]
fn evaluate_belief_puct_vs_search(
    net: &LoadedModel,
    device: &Device,
    scfg: BeliefSearchConfig,
    num_games: usize,
    opp_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    let v6 = match net {
        LoadedModel::V6(v6) => v6.as_ref(),
        LoadedModel::V7(v7) => {
            return evaluate_belief_puct_vs_search_eval(
                &DirectEvaluator(v7.as_ref(), device),
                scfg,
                num_games,
                opp_depth,
                deck_pool,
            );
        }
        LoadedModel::V9(v9) => {
            return evaluate_belief_puct_vs_search_eval(
                &DirectEvaluator(v9.as_ref(), device),
                scfg,
                num_games,
                opp_depth,
                deck_pool,
            );
        }
    };
    let mut wins = 0usize;
    let mut mask = [false; ACTION_SPACE_SIZE];
    for g in 0..num_games {
        let pair_id = g / 2;
        let d0 = &deck_pool.decks[pair_id % deck_pool.len()];
        let d1 = &deck_pool.decks[(pair_id + 1) % deck_pool.len()];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (pair_id as u32).wrapping_mul(131).wrapping_add(7),
        )
        .expect("deck pool valid");
        let model_seat = (g % 2) as u8;
        let mut step_i = 0u32;
        while !game.state.is_terminal() && step_i < 1200 {
            let actor = game.state.current_actor().unwrap_or(0);
            let (act, sub_target) = if actor == model_seat {
                let dec = belief_puct_search_detailed(
                    &REGISTRY_V2,
                    &game,
                    v6,
                    device,
                    scfg.clone(),
                    (g as u32)
                        .wrapping_mul(1009)
                        .wrapping_add(step_i)
                        .wrapping_add(1),
                    None,
                );
                let bits = game.legal_action_bits(&REGISTRY_V2);
                retaim_core::encoder::expand_bits_to_bool(bits, &mut mask);
                let (safe_idx, safe_sub) =
                    if dec.action_idx < ACTION_SPACE_SIZE && mask[dec.action_idx] {
                        (dec.action_idx, dec.sub_target)
                    } else {
                        (mask.iter().position(|&m| m).unwrap_or(IDX_DECLARE_END), 0)
                    };
                (
                    Action::from_index(safe_idx, game.state.waiting.is_choose_active())
                        .unwrap_or(Action::DeclareEnd),
                    safe_sub,
                )
            } else {
                (search_best_action(&REGISTRY_V2, &game, opp_depth).0, 0)
            };
            game.step_rl_sub(&REGISTRY_V2, act, sub_target);
            step_i += 1;
        }
        if game.state.winner == model_seat {
            wins += 1;
        }
    }
    (wins as f32) / (num_games.max(1) as f32)
}

fn evaluate_belief_puct_vs_search_eval<E: SearchEvaluator>(
    eval: &E,
    scfg: BeliefSearchConfig,
    num_games: usize,
    opp_depth: u8,
    deck_pool: &DeckPool,
) -> f32 {
    let mut wins = 0usize;
    let mut mask = [false; ACTION_SPACE_SIZE];
    for g in 0..num_games {
        let pair_id = g / 2;
        let d0 = &deck_pool.decks[pair_id % deck_pool.len()];
        let d1 = &deck_pool.decks[(pair_id + 1) % deck_pool.len()];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            d0.characters,
            &d0.cards,
            d1.characters,
            &d1.cards,
            GameConfigV2::default(),
            (pair_id as u32).wrapping_mul(131).wrapping_add(7),
        )
        .expect("deck pool valid");
        let model_seat = (g % 2) as u8;
        let mut step_i = 0u32;
        while !game.state.is_terminal() && step_i < 1200 {
            let actor = game.state.current_actor().unwrap_or(0);
            let (act, sub_target) = if actor == model_seat {
                let deadline = scfg
                    .deadline_ms
                    .map(|ms| Instant::now() + Duration::from_millis(ms));
                let dec = belief_puct_search_detailed_masked_with_evidence_eval(
                    &REGISTRY_V2,
                    &game,
                    eval,
                    scfg.clone(),
                    (g as u32)
                        .wrapping_mul(1009)
                        .wrapping_add(step_i)
                        .wrapping_add(1),
                    deadline,
                    None,
                    None,
                );
                let idx = dec.action_idx;
                let bits = game.legal_action_bits(&REGISTRY_V2);
                retaim_core::encoder::expand_bits_to_bool(bits, &mut mask);
                let (safe_idx, safe_sub) = if idx < ACTION_SPACE_SIZE && mask[idx] {
                    (idx, dec.sub_target)
                } else {
                    (mask.iter().position(|&m| m).unwrap_or(IDX_DECLARE_END), 0)
                };
                (
                    Action::from_index(safe_idx, game.state.waiting.is_choose_active())
                        .unwrap_or(Action::DeclareEnd),
                    safe_sub,
                )
            } else {
                (search_best_action(&REGISTRY_V2, &game, opp_depth).0, 0)
            };
            game.step_rl_sub(&REGISTRY_V2, act, sub_target);
            step_i += 1;
        }
        if game.state.winner == model_seat {
            wins += 1;
        }
    }
    (wins as f32) / (num_games.max(1) as f32)
}

#[cfg(feature = "burn-infer")]
pub(crate) fn init_optimal_device() -> Device {
    #[cfg(feature = "metal")]
    {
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

fn check_tensor_close(name: &str, got: &[f32], expected: &[f32], tol: f32) -> f32 {
    assert_eq!(
        got.len(),
        expected.len(),
        "parity len mismatch for `{name}`: got {} vs expected {}",
        got.len(),
        expected.len()
    );
    let mut max_diff = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "non-finite in `{name}[{i}]`: got={g} exp={e}"
        );
        let d = (g - e).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    assert!(
        max_diff < tol,
        "parity FAIL on `{name}`: max_abs_diff={max_diff:.3e} >= tol={tol:.3e} at idx={worst_i} (got={} exp={})",
        got[worst_i],
        expected[worst_i]
    );
    max_diff
}

fn run_verify_parity(
    ckpt_path: &str,
    golden_path: &str,
    tol: f32,
    precision: Option<&str>,
    native_metal: bool,
) {
    #[cfg(feature = "burn-infer")]
    use burn::tensor::FloatDType;
    use retaim_core::encoder::{ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS};

    let ckpt_p = Path::new(ckpt_path);
    let golden_p = Path::new(golden_path);
    if native_metal {
        if let Some(p) = precision
            && !p.eq_ignore_ascii_case("f16")
        {
            panic!(
                "verify-parity --native-metal only supports fp16 (`--precision f16`), got `{p}`"
            );
        }
        let eval = MetalBatchEvaluator::from_file(ckpt_p)
            .unwrap_or_else(|e| panic!("failed to load native Metal checkpoint {ckpt_path}: {e}"));
        let mmeta = eval.metadata();
        let g_hdr = read_safetensors_header(golden_p).expect("read golden safetensors header");
        let (obs_shape, obs_v) =
            read_safetensors_tensor_f32(golden_p, &g_hdr, "actor_obs").unwrap();
        let bsz = obs_shape[0];
        assert_eq!(obs_shape, vec![bsz, ACTOR_OBS_DIM]);
        let (tok_shape, tok_v) =
            read_safetensors_tensor_i32(golden_p, &g_hdr, "token_ids").unwrap();
        assert_eq!(tok_shape, vec![bsz, NUM_ENTITY_TOKENS]);
        let (eq_shape, eq_v) =
            read_safetensors_tensor_i32(golden_p, &g_hdr, "char_equip_ids").unwrap();
        assert_eq!(eq_shape, vec![bsz, CHAR_EQUIP_SLOTS]);
        let (msk_shape, msk_v) =
            read_safetensors_tensor_f32(golden_p, &g_hdr, "action_mask").unwrap();
        assert_eq!(msk_shape, vec![bsz, ACTION_SPACE_SIZE]);
        let (_, ref_lp) = read_safetensors_tensor_f32(golden_p, &g_hdr, "log_probs").unwrap();
        let (_, ref_val) = read_safetensors_tensor_f32(golden_p, &g_hdr, "value").unwrap();
        let (_, ref_bel) = read_safetensors_tensor_f32(golden_p, &g_hdr, "belief").unwrap();
        let md_v_opt = g_hdr.json.get("my_deck_ids").map(|_| {
            let (md_shape, md_v) =
                read_safetensors_tensor_i32(golden_p, &g_hdr, "my_deck_ids").unwrap();
            assert_eq!(md_shape, vec![bsz, MY_DECK_SLOTS]);
            md_v
        });

        let metal_priv_dim = eval.metadata().privileged_dim();
        let max_chunk = retaim_infer_metal::MAX_METAL_BATCH;
        let mut got_lp = Vec::with_capacity(bsz * ACTION_SPACE_SIZE);
        let mut got_val = Vec::with_capacity(bsz);
        let mut got_bel = Vec::with_capacity(bsz * metal_priv_dim);
        let t0 = Instant::now();
        for start in (0..bsz).step_by(max_chunk) {
            let end = (start + max_chunk).min(bsz);
            let cb = end - start;
            let md_slice = md_v_opt
                .as_deref()
                .map(|v| &v[start * MY_DECK_SLOTS..end * MY_DECK_SLOTS]);
            let res = eval
                .forward_search_with_belief_batch(
                    &obs_v[start * ACTOR_OBS_DIM..end * ACTOR_OBS_DIM],
                    &tok_v[start * NUM_ENTITY_TOKENS..end * NUM_ENTITY_TOKENS],
                    &eq_v[start * CHAR_EQUIP_SLOTS..end * CHAR_EQUIP_SLOTS],
                    md_slice,
                    &msk_v[start * ACTION_SPACE_SIZE..end * ACTION_SPACE_SIZE],
                    cb,
                )
                .unwrap_or_else(|e| panic!("native Metal belief batch failed: {e}"));
            got_lp.extend_from_slice(&res.log_probs);
            got_val.extend_from_slice(&res.p_win);
            if let Some(bel) = res.belief.as_deref() {
                got_bel.extend_from_slice(bel);
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut max_lp_diff = 0.0f32;
        let mut worst_lp = (0usize, 0usize);
        let mut argmax_hits = 0usize;
        for b in 0..bsz {
            let mut got_best = (0usize, f32::NEG_INFINITY);
            let mut ref_best = (0usize, f32::NEG_INFINITY);
            for a in 0..ACTION_SPACE_SIZE {
                let idx = b * ACTION_SPACE_SIZE + a;
                let is_legal = msk_v[idx] > 0.5;
                if is_legal {
                    assert!(
                        got_lp[idx].is_finite(),
                        "non-finite native-metal log_prob on legal action ({b}, {a}): {}",
                        got_lp[idx]
                    );
                    let d = (got_lp[idx] - ref_lp[idx]).abs();
                    if d > max_lp_diff {
                        max_lp_diff = d;
                        worst_lp = (b, a);
                    }
                    if got_lp[idx] > got_best.1 {
                        got_best = (a, got_lp[idx]);
                    }
                    if ref_lp[idx] > ref_best.1 {
                        ref_best = (a, ref_lp[idx]);
                    }
                } else {
                    assert!(
                        got_lp[idx] < -1e6,
                        "illegal action ({b}, {a}) not masked on native-metal: {}",
                        got_lp[idx]
                    );
                }
            }
            if got_best.0 == ref_best.0 {
                argmax_hits += 1;
            } else {
                let gap = (ref_lp[b * ACTION_SPACE_SIZE + ref_best.0]
                    - ref_lp[b * ACTION_SPACE_SIZE + got_best.0])
                    .abs();
                assert!(
                    gap < tol,
                    "native-metal argmax mismatch on sample {b}: got={} ({}) vs ref={} ({}), ref_gap={gap:.3e} >= tol={tol:.3e}",
                    got_best.0,
                    got_best.1,
                    ref_best.0,
                    ref_best.1
                );
            }
        }
        assert!(
            max_lp_diff < tol,
            "native-metal parity FAIL on `log_probs`: max_abs_diff={max_lp_diff:.3e} >= tol={tol:.3e} at {worst_lp:?}"
        );
        let max_val_diff = check_tensor_close("value", &got_val, &ref_val, tol);
        let max_bel_diff = check_tensor_close("belief", &got_bel, &ref_bel, tol);

        let mut extra_msg = String::new();
        if g_hdr.json.get("critic_priv").is_some()
            && (g_hdr.json.get("p_win_val_oracle").is_some()
                || g_hdr.json.get("oracle_win_val").is_some())
        {
            let (priv_shape, priv_v) =
                read_safetensors_tensor_f32(golden_p, &g_hdr, "critic_priv").unwrap();
            assert_eq!(priv_shape, vec![bsz, metal_priv_dim]);
            let mut got_pwin_o = Vec::with_capacity(bsz);
            let mut got_owin_o = Vec::with_capacity(bsz);
            for start in (0..bsz).step_by(max_chunk) {
                let end = (start + max_chunk).min(bsz);
                let cb = end - start;
                let md_slice = md_v_opt
                    .as_deref()
                    .map(|v| &v[start * MY_DECK_SLOTS..end * MY_DECK_SLOTS]);
                let res = eval
                    .forward_search_with_oracle_batch(
                        &obs_v[start * ACTOR_OBS_DIM..end * ACTOR_OBS_DIM],
                        &tok_v[start * NUM_ENTITY_TOKENS..end * NUM_ENTITY_TOKENS],
                        &eq_v[start * CHAR_EQUIP_SLOTS..end * CHAR_EQUIP_SLOTS],
                        md_slice,
                        &priv_v[start * metal_priv_dim..end * metal_priv_dim],
                        &msk_v[start * ACTION_SPACE_SIZE..end * ACTION_SPACE_SIZE],
                        cb,
                    )
                    .unwrap_or_else(|e| panic!("native Metal oracle batch failed: {e}"));
                got_pwin_o.extend_from_slice(&res.p_win);
                if let Some(ow) = res.oracle_win.as_deref() {
                    got_owin_o.extend_from_slice(ow);
                }
            }
            if g_hdr.json.get("p_win_val_oracle").is_some() {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "p_win_val_oracle").unwrap();
                let d = check_tensor_close("p_win_val_oracle", &got_pwin_o, &r, tol);
                extra_msg.push_str(&format!(" pwin_val={d:.2e}"));
            }
            if g_hdr.json.get("oracle_win_val").is_some() {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "oracle_win_val").unwrap();
                let d = check_tensor_close("oracle_win_val", &got_owin_o, &r, tol);
                extra_msg.push_str(&format!(" owin_val={d:.2e}"));
            }
        }
        println!(
            "[verify-parity] PASS backend=native-metal(fp16) device={} arch={} ckpt={ckpt_path} d={} h={} L={} B={bsz} tol={tol:.1e} ms={elapsed_ms:.2} | max_abs_diff: log_probs={max_lp_diff:.2e} value={max_val_diff:.2e} belief={max_bel_diff:.2e}{extra_msg} | argmax={argmax_hits}/{bsz}",
            eval.device_name(),
            mmeta.arch,
            mmeta.d_model,
            mmeta.heads,
            mmeta.layers,
        );
        return;
    }

    #[cfg(not(feature = "burn-infer"))]
    {
        let _ = (
            ckpt_p,
            golden_p,
            tol,
            precision,
            read_safetensors_header,
            safetensors_metadata,
        );
        eprintln!(
            "[verify-parity] Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu."
        );
        std::process::exit(1);
    }

    #[cfg(feature = "burn-infer")]
    {
        let cpu_device = init_optimal_device();
        let target_dtype = match precision {
            Some(spec) => checkpoint::parse_precision_dtype(spec).unwrap_or_else(|e| panic!("{e}")),
            None => FloatDType::F32,
        };
        let ckpt_hdr = read_safetensors_header(ckpt_p).expect("read checkpoint safetensors header");
        let meta = safetensors_metadata(&ckpt_hdr);
        let is_v9 = meta.get("arch").is_some_and(|a| a == ARCH_V9_NAME);
        let is_v7 = meta.get("arch").is_some_and(|a| a == ARCH_V7_NAME);

        let (
            net,
            arch_tag,
            d_model,
            n_heads,
            n_layers,
            use_relu_sq,
            ffn_mult,
            actor_h3_blocks,
            critic_h3_blocks,
        ) = if is_v9 {
            let cfg_v9 =
                RetaimNetV9Config::from_safetensors_meta(&meta, ckpt_path).unwrap_or_else(|e| {
                    panic!("failed to parse v9 safetensors metadata {ckpt_path}: {e}")
                });
            let net_v9 = cfg_v9
                .init(&cpu_device)
                .load_safetensors(ckpt_path, target_dtype)
                .unwrap_or_else(|e| panic!("failed to load v9 safetensors {ckpt_path}: {e}"));
            (
                LoadedModel::v9(net_v9),
                ARCH_V9_NAME,
                cfg_v9.d_model,
                cfg_v9.n_heads,
                cfg_v9.n_layers,
                cfg_v9.use_relu_sq,
                cfg_v9.ffn_mult,
                cfg_v9.actor_h3_blocks,
                cfg_v9.critic_h3_blocks,
            )
        } else if is_v7 {
            let cfg_v7 =
                RetaimNetV7Config::from_safetensors_meta(&meta, ckpt_path).unwrap_or_else(|e| {
                    panic!("failed to parse v7 safetensors metadata {ckpt_path}: {e}")
                });
            let net_v7 = cfg_v7
                .init(&cpu_device)
                .load_safetensors(ckpt_path, target_dtype)
                .unwrap_or_else(|e| panic!("failed to load v7 safetensors {ckpt_path}: {e}"));
            (
                LoadedModel::v7(net_v7),
                ARCH_V7_NAME,
                cfg_v7.d_model,
                cfg_v7.n_heads,
                cfg_v7.n_layers,
                cfg_v7.use_relu_sq,
                cfg_v7.ffn_mult,
                cfg_v7.actor_h3_blocks,
                cfg_v7.critic_h3_blocks,
            )
        } else {
            let d_model: usize = meta
                .get("d_model")
                .expect("checkpoint metadata missing d_model")
                .parse()
                .expect("invalid d_model");
            let n_heads: usize = meta
                .get("n_heads")
                .expect("checkpoint metadata missing n_heads")
                .parse()
                .expect("invalid n_heads");
            let n_layers: usize = meta
                .get("n_layers")
                .expect("checkpoint metadata missing n_layers")
                .parse()
                .expect("invalid n_layers");
            let use_relu_sq = meta
                .get("use_relu_sq")
                .is_some_and(|s| matches!(s.as_str(), "true" | "1" | "True"));
            let ffn_mult: usize = meta
                .get("ffn_mult")
                .expect("checkpoint metadata missing ffn_mult")
                .parse()
                .expect("invalid ffn_mult");
            let actor_h3_blocks: usize = meta
                .get("actor_h3_blocks")
                .expect("checkpoint metadata missing actor_h3_blocks")
                .parse()
                .expect("invalid actor_h3_blocks");
            let critic_h3_blocks: usize = meta
                .get("critic_h3_blocks")
                .expect("checkpoint metadata missing critic_h3_blocks")
                .parse()
                .expect("invalid critic_h3_blocks");

            let net_cfg = RetaimNetConfig::new()
                .with_d_model(d_model)
                .with_n_heads(n_heads)
                .with_n_layers(n_layers)
                .with_use_relu_sq(use_relu_sq)
                .with_ffn_mult(ffn_mult)
                .with_actor_h3_blocks(actor_h3_blocks)
                .with_critic_h3_blocks(critic_h3_blocks);
            let net_v6 = net_cfg
                .init(&cpu_device)
                .load_safetensors(ckpt_path, target_dtype)
                .unwrap_or_else(|e| panic!("failed to load safetensors {ckpt_path}: {e}"));
            (
                LoadedModel::v6(net_v6),
                retaim_env::ARCH_NAME,
                d_model,
                n_heads,
                n_layers,
                use_relu_sq,
                ffn_mult,
                actor_h3_blocks,
                critic_h3_blocks,
            )
        };

        let g_hdr = read_safetensors_header(golden_p).expect("read golden safetensors header");
        let (obs_shape, obs_v) =
            read_safetensors_tensor_f32(golden_p, &g_hdr, "actor_obs").unwrap();
        let bsz = obs_shape[0];
        assert_eq!(obs_shape, vec![bsz, ACTOR_OBS_DIM]);
        let (tok_shape, tok_v) =
            read_safetensors_tensor_i32(golden_p, &g_hdr, "token_ids").unwrap();
        assert_eq!(tok_shape, vec![bsz, NUM_ENTITY_TOKENS]);
        let (eq_shape, eq_v) =
            read_safetensors_tensor_i32(golden_p, &g_hdr, "char_equip_ids").unwrap();
        assert_eq!(eq_shape, vec![bsz, CHAR_EQUIP_SLOTS]);
        let (msk_shape, msk_v) =
            read_safetensors_tensor_f32(golden_p, &g_hdr, "action_mask").unwrap();
        assert_eq!(msk_shape, vec![bsz, ACTION_SPACE_SIZE]);
        let (_, ref_lp) = read_safetensors_tensor_f32(golden_p, &g_hdr, "log_probs").unwrap();
        let (_, ref_val) = read_safetensors_tensor_f32(golden_p, &g_hdr, "value").unwrap();
        let (_, ref_bel) = read_safetensors_tensor_f32(golden_p, &g_hdr, "belief").unwrap();

        let obs_t =
            Tensor::<1>::from_data(obs_v.as_slice(), &cpu_device).reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(tok_v.as_slice(), &cpu_device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_t = Tensor::<1, Int>::from_data(eq_v.as_slice(), &cpu_device)
            .reshape([bsz, CHAR_EQUIP_SLOTS]);
        let msk_t =
            Tensor::<1>::from_data(msk_v.as_slice(), &cpu_device).reshape([bsz, ACTION_SPACE_SIZE]);

        let md_t: Option<Tensor<2, Int>> = g_hdr.json.get("my_deck_ids").map(|_| {
            let (md_shape, md_v) =
                read_safetensors_tensor_i32(golden_p, &g_hdr, "my_deck_ids").unwrap();
            assert_eq!(md_shape, vec![bsz, MY_DECK_SLOTS]);
            Tensor::<1, Int>::from_data(md_v.as_slice(), &cpu_device).reshape([bsz, MY_DECK_SLOTS])
        });

        let (lp_t, val_t, bel_t) = net.forward_search_with_belief_deck(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            md_t.clone(),
            msk_t.clone(),
        );
        let got_lp: Vec<f32> = lp_t.into_data().try_to_vec().unwrap();
        let got_val: Vec<f32> = val_t.into_data().try_to_vec().unwrap();
        let got_bel: Vec<f32> = bel_t.into_data().try_to_vec().unwrap();

        let mut max_lp_diff = 0.0f32;
        let mut worst_lp = (0usize, 0usize);
        for b in 0..bsz {
            let mut got_best = (0usize, f32::NEG_INFINITY);
            let mut ref_best = (0usize, f32::NEG_INFINITY);
            for a in 0..ACTION_SPACE_SIZE {
                let idx = b * ACTION_SPACE_SIZE + a;
                let is_legal = msk_v[idx] > 0.5;
                if is_legal {
                    assert!(
                        got_lp[idx].is_finite(),
                        "non-finite log_prob on legal action ({b}, {a}): {}",
                        got_lp[idx]
                    );
                    let d = (got_lp[idx] - ref_lp[idx]).abs();
                    if d > max_lp_diff {
                        max_lp_diff = d;
                        worst_lp = (b, a);
                    }
                    if got_lp[idx] > got_best.1 {
                        got_best = (a, got_lp[idx]);
                    }
                    if ref_lp[idx] > ref_best.1 {
                        ref_best = (a, ref_lp[idx]);
                    }
                } else {
                    assert!(
                        got_lp[idx] < -1e6,
                        "illegal action ({b}, {a}) not masked: {}",
                        got_lp[idx]
                    );
                }
            }
            assert_eq!(
                got_best.0, ref_best.0,
                "argmax mismatch on sample {b}: got={} ({}) vs ref={} ({})",
                got_best.0, got_best.1, ref_best.0, ref_best.1
            );
        }
        assert!(
            max_lp_diff < tol,
            "parity FAIL on `log_probs`: max_abs_diff={max_lp_diff:.3e} >= tol={tol:.3e} at {worst_lp:?}"
        );
        let max_val_diff = check_tensor_close("value", &got_val, &ref_val, tol);
        let max_bel_diff = check_tensor_close("belief", &got_bel, &ref_bel, tol);

        let mut extra_msg = String::new();
        if g_hdr.json.get("critic_priv").is_some() {
            let priv_dim = net.privileged_dim();
            let (priv_shape, priv_v) =
                read_safetensors_tensor_f32(golden_p, &g_hdr, "critic_priv").unwrap();
            assert_eq!(priv_shape, vec![bsz, priv_dim]);
            let priv_t =
                Tensor::<1>::from_data(priv_v.as_slice(), &cpu_device).reshape([bsz, priv_dim]);
            if g_hdr.json.get("p_win_val_oracle").is_some()
                || g_hdr.json.get("oracle_win_val").is_some()
            {
                let (_, p_win_val, oracle_win_val) = net.forward_search_with_oracle_deck(
                    obs_t.clone(),
                    tok_t.clone(),
                    eq_t.clone(),
                    md_t.clone(),
                    priv_t.clone(),
                    msk_t.clone(),
                );
                if g_hdr.json.get("p_win_val_oracle").is_some() {
                    let (_, r) =
                        read_safetensors_tensor_f32(golden_p, &g_hdr, "p_win_val_oracle").unwrap();
                    let g: Vec<f32> = p_win_val.into_data().try_to_vec().unwrap();
                    let d = check_tensor_close("p_win_val_oracle", &g, &r, tol);
                    extra_msg.push_str(&format!(" pwin_val={d:.2e}"));
                }
                if g_hdr.json.get("oracle_win_val").is_some() {
                    let (_, r) =
                        read_safetensors_tensor_f32(golden_p, &g_hdr, "oracle_win_val").unwrap();
                    let g: Vec<f32> = oracle_win_val.into_data().try_to_vec().unwrap();
                    let d = check_tensor_close("oracle_win_val", &g, &r, tol);
                    extra_msg.push_str(&format!(" owin_val={d:.2e}"));
                }
            }
            let (out_all, mode_probs_opt, v9_bs_opt, v9_lbf_opt) = match &net {
                LoadedModel::V9(m) => {
                    let (o, mp, bs, lbf) =
                        m.forward_all_v9(obs_t, tok_t, eq_t, md_t, priv_t, msk_t);
                    (o, mp, Some(bs), Some(lbf))
                }
                _ => {
                    let (o, mp) = net.forward_all_with_modes(obs_t, tok_t, eq_t, priv_t, msk_t);
                    (o, mp, None, None)
                }
            };
            if g_hdr.json.get("v_oracle_logits").is_some() {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "v_oracle_logits").unwrap();
                let g: Vec<f32> = out_all.v_oracle_logits.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("v_oracle_logits", &g, &r, tol);
                extra_msg.push_str(&format!(" v_oracle={d:.2e}"));
            }
            if g_hdr.json.get("oracle_win_logit").is_some() {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "oracle_win_logit").unwrap();
                let g: Vec<f32> = out_all.oracle_win_logit.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("oracle_win_logit", &g, &r, tol);
                extra_msg.push_str(&format!(" owin={d:.2e}"));
            }
            if g_hdr.json.get("p_win_logit").is_some() {
                let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "p_win_logit").unwrap();
                let g: Vec<f32> = out_all.p_win_logit.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("p_win_logit", &g, &r, tol);
                extra_msg.push_str(&format!(" pwin={d:.2e}"));
            }
            if g_hdr.json.get("aux_eor_hp").is_some() {
                let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "aux_eor_hp").unwrap();
                let g: Vec<f32> = out_all.aux_eor_hp.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("aux_eor_hp", &g, &r, tol);
                extra_msg.push_str(&format!(" eor_hp={d:.2e}"));
            }
            if g_hdr.json.get("aux_eor_ko").is_some() {
                let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "aux_eor_ko").unwrap();
                let g: Vec<f32> = out_all.aux_eor_ko.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("aux_eor_ko", &g, &r, tol);
                extra_msg.push_str(&format!(" eor_ko={d:.2e}"));
            }
            if g_hdr.json.get("aux_char_surv").is_some() {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "aux_char_surv").unwrap();
                let g: Vec<f32> = out_all.aux_char_surv.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("aux_char_surv", &g, &r, tol);
                extra_msg.push_str(&format!(" char_surv={d:.2e}"));
            }
            if g_hdr.json.get("mode_probs").is_some()
                && let Some(mp_t) = mode_probs_opt
            {
                let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "mode_probs").unwrap();
                let g: Vec<f32> = mp_t.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("mode_probs", &g, &r, tol);
                extra_msg.push_str(&format!(" mode_probs={d:.2e}"));
            }
            if g_hdr.json.get("belief_static").is_some()
                && let Some(bs_t) = v9_bs_opt
            {
                let (_, r) =
                    read_safetensors_tensor_f32(golden_p, &g_hdr, "belief_static").unwrap();
                let g: Vec<f32> = bs_t.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("belief_static", &g, &r, tol);
                extra_msg.push_str(&format!(" belief_static={d:.2e}"));
            }
            if g_hdr.json.get("log_bf").is_some()
                && let Some(lbf_t) = v9_lbf_opt
            {
                let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "log_bf").unwrap();
                let g: Vec<f32> = lbf_t.into_data().try_to_vec().unwrap();
                let d = check_tensor_close("log_bf", &g, &r, tol);
                extra_msg.push_str(&format!(" log_bf={d:.2e}"));
            }
        }

        println!(
            "[verify-parity] PASS arch={arch_tag} ckpt={ckpt_path} d={d_model} h={n_heads} L={n_layers} relu_sq={use_relu_sq} ffn_mult={ffn_mult} a_h3={actor_h3_blocks} c_h3={critic_h3_blocks} B={bsz} tol={tol:.1e} | max_abs_diff: log_probs={max_lp_diff:.2e} value={max_val_diff:.2e} belief={max_bel_diff:.2e}{extra_msg} | argmax=100%"
        );
    }
}

#[cfg(feature = "burn-infer")]
fn retaim_ai_assert_fast_leaf(flagship_ckpt: &str, fast_leaf_ckpt: &str) {
    if let Err(e) = retaim_ai_checkpoint_assert_fast_leaf_compatible(flagship_ckpt, fast_leaf_ckpt)
    {
        eprintln!("[RetaimAI] {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "burn-infer")]
fn retaim_ai_checkpoint_assert_fast_leaf_compatible(
    flagship_ckpt: &str,
    fast_leaf_ckpt: &str,
) -> Result<(), String> {
    checkpoint::assert_fast_leaf_ckpt_compatible(flagship_ckpt, fast_leaf_ckpt)
}

#[cfg(feature = "burn-infer")]
fn resolve_fast_leaf_model_config(fl_path: &str, preset_cfg: &PresetConfig) -> ResolvedModelConfig {
    let meta = checkpoint::try_load_meta_net_cfg(fl_path).unwrap_or_else(|e| {
        eprintln!("[RetaimAI] failed to validate fast-leaf checkpoint {fl_path}: {e}");
        std::process::exit(1);
    });
    if meta.is_none() {
        eprintln!("[RetaimAI] fast-leaf checkpoint {fl_path} missing safetensors metadata");
        std::process::exit(1);
    }
    resolve_model_config(
        fl_path, None, None, None, false, None, None, None, preset_cfg,
    )
}

#[cfg(feature = "burn-infer")]
#[allow(clippy::too_many_arguments)]
fn resolve_model_config(
    ckpt: &str,
    d_model_arg: Option<usize>,
    n_heads_arg: Option<usize>,
    n_layers_arg: Option<usize>,
    relu_sq_flag: bool,
    ffn_mult_arg: Option<usize>,
    actor_h3_arg: Option<usize>,
    critic_h3_arg: Option<usize>,
    preset_cfg: &PresetConfig,
) -> ResolvedModelConfig {
    let saved_arch: Option<SavedArchCfg> = load_meta_net_cfg(ckpt);
    let d_model = d_model_arg
        .or(saved_arch.map(|a| a.d_model))
        .unwrap_or(preset_cfg.d_model);
    let n_heads = n_heads_arg
        .or(saved_arch.map(|a| a.n_heads))
        .unwrap_or(preset_cfg.n_heads);
    let n_layers = n_layers_arg
        .or(saved_arch.map(|a| a.n_layers))
        .unwrap_or(preset_cfg.n_layers);
    let use_relu_sq = if relu_sq_flag {
        true
    } else {
        saved_arch
            .map(|a| a.use_relu_sq)
            .unwrap_or(preset_cfg.use_relu_sq)
    };
    let ffn_mult = ffn_mult_arg
        .or(saved_arch.map(|a| a.ffn_mult))
        .unwrap_or(preset_cfg.ffn_mult);
    let actor_h3_blocks = actor_h3_arg
        .or(saved_arch.map(|a| a.actor_h3_blocks))
        .unwrap_or(preset_cfg.actor_h3_blocks);
    let critic_h3_blocks = critic_h3_arg
        .or(saved_arch.map(|a| a.critic_h3_blocks))
        .unwrap_or(preset_cfg.critic_h3_blocks);
    if let Some(saved) = saved_arch {
        if let Some(d) = d_model_arg {
            assert_eq!(
                d, saved.d_model,
                "CLI --d-model={d} disagrees with checkpoint metadata d_model={} for {ckpt}",
                saved.d_model
            );
        }
        if let Some(h) = n_heads_arg {
            assert_eq!(
                h, saved.n_heads,
                "CLI --heads={h} disagrees with checkpoint metadata n_heads={} for {ckpt}",
                saved.n_heads
            );
        }
        if let Some(l) = n_layers_arg {
            assert_eq!(
                l, saved.n_layers,
                "CLI --layers={l} disagrees with checkpoint metadata n_layers={} for {ckpt}",
                saved.n_layers
            );
        }
        if relu_sq_flag && !saved.use_relu_sq {
            panic!("CLI --relu-sq disagrees with checkpoint metadata use_relu_sq=false for {ckpt}");
        }
        if let Some(fm) = ffn_mult_arg {
            assert_eq!(
                fm, saved.ffn_mult,
                "CLI --ffn-mult={fm} disagrees with checkpoint metadata ffn_mult={} for {ckpt}",
                saved.ffn_mult
            );
        }
        if let Some(ah3) = actor_h3_arg {
            assert_eq!(
                ah3, saved.actor_h3_blocks,
                "CLI --actor-h3-blocks={ah3} disagrees with checkpoint metadata actor_h3_blocks={} for {ckpt}",
                saved.actor_h3_blocks
            );
        }
        if let Some(ch3) = critic_h3_arg {
            assert_eq!(
                ch3, saved.critic_h3_blocks,
                "CLI --critic-h3-blocks={ch3} disagrees with checkpoint metadata critic_h3_blocks={} for {ckpt}",
                saved.critic_h3_blocks
            );
        }
    }
    validate_model_dims(d_model, n_heads, n_layers);
    assert!(ffn_mult >= 1, "--ffn-mult must be >= 1, got {ffn_mult}");
    if let Some(v9_meta) = saved_arch.and_then(|a| a.v9) {
        return ResolvedModelConfig::V9(
            RetaimNetV9Config::new()
                .with_d_model(d_model)
                .with_n_heads(n_heads)
                .with_n_layers(n_layers)
                .with_use_relu_sq(use_relu_sq)
                .with_ffn_mult(ffn_mult)
                .with_actor_h3_blocks(actor_h3_blocks)
                .with_critic_h3_blocks(critic_h3_blocks)
                .with_use_gts_ir_net(v9_meta.use_gts_ir_net)
                .with_use_block_attnres(v9_meta.use_block_attnres)
                .with_attnres_groups(v9_meta.attnres_groups)
                .with_use_full_bus96(v9_meta.use_full_bus96)
                .with_use_r0_deck_compiler(v9_meta.use_r0_deck_compiler)
                .with_use_adt_modes(v9_meta.use_adt_modes)
                .with_use_sheaf_equip(v9_meta.use_sheaf_equip)
                .with_use_simple_deck_pool(v9_meta.use_simple_deck_pool)
                .with_bus_channels(v9_meta.bus_channels)
                .with_r0_d_model(v9_meta.r0_d_model)
                .with_r0_n_heads(v9_meta.r0_n_heads)
                .with_r0_n_layers(v9_meta.r0_n_layers)
                .with_adt_num_modes(v9_meta.adt_num_modes)
                .with_id_soft_cap_radius(v9_meta.id_soft_cap_radius)
                .with_schema_version(v9_meta.schema_version)
                .with_privileged_dim(v9_meta.privileged_dim)
                .with_use_v10_bus_tables(v9_meta.use_v10_bus_tables),
        );
    }
    if let Some(v7_meta) = saved_arch.and_then(|a| a.v7) {
        return ResolvedModelConfig::V7(
            RetaimNetV7Config::new()
                .with_d_model(d_model)
                .with_n_heads(n_heads)
                .with_n_layers(n_layers)
                .with_use_relu_sq(use_relu_sq)
                .with_ffn_mult(ffn_mult)
                .with_actor_h3_blocks(actor_h3_blocks)
                .with_critic_h3_blocks(critic_h3_blocks)
                .with_use_sheaf_bus(v7_meta.use_sheaf_bus)
                .with_use_r0_hypernet(v7_meta.use_r0_hypernet)
                .with_use_sheaf_sdpa(v7_meta.use_sheaf_sdpa)
                .with_use_mini_evoformer(v7_meta.use_mini_evoformer)
                .with_use_adt_modes(v7_meta.use_adt_modes)
                .with_use_structured_heads(v7_meta.use_structured_heads)
                .with_bus_channels(v7_meta.bus_channels)
                .with_r0_d_model(v7_meta.r0_d_model)
                .with_r0_n_heads(v7_meta.r0_n_heads)
                .with_r0_n_layers(v7_meta.r0_n_layers)
                .with_adt_num_modes(v7_meta.adt_num_modes),
        );
    }
    ResolvedModelConfig::V6(
        RetaimNetConfig::new()
            .with_d_model(d_model)
            .with_n_heads(n_heads)
            .with_n_layers(n_layers)
            .with_use_relu_sq(use_relu_sq)
            .with_ffn_mult(ffn_mult)
            .with_actor_h3_blocks(actor_h3_blocks)
            .with_critic_h3_blocks(critic_h3_blocks),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    if cmd == "koth" {
        koth::run_koth_server(&args[2..]);
        return;
    }
    if cmd == "bot-service" {
        bot_service::run_bot_service(&args[2..]);
        return;
    }
    if cmd == "analyze" {
        replay::run_analyze_cli(args.get(2..).unwrap_or(&[]));
        return;
    }
    if cmd == "puzzle-mine" {
        replay::run_puzzle_mine_cli(args.get(2..).unwrap_or(&[]));
        return;
    }
    if cmd == "eval-replays" {
        replay::run_eval_replays_cli(args.get(2..).unwrap_or(&[]));
        return;
    }
    if cmd == "diag-v12" {
        diag_v12::run_diag_v12_cli(args.get(2..).unwrap_or(&[]));
        return;
    }
    if cmd == "stdio-bot" {
        stdio_bot::run_stdio_bot_cli(args.get(2..).unwrap_or(&[]));
        return;
    }
    if cmd == "train" {
        eprintln!(
            "Burn `retaim-ai train` has been removed; train with PyTorch CUDA in `train/` (e.g. `cd train && uv run python -m retaim_train.train --help`)."
        );
        std::process::exit(1);
    }
    if cmd.is_empty() || matches!(cmd, "-h" | "--help" | "help") {
        print_top_usage();
        return;
    }
    if !matches!(cmd, "eval" | "bot" | "arena" | "verify-parity") {
        print_top_usage();
        std::process::exit(1);
    }
    if has_help_flag(args.get(2..).unwrap_or(&[])) {
        match cmd {
            "eval" => println!(
                "Usage: retaim-ai eval --checkpoint <path> [--native-metal] [--fast-leaf-ckpt <path>] [--decks <pool>] [--games N] [--precision f16|bf16|f32] [search flags...]"
            ),
            "bot" => println!(
                "Usage: retaim-ai bot [--server URL] [--room ID] [--checkpoint <path>] [--native-metal] [--heuristic] [--deck-code CODE] [--name NAME] [--private] [--loop] [--duration-mins M] [search flags...]"
            ),
            "arena" => println!(
                "Usage: retaim-ai arena --ckpt-a <path> --ckpt-b <path> [--native-metal] [--workers N] [--games N] [--decks <pool>] [--out <json>] [search flags (-a/-b)...]"
            ),
            "verify-parity" => println!(
                "Usage: retaim-ai verify-parity --checkpoint <path> --golden <path> [--native-metal] [--tol T] [--precision f16|bf16|f32]"
            ),
            _ => unreachable!(),
        }
        return;
    }

    let d_model_arg: Option<usize> = parse_arg(&args, "--d-model");
    let n_heads_arg: Option<usize> = parse_arg(&args, "--heads");
    let n_layers_arg: Option<usize> = parse_arg(&args, "--layers");
    let relu_sq_flag = args.iter().any(|a| a == "--relu-sq");
    let ffn_mult_arg: Option<usize> = parse_arg(&args, "--ffn-mult");
    let actor_h3_arg: Option<usize> = parse_arg(&args, "--actor-h3-blocks");
    let critic_h3_arg: Option<usize> = parse_arg(&args, "--critic-h3-blocks");

    match cmd {
        "eval" => {
            let mut val_flags = vec![
                "--preset",
                "--d-model",
                "--heads",
                "--layers",
                "--ffn-mult",
                "--actor-h3-blocks",
                "--critic-h3-blocks",
                "--decks",
                "--checkpoint",
                "--fast-leaf-ckpt",
                "--games",
                "--precision",
            ];
            val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS);
            let mut bool_flags = vec!["--relu-sq", "--native-metal"];
            bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS);
            validate_cli_flags(
                "eval",
                args.get(2..).unwrap_or(&[]),
                &val_flags,
                &bool_flags,
            );
            let native_metal = args.iter().any(|a| a == "--native-metal");
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PresetConfig::from_preset(p),
                None => PresetConfig::default(),
            };
            let deck_pool = resolve_deck_pool(arg_val(&args, "--decks").as_deref());
            let ckpt =
                arg_val(&args, "--checkpoint").unwrap_or_else(|| preset_cfg.save_path.clone());
            let fast_leaf_ckpt = arg_val(&args, "--fast-leaf-ckpt");
            let games: usize = parse_arg(&args, "--games").unwrap_or(32);
            let search_cfg_eval = parse_search_cfg_with_defaults(
                args.get(2..).unwrap_or(&[]),
                BeliefSearchConfig {
                    sims_per_world: 0,
                    ..BeliefSearchConfig::default()
                },
            );
            if let Some(ref p) = search_cfg_eval.mps_prior_path {
                retaim_search::mps_prior::validate_mps_prior_path(p).unwrap_or_else(|e| {
                    eprintln!("[RetaimAI eval] {e}");
                    std::process::exit(1);
                });
            } else if search_cfg_eval.mps_prior_weight > 0.0 {
                retaim_search::mps_prior::validate_default_mps_prior().unwrap_or_else(|e| {
                    eprintln!("[RetaimAI eval] {e}");
                    std::process::exit(1);
                });
            }
            let search_sims = search_cfg_eval.sims_per_world;
            let search_worlds = search_cfg_eval.num_worlds;
            let (gen_rep, wr_d2, wr_so_opt) = if native_metal {
                if let Some(p) = arg_val(&args, "--precision").as_deref()
                    && p != "f16"
                {
                    eprintln!(
                        "[RetaimAI eval] --native-metal only supports fp16 (`--precision f16`), got `{p}`"
                    );
                    std::process::exit(1);
                }
                #[cfg(feature = "burn-infer")]
                let _ = resolve_model_config(
                    &ckpt,
                    d_model_arg,
                    n_heads_arg,
                    n_layers_arg,
                    relu_sq_flag,
                    ffn_mult_arg,
                    actor_h3_arg,
                    critic_h3_arg,
                    &preset_cfg,
                );
                #[cfg(not(feature = "burn-infer"))]
                let _ = (
                    d_model_arg,
                    n_heads_arg,
                    n_layers_arg,
                    relu_sq_flag,
                    ffn_mult_arg,
                    actor_h3_arg,
                    critic_h3_arg,
                    &preset_cfg,
                );
                let mut eval = MetalBatchEvaluator::from_file(&ckpt).unwrap_or_else(|e| {
                    panic!("failed to load native Metal checkpoint {ckpt}: {e}")
                });
                if let Some(ref fl) = fast_leaf_ckpt {
                    eval = eval.with_fast_leaf_file(fl).unwrap_or_else(|e| {
                        panic!("failed to load native Metal fast-leaf checkpoint {fl}: {e}")
                    });
                }
                warmup_native_metal(
                    &eval,
                    search_cfg_eval.use_opp_oracle_leaf || search_cfg_eval.use_sym_oracle_leaf,
                );
                let gen_rep =
                    evaluate_generalization_suite_eval(&eval, &deck_pool, games, false, 0);
                let wr_d2 = evaluate_net_with_pool_eval(&eval, true, games.min(24), 2, &deck_pool);
                let wr_so_opt = (search_sims > 0).then(|| {
                    evaluate_belief_puct_vs_search_eval(
                        &eval,
                        search_cfg_eval,
                        games.min(16),
                        2,
                        &deck_pool,
                    )
                });
                (gen_rep, wr_d2, wr_so_opt)
            } else {
                #[cfg(feature = "burn-infer")]
                {
                    let device = init_optimal_device();
                    let net_cfg = resolve_model_config(
                        &ckpt,
                        d_model_arg,
                        n_heads_arg,
                        n_layers_arg,
                        relu_sq_flag,
                        ffn_mult_arg,
                        actor_h3_arg,
                        critic_h3_arg,
                        &preset_cfg,
                    );
                    let precision_arg = arg_val(&args, "--precision");
                    let net = load_model_for_inference(
                        &net_cfg,
                        &ckpt,
                        &device,
                        precision_arg.as_deref(),
                    );
                    if let Some(ref fl_path) = fast_leaf_ckpt {
                        retaim_ai_assert_fast_leaf(&ckpt, fl_path);
                        let fl_cfg = resolve_fast_leaf_model_config(fl_path, &preset_cfg);
                        let fl_net = load_model_for_inference(
                            &fl_cfg,
                            fl_path,
                            &device,
                            precision_arg.as_deref(),
                        );
                        let eval = TwoTierDirectEvaluator(&net, &fl_net, &device);
                        let gen_rep =
                            evaluate_generalization_suite_eval(&eval, &deck_pool, games, false, 0);
                        let wr_d2 =
                            evaluate_net_with_pool_eval(&eval, true, games.min(24), 2, &deck_pool);
                        let wr_so_opt = (search_sims > 0).then(|| {
                            evaluate_belief_puct_vs_search_eval(
                                &eval,
                                search_cfg_eval,
                                games.min(16),
                                2,
                                &deck_pool,
                            )
                        });
                        (gen_rep, wr_d2, wr_so_opt)
                    } else {
                        let gen_rep = evaluate_generalization_suite(
                            &net, &device, &deck_pool, games, false, 0,
                        );
                        let wr_d2 = evaluate_net_with_pool(
                            &net,
                            &device,
                            true,
                            games.min(24),
                            2,
                            &deck_pool,
                        );
                        let wr_so_opt = (search_sims > 0).then(|| {
                            evaluate_belief_puct_vs_search(
                                &net,
                                &device,
                                search_cfg_eval,
                                games.min(16),
                                2,
                                &deck_pool,
                            )
                        });
                        (gen_rep, wr_d2, wr_so_opt)
                    }
                }
                #[cfg(not(feature = "burn-infer"))]
                {
                    let _ = (
                        d_model_arg,
                        n_heads_arg,
                        n_layers_arg,
                        relu_sq_flag,
                        ffn_mult_arg,
                        actor_h3_arg,
                        critic_h3_arg,
                        &preset_cfg,
                        &fast_leaf_ckpt,
                        &search_cfg_eval,
                        &deck_pool,
                        games,
                        search_sims,
                    );
                    eprintln!(
                        "[RetaimAI eval] Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu."
                    );
                    std::process::exit(1);
                }
            };
            if let Some(wr_so) = wr_so_opt {
                println!(
                    "[RetaimAI Eval] ckpt={ckpt} decks={} | Policy vs Random (meta={:.1}% mut={:.1}% unseen={:.1}%) | Policy vs Search(d=2): {:.1}% | Gumbel-SO-ISMCTS({}x{}) vs Search(d=2): {:.1}%",
                    deck_pool.source,
                    gen_rep.meta_wr * 100.0,
                    gen_rep.mutated_meta_wr * 100.0,
                    gen_rep.unseen_synergy_wr * 100.0,
                    wr_d2 * 100.0,
                    search_worlds,
                    search_sims,
                    wr_so * 100.0,
                );
            } else {
                println!(
                    "[RetaimAI Eval] ckpt={ckpt} decks={} | vs Random (meta={:.1}% mut={:.1}% unseen={:.1}%) | vs Search(d=2): {:.1}%",
                    deck_pool.source,
                    gen_rep.meta_wr * 100.0,
                    gen_rep.mutated_meta_wr * 100.0,
                    gen_rep.unseen_synergy_wr * 100.0,
                    wr_d2 * 100.0
                );
            }
        }
        "bot" => {
            let mut val_flags = vec![
                "--preset",
                "--d-model",
                "--heads",
                "--layers",
                "--ffn-mult",
                "--actor-h3-blocks",
                "--critic-h3-blocks",
                "--checkpoint",
                "--fast-leaf-ckpt",
                "--server",
                "--room",
                "--name",
                "--deck-code",
                "--decks",
                "--log-dir",
                "--precision",
                "--duration-mins",
            ];
            val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS);
            let mut bool_flags = vec![
                "--relu-sq",
                "--native-metal",
                "--no-match-logs",
                "--heuristic",
                "--private",
                "--loop",
            ];
            bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS);
            validate_cli_flags("bot", args.get(2..).unwrap_or(&[]), &val_flags, &bool_flags);
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PresetConfig::from_preset(p),
                None => PresetConfig::default(),
            };
            let ckpt_arg = arg_val(&args, "--checkpoint");
            #[cfg(feature = "burn-infer")]
            let bot_net_cfg = match ckpt_arg.as_deref() {
                Some(ckpt) => resolve_model_config(
                    ckpt,
                    d_model_arg,
                    n_heads_arg,
                    n_layers_arg,
                    relu_sq_flag,
                    ffn_mult_arg,
                    actor_h3_arg,
                    critic_h3_arg,
                    &preset_cfg,
                ),
                None => {
                    let d_model = d_model_arg.unwrap_or(preset_cfg.d_model);
                    let n_heads = n_heads_arg.unwrap_or(preset_cfg.n_heads);
                    let n_layers = n_layers_arg.unwrap_or(preset_cfg.n_layers);
                    let use_relu_sq = if relu_sq_flag {
                        true
                    } else {
                        preset_cfg.use_relu_sq
                    };
                    let ffn_mult = ffn_mult_arg.unwrap_or(preset_cfg.ffn_mult);
                    let actor_h3_blocks = actor_h3_arg.unwrap_or(preset_cfg.actor_h3_blocks);
                    let critic_h3_blocks = critic_h3_arg.unwrap_or(preset_cfg.critic_h3_blocks);
                    validate_model_dims(d_model, n_heads, n_layers);
                    assert!(ffn_mult >= 1, "--ffn-mult must be >= 1, got {ffn_mult}");
                    ResolvedModelConfig::V6(
                        RetaimNetConfig::new()
                            .with_d_model(d_model)
                            .with_n_heads(n_heads)
                            .with_n_layers(n_layers)
                            .with_use_relu_sq(use_relu_sq)
                            .with_ffn_mult(ffn_mult)
                            .with_actor_h3_blocks(actor_h3_blocks)
                            .with_critic_h3_blocks(critic_h3_blocks),
                    )
                }
            };
            #[cfg(not(feature = "burn-infer"))]
            let _ = (
                d_model_arg,
                n_heads_arg,
                n_layers_arg,
                relu_sq_flag,
                ffn_mult_arg,
                actor_h3_arg,
                critic_h3_arg,
                &preset_cfg,
            );
            let server =
                arg_val(&args, "--server").unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
            let room_id: Option<i64> = parse_arg(&args, "--room");
            let name = arg_val(&args, "--name").unwrap_or_else(|| "RetaimBurnAI".to_string());
            let deck = resolve_bot_deck(
                arg_val(&args, "--deck-code").as_deref(),
                arg_val(&args, "--decks").as_deref(),
            );
            let no_match_logs = args.iter().any(|a| a == "--no-match-logs");
            let log_dir: Option<PathBuf> = if no_match_logs {
                None
            } else {
                Some(PathBuf::from(
                    arg_val(&args, "--log-dir").unwrap_or_else(|| "runs/matches".to_string()),
                ))
            };
            if args.iter().any(|a| a == "--heuristic") {
                let active_room: Arc<Mutex<Option<RoomCleanupHandle>>> = Arc::new(Mutex::new(None));
                let in_match = Arc::new(AtomicBool::new(false));
                let shutdown_requested = Arc::new(AtomicBool::new(false));
                let is_private = args.iter().any(|a| a == "--private");
                let client = match room_id {
                    Some(rid) => {
                        println!("[RetaimAI] Joining room {rid} on {server} (heuristic)...");
                        ServerBotClient::join_room(&server, rid, &name, &deck)
                            .expect("failed to join room")
                    }
                    None => {
                        install_room_cleanup_handler(
                            Arc::clone(&active_room),
                            Arc::clone(&in_match),
                            Arc::clone(&shutdown_requested),
                        );
                        let opts = CreateRoomOptions {
                            watchable: Some(!is_private),
                            private: is_private.then_some(true),
                            ..CreateRoomOptions::default()
                        };
                        let (c, rid) =
                            ServerBotClient::create_room_with_options(&server, &name, &deck, &opts)
                                .expect("failed to create room");
                        *active_room.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(c.cleanup_handle());
                        println!("[RetaimAI] Created room {rid} on {server} (heuristic)...");
                        let _ = std::io::stdout().flush();
                        c
                    }
                };
                let winner = match client.run_match_full(
                    |st, who, req, _timer| {
                        in_match.store(true, Ordering::SeqCst);
                        choose_heuristic_response(st, who, req)
                    },
                    |notif, _| {
                        if notif.state.is_some() {
                            in_match.store(true, Ordering::SeqCst);
                        }
                    },
                ) {
                    Ok(w) => w,
                    Err(e) => {
                        if !in_match.load(Ordering::SeqCst) {
                            let _ =
                                try_reclaim_empty_room(&active_room, "Heuristic bot error cleanup");
                        }
                        eprintln!("[RetaimAI] match error: {e}");
                        std::process::exit(1);
                    }
                };
                *active_room.lock().unwrap_or_else(|e| e.into_inner()) = None;
                println!("[RetaimAI] Match finished! Winner: {winner:?}");
                if let Some(dir) = log_dir.as_deref() {
                    let stem = format!("{}_room{}", utc_timestamp_compact(), client.room_id());
                    save_official_game_log(&client, dir, &stem);
                }
            } else {
                let native_metal = args.iter().any(|a| a == "--native-metal");
                let fast_leaf_ckpt = arg_val(&args, "--fast-leaf-ckpt");
                let parsed_bot_search = parse_search_cfg_with_defaults(
                    args.get(2..).unwrap_or(&[]),
                    BeliefSearchConfig {
                        sims_per_world: 0,
                        max_considered_actions: 12,
                        ..BeliefSearchConfig::default()
                    },
                );
                if let Some(ref p) = parsed_bot_search.mps_prior_path {
                    retaim_search::mps_prior::validate_mps_prior_path(p).unwrap_or_else(|e| {
                        eprintln!("[RetaimAI bot] {e}");
                        std::process::exit(1);
                    });
                } else if parsed_bot_search.mps_prior_weight > 0.0 {
                    retaim_search::mps_prior::validate_default_mps_prior().unwrap_or_else(|e| {
                        eprintln!("[RetaimAI bot] {e}");
                        std::process::exit(1);
                    });
                }
                let search_cfg =
                    (parsed_bot_search.sims_per_world > 0).then_some(parsed_bot_search);
                let is_private = args.iter().any(|a| a == "--private");
                let loop_rooms = args.iter().any(|a| a == "--loop");
                let duration_mins: Option<u64> = parse_arg(&args, "--duration-mins");
                if native_metal {
                    if let Some(p) = arg_val(&args, "--precision").as_deref()
                        && p != "f16"
                    {
                        eprintln!(
                            "[RetaimAI bot] --native-metal only supports fp16 (`--precision f16`), got `{p}`"
                        );
                        std::process::exit(1);
                    }
                    #[cfg(feature = "burn-infer")]
                    let _ = &bot_net_cfg;
                    let ckpt = ckpt_arg
                        .as_deref()
                        .expect("bot --native-metal requires --checkpoint <model.safetensors>");
                    let mut eval = MetalBatchEvaluator::from_file(ckpt).unwrap_or_else(|e| {
                        panic!("failed to load native Metal checkpoint {ckpt}: {e}")
                    });
                    if let Some(ref fl) = fast_leaf_ckpt {
                        eval = eval.with_fast_leaf_file(fl).unwrap_or_else(|e| {
                            panic!("failed to load native Metal fast-leaf checkpoint {fl}: {e}")
                        });
                    }
                    warmup_native_metal(
                        &eval,
                        search_cfg
                            .as_ref()
                            .is_some_and(|c| c.use_opp_oracle_leaf || c.use_sym_oracle_leaf),
                    );
                    run_neural_server_bot_with_eval(
                        &eval,
                        &server,
                        room_id,
                        &name,
                        &deck,
                        search_cfg,
                        ckpt_arg.as_deref(),
                        is_private,
                        loop_rooms,
                        duration_mins,
                        log_dir.as_deref(),
                    );
                } else {
                    #[cfg(feature = "burn-infer")]
                    {
                        let device = init_optimal_device();
                        let net_cfg = bot_net_cfg;
                        let precision_arg = arg_val(&args, "--precision");
                        let net = match ckpt_arg.as_deref() {
                            Some(ckpt) => load_model_for_inference(
                                &net_cfg,
                                ckpt,
                                &device,
                                precision_arg.as_deref(),
                            ),
                            None => match net_cfg {
                                ResolvedModelConfig::V6(c) => LoadedModel::v6(c.init(&device)),
                                ResolvedModelConfig::V7(c) => LoadedModel::v7(c.init(&device)),
                                ResolvedModelConfig::V9(c) => LoadedModel::v9(c.init(&device)),
                            },
                        };
                        if let Some(ref fl_path) = fast_leaf_ckpt {
                            let flag_ckpt = ckpt_arg.as_deref().unwrap_or_else(|| {
                                eprintln!("[RetaimAI bot] --fast-leaf-ckpt requires --checkpoint");
                                std::process::exit(1);
                            });
                            retaim_ai_assert_fast_leaf(flag_ckpt, fl_path);
                            let fl_cfg =
                                resolve_fast_leaf_model_config(fl_path, &PresetConfig::default());
                            let fl_net = load_model_for_inference(
                                &fl_cfg,
                                fl_path,
                                &device,
                                precision_arg.as_deref(),
                            );
                            let eval = TwoTierDirectEvaluator(&net, &fl_net, &device);
                            run_neural_server_bot_with_eval(
                                &eval,
                                &server,
                                room_id,
                                &name,
                                &deck,
                                search_cfg,
                                ckpt_arg.as_deref(),
                                is_private,
                                loop_rooms,
                                duration_mins,
                                log_dir.as_deref(),
                            );
                        } else {
                            run_neural_server_bot(
                                &net,
                                &device,
                                &server,
                                room_id,
                                &name,
                                &deck,
                                search_cfg,
                                ckpt_arg.as_deref(),
                                is_private,
                                loop_rooms,
                                duration_mins,
                                log_dir.as_deref(),
                            );
                        }
                    }
                    #[cfg(not(feature = "burn-infer"))]
                    {
                        let _ = (
                            &server,
                            room_id,
                            &name,
                            &deck,
                            &search_cfg,
                            &ckpt_arg,
                            &fast_leaf_ckpt,
                            is_private,
                            loop_rooms,
                            duration_mins,
                            &log_dir,
                        );
                        eprintln!(
                            "[RetaimAI bot] Burn backend disabled in this native-metal build; pass --native-metal (or --heuristic) or rebuild with --features flex|amx|metal|cuda|wgpu."
                        );
                        std::process::exit(1);
                    }
                }
            }
        }
        "arena" => {
            let mut val_flags = vec![
                "--preset",
                "--ckpt-a",
                "--ckpt-b",
                "--fast-leaf-ckpt-a",
                "--fast-leaf-ckpt-b",
                "--decks",
                "--decks-a",
                "--decks-b",
                "--games",
                "--workers",
                "--seed",
                "--roll-dice-count",
                "--precision",
                "--c-puct",
                "--deadline-ms",
                "--out",
                "--d-model-a",
                "--heads-a",
                "--layers-a",
                "--ffn-mult-a",
                "--actor-h3-blocks-a",
                "--critic-h3-blocks-a",
                "--d-model-b",
                "--heads-b",
                "--layers-b",
                "--ffn-mult-b",
                "--actor-h3-blocks-b",
                "--critic-h3-blocks-b",
            ];
            val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS_A);
            val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS_B);
            let mut bool_flags = vec![
                "--raw-tactical-a",
                "--raw-tactical-b",
                "--legacy-search-a",
                "--legacy-search-b",
                "--relu-sq-a",
                "--relu-sq-b",
                "--no-ledger",
                "--native-metal",
            ];
            bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS_A);
            bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS_B);
            validate_cli_flags(
                "arena",
                args.get(2..).unwrap_or(&[]),
                &val_flags,
                &bool_flags,
            );
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PresetConfig::from_preset(p),
                None => PresetConfig::default(),
            };
            let ckpt_a = arg_val(&args, "--ckpt-a").expect("arena requires --ckpt-a <path>");
            let ckpt_b = arg_val(&args, "--ckpt-b").expect("arena requires --ckpt-b <path>");
            let fast_leaf_a = arg_val(&args, "--fast-leaf-ckpt-a");
            let fast_leaf_b = arg_val(&args, "--fast-leaf-ckpt-b");
            let decks_spec = arg_val(&args, "--decks").unwrap_or_else(|| "v7.3".to_string());
            let deck_pool = resolve_deck_pool(Some(decks_spec.as_str()));
            let deck_pool_a = arg_val(&args, "--decks-a")
                .as_deref()
                .map(|s| resolve_deck_pool(Some(s)));
            let deck_pool_b = arg_val(&args, "--decks-b")
                .as_deref()
                .map(|s| resolve_deck_pool(Some(s)));
            let num_games: usize = parse_arg(&args, "--games").unwrap_or(64);
            let seed: u64 = parse_arg(&args, "--seed").unwrap_or(42);
            let precision_arg = arg_val(&args, "--precision");
            let c_puct: f32 =
                parse_arg(&args, "--c-puct").unwrap_or(BeliefSearchConfig::default().c_puct);
            let deadline_ms: Option<u64> =
                parse_arg::<u64>(&args, "--deadline-ms").filter(|&ms| ms > 0);
            let side_a = parse_arena_side_cfg(&args, "-a", c_puct, deadline_ms, "--raw-tactical-a");
            let side_b = parse_arena_side_cfg(&args, "-b", c_puct, deadline_ms, "--raw-tactical-b");
            for (side, scfg) in [("a", &side_a), ("b", &side_b)] {
                if let Some(ref p) = scfg.mps_prior_path {
                    retaim_search::mps_prior::validate_mps_prior_path(p).unwrap_or_else(|e| {
                        eprintln!("[RetaimAI arena side-{side}] {e}");
                        std::process::exit(1);
                    });
                } else if scfg.mps_prior_weight > 0.0 {
                    retaim_search::mps_prior::validate_default_mps_prior().unwrap_or_else(|e| {
                        eprintln!("[RetaimAI arena side-{side}] {e}");
                        std::process::exit(1);
                    });
                }
            }
            let native_metal = args.iter().any(|a| a == "--native-metal");
            let workers: usize = parse_arg(&args, "--workers").unwrap_or(1).max(1);
            let roll_dice_count: u8 = parse_arg(&args, "--roll-dice-count").unwrap_or(8);
            if !(1..=16).contains(&roll_dice_count) {
                eprintln!(
                    "[RetaimAI arena] invalid --roll-dice-count {roll_dice_count} (expected 1..=16)"
                );
                std::process::exit(1);
            }
            let arena_cfg = ArenaConfig {
                ckpt_a: ckpt_a.clone(),
                ckpt_b: ckpt_b.clone(),
                side_a,
                side_b,
                num_games,
                seed,
                out_path: arg_val(&args, "--out"),
                precision: precision_arg.clone(),
                no_ledger: args.iter().any(|a| a == "--no-ledger"),
                native_metal,
                workers,
                roll_dice_count,
            };
            if native_metal {
                if let Some(p) = precision_arg.as_deref()
                    && p != "f16"
                {
                    eprintln!(
                        "[RetaimAI arena] --native-metal only supports fp16 (`--precision f16`), got `{p}`"
                    );
                    std::process::exit(1);
                }
                #[cfg(feature = "burn-infer")]
                {
                    let _ = resolve_model_config(
                        &ckpt_a,
                        parse_arg(&args, "--d-model-a"),
                        parse_arg(&args, "--heads-a"),
                        parse_arg(&args, "--layers-a"),
                        args.iter().any(|a| a == "--relu-sq-a"),
                        parse_arg(&args, "--ffn-mult-a"),
                        parse_arg(&args, "--actor-h3-blocks-a"),
                        parse_arg(&args, "--critic-h3-blocks-a"),
                        &preset_cfg,
                    );
                    let _ = resolve_model_config(
                        &ckpt_b,
                        parse_arg(&args, "--d-model-b"),
                        parse_arg(&args, "--heads-b"),
                        parse_arg(&args, "--layers-b"),
                        args.iter().any(|a| a == "--relu-sq-b"),
                        parse_arg(&args, "--ffn-mult-b"),
                        parse_arg(&args, "--actor-h3-blocks-b"),
                        parse_arg(&args, "--critic-h3-blocks-b"),
                        &preset_cfg,
                    );
                }
                let share_sides = ckpt_a == ckpt_b && fast_leaf_a == fast_leaf_b;
                let warm_a = if share_sides {
                    arena_cfg.side_a.use_opp_oracle_leaf
                        || arena_cfg.side_a.use_sym_oracle_leaf
                        || arena_cfg.side_b.use_opp_oracle_leaf
                        || arena_cfg.side_b.use_sym_oracle_leaf
                } else {
                    arena_cfg.side_a.use_opp_oracle_leaf || arena_cfg.side_a.use_sym_oracle_leaf
                };
                let warm_b =
                    arena_cfg.side_b.use_opp_oracle_leaf || arena_cfg.side_b.use_sym_oracle_leaf;
                if workers > 1 {
                    let (srv_a, cli_a) = InferenceServer::spawn_native_metal_with_fast_leaf(
                        ckpt_a.clone(),
                        fast_leaf_a.clone(),
                        warm_a,
                        None,
                    )
                    .unwrap_or_else(|e| {
                        panic!("failed to spawn native Metal --ckpt-a {ckpt_a}: {e}")
                    });
                    cli_a.set_active_rooms(workers);
                    if share_sides {
                        run_arena_with_eval_mt(
                            &arena_cfg,
                            &cli_a,
                            &cli_a,
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        );
                        srv_a.shutdown();
                    } else {
                        let (srv_b, cli_b) = InferenceServer::spawn_native_metal_with_fast_leaf(
                            ckpt_b.clone(),
                            fast_leaf_b.clone(),
                            warm_b,
                            None,
                        )
                        .unwrap_or_else(|e| {
                            panic!("failed to spawn native Metal --ckpt-b {ckpt_b}: {e}")
                        });
                        cli_b.set_active_rooms(workers);
                        run_arena_with_eval_mt(
                            &arena_cfg,
                            &cli_a,
                            &cli_b,
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        );
                        srv_a.shutdown();
                        srv_b.shutdown();
                    }
                } else {
                    let mut eval_a = MetalBatchEvaluator::from_file(&ckpt_a).unwrap_or_else(|e| {
                        panic!("failed to load native Metal --ckpt-a {ckpt_a}: {e}")
                    });
                    if let Some(ref fl) = fast_leaf_a {
                        eval_a = eval_a.with_fast_leaf_file(fl).unwrap_or_else(|e| {
                            panic!("failed to load native Metal --fast-leaf-ckpt-a {fl}: {e}")
                        });
                    }
                    warmup_native_metal(&eval_a, warm_a);
                    if share_sides {
                        run_arena_with_eval(
                            &arena_cfg,
                            &eval_a,
                            &eval_a,
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        );
                    } else {
                        let mut eval_b =
                            MetalBatchEvaluator::from_file(&ckpt_b).unwrap_or_else(|e| {
                                panic!("failed to load native Metal --ckpt-b {ckpt_b}: {e}")
                            });
                        if let Some(ref fl) = fast_leaf_b {
                            eval_b = eval_b.with_fast_leaf_file(fl).unwrap_or_else(|e| {
                                panic!("failed to load native Metal --fast-leaf-ckpt-b {fl}: {e}")
                            });
                        }
                        warmup_native_metal(&eval_b, warm_b);
                        run_arena_with_eval(
                            &arena_cfg,
                            &eval_a,
                            &eval_b,
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        );
                    }
                }
            } else {
                #[cfg(feature = "burn-infer")]
                {
                    let device = init_optimal_device();
                    let net_cfg_a = resolve_model_config(
                        &ckpt_a,
                        parse_arg(&args, "--d-model-a"),
                        parse_arg(&args, "--heads-a"),
                        parse_arg(&args, "--layers-a"),
                        args.iter().any(|a| a == "--relu-sq-a"),
                        parse_arg(&args, "--ffn-mult-a"),
                        parse_arg(&args, "--actor-h3-blocks-a"),
                        parse_arg(&args, "--critic-h3-blocks-a"),
                        &preset_cfg,
                    );
                    let net_cfg_b = resolve_model_config(
                        &ckpt_b,
                        parse_arg(&args, "--d-model-b"),
                        parse_arg(&args, "--heads-b"),
                        parse_arg(&args, "--layers-b"),
                        args.iter().any(|a| a == "--relu-sq-b"),
                        parse_arg(&args, "--ffn-mult-b"),
                        parse_arg(&args, "--actor-h3-blocks-b"),
                        parse_arg(&args, "--critic-h3-blocks-b"),
                        &preset_cfg,
                    );
                    let net_a = load_model_for_inference(
                        &net_cfg_a,
                        &ckpt_a,
                        &device,
                        precision_arg.as_deref(),
                    );
                    let net_b = load_model_for_inference(
                        &net_cfg_b,
                        &ckpt_b,
                        &device,
                        precision_arg.as_deref(),
                    );
                    let fl_net_a = fast_leaf_a.as_deref().map(|fl_path| {
                        retaim_ai_assert_fast_leaf(&ckpt_a, fl_path);
                        let cfg = resolve_fast_leaf_model_config(fl_path, &preset_cfg);
                        load_model_for_inference(&cfg, fl_path, &device, precision_arg.as_deref())
                    });
                    let fl_net_b = fast_leaf_b.as_deref().map(|fl_path| {
                        retaim_ai_assert_fast_leaf(&ckpt_b, fl_path);
                        let cfg = resolve_fast_leaf_model_config(fl_path, &preset_cfg);
                        load_model_for_inference(&cfg, fl_path, &device, precision_arg.as_deref())
                    });
                    let mut burn_cfg = arena_cfg.clone();
                    if burn_cfg.workers > 1 {
                        eprintln!(
                            "[Arena] WARN: --workers {} requires --native-metal; falling back to --workers 1 for Burn backend.",
                            burn_cfg.workers
                        );
                        burn_cfg.workers = 1;
                    }
                    match (fl_net_a.as_ref(), fl_net_b.as_ref()) {
                        (Some(fa), Some(fb)) => run_arena_with_eval(
                            &burn_cfg,
                            &TwoTierDirectEvaluator(&net_a, fa, &device),
                            &TwoTierDirectEvaluator(&net_b, fb, &device),
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        ),
                        (Some(fa), None) => run_arena_with_eval(
                            &burn_cfg,
                            &TwoTierDirectEvaluator(&net_a, fa, &device),
                            &DirectEvaluator(&net_b, &device),
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        ),
                        (None, Some(fb)) => run_arena_with_eval(
                            &burn_cfg,
                            &DirectEvaluator(&net_a, &device),
                            &TwoTierDirectEvaluator(&net_b, fb, &device),
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        ),
                        (None, None) => run_arena(
                            &burn_cfg,
                            &net_a,
                            &net_b,
                            &device,
                            &deck_pool,
                            deck_pool_a.as_ref(),
                            deck_pool_b.as_ref(),
                        ),
                    };
                }
                #[cfg(not(feature = "burn-infer"))]
                {
                    let _ = (
                        &ckpt_a,
                        &ckpt_b,
                        &fast_leaf_a,
                        &fast_leaf_b,
                        &preset_cfg,
                        &precision_arg,
                        &arena_cfg,
                        &deck_pool,
                        &deck_pool_a,
                        &deck_pool_b,
                    );
                    eprintln!(
                        "[RetaimAI arena] Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu."
                    );
                    std::process::exit(1);
                }
            }
        }
        "verify-parity" => {
            validate_cli_flags(
                "verify-parity",
                args.get(2..).unwrap_or(&[]),
                &["--checkpoint", "--golden", "--tol", "--precision"],
                &["--native-metal"],
            );
            let native_metal = args.iter().any(|a| a == "--native-metal");
            let ckpt = arg_val(&args, "--checkpoint")
                .expect("verify-parity requires --checkpoint <model.safetensors>");
            let golden = arg_val(&args, "--golden")
                .expect("verify-parity requires --golden <golden.safetensors>");
            let tol: f32 =
                parse_arg(&args, "--tol").unwrap_or(if native_metal { 2e-2 } else { 1e-4 });
            let precision = arg_val(&args, "--precision");
            run_verify_parity(&ckpt, &golden, tol, precision.as_deref(), native_metal);
        }
        _ => {
            print_top_usage();
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "burn-infer")]
    use burn::prelude::*;
    use retaim_core::action::ACTION_SPACE_SIZE;
    #[cfg(feature = "burn-infer")]
    use retaim_core::action::{IDX_DECLARE_END, IDX_MULLIGAN_BASE};
    #[cfg(feature = "burn-infer")]
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
    };
    #[cfg(feature = "burn-infer")]
    use retaim_core::v2::state::WaitingV2;

    #[cfg(feature = "burn-infer")]
    use crate::model::{HL_NUM_BINS, RetaimNetConfig};
    use retaim_env::vec_env::{RustBatchEnv, StepBatchOut};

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

    #[cfg(feature = "burn-infer")]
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
        let eq_t = Tensor::<1, Int>::from_data(out.char_equip_ids.as_slice(), &device)
            .reshape([n, CHAR_EQUIP_SLOTS]);
        let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), &device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let out_all = net.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        assert_eq!(out_all.log_probs.dims(), [n, ACTION_SPACE_SIZE]);
        assert_eq!(out_all.v_oracle_logits.dims(), [n, HL_NUM_BINS]);
        assert_eq!(out_all.oracle_win_logit.dims(), [n]);
        assert_eq!(out_all.p_win_logit.dims(), [n]);
        assert_eq!(out_all.belief_pred.dims(), [n, PRIVILEGED_DIM]);
        assert_eq!(out_all.aux_eor_hp.dims(), [n]);
        assert_eq!(out_all.aux_eor_ko.dims(), [n, 2]);
        assert_eq!(out_all.aux_char_surv.dims(), [n, 6]);

        // Verify `forward_search` returns `2 * sigmoid(p_win_logit) - 1` directly
        let (_, v_search_t) =
            net.forward_search(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
        let vp_a: Vec<f32> = burn::tensor::activation::sigmoid(out_all.p_win_logit)
            .mul_scalar(2.0)
            .sub_scalar(1.0)
            .into_data()
            .try_to_vec()
            .unwrap();
        let vp_b: Vec<f32> = v_search_t.into_data().try_to_vec().unwrap();
        for (a, b) in vp_a.iter().zip(vp_b.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "forward_search must match 2*sigmoid(p_win_logit)-1: {a} vs {b}"
            );
        }

        // Verify FP16 cast + oracle search path stays finite (FP32-safe attention softmax)
        let net_f16 = net.cast_float_dtype(burn::tensor::FloatDType::F16);
        let (lp_f16, pwin_f16, owin_f16) =
            net_f16.forward_search_with_oracle(obs_t, tok_t, eq_t, priv_t, msk_t);
        let lp_f16_vec: Vec<f32> = lp_f16.into_data().try_to_vec().unwrap();
        let pwin_f16_vec: Vec<f32> = pwin_f16.into_data().try_to_vec().unwrap();
        let owin_f16_vec: Vec<f32> = owin_f16.into_data().try_to_vec().unwrap();
        assert!(lp_f16_vec.iter().all(|v| v.is_finite()));
        assert!(
            pwin_f16_vec
                .iter()
                .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
        );
        assert!(
            owin_f16_vec
                .iter()
                .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
        );

        let lp_vec: Vec<f32> = out_all.log_probs.into_data().try_to_vec().unwrap();
        let val_vec: Vec<f32> = out_all.v_oracle_logits.into_data().try_to_vec().unwrap();
        let belief_vec: Vec<f32> = out_all.belief_pred.into_data().try_to_vec().unwrap();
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

    #[cfg(feature = "burn-infer")]
    #[test]
    fn gumbel_so_ismcts_finds_immediate_lethal_and_respects_legality_and_deadline() {
        use std::time::{Duration, Instant};

        use retaim_core::REGISTRY_V2;
        use retaim_core::deck_pool::DeckPool;
        use retaim_core::encoder::expand_bits_to_bool;
        use retaim_core::v2::game::GameV2;
        use retaim_core::v2::state::{DicePoolV2, GameConfigV2};
        use retaim_core::v2::types::DiceKind;

        use crate::search_nn::{
            BeliefSearchConfig, belief_puct_search, belief_puct_search_with_deadline,
        };

        let device = Device::default();
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let net = cfg.init(&device);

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
            42,
        )
        .unwrap();
        while !matches!(game.state.waiting, WaitingV2::Action { .. }) {
            match game.state.waiting {
                WaitingV2::SwitchHands { .. } => {
                    game.step_rl(&REGISTRY_V2, retaim_core::action::Action::SwitchHands(0));
                }
                WaitingV2::ChooseActive { .. } => {
                    game.step_rl(&REGISTRY_V2, retaim_core::action::Action::ChooseActive(0));
                }
                WaitingV2::RerollDice { .. } => {
                    game.step_rl(&REGISTRY_V2, retaim_core::action::Action::RerollPreset(0));
                }
                _ => break,
            }
        }
        game.state.players[0].dice = DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::OmniOrAligned, 6);
        game.state.players[0].hands.clear();
        game.state.players[1].characters[0].hp = 10;
        let scfg = BeliefSearchConfig {
            num_worlds: 4,
            sims_per_world: 8,
            c_puct: 1.5,
            max_considered_actions: 4,
            deadline_ms: None,
            ..BeliefSearchConfig::default()
        };
        let non_lethal_choice = belief_puct_search_with_deadline(
            &REGISTRY_V2,
            &game,
            &net,
            &device,
            scfg.clone(),
            77,
            Some(Instant::now() + Duration::from_secs(5)),
        );
        let mut mask = [false; ACTION_SPACE_SIZE];
        expand_bits_to_bool(game.legal_action_bits(&REGISTRY_V2), &mut mask);
        assert!(
            mask[non_lethal_choice],
            "Gumbel SO-ISMCTS must return a strictly legal action"
        );

        // Lethal state: opponent has 1 alive character at 3 HP -> Diluc skill 1 (RL idx 4) wins immediately!
        game.state.players[1].characters[0].hp = 3;
        game.state.players[1].characters[1].hp = 0;
        game.state.players[1].characters[1].alive = false;
        game.state.players[1].characters[2].hp = 0;
        game.state.players[1].characters[2].alive = false;

        let chosen = belief_puct_search(&REGISTRY_V2, &game, &net, &device, scfg, 99);
        expand_bits_to_bool(game.legal_action_bits(&REGISTRY_V2), &mut mask);
        assert!(mask[chosen]);
        assert_eq!(
            chosen, 4,
            "Gumbel SO-ISMCTS must discover immediate winning lethal skill (RL idx 4)"
        );
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn presets_precision_generalization_suite_and_range_step_equivalence() {
        use crate::checkpoint::{
            PresetConfig, argmax_masked, default_infer_dtype, evaluate_generalization_suite,
            parse_precision_dtype, resolve_deck_pool,
        };
        #[cfg(feature = "burn-infer")]
        use burn::tensor::FloatDType;

        for (name, exp_d, exp_l) in [
            ("m4", 128, 3),
            ("m4-pro", 192, 4),
            ("l4", 256, 4),
            ("cpu", 64, 2),
        ] {
            let c = PresetConfig::from_preset(name);
            assert_eq!(c.d_model, exp_d);
            assert_eq!(c.n_layers, exp_l);
            assert!(c.d_model > 0 && c.d_model.is_multiple_of(c.n_heads));
        }
        #[cfg(any(feature = "metal", feature = "wgpu"))]
        assert_eq!(default_infer_dtype(), FloatDType::F16);
        #[cfg(feature = "cuda")]
        assert_eq!(default_infer_dtype(), FloatDType::BF16);
        #[cfg(not(any(feature = "metal", feature = "cuda", feature = "wgpu")))]
        assert_eq!(default_infer_dtype(), FloatDType::F32);

        assert_eq!(parse_precision_dtype("f16").unwrap(), FloatDType::F16);
        assert_eq!(parse_precision_dtype("FP16").unwrap(), FloatDType::F16);
        assert_eq!(parse_precision_dtype("bf16").unwrap(), FloatDType::BF16);
        assert_eq!(parse_precision_dtype("f32").unwrap(), FloatDType::F32);
        assert!(parse_precision_dtype("unknown").is_err());

        // Adaptive move cap scales by bank time, phase, round, and branching factor.
        let t_rich = retaim_proto::client::RpcTimer {
            current: 90.0,
            total: 90.0,
        };
        let t_low = retaim_proto::client::RpcTimer {
            current: 10.0,
            total: 90.0,
        };
        let cap_r2 = crate::live_match::compute_adaptive_move_cap(
            t_rich,
            retaim_core::v2::types::PhaseKind::Action,
            2,
            12,
        );
        let cap_roll = crate::live_match::compute_adaptive_move_cap(
            t_rich,
            retaim_core::v2::types::PhaseKind::Roll,
            2,
            12,
        );
        let cap_trivial = crate::live_match::compute_adaptive_move_cap(
            t_rich,
            retaim_core::v2::types::PhaseKind::Action,
            2,
            2,
        );
        let cap_low = crate::live_match::compute_adaptive_move_cap(
            t_low,
            retaim_core::v2::types::PhaseKind::Action,
            2,
            12,
        );
        assert!(cap_r2 > cap_roll);
        assert!(cap_r2 > cap_trivial);
        assert!(cap_r2 > cap_low);
        assert!(cap_r2 <= std::time::Duration::from_secs(9));
        assert!(cap_low <= std::time::Duration::from_secs_f64(1.5));

        assert_eq!(resolve_deck_pool(None).len(), 20);
        assert_eq!(resolve_deck_pool(Some("v7.3")).len(), 20);
        assert_eq!(resolve_deck_pool(Some("classic")).len(), 8);

        let mut lp = vec![-5.0f32; ACTION_SPACE_SIZE];
        let mut mask = vec![0.0f32; ACTION_SPACE_SIZE];
        lp[3] = 10.0;
        lp[4] = -1.2;
        lp[IDX_DECLARE_END] = -2.5;
        mask[4] = 1.0;
        mask[IDX_DECLARE_END] = 1.0;
        assert_eq!(argmax_masked(&lp, &mask), 4);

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
        assert_eq!(
            &full_out.char_equip_ids[..2 * CHAR_EQUIP_SLOTS],
            out0.char_equip_ids.as_slice()
        );

        let acts = vec![
            IDX_MULLIGAN_BASE,
            IDX_MULLIGAN_BASE + 1,
            IDX_MULLIGAN_BASE + 2,
            IDX_MULLIGAN_BASE + 3,
        ];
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

        // Held-out Generalization Eval (meta + mutated-meta + unseen-synergy) with paired seats
        let device = Device::default();
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let rep = evaluate_generalization_suite(
            &net,
            &device,
            &resolve_deck_pool(Some("classic")),
            2,
            false,
            0,
        );
        assert!((0.0..=1.0).contains(&rep.meta_wr));
        assert!((0.0..=1.0).contains(&rep.mutated_meta_wr));
        assert!((0.0..=1.0).contains(&rep.unseen_synergy_wr));
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn edge_cases_invalid_action_and_terminal_puct() {
        use crate::search_nn::{BeliefSearchConfig, belief_puct_search};
        use retaim_core::REGISTRY_V2;
        use retaim_core::deck_pool::DeckPool;
        use retaim_core::v2::game::GameV2;
        use retaim_core::v2::state::GameConfigV2;
        use retaim_core::v2::types::PhaseKind;

        let device = Device::default();
        let mut env = RustBatchEnv::new(1, 11, 0.0);
        let mut out = StepBatchOut::new(1);
        env.reset_all_into(&mut out);
        env.step_batch_into(&[999], &mut out);
        assert!(out.actor_obs.iter().all(|v| v.is_finite()));

        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        let pool = DeckPool::builtin_classic();
        let mut term = GameV2::new_game(
            &REGISTRY_V2,
            pool.decks[0].characters,
            &pool.decks[0].cards,
            pool.decks[1].characters,
            &pool.decks[1].cards,
            GameConfigV2::default(),
            1,
        )
        .unwrap();
        term.state.phase = PhaseKind::GameEnd;
        term.state.waiting = WaitingV2::GameOver;
        term.state.winner = 0;
        let act = belief_puct_search(
            &REGISTRY_V2,
            &term,
            &net,
            &device,
            BeliefSearchConfig {
                num_worlds: 2,
                sims_per_world: 2,
                ..BeliefSearchConfig::default()
            },
            1,
        );
        assert_eq!(act, IDX_DECLARE_END);
    }

    #[cfg(feature = "burn-infer")]
    #[test]
    fn warmup_inference_net_runs_cleanly() {
        let device = Device::default();
        let net = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1)
            .init(&device);
        super::warmup_inference_net(&net, &device);
    }

    #[cfg(all(target_os = "macos", feature = "burn-infer"))]
    #[test]
    #[ignore = "Metal GPU test — run explicitly with --ignored when live KOTH is stopped"]
    fn native_metal_matches_burn_on_real_v6_checkpoint() {
        use std::path::{Path, PathBuf};

        use burn::tensor::FloatDType;
        use retaim_infer_metal::MetalRetaimV6;

        let ckpt_path = {
            const REL: &str = "checkpoints/pt_bw_d384_l6_v6_final.ema.safetensors";
            let mut found = None;
            if let Ok(env_p) = std::env::var("RETAIM_TEST_CKPT") {
                let p = PathBuf::from(env_p);
                if p.exists() {
                    found = Some(p);
                }
            }
            if found.is_none()
                && let Some(ws_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(|p| p.parent())
            {
                let direct = ws_root.join(REL);
                if direct.exists() {
                    found = Some(direct);
                }
            }
            if found.is_none()
                && let Ok(out) = std::process::Command::new("git")
                    .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
                    .output()
                && out.status.success()
            {
                let common = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if let Some(repo_root) = Path::new(&common).parent() {
                    let cand = repo_root.join(REL);
                    if cand.exists() {
                        found = Some(cand);
                    }
                }
            }
            match found {
                Some(p) => p,
                None => {
                    println!(
                        "[native-metal-parity] skipping: pt_bw_d384_l6_v6_final.ema.safetensors not found"
                    );
                    return;
                }
            }
        };

        let ckpt_str = ckpt_path.to_string_lossy().to_string();
        let mut metal_net = MetalRetaimV6::load(&ckpt_path).expect("load MetalRetaimV6");
        let meta = metal_net.metadata().clone();

        let device = Device::default();
        let burn_cfg = RetaimNetConfig::new()
            .with_d_model(meta.d_model)
            .with_n_heads(meta.heads)
            .with_n_layers(meta.layers)
            .with_use_relu_sq(meta.relu_sq)
            .with_ffn_mult(meta.ffn_mult)
            .with_actor_h3_blocks(meta.actor_h3_blocks)
            .with_critic_h3_blocks(meta.critic_h3_blocks);
        let burn_net = burn_cfg
            .init(&device)
            .load_safetensors(&ckpt_str, FloatDType::F32)
            .expect("load Burn FP32 reference checkpoint");

        // Collect B = 16 real encoded GameV2 states spanning Mulligan, Reroll, Action, Switch.
        let bsz = 16usize;
        let mut env = RustBatchEnv::new(bsz, 202612, 0.01);
        let mut step = StepBatchOut::new(bsz);
        env.reset_all_into(&mut step);
        let mut acts = vec![0usize; bsz];
        for turn in 0..24usize {
            for (i, slot) in acts.iter_mut().enumerate().take(bsz) {
                let mrow =
                    &step.action_mask_f32[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                // Keep first 2 envs early, advance others deeper into mid-game Action turns.
                if i < 2 && turn >= 2 {
                    *slot = mrow
                        .iter()
                        .position(|&m| m > 0.5)
                        .unwrap_or(IDX_DECLARE_END);
                    continue;
                }
                let pick = (i * 3 + turn) % 9;
                let mut chosen = IDX_DECLARE_END;
                let mut seen = 0usize;
                for (a, &m) in mrow.iter().enumerate() {
                    if m > 0.5 {
                        chosen = a;
                        if seen == pick {
                            break;
                        }
                        seen += 1;
                    }
                }
                *slot = chosen;
            }
            env.step_batch_into(&acts, &mut step);
        }

        let obs_t = Tensor::<1>::from_data(step.actor_obs.as_slice(), &device)
            .reshape([bsz, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(step.token_ids.as_slice(), &device)
            .reshape([bsz, NUM_ENTITY_TOKENS]);
        let eq_t = Tensor::<1, Int>::from_data(step.char_equip_ids.as_slice(), &device)
            .reshape([bsz, CHAR_EQUIP_SLOTS]);
        let priv_t = Tensor::<1>::from_data(step.critic_priv.as_slice(), &device)
            .reshape([bsz, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(step.action_mask_f32.as_slice(), &device)
            .reshape([bsz, ACTION_SPACE_SIZE]);

        let (b_lp_t, b_val_t, b_bel_t) = burn_net.forward_search_with_belief(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            msk_t.clone(),
        );
        let burn_lp: Vec<f32> = b_lp_t.into_data().try_to_vec().unwrap();
        let burn_val: Vec<f32> = b_val_t.into_data().try_to_vec().unwrap();
        let burn_bel: Vec<f32> = b_bel_t.into_data().try_to_vec().unwrap();

        let (_, _, b_owin_t) =
            burn_net.forward_search_with_oracle(obs_t, tok_t, eq_t, priv_t, msk_t);
        let burn_owin: Vec<f32> = b_owin_t.into_data().try_to_vec().unwrap();

        let metal_bel = metal_net
            .forward_search_with_belief(
                &step.actor_obs,
                &step.token_ids,
                &step.char_equip_ids,
                &step.action_mask_f32,
                bsz,
            )
            .expect("Metal forward_search_with_belief");
        let metal_orc = metal_net
            .forward_search_with_oracle(
                &step.actor_obs,
                &step.token_ids,
                &step.char_equip_ids,
                &step.critic_priv,
                &step.action_mask_f32,
                bsz,
            )
            .expect("Metal forward_search_with_oracle");

        let mut argmax_matches = 0usize;
        let mut max_lp_diff = 0.0f32;
        for b in 0..bsz {
            let mut m_best = (0usize, f32::NEG_INFINITY);
            let mut b_best = (0usize, f32::NEG_INFINITY);
            for a in 0..ACTION_SPACE_SIZE {
                let idx = b * ACTION_SPACE_SIZE + a;
                let legal = step.action_mask_f32[idx] > 0.5;
                if legal {
                    let ml = metal_bel.log_probs[idx];
                    let bl = burn_lp[idx];
                    assert!(ml.is_finite(), "non-finite Metal log_prob at ({b}, {a})");
                    max_lp_diff = max_lp_diff.max((ml - bl).abs());
                    if ml > m_best.1 {
                        m_best = (a, ml);
                    }
                    if bl > b_best.1 {
                        b_best = (a, bl);
                    }
                } else {
                    assert!(
                        metal_bel.log_probs[idx] < -1e6,
                        "illegal move ({b}, {a}) not masked: {}",
                        metal_bel.log_probs[idx]
                    );
                }
            }
            if m_best.0 == b_best.0 {
                argmax_matches += 1;
            } else {
                eprintln!(
                    "[native-metal-parity] argmax diff state={b}: metal={} ({:.4}) vs burn={} ({:.4})",
                    m_best.0, m_best.1, b_best.0, b_best.1
                );
            }
        }

        let max_pwin_diff = metal_bel
            .p_win
            .iter()
            .zip(burn_val.iter())
            .map(|(m, b)| (m - b).abs())
            .fold(0.0f32, f32::max);
        let max_bel_diff = metal_bel
            .belief
            .as_ref()
            .unwrap()
            .iter()
            .zip(burn_bel.iter())
            .map(|(m, b)| (m - b).abs())
            .fold(0.0f32, f32::max);
        let max_owin_diff = metal_orc
            .oracle_win
            .as_ref()
            .unwrap()
            .iter()
            .zip(burn_owin.iter())
            .map(|(m, b)| (m - b).abs())
            .fold(0.0f32, f32::max);

        println!(
            "[native-metal-parity] real ckpt B={bsz} | argmax={argmax_matches}/{bsz} | max_abs_diff: p_win={max_pwin_diff:.4e} log_probs={max_lp_diff:.4e} belief={max_bel_diff:.4e} oracle_win={max_owin_diff:.4e}"
        );
        assert_eq!(
            argmax_matches, bsz,
            "expected 100% top-1 argmax policy match ({argmax_matches}/{bsz})"
        );
        assert!(
            max_pwin_diff < 5e-3,
            "p_win max_abs_diff={max_pwin_diff:.4e} >= 5e-3"
        );
        assert!(
            max_lp_diff < 2e-2,
            "log_probs max_abs_diff={max_lp_diff:.4e} >= 2e-2"
        );
        assert!(
            max_bel_diff < 2e-2,
            "belief max_abs_diff={max_bel_diff:.4e} >= 2e-2"
        );
        assert!(
            max_owin_diff < 5e-3,
            "oracle_win max_abs_diff={max_owin_diff:.4e} >= 5e-3"
        );
    }

    #[test]
    fn parse_arena_side_cfg_roundtrips_all_generated_flags_without_cross_leak() {
        let mut args: Vec<String> = Vec::new();
        for &f in retaim_search::generated_cli::SEARCH_VALUE_FLAGS_A {
            let v = match f {
                "--search-worlds-a" => "12",
                "--search-sims-a" => "48",
                "--search-max-actions-a" => "10",
                "--root-min-keep-a" => "4",
                "--ood-tail-thresh-a" => "-11.5",
                "--mps-prior-weight-a" => "0.4",
                "--mps-prior-path-a" => "runs/mps_a.bin",
                _ => "0.25",
            };
            args.push(f.to_string());
            args.push(v.to_string());
        }
        for &f in retaim_search::generated_cli::SEARCH_BOOL_FLAGS_A {
            args.push(f.to_string());
        }
        let side_a = super::parse_arena_side_cfg(&args, "-a", 1.5, Some(2000), "--raw-tactical-a");
        let side_b = super::parse_arena_side_cfg(&args, "-b", 1.5, Some(2000), "--raw-tactical-b");

        assert_eq!(side_a.num_worlds, 12);
        assert_eq!(side_a.sims_per_world, 48);
        assert_eq!(side_a.max_considered_actions, 10);
        assert_eq!(side_a.root_min_keep, 4);
        assert!((side_a.ood_tail_threshold + 11.5).abs() < 1e-6);
        assert!((side_a.opp_burst_tilt - 0.25).abs() < 1e-6);
        assert!((side_a.dro_beta - 0.25).abs() < 1e-6);
        assert!((side_a.na_st_mpc_rho - 0.25).abs() < 1e-6);
        assert!((side_a.quantal_eps_pool - 0.25).abs() < 1e-6);
        assert!((side_a.mps_prior_weight - 0.4).abs() < 1e-6);
        assert_eq!(side_a.mps_prior_path.as_deref(), Some("runs/mps_a.bin"));
        assert!(side_a.use_opp_oracle_leaf);
        assert!(side_a.adaptive_budget);
        assert!(side_a.belief_hand_order);
        assert!(side_a.weight_opp_templates);
        assert!(side_a.meucci_ep);
        assert!(side_a.rpo_mcts);
        assert!(side_a.mg_round_cutoff);

        // Zero leakage into side_b (defaults preserved).
        assert_eq!(side_b.num_worlds, 16);
        assert_eq!(side_b.sims_per_world, 0);
        assert_eq!(side_b.max_considered_actions, 16);
        assert_eq!(side_b.root_min_keep, 2);
        assert!(side_b.mps_prior_path.is_none());
        assert!(!side_b.use_opp_oracle_leaf);
        assert!(!side_b.adaptive_budget);
        assert!(!side_b.belief_hand_order);
        assert!(!side_b.weight_opp_templates);
        assert!(!side_b.meucci_ep);
        assert!(!side_b.rpo_mcts);
        assert!(!side_b.mg_round_cutoff);
    }

    #[test]
    fn verify_parity_cli_accepts_native_metal_flag() {
        let ok = [
            "--checkpoint".to_string(),
            "m.safetensors".to_string(),
            "--golden".to_string(),
            "g.safetensors".to_string(),
            "--native-metal".to_string(),
        ];
        crate::validate_cli_flags(
            "verify-parity",
            &ok,
            &["--checkpoint", "--golden", "--tol", "--precision"],
            &["--native-metal"],
        );
    }
}
