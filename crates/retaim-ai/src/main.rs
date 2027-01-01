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
mod checkpoint;
mod diag_v12;
mod inference;
mod koth;
mod model;
mod model_v7;
mod model_v9;
mod replay;
mod search_nn;
mod stdio_bot;

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use burn::prelude::*;
use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::deck_pool::DeckPool;
use retaim_core::search::search_best_action;
use retaim_core::share_code::decode_share_code;
use retaim_core::v2::game::GameV2;
use retaim_core::v2::state::GameConfigV2;
use retaim_core::v2::types::PhaseKind;
use retaim_proto::bridge::{
    ShadowSession, choose_heuristic_response, rl_index_to_pb_response_with_pv_and_sub,
};
use retaim_proto::client::{
    CreateRoomOptions, DeckPayload, DeleteRoomOutcome, RoomCleanupHandle, RpcTimer, ServerBotClient,
};
use retaim_proto::pb;
use serde_json::json;

use crate::arena::{
    ArenaConfig, ArenaSideConfig, run_arena, run_arena_with_eval, run_arena_with_eval_mt,
};
use crate::checkpoint::{
    PresetConfig, ResolvedModelConfig, SavedArchCfg, evaluate_generalization_suite,
    evaluate_generalization_suite_eval, evaluate_net_with_pool, evaluate_net_with_pool_eval,
    load_meta_net_cfg, load_model_for_inference, resolve_deck_pool,
};
#[cfg(test)]
use crate::inference::warmup_net;
use crate::inference::{
    DirectEvaluator, InferenceServer, SearchEvaluator, TwoTierDirectEvaluator, warmup_native_metal,
};
use crate::model::{
    RetaimNetConfig, read_safetensors_header, read_safetensors_tensor_f32,
    read_safetensors_tensor_i32, safetensors_metadata,
};
use crate::model_v7::{ARCH_V7_NAME, BurnSearchModel, LoadedModel, RetaimNetV7Config};
use crate::model_v9::{ARCH_V9_NAME, MY_DECK_SLOTS, RetaimNetV9Config};
use crate::search_nn::{
    BeliefSearchConfig, MatchEvalCache, OppDeckEvidence, SearchCarryover,
    belief_puct_search_blind_detailed_with_eval_cache_and_carryover, belief_puct_search_detailed,
    belief_puct_search_detailed_masked_with_evidence_eval,
};
use retaim_infer_metal::MetalBatchEvaluator;
use retaim_search::generated_cli;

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

fn parse_search_cfg_with_defaults(
    args: &[String],
    mut cfg: BeliefSearchConfig,
) -> BeliefSearchConfig {
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if generated_cli::SEARCH_VALUE_FLAGS.contains(&flag) {
            let val = args.get(i + 1).map(String::as_str);
            generated_cli::apply_search_flag(&mut cfg, flag, "", val)
                .unwrap_or_else(|e| panic!("retaim-ai: {e}"));
            i += 2;
            continue;
        }
        if generated_cli::SEARCH_BOOL_FLAGS.contains(&flag) {
            generated_cli::apply_search_flag(&mut cfg, flag, "", None)
                .unwrap_or_else(|e| panic!("retaim-ai: {e}"));
        }
        i += 1;
    }
    cfg
}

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

fn validate_cli_flags(cmd: &str, args: &[String], value_flags: &[&str], bool_flags: &[&str]) {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            assert!(
                i + 1 < args.len(),
                "retaim-ai {cmd}: flag `{a}` requires a value"
            );
            i += 2;
        } else if bool_flags.contains(&a) {
            i += 1;
        } else {
            panic!("retaim-ai {cmd}: unknown flag `{a}`");
        }
    }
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

/// Convert days since Unix epoch (1970-01-01) to UTC `(year, month, day)` via
/// Howard Hinnant's civil-from-days algorithm.
pub(crate) fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

fn utc_timestamp_compact() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    format!("{year:04}{month:02}{day:02}-{hour:02}{min:02}{sec:02}")
}

fn summarize_entity(e: &pb::EntityState, include_type: bool) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("def".to_string(), json!(e.definition_id));
    if let Some(val) = e.variable_value {
        obj.insert("val".to_string(), json!(val));
    }
    if include_type {
        obj.insert("type".to_string(), json!(e.r#type));
    }
    serde_json::Value::Object(obj)
}

fn summarize_player_public(p: &pb::PlayerState, reveal_hand: bool) -> serde_json::Value {
    let active_idx = p
        .active_character_id
        .and_then(|aid| p.character.iter().position(|c| c.id == aid));
    let chars: Vec<serde_json::Value> = p
        .character
        .iter()
        .map(|c| {
            let entities: Vec<serde_json::Value> =
                c.entity.iter().map(|e| summarize_entity(e, true)).collect();
            json!({
                "def": c.definition_id,
                "hp": c.health,
                "max_hp": c.max_health,
                "en": c.energy,
                "max_en": c.max_energy,
                "dead": c.defeated,
                "aura": c.aura,
                "entities": entities,
            })
        })
        .collect();
    let summons: Vec<serde_json::Value> = p
        .summon
        .iter()
        .map(|s| summarize_entity(s, false))
        .collect();
    let supports: Vec<serde_json::Value> = p
        .support
        .iter()
        .map(|s| summarize_entity(s, false))
        .collect();
    let combat_statuses: Vec<serde_json::Value> = p
        .combat_status
        .iter()
        .map(|s| summarize_entity(s, false))
        .collect();
    if reveal_hand {
        let hand: Vec<i32> = p.hand_card.iter().map(|c| c.definition_id).collect();
        json!({
            "active": active_idx,
            "chars": chars,
            "dice": p.dice,
            "hand": hand,
            "summons": summons,
            "supports": supports,
            "combat_statuses": combat_statuses,
            "declared_end": p.declared_end,
            "pile_count": p.pile_card.len(),
        })
    } else {
        json!({
            "active": active_idx,
            "chars": chars,
            "dice_count": p.dice.len(),
            "hand_count": p.hand_card.len(),
            "summons": summons,
            "supports": supports,
            "combat_statuses": combat_statuses,
            "declared_end": p.declared_end,
            "pile_count": p.pile_card.len(),
        })
    }
}

fn summarize_pb_state(state: &pb::State, my_who: usize) -> serde_json::Value {
    let opp_who = 1usize.saturating_sub(my_who);
    let my_pub = state
        .player
        .get(my_who)
        .map(|p| summarize_player_public(p, true));
    let opp_pub = state
        .player
        .get(opp_who)
        .map(|p| summarize_player_public(p, false));
    json!({
        "round": state.round_number,
        "phase": state.phase,
        "my_active": my_pub.as_ref().and_then(|v| v.get("active").cloned()).unwrap_or(serde_json::Value::Null),
        "my_chars": my_pub.as_ref().and_then(|v| v.get("chars").cloned()).unwrap_or(json!([])),
        "my_dice": my_pub.as_ref().and_then(|v| v.get("dice").cloned()).unwrap_or(json!([])),
        "my_hand": my_pub.as_ref().and_then(|v| v.get("hand").cloned()).unwrap_or(json!([])),
        "my_summons": my_pub.as_ref().and_then(|v| v.get("summons").cloned()).unwrap_or(json!([])),
        "my_supports": my_pub.as_ref().and_then(|v| v.get("supports").cloned()).unwrap_or(json!([])),
        "my_combat_statuses": my_pub.as_ref().and_then(|v| v.get("combat_statuses").cloned()).unwrap_or(json!([])),
        "my_declared_end": my_pub.as_ref().and_then(|v| v.get("declared_end").cloned()).unwrap_or(json!(false)),
        "my_pile_count": my_pub.as_ref().and_then(|v| v.get("pile_count").cloned()).unwrap_or(json!(0)),
        "opp_active": opp_pub.as_ref().and_then(|v| v.get("active").cloned()).unwrap_or(serde_json::Value::Null),
        "opp_chars": opp_pub.as_ref().and_then(|v| v.get("chars").cloned()).unwrap_or(json!([])),
        "opp_dice_count": opp_pub.as_ref().and_then(|v| v.get("dice_count").cloned()).unwrap_or(json!(0)),
        "opp_hand_count": opp_pub.as_ref().and_then(|v| v.get("hand_count").cloned()).unwrap_or(json!(0)),
        "opp_summons": opp_pub.as_ref().and_then(|v| v.get("summons").cloned()).unwrap_or(json!([])),
        "opp_supports": opp_pub.as_ref().and_then(|v| v.get("supports").cloned()).unwrap_or(json!([])),
        "opp_combat_statuses": opp_pub.as_ref().and_then(|v| v.get("combat_statuses").cloned()).unwrap_or(json!([])),
        "opp_declared_end": opp_pub.as_ref().and_then(|v| v.get("declared_end").cloned()).unwrap_or(json!(false)),
        "opp_pile_count": opp_pub.as_ref().and_then(|v| v.get("pile_count").cloned()).unwrap_or(json!(0)),
    })
}

fn save_official_game_log(
    client: &ServerBotClient,
    log_dir: &Path,
    stem: &str,
) -> Option<(PathBuf, String)> {
    if let Err(e) = fs::create_dir_all(log_dir) {
        println!(
            "[RetaimAI] Warning: failed to create log dir {}: {e}",
            log_dir.display()
        );
        let _ = std::io::stdout().flush();
        return None;
    }
    let out_path = log_dir.join(format!("{stem}.json"));
    let res = match client.fetch_game_log() {
        Ok(body) => {
            let bytes = body.len();
            if let Err(e) = fs::write(&out_path, &body) {
                println!(
                    "[RetaimAI] Warning: failed to write game log {}: {e}",
                    out_path.display()
                );
            } else {
                println!(
                    "[RetaimAI] Saved official game log -> {} ({bytes} bytes)",
                    out_path.display()
                );
            }
            Some((out_path, body))
        }
        Err(e) => {
            println!(
                "[RetaimAI] Warning: failed to fetch official gameLog for room {}: {e}",
                client.room_id()
            );
            None
        }
    };
    let _ = std::io::stdout().flush();
    res
}

fn format_candidate_pv(c: &crate::search_nn::SearchCandidate) -> Vec<serde_json::Value> {
    (0..c.pv_len as usize)
        .map(|k| {
            let idx = c.pv_actions[k] as usize;
            let action = Action::from_index(idx, false)
                .map(|a| format!("{a:?}"))
                .unwrap_or_else(|| format!("idx={idx}"));
            json!({
                "actor": c.pv_actors[k],
                "idx": idx,
                "action": action,
            })
        })
        .collect()
}

fn parse_checkpoint_update(ckpt: Option<&str>) -> Option<u32> {
    let s = ckpt?;
    let stem = s
        .strip_suffix(".ema.safetensors")
        .or_else(|| s.strip_suffix(".safetensors"))
        .or_else(|| s.strip_suffix(".bpk"))
        .or_else(|| s.strip_suffix(".mpk"))
        .unwrap_or(s);
    if let Some(pos) = stem.rfind("_u")
        && let Ok(n) = stem[pos + 2..].parse::<u32>()
    {
        return Some(n);
    }
    let state_path = format!("{stem}.state.json");
    if let Ok(text) = fs::read_to_string(state_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(n) = val.get("update").and_then(serde_json::Value::as_u64)
    {
        return Some(n as u32);
    }
    None
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn count_alive_chars(state: &pb::State, who: usize) -> Option<usize> {
    let p = state.player.get(who)?;
    if p.character.is_empty() {
        return None;
    }
    Some(p.character.iter().filter(|c| !c.defeated).count())
}

struct MatchThoughtLogger {
    log_dir: Option<PathBuf>,
    stem: String,
    writer: Option<BufWriter<File>>,
    started: bool,
    failed: bool,
    total_elapsed_ms: u64,
    rpc_logged: usize,
    mask_drift_count: usize,
    last_round: i32,
    opp_chars: Vec<i32>,
    prev_best_q: Option<f32>,
    prev_v_pub: Option<f32>,
    max_q_drop: f32,
    max_q_drop_rpc: Option<usize>,
    max_true_v_drop: f32,
    max_true_v_drop_rpc: Option<usize>,
    min_v_pub: f32,
    max_v_pub: f32,
    v_pub_r4_end: Option<f32>,
    v_pub_r5_start: Option<f32>,
    qv_gap_p1_sum: f64,
    qv_gap_p1_cnt: u32,
    qv_gap_p3_sum: f64,
    qv_gap_p3_cnt: u32,
    deadline_hits: usize,
    total_sims: usize,
    total_cache_hits: u64,
    total_gpu_evals: u64,
    total_gpu_ms: u64,
    total_leaf_depth_sum: u64,
    opp_unseen_appended: u64,
    def_vetoed_total: u64,
    na_st_mpc_fired_total: u64,
    min_timer_current: f64,
    select_prompt_count: usize,
    r1_first_end_who: Option<usize>,
    last_my_alive: Option<usize>,
    last_opp_alive: Option<usize>,
    prev_opp_seen: std::collections::HashMap<u32, u8>,
}

impl MatchThoughtLogger {
    fn new(log_dir: Option<&Path>, room_id: i64) -> Self {
        let ts = utc_timestamp_compact();
        Self {
            log_dir: log_dir.map(Path::to_path_buf),
            stem: format!("{ts}_room{room_id}"),
            writer: None,
            started: false,
            failed: false,
            total_elapsed_ms: 0,
            rpc_logged: 0,
            mask_drift_count: 0,
            last_round: 0,
            opp_chars: Vec::new(),
            prev_best_q: None,
            prev_v_pub: None,
            max_q_drop: 0.0,
            max_q_drop_rpc: None,
            max_true_v_drop: 0.0,
            max_true_v_drop_rpc: None,
            min_v_pub: f32::INFINITY,
            max_v_pub: f32::NEG_INFINITY,
            v_pub_r4_end: None,
            v_pub_r5_start: None,
            qv_gap_p1_sum: 0.0,
            qv_gap_p1_cnt: 0,
            qv_gap_p3_sum: 0.0,
            qv_gap_p3_cnt: 0,
            deadline_hits: 0,
            total_sims: 0,
            total_cache_hits: 0,
            total_gpu_evals: 0,
            total_gpu_ms: 0,
            total_leaf_depth_sum: 0,
            opp_unseen_appended: 0,
            def_vetoed_total: 0,
            na_st_mpc_fired_total: 0,
            min_timer_current: f64::INFINITY,
            select_prompt_count: 0,
            r1_first_end_who: None,
            last_my_alive: None,
            last_opp_alive: None,
            prev_opp_seen: std::collections::HashMap::new(),
        }
    }

    fn diff_opp_newly_revealed(&mut self, cur_seen: &[(u32, u8)]) -> Vec<u32> {
        let mut revealed = Vec::new();
        for &(oid, cnt) in cur_seen {
            let prev = self.prev_opp_seen.get(&oid).copied().unwrap_or(0);
            if cnt > prev {
                for _ in prev..cnt {
                    revealed.push(oid);
                }
                self.prev_opp_seen.insert(oid, cnt);
            }
        }
        revealed
    }

    fn observe_notification_state(&mut self, state: &pb::State, my_who: usize) {
        let round = state.round_number;
        if round > self.last_round {
            self.last_round = round;
        }
        let opp_who = 1usize.saturating_sub(my_who);
        if let Some(a) = count_alive_chars(state, my_who) {
            self.last_my_alive = Some(a);
        }
        if let Some(a) = count_alive_chars(state, opp_who) {
            self.last_opp_alive = Some(a);
        }
        if self.r1_first_end_who.is_none()
            && round == 1
            && let (Some(mp), Some(op)) = (state.player.get(my_who), state.player.get(opp_who))
        {
            if mp.declared_end && !op.declared_end {
                self.r1_first_end_who = Some(my_who);
            } else if op.declared_end && !mp.declared_end {
                self.r1_first_end_who = Some(opp_who);
            }
        }
        if self.opp_chars.is_empty()
            && let Some(opp) = state.player.get(opp_who)
            && !opp.character.is_empty()
        {
            self.opp_chars = opp.character.iter().map(|c| c.definition_id).collect();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rpc_stats(
        &mut self,
        rpc: usize,
        round: i32,
        phase: i32,
        elapsed_ms: u64,
        mask_drift: bool,
        state: &pb::State,
        my_who: usize,
        v_pub: Option<f32>,
        best_q: Option<f32>,
        timer: Option<RpcTimer>,
        is_select_prompt: bool,
        search_dec: Option<&crate::search_nn::SearchDecision>,
    ) -> Option<f32> {
        self.total_elapsed_ms = self.total_elapsed_ms.saturating_add(elapsed_ms);
        self.rpc_logged += 1;
        if mask_drift {
            self.mask_drift_count += 1;
        }
        if is_select_prompt {
            self.select_prompt_count += 1;
        }
        if round > self.last_round {
            self.last_round = round;
        }
        if let Some(t) = timer
            && t.current.is_finite()
            && t.current < self.min_timer_current
        {
            self.min_timer_current = t.current;
        }
        let opp_who = 1usize.saturating_sub(my_who);
        self.last_my_alive = count_alive_chars(state, my_who);
        self.last_opp_alive = count_alive_chars(state, opp_who);
        if self.r1_first_end_who.is_none()
            && round == 1
            && let (Some(mp), Some(op)) = (state.player.get(my_who), state.player.get(opp_who))
        {
            if mp.declared_end && !op.declared_end {
                self.r1_first_end_who = Some(my_who);
            } else if op.declared_end && !mp.declared_end {
                self.r1_first_end_who = Some(opp_who);
            }
        }
        if self.opp_chars.is_empty()
            && let Some(opp) = state.player.get(opp_who)
            && !opp.character.is_empty()
        {
            self.opp_chars = opp.character.iter().map(|c| c.definition_id).collect();
        }
        let mut prev_v_minus_curr_v = None;
        if let Some(vp) = v_pub
            && vp.is_finite()
        {
            if vp < self.min_v_pub {
                self.min_v_pub = vp;
            }
            if vp > self.max_v_pub {
                self.max_v_pub = vp;
            }
            if round == 4 {
                self.v_pub_r4_end = Some(vp);
            } else if round == 5 && self.v_pub_r5_start.is_none() {
                self.v_pub_r5_start = Some(vp);
            }
            if let Some(pv) = self.prev_v_pub {
                let vdrop = pv - vp;
                prev_v_minus_curr_v = Some(vdrop);
                if vdrop > self.max_true_v_drop {
                    self.max_true_v_drop = vdrop;
                    self.max_true_v_drop_rpc = Some(rpc);
                }
            }
            self.prev_v_pub = Some(vp);
        }
        if let Some(q) = best_q
            && q.is_finite()
        {
            if let Some(prev) = self.prev_best_q {
                let drop = prev - q;
                if drop > self.max_q_drop {
                    self.max_q_drop = drop;
                    self.max_q_drop_rpc = Some(rpc);
                }
            }
            self.prev_best_q = Some(q);
        }
        if let (Some(vp), Some(q)) = (v_pub, best_q)
            && vp.is_finite()
            && q.is_finite()
        {
            let gap = (q - vp) as f64;
            if phase == 1 {
                self.qv_gap_p1_sum += gap;
                self.qv_gap_p1_cnt += 1;
            } else if phase == 3 {
                self.qv_gap_p3_sum += gap;
                self.qv_gap_p3_cnt += 1;
            }
        }
        if let Some(dec) = search_dec {
            self.total_sims = self.total_sims.saturating_add(dec.sims_used);
            self.total_cache_hits = self
                .total_cache_hits
                .saturating_add(dec.stats.cache_hits as u64);
            self.total_gpu_evals = self
                .total_gpu_evals
                .saturating_add(dec.stats.gpu_evals as u64);
            self.total_gpu_ms = self.total_gpu_ms.saturating_add(dec.stats.gpu_ms as u64);
            self.total_leaf_depth_sum = self
                .total_leaf_depth_sum
                .saturating_add(dec.stats.leaf_depth_sum as u64);
            self.opp_unseen_appended = self
                .opp_unseen_appended
                .saturating_add(dec.stats.opp_unseen_appended as u64);
            self.def_vetoed_total = self
                .def_vetoed_total
                .saturating_add(dec.stats.def_vetoed_cnt as u64);
            self.na_st_mpc_fired_total = self
                .na_st_mpc_fired_total
                .saturating_add(dec.stats.na_st_mpc_fired as u64);
            if dec.stats.stop_reason == "deadline" {
                self.deadline_hits += 1;
            }
        }
        prev_v_minus_curr_v
    }

    fn ensure_open(&mut self) -> Option<&mut BufWriter<File>> {
        if self.failed {
            return None;
        }
        if self.writer.is_none() {
            let dir = self.log_dir.as_ref()?;
            if let Err(e) = fs::create_dir_all(dir) {
                println!(
                    "[RetaimAI] Warning: failed to create log dir {}: {e}",
                    dir.display()
                );
                let _ = std::io::stdout().flush();
                self.failed = true;
                return None;
            }
            let path = dir.join(format!("{}.think.jsonl", self.stem));
            match File::create(&path) {
                Ok(f) => {
                    self.writer = Some(BufWriter::new(f));
                }
                Err(e) => {
                    println!(
                        "[RetaimAI] Warning: failed to create thought log {}: {e}",
                        path.display()
                    );
                    let _ = std::io::stdout().flush();
                    self.failed = true;
                    return None;
                }
            }
        }
        self.writer.as_mut()
    }

    fn write_json(&mut self, value: &serde_json::Value) {
        if let Some(w) = self.ensure_open() {
            if serde_json::to_writer(&mut *w, value).is_ok() && w.write_all(b"\n").is_ok() {
                let _ = w.flush();
            } else {
                self.failed = true;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_started(
        &mut self,
        room_id: i64,
        my_who: usize,
        name: &str,
        server: &str,
        deck: &DeckPayload,
        search_cfg: Option<&BeliefSearchConfig>,
        checkpoint: Option<&str>,
        checkpoint_arch_override: Option<&str>,
        checkpoint_update_override: Option<u64>,
        deck_source: Option<&str>,
        tag: Option<&str>,
    ) {
        if self.started || self.log_dir.is_none() {
            return;
        }
        self.started = true;
        let search_json = search_cfg.map(|sc| {
            json!({
                "num_worlds": sc.num_worlds,
                "sims_per_world": sc.sims_per_world,
                "max_considered_actions": sc.max_considered_actions,
                "c_puct": sc.c_puct,
                "deadline_ms": sc.deadline_ms,
                "use_opp_oracle_leaf": sc.use_opp_oracle_leaf,
                "ood_tail_threshold": sc.ood_tail_threshold,
                "root_min_keep": sc.root_min_keep,
                "opp_burst_tilt": sc.opp_burst_tilt,
                "opp_tech_floor": sc.opp_tech_floor,
                "adaptive_budget": sc.adaptive_budget,
                "meucci_ep": sc.meucci_ep,
                "rpo_mcts": sc.rpo_mcts,
                "dro_beta": sc.dro_beta,
                "mg_round_cutoff": sc.mg_round_cutoff,
                "na_st_mpc_rho": sc.na_st_mpc_rho,
                "quantal_eps_pool": sc.quantal_eps_pool,
                "mps_prior_weight": sc.mps_prior_weight,
                "mps_prior_path": sc.mps_prior_path,
                "public_obs_merge": sc.public_obs_merge,
                "stratified_roll_crn": sc.stratified_roll_crn,
                "use_sym_oracle_leaf": sc.use_sym_oracle_leaf,
            })
        });
        let checkpoint_arch = checkpoint_arch_override
            .map(str::to_string)
            .or_else(|| {
                checkpoint
                    .map(std::path::Path::new)
                    .filter(|p| p.exists())
                    .and_then(|p| crate::model::read_safetensors_header(p).ok())
                    .and_then(|hdr| crate::model::safetensors_metadata(&hdr).remove("arch"))
            })
            .unwrap_or_else(|| retaim_env::ARCH_NAME.to_string());
        let checkpoint_update = checkpoint_update_override
            .or_else(|| parse_checkpoint_update(checkpoint).map(u64::from));
        let mut rec = json!({
            "type": "match_start",
            "room_id": room_id,
            "timestamp": utc_timestamp_compact(),
            "my_who": my_who,
            "name": name,
            "server": server,
            "arch": checkpoint_arch,
            "retaim_commit": retaim_build_info::git_sha(),
            "built_at_utc": retaim_build_info::build_utc(),
            "vocab_hash": format!("{:#018x}", retaim_core::encoder::VOCAB_HASH),
            "checkpoint": checkpoint,
            "checkpoint_update": checkpoint_update,
            "upstream_commit": retaim_core::v2::generated::meta::UPSTREAM_COMMIT,
            "deck": deck,
            "search": search_json,
        });
        if let Some(ds) = deck_source {
            rec["deck_source"] = json!(ds);
        }
        if let Some(t) = tag {
            rec["tag"] = json!(t);
        }
        self.write_json(&rec);
    }

    fn finish(
        &mut self,
        room_id: i64,
        my_who: Option<usize>,
        winner: Option<i32>,
        outcome: &str,
        rpc_count: usize,
    ) {
        if !self.started {
            return;
        }
        let avg_elapsed_ms = (self.rpc_logged > 0)
            .then_some((self.total_elapsed_ms as f64) / (self.rpc_logged as f64));
        let end_reason = match (outcome, self.last_my_alive, self.last_opp_alive) {
            ("WIN", _, Some(0)) | ("LOSS", Some(0), _) => "normal",
            ("WIN", _, Some(_)) | ("LOSS", Some(_), _) => "concede",
            ("DRAW", _, _) => "normal",
            _ => "unknown",
        };
        let mean_leaf_depth = (self.total_sims > 0)
            .then_some((self.total_leaf_depth_sum as f64) / (self.total_sims as f64));
        let mean_qv_gap_p1 =
            (self.qv_gap_p1_cnt > 0).then_some(self.qv_gap_p1_sum / (self.qv_gap_p1_cnt as f64));
        let mean_qv_gap_p3 =
            (self.qv_gap_p3_cnt > 0).then_some(self.qv_gap_p3_sum / (self.qv_gap_p3_cnt as f64));
        let rec = json!({
            "type": "match_end",
            "room_id": room_id,
            "my_who": my_who,
            "winner": winner,
            "outcome": outcome,
            "end_reason": end_reason,
            "my_alive_chars": self.last_my_alive,
            "opp_alive_chars": self.last_opp_alive,
            "r1_first_end_who": self.r1_first_end_who,
            "rpc_count": rpc_count,
            "opp_chars": self.opp_chars,
            "final_round": self.last_round,
            "avg_elapsed_ms": avg_elapsed_ms,
            "mask_drift_count": self.mask_drift_count,
            "max_q_drop": self.max_q_drop,
            "max_q_drop_rpc": self.max_q_drop_rpc,
            "max_true_v_drop": self.max_true_v_drop,
            "max_true_v_drop_rpc": self.max_true_v_drop_rpc,
            "min_v_pub": self.min_v_pub.is_finite().then_some(self.min_v_pub),
            "max_v_pub": self.max_v_pub.is_finite().then_some(self.max_v_pub),
            "v_pub_r4_end": self.v_pub_r4_end,
            "v_pub_r5_start": self.v_pub_r5_start,
            "mean_qv_gap_p1": mean_qv_gap_p1,
            "mean_qv_gap_p3": mean_qv_gap_p3,
            "deadline_hits": self.deadline_hits,
            "total_sims": self.total_sims,
            "total_cache_hits": self.total_cache_hits,
            "total_gpu_evals": self.total_gpu_evals,
            "total_gpu_ms": self.total_gpu_ms,
            "mean_leaf_depth": mean_leaf_depth,
            "opp_unseen_appended": self.opp_unseen_appended,
            "def_vetoed_total": self.def_vetoed_total,
            "na_st_mpc_fired_total": self.na_st_mpc_fired_total,
            "min_timer_current": self.min_timer_current.is_finite().then_some(self.min_timer_current),
            "select_prompt_count": self.select_prompt_count,
        });
        self.write_json(&rec);
    }
}

/// Compute an adaptive per-move wall-clock search budget from remaining bank time,
/// game phase, round number, and legal action branching factor.
fn compute_adaptive_move_cap(
    timer: RpcTimer,
    phase: PhaseKind,
    round: u16,
    legal_count: usize,
) -> Duration {
    let base_secs: f64 = if timer.current.is_finite() {
        if timer.current < 15.0 {
            1.2
        } else if timer.current < 30.0 {
            2.5
        } else if timer.current < 50.0 {
            4.5
        } else {
            7.0
        }
    } else {
        5.0
    };
    let phase_mul = match phase {
        PhaseKind::Roll | PhaseKind::InitHands => 0.45,
        PhaseKind::InitActives => 0.55,
        PhaseKind::Action if round >= 2 => 1.2,
        _ => 1.0,
    };
    let branch_mul = if legal_count <= 2 { 0.5 } else { 1.0 };
    let cap_secs = (base_secs * phase_mul * branch_mul).clamp(0.4, 9.0);
    timer
        .safe_budget(2.5)
        .min(Duration::from_secs_f64(cap_secs))
}

#[cfg(test)]
fn warmup_inference_net<M: BurnSearchModel>(net: &M, device: &Device) {
    warmup_net(net, device);
}

pub(crate) struct LiveRoomConfig<'a> {
    pub server_url: &'a str,
    pub room_id: Option<i64>,
    pub name: &'a str,
    pub deck: &'a DeckPayload,
    pub search_cfg: Option<BeliefSearchConfig>,
    pub checkpoint: Option<&'a str>,
    pub checkpoint_arch: Option<&'a str>,
    pub checkpoint_update: Option<u64>,
    pub deck_source: Option<&'a str>,
    pub tag: Option<&'a str>,
    pub is_private: bool,
    pub log_dir: Option<&'a Path>,
    pub match_no: usize,
    pub log_prefix: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatchOutcome {
    Win,
    Loss,
    Draw,
    Unknown,
}

impl MatchOutcome {
    pub const fn from_game_end(my_who: Option<usize>, winner: Option<i32>) -> Self {
        match (my_who, winner) {
            (Some(me), Some(w)) if w == me as i32 => Self::Win,
            (Some(_), Some(_)) => Self::Loss,
            (Some(_), None) => Self::Draw,
            _ => Self::Unknown,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Win => "WIN",
            Self::Loss => "LOSS",
            Self::Draw => "DRAW",
            Self::Unknown => "UNKNOWN",
        }
    }
}

impl std::fmt::Display for MatchOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) struct LiveMatchOutcome {
    pub room_id: Option<i64>,
    pub outcome: MatchOutcome,
    pub my_who: Option<usize>,
    pub rpc_count: usize,
    pub final_round: Option<i32>,
    pub opp_alive_chars: Option<usize>,
    pub saw_conflict_409: bool,
    pub was_in_match: bool,
    pub exit_ok: bool,
    pub game_log_path: Option<PathBuf>,
    pub game_log_json: Option<String>,
    pub error: Option<String>,
}

fn is_conflict_409_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("409 conflict")
        || lower.contains("http 409")
        || lower.contains("status: 409")
        || lower.contains("status=409")
        || lower.contains("status 409")
}

/// Select the first own same-round `Action` entry along the winning candidate's PV for `dice_opt`.
pub(crate) fn extract_same_round_pv_followup(
    search_dec: Option<&retaim_search::search_nn::SearchDecision>,
    chosen_idx: usize,
    my_who: usize,
) -> Option<usize> {
    let dec = search_dec?;
    if dec.top_len == 0 || dec.top_candidates[0].action_idx != chosen_idx {
        return None;
    }
    let c = &dec.top_candidates[0];
    let n = (c.pv_len as usize).min(c.pv_actions.len());
    for k in 0..n {
        if c.pv_actors[k] == my_who as u8 && c.pv_is_same_round_action[k] {
            return Some(c.pv_actions[k] as usize);
        }
    }
    None
}

/// Build the live protobuf response, bypassing `dice_opt` when a proven forced lethal line is
/// active so `auto_selected_dice` matches the verified lethal payment verbatim.
pub(crate) fn build_live_pb_response_with_pv_sub_and_lethal(
    state: &pb::State,
    my_who: usize,
    req: &pb::Request,
    chosen_idx: usize,
    chosen_sub_target: u8,
    pv_followup: Option<usize>,
    used_lethal: bool,
) -> pb::Response {
    if used_lethal
        && let Some(pb::request::Request::Action(act_req)) = req.request.as_ref()
        && let (Some(pm), Some(po)) = (
            state.player.get(my_who & 1),
            state.player.get((my_who & 1) ^ 1),
        )
    {
        if chosen_sub_target != 0 {
            for (i, a) in act_req.action.iter().enumerate() {
                if a.validity == pb::ActionValidity::Valid as i32
                    && retaim_proto::action_map::pb_action_to_rl_index(pm, po, a)
                        == Some(chosen_idx)
                    && retaim_proto::action_map::pb_action_sub_target(pm, po, a)
                        == chosen_sub_target
                {
                    return pb::Response {
                        response: Some(pb::response::Response::Action(pb::ActionResponse {
                            chosen_action_index: i as i32,
                            used_dice: a.auto_selected_dice.clone(),
                        })),
                    };
                }
            }
        }
        let mut first_match: Option<(usize, &pb::Action)> = None;
        for (i, a) in act_req.action.iter().enumerate() {
            if a.validity == pb::ActionValidity::Valid as i32
                && retaim_proto::action_map::pb_action_to_rl_index(pm, po, a) == Some(chosen_idx)
            {
                let is_self_skill = matches!(
                    a.action.as_ref(),
                    Some(pb::action::Action::UseSkill(sk))
                        if !sk.target_ids.is_empty()
                            && sk.target_ids.first().copied() == pm.active_character_id
                );
                if !is_self_skill {
                    return pb::Response {
                        response: Some(pb::response::Response::Action(pb::ActionResponse {
                            chosen_action_index: i as i32,
                            used_dice: a.auto_selected_dice.clone(),
                        })),
                    };
                }
                if first_match.is_none() {
                    first_match = Some((i, a));
                }
            }
        }
        if let Some((i, a)) = first_match {
            return pb::Response {
                response: Some(pb::response::Response::Action(pb::ActionResponse {
                    chosen_action_index: i as i32,
                    used_dice: a.auto_selected_dice.clone(),
                })),
            };
        }
    }
    rl_index_to_pb_response_with_pv_and_sub(
        state,
        my_who,
        req,
        chosen_idx,
        chosen_sub_target,
        pv_followup,
    )
}

/// Shared single-match live room execution used by both `retaim-ai bot` and `retaim-ai koth`.
pub(crate) fn run_live_room_once<E: SearchEvaluator + ?Sized>(
    eval: &E,
    cfg: &LiveRoomConfig<'_>,
    in_match: &AtomicBool,
    shutdown_requested: &AtomicBool,
    on_room_created: impl FnOnce(RoomCleanupHandle, i64),
    on_room_done: impl FnOnce(),
) -> LiveMatchOutcome {
    let pfx = cfg.log_prefix.unwrap_or("");
    let tag_sp = if pfx.is_empty() { "" } else { " " };
    let client = match cfg.room_id {
        Some(rid) => {
            println!(
                "[RetaimAI]{tag_sp}{pfx} Joining room {rid} on {}...",
                cfg.server_url
            );
            let _ = std::io::stdout().flush();
            match ServerBotClient::join_room(cfg.server_url, rid, cfg.name, cfg.deck) {
                Ok(c) => c,
                Err(e) => {
                    return LiveMatchOutcome {
                        room_id: None,
                        outcome: MatchOutcome::Unknown,
                        my_who: None,
                        rpc_count: 0,
                        final_round: None,
                        opp_alive_chars: None,
                        saw_conflict_409: is_conflict_409_error(&e),
                        was_in_match: false,
                        exit_ok: false,
                        game_log_path: None,
                        game_log_json: None,
                        error: Some(e),
                    };
                }
            }
        }
        None => {
            if shutdown_requested.load(Ordering::SeqCst) {
                return LiveMatchOutcome {
                    room_id: None,
                    outcome: MatchOutcome::Unknown,
                    my_who: None,
                    rpc_count: 0,
                    final_round: None,
                    opp_alive_chars: None,
                    saw_conflict_409: false,
                    was_in_match: false,
                    exit_ok: true,
                    game_log_path: None,
                    game_log_json: None,
                    error: None,
                };
            }
            let opts = CreateRoomOptions {
                watchable: Some(!cfg.is_private),
                private: cfg.is_private.then_some(true),
                ..CreateRoomOptions::default()
            };
            match ServerBotClient::create_room_with_options(
                cfg.server_url,
                cfg.name,
                cfg.deck,
                &opts,
            ) {
                Ok((c, rid)) => {
                    on_room_created(c.cleanup_handle(), rid);
                    if shutdown_requested.load(Ordering::SeqCst) {
                        match c.cleanup_handle().delete_if_waiting() {
                            Ok(_) => on_room_done(),
                            Err(e) => {
                                eprintln!(
                                    "[RetaimAI] shutdown after create room #{rid}: delete failed ({e}); keeping handle for retry"
                                );
                            }
                        }
                        return LiveMatchOutcome {
                            room_id: Some(rid),
                            outcome: MatchOutcome::Unknown,
                            my_who: None,
                            rpc_count: 0,
                            final_round: None,
                            opp_alive_chars: None,
                            saw_conflict_409: false,
                            was_in_match: false,
                            exit_ok: true,
                            game_log_path: None,
                            game_log_json: None,
                            error: None,
                        };
                    }
                    let vis = if cfg.is_private {
                        "private, not watchable"
                    } else {
                        "public+watchable"
                    };
                    println!(
                        "[RetaimAI]{tag_sp}{pfx} Match #{}: created room {rid} ({vis}) on {}, waiting for opponent...",
                        cfg.match_no, cfg.server_url
                    );
                    let _ = std::io::stdout().flush();
                    c
                }
                Err(e) => {
                    return LiveMatchOutcome {
                        room_id: None,
                        outcome: MatchOutcome::Unknown,
                        my_who: None,
                        rpc_count: 0,
                        final_round: None,
                        opp_alive_chars: None,
                        saw_conflict_409: is_conflict_409_error(&e),
                        was_in_match: false,
                        exit_ok: false,
                        game_log_path: None,
                        game_log_json: None,
                        error: Some(e),
                    };
                }
            }
        }
    };

    in_match.store(false, Ordering::SeqCst);
    let mut rpc_count = 0usize;
    let last_my_who = std::cell::Cell::new(None::<usize>);
    let last_round = std::cell::Cell::new(None::<i32>);
    let session = std::cell::RefCell::new(ShadowSession::new(0, Some(cfg.deck.clone())));
    let fallback_my_deck_ids = crate::stdio_bot::build_fallback_my_deck_ids(Some(cfg.deck));
    let match_eval_cache = std::cell::RefCell::new(MatchEvalCache::with_capacity(2048));
    let search_carryover = std::cell::RefCell::new(SearchCarryover::default());
    let match_room_guard: std::cell::RefCell<Option<retaim_search::evaluator::InMatchRoomGuard>> =
        std::cell::RefCell::new(None);
    let logger = std::cell::RefCell::new(MatchThoughtLogger::new(cfg.log_dir, client.room_id()));
    let cur_room_id = client.room_id();
    let match_res = client.run_match_full_stoppable(
        || shutdown_requested.load(Ordering::SeqCst) && !in_match.load(Ordering::SeqCst),
        |state, my_who, req, timer| {
            in_match.store(true, Ordering::SeqCst);
            if match_room_guard.borrow().is_none() {
                *match_room_guard.borrow_mut() = eval.enter_match_room();
            }
            last_my_who.set(Some(my_who));
            last_round.set(Some(state.round_number));
            logger.borrow_mut().ensure_started(
                cur_room_id,
                my_who,
                cfg.name,
                cfg.server_url,
                cfg.deck,
                cfg.search_cfg.as_ref(),
                cfg.checkpoint,
                cfg.checkpoint_arch,
                cfg.checkpoint_update,
                cfg.deck_source,
                cfg.tag,
            );
            let t0 = Instant::now();
            rpc_count += 1;
            session.borrow_mut().set_my_who(my_who);
            let view = session
                .borrow()
                .prepare_decision_with_schema(state, req, eval.schema_version());
            let is_select_card_prompt = matches!(
                req.request.as_ref(),
                Some(retaim_proto::pb::request::Request::SelectCard(_))
            );
            let is_select_option_prompt = matches!(
                req.request.as_ref(),
                Some(retaim_proto::pb::request::Request::SelectOption(_))
            );
            let is_select_prompt = is_select_card_prompt || is_select_option_prompt;
            let mask_drift = !is_select_prompt
                && view.shadow_game.is_some()
                && view.shadow_mask_bits != view.mask_bits;
            if mask_drift {
                println!(
                    "[mask-drift]{tag_sp}{pfx} RPC #{rpc_count:03} shadow={:#x} pb={:#x}",
                    view.shadow_mask_bits, view.mask_bits
                );
            }
            let bool_mask = view.mask_bool;
            let any_valid = view.mask_bits != 0;
            let mut search_dec = None;
            let mut policy_top: Vec<(usize, f32)> = Vec::new();
            let ts_start_ms = unix_now_ms();
            let mut rpc_cap_ms: Option<u64> = None;
            let mut last_opp_seen_snapshot: Vec<(u32, u8)> = Vec::new();
            let mut select_fallback_reason: &'static str = "none";
            let chosen_idx = if any_valid {
                let search_choice = cfg.search_cfg.as_ref().cloned().and_then(|scfg| {
                    let Some(shadow) = view.shadow_game.as_ref() else {
                        if is_select_prompt {
                            select_fallback_reason = "no_shadow";
                        }
                        return None;
                    };
                    if is_select_prompt && view.shadow_mask_bits != view.mask_bits {
                        select_fallback_reason = "mask_mismatch";
                        return None;
                    }
                    if is_select_card_prompt {
                        if !matches!(
                            shadow.state.waiting,
                            retaim_core::v2::state::WaitingV2::SelectCard { .. }
                        ) || shadow.stack.pending_request.is_none()
                        {
                            select_fallback_reason = "no_pending_req";
                            return None;
                        }
                    } else if is_select_option_prompt {
                        if !matches!(
                            shadow.state.waiting,
                            retaim_core::v2::state::WaitingV2::SelectOption { .. }
                        ) || shadow.stack.pending_request.is_none()
                        {
                            select_fallback_reason = "no_pending_req";
                            return None;
                        }
                    } else if matches!(
                        shadow.state.waiting,
                        retaim_core::v2::state::WaitingV2::SelectCard { .. }
                            | retaim_core::v2::state::WaitingV2::SelectOption { .. }
                    ) {
                        return None;
                    }
                    let legal_count = view.mask_bits.count_ones() as usize;
                    let cap_dur = timer
                        .map(|t| {
                            compute_adaptive_move_cap(
                                t,
                                shadow.state.phase,
                                shadow.state.round,
                                legal_count,
                            )
                        })
                        .or_else(|| scfg.deadline_ms.map(Duration::from_millis));
                    rpc_cap_ms = cap_dur.map(|d| d.as_millis() as u64);
                    let deadline = cap_dur.map(|d| Instant::now() + d);
                    let (seen_initial_counts, hidden_initial_removed) =
                        session.borrow().opp_seen_initial_counts();
                    last_opp_seen_snapshot.clone_from(&seen_initial_counts);
                    let known_hand_slots = session.borrow().opp_known_hand_slots(state);
                    let min_known_dice = session.borrow().opp_min_known_dice(state);
                    let legend_hint = session.borrow().opp_legend_hint(state);
                    let opp_evidence = OppDeckEvidence {
                        seen_initial_counts,
                        hidden_initial_removed,
                        known_hand_slots,
                        min_known_dice,
                        legend_hint,
                    };
                    let dec = belief_puct_search_blind_detailed_with_eval_cache_and_carryover(
                        &REGISTRY_V2,
                        shadow,
                        eval,
                        scfg,
                        (rpc_count as u32).wrapping_mul(997).wrapping_add(13),
                        deadline,
                        Some(view.mask_bits),
                        Some(&opp_evidence),
                        Some(&mut *match_eval_cache.borrow_mut()),
                        Some(&mut *search_carryover.borrow_mut()),
                    );
                    if dec.top_len > 0
                        && dec.action_idx < ACTION_SPACE_SIZE
                        && bool_mask[dec.action_idx]
                    {
                        search_dec = Some(dec);
                        Some(dec.action_idx)
                    } else {
                        None
                    }
                });

                if let Some(idx) = search_choice {
                    idx
                } else {
                    let mut mask_f32 = [0.0f32; ACTION_SPACE_SIZE];
                    for (dst, &ok) in mask_f32.iter_mut().zip(bool_mask.iter()) {
                        *dst = if ok { 1.0 } else { 0.0 };
                    }
                    let md_buf = if let Some(shadow) = view.shadow_game.as_ref() {
                        let mut buf = [0i32; MY_DECK_SLOTS];
                        retaim_core::encoder::encode_my_deck_ids(shadow, &mut buf);
                        buf
                    } else {
                        fallback_my_deck_ids
                    };
                    let (lp_vec, _val) = eval.eval_policy_and_value_deck(
                        view.actor_obs.as_slice(),
                        view.token_ids.as_slice(),
                        view.char_equip_ids.as_slice(),
                        Some(md_buf.as_slice()),
                        mask_f32.as_slice(),
                    );
                    let best = checkpoint::argmax_masked(&lp_vec, &mask_f32);
                    let max_lp = lp_vec
                        .iter()
                        .zip(mask_f32.iter())
                        .filter(|&(_, &m)| m > 0.5)
                        .map(|(&lp, _)| lp)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let sum_exp: f32 = lp_vec
                        .iter()
                        .zip(mask_f32.iter())
                        .filter(|&(_, &m)| m > 0.5)
                        .map(|(&lp, _)| {
                            if lp.is_finite() && max_lp.is_finite() {
                                (lp - max_lp).exp()
                            } else {
                                0.0
                            }
                        })
                        .sum();
                    let mut legal_probs: Vec<(usize, f32)> = lp_vec
                        .iter()
                        .zip(mask_f32.iter())
                        .enumerate()
                        .filter(|&(_, (_, &m))| m > 0.5)
                        .map(|(i, (&lp, _))| {
                            let p = if sum_exp.is_finite()
                                && sum_exp > 0.0
                                && lp.is_finite()
                                && max_lp.is_finite()
                            {
                                (lp - max_lp).exp() / sum_exp
                            } else {
                                0.0
                            };
                            (i, p)
                        })
                        .collect();
                    legal_probs.sort_by(|a, b| {
                        (b.0 == best)
                            .cmp(&(a.0 == best))
                            .then_with(|| b.1.total_cmp(&a.1))
                    });
                    legal_probs.truncate(crate::search_nn::MAX_REPORTED_CANDIDATES);
                    policy_top = legal_probs;
                    best
                }
            } else {
                999
            };

            let elapsed_ms = t0.elapsed().as_millis();
            let is_choose = matches!(
                req.request.as_ref(),
                Some(retaim_proto::pb::request::Request::ChooseActive(_))
            );
            let act_desc = Action::from_index(chosen_idx, is_choose)
                .map(|a| format!("{a:?}"))
                .unwrap_or_else(|| format!("idx={chosen_idx}"));
            let (mode, v_pub_json, best_q_json, sims_used, nodes_used, top_cands_json) =
                match search_dec {
                    Some(dec) if dec.used_lethal => {
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} RPC #{rpc_count:03} | {act_desc} | LETHAL ({elapsed_ms}ms)"
                        );
                        let cands: Vec<serde_json::Value> = dec.top_candidates[..dec.top_len]
                            .iter()
                            .map(|c| {
                                let desc = Action::from_index(c.action_idx, is_choose)
                                    .map(|a| format!("{a:?}"))
                                    .unwrap_or_else(|| format!("idx={}", c.action_idx));
                                json!({
                                    "idx": c.action_idx,
                                    "action": desc,
                                    "visits": c.visits,
                                    "q": c.q,
                                    "prior": c.prior,
                                    "pv": format_candidate_pv(c),
                                })
                            })
                            .collect();
                        (
                            "lethal",
                            json!(dec.root_v_pub),
                            json!(dec.best_q),
                            dec.sims_used,
                            dec.unique_evals,
                            json!(cands),
                        )
                    }
                    Some(dec) if dec.unique_evals == 0 && !dec.used_lethal => {
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} RPC #{rpc_count:03} | {act_desc} | forced ({elapsed_ms}ms)"
                        );
                        (
                            "forced",
                            serde_json::Value::Null,
                            serde_json::Value::Null,
                            0usize,
                            0usize,
                            json!([]),
                        )
                    }
                    Some(dec) => {
                        let wp = ((dec.root_v_pub + 1.0) * 50.0).clamp(0.0, 100.0);
                        let runner_up = if dec.top_len >= 2 {
                            let c2 = &dec.top_candidates[1];
                            let desc2 = Action::from_index(c2.action_idx, is_choose)
                                .map(|a| format!("{a:?}"))
                                .unwrap_or_else(|| format!("idx={}", c2.action_idx));
                            format!(" | #2: {desc2} (Q={:+.2}, v={})", c2.q, c2.visits)
                        } else {
                            String::new()
                        };
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} RPC #{rpc_count:03} | {act_desc} | SO-ISMCTS({} sims, {} nodes, {elapsed_ms}ms) | V_pub={:+.2} (win~{wp:.0}%) Q={:+.2}{runner_up}",
                            dec.sims_used, dec.unique_evals, dec.root_v_pub, dec.best_q
                        );
                        let cands: Vec<serde_json::Value> = dec.top_candidates[..dec.top_len]
                            .iter()
                            .map(|c| {
                                let desc = Action::from_index(c.action_idx, is_choose)
                                    .map(|a| format!("{a:?}"))
                                    .unwrap_or_else(|| format!("idx={}", c.action_idx));
                                json!({
                                    "idx": c.action_idx,
                                    "action": desc,
                                    "visits": c.visits,
                                    "q": c.q,
                                    "prior": c.prior,
                                    "pv": format_candidate_pv(c),
                                })
                            })
                            .collect();
                        (
                            "so_ismcts",
                            json!(dec.root_v_pub),
                            json!(dec.best_q),
                            dec.sims_used,
                            dec.unique_evals,
                            json!(cands),
                        )
                    }
                    None => {
                        let (mode_str, tag) = if is_select_prompt {
                            ("policy_select", " (select-prompt)")
                        } else if cfg.search_cfg.is_some() && any_valid {
                            ("policy_fallback", " [shadow-fallback]")
                        } else {
                            ("policy", "")
                        };
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} RPC #{rpc_count:03} | {act_desc} | policy ({elapsed_ms}ms){tag}"
                        );
                        let cands: Vec<serde_json::Value> = policy_top
                            .iter()
                            .map(|&(idx, prob)| {
                                let desc = Action::from_index(idx, is_choose)
                                    .map(|a| format!("{a:?}"))
                                    .unwrap_or_else(|| format!("idx={idx}"));
                                json!({
                                    "idx": idx,
                                    "action": desc,
                                    "visits": 0,
                                    "q": serde_json::Value::Null,
                                    "prior": prob,
                                })
                            })
                            .collect();
                        (
                            mode_str,
                            serde_json::Value::Null,
                            serde_json::Value::Null,
                            0usize,
                            0usize,
                            json!(cands),
                        )
                    }
                };
            let _ = std::io::stdout().flush();

            if cfg.log_dir.is_some() {
                let ts_end_ms = unix_now_ms();
                let mut lg = logger.borrow_mut();
                let eval_dec = search_dec.filter(|d| d.unique_evals > 0 || d.used_lethal);
                let prev_v_minus_curr_v = lg.record_rpc_stats(
                    rpc_count,
                    state.round_number,
                    state.phase,
                    elapsed_ms as u64,
                    mask_drift,
                    state,
                    my_who,
                    eval_dec.map(|d| d.root_v_pub),
                    eval_dec.map(|d| d.best_q),
                    timer,
                    is_select_prompt,
                    search_dec.as_ref(),
                );
                if last_opp_seen_snapshot.is_empty() {
                    last_opp_seen_snapshot = session.borrow().opp_seen_initial_counts().0;
                }
                let opp_newly_revealed = lg.diff_opp_newly_revealed(&last_opp_seen_snapshot);
                let q_minus_v = eval_dec.map(|d| d.best_q - d.root_v_pub);
                let search_stats_json = search_dec.as_ref().map(|d| {
                    let s = &d.stats;
                    json!({
                        "stop_reason": s.stop_reason,
                        "gpu_ms": s.gpu_ms,
                        "cache_hits": s.cache_hits,
                        "batch_dedup_hits": s.batch_dedup_hits,
                        "gpu_evals": s.gpu_evals,
                        "padded_evals": s.padded_evals,
                        "terminal_hits": s.terminal_hits,
                        "skipped_inflight": s.skipped_inflight,
                        "max_depth": s.max_depth,
                        "leaf_depth_sum": s.leaf_depth_sum,
                        "opp_unseen_appended": s.opp_unseen_appended,
                        "opp_unseen_visits": s.opp_unseen_visits,
                        "opp_unseen_picks": s.opp_unseen_picks,
                        "root_top1_p": s.root_top1_p,
                        "root_entropy": s.root_entropy,
                        "chosen_prior_rank": s.chosen_prior_rank,
                        "chosen_rel_lp": s.chosen_rel_lp,
                        "def_vetoed_cnt": s.def_vetoed_cnt,
                        "def_guard_checked": s.def_guard_checked,
                        "def_guard_timed_out": s.def_guard_timed_out,
                        "ood_penalized_cnt": s.ood_penalized_cnt,
                        "world_v_mean": s.world_v_mean,
                        "world_q_std": s.world_q_std,
                        "bel_act_plus_omni": s.bel_act_plus_omni,
                        "bel_omni": s.bel_omni,
                        "bel_dice_ent": s.bel_dice_ent,
                        "opp_seen_n": s.opp_seen_n,
                        "opp_hidden_rem": s.opp_hidden_rem,
                        "opp_unseen_budget": s.opp_unseen_budget,
                        "opp_n_tmpls": s.opp_n_tmpls,
                        "opp_fallback_used": s.opp_fallback_used,
                        "opp_pair_fallback_used": s.opp_pair_fallback_used,
                        "opp_post_cands": s.opp_post_cands,
                        "carryover_hit": s.carryover_hit,
                        "intra_pid_tt_probes": s.intra_pid_tt_probes,
                        "intra_pid_tt_hits": s.intra_pid_tt_hits,
                        "na_st_mpc_fired": s.na_st_mpc_fired,
                    })
                });
                let timer_json = timer.map(|t| {
                    json!({
                        "current": t.current.is_finite().then_some(t.current),
                        "total": t.total.is_finite().then_some(t.total),
                    })
                });
                let rec = json!({
                    "type": "rpc",
                    "rpc": rpc_count,
                    "round": state.round_number,
                    "phase": state.phase,
                    "my_who": my_who,
                    "ts_start_ms": ts_start_ms,
                    "ts_end_ms": ts_end_ms,
                    "cap_ms": rpc_cap_ms,
                    "elapsed_ms": elapsed_ms as u64,
                    "mode": mode,
                    "select_fallback_reason": select_fallback_reason,
                    "chosen_idx": chosen_idx,
                    "chosen_action": act_desc,
                    "v_pub": v_pub_json,
                    "best_q": best_q_json,
                    "q_minus_v": q_minus_v,
                    "prev_v_minus_curr_v": prev_v_minus_curr_v,
                    "sims": sims_used,
                    "nodes": nodes_used,
                    "mask_drift": mask_drift,
                    "timer": timer_json,
                    "opp_newly_revealed_oids": opp_newly_revealed,
                    "search_stats": search_stats_json,
                    "state": summarize_pb_state(state, my_who),
                    "top_candidates": top_cands_json,
                });
                lg.write_json(&rec);
            }

            let chosen_sub_target = search_dec
                .as_ref()
                .filter(|dec| dec.action_idx == chosen_idx)
                .map_or(0, |dec| dec.sub_target);
            let used_lethal = search_dec
                .as_ref()
                .is_some_and(|dec| dec.action_idx == chosen_idx && dec.used_lethal);
            let pv_followup =
                extract_same_round_pv_followup(search_dec.as_ref(), chosen_idx, my_who);
            let resp = build_live_pb_response_with_pv_sub_and_lethal(
                state,
                my_who,
                req,
                chosen_idx,
                chosen_sub_target,
                pv_followup,
                used_lethal,
            );
            let used_dice = retaim_proto::session::pb_response_used_dice(&resp);
            session
                .borrow_mut()
                .observe_own_response_with_sub_and_dice(
                    state,
                    req,
                    chosen_idx,
                    chosen_sub_target,
                    used_dice,
                );
            resp
        },
        |notif, my_who| {
            last_my_who.set(Some(my_who));
            if let Some(state) = notif.state.as_ref() {
                in_match.store(true, Ordering::SeqCst);
                if match_room_guard.borrow().is_none() {
                    *match_room_guard.borrow_mut() = eval.enter_match_room();
                }
                last_round.set(Some(state.round_number));
                let mut lg = logger.borrow_mut();
                lg.ensure_started(
                    cur_room_id,
                    my_who,
                    cfg.name,
                    cfg.server_url,
                    cfg.deck,
                    cfg.search_cfg.as_ref(),
                    cfg.checkpoint,
                    cfg.checkpoint_arch,
                    cfg.checkpoint_update,
                    cfg.deck_source,
                    cfg.tag,
                );
                lg.observe_notification_state(state, my_who);
            }
            session.borrow_mut().observe_notification(notif, my_who);
        },
    );

    let was_in_match = in_match.load(Ordering::SeqCst);
    // Release active-room permit before post-match HTTP logging / cleanup.
    *match_room_guard.borrow_mut() = None;
    match match_res {
        Ok(winner) => {
            on_room_done();
            let outcome = MatchOutcome::from_game_end(last_my_who.get(), winner);
            let outcome_str = outcome.as_str();
            println!(
                "[RetaimAI]{tag_sp}{pfx} Match finished after {rpc_count} neural RPCs! my_who={:?} Winner: {winner:?} ({outcome_str})",
                last_my_who.get()
            );
            let _ = std::io::stdout().flush();
            let (stem, opp_alive_chars) = {
                let mut lg = logger.borrow_mut();
                lg.finish(
                    cur_room_id,
                    last_my_who.get(),
                    winner,
                    outcome_str,
                    rpc_count,
                );
                (lg.stem.clone(), lg.last_opp_alive)
            };
            let saved = cfg
                .log_dir
                .and_then(|dir| save_official_game_log(&client, dir, &stem));
            let (game_log_path, game_log_json) = match saved {
                Some((p, j)) => (Some(p), Some(j)),
                None => (None, None),
            };
            // Keep `in_match == true` until log flush & official gameLog fetch complete so
            // SIGINT/duration watchdogs never `exit(0)` mid-persistence.
            in_match.store(false, Ordering::SeqCst);
            LiveMatchOutcome {
                room_id: Some(cur_room_id),
                outcome,
                my_who: last_my_who.get(),
                rpc_count,
                final_round: last_round.get(),
                opp_alive_chars,
                saw_conflict_409: false,
                was_in_match,
                exit_ok: true,
                game_log_path,
                game_log_json,
                error: None,
            }
        }
        Err(e) => {
            let mut keep_handle_for_retry = false;
            if !was_in_match && cfg.room_id.is_none() {
                match client.cleanup_handle().delete_if_waiting() {
                    Ok(DeleteRoomOutcome::Deleted) => {
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} Idle SSE drop ({e}); deleted old waiting room {cur_room_id} before recreating."
                        );
                    }
                    Ok(DeleteRoomOutcome::NotFound | DeleteRoomOutcome::NotWaiting) => {}
                    Err(de) => {
                        keep_handle_for_retry = true;
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} Idle SSE drop; failed to delete old room {cur_room_id}: {de} (retaining handle for retry)"
                        );
                    }
                }
            }
            if !keep_handle_for_retry {
                on_room_done();
            }
            in_match.store(false, Ordering::SeqCst);
            LiveMatchOutcome {
                room_id: Some(cur_room_id),
                outcome: MatchOutcome::Unknown,
                my_who: last_my_who.get(),
                rpc_count,
                final_round: last_round.get(),
                opp_alive_chars: None,
                saw_conflict_409: is_conflict_409_error(&e),
                was_in_match,
                exit_ok: false,
                game_log_path: None,
                game_log_json: None,
                error: Some(e),
            }
        }
    }
}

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
        let cfg_v9 = RetaimNetV9Config::from_safetensors_meta(&meta, ckpt_path)
            .unwrap_or_else(|e| panic!("failed to parse v9 safetensors metadata {ckpt_path}: {e}"));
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
        let cfg_v7 = RetaimNetV7Config::from_safetensors_meta(&meta, ckpt_path)
            .unwrap_or_else(|e| panic!("failed to parse v7 safetensors metadata {ckpt_path}: {e}"));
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
    let (obs_shape, obs_v) = read_safetensors_tensor_f32(golden_p, &g_hdr, "actor_obs").unwrap();
    let bsz = obs_shape[0];
    assert_eq!(obs_shape, vec![bsz, ACTOR_OBS_DIM]);
    let (tok_shape, tok_v) = read_safetensors_tensor_i32(golden_p, &g_hdr, "token_ids").unwrap();
    assert_eq!(tok_shape, vec![bsz, NUM_ENTITY_TOKENS]);
    let (eq_shape, eq_v) = read_safetensors_tensor_i32(golden_p, &g_hdr, "char_equip_ids").unwrap();
    assert_eq!(eq_shape, vec![bsz, CHAR_EQUIP_SLOTS]);
    let (msk_shape, msk_v) = read_safetensors_tensor_f32(golden_p, &g_hdr, "action_mask").unwrap();
    assert_eq!(msk_shape, vec![bsz, ACTION_SPACE_SIZE]);
    let (_, ref_lp) = read_safetensors_tensor_f32(golden_p, &g_hdr, "log_probs").unwrap();
    let (_, ref_val) = read_safetensors_tensor_f32(golden_p, &g_hdr, "value").unwrap();
    let (_, ref_bel) = read_safetensors_tensor_f32(golden_p, &g_hdr, "belief").unwrap();

    let obs_t = Tensor::<1>::from_data(obs_v.as_slice(), &cpu_device).reshape([bsz, ACTOR_OBS_DIM]);
    let tok_t = Tensor::<1, Int>::from_data(tok_v.as_slice(), &cpu_device)
        .reshape([bsz, NUM_ENTITY_TOKENS]);
    let eq_t =
        Tensor::<1, Int>::from_data(eq_v.as_slice(), &cpu_device).reshape([bsz, CHAR_EQUIP_SLOTS]);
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
                let (o, mp, bs, lbf) = m.forward_all_v9(obs_t, tok_t, eq_t, md_t, priv_t, msk_t);
                (o, mp, Some(bs), Some(lbf))
            }
            _ => {
                let (o, mp) = net.forward_all_with_modes(obs_t, tok_t, eq_t, priv_t, msk_t);
                (o, mp, None, None)
            }
        };
        if g_hdr.json.get("v_oracle_logits").is_some() {
            let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "v_oracle_logits").unwrap();
            let g: Vec<f32> = out_all.v_oracle_logits.into_data().try_to_vec().unwrap();
            let d = check_tensor_close("v_oracle_logits", &g, &r, tol);
            extra_msg.push_str(&format!(" v_oracle={d:.2e}"));
        }
        if g_hdr.json.get("oracle_win_logit").is_some() {
            let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "oracle_win_logit").unwrap();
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
            let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "aux_char_surv").unwrap();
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
            let (_, r) = read_safetensors_tensor_f32(golden_p, &g_hdr, "belief_static").unwrap();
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

fn retaim_ai_assert_fast_leaf(flagship_ckpt: &str, fast_leaf_ckpt: &str) {
    if let Err(e) = retaim_ai_checkpoint_assert_fast_leaf_compatible(flagship_ckpt, fast_leaf_ckpt)
    {
        eprintln!("[RetaimAI] {e}");
        std::process::exit(1);
    }
}

fn retaim_ai_checkpoint_assert_fast_leaf_compatible(
    flagship_ckpt: &str,
    fast_leaf_ckpt: &str,
) -> Result<(), String> {
    checkpoint::assert_fast_leaf_ckpt_compatible(flagship_ckpt, fast_leaf_ckpt)
}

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
    if !matches!(cmd, "eval" | "bot" | "arena" | "verify-parity") {
        eprintln!(
            "Usage: retaim-ai <eval|bot|koth|arena|stdio-bot|verify-parity|analyze|puzzle-mine|eval-replays|diag-v12> [options]"
        );
        std::process::exit(1);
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
                let net =
                    load_model_for_inference(&net_cfg, &ckpt, &device, precision_arg.as_deref());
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
                    let gen_rep =
                        evaluate_generalization_suite(&net, &device, &deck_pool, games, false, 0);
                    let wr_d2 =
                        evaluate_net_with_pool(&net, &device, true, games.min(24), 2, &deck_pool);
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
            eprintln!(
                "Usage: retaim-ai <eval|bot|koth|arena|stdio-bot|verify-parity|analyze|puzzle-mine|eval-replays|diag-v12> [options]"
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::prelude::*;
    use retaim_core::action::{ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE};
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
    };
    use retaim_core::v2::state::WaitingV2;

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

    #[test]
    fn presets_precision_generalization_suite_and_range_step_equivalence() {
        use crate::checkpoint::{
            PresetConfig, argmax_masked, default_infer_dtype, evaluate_generalization_suite,
            parse_precision_dtype, resolve_deck_pool,
        };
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
        let t_rich = crate::RpcTimer {
            current: 90.0,
            total: 90.0,
        };
        let t_low = crate::RpcTimer {
            current: 10.0,
            total: 90.0,
        };
        let cap_r2 = crate::compute_adaptive_move_cap(t_rich, crate::PhaseKind::Action, 2, 12);
        let cap_roll = crate::compute_adaptive_move_cap(t_rich, crate::PhaseKind::Roll, 2, 12);
        let cap_trivial = crate::compute_adaptive_move_cap(t_rich, crate::PhaseKind::Action, 2, 2);
        let cap_low = crate::compute_adaptive_move_cap(t_low, crate::PhaseKind::Action, 2, 12);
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

    #[test]
    fn civil_from_days_and_utc_timestamp_compact_format() {
        use super::{civil_from_days, utc_timestamp_compact};
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_806), (2026, 12, 19));
        let ts = utc_timestamp_compact();
        assert_eq!(ts.len(), 15, "unexpected timestamp: {ts}");
        let bytes = ts.as_bytes();
        assert_eq!(bytes[8], b'-', "unexpected separator in {ts}");
        for (i, &b) in bytes.iter().enumerate() {
            if i != 8 {
                assert!(b.is_ascii_digit(), "non-digit byte in {ts} at {i}");
            }
        }
    }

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

    #[test]
    fn observe_notification_state_fixes_end_reason_and_r1_first_end_who() {
        use retaim_proto::client::DeckPayload;
        use retaim_proto::pb;

        fn mk_player(chars: &[(i32, bool)], declared_end: bool) -> pb::PlayerState {
            pb::PlayerState {
                character: chars
                    .iter()
                    .enumerate()
                    .map(|(i, &(def, defeated))| pb::CharacterState {
                        id: (i as i32) + 1,
                        definition_id: def,
                        health: if defeated { 0 } else { 10 },
                        max_health: 10,
                        defeated,
                        ..Default::default()
                    })
                    .collect(),
                declared_end,
                ..Default::default()
            }
        }

        fn run_case(
            tag: &str,
            outcome: &str,
            rpc_state: &pb::State,
            notif_states: &[pb::State],
            my_who: usize,
        ) -> serde_json::Value {
            let dir = std::env::temp_dir().join(format!(
                "retaim_logger_notif_test_{}_{tag}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            let deck = DeckPayload {
                characters: vec![1301, 1202, 1303],
                cards: vec![],
            };
            let mut lg = super::MatchThoughtLogger::new(Some(&dir), 1234);
            lg.ensure_started(
                1234,
                my_who,
                "bot",
                "http://local",
                &deck,
                None,
                None,
                None,
                None,
                None,
                None,
            );
            lg.record_rpc_stats(
                1,
                rpc_state.round_number,
                rpc_state.phase,
                10,
                false,
                rpc_state,
                my_who,
                None,
                None,
                None,
                false,
                None,
            );
            for ns in notif_states {
                lg.observe_notification_state(ns, my_who);
            }
            let winner = match outcome {
                "WIN" => Some(my_who as i32),
                "LOSS" => Some(1i32 - my_who as i32),
                _ => None,
            };
            lg.finish(1234, Some(my_who), winner, outcome, 1);
            let path = dir.join(format!("{}.think.jsonl", lg.stem));
            let text = std::fs::read_to_string(&path).expect("read think.jsonl");
            let last = text.lines().last().expect("match_end line");
            let val: serde_json::Value = serde_json::from_str(last).expect("valid match_end json");
            let _ = std::fs::remove_dir_all(&dir);
            val
        }

        // Case 1: Final RPC had opp alive == 1, but final notification has opp alive == 0 -> "normal".
        // Also R1 notification shows my_who declared end first (and later opp end must not overwrite).
        let rpc_r1 = pb::State {
            round_number: 1,
            phase: pb::PhaseType::Action as i32,
            player: vec![
                mk_player(&[(1301, false), (1202, false), (1303, false)], false),
                mk_player(&[(1101, false), (1102, false), (1103, false)], false),
            ],
            ..Default::default()
        };
        let notif_r1_me_end = pb::State {
            round_number: 1,
            player: vec![
                mk_player(&[(1301, false), (1202, false), (1303, false)], true),
                mk_player(&[(1101, false), (1102, false), (1103, false)], false),
            ],
            ..Default::default()
        };
        let notif_r1_opp_end = pb::State {
            round_number: 1,
            player: vec![
                mk_player(&[(1301, false), (1202, false), (1303, false)], false),
                mk_player(&[(1101, false), (1102, false), (1103, false)], true),
            ],
            ..Default::default()
        };
        let notif_r4_kill = pb::State {
            round_number: 4,
            player: vec![
                mk_player(&[(1301, false), (1202, true), (1303, true)], false),
                mk_player(&[(1101, true), (1102, true), (1103, true)], false),
            ],
            ..Default::default()
        };
        let end_normal = run_case(
            "normal",
            "WIN",
            &rpc_r1,
            &[notif_r1_me_end, notif_r1_opp_end, notif_r4_kill],
            0,
        );
        assert_eq!(end_normal["end_reason"], "normal");
        assert_eq!(end_normal["my_alive_chars"], 1);
        assert_eq!(end_normal["opp_alive_chars"], 0);
        assert_eq!(end_normal["r1_first_end_who"], 0);
        assert_eq!(end_normal["final_round"], 4);

        // Case 2: Both sides still alive on final notification -> "concede".
        let end_concede = run_case("concede", "WIN", &rpc_r1, &[], 0);
        assert_eq!(end_concede["end_reason"], "concede");
        assert_eq!(end_concede["my_alive_chars"], 3);
        assert_eq!(end_concede["opp_alive_chars"], 3);
        assert!(end_concede["r1_first_end_who"].is_null());

        // Case 3: UNKNOWN stays "unknown" even if a side hit 0 alive; DRAW is "normal".
        let end_unk = run_case("unk_alive", "UNKNOWN", &rpc_r1, &[], 0);
        assert_eq!(end_unk["end_reason"], "unknown");
        let notif_r2_opp_dead = pb::State {
            round_number: 2,
            player: vec![
                mk_player(&[(1301, false)], false),
                mk_player(&[(1101, true)], false),
            ],
            ..Default::default()
        };
        let end_unk_ko = run_case("unk_ko", "UNKNOWN", &rpc_r1, &[notif_r2_opp_dead], 0);
        assert_eq!(end_unk_ko["end_reason"], "unknown");
        assert_eq!(end_unk_ko["opp_alive_chars"], 0);
        let end_draw = run_case("draw", "DRAW", &rpc_r1, &[], 0);
        assert_eq!(end_draw["end_reason"], "normal");
    }

    #[cfg(target_os = "macos")]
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
    fn match_thought_logger_uses_load_time_arch_without_disk_probe() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_logger_arch_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut lg = crate::MatchThoughtLogger::new(Some(&dir), 12345);
        let deck = retaim_proto::client::DeckPayload {
            characters: vec![1101, 1201, 1301],
            cards: vec![],
        };
        lg.ensure_started(
            12345,
            0,
            "#1test",
            "https://example.invalid",
            &deck,
            None,
            Some("/nonexistent/deleted_checkpoint.safetensors"),
            Some("v7.0-sheaf-evoformer-hypernet-adt"),
            Some(4500),
            Some("forge"),
            Some("v11-u5000"),
        );
        let log_path = dir.join(format!("{}.think.jsonl", lg.stem));
        let line = std::fs::read_to_string(&log_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["arch"], "v7.0-sheaf-evoformer-hypernet-adt");
        assert_eq!(parsed["checkpoint_update"], 4500);
        assert_eq!(parsed["deck_source"], "forge");
        assert_eq!(parsed["tag"], "v11-u5000");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn match_start_omits_absent_deck_source_and_tag() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_logger_no_ds_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut lg = crate::MatchThoughtLogger::new(Some(&dir), 12346);
        let deck = retaim_proto::client::DeckPayload {
            characters: vec![1101, 1201, 1301],
            cards: vec![],
        };
        lg.ensure_started(
            12346,
            0,
            "#1test",
            "https://example.invalid",
            &deck,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let log_path = dir.join(format!("{}.think.jsonl", lg.stem));
        let line = std::fs::read_to_string(&log_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert!(parsed.get("deck_source").is_none());
        assert!(parsed.get("tag").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lethal_response_bypasses_dice_opt_and_preserves_auto_selected_dice() {
        use retaim_proto::pb;

        let pyro = pb::DiceType::Pyro as i32;
        let cryo = pb::DiceType::Cryo as i32;
        let geo = pb::DiceType::Geo as i32;
        // Active Pyro char has a 1-Void action whose server `auto_selected_dice` burns Pyro,
        // while a second valid 1-Pyro action exists so `dice_opt` strongly prefers burning Geo.
        let pm = pb::PlayerState {
            active_character_id: Some(10),
            character: vec![pb::CharacterState {
                id: 10,
                definition_id: 1301,
                health: 10,
                max_health: 10,
                defeated: false,
                ..Default::default()
            }],
            dice: vec![pyro, geo, cryo],
            hand_card: vec![
                pb::EntityState {
                    id: 100,
                    definition_id: 332001,
                    ..Default::default()
                },
                pb::EntityState {
                    id: 101,
                    definition_id: 332002,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let po = pb::PlayerState {
            active_character_id: Some(20),
            character: vec![pb::CharacterState {
                id: 20,
                definition_id: 1101,
                health: 1,
                max_health: 10,
                defeated: false,
                ..Default::default()
            }],
            ..Default::default()
        };
        let state = pb::State {
            player: vec![pm.clone(), po.clone()],
            ..Default::default()
        };
        let chosen_action = pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 100,
                card_definition_id: 332001,
                target_ids: vec![],
                will_be_effectless: false,
            })),
            required_cost: vec![pb::DiceRequirement {
                r#type: pb::DiceRequirementType::Void as i32,
                count: 1,
            }],
            auto_selected_dice: vec![pyro],
            ..Default::default()
        };
        let other_action = pb::Action {
            validity: pb::ActionValidity::Valid as i32,
            action: Some(pb::action::Action::PlayCard(pb::PlayCardAction {
                card_id: 101,
                card_definition_id: 332001,
                target_ids: vec![],
                will_be_effectless: false,
            })),
            required_cost: vec![pb::DiceRequirement {
                r#type: pb::DiceRequirementType::Pyro as i32,
                count: 1,
            }],
            auto_selected_dice: vec![pyro],
            ..Default::default()
        };
        let act_req = pb::ActionRequest {
            action: vec![chosen_action.clone(), other_action],
        };
        let req = pb::Request {
            request: Some(pb::request::Request::Action(act_req.clone())),
        };
        let chosen_idx =
            retaim_proto::action_map::pb_action_to_rl_index(&pm, &po, &chosen_action).unwrap();
        let opt_dice = retaim_proto::dice_opt::choose_optimal_used_dice_with_pv(
            &pm,
            &po,
            &act_req,
            &chosen_action,
            None,
        );
        assert_ne!(
            opt_dice,
            vec![pyro],
            "test precondition: dice_opt must differ from auto_selected_dice (got {opt_dice:?})"
        );

        let resp_lethal = crate::build_live_pb_response_with_pv_sub_and_lethal(
            &state, 0, &req, chosen_idx, 0, None, true,
        );
        match resp_lethal.response.unwrap() {
            pb::response::Response::Action(ar) => {
                assert_eq!(ar.chosen_action_index, 0);
                assert_eq!(ar.used_dice, vec![pyro]);
            }
            other => panic!("expected Action response, got {other:?}"),
        }

        let resp_normal = crate::build_live_pb_response_with_pv_sub_and_lethal(
            &state, 0, &req, chosen_idx, 0, None, false,
        );
        match resp_normal.response.unwrap() {
            pb::response::Response::Action(ar) => {
                assert_eq!(ar.chosen_action_index, 0);
                assert_eq!(ar.used_dice, opt_dice);
            }
            other => panic!("expected Action response, got {other:?}"),
        }
    }

    #[test]
    fn extract_same_round_pv_followup_filters_round_and_actor() {
        let mut dec = retaim_search::search_nn::SearchDecision {
            action_idx: 12,
            sub_target: 0,
            root_v_pub: 0.5,
            best_q: 0.5,
            sims_used: 1,
            unique_evals: 1,
            used_lethal: false,
            top_candidates: [retaim_search::search_nn::SearchCandidate::default();
                retaim_search::search_nn::MAX_REPORTED_CANDIDATES],
            top_len: 1,
            stats: retaim_search::search_nn::SearchStats::default(),
        };
        {
            let c = &mut dec.top_candidates[0];
            c.action_idx = 12;
            c.pv_len = 4;
            c.pv_actors[..4].copy_from_slice(&[0, 1, 0, 0]);
            c.pv_actions[..4].copy_from_slice(&[1, 3, 17, 22]);
            c.pv_is_same_round_action[..4].copy_from_slice(&[false, true, true, true]);
        }
        assert_eq!(
            crate::extract_same_round_pv_followup(Some(&dec), 12, 0),
            Some(17)
        );
        dec.top_candidates[0].pv_is_same_round_action[..4]
            .copy_from_slice(&[false, true, false, false]);
        assert_eq!(
            crate::extract_same_round_pv_followup(Some(&dec), 12, 0),
            None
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
