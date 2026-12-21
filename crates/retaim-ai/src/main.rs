// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Single-binary Pure-Rust AI Trainer, Arena Evaluator & Live Server Bot (Burn 0.22 + CubeCL).
//
// Backends selected via Cargo feature (or `BURN_DEVICE` env var):
//   - default (`flex`):   Burn Flex pure-Rust SIMD CPU backend
//   - `--features metal`: Apple Silicon (M4 Mac) native Metal GPU + CubeCL Fusion
//   - `--features amx`:   Apple Silicon AMX/SME matrix coprocessor (low-latency bot/search)
//   - `--features cuda`:  GCP NVIDIA Blackwell / L4 / A100 / H100 CUDA + CubeCL Fusion
//   - `--features wgpu`:  Cross-platform WebGPU / Vulkan / Metal

mod arena;
mod inference;
mod koth;
mod model;
mod opp_card_prior;
mod ppo;
mod search_nn;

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
use retaim_proto::bridge::{ShadowSession, choose_heuristic_response, rl_index_to_pb_response};
use retaim_proto::client::{
    CreateRoomOptions, DeckPayload, DeleteRoomOutcome, RoomCleanupHandle, RpcTimer, ServerBotClient,
};
use retaim_proto::pb;
use serde_json::json;

use crate::arena::{ArenaConfig, ArenaSideConfig, run_arena};
use crate::inference::{SearchEvaluator, warmup_net};
use crate::model::{
    RetaimNet, RetaimNetConfig, read_safetensors_header, read_safetensors_tensor_f32,
    read_safetensors_tensor_i32, safetensors_metadata,
};
use crate::ppo::{
    PpoConfig, SavedArchCfg, evaluate_generalization_suite, evaluate_net_with_pool,
    load_checkpoint_for_inference, load_meta_net_cfg, parse_precision_dtype, resolve_deck_pool,
    run_ppo_training,
};
use crate::search_nn::{
    BeliefSearchConfig, OppDeckEvidence, belief_puct_search,
    belief_puct_search_blind_detailed_with_eval,
};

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
        search_cfg: Option<BeliefSearchConfig>,
        checkpoint: Option<&str>,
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
            })
        });
        let rec = json!({
            "type": "match_start",
            "room_id": room_id,
            "timestamp": utc_timestamp_compact(),
            "my_who": my_who,
            "name": name,
            "server": server,
            "arch": "v5.0-compact-core32-ctx64",
            "retaim_commit": env!("RETAIM_GIT_SHA"),
            "built_at_utc": env!("RETAIM_BUILD_UTC"),
            "vocab_hash": format!("{:#018x}", retaim_core::encoder::VOCAB_HASH),
            "checkpoint": checkpoint,
            "checkpoint_update": parse_checkpoint_update(checkpoint),
            "upstream_commit": retaim_core::v2::generated::meta::UPSTREAM_COMMIT,
            "deck": deck,
            "search": search_json,
        });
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
            ("DRAW/UNKNOWN", Some(0), _) | ("DRAW/UNKNOWN", _, Some(0)) => "normal",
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

fn warmup_inference_net(net: &RetaimNet, device: &Device) {
    warmup_net(net, device);
}

pub(crate) struct LiveRoomConfig<'a> {
    pub server_url: &'a str,
    pub room_id: Option<i64>,
    pub name: &'a str,
    pub deck: &'a DeckPayload,
    pub search_cfg: Option<BeliefSearchConfig>,
    pub checkpoint: Option<&'a str>,
    pub is_private: bool,
    pub log_dir: Option<&'a Path>,
    pub match_no: usize,
    pub log_prefix: Option<&'a str>,
}

pub(crate) struct LiveMatchOutcome {
    pub room_id: Option<i64>,
    pub outcome: String,
    pub my_who: Option<usize>,
    pub rpc_count: usize,
    pub final_round: Option<i32>,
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
                        outcome: "UNKNOWN".to_string(),
                        my_who: None,
                        rpc_count: 0,
                        final_round: None,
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
                    outcome: "UNKNOWN".to_string(),
                    my_who: None,
                    rpc_count: 0,
                    final_round: None,
                    saw_conflict_409: false,
                    was_in_match: false,
                    exit_ok: true,
                    game_log_path: None,
                    game_log_json: None,
                    error: None,
                };
            }
            let opts = CreateRoomOptions {
                watchable: Some(true),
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
                            outcome: "UNKNOWN".to_string(),
                            my_who: None,
                            rpc_count: 0,
                            final_round: None,
                            saw_conflict_409: false,
                            was_in_match: false,
                            exit_ok: true,
                            game_log_path: None,
                            game_log_json: None,
                            error: None,
                        };
                    }
                    let vis = if cfg.is_private {
                        "private+watchable"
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
                        outcome: "UNKNOWN".to_string(),
                        my_who: None,
                        rpc_count: 0,
                        final_round: None,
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
    let logger = std::cell::RefCell::new(MatchThoughtLogger::new(cfg.log_dir, client.room_id()));
    let cur_room_id = client.room_id();
    let match_res = client.run_match_full(
        |state, my_who, req, timer| {
            in_match.store(true, Ordering::SeqCst);
            last_my_who.set(Some(my_who));
            last_round.set(Some(state.round_number));
            logger.borrow_mut().ensure_started(
                cur_room_id,
                my_who,
                cfg.name,
                cfg.server_url,
                cfg.deck,
                cfg.search_cfg,
                cfg.checkpoint,
            );
            let t0 = Instant::now();
            rpc_count += 1;
            session.borrow_mut().set_my_who(my_who);
            let view = session.borrow().prepare_decision(state, req);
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
            let chosen_idx = if any_valid {
                let search_choice = if is_select_option_prompt {
                    None
                } else {
                    cfg.search_cfg.and_then(|scfg| {
                        let shadow = view.shadow_game.as_ref()?;
                        if is_select_card_prompt {
                            if !matches!(
                                shadow.state.waiting,
                                retaim_core::v2::state::WaitingV2::SelectCard { .. }
                            ) || shadow.stack.pending_request.is_none()
                            {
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
                        let dec = belief_puct_search_blind_detailed_with_eval(
                            &REGISTRY_V2,
                            shadow,
                            eval,
                            scfg,
                            (rpc_count as u32).wrapping_mul(997).wrapping_add(13),
                            deadline,
                            Some(view.mask_bits),
                            Some(&opp_evidence),
                        );
                        if dec.action_idx < ACTION_SPACE_SIZE && bool_mask[dec.action_idx] {
                            search_dec = Some(dec);
                            Some(dec.action_idx)
                        } else {
                            None
                        }
                    })
                };

                if let Some(idx) = search_choice {
                    idx
                } else {
                    let mut mask_f32 = [0.0f32; ACTION_SPACE_SIZE];
                    for (dst, &ok) in mask_f32.iter_mut().zip(bool_mask.iter()) {
                        *dst = if ok { 1.0 } else { 0.0 };
                    }
                    let (lp_vec, _val) = eval.eval_policy_and_value(
                        view.actor_obs.as_slice(),
                        view.token_ids.as_slice(),
                        view.char_equip_ids.as_slice(),
                        mask_f32.as_slice(),
                    );
                    let best = ppo::argmax_masked(&lp_vec, &mask_f32);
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

            session
                .borrow_mut()
                .observe_own_response(state, req, chosen_idx);
            rl_index_to_pb_response(state, my_who, req, chosen_idx)
        },
        |notif, my_who| {
            last_my_who.set(Some(my_who));
            if let Some(state) = notif.state.as_ref() {
                in_match.store(true, Ordering::SeqCst);
                last_round.set(Some(state.round_number));
                let mut lg = logger.borrow_mut();
                lg.ensure_started(
                    cur_room_id,
                    my_who,
                    cfg.name,
                    cfg.server_url,
                    cfg.deck,
                    cfg.search_cfg,
                    cfg.checkpoint,
                );
                lg.observe_notification_state(state, my_who);
            }
            session.borrow_mut().observe_notification(notif, my_who);
        },
    );

    let was_in_match = in_match.swap(false, Ordering::SeqCst);
    on_room_done();
    match match_res {
        Ok(winner) => {
            let outcome = match (last_my_who.get(), winner) {
                (Some(me), Some(w)) if w == me as i32 => "WIN",
                (Some(_), Some(_)) => "LOSS",
                _ => "DRAW/UNKNOWN",
            };
            println!(
                "[RetaimAI]{tag_sp}{pfx} Match finished after {rpc_count} neural RPCs! my_who={:?} Winner: {winner:?} ({outcome})",
                last_my_who.get()
            );
            let _ = std::io::stdout().flush();
            let stem = {
                let mut lg = logger.borrow_mut();
                lg.finish(cur_room_id, last_my_who.get(), winner, outcome, rpc_count);
                lg.stem.clone()
            };
            let saved = cfg
                .log_dir
                .and_then(|dir| save_official_game_log(&client, dir, &stem));
            let (game_log_path, game_log_json) = match saved {
                Some((p, j)) => (Some(p), Some(j)),
                None => (None, None),
            };
            LiveMatchOutcome {
                room_id: Some(cur_room_id),
                outcome: outcome.to_string(),
                my_who: last_my_who.get(),
                rpc_count,
                final_round: last_round.get(),
                saw_conflict_409: false,
                was_in_match,
                exit_ok: true,
                game_log_path,
                game_log_json,
                error: None,
            }
        }
        Err(e) => {
            if !was_in_match && cfg.room_id.is_none() {
                match client.cleanup_handle().delete_if_waiting() {
                    Ok(DeleteRoomOutcome::Deleted) => {
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} Idle SSE drop; deleted old waiting room {cur_room_id} before recreating."
                        );
                    }
                    Ok(DeleteRoomOutcome::NotFound | DeleteRoomOutcome::NotWaiting) => {}
                    Err(de) => {
                        println!(
                            "[RetaimAI]{tag_sp}{pfx} Idle SSE drop; failed to delete old room {cur_room_id}: {de}"
                        );
                    }
                }
            }
            LiveMatchOutcome {
                room_id: Some(cur_room_id),
                outcome: "UNKNOWN".to_string(),
                my_who: last_my_who.get(),
                rpc_count,
                final_round: last_round.get(),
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
fn run_neural_server_bot(
    net: &RetaimNet,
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
    warmup_inference_net(net, device);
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

    let eval = (net, device);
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
            search_cfg,
            checkpoint,
            is_private,
            log_dir,
            match_no,
            log_prefix: None,
        };
        let res = run_live_room_once(
            &eval,
            &room_cfg,
            &in_match,
            &shutdown_requested,
            |handle, _rid| {
                *active_room.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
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
            let act = if actor == model_seat {
                let idx = belief_puct_search(
                    &REGISTRY_V2,
                    &game,
                    net,
                    device,
                    scfg,
                    (g as u32)
                        .wrapping_mul(1009)
                        .wrapping_add(step_i)
                        .wrapping_add(1),
                );
                let bits = game.legal_action_bits(&REGISTRY_V2);
                retaim_core::encoder::expand_bits_to_bool(bits, &mut mask);
                let safe_idx = if idx < ACTION_SPACE_SIZE && mask[idx] {
                    idx
                } else {
                    mask.iter().position(|&m| m).unwrap_or(IDX_DECLARE_END)
                };
                Action::from_index(safe_idx, game.state.waiting.is_choose_active())
                    .unwrap_or(Action::DeclareEnd)
            } else {
                search_best_action(&REGISTRY_V2, &game, opp_depth).0
            };
            game.step_rl(&REGISTRY_V2, act);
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

fn run_verify_parity(ckpt_path: &str, golden_path: &str, tol: f32) {
    use burn::tensor::FloatDType;
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
    };

    let cpu_device = init_optimal_device();
    let ckpt_p = Path::new(ckpt_path);
    let golden_p = Path::new(golden_path);
    let ckpt_hdr = read_safetensors_header(ckpt_p).expect("read checkpoint safetensors header");
    let meta = safetensors_metadata(&ckpt_hdr);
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
    let net = net_cfg
        .init(&cpu_device)
        .load_safetensors(ckpt_path, FloatDType::F32)
        .unwrap_or_else(|e| panic!("failed to load safetensors {ckpt_path}: {e}"));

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

    let (lp_t, val_t, bel_t) =
        net.forward_search_with_belief(obs_t.clone(), tok_t.clone(), eq_t.clone(), msk_t.clone());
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
        let (priv_shape, priv_v) =
            read_safetensors_tensor_f32(golden_p, &g_hdr, "critic_priv").unwrap();
        assert_eq!(priv_shape, vec![bsz, PRIVILEGED_DIM]);
        let priv_t =
            Tensor::<1>::from_data(priv_v.as_slice(), &cpu_device).reshape([bsz, PRIVILEGED_DIM]);
        let out_all = net.forward_all(obs_t, tok_t, eq_t, priv_t, msk_t);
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
    }

    println!(
        "[verify-parity] PASS ckpt={ckpt_path} d={d_model} h={n_heads} L={n_layers} relu_sq={use_relu_sq} ffn_mult={ffn_mult} a_h3={actor_h3_blocks} c_h3={critic_h3_blocks} B={bsz} tol={tol:.1e} | max_abs_diff: log_probs={max_lp_diff:.2e} value={max_val_diff:.2e} belief={max_bel_diff:.2e}{extra_msg} | argmax=100%"
    );
}

#[allow(clippy::too_many_arguments)]
fn resolve_net_config(
    ckpt: &str,
    d_model_arg: Option<usize>,
    n_heads_arg: Option<usize>,
    n_layers_arg: Option<usize>,
    relu_sq_flag: bool,
    ffn_mult_arg: Option<usize>,
    actor_h3_arg: Option<usize>,
    critic_h3_arg: Option<usize>,
    preset_cfg: &PpoConfig,
) -> RetaimNetConfig {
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
    RetaimNetConfig::new()
        .with_d_model(d_model)
        .with_n_heads(n_heads)
        .with_n_layers(n_layers)
        .with_use_relu_sq(use_relu_sq)
        .with_ffn_mult(ffn_mult)
        .with_actor_h3_blocks(actor_h3_blocks)
        .with_critic_h3_blocks(critic_h3_blocks)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("train");
    if cmd == "koth" {
        koth::run_koth_server(&args[2..]);
        return;
    }
    let device = init_optimal_device();

    let d_model_arg: Option<usize> = parse_arg(&args, "--d-model");
    let n_heads_arg: Option<usize> = parse_arg(&args, "--heads");
    let n_layers_arg: Option<usize> = parse_arg(&args, "--layers");
    let relu_sq_flag = args.iter().any(|a| a == "--relu-sq");
    let ffn_mult_arg: Option<usize> = parse_arg(&args, "--ffn-mult");
    let actor_h3_arg: Option<usize> = parse_arg(&args, "--actor-h3-blocks");
    let critic_h3_arg: Option<usize> = parse_arg(&args, "--critic-h3-blocks");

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
            if let Some(v) = arg_val(&args, "--focus-decks") {
                cfg.focus_decks_path = Some(v);
            }
            if let Some(v) = arg_val(&args, "--focus-ratio").and_then(|s| s.parse().ok()) {
                cfg.focus_ratio = v;
            }
            if let Some(v) = arg_val(&args, "--mix-random").and_then(|s| s.parse().ok()) {
                cfg.mix_random = v;
            }
            if let Some(v) = arg_val(&args, "--mutate-ratio").and_then(|s| s.parse().ok()) {
                cfg.mutate_ratio = v;
            }
            if relu_sq_flag {
                cfg.use_relu_sq = true;
            }
            if let Some(v) = ffn_mult_arg {
                assert!(v >= 1, "--ffn-mult must be >= 1, got {v}");
                cfg.ffn_mult = v;
            }
            if let Some(v) = actor_h3_arg {
                cfg.actor_h3_blocks = v;
            }
            if let Some(v) = critic_h3_arg {
                cfg.critic_h3_blocks = v;
            }
            if args.iter().any(|a| a == "--grad-checkpoint") {
                cfg.grad_checkpoint = true;
            }
            if let Some(v) = arg_val(&args, "--ema-decay").and_then(|s| s.parse().ok()) {
                cfg.ema_decay = v;
            }
            if let Some(v) = arg_val(&args, "--exploiter-ratio").and_then(|s| s.parse().ok()) {
                cfg.exploiter_ratio = v;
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
            let ckpt =
                arg_val(&args, "--checkpoint").unwrap_or_else(|| preset_cfg.save_path.clone());
            let net_cfg = resolve_net_config(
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
            let games = arg_val(&args, "--games")
                .and_then(|s| s.parse().ok())
                .unwrap_or(32usize);
            let search_sims = arg_val(&args, "--search-sims")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0usize);
            let search_worlds = arg_val(&args, "--search-worlds")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8usize);
            let search_max_actions = arg_val(&args, "--search-max-actions")
                .and_then(|s| s.parse().ok())
                .unwrap_or(BeliefSearchConfig::default().max_considered_actions);
            let use_opp_oracle_leaf = args.iter().any(|a| a == "--opp-oracle-leaf");
            let ood_tail_threshold = parse_arg(&args, "--ood-tail-thresh")
                .unwrap_or(BeliefSearchConfig::default().ood_tail_threshold);
            let root_min_keep: usize = parse_arg(&args, "--root-min-keep")
                .unwrap_or(BeliefSearchConfig::default().root_min_keep)
                .max(2);
            let precision_arg = arg_val(&args, "--precision");
            let net =
                load_checkpoint_for_inference(&net_cfg, &ckpt, &device, precision_arg.as_deref());
            let gen_rep = evaluate_generalization_suite(&net, &device, &deck_pool, games, false, 0);
            let wr_d2 = evaluate_net_with_pool(&net, &device, true, games.min(24), 2, &deck_pool);
            if search_sims > 0 {
                let scfg = BeliefSearchConfig {
                    num_worlds: search_worlds,
                    sims_per_world: search_sims,
                    max_considered_actions: search_max_actions,
                    use_opp_oracle_leaf,
                    ood_tail_threshold,
                    root_min_keep,
                    ..BeliefSearchConfig::default()
                };
                let wr_so = evaluate_belief_puct_vs_search(
                    &net,
                    &device,
                    scfg,
                    games.min(16),
                    2,
                    &deck_pool,
                );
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
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PpoConfig::from_preset(p),
                None => PpoConfig::default(),
            };
            let ckpt_arg = arg_val(&args, "--checkpoint");
            let bot_net_cfg = match ckpt_arg.as_deref() {
                Some(ckpt) => resolve_net_config(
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
                    RetaimNetConfig::new()
                        .with_d_model(d_model)
                        .with_n_heads(n_heads)
                        .with_n_layers(n_layers)
                        .with_use_relu_sq(use_relu_sq)
                        .with_ffn_mult(ffn_mult)
                        .with_actor_h3_blocks(actor_h3_blocks)
                        .with_critic_h3_blocks(critic_h3_blocks)
                }
            };
            let server =
                arg_val(&args, "--server").unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
            let room_id = arg_val(&args, "--room").and_then(|s| s.parse::<i64>().ok());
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
                            watchable: Some(true),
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
                let net_cfg = bot_net_cfg;
                let precision_arg = arg_val(&args, "--precision");
                let net = match ckpt_arg.as_deref() {
                    Some(ckpt) => load_checkpoint_for_inference(
                        &net_cfg,
                        ckpt,
                        &device,
                        precision_arg.as_deref(),
                    ),
                    None => net_cfg.init(&device),
                };
                let search_sims = arg_val(&args, "--search-sims")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0usize);
                let search_worlds = arg_val(&args, "--search-worlds")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(8usize);
                let search_max_actions = arg_val(&args, "--search-max-actions")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(12usize);
                let use_opp_oracle_leaf = args.iter().any(|a| a == "--opp-oracle-leaf");
                let ood_tail_threshold = parse_arg(&args, "--ood-tail-thresh")
                    .unwrap_or(BeliefSearchConfig::default().ood_tail_threshold);
                let root_min_keep: usize = parse_arg(&args, "--root-min-keep")
                    .unwrap_or(BeliefSearchConfig::default().root_min_keep)
                    .max(2);
                let search_cfg = (search_sims > 0).then_some(BeliefSearchConfig {
                    num_worlds: search_worlds,
                    sims_per_world: search_sims,
                    max_considered_actions: search_max_actions,
                    use_opp_oracle_leaf,
                    ood_tail_threshold,
                    root_min_keep,
                    ..BeliefSearchConfig::default()
                });
                let is_private = args.iter().any(|a| a == "--private");
                let loop_rooms = args.iter().any(|a| a == "--loop");
                let duration_mins: Option<u64> = parse_arg(&args, "--duration-mins");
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
        "arena" => {
            let preset_cfg = match arg_val(&args, "--preset").as_deref() {
                Some(p) => PpoConfig::from_preset(p),
                None => PpoConfig::default(),
            };
            let ckpt_a = arg_val(&args, "--ckpt-a").expect("arena requires --ckpt-a <path>");
            let ckpt_b = arg_val(&args, "--ckpt-b").expect("arena requires --ckpt-b <path>");
            let decks_spec = arg_val(&args, "--decks").unwrap_or_else(|| "v7.3".to_string());
            let deck_pool = resolve_deck_pool(Some(decks_spec.as_str()));
            let num_games: usize = parse_arg(&args, "--games").unwrap_or(64);
            let seed: u64 = parse_arg(&args, "--seed").unwrap_or(42);
            let precision_arg = arg_val(&args, "--precision");
            let c_puct: f32 =
                parse_arg(&args, "--c-puct").unwrap_or(BeliefSearchConfig::default().c_puct);
            let deadline_ms: Option<u64> =
                parse_arg::<u64>(&args, "--deadline-ms").filter(|&ms| ms > 0);
            let default_ood_thresh = BeliefSearchConfig::default().ood_tail_threshold;
            let default_min_keep = BeliefSearchConfig::default().root_min_keep;
            let side_a = ArenaSideConfig {
                num_worlds: parse_arg(&args, "--search-worlds-a").unwrap_or(16),
                sims_per_world: parse_arg(&args, "--search-sims-a").unwrap_or(0),
                max_considered_actions: parse_arg(&args, "--search-max-actions-a").unwrap_or(16),
                c_puct,
                deadline_ms,
                use_opp_oracle_leaf: args.iter().any(|a| a == "--opp-oracle-leaf-a"),
                ood_tail_threshold: parse_arg(&args, "--ood-tail-thresh-a")
                    .unwrap_or(default_ood_thresh),
                root_min_keep: parse_arg(&args, "--root-min-keep-a")
                    .unwrap_or(default_min_keep)
                    .max(2),
            };
            let side_b = ArenaSideConfig {
                num_worlds: parse_arg(&args, "--search-worlds-b").unwrap_or(16),
                sims_per_world: parse_arg(&args, "--search-sims-b").unwrap_or(0),
                max_considered_actions: parse_arg(&args, "--search-max-actions-b").unwrap_or(16),
                c_puct,
                deadline_ms,
                use_opp_oracle_leaf: args.iter().any(|a| a == "--opp-oracle-leaf-b"),
                ood_tail_threshold: parse_arg(&args, "--ood-tail-thresh-b")
                    .unwrap_or(default_ood_thresh),
                root_min_keep: parse_arg(&args, "--root-min-keep-b")
                    .unwrap_or(default_min_keep)
                    .max(2),
            };
            let net_cfg_a = resolve_net_config(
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
            let net_cfg_b = resolve_net_config(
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
            let net_a = load_checkpoint_for_inference(
                &net_cfg_a,
                &ckpt_a,
                &device,
                precision_arg.as_deref(),
            );
            let net_b = load_checkpoint_for_inference(
                &net_cfg_b,
                &ckpt_b,
                &device,
                precision_arg.as_deref(),
            );
            let arena_cfg = ArenaConfig {
                ckpt_a,
                ckpt_b,
                side_a,
                side_b,
                num_games,
                seed,
                out_path: arg_val(&args, "--out"),
            };
            run_arena(&arena_cfg, &net_a, &net_b, &device, &deck_pool);
        }
        "verify-parity" => {
            let ckpt = arg_val(&args, "--checkpoint")
                .expect("verify-parity requires --checkpoint <model.safetensors>");
            let golden = arg_val(&args, "--golden")
                .expect("verify-parity requires --golden <golden.safetensors>");
            let tol: f32 = parse_arg(&args, "--tol").unwrap_or(1e-4);
            run_verify_parity(&ckpt, &golden, tol);
        }
        _ => {
            eprintln!("Usage: retaim-ai <train|eval|bot|koth|arena|verify-parity> [options]");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};
    use burn::prelude::*;
    use retaim_core::action::{ACTION_SPACE_SIZE, IDX_DECLARE_END, IDX_MULLIGAN_BASE};
    use retaim_core::encoder::{
        ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, PRIVILEGED_DIM,
    };
    use retaim_core::v2::state::WaitingV2;

    use crate::model::{HL_NUM_BINS, RetaimNetConfig};
    use crate::ppo::{
        clip_global_grad_norm, clip_global_grad_norm_unscaled, load_checkpoint, save_checkpoint,
    };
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

        // Verify FP16 cast + rollout-only path stays finite (FP32-safe attention softmax)
        let net_f16 = net.cast_float_dtype(burn::tensor::FloatDType::F16);
        let (lp_f16, val_f16, pwin_f16) =
            net_f16.forward_rollout(obs_t, tok_t, eq_t, priv_t, msk_t);
        let lp_f16_vec: Vec<f32> = lp_f16.into_data().try_to_vec().unwrap();
        let val_f16_vec: Vec<f32> = val_f16.into_data().try_to_vec().unwrap();
        let pwin_f16_vec: Vec<f32> = pwin_f16.into_data().try_to_vec().unwrap();
        assert!(lp_f16_vec.iter().all(|v| v.is_finite()));
        assert!(val_f16_vec.iter().all(|v| v.is_finite()));
        assert!(
            pwin_f16_vec
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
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
    fn autodiff_backward_global_grad_clip_and_checkpoint_roundtrip() {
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
        let eq_t = Tensor::<1, Int>::from_data(out.char_equip_ids.as_slice(), &train_device)
            .reshape([n, CHAR_EQUIP_SLOTS]);
        let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), &train_device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &train_device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let f0 = model.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        let before_vals: Vec<f32> = f0.v_oracle_logits.clone().into_data().try_to_vec().unwrap();

        let loss = (f0.v_oracle_logits.clone() * f0.v_oracle_logits).mean()
            + (f0.oracle_win_logit.clone() * f0.oracle_win_logit).mean()
            + (f0.p_win_logit.clone() * f0.p_win_logit).mean()
            + (f0.belief_pred.clone() * f0.belief_pred).mean()
            + (f0.aux_eor_hp.clone() * f0.aux_eor_hp).mean()
            + (f0.aux_eor_ko.clone() * f0.aux_eor_ko).mean()
            + (f0.aux_char_surv.clone() * f0.aux_char_surv).mean()
            - (f0.log_probs * msk_t.clone()).mean();
        let loss_val: f32 = loss.clone().into_scalar::<f32>();
        assert!(loss_val.is_finite());
        let mut grads = GradientsParams::from_grads(loss.backward(), &model);
        clip_global_grad_norm(&model, &mut grads, 0.5);
        let updated = optim.step(1e-2, model, grads);

        let infer_net = updated.valid().to_device(&infer_device);
        let obs_i = Tensor::<1>::from_data(out.actor_obs.as_slice(), &infer_device)
            .reshape([n, ACTOR_OBS_DIM]);
        let tok_i = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), &infer_device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let eq_i = Tensor::<1, Int>::from_data(out.char_equip_ids.as_slice(), &infer_device)
            .reshape([n, CHAR_EQUIP_SLOTS]);
        let priv_i = Tensor::<1>::from_data(out.critic_priv.as_slice(), &infer_device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_i = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &infer_device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let fa = infer_net.forward_all(
            obs_i.clone(),
            tok_i.clone(),
            eq_i.clone(),
            priv_i.clone(),
            msk_i.clone(),
        );
        let lp_saved = fa.log_probs;
        let after_vals: Vec<f32> = fa.v_oracle_logits.into_data().try_to_vec().unwrap();
        assert!(after_vals.iter().all(|v| v.is_finite()));
        assert_ne!(
            before_vals, after_vals,
            "AdamW update must change network predictions"
        );

        let ckpt_path = std::env::temp_dir().join("retaim_ai_v35_unit_test_ckpt.mpk");
        let ckpt_str = ckpt_path.to_str().unwrap();
        save_checkpoint(&infer_net, ckpt_str);
        let reloaded = load_checkpoint(&cfg, ckpt_str, &infer_device);
        let (lp_reloaded, _) = reloaded.forward_policy(obs_i, tok_i, eq_i, msk_i);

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
            scfg,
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
    fn rnad_ppo_stratified_pfsp_full_resume_persistence_runs_end_to_end() {
        use crate::ppo::{PpoConfig, run_ppo_training};

        let device = Device::default();
        let stem =
            std::env::temp_dir().join(format!("retaim_sota_v35_rnad_{}", std::process::id()));
        let ckpt_path = stem.with_extension("mpk");
        let stem_str = stem.to_str().unwrap();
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
            pfsp_pool_size: 4,
            pfsp_snapshot_every: 1,
            log_every: 0,
            eval_every: 0,
            save_every: 0,
            save_path: ckpt_path.to_str().unwrap().to_string(),
            ..PpoConfig::default()
        };
        run_ppo_training(&cfg, &device);

        let ema_path = format!("{stem_str}.ema.bpk");
        let optim_path = format!("{stem_str}.optim.mpk");
        let rnad_path = format!("{stem_str}.rnad.mpk");
        let state_path = format!("{stem_str}.state.json");
        let meta_path = format!("{stem_str}.meta.json");

        assert!(ckpt_path.exists(), "must write model checkpoint .mpk");
        assert!(
            std::path::Path::new(&ema_path).exists(),
            "must write EMA policy weights .ema.bpk"
        );
        assert!(
            std::path::Path::new(&optim_path).exists(),
            "must write optimizer .optim.mpk"
        );
        assert!(
            std::path::Path::new(&rnad_path).exists(),
            "must write R-NaD ref .rnad.mpk"
        );
        assert!(
            std::path::Path::new(&state_path).exists(),
            "must write full resume .state.json"
        );
        assert!(
            std::path::Path::new(&meta_path).exists(),
            "must write .meta.json"
        );

        let st_before: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
        assert_eq!(st_before["update"], 2);
        assert_eq!(st_before["global_steps"], 64);

        // Full `--resume` must reload model + optim + rnad + state.json and advance `update` -> 3!
        let resume_cfg = PpoConfig {
            total_updates: 1,
            resume_path: Some(ckpt_path.to_str().unwrap().to_string()),
            ..cfg
        };
        run_ppo_training(&resume_cfg, &device);
        let st_after: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
        assert_eq!(st_after["update"], 3);
        assert_eq!(st_after["global_steps"], 96);

        for p in [
            ckpt_path.to_str().unwrap(),
            &ema_path,
            &optim_path,
            &rnad_path,
            &state_path,
            &meta_path,
            &format!("{}.metrics.jsonl", stem_str),
        ] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(format!("{stem_str}.pfsp"));
    }

    #[test]
    fn focus_decks_1vn_and_granular_metrics_jsonl_work() {
        use crate::ppo::{PpoConfig, resolve_deck_pool, resolve_focus_deck_pool, run_ppo_training};
        use retaim_core::deck_pool::DeckPool;

        let classic = DeckPool::builtin_classic();
        let focus_spec = "classic";
        let focus_pool = resolve_focus_deck_pool(focus_spec);
        let focus_deck = focus_pool.decks[0].clone();
        let single_focus = DeckPool::from_owned("single_focus", vec![focus_deck.clone()]).unwrap();
        let env = RustBatchEnv::with_focus_decks(
            8,
            99,
            0.0,
            classic.clone(),
            0.0,
            Some(single_focus.clone()),
            1.0,
        );
        for i in 0..8 {
            let [c0, c1] = env.seat_char_ids(i);
            assert!(
                c0 == focus_deck.characters || c1 == focus_deck.characters,
                "env {i} missing focus deck on either seat: {c0:?} vs {c1:?}"
            );
        }

        // Verify share-code resolution works too
        let code = "J0Di9G0YHaHhiuEbJ6Hyun8gCTJxA7kgDEKgBMogDWKQBtkjIYLSR0QkJHJSakUmD6AA";
        let from_code = resolve_focus_deck_pool(code);
        assert_eq!(from_code.len(), 1);
        assert_eq!(from_code.decks[0].characters, [1614, 1612, 1315]);

        let device = Device::default();
        let stem =
            std::env::temp_dir().join(format!("retaim_v4_metrics_test_{}", std::process::id()));
        let ckpt = stem.with_extension("mpk");
        let metrics_path = format!("{}.metrics.jsonl", stem.to_str().unwrap());
        let cfg = PpoConfig {
            num_envs: 4,
            rollout_steps: 8,
            total_updates: 2,
            minibatch_size: 16,
            ppo_epochs: 1,
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            decks_path: Some("classic".to_string()),
            focus_decks_path: Some(code.to_string()),
            focus_ratio: 0.85,
            mix_random: 0.1,
            log_every: 1,
            eval_every: 0,
            save_every: 0,
            save_path: ckpt.to_str().unwrap().to_string(),
            ..PpoConfig::default()
        };
        let _ = resolve_deck_pool(Some("classic"));
        run_ppo_training(&cfg, &device);

        let content = std::fs::read_to_string(&metrics_path).expect("metrics.jsonl created");
        let lines: Vec<serde_json::Value> = content
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid json line"))
            .collect();
        assert!(lines.len() >= 3, "expected config + 2 train lines");
        assert_eq!(lines[0]["type"], "config");
        assert_eq!(lines[0]["arch"], retaim_env::ARCH_NAME);
        let tr = lines.iter().find(|x| x["type"] == "train").unwrap();
        for key in [
            "loss",
            "pg_loss",
            "v_oracle_loss",
            "v_pub_loss",
            "belief_loss",
            "aux_eor_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "rnad_kl",
            "grad_norm",
            "v_oracle_ev",
            "v_pub_ev",
            "pwin_brier",
            "avg_rounds",
        ] {
            let v = tr[key]
                .as_f64()
                .unwrap_or_else(|| panic!("missing finite metric {key}"));
            assert!(v.is_finite(), "metric {key} not finite: {v}");
        }
        assert!(tr.get("focus_games").is_some(), "missing focus_games");
        assert!(
            tr.get("pfsp_anchors_wr").is_some(),
            "missing pfsp_anchors_wr"
        );

        let stem_str = stem.to_str().unwrap();
        for p in [
            ckpt.to_str().unwrap(),
            &format!("{stem_str}.ema.bpk"),
            &format!("{stem_str}.optim.mpk"),
            &format!("{stem_str}.rnad.mpk"),
            &format!("{stem_str}.state.json"),
            &format!("{stem_str}.meta.json"),
            &metrics_path,
        ] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(format!("{stem_str}.pfsp"));
    }

    #[test]
    fn presets_precision_generalization_suite_and_range_step_equivalence() {
        use crate::ppo::{
            PpoConfig, argmax_masked, evaluate_generalization_suite, parse_precision_dtype,
            resolve_deck_pool,
        };
        use burn::tensor::FloatDType;

        for (name, exp_envs, exp_d, exp_l) in [
            ("m4", 128, 128, 3),
            ("m4-pro", 256, 192, 4),
            ("l4", 2048, 256, 4),
            ("cpu", 32, 64, 2),
        ] {
            let c = PpoConfig::from_preset(name);
            assert_eq!(c.num_envs, exp_envs);
            assert_eq!(c.d_model, exp_d);
            assert_eq!(c.n_layers, exp_l);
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

        assert_eq!(parse_precision_dtype("f16"), FloatDType::F16);
        assert_eq!(parse_precision_dtype("FP16"), FloatDType::F16);
        assert_eq!(parse_precision_dtype("bf16"), FloatDType::BF16);
        assert_eq!(parse_precision_dtype("f32"), FloatDType::F32);
        assert_eq!(parse_precision_dtype("unknown"), FloatDType::F32);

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
    fn edge_cases_single_env_zero_rnad_invalid_action_and_terminal_puct() {
        use crate::ppo::{PpoConfig, run_ppo_training};
        use crate::search_nn::{BeliefSearchConfig, belief_puct_search};
        use retaim_core::REGISTRY_V2;
        use retaim_core::deck_pool::DeckPool;
        use retaim_core::v2::game::GameV2;
        use retaim_core::v2::state::GameConfigV2;
        use retaim_core::v2::types::PhaseKind;

        let device = Device::default();
        let stem = std::env::temp_dir().join(format!("retaim_edge_v35_{}", std::process::id()));
        let ckpt = stem.with_extension("mpk");
        let cfg = PpoConfig {
            num_envs: 1,
            rollout_steps: 4,
            total_updates: 1,
            minibatch_size: 0,
            ppo_epochs: 1,
            d_model: 32,
            n_heads: 2,
            n_layers: 1,
            rnad_eta: 0.0,
            pfsp_pool_size: 0,
            mix_random: 1.5,
            log_every: 0,
            eval_every: 0,
            save_every: 0,
            save_path: ckpt.to_str().unwrap().to_string(),
            ..PpoConfig::default()
        };
        run_ppo_training(&cfg, &device);
        let stem_str = stem.to_str().unwrap();
        for p in [
            ckpt.to_str().unwrap(),
            &format!("{stem_str}.ema.bpk"),
            &format!("{stem_str}.optim.mpk"),
            &format!("{stem_str}.rnad.mpk"),
            &format!("{stem_str}.state.json"),
            &format!("{stem_str}.meta.json"),
        ] {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_dir_all(format!("{stem_str}.pfsp"));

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
    fn amp_unscaled_grad_clip_and_compute_cast_preserve_master_fp32_updates() {
        use burn::optim::{AdamWConfig, GradientsParams};

        let device = Device::default();
        let train_device = Device::autodiff(device.clone());
        let cfg = RetaimNetConfig::new()
            .with_d_model(32)
            .with_n_heads(2)
            .with_n_layers(1);
        let model = cfg.init(&train_device);

        let n = 4usize;
        let mut env = RustBatchEnv::new(n, 55, 0.0);
        let mut out = StepBatchOut::new(n);
        env.reset_all_into(&mut out);

        let obs_t = Tensor::<1>::from_data(out.actor_obs.as_slice(), &train_device)
            .reshape([n, ACTOR_OBS_DIM]);
        let tok_t = Tensor::<1, Int>::from_data(out.token_ids.as_slice(), &train_device)
            .reshape([n, NUM_ENTITY_TOKENS]);
        let eq_t = Tensor::<1, Int>::from_data(out.char_equip_ids.as_slice(), &train_device)
            .reshape([n, CHAR_EQUIP_SLOTS]);
        let priv_t = Tensor::<1>::from_data(out.critic_priv.as_slice(), &train_device)
            .reshape([n, PRIVILEGED_DIM]);
        let msk_t = Tensor::<1>::from_data(out.action_mask_f32.as_slice(), &train_device)
            .reshape([n, ACTION_SPACE_SIZE]);

        let f1 = model.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        let loss = (f1.v_oracle_logits.clone() * f1.v_oracle_logits).mean()
            + (f1.p_win_logit.clone() * f1.p_win_logit).mean()
            + (f1.belief_pred.clone() * f1.belief_pred).mean()
            - (f1.log_probs * msk_t.clone()).mean();

        let mut g_ref = GradientsParams::from_grads(loss.backward(), &model);
        clip_global_grad_norm(&model, &mut g_ref, 0.5);

        let f2 = model.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        let loss2 = (f2.v_oracle_logits.clone() * f2.v_oracle_logits).mean()
            + (f2.p_win_logit.clone() * f2.p_win_logit).mean()
            + (f2.belief_pred.clone() * f2.belief_pred).mean()
            - (f2.log_probs * msk_t.clone()).mean();
        let scale = 128.0f32;
        let mut g_scaled = GradientsParams::from_grads(loss2.mul_scalar(scale).backward(), &model);
        clip_global_grad_norm_unscaled(&model, &mut g_scaled, 0.5, 1.0 / scale);

        let mut optim1 = AdamWConfig::new().init();
        let mut optim2 = AdamWConfig::new().init();
        let m1 = optim1.step(1e-2, model.clone(), g_ref);
        let m2 = optim2.step(1e-2, model.clone(), g_scaled);

        let o1 = m1.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        let o2 = m2.forward_all(
            obs_t.clone(),
            tok_t.clone(),
            eq_t.clone(),
            priv_t.clone(),
            msk_t.clone(),
        );
        let a: Vec<f32> = o1.v_oracle_logits.into_data().try_to_vec().unwrap();
        let b: Vec<f32> = o2.v_oracle_logits.into_data().try_to_vec().unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-4, "unscaled clip mismatch: {x} vs {y}");
        }

        #[cfg(any(feature = "metal", feature = "cuda"))]
        {
            use burn::tensor::FloatDType;
            let amp_model = model.cast_amp_compute(FloatDType::F16);
            let fa = amp_model.forward_all(
                obs_t.clone().cast(FloatDType::F16),
                tok_t.clone(),
                eq_t.clone(),
                priv_t.clone().cast(FloatDType::F16),
                msk_t.clone(),
            );
            let loss_a = (fa.v_oracle_logits.clone() * fa.v_oracle_logits).mean()
                + (fa.p_win_logit.clone() * fa.p_win_logit).mean()
                + (fa.belief_pred.clone() * fa.belief_pred).mean()
                - (fa.log_probs * msk_t.clone()).mean();
            let mut g_amp =
                GradientsParams::from_grads(loss_a.mul_scalar(scale).backward(), &model);
            clip_global_grad_norm_unscaled(&model, &mut g_amp, 0.5, 1.0 / scale);
            let mut optim3 = AdamWConfig::new().init();
            let m3 = optim3.step(1e-2, model, g_amp);
            let o3 = m3.forward_all(obs_t, tok_t, eq_t, priv_t, msk_t);
            let c: Vec<f32> = o3.v_oracle_logits.into_data().try_to_vec().unwrap();
            assert!(c.iter().all(|v| v.is_finite()));
        }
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
            lg.ensure_started(1234, my_who, "bot", "http://local", &deck, None, None);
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

        // Case 3: DRAW/UNKNOWN stays "unknown" when both alive, "normal" when a side hit 0 alive.
        let end_unk = run_case("draw_unk_alive", "DRAW/UNKNOWN", &rpc_r1, &[], 0);
        assert_eq!(end_unk["end_reason"], "unknown");
        let notif_r2_opp_dead = pb::State {
            round_number: 2,
            player: vec![
                mk_player(&[(1301, false)], false),
                mk_player(&[(1101, true)], false),
            ],
            ..Default::default()
        };
        let end_unk_ko = run_case(
            "draw_unk_ko",
            "DRAW/UNKNOWN",
            &rpc_r1,
            &[notif_r2_opp_dead],
            0,
        );
        assert_eq!(end_unk_ko["end_reason"], "normal");
        assert_eq!(end_unk_ko["opp_alive_chars"], 0);
    }
}
