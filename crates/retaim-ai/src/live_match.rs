// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Live match runner, structured `MatchThoughtLogger` telemetry, adaptive move-timer
// budgeting, and UTC/game-log utilities shared by `bot`, `koth`, and `bot-service`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action};
use retaim_core::encoder::MY_DECK_SLOTS;
use retaim_core::v2::types::PhaseKind;
use retaim_proto::bridge::{ShadowSession, rl_index_to_pb_response_with_pv_and_sub};
use retaim_proto::client::{
    CreateRoomOptions, DeckPayload, DeleteRoomOutcome, RoomCleanupHandle, RpcTimer, ServerBotClient,
};
use retaim_proto::pb;
use retaim_search::search_nn::{
    BeliefSearchConfig, MatchEvalCache, OppDeckEvidence, SearchCarryover,
    belief_puct_search_blind_detailed_with_eval_cache_and_carryover,
};
use serde_json::json;

use crate::checkpoint;
use crate::inference::SearchEvaluator;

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

pub(crate) fn utc_timestamp_compact() -> String {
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

pub(crate) fn save_official_game_log(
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

fn format_candidate_pv(c: &retaim_search::search_nn::SearchCandidate) -> Vec<serde_json::Value> {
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

pub(crate) fn count_alive_chars(state: &pb::State, who: usize) -> Option<usize> {
    let p = state.player.get(who)?;
    if p.character.is_empty() {
        return None;
    }
    Some(p.character.iter().filter(|c| !c.defeated).count())
}

pub(crate) struct MatchThoughtLogger {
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
    pub(crate) fn new(log_dir: Option<&Path>, room_id: i64) -> Self {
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

    pub(crate) fn observe_notification_state(&mut self, state: &pb::State, my_who: usize) {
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
        search_dec: Option<&retaim_search::search_nn::SearchDecision>,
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
                    .and_then(|p| crate::safetensors_io::read_safetensors_header(p).ok())
                    .and_then(|hdr| {
                        crate::safetensors_io::safetensors_metadata(&hdr).remove("arch")
                    })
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
pub(crate) fn compute_adaptive_move_cap(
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

    run_live_client_match(
        eval,
        client,
        cfg,
        in_match,
        shutdown_requested,
        on_room_done,
    )
}

/// Run an active live room match on an already-connected [`ServerBotClient`].
/// Shared by `retaim-ai bot`, `retaim-ai koth`, and `retaim-ai bot-service`.
pub(crate) fn run_live_client_match<E: SearchEvaluator + ?Sized>(
    eval: &E,
    client: ServerBotClient,
    cfg: &LiveRoomConfig<'_>,
    in_match: &AtomicBool,
    shutdown_requested: &AtomicBool,
    on_room_done: impl FnOnce(),
) -> LiveMatchOutcome {
    let pfx = cfg.log_prefix.unwrap_or("");
    let tag_sp = if pfx.is_empty() { "" } else { " " };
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
        || {
            cfg.room_id.is_none()
                && shutdown_requested.load(Ordering::SeqCst)
                && !in_match.load(Ordering::SeqCst)
        },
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
                    legal_probs.truncate(retaim_search::search_nn::MAX_REPORTED_CANDIDATES);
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut lg = MatchThoughtLogger::new(Some(&dir), 12345);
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
        let mut lg = MatchThoughtLogger::new(Some(&dir), 12346);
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

        let resp_lethal = build_live_pb_response_with_pv_sub_and_lethal(
            &state, 0, &req, chosen_idx, 0, None, true,
        );
        match resp_lethal.response.unwrap() {
            pb::response::Response::Action(ar) => {
                assert_eq!(ar.chosen_action_index, 0);
                assert_eq!(ar.used_dice, vec![pyro]);
            }
            other => panic!("expected Action response, got {other:?}"),
        }

        let resp_normal = build_live_pb_response_with_pv_sub_and_lethal(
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
        assert_eq!(extract_same_round_pv_followup(Some(&dec), 12, 0), Some(17));
        dec.top_candidates[0].pv_is_same_round_action[..4]
            .copy_from_slice(&[false, true, false, false]);
        assert_eq!(extract_same_round_pv_followup(Some(&dec), 12, 0), None);
    }
}
