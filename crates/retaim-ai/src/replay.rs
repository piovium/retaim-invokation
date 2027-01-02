// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Pure-Rust `SerializedLog -> GameV2` Action-phase hydrator powering:
// - `retaim-ai analyze <replay.json>`: per-turn blunder & missed-lethal audit (PII-sanitized)
// - `retaim-ai puzzle-mine <file_or_dir>`: CPU forced-lethal puzzle extraction (JSONL, zero PII)
//
// Uses dynamic `RegistryV2` metadata (`var_configs`, `var_names`, `is_core_char_var_name`)
// with zero per-card `official_id ==` branches and hard-capped DAG-bomb-safe `store` traversal.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use retaim_core::REGISTRY_V2;
use retaim_core::action::{ACTION_SPACE_SIZE, Action, IDX_DECLARE_END};
use retaim_core::encoder::{
    ACTOR_OBS_DIM, CHAR_EQUIP_SLOTS, NUM_ENTITY_TOKENS, encode_actor_features,
    threat_bucket_for_def,
};
use retaim_core::v2::defs::{RegistryV2, target_bank};
use retaim_core::v2::events::{PlayTargetMode, SkillRef};
use retaim_core::v2::game::GameV2;
use retaim_core::v2::primitives::is_core_char_var_name;
use retaim_core::v2::query_rt::find_entity_info;
use retaim_core::v2::resolver::{ContStack, PendingRequestCtx, initiative_skills_of_player};
use retaim_core::v2::state::{
    AttachmentInst, CardInst, CharEntityInst, CharInst, CombatStatusInst, ExtensionsState,
    GameConfigV2, GameStateV2, MAX_ATTACHMENTS_PER_PLAYER, MAX_CHAR_ENTITIES, MAX_CHARS,
    MAX_COMBAT_STATUSES, MAX_HANDS, MAX_INITIAL_PILE, MAX_PILE, MAX_REMOVED_PER_PLAYER,
    MAX_SUMMONS, MAX_SUPPORTS, PlayerStateV2, RemovedInst, RngV2, SummonInst, SupportInst,
    WaitingV2,
};
use retaim_core::v2::types::{
    AuraKind, DefIdx, DiceKind, EntryStatusKind, INVALID_DEF, PhaseKind, PlungingKind, SkillKind,
    Uid, VarConfig, tag_bit,
};
use retaim_infer_metal::MetalBatchEvaluator;
use retaim_search::{SearchEvaluator, find_forced_lethal_line, find_forced_lethal_line_with_sub};
use serde_json::{Value, json};

#[cfg(feature = "burn-infer")]
use crate::Device;
#[cfg(feature = "burn-infer")]
use crate::checkpoint::{PresetConfig, load_model_for_inference};
#[cfg(feature = "burn-infer")]
use crate::inference::DirectEvaluator;
use crate::inference::warmup_native_metal;
#[cfg(feature = "burn-infer")]
use crate::model_v7::LoadedModel;
use crate::{arg_val, parse_arg, validate_cli_flags};
#[cfg(feature = "burn-infer")]
use crate::{init_optimal_device, resolve_model_config};

const MAX_REF_HOPS: usize = 64;
const MAX_STORE_NODES_PER_ENTRY: usize = 20_000;

/// Per-phase breakdown of hydrated decision snapshots and fail-closed prompt skips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HydratedPhaseCounts {
    pub action: usize,
    pub init_hands: usize,
    pub init_actives: usize,
    pub death_switch: usize,
    pub reroll_dice: usize,
    pub select_card: usize,
    pub select_option: usize,
    pub skipped_incomplete_prompts: usize,
}

impl HydratedPhaseCounts {
    fn record_waiting(&mut self, waiting: WaitingV2) {
        match waiting {
            WaitingV2::Action { .. } => self.action += 1,
            WaitingV2::SwitchHands { .. } => self.init_hands += 1,
            WaitingV2::ChooseActive { is_init: true, .. } => self.init_actives += 1,
            WaitingV2::ChooseActive { is_init: false, .. } => self.death_switch += 1,
            WaitingV2::RerollDice { .. } => self.reroll_dice += 1,
            WaitingV2::SelectCard { .. } => self.select_card += 1,
            WaitingV2::SelectOption { .. } => self.select_option += 1,
            WaitingV2::GameOver => {}
        }
    }

    fn to_json(self) -> Value {
        json!({
            "action": self.action,
            "init_hands": self.init_hands,
            "init_actives": self.init_actives,
            "death_switch": self.death_switch,
            "reroll_dice": self.reroll_dice,
            "select_card": self.select_card,
            "select_option": self.select_option,
            "skipped_incomplete_prompts": self.skipped_incomplete_prompts,
        })
    }
}

/// Hydrated decision snapshot extracted from an upstream `SerializedLog` entry.
#[derive(Clone, Debug)]
pub struct HydratedTurn {
    pub log_idx: usize,
    pub round: u8,
    pub actor: u8,
    pub game: GameV2,
    /// If the match reached `gameEnd` or `winner != None` before the next round/actor switched,
    /// stores the winning seat (`0`/`1`, or `255` on draw).
    pub closed_out_winner: Option<u8>,
    /// True when this `Action` snapshot is the final pre-`end` turn where the opponent already
    /// declared end and the immediately following same-round log entry transitions to `end`
    /// (proving the actor played `DeclareEnd`).
    pub ended_round_by_declare_end: bool,
}

/// Optional sidecar hints parsed fail-closed from a sibling `<stem>.think.jsonl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HydrateHints {
    pub sidecar_winner: Option<u8>,
    pub sidecar_ended_by_ko: bool,
}

/// Source of `HydratedReplay::final_winner`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WinnerSource {
    #[default]
    None,
    StateLog,
    ThinkSidecar,
}

/// Complete sanitized replay hydrated strictly from `store` + `log` (zero `profile` / PII).
#[derive(Clone, Debug)]
pub struct HydratedReplay {
    /// Deterministic FNV-1a hex hash of the replay bytes (no file path / player ID).
    pub source_hash: String,
    pub turns: Vec<HydratedTurn>,
    pub final_winner: Option<u8>,
    pub winner_source: WinnerSource,
    /// `Some(true)` if the losing seat had 0 alive characters at the terminal snapshot (KO),
    /// `Some(false)` if the losing seat still had >= 1 alive character (concede/forfeit),
    /// `None` if undecided, draw, or missing player data.
    pub ended_by_ko: Option<bool>,
    /// True when `final_winner` is `None` yet the final complete snapshot has all characters
    /// defeated on at least one side (standalone KO log missing `winner` and sidecar).
    pub looks_like_ko_without_winner: bool,
    pub skipped_entries: usize,
    pub phase_counts: HydratedPhaseCounts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplayRoomId {
    Absent,
    Known(i64),
    Conflict,
}

fn parse_room_id_from_stem(stem: &str) -> Option<i64> {
    stem.rsplit_once("_room")
        .and_then(|(_, rest)| rest.parse::<i64>().ok())
}

fn extract_replay_room_id(replay_path: &Path, json_str: &str) -> ReplayRoomId {
    let stem_rid = replay_path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(parse_room_id_from_stem);
    let json_rid = serde_json::from_str::<Value>(json_str).ok().and_then(|v| {
        v.get("room_id")
            .or_else(|| v.get("roomId"))
            .and_then(Value::as_i64)
    });
    match (stem_rid, json_rid) {
        (Some(a), Some(b)) if a != b => ReplayRoomId::Conflict,
        (Some(a), _) => ReplayRoomId::Known(a),
        (None, Some(b)) => ReplayRoomId::Known(b),
        (None, None) => ReplayRoomId::Absent,
    }
}

/// Fail-closed lookup of sibling `<stem>.think.jsonl` `match_end` winner/KO metadata.
/// Rejects multi-`match_start` / multi-`match_end` concatenated logs, mismatched `room_id`s,
/// and non-canonical outcomes (`"UNKNOWN"`, `"DRAW/UNKNOWN"`, etc.). Maps `"DRAW"` -> `Some(255)`.
fn load_think_sidecar_hints(replay_path: &Path, replay_rid: ReplayRoomId) -> HydrateHints {
    if replay_rid == ReplayRoomId::Conflict {
        return HydrateHints::default();
    }
    let Some(stem) = replay_path.file_stem().and_then(|s| s.to_str()) else {
        return HydrateHints::default();
    };
    let sidecar_path = replay_path.with_file_name(format!("{stem}.think.jsonl"));
    if !fs::symlink_metadata(&sidecar_path).is_ok_and(|m| m.is_file()) {
        return HydrateHints::default();
    }
    let Ok(raw) = fs::read_to_string(&sidecar_path) else {
        return HydrateHints::default();
    };
    let mut match_start_count = 0usize;
    let mut match_end_count = 0usize;
    let mut ms_room_id: Option<i64> = None;
    let mut ms_my_who: Option<u8> = None;
    let mut me_room_id: Option<i64> = None;
    let mut me_winner: Option<u8> = None;
    let mut me_ended_by_ko = false;

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(t) else {
            continue;
        };
        match v.get("type").and_then(Value::as_str) {
            Some("match_start") => {
                match_start_count += 1;
                if match_start_count > 1 {
                    return HydrateHints::default();
                }
                ms_room_id = v.get("room_id").and_then(Value::as_i64);
                ms_my_who = v
                    .get("my_who")
                    .and_then(Value::as_u64)
                    .filter(|&w| w <= 1)
                    .map(|w| w as u8);
            }
            Some("match_end") => {
                match_end_count += 1;
                if match_end_count > 1 {
                    return HydrateHints::default();
                }
                me_room_id = v.get("room_id").and_then(Value::as_i64);
                let me_who = v
                    .get("my_who")
                    .and_then(Value::as_u64)
                    .filter(|&w| w <= 1)
                    .map(|w| w as u8)
                    .or(ms_my_who);
                let explicit_winner = v.get("winner").and_then(Value::as_i64).and_then(|w| {
                    if (0..=1).contains(&w) {
                        Some(w as u8)
                    } else if w == 2 {
                        Some(255)
                    } else {
                        None
                    }
                });
                let parsed_winner = match v.get("outcome").and_then(Value::as_str) {
                    Some("DRAW") => {
                        if let Some(ew) = explicit_winner
                            && ew != 255
                        {
                            return HydrateHints::default();
                        }
                        Some(255)
                    }
                    Some("WIN") => {
                        let Some(me) = me_who else {
                            return HydrateHints::default();
                        };
                        if let Some(ew) = explicit_winner
                            && ew != me
                        {
                            return HydrateHints::default();
                        }
                        Some(me)
                    }
                    Some("LOSS") => {
                        let Some(me) = me_who else {
                            return HydrateHints::default();
                        };
                        let opp = me ^ 1;
                        if let Some(ew) = explicit_winner
                            && ew != opp
                        {
                            return HydrateHints::default();
                        }
                        Some(opp)
                    }
                    Some(_) => return HydrateHints::default(),
                    None => match explicit_winner {
                        Some(w @ (0 | 1 | 255)) => Some(w),
                        _ => return HydrateHints::default(),
                    },
                };
                me_winner = parsed_winner;
                if let Some(w) = parsed_winner.filter(|&w| w <= 1) {
                    let end_reason = v.get("end_reason").and_then(Value::as_str);
                    let my_alive = v.get("my_alive_chars").and_then(Value::as_u64);
                    let opp_alive = v.get("opp_alive_chars").and_then(Value::as_u64);
                    let loser_alive = if let Some(me) = me_who {
                        if w == me { opp_alive } else { my_alive }
                    } else {
                        None
                    };
                    me_ended_by_ko = if end_reason == Some("concede") {
                        false
                    } else if loser_alive == Some(0) {
                        true
                    } else {
                        end_reason == Some("normal") && loser_alive.is_none()
                    };
                }
            }
            _ => {}
        }
    }

    if match_start_count != 1 || match_end_count != 1 {
        return HydrateHints::default();
    }
    if let (Some(a), Some(b)) = (ms_room_id, me_room_id)
        && a != b
    {
        return HydrateHints::default();
    }
    let sidecar_rid = me_room_id.or(ms_room_id);
    if let (ReplayRoomId::Known(rr), Some(sr)) = (replay_rid, sidecar_rid)
        && rr != sr
    {
        return HydrateHints::default();
    }
    HydrateHints {
        sidecar_winner: me_winner,
        sidecar_ended_by_ko: me_ended_by_ko,
    }
}

fn hydrate_replay_file(
    reg: &RegistryV2,
    replay_path: &Path,
    json_str: &str,
) -> Result<HydratedReplay, String> {
    let rid = extract_replay_room_id(replay_path, json_str);
    let hints = load_think_sidecar_hints(replay_path, rid);
    hydrate_serialized_log_with_hints(reg, json_str, hints)
}

#[derive(Default)]
struct UidMapper {
    map: HashMap<i64, Uid>,
    next: u16,
}

impl UidMapper {
    fn map_or_alloc(&mut self, raw_id: Option<i64>) -> Result<Uid, String> {
        if let Some(id) = raw_id
            && let Some(&u) = self.map.get(&id)
        {
            return Ok(u);
        }
        if self.next == u16::MAX {
            return Err("hydrated snapshot exceeded u16 Uid capacity".to_string());
        }
        self.next += 1;
        let u = Uid(self.next);
        if let Some(id) = raw_id {
            self.map.insert(id, u);
        }
        Ok(u)
    }

    fn get(&self, raw_id: i64) -> Option<Uid> {
        self.map.get(&raw_id).copied()
    }
}

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Follow `{"$": idx}` reference hops in `store` with hard hop cap and cycle detection.
fn deref_ref<'a>(store: &'a [Value], mut v: &'a Value) -> Result<&'a Value, String> {
    let mut seen: [usize; 16] = [usize::MAX; 16];
    let mut seen_len = 0usize;
    for _ in 0..MAX_REF_HOPS {
        let Some(obj) = v.as_object() else {
            return Ok(v);
        };
        let Some(ref_val) = obj.get("$") else {
            return Ok(v);
        };
        if obj.len() != 1 {
            return Ok(v);
        }
        let Some(idx) = ref_val.as_u64().and_then(|u| usize::try_from(u).ok()) else {
            return Err("invalid `$` store reference index".to_string());
        };
        if seen[..seen_len].contains(&idx) {
            return Err(format!("cyclic `$` store reference at index {idx}"));
        }
        if seen_len < seen.len() {
            seen[seen_len] = idx;
            seen_len += 1;
        }
        v = store
            .get(idx)
            .ok_or_else(|| format!("out-of-bounds `$` store reference index {idx}"))?;
    }
    Err(format!(
        "store reference depth exceeded {MAX_REF_HOPS} hops"
    ))
}

fn get_field_ref<'a>(
    store: &'a [Value],
    v: &'a Value,
    key: &str,
) -> Result<Option<&'a Value>, String> {
    let obj = deref_ref(store, v)?;
    let Some(raw) = obj.as_object().and_then(|m| m.get(key)) else {
        return Ok(None);
    };
    deref_ref(store, raw).map(Some)
}

fn get_array_ref<'a>(store: &'a [Value], v: &'a Value) -> Result<Option<&'a [Value]>, String> {
    Ok(deref_ref(store, v)?.as_array().map(Vec::as_slice))
}

fn get_def_id_ref(store: &[Value], v: &Value) -> Result<Option<u32>, String> {
    let Some(def_raw) = get_field_ref(store, v, "definition")? else {
        return Ok(None);
    };
    let Some(id_val) = get_field_ref(store, def_raw, "id")? else {
        return Ok(None);
    };
    Ok(id_val.as_u64().and_then(|x| u32::try_from(x).ok()))
}

fn get_i64_field(store: &[Value], v: &Value, key: &str) -> Result<Option<i64>, String> {
    Ok(get_field_ref(store, v, key)?.and_then(Value::as_i64))
}

fn get_i32_field(store: &[Value], v: &Value, key: &str) -> Result<Option<i32>, String> {
    Ok(get_i64_field(store, v, key)?.and_then(|x| i32::try_from(x).ok()))
}

fn get_bool_field(store: &[Value], v: &Value, key: &str) -> Result<Option<bool>, String> {
    Ok(get_field_ref(store, v, key)?.and_then(Value::as_bool))
}

fn get_str_field<'a>(
    store: &'a [Value],
    v: &'a Value,
    key: &str,
) -> Result<Option<&'a str>, String> {
    Ok(get_field_ref(store, v, key)?.and_then(Value::as_str))
}

fn parse_phase_str(s: &str) -> Option<PhaseKind> {
    match s {
        "initHands" => Some(PhaseKind::InitHands),
        "initActives" => Some(PhaseKind::InitActives),
        "roll" => Some(PhaseKind::Roll),
        "action" => Some(PhaseKind::Action),
        "end" => Some(PhaseKind::End),
        "gameEnd" => Some(PhaseKind::GameEnd),
        _ => None,
    }
}

fn parse_entry_status(v: i64) -> EntryStatusKind {
    match v {
        1 => EntryStatusKind::Pending,
        2 => EntryStatusKind::PendingFromDrawn,
        3 => EntryStatusKind::PendingFromTransform,
        _ => EntryStatusKind::Settled,
    }
}

fn parse_plunging(v: i64) -> PlungingKind {
    match v {
        1 => PlungingKind::Eligible,
        2 => PlungingKind::Consumed,
        _ => PlungingKind::None,
    }
}

fn read_vars_into<const N: usize>(
    reg: &RegistryV2,
    store: &[Value],
    vars_val: Option<&Value>,
    configs: &[VarConfig],
    out: &mut [i32; N],
) -> Result<(), String> {
    for (slot, vc) in configs.iter().enumerate() {
        if slot >= N {
            break;
        }
        out[slot] = vc.initial;
        if let Some(vv) = vars_val {
            let vname = reg.var_names[vc.var_id as usize];
            if let Some(n) = get_i32_field(store, vv, vname)? {
                out[slot] = n;
            }
        }
    }
    Ok(())
}

fn spend_budget(budget: &mut usize) -> Result<(), String> {
    if *budget == 0 {
        return Err("store traversal node budget exceeded (possible DAG bomb)".to_string());
    }
    *budget -= 1;
    Ok(())
}

fn read_attachments(
    reg: &RegistryV2,
    store: &[Value],
    ent_val: &Value,
    host_uid: Uid,
    uids: &mut UidMapper,
    dst: &mut retaim_core::fixed_vec::FixedVec<AttachmentInst, MAX_ATTACHMENTS_PER_PLAYER>,
    node_budget: &mut usize,
) -> Result<(), String> {
    let Some(atts_val) = get_field_ref(store, ent_val, "attachments")? else {
        return Ok(());
    };
    let Some(atts) = get_array_ref(store, atts_val)? else {
        return Ok(());
    };
    for att_raw in atts {
        spend_budget(node_budget)?;
        let att = deref_ref(store, att_raw)?;
        let Some(oid) = get_def_id_ref(store, att)? else {
            continue;
        };
        let Some(def_idx) = reg.find_entity(oid) else {
            continue;
        };
        let raw_id = get_i64_field(store, att, "id")?;
        let uid = uids.map_or_alloc(raw_id)?;
        let entry_status =
            parse_entry_status(get_i64_field(store, att, "entryStatus")?.unwrap_or(0));
        let mut layer = 1i32;
        if let Some(vv) = get_field_ref(store, att, "variables")?
            && let Some(l) = get_i32_field(store, vv, "layer")?
        {
            layer = l;
        }
        let _ = dst.push(AttachmentInst {
            uid,
            host_uid,
            def_idx,
            entry_status,
            layer,
        });
    }
    Ok(())
}

fn parse_extensions(
    reg: &RegistryV2,
    store: &[Value],
    state_val: &Value,
    node_budget: &mut usize,
) -> Result<ExtensionsState, String> {
    let mut ex = ExtensionsState::default();
    let Some(exts_val) = get_field_ref(store, state_val, "extensions")? else {
        return Ok(ex);
    };
    let Some(exts) = get_array_ref(store, exts_val)? else {
        return Ok(ex);
    };
    for raw_ext in exts {
        spend_budget(node_budget)?;
        let ext = deref_ref(store, raw_ext)?;
        let Some(oid) = get_def_id_ref(store, ext)? else {
            continue;
        };
        if let Some(idx) = reg.extensions.iter().position(|d| d.official_id == oid)
            && idx < 16
        {
            ex.active_mask |= 1u16 << idx;
        }
        let Some(st) = get_field_ref(store, ext, "state")? else {
            continue;
        };
        let read_bool_pair =
            |field: &str, default: bool, budget: &mut usize| -> Result<[bool; 2], String> {
                let mut pair = [default, default];
                if let Some(arr_v) = get_field_ref(store, st, field)?
                    && let Some(arr) = get_array_ref(store, arr_v)?
                {
                    for (i, v) in arr.iter().take(2).enumerate() {
                        spend_budget(budget)?;
                        pair[i] = deref_ref(store, v)?.as_bool().unwrap_or(default);
                    }
                }
                Ok(pair)
            };
        let read_u16_pair = |field: &str, budget: &mut usize| -> Result<[u16; 2], String> {
            let mut pair = [0u16, 0u16];
            if let Some(arr_v) = get_field_ref(store, st, field)?
                && let Some(arr) = get_array_ref(store, arr_v)?
            {
                for (i, v) in arr.iter().take(2).enumerate() {
                    spend_budget(budget)?;
                    pair[i] = deref_ref(store, v)?
                        .as_u64()
                        .and_then(|x| u16::try_from(x).ok())
                        .unwrap_or(0);
                }
            }
            Ok(pair)
        };
        let read_def_pair = |field: &str,
                             out: &mut [retaim_core::fixed_vec::FixedVec<DefIdx, 32>; 2],
                             budget: &mut usize|
         -> Result<(), String> {
            if let Some(arr_v) = get_field_ref(store, st, field)?
                && let Some(outer) = get_array_ref(store, arr_v)?
            {
                for (who, inner_v) in outer.iter().take(2).enumerate() {
                    if let Some(inner) = get_array_ref(store, inner_v)? {
                        for item in inner {
                            spend_budget(budget)?;
                            if let Some(id_num) = deref_ref(store, item)?
                                .as_u64()
                                .and_then(|x| u32::try_from(x).ok())
                                && let Some(d_idx) = reg.find_entity(id_num)
                                && !out[who].as_slice().contains(&d_idx)
                            {
                                let _ = out[who].push(d_idx);
                            }
                        }
                    }
                }
            }
            Ok(())
        };
        match oid {
            50002602 => {
                if let Some(arr_v) = get_field_ref(store, st, "absorbed")?
                    && let Some(outer) = get_array_ref(store, arr_v)?
                {
                    for (who, inner_v) in outer.iter().take(2).enumerate() {
                        if let Some(inner) = get_array_ref(store, inner_v)? {
                            for item in inner {
                                spend_budget(node_budget)?;
                                if let Some(v) = deref_ref(store, item)?
                                    .as_u64()
                                    .and_then(|x| u8::try_from(x).ok())
                                    && (1..=7).contains(&v)
                                    && !ex.absorbed[who].as_slice().contains(&v)
                                {
                                    let _ = ex.absorbed[who].push(v);
                                }
                            }
                        }
                    }
                }
            }
            50011013 => ex.frostflake_used = read_bool_pair("used", false, node_budget)?,
            50012176 => ex.lunar_reaction_count = read_u16_pair("reactionCount", node_budget)?,
            50021052 => ex.radiance_in_flux_count = read_u16_pair("usedCount", node_budget)?,
            50211081 => ex.rite_of_resurrection_count = read_u16_pair("count", node_budget)?,
            50301306 => {
                ex.techniques_played_count = read_u16_pair("techniquesPlayedCount", node_budget)?
            }
            50303141 => ex.cold_water_play_card_count = read_u16_pair("count", node_budget)?,
            50311308 => read_def_pair("defIds", &mut ex.non_initial_played, node_budget)?,
            50322022 => {
                ex.disposed_support_count = read_u16_pair("disposedSupportCount", node_budget)?
            }
            50322023 => {
                if let Some(arr_v) = get_field_ref(store, st, "damages")?
                    && let Some(outer) = get_array_ref(store, arr_v)?
                {
                    for (who, inner_v) in outer.iter().take(2).enumerate() {
                        if let Some(inner) = get_array_ref(store, inner_v)? {
                            for item in inner {
                                spend_budget(node_budget)?;
                                if let Some(v) = deref_ref(store, item)?
                                    .as_u64()
                                    .and_then(|x| u8::try_from(x).ok())
                                    && v < 10
                                    && !ex.damage_types[who].as_slice().contains(&v)
                                {
                                    let _ = ex.damage_types[who].push(v);
                                }
                            }
                        }
                    }
                }
            }
            50323006 => read_def_pair("played", &mut ex.card_played, node_budget)?,
            50332024 => ex.lyresong_is_first = read_bool_pair("first", true, node_budget)?,
            50332051 => {
                let sup = read_u16_pair("disposedSupportCount", node_budget)?;
                let sum = read_u16_pair("disposedSummonsCount", node_budget)?;
                ex.disposed_support_and_summons = [(sup[0], sum[0]), (sup[1], sum[1])];
            }
            _ => {}
        }
    }
    Ok(ex)
}

fn hydrate_player(
    reg: &RegistryV2,
    store: &[Value],
    p_val: &Value,
    who: u8,
    initial_char_ids: [u32; MAX_CHARS],
    initial_pile_defs: &[DefIdx],
    uids: &mut UidMapper,
    node_budget: &mut usize,
) -> Result<Option<PlayerStateV2>, String> {
    let mut ps = PlayerStateV2 {
        who,
        initial_char_ids,
        listen_dirty: true,
        declared_end: get_bool_field(store, p_val, "declaredEnd")?.unwrap_or(false),
        has_defeated: get_bool_field(store, p_val, "hasDefeated")?.unwrap_or(false),
        can_charged: get_bool_field(store, p_val, "canCharged")?.unwrap_or(true),
        plunging: parse_plunging(get_i64_field(store, p_val, "plungingStatus")?.unwrap_or(0)),
        legend_used: get_bool_field(store, p_val, "legendUsed")?.unwrap_or(false),
        skip_next_turn: get_bool_field(store, p_val, "skipNextTurn")?.unwrap_or(false),
        defeated_switching: get_bool_field(store, p_val, "defeatedSwitching")?.unwrap_or(false),
        ..PlayerStateV2::default()
    };
    let mut remaining_init: HashMap<DefIdx, usize> = HashMap::new();
    for &d in initial_pile_defs.iter().take(MAX_INITIAL_PILE) {
        let _ = ps.initial_pile_defs.push(d);
        *remaining_init.entry(d).or_insert(0) += 1;
    }

    if let Some(dice_v) = get_field_ref(store, p_val, "dice")?
        && let Some(dice_arr) = get_array_ref(store, dice_v)?
    {
        for dv in dice_arr {
            spend_budget(node_budget)?;
            if let Some(n) = deref_ref(store, dv)?
                .as_u64()
                .and_then(|x| u8::try_from(x).ok())
                && (1..=8).contains(&n)
            {
                ps.dice.add(DiceKind::from_u8(n), 1);
            }
        }
    }

    let Some(chars_v) = get_field_ref(store, p_val, "characters")? else {
        return Ok(None);
    };
    let Some(chars_arr) = get_array_ref(store, chars_v)? else {
        return Ok(None);
    };
    if chars_arr.len() != MAX_CHARS {
        return Ok(None);
    }

    for (slot, ch_raw) in chars_arr.iter().enumerate() {
        if *node_budget == 0 {
            return Err("store traversal node budget exceeded".to_string());
        }
        *node_budget -= 1;
        let ch_v = deref_ref(store, ch_raw)?;
        let Some(oid) = get_def_id_ref(store, ch_v)? else {
            return Ok(None);
        };
        let Some(def_idx) = reg.find_char(oid) else {
            return Ok(None);
        };
        let cdef = &reg.characters[def_idx as usize];
        let raw_id = get_i64_field(store, ch_v, "id")?;
        let uid = uids.map_or_alloc(raw_id)?;
        let vars_v = get_field_ref(store, ch_v, "variables")?;
        let mut ci = CharInst {
            uid,
            def_idx,
            entry_status: parse_entry_status(
                get_i64_field(store, ch_v, "entryStatus")?.unwrap_or(0),
            ),
            hp: cdef.max_health,
            max_hp: cdef.max_health,
            energy: 0,
            max_energy: cdef.max_energy,
            alive: true,
            aura: AuraKind::None,
            extra_vars: [0; 4],
            entities: Default::default(),
        };
        if let Some(vv) = vars_v {
            if let Some(v) = get_i32_field(store, vv, "health")? {
                ci.hp = v;
            }
            if let Some(v) = get_i32_field(store, vv, "maxHealth")? {
                ci.max_hp = v;
            }
            if let Some(v) = get_i32_field(store, vv, "energy")? {
                ci.energy = v;
            }
            if let Some(v) = get_i32_field(store, vv, "maxEnergy")? {
                ci.max_energy = v;
            }
            if let Some(v) = get_i32_field(store, vv, "alive")? {
                ci.alive = v != 0;
            }
            if let Some(v) = get_i32_field(store, vv, "aura")? {
                ci.aura = u8::try_from(v)
                    .ok()
                    .map(AuraKind::from_u8)
                    .unwrap_or(AuraKind::None);
            }
        }
        let mut extra_idx = 0usize;
        for vc in cdef.var_configs {
            let vname = reg.var_names[vc.var_id as usize];
            if !is_core_char_var_name(vname) && extra_idx < ci.extra_vars.len() {
                ci.extra_vars[extra_idx] = if let Some(vv) = vars_v {
                    get_i32_field(store, vv, vname)?.unwrap_or(vc.initial)
                } else {
                    vc.initial
                };
                extra_idx += 1;
            }
        }
        if let Some(ents_v) = get_field_ref(store, ch_v, "entities")?
            && let Some(ents_arr) = get_array_ref(store, ents_v)?
        {
            for ent_raw in ents_arr.iter().take(MAX_CHAR_ENTITIES) {
                if *node_budget == 0 {
                    return Err("store traversal node budget exceeded".to_string());
                }
                *node_budget -= 1;
                let ev = deref_ref(store, ent_raw)?;
                let Some(e_oid) = get_def_id_ref(store, ev)? else {
                    continue;
                };
                let Some(e_def_idx) = reg.find_entity(e_oid) else {
                    continue;
                };
                let ed = &reg.entities[e_def_idx as usize];
                let e_uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
                let mut vars = [0i32; 3];
                read_vars_into(
                    reg,
                    store,
                    get_field_ref(store, ev, "variables")?,
                    ed.var_configs,
                    &mut vars,
                )?;
                let _ = ci.entities.push(CharEntityInst {
                    uid: e_uid,
                    def_idx: e_def_idx,
                    entry_status: parse_entry_status(
                        get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                    ),
                    vars,
                });
                read_attachments(
                    reg,
                    store,
                    ev,
                    e_uid,
                    uids,
                    &mut ps.attachments,
                    node_budget,
                )?;
            }
        }
        ps.characters[slot] = ci;
    }

    if let Some(raw_active) = get_i64_field(store, p_val, "activeCharacterId")? {
        ps.active_char_uid = uids.get(raw_active).unwrap_or(Uid::NONE);
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "combatStatuses")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_COMBAT_STATUSES) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let mut vars = [0i32; 6];
            read_vars_into(
                reg,
                store,
                get_field_ref(store, ev, "variables")?,
                ed.var_configs,
                &mut vars,
            )?;
            let _ = ps.combat_statuses.push(CombatStatusInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                vars,
            });
            read_attachments(reg, store, ev, uid, uids, &mut ps.attachments, node_budget)?;
        }
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "summons")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_SUMMONS) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let mut vars = [0i32; 4];
            read_vars_into(
                reg,
                store,
                get_field_ref(store, ev, "variables")?,
                ed.var_configs,
                &mut vars,
            )?;
            let _ = ps.summons.push(SummonInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                vars,
            });
            read_attachments(reg, store, ev, uid, uids, &mut ps.attachments, node_budget)?;
        }
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "supports")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_SUPPORTS) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let mut vars = [0i32; 4];
            read_vars_into(
                reg,
                store,
                get_field_ref(store, ev, "variables")?,
                ed.var_configs,
                &mut vars,
            )?;
            let _ = ps.supports.push(SupportInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                vars,
            });
            read_attachments(reg, store, ev, uid, uids, &mut ps.attachments, node_budget)?;
        }
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "hands")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_HANDS) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let vars_opt = get_field_ref(store, ev, "variables")?;
            let uninit_vars = vars_opt
                .and_then(Value::as_object)
                .map(|m| m.is_empty())
                .unwrap_or(true);
            let mut vars = [0i32; 4];
            read_vars_into(reg, store, vars_opt, ed.var_configs, &mut vars)?;
            let not_initial = match remaining_init.get_mut(&def_idx) {
                Some(cnt) if *cnt > 0 => {
                    *cnt -= 1;
                    false
                }
                _ => !remaining_init.is_empty(),
            };
            let _ = ps.hands.push(CardInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                not_initial,
                uninit_vars,
                is_revealed: false,
                vars,
            });
            read_attachments(reg, store, ev, uid, uids, &mut ps.attachments, node_budget)?;
        }
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "pile")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_PILE) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let vars_opt = get_field_ref(store, ev, "variables")?;
            let uninit_vars = vars_opt
                .and_then(Value::as_object)
                .map(|m| m.is_empty())
                .unwrap_or(true);
            let mut vars = [0i32; 4];
            read_vars_into(reg, store, vars_opt, ed.var_configs, &mut vars)?;
            let not_initial = match remaining_init.get_mut(&def_idx) {
                Some(cnt) if *cnt > 0 => {
                    *cnt -= 1;
                    false
                }
                _ => !remaining_init.is_empty(),
            };
            let _ = ps.pile.push(CardInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                not_initial,
                uninit_vars,
                is_revealed: false,
                vars,
            });
            read_attachments(reg, store, ev, uid, uids, &mut ps.attachments, node_budget)?;
        }
    }

    if let Some(arr_v) = get_field_ref(store, p_val, "removedEntities")?
        && let Some(arr) = get_array_ref(store, arr_v)?
    {
        for raw_e in arr.iter().take(MAX_REMOVED_PER_PLAYER) {
            if *node_budget == 0 {
                return Err("store traversal node budget exceeded".to_string());
            }
            *node_budget -= 1;
            let ev = deref_ref(store, raw_e)?;
            let Some(oid) = get_def_id_ref(store, ev)? else {
                continue;
            };
            let Some(def_idx) = reg.find_entity(oid) else {
                continue;
            };
            let ed = &reg.entities[def_idx as usize];
            let uid = uids.map_or_alloc(get_i64_field(store, ev, "id")?)?;
            let mut vars = [0i32; 6];
            read_vars_into(
                reg,
                store,
                get_field_ref(store, ev, "variables")?,
                ed.var_configs,
                &mut vars,
            )?;
            let _ = ps.removed_entities.push(RemovedInst {
                uid,
                def_idx,
                entry_status: parse_entry_status(
                    get_i64_field(store, ev, "entryStatus")?.unwrap_or(0),
                ),
                not_initial: match remaining_init.get_mut(&def_idx) {
                    Some(cnt) if *cnt > 0 => {
                        *cnt -= 1;
                        false
                    }
                    _ => !remaining_init.is_empty(),
                },
                snapshot_dice_cost: 0,
                vars,
            });
        }
    }

    Ok(Some(ps))
}

/// Parse an explicit `pendingRequest` prompt payload strictly (fail-closed: returns `None`
/// whenever any required field is absent, malformed, or does not resolve to real state).
fn parse_pending_request(
    reg: &RegistryV2,
    store: &[Value],
    entry: &Value,
    state_val: &Value,
    state: &GameStateV2,
    uids: &UidMapper,
    node_budget: &mut usize,
) -> Result<Option<(WaitingV2, Option<PendingRequestCtx>)>, String> {
    let pr_opt = match entry.get("pendingRequest") {
        Some(v) if !v.is_null() => Some(deref_ref(store, v)?),
        _ => match get_field_ref(store, state_val, "pendingRequest")? {
            Some(v) if !v.is_null() => Some(v),
            _ => None,
        },
    };
    let Some(pr) = pr_opt else {
        return Ok(None);
    };
    spend_budget(node_budget)?;
    let Some(kind_str) = get_str_field(store, pr, "type")? else {
        return Ok(None);
    };
    let Some(who_i64) = get_i64_field(store, pr, "who")? else {
        return Ok(None);
    };
    if !(0..=1).contains(&who_i64) {
        return Ok(None);
    }
    let who = who_i64 as u8;

    let parse_via = |budget: &mut usize| -> Result<Option<SkillRef>, String> {
        let Some(via_v) = get_field_ref(store, pr, "via")? else {
            return Ok(None);
        };
        spend_budget(budget)?;
        let Some(skill_oid) =
            get_i64_field(store, via_v, "skillId")?.and_then(|x| u32::try_from(x).ok())
        else {
            return Ok(None);
        };
        let sub_id = match get_i64_field(store, via_v, "subId")? {
            Some(x) => match u8::try_from(x) {
                Ok(s) => s,
                Err(_) => return Ok(None),
            },
            None => 0,
        };
        let Some(skill_idx) = reg.find_skill(skill_oid, sub_id) else {
            return Ok(None);
        };
        let Some(raw_caller_id) = get_i64_field(store, via_v, "callerId")? else {
            return Ok(None);
        };
        let Some(caller_uid) = uids.get(raw_caller_id) else {
            return Ok(None);
        };
        let Some(info) = find_entity_info(reg, state, caller_uid) else {
            return Ok(None);
        };
        let skill_kind = reg.skills[usize::from(skill_idx)].skill_kind;
        Ok(Some(SkillRef {
            caller_uid,
            caller_area: info.area,
            caller_def_idx: info.def_idx,
            skill_idx,
            owner_kind: info.kind,
            skill_kind,
            request_by_caller_uid: Uid::NONE,
            request_by_caller_def: 0,
            request_by_owner_kind: info.kind,
        }))
    };

    match kind_str {
        "reroll" | "rerollDice" => {
            let Some(remaining) = get_i64_field(store, pr, "remaining")?
                .and_then(|x| u8::try_from(x).ok())
                .filter(|&r| r >= 1)
            else {
                return Ok(None);
            };
            if state.players[who as usize].dice.total() == 0 {
                return Ok(None);
            }
            Ok(Some((
                WaitingV2::RerollDice { who, remaining },
                Some(PendingRequestCtx::Reroll { who, remaining }),
            )))
        }
        "selectCard" => {
            let Some(count) = get_i64_field(store, pr, "count")?
                .and_then(|x| u8::try_from(x).ok())
                .filter(|&c| (1..=5).contains(&c))
            else {
                return Ok(None);
            };
            let Some(kind) = get_i64_field(store, pr, "kind")?
                .and_then(|x| u8::try_from(x).ok())
                .filter(|&k| k <= 3)
            else {
                return Ok(None);
            };
            let Some(cands_v) = get_field_ref(store, pr, "candidates")? else {
                return Ok(None);
            };
            let Some(cands_arr) = get_array_ref(store, cands_v)? else {
                return Ok(None);
            };
            if cands_arr.len() != usize::from(count) {
                return Ok(None);
            }
            let mut candidates = [INVALID_DEF; 5];
            for (slot, raw_c) in cands_arr.iter().enumerate() {
                spend_budget(node_budget)?;
                let cv = deref_ref(store, raw_c)?;
                let oid = cv
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .or(get_i64_field(store, cv, "id")?.and_then(|x| u32::try_from(x).ok()))
                    .or(get_def_id_ref(store, cv)?);
                let Some(oid) = oid else {
                    return Ok(None);
                };
                let Some(def_idx) = reg.find_entity(oid) else {
                    return Ok(None);
                };
                candidates[slot] = def_idx;
            }
            let target_mode = match get_str_field(store, pr, "targetMode")? {
                Some("skipIfRequired") => PlayTargetMode::SkipIfRequired,
                Some("first") => PlayTargetMode::First,
                Some("random") => PlayTargetMode::Random,
                Some(_) => return Ok(None),
                None if kind == 2 => return Ok(None),
                None => PlayTargetMode::SkipIfRequired,
            };
            let Some(via) = parse_via(node_budget)? else {
                return Ok(None);
            };
            Ok(Some((
                WaitingV2::SelectCard {
                    who,
                    count,
                    candidates,
                    kind,
                },
                Some(PendingRequestCtx::SelectCard {
                    who,
                    count,
                    candidates,
                    kind,
                    target_mode,
                    via,
                }),
            )))
        }
        "selectOption" => {
            let Some(count) = get_i64_field(store, pr, "count")?
                .and_then(|x| u8::try_from(x).ok())
                .filter(|&c| (1..=5).contains(&c))
            else {
                return Ok(None);
            };
            let Some(via) = parse_via(node_budget)? else {
                return Ok(None);
            };
            Ok(Some((
                WaitingV2::SelectOption { who, count },
                Some(PendingRequestCtx::SelectOption { who, via }),
            )))
        }
        _ => Ok(None),
    }
}

fn player_all_chars_dead(store: &[Value], p_val: &Value) -> Option<bool> {
    let chars = get_field_ref(store, p_val, "characters")
        .ok()
        .flatten()
        .and_then(|v| get_array_ref(store, v).ok().flatten())?;
    if chars.is_empty() {
        return None;
    }
    let mut alive_cnt = 0usize;
    for ch_raw in chars {
        let ch = deref_ref(store, ch_raw).ok()?;
        let vv = get_field_ref(store, ch, "variables").ok().flatten()?;
        let alive = if let Some(a) = get_i32_field(store, vv, "alive").ok().flatten() {
            a != 0
        } else {
            let hp = get_i32_field(store, vv, "health").ok().flatten()?;
            hp > 0
        };
        if alive {
            alive_cnt += 1;
        }
    }
    Some(alive_cnt == 0)
}

/// Hydrate all resumable complete-state snapshots from an upstream `SerializedLog` JSON payload.
pub fn hydrate_serialized_log(reg: &RegistryV2, json_str: &str) -> Result<HydratedReplay, String> {
    hydrate_serialized_log_with_hints(reg, json_str, HydrateHints::default())
}

/// Hydrate all resumable complete-state snapshots with optional fail-closed sidecar hints.
pub fn hydrate_serialized_log_with_hints(
    reg: &RegistryV2,
    json_str: &str,
    hints: HydrateHints,
) -> Result<HydratedReplay, String> {
    let source_hash = format!("{:016x}", fnv1a_bytes(json_str.as_bytes()));
    let root: Value =
        serde_json::from_str(json_str).map_err(|e| format!("invalid replay JSON: {e}"))?;
    let store = root
        .get("store")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `store` array in SerializedLog".to_string())?;
    let log = root
        .get("log")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `log` array in SerializedLog".to_string())?;
    if log.is_empty() {
        return Ok(HydratedReplay {
            source_hash,
            turns: Vec::new(),
            final_winner: None,
            winner_source: WinnerSource::None,
            ended_by_ko: None,
            looks_like_ko_without_winner: false,
            skipped_entries: 0,
            phase_counts: HydratedPhaseCounts::default(),
        });
    }

    // Extract initial characters & initial pile defs from log[0].
    let mut header_budget = MAX_STORE_NODES_PER_ENTRY;
    let first_s = log[0]
        .get("s")
        .ok_or_else(|| "log[0] missing `s` field".to_string())?;
    let first_s = deref_ref(store, first_s)?;
    let mut initial_chars = [[0u32; MAX_CHARS]; 2];
    let mut initial_piles: [Vec<DefIdx>; 2] = [Vec::new(), Vec::new()];
    if let Some(p_arr) = get_field_ref(store, first_s, "players")?
        .and_then(|v| get_array_ref(store, v).ok().flatten())
    {
        for (who, pv_raw) in p_arr.iter().take(2).enumerate() {
            let pv = deref_ref(store, pv_raw)?;
            if let Some(cv) = get_field_ref(store, pv, "characters")?
                && let Some(cs) = get_array_ref(store, cv)?
            {
                for (slot, c) in cs.iter().take(MAX_CHARS).enumerate() {
                    spend_budget(&mut header_budget)?;
                    initial_chars[who][slot] = get_def_id_ref(store, c)?.unwrap_or(0);
                }
            }
            // Upstream PlayerState.initialPile is EntityDefinition[] (`{"$$":"entities","id":oid}`),
            // with no `.definition` wrapper; keep get_def_id_ref as a fallback for synthetic inputs.
            if let Some(ip_v) = get_field_ref(store, pv, "initialPile")?
                && let Some(ip) = get_array_ref(store, ip_v)?
            {
                for c in ip {
                    spend_budget(&mut header_budget)?;
                    let oid = get_i64_field(store, c, "id")?
                        .and_then(|x| u32::try_from(x).ok())
                        .or(get_def_id_ref(store, c)?);
                    if let Some(oid) = oid
                        && let Some(di) = reg.find_entity(oid)
                    {
                        initial_piles[who].push(di);
                    }
                }
            }
            if initial_piles[who].is_empty() {
                for zone in ["pile", "hands"] {
                    if let Some(zv) = get_field_ref(store, pv, zone)?
                        && let Some(zs) = get_array_ref(store, zv)?
                    {
                        for c in zs {
                            spend_budget(&mut header_budget)?;
                            if let Some(oid) = get_def_id_ref(store, c)?
                                && let Some(di) = reg.find_entity(oid)
                            {
                                initial_piles[who].push(di);
                            }
                        }
                    }
                }
            }
        }
    }

    // Track final winner (and KO vs concede outcome) if recorded in `stateLog`.
    let mut state_log_winner: Option<u8> = None;
    let mut ended_by_ko: Option<bool> = None;
    for entry in log.iter().rev() {
        let Some(sv) = entry.get("s") else { continue };
        let Ok(s) = deref_ref(store, sv) else { break };
        if let Some(w_val) = get_field_ref(store, s, "winner")?
            && let Some(w) = w_val.as_u64()
        {
            let win_u8 = if w <= 1 { w as u8 } else { 255 };
            state_log_winner = Some(win_u8);
            if win_u8 <= 1
                && let Some(p_arr) = get_field_ref(store, s, "players")
                    .ok()
                    .flatten()
                    .and_then(|v| get_array_ref(store, v).ok().flatten())
                && p_arr.len() >= 2
                && let Ok(loser_p) = deref_ref(store, &p_arr[(win_u8 ^ 1) as usize])
                && let Some(all_dead) = player_all_chars_dead(store, loser_p)
            {
                ended_by_ko = Some(all_dead);
            }
            break;
        }
    }

    // Use fail-closed `.think.jsonl` sidecar fallback ONLY when `stateLog` lacks `winner`.
    let (final_winner, winner_source) = if let Some(w) = state_log_winner {
        (Some(w), WinnerSource::StateLog)
    } else if let Some(sw) = hints.sidecar_winner {
        if sw <= 1 && hints.sidecar_ended_by_ko {
            ended_by_ko = Some(true);
        }
        (Some(sw), WinnerSource::ThinkSidecar)
    } else {
        (None, WinnerSource::None)
    };

    // Detect standalone KO logs lacking both `stateLog.winner` and a valid sidecar.
    let mut looks_like_ko_without_winner = false;
    if final_winner.is_none() {
        for entry in log.iter().rev() {
            let Some(sv) = entry.get("s") else { continue };
            let Ok(s) = deref_ref(store, sv) else { break };
            if let Some(p_arr) = get_field_ref(store, s, "players")
                .ok()
                .flatten()
                .and_then(|v| get_array_ref(store, v).ok().flatten())
                && p_arr.len() >= 2
                && let Ok(p0) = deref_ref(store, &p_arr[0])
                && let Ok(p1) = deref_ref(store, &p_arr[1])
                && let (Some(d0), Some(d1)) = (
                    player_all_chars_dead(store, p0),
                    player_all_chars_dead(store, p1),
                )
            {
                looks_like_ko_without_winner = d0 || d1;
                break;
            }
        }
    }

    // Single O(N) reverse pass computing `closed_out_winner` per log index, skipping
    // opponent `defeatedSwitching` prompts, ghost `declaredEnd`/`skipNextTurn` skips,
    // and non-action transition snapshots so mid-lethal KOs never produce false positives.
    struct EntryMeta {
        round: u8,
        actor: u8,
        resumable: bool,
        phase_is_action: bool,
        phase_is_end: bool,
        defeated_switching: bool,
        actor_declared_end: bool,
        actor_skip_next_turn: bool,
        winner: Option<u8>,
    }
    let mut metas: Vec<Option<EntryMeta>> = Vec::with_capacity(log.len());
    for entry in log {
        let Some(sv) = entry.get("s") else {
            metas.push(None);
            continue;
        };
        let Ok(s) = deref_ref(store, sv) else {
            metas.push(None);
            continue;
        };
        let round = get_i64_field(store, s, "roundNumber")
            .ok()
            .flatten()
            .unwrap_or(0)
            .clamp(0, 255) as u8;
        let actor_raw = get_i64_field(store, s, "currentTurn")
            .ok()
            .flatten()
            .unwrap_or(0);
        let actor = (actor_raw & 1) as u8;
        let resumable = entry.get("r").and_then(Value::as_bool).unwrap_or(false);
        let phase_s = get_str_field(store, s, "phase").ok().flatten();
        let phase_is_action = phase_s == Some("action");
        let phase_is_end = phase_s == Some("end");
        let winner = get_field_ref(store, s, "winner")
            .ok()
            .flatten()
            .and_then(Value::as_u64)
            .map(|w| if w <= 1 { w as u8 } else { 255 });
        let p_arr_opt = get_field_ref(store, s, "players")
            .ok()
            .flatten()
            .and_then(|v| get_array_ref(store, v).ok().flatten());
        let actor_pv = p_arr_opt.and_then(|arr| arr.get(actor as usize));
        let p0_ds = p_arr_opt
            .and_then(|arr| arr.first())
            .and_then(|pv| {
                get_bool_field(store, pv, "defeatedSwitching")
                    .ok()
                    .flatten()
            })
            .unwrap_or(false);
        let p1_ds = p_arr_opt
            .and_then(|arr| arr.get(1))
            .and_then(|pv| {
                get_bool_field(store, pv, "defeatedSwitching")
                    .ok()
                    .flatten()
            })
            .unwrap_or(false);
        let defeated_switching = p0_ds || p1_ds;
        let actor_declared_end = actor_pv
            .and_then(|pv| get_bool_field(store, pv, "declaredEnd").ok().flatten())
            .unwrap_or(false);
        let actor_skip_next_turn = actor_pv
            .and_then(|pv| get_bool_field(store, pv, "skipNextTurn").ok().flatten())
            .unwrap_or(false);
        metas.push(Some(EntryMeta {
            round,
            actor,
            resumable,
            phase_is_action,
            phase_is_end,
            defeated_switching,
            actor_declared_end,
            actor_skip_next_turn,
            winner,
        }));
    }
    let mut closed_out_by_idx: Vec<Option<u8>> = vec![None; log.len()];
    let mut next_boundary: Option<(u8, u8, Option<u8>)> = None; // (round, actor, win)
    for (i, meta_opt) in metas.iter().enumerate().rev() {
        let Some(m) = meta_opt else { continue };
        if let Some(w) = m.winner {
            next_boundary = Some((m.round, m.actor, Some(w)));
            continue;
        }
        if let Some((b_rnd, _b_actor, Some(w))) = next_boundary
            && b_rnd == m.round
        {
            closed_out_by_idx[i] = Some(w);
        }
        if m.resumable
            && m.phase_is_action
            && !m.defeated_switching
            && !m.actor_declared_end
            && !m.actor_skip_next_turn
        {
            next_boundary = match next_boundary {
                Some((b_rnd, b_actor, win)) if b_rnd == m.round && b_actor == m.actor => {
                    Some((b_rnd, b_actor, win))
                }
                _ => Some((m.round, m.actor, None)),
            };
        }
    }
    // Terminal sidecar fallback: ONLY on the final round after `log.len() - 1` when
    // `winner == turn.actor` and no later turn (nor end-phase summon window) exists in that round.
    if state_log_winner.is_none()
        && let Some(w) = hints.sidecar_winner.filter(|&w| w <= 1)
        && let Some(final_round) = metas.iter().rev().flatten().map(|m| m.round).next()
    {
        for (i, meta_opt) in metas.iter().enumerate().rev() {
            let Some(m) = meta_opt else { continue };
            if m.round != final_round || m.phase_is_end {
                break;
            }
            if m.resumable
                && m.phase_is_action
                && !m.defeated_switching
                && !m.actor_declared_end
                && !m.actor_skip_next_turn
            {
                if m.actor == w {
                    closed_out_by_idx[i] = Some(w);
                }
                break;
            }
        }
    }

    let mut cur_round_seen = 0u8;
    let mut round_first_player = 0u8;
    let mut first_end_player = 255u8;
    let mut seen_public_ids: [HashSet<i64>; 2] = [HashSet::new(), HashSet::new()];
    let mut public_played_buckets = [[0u8; 32]; 2];
    let mut turns = Vec::new();
    let mut skipped_entries = 0usize;
    let mut phase_counts = HydratedPhaseCounts::default();

    for (idx, entry) in log.iter().enumerate() {
        let Some(sv) = entry.get("s") else {
            skipped_entries += 1;
            continue;
        };
        let s = deref_ref(store, sv)?;
        let phase_str = get_str_field(store, s, "phase")?.unwrap_or("");
        let round = get_i64_field(store, s, "roundNumber")?
            .unwrap_or(0)
            .clamp(0, 255) as u8;
        let current_turn = get_i64_field(store, s, "currentTurn")?.unwrap_or(0) as usize;
        if round != cur_round_seen && phase_str == "action" {
            cur_round_seen = round;
            round_first_player = (current_turn & 1) as u8;
            first_end_player = 255;
        }
        let Some(p_arr) = get_field_ref(store, s, "players")?
            .and_then(|v| get_array_ref(store, v).ok().flatten())
        else {
            skipped_entries += 1;
            continue;
        };
        if p_arr.len() < 2 {
            skipped_entries += 1;
            continue;
        }
        let mut node_budget = MAX_STORE_NODES_PER_ENTRY;
        // Track first_end_player and public_played_buckets across all states.
        for (who, pv_raw) in p_arr.iter().take(2).enumerate() {
            let pv = deref_ref(store, pv_raw)?;
            if first_end_player == 255 && get_bool_field(store, pv, "declaredEnd")?.unwrap_or(false)
            {
                first_end_player = who as u8;
            }
            for zone in ["supports", "summons", "removedEntities"] {
                if let Some(zv) = get_field_ref(store, pv, zone)?
                    && let Some(zs) = get_array_ref(store, zv)?
                {
                    for e in zs {
                        spend_budget(&mut node_budget)?;
                        if let Some(raw_id) = get_i64_field(store, e, "id")?
                            && seen_public_ids[who].insert(raw_id)
                            && let Some(oid) = get_def_id_ref(store, e)?
                            && let Some(di) = reg.find_entity(oid)
                            && let Some(b) = threat_bucket_for_def(reg, di)
                        {
                            public_played_buckets[who][b] =
                                public_played_buckets[who][b].saturating_add(1);
                        }
                    }
                }
            }
        }

        let resumable = entry.get("r").and_then(Value::as_bool).unwrap_or(false);
        let winner_raw = get_field_ref(store, s, "winner")?;
        let has_winner = matches!(winner_raw, Some(v) if !v.is_null());
        if has_winner || current_turn > 1 {
            skipped_entries += 1;
            continue;
        }
        let has_pending_req = entry.get("pendingRequest").is_some_and(|v| !v.is_null())
            || get_field_ref(store, s, "pendingRequest")?.is_some_and(|v| !v.is_null());
        let actor = current_turn as u8;
        let actor_pv = deref_ref(store, &p_arr[current_turn])?;
        let p0_ds = get_bool_field(store, deref_ref(store, &p_arr[0])?, "defeatedSwitching")?
            .unwrap_or(false);
        let p1_ds = get_bool_field(store, deref_ref(store, &p_arr[1])?, "defeatedSwitching")?
            .unwrap_or(false);
        let any_defeated_switching = p0_ds || p1_ds;
        let actor_declared_end = get_bool_field(store, actor_pv, "declaredEnd")?.unwrap_or(false);
        let actor_skip_next_turn =
            get_bool_field(store, actor_pv, "skipNextTurn")?.unwrap_or(false);

        let is_candidate = match phase_str {
            // Upstream `initHands` emits post-draw opening hands at `r=false` (`game.ts:598`);
            // pre-draw `log[0]` (`r=true`, empty hands) is rejected fail-closed below.
            "initHands" => true,
            "initActives" => resumable,
            // Upstream `roll` snapshots occur before `resetDice` (or carry leftover dice from `end`)
            // and omit `remaining` reroll count; only hydrate when an explicit `pendingRequest` exists.
            "roll" => {
                if resumable && has_pending_req {
                    true
                } else {
                    if resumable {
                        phase_counts.skipped_incomplete_prompts += 1;
                    }
                    false
                }
            }
            "action" => {
                if has_pending_req || any_defeated_switching {
                    resumable
                } else {
                    // Ghost `declaredEnd` / `skipNextTurn` turns immediately call `switchTurn`
                    // without prompting the player (`game.ts:667-680`).
                    resumable && !actor_declared_end && !actor_skip_next_turn
                }
            }
            "gameEnd" => false,
            _ => resumable && has_pending_req,
        };
        if !is_candidate {
            skipped_entries += 1;
            continue;
        }
        let ds_who: Option<u8> = match (p0_ds, p1_ds) {
            (false, false) => None,
            (true, false) => Some(0),
            (false, true) => Some(1),
            (true, true) if !has_pending_req => {
                // Simultaneous double-KO switching requires multi-seat context; fail closed.
                skipped_entries += 1;
                phase_counts.skipped_incomplete_prompts += 1;
                continue;
            }
            (true, true) => None,
        };

        let mut uids = UidMapper::default();
        let Some(p0) = hydrate_player(
            reg,
            store,
            deref_ref(store, &p_arr[0])?,
            0,
            initial_chars[0],
            &initial_piles[0],
            &mut uids,
            &mut node_budget,
        )?
        else {
            skipped_entries += 1;
            continue;
        };
        let Some(p1) = hydrate_player(
            reg,
            store,
            deref_ref(store, &p_arr[1])?,
            1,
            initial_chars[1],
            &initial_piles[1],
            &mut uids,
            &mut node_budget,
        )?
        else {
            skipped_entries += 1;
            continue;
        };

        let rng_seed = get_field_ref(store, s, "iterators")?
            .and_then(|it| get_i64_field(store, it, "random").ok().flatten())
            .unwrap_or(1) as u32;
        let prev_phase = get_str_field(store, s, "prevPhase")?.and_then(parse_phase_str);
        let extensions = parse_extensions(reg, store, s, &mut node_budget)?;
        let phase_kind = parse_phase_str(phase_str).unwrap_or(PhaseKind::Action);
        let mut state = GameStateV2 {
            players: [p0, p1],
            extensions,
            config: GameConfigV2::default(),
            rng: RngV2::new_exact(rng_seed.max(1)),
            next_uid: uids.next,
            phase: phase_kind,
            prev_phase,
            round: u16::from(round),
            current_turn: actor,
            round_first_player,
            first_end_player,
            public_played_buckets,
            winner: 255,
            waiting: WaitingV2::GameOver,
            ..GameStateV2::default()
        };

        let (waiting, pending_request) = if has_pending_req {
            let Some(parsed) =
                parse_pending_request(reg, store, entry, s, &state, &uids, &mut node_budget)?
            else {
                skipped_entries += 1;
                phase_counts.skipped_incomplete_prompts += 1;
                continue;
            };
            parsed
        } else if phase_str == "initHands" {
            if state.players[0].hands.is_empty()
                || state.players[1].hands.is_empty()
                || state.players[0].active_char_uid.is_some()
                || state.players[1].active_char_uid.is_some()
            {
                skipped_entries += 1;
                phase_counts.skipped_incomplete_prompts += 1;
                continue;
            }
            (WaitingV2::SwitchHands { who: actor }, None)
        } else if phase_str == "initActives" {
            let ap = &state.players[actor as usize];
            if ap.active_char_uid.is_some() || !ap.characters.iter().any(|c| c.alive) {
                skipped_entries += 1;
                phase_counts.skipped_incomplete_prompts += 1;
                continue;
            }
            (
                WaitingV2::ChooseActive {
                    who: actor,
                    is_init: true,
                },
                None,
            )
        } else if let Some(dw) = ds_who {
            let ap = &state.players[dw as usize];
            let active_dead_or_unset = ap.active_slot().is_none_or(|sl| !ap.characters[sl].alive);
            if !active_dead_or_unset || !ap.characters.iter().any(|c| c.alive) {
                skipped_entries += 1;
                phase_counts.skipped_incomplete_prompts += 1;
                continue;
            }
            (
                WaitingV2::ChooseActive {
                    who: dw,
                    is_init: false,
                },
                None,
            )
        } else {
            (WaitingV2::Action { who: actor }, None)
        };

        let turn_actor = waiting.current_actor().unwrap_or(actor);
        state.waiting = waiting;
        let ended_round_by_declare_end = matches!(waiting, WaitingV2::Action { .. })
            && !state.players[turn_actor as usize].declared_end
            && state.players[(turn_actor ^ 1) as usize].declared_end
            && log.get(idx + 1).is_some_and(|next_entry| {
                let Some(nsv) = next_entry.get("s") else {
                    return false;
                };
                let Ok(ns) = deref_ref(store, nsv) else {
                    return false;
                };
                let n_phase = get_str_field(store, ns, "phase").ok().flatten();
                let n_round = get_i64_field(store, ns, "roundNumber")
                    .ok()
                    .flatten()
                    .unwrap_or(0)
                    .clamp(0, 255) as u8;
                let n_prev = get_str_field(store, ns, "prevPhase").ok().flatten();
                n_phase == Some("end")
                    && n_round == round
                    && matches!(n_prev, None | Some("action"))
            });
        let mut stack = ContStack::default();
        stack.pending_request = pending_request;
        let game = GameV2 {
            state,
            stack,
            always_omni_per_player: [false, false],
            allow_tuning_any_dice: [false, false],
            history: Default::default(),
            search_round_rng_salt: None,
            search_roll_stratify: None,
            in_action_window: false,
        };

        phase_counts.record_waiting(waiting);
        turns.push(HydratedTurn {
            log_idx: idx,
            round,
            actor: turn_actor,
            game,
            closed_out_winner: closed_out_by_idx[idx],
            ended_round_by_declare_end,
        });
    }

    Ok(HydratedReplay {
        source_hash,
        turns,
        final_winner,
        winner_source,
        ended_by_ko,
        looks_like_ko_without_winner,
        skipped_entries,
        phase_counts,
    })
}

/// Infer the legal action taken from `before` to `after` by structural board comparison.
/// Requires exact same-round transition, strict board fingerprint equality, and a **unique**
/// matching legal action (returns `None` when ambiguous across e.g. multiple tuned cards).
#[allow(dead_code)]
pub fn infer_played_action(
    reg: &RegistryV2,
    before: &GameV2,
    after: &GameV2,
) -> Option<(usize, bool)> {
    if before.state.round != after.state.round
        || !matches!(before.state.waiting, WaitingV2::Action { .. })
        || !matches!(after.state.waiting, WaitingV2::Action { .. })
    {
        return None;
    }
    let who = before.state.current_turn as usize;
    let opp = who ^ 1;
    let p_after = &after.state.players[who];
    let o_after = &after.state.players[opp];
    if !before.state.players[who].declared_end && p_after.declared_end {
        return Some((IDX_DECLARE_END, true));
    }
    let mut target_hand_defs: Vec<DefIdx> =
        p_after.hands.as_slice().iter().map(|c| c.def_idx).collect();
    target_hand_defs.sort_unstable();
    let target_active_def = p_after.active_slot().map(|s| p_after.characters[s].def_idx);
    let target_opp_active_def = o_after.active_slot().map(|s| o_after.characters[s].def_idx);
    let target_my_hp: [i32; 3] = [
        p_after.characters[0].hp,
        p_after.characters[1].hp,
        p_after.characters[2].hp,
    ];
    let target_my_en: [i32; 3] = [
        retaim_core::encoder::char_disp_energy(reg, &p_after.characters[0]).0,
        retaim_core::encoder::char_disp_energy(reg, &p_after.characters[1]).0,
        retaim_core::encoder::char_disp_energy(reg, &p_after.characters[2]).0,
    ];
    let target_opp_hp: [i32; 3] = [
        o_after.characters[0].hp,
        o_after.characters[1].hp,
        o_after.characters[2].hp,
    ];
    let target_opp_aura: [u8; 3] = [
        o_after.characters[0].aura as u8,
        o_after.characters[1].aura as u8,
        o_after.characters[2].aura as u8,
    ];
    let has_multi = before.has_multi_rl_target_action(reg, who as u8);
    let mut bits = before.legal_action_bits(reg);
    let mut matched: Option<usize> = None;
    let mut match_count = 0usize;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let Some(act) = Action::from_index(idx, false) else {
            continue;
        };
        let mut subs = [0u8; 4];
        let n_subs = if has_multi {
            before.legal_sub_targets_for_rl_action(reg, who as u8, idx, &mut subs)
        } else {
            0
        };
        let sub_slice: &[u8] = if n_subs >= 1 { &subs[..n_subs] } else { &[0u8] };
        let mut idx_matched = false;
        for &sub in sub_slice {
            let mut g = *before;
            let _ = g.step_rl_sub(reg, act, sub);
            let p = &g.state.players[who];
            let o = &g.state.players[opp];
            if p.declared_end != p_after.declared_end {
                continue;
            }
            if p.active_slot().map(|s| p.characters[s].def_idx) != target_active_def
                || o.active_slot().map(|s| o.characters[s].def_idx) != target_opp_active_def
            {
                continue;
            }
            if p.dice != p_after.dice {
                continue;
            }
            if [p.characters[0].hp, p.characters[1].hp, p.characters[2].hp] != target_my_hp
                || [
                    retaim_core::encoder::char_disp_energy(reg, &p.characters[0]).0,
                    retaim_core::encoder::char_disp_energy(reg, &p.characters[1]).0,
                    retaim_core::encoder::char_disp_energy(reg, &p.characters[2]).0,
                ] != target_my_en
                || [o.characters[0].hp, o.characters[1].hp, o.characters[2].hp] != target_opp_hp
                || [
                    o.characters[0].aura as u8,
                    o.characters[1].aura as u8,
                    o.characters[2].aura as u8,
                ] != target_opp_aura
            {
                continue;
            }
            if p.summons.len() != p_after.summons.len()
                || p.supports.len() != p_after.supports.len()
                || p.combat_statuses.len() != p_after.combat_statuses.len()
                || p.hands.len() != p_after.hands.len()
                || p.removed_entities.len() != p_after.removed_entities.len()
            {
                continue;
            }
            let mut cand_hand_defs: Vec<DefIdx> =
                p.hands.as_slice().iter().map(|c| c.def_idx).collect();
            cand_hand_defs.sort_unstable();
            if cand_hand_defs != target_hand_defs {
                continue;
            }
            idx_matched = true;
            break;
        }
        if !idx_matched {
            continue;
        }
        match_count += 1;
        if match_count > 1 {
            return None;
        }
        matched = Some(idx);
    }
    matched.map(|idx| (idx, true))
}

fn eval_single_policy_and_pwin(
    eval: &dyn SearchEvaluator,
    game: &GameV2,
) -> ([f32; ACTION_SPACE_SIZE], f32, u128) {
    let mut obs = [0.0f32; ACTOR_OBS_DIM];
    let mut tok = [0i32; NUM_ENTITY_TOKENS];
    let mut eq = [0i32; CHAR_EQUIP_SLOTS];
    let bits = game.legal_action_bits(&REGISTRY_V2);
    if eval.schema_version() == 10 {
        retaim_core::encoder_v10::encode_actor_features_v10(
            &REGISTRY_V2,
            &game.state,
            game.history.as_slice(),
            bits,
            &mut obs,
            &mut tok,
            &mut eq,
        );
    } else {
        encode_actor_features(
            &REGISTRY_V2,
            &game.state,
            game.history.as_slice(),
            bits,
            &mut obs,
            &mut tok,
            &mut eq,
        );
    }
    let mut mask = [0.0f32; ACTION_SPACE_SIZE];
    for (i, slot) in mask.iter_mut().enumerate() {
        if ((bits >> i) & 1) != 0 {
            *slot = 1.0;
        }
    }
    let mut md_buf = [0i32; retaim_core::encoder::MY_DECK_SLOTS];
    retaim_core::encoder::encode_my_deck_ids(game, &mut md_buf);
    let (lp_vec, v_pub) = eval.eval_policy_and_value_deck(&obs, &tok, &eq, Some(&md_buf), &mask);
    let mut lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
    for (i, dst) in lp.iter_mut().enumerate() {
        if ((bits >> i) & 1) != 0 && i < lp_vec.len() {
            *dst = lp_vec[i];
        }
    }
    let p_win = (0.5 * (v_pub + 1.0)).clamp(0.0, 1.0);
    (lp, p_win, bits)
}

fn eval_single_pwin(eval: &dyn SearchEvaluator, game: &GameV2) -> f32 {
    eval_single_policy_and_pwin(eval, game).1
}

fn action_label(action_idx: usize) -> String {
    match Action::from_index(action_idx, false) {
        Some(act) => format!("{act:?}"),
        None => format!("idx:{action_idx}"),
    }
}

fn canonical_puzzle_hash(turn: &HydratedTurn) -> u64 {
    let s = &turn.game.state;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(u64::from(turn.actor));
    mix(u64::from(s.round));
    for p in &s.players {
        mix(u64::from(p.active_slot().unwrap_or(9) as u8));
        mix(u64::from(p.declared_end));
        for lane in 0..8 {
            mix(u64::from(p.dice.count_lane(lane)));
        }
        for c in &p.characters {
            mix(u64::from(c.def_idx));
            mix(c.hp as u64);
            mix(c.energy as u64);
            mix(u64::from(c.aura as u8));
        }
        for c in p.hands.as_slice() {
            mix(u64::from(c.def_idx));
        }
        for su in p.summons.as_slice() {
            mix(u64::from(su.def_idx));
            mix(su.vars[0] as u64);
        }
        for sp in p.supports.as_slice() {
            mix(u64::from(sp.def_idx));
            mix(sp.vars[0] as u64);
        }
    }
    h
}

struct AnalyzeTurnRow {
    log_idx: usize,
    round: u8,
    actor: u8,
    p_win_before: Option<f32>,
    p_win_after: Option<f32>,
    delta_pwin: Option<f32>,
    is_blunder: bool,
    missed_lethal_plies: Option<usize>,
    lethal_actions: Option<Vec<usize>>,
    lethal_names: Option<Vec<String>>,
}

struct AnalyzeSeatSummary {
    turns: usize,
    blunders: usize,
    missed_lethals: usize,
    mean_pwin_loss: f32,
}

struct AnalyzeReport {
    source_hash: String,
    hydrated_turns: usize,
    skipped_entries: usize,
    final_winner: Option<u8>,
    blunder_thresh: f32,
    seats: [AnalyzeSeatSummary; 2],
    turns: Vec<AnalyzeTurnRow>,
}

impl AnalyzeReport {
    fn to_json(&self) -> Value {
        json!({
            "source_hash": self.source_hash,
            "hydrated_turns": self.hydrated_turns,
            "skipped_entries": self.skipped_entries,
            "final_winner": self.final_winner,
            "blunder_thresh": self.blunder_thresh,
            "seats": [
                {
                    "turns": self.seats[0].turns,
                    "blunders": self.seats[0].blunders,
                    "missed_lethals": self.seats[0].missed_lethals,
                    "mean_pwin_loss": self.seats[0].mean_pwin_loss,
                },
                {
                    "turns": self.seats[1].turns,
                    "blunders": self.seats[1].blunders,
                    "missed_lethals": self.seats[1].missed_lethals,
                    "mean_pwin_loss": self.seats[1].mean_pwin_loss,
                },
            ],
            "turns": self.turns.iter().map(|t| json!({
                "log_idx": t.log_idx,
                "round": t.round,
                "actor": t.actor,
                "p_win_before": t.p_win_before,
                "p_win_after": t.p_win_after,
                "delta_pwin": t.delta_pwin,
                "is_blunder": t.is_blunder,
                "missed_lethal_plies": t.missed_lethal_plies,
                "lethal_actions": t.lethal_actions,
                "lethal_names": t.lethal_names,
            })).collect::<Vec<_>>(),
        })
    }
}

const DEFAULT_CHS_NAMES_JSON: &str =
    "vendor/genius-invokation/packages/assets-manager/src/data/CHS/names.json";

struct PuzzleRow {
    puzzle_id: String,
    source_hash: String,
    log_idx: usize,
    round: u8,
    actor: u8,
    plies: usize,
    solution_actions: Vec<usize>,
    solution_names: Vec<String>,
    solution_steps_chs: Vec<String>,
    opp_declared_end: bool,
    missed_in_game: bool,
    chars_me: [u32; 3],
    chars_opp: [u32; 3],
    hp_me: [i32; 3],
    hp_opp: [i32; 3],
    dice_me: Vec<u8>,
    hand_oids: Vec<u32>,
}

impl PuzzleRow {
    fn to_json(&self) -> Value {
        json!({
            "puzzle_id": self.puzzle_id,
            "source_hash": self.source_hash,
            "log_idx": self.log_idx,
            "round": self.round,
            "actor": self.actor,
            "plies": self.plies,
            "solution_actions": self.solution_actions,
            "solution_names": self.solution_names,
            "solution_steps_chs": self.solution_steps_chs,
            "opp_declared_end": self.opp_declared_end,
            "missed_in_game": self.missed_in_game,
            "chars_me": self.chars_me,
            "chars_opp": self.chars_opp,
            "hp_me": self.hp_me,
            "hp_opp": self.hp_opp,
            "dice_me": self.dice_me,
            "hand_oids": self.hand_oids,
        })
    }
}

fn load_chs_names_u32(path: Option<&Path>) -> HashMap<u32, String> {
    let target = path.unwrap_or_else(|| Path::new(DEFAULT_CHS_NAMES_JSON));
    crate::koth::load_names_map(target)
        .into_iter()
        .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
        .collect()
}

fn chs_name_or_id(names: &HashMap<u32, String>, oid: u32) -> String {
    names
        .get(&oid)
        .cloned()
        .unwrap_or_else(|| format!("卡牌#{oid}"))
}

fn dice_kind_chs(d: u8) -> &'static str {
    match d {
        1 => "冰",
        2 => "水",
        3 => "火",
        4 => "雷",
        5 => "风",
        6 => "岩",
        7 => "草",
        8 => "万能",
        _ => "未知",
    }
}

fn format_dice_chs(dice: &[u8]) -> String {
    if dice.is_empty() {
        return "无".to_string();
    }
    let mut counts = [0u8; 9];
    for &d in dice {
        if (d as usize) < counts.len() {
            counts[d as usize] = counts[d as usize].saturating_add(1);
        }
    }
    let order = [8u8, 1, 2, 3, 4, 5, 6, 7];
    let mut parts = Vec::new();
    for k in order {
        let c = counts[k as usize];
        if c > 0 {
            parts.push(format!("{c}{}", dice_kind_chs(k)));
        }
    }
    if parts.is_empty() {
        "无".to_string()
    } else {
        parts.join(" + ")
    }
}

fn aura_chs(aura: AuraKind) -> Option<&'static str> {
    match aura {
        AuraKind::None => None,
        AuraKind::Cryo => Some("冰附着"),
        AuraKind::Hydro => Some("水附着"),
        AuraKind::Pyro => Some("火附着"),
        AuraKind::Electro => Some("雷附着"),
        AuraKind::Dendro => Some("草附着"),
        AuraKind::CryoDendro => Some("冰+草附着"),
    }
}

fn describe_entity_chs(
    reg: &RegistryV2,
    def_idx: DefIdx,
    vars: &[i32],
    names: &HashMap<u32, String>,
) -> String {
    let Some(ed) = reg.entities.get(def_idx as usize) else {
        return "「未知」".to_string();
    };
    let label = chs_name_or_id(names, ed.official_id);
    let vis_val = if ed.visible_var != u8::MAX {
        ed.var_configs
            .iter()
            .position(|vc| vc.var_id == ed.visible_var)
            .and_then(|slot| vars.get(slot).copied())
    } else {
        None
    };
    if let Some(v) = vis_val
        && v > 0
    {
        format!("「{label}({v})」")
    } else {
        format!("「{label}」")
    }
}

fn render_side_board_chs(
    reg: &RegistryV2,
    p: &PlayerStateV2,
    is_me: bool,
    names: &HashMap<u32, String>,
) -> Vec<String> {
    let mut lines = Vec::new();
    for (slot, ch) in p.characters.iter().enumerate() {
        let ch_oid = reg
            .characters
            .get(ch.def_idx as usize)
            .map(|c| c.official_id)
            .unwrap_or(0);
        let ch_name = chs_name_or_id(names, ch_oid);
        let marker = if ch.uid == p.active_char_uid && ch.alive {
            "【出战】"
        } else if !ch.alive {
            "【倒下】"
        } else {
            ""
        };
        let mut extras = Vec::new();
        if let Some(a) = aura_chs(ch.aura) {
            extras.push(a.to_string());
        }
        if !ch.entities.is_empty() {
            let ents: Vec<String> = ch
                .entities
                .as_slice()
                .iter()
                .map(|e| describe_entity_chs(reg, e.def_idx, &e.vars, names))
                .collect();
            extras.push(format!("状态/装备：{}", ents.join("、")));
        }
        let extra_s = if extras.is_empty() {
            String::new()
        } else {
            format!(" | {}", extras.join(" | "))
        };
        lines.push(format!(
            "  - {}号位 {}{}：{}/{} 血量 | 充能 {}/{}{}",
            slot + 1,
            marker,
            ch_name,
            ch.hp,
            ch.max_hp,
            ch.energy,
            ch.max_energy,
            extra_s
        ));
    }
    if !p.summons.is_empty() {
        let s: Vec<String> = p
            .summons
            .as_slice()
            .iter()
            .map(|e| describe_entity_chs(reg, e.def_idx, &e.vars, names))
            .collect();
        lines.push(format!("  - 召唤物：{}", s.join("、")));
    } else {
        lines.push("  - 召唤物：无".to_string());
    }
    if !p.supports.is_empty() {
        let s: Vec<String> = p
            .supports
            .as_slice()
            .iter()
            .map(|e| describe_entity_chs(reg, e.def_idx, &e.vars, names))
            .collect();
        lines.push(format!("  - 支援区：{}", s.join("、")));
    } else {
        lines.push("  - 支援区：无".to_string());
    }
    if !p.combat_statuses.is_empty() {
        let s: Vec<String> = p
            .combat_statuses
            .as_slice()
            .iter()
            .map(|e| describe_entity_chs(reg, e.def_idx, &e.vars, names))
            .collect();
        lines.push(format!("  - 出战状态：{}", s.join("、")));
    }
    let end_s = if p.declared_end {
        "已宣布结束回合"
    } else {
        "未结束回合"
    };
    if is_me {
        let sorted_dice: Vec<u8> = p
            .dice
            .to_sorted_vec(p.useful_elem_mask(reg))
            .as_slice()
            .iter()
            .map(|d| *d as u8)
            .collect();
        lines.push(format!(
            "  - 元素骰（{} 颗）：{}",
            sorted_dice.len(),
            format_dice_chs(&sorted_dice)
        ));
        if p.hands.is_empty() {
            lines.push("  - 手牌（0 张）：无".to_string());
        } else {
            let h: Vec<String> = p
                .hands
                .as_slice()
                .iter()
                .map(|c| {
                    let oid = reg
                        .entities
                        .get(c.def_idx as usize)
                        .map(|e| e.official_id)
                        .unwrap_or(0);
                    format!("「{}」", chs_name_or_id(names, oid))
                })
                .collect();
            lines.push(format!("  - 手牌（{} 张）：{}", h.len(), h.join("、")));
        }
        lines.push(format!("  - 回合状态：{end_s}"));
    } else {
        // Strict zero-hidden-info invariant: never reveal opponent hidden hand cards.
        lines.push(format!(
            "  - 公开信息：剩余元素骰 {} 颗 | 手牌 {} 张 | {end_s}",
            p.dice.total(),
            p.hands.len()
        ));
    }
    lines
}

fn describe_skill_chs(
    reg: &RegistryV2,
    state: &GameStateV2,
    who: u8,
    want_tech: bool,
    want_slot: u8,
    names: &HashMap<u32, String>,
) -> String {
    let p = &state.players[who as usize];
    let active_ch = p.active_slot().map(|s| &p.characters[s]);
    let ch_name = active_ch
        .and_then(|c| reg.characters.get(c.def_idx as usize))
        .map(|cd| chs_name_or_id(names, cd.official_id))
        .unwrap_or_else(|| "当前角色".to_string());

    let mut tech_slot = 0u8;
    let mut innate_slot = 0u8;
    let skills = initiative_skills_of_player(reg, state, who, false);
    for &(_caller_uid, caller_def_idx, skill_idx, is_technique) in skills.iter() {
        let slot = if is_technique {
            let s = tech_slot;
            tech_slot += 1;
            s
        } else {
            let s = innate_slot;
            innate_slot += 1;
            s
        };
        if is_technique != want_tech || (!want_tech && slot != want_slot) {
            continue;
        }
        if let Some(sk) = reg.skills.get(skill_idx as usize) {
            let fallback_kind = match sk.skill_kind {
                SkillKind::Normal => "普通攻击",
                SkillKind::Elemental => "元素战技",
                SkillKind::Burst => "元素爆发",
                SkillKind::Technique => "特技",
                _ => "技能",
            };
            let sk_name = names
                .get(&sk.official_id)
                .cloned()
                .or_else(|| {
                    if is_technique {
                        reg.entities
                            .get(caller_def_idx as usize)
                            .and_then(|e| names.get(&e.official_id))
                            .cloned()
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| fallback_kind.to_string());
            return if is_technique {
                format!("「{ch_name}」释放特技「{sk_name}」")
            } else {
                format!("「{ch_name}」释放{fallback_kind}「{sk_name}」")
            };
        }
    }
    if want_tech {
        format!("「{ch_name}」释放特技")
    } else {
        let kind_s = match want_slot {
            0 => "普通攻击",
            1 => "元素战技",
            2 => "元素爆发",
            _ => "技能",
        };
        format!("「{ch_name}」释放{kind_s}")
    }
}

fn describe_action_chs(
    reg: &RegistryV2,
    state: &GameStateV2,
    actor: u8,
    act: Action,
    names: &HashMap<u32, String>,
) -> String {
    let p_me = &state.players[actor as usize];
    match act {
        Action::SwitchActive(slot) | Action::ChooseActive(slot) => {
            let ch_name = p_me
                .characters
                .get(slot as usize)
                .and_then(|c| reg.characters.get(c.def_idx as usize))
                .map(|cd| chs_name_or_id(names, cd.official_id))
                .unwrap_or_else(|| format!("{}号位角色", slot + 1));
            format!("切换出战至「{ch_name}」")
        }
        Action::UseSkill(s) => {
            if s == 4 {
                describe_skill_chs(reg, state, actor, true, 0, names)
            } else {
                describe_skill_chs(reg, state, actor, false, s, names)
            }
        }
        Action::PlayCard {
            hand_idx,
            target_slot,
        } => {
            let card_opt = p_me
                .hands
                .get(hand_idx as usize)
                .and_then(|c| reg.entities.get(c.def_idx as usize));
            let card_name = card_opt
                .map(|ed| chs_name_or_id(names, ed.official_id))
                .unwrap_or_else(|| format!("手牌第{}张", hand_idx + 1));
            if target_slot > 0 {
                let is_equip = card_opt.is_some_and(|ed| {
                    (ed.tags
                        & (tag_bit::WEAPON
                            | tag_bit::ARTIFACT
                            | tag_bit::TALENT
                            | tag_bit::TECHNIQUE))
                        != 0
                });
                let verb = if is_equip { "装备给" } else { "目标" };
                let p_opp = &state.players[(actor ^ 1) as usize];
                let slot_idx = (target_slot - 1) as usize;
                let tgt_opt = match card_opt
                    .map(|ed| ed.target_bank)
                    .unwrap_or(target_bank::NONE)
                {
                    target_bank::MY_CHARS => p_me
                        .characters
                        .get(slot_idx)
                        .and_then(|c| reg.characters.get(c.def_idx as usize))
                        .map(|cd| format!("我方「{}」", chs_name_or_id(names, cd.official_id))),
                    target_bank::OPP_CHARS => p_opp
                        .characters
                        .get(slot_idx)
                        .and_then(|c| reg.characters.get(c.def_idx as usize))
                        .map(|cd| format!("对手「{}」", chs_name_or_id(names, cd.official_id))),
                    target_bank::MY_SUPPORTS => p_me
                        .supports
                        .get(slot_idx)
                        .and_then(|s| reg.entities.get(s.def_idx as usize))
                        .map(|ed| format!("我方支援「{}」", chs_name_or_id(names, ed.official_id))),
                    target_bank::MY_SUMMONS => p_me
                        .summons
                        .get(slot_idx)
                        .and_then(|s| reg.entities.get(s.def_idx as usize))
                        .map(|ed| {
                            format!("我方召唤物「{}」", chs_name_or_id(names, ed.official_id))
                        }),
                    target_bank::OPP_SUMMONS => p_opp
                        .summons
                        .get(slot_idx)
                        .and_then(|s| reg.entities.get(s.def_idx as usize))
                        .map(|ed| {
                            format!("对手召唤物「{}」", chs_name_or_id(names, ed.official_id))
                        }),
                    _ => None,
                };
                if let Some(tgt) = tgt_opt {
                    format!("打出「{card_name}」（{verb}：{tgt}）")
                } else {
                    format!("打出「{card_name}」（选第 {target_slot} 号目标）")
                }
            } else {
                format!("打出「{card_name}」")
            }
        }
        Action::ElementalTuning { hand_idx, .. } => {
            let card_name = p_me
                .hands
                .get(hand_idx as usize)
                .and_then(|c| reg.entities.get(c.def_idx as usize))
                .map(|ed| chs_name_or_id(names, ed.official_id))
                .unwrap_or_else(|| format!("手牌第{}张", hand_idx + 1));
            format!("元素调和「{card_name}」")
        }
        Action::DeclareEnd => "宣布结束回合".to_string(),
        Action::SelectChoice(idx) => format!("选择第 {} 项", idx + 1),
        Action::SwitchHands(_) => "重抽起始手牌".to_string(),
        Action::RerollPreset(_) | Action::RerollKeepMask(_) => "重投元素骰".to_string(),
    }
}

fn replay_pv_steps_chs(
    reg: &RegistryV2,
    game: &GameV2,
    actor: u8,
    pv: &[(usize, u8)],
    names: &HashMap<u32, String>,
) -> Vec<String> {
    let mut sim = *game;
    let mut steps = Vec::with_capacity(pv.len());
    for &(act_idx, sub_target) in pv {
        let is_choose = matches!(sim.state.waiting, WaitingV2::ChooseActive { .. });
        let cur_who = match sim.state.waiting {
            WaitingV2::Action { who }
            | WaitingV2::ChooseActive { who, .. }
            | WaitingV2::SelectCard { who, .. }
            | WaitingV2::SelectOption { who, .. } => who,
            _ => actor,
        };
        if cur_who != actor {
            break;
        }
        let Some(act) = Action::from_index(act_idx, is_choose) else {
            steps.push("执行后续动作".to_string());
            break;
        };
        steps.push(describe_action_chs(reg, &sim.state, cur_who, act, names));
        if matches!(sim.state.waiting, WaitingV2::GameOver) {
            break;
        }
        let outcome = sim.step_rl_sub(reg, act, sub_target);
        if outcome.terminal {
            break;
        }
    }
    steps
}

fn render_puzzle_card_md(
    num: usize,
    row: &PuzzleRow,
    me_lines: &[String],
    opp_lines: &[String],
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "### 残局题 #{num}（第 {} 回合 · {} 步必杀）\n\n",
        row.round, row.plies
    ));
    out.push_str("- **我方盘面**：\n");
    for line in me_lines {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("- **对手盘面**：\n");
    for line in opp_lines {
        out.push_str(line);
        out.push('\n');
    }
    let summary = if row.solution_steps_chs.len() != row.plies {
        format!(
            "参考解法（搜索深度 {} 步，我方动作 {} 手）",
            row.plies,
            row.solution_steps_chs.len()
        )
    } else {
        format!("参考解法（{} 步必杀）", row.plies)
    };
    out.push_str(&format!("\n<details>\n<summary>{summary}</summary>\n\n"));
    for (i, step) in row.solution_steps_chs.iter().enumerate() {
        out.push_str(&format!("{}. {step}\n", i + 1));
    }
    out.push_str("\n</details>\n");
    out
}

enum AnalyzeEval {
    Metal(MetalBatchEvaluator),
    #[cfg(feature = "burn-infer")]
    Burn(LoadedModel, Device),
}

impl AnalyzeEval {
    fn eval_pwin(&self, game: &GameV2) -> f32 {
        match self {
            Self::Metal(ev) => eval_single_pwin(ev, game),
            #[cfg(feature = "burn-infer")]
            Self::Burn(net, dev) => {
                let ev = DirectEvaluator(net, dev);
                eval_single_pwin(&ev, game)
            }
        }
    }

    fn eval_policy_and_pwin(&self, game: &GameV2) -> ([f32; ACTION_SPACE_SIZE], f32, u128) {
        match self {
            Self::Metal(ev) => eval_single_policy_and_pwin(ev, game),
            #[cfg(feature = "burn-infer")]
            Self::Burn(net, dev) => {
                let ev = DirectEvaluator(net, dev);
                eval_single_policy_and_pwin(&ev, game)
            }
        }
    }
}

fn load_eval_for_analyze(ckpt: &str, native_metal: bool, precision: Option<&str>) -> AnalyzeEval {
    if native_metal {
        let eval = MetalBatchEvaluator::from_file(ckpt)
            .unwrap_or_else(|e| panic!("failed to load native Metal checkpoint {ckpt}: {e}"));
        warmup_native_metal(&eval, false);
        return AnalyzeEval::Metal(eval);
    }
    #[cfg(feature = "burn-infer")]
    {
        let device = init_optimal_device();
        let cfg = resolve_model_config(
            ckpt,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            &PresetConfig::default(),
        );
        let net = load_model_for_inference(&cfg, ckpt, &device, precision);
        AnalyzeEval::Burn(net, device)
    }
    #[cfg(not(feature = "burn-infer"))]
    {
        let _ = precision;
        eprintln!(
            "[RetaimAI analyze] Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu."
        );
        std::process::exit(1);
    }
}

fn split_positional_and_flags(
    args: &[String],
    value_flags: &[&str],
) -> Result<(String, Vec<String>), String> {
    let mut positional: Option<String> = None;
    let mut flag_args: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let tok = &args[i];
        if tok.starts_with("--") {
            let is_val = value_flags.contains(&tok.as_str());
            flag_args.push(tok.clone());
            if is_val && i + 1 < args.len() {
                flag_args.push(args[i + 1].clone());
                i += 2;
                continue;
            }
            i += 1;
        } else {
            if positional.is_some() {
                return Err(format!("unexpected extra positional argument: `{tok}`"));
            }
            positional = Some(tok.clone());
            i += 1;
        }
    }
    let path = positional.ok_or_else(|| "missing required positional path argument".to_string())?;
    Ok((path, flag_args))
}

pub fn run_analyze_cli(args: &[String]) {
    if crate::has_help_flag(args) {
        println!(
            "Usage: retaim-ai analyze <replay.json> [--checkpoint <path>] [--native-metal] [--precision <f16|bf16|f32>] [--blunder-thresh 0.15] [--max-lethal-depth 9] [--out <json>]"
        );
        return;
    }
    let value_flags = [
        "--checkpoint",
        "--precision",
        "--blunder-thresh",
        "--max-lethal-depth",
        "--out",
    ];
    let bool_flags = ["--native-metal"];
    let (replay_str, flag_args) = split_positional_and_flags(args, &value_flags).unwrap_or_else(|e| {
        eprintln!(
            "Usage: retaim-ai analyze <replay.json> [--checkpoint <path>] [--native-metal] [--precision <f16|bf16|f32>] [--blunder-thresh 0.15] [--max-lethal-depth 9] [--out <json>]\nError: {e}"
        );
        std::process::exit(1);
    });
    validate_cli_flags("analyze", &flag_args, &value_flags, &bool_flags);
    let replay_path = PathBuf::from(&replay_str);
    let json_str = fs::read_to_string(&replay_path).unwrap_or_else(|e| {
        eprintln!("failed to read {}: {e}", replay_path.display());
        std::process::exit(1);
    });
    let replay = hydrate_replay_file(&REGISTRY_V2, &replay_path, &json_str).unwrap_or_else(|e| {
        eprintln!("failed to hydrate {}: {e}", replay_path.display());
        std::process::exit(1);
    });

    let full_args: Vec<String> = std::iter::once("retaim-ai".to_string())
        .chain(std::iter::once("analyze".to_string()))
        .chain(flag_args.iter().cloned())
        .collect();
    let ckpt = arg_val(&full_args, "--checkpoint");
    let native_metal = flag_args.iter().any(|a| a == "--native-metal");
    let precision = arg_val(&full_args, "--precision");
    let blunder_thresh: f32 = parse_arg(&full_args, "--blunder-thresh").unwrap_or(0.15);
    if !(blunder_thresh.is_finite() && (0.0..=1.0).contains(&blunder_thresh)) {
        eprintln!("--blunder-thresh must be finite in [0.0, 1.0], got {blunder_thresh}");
        std::process::exit(1);
    }
    let max_lethal_depth: usize = parse_arg(&full_args, "--max-lethal-depth").unwrap_or(9);
    let out_path = arg_val(&full_args, "--out").map(PathBuf::from);

    let eval_opt = ckpt
        .as_deref()
        .map(|p| load_eval_for_analyze(p, native_metal, precision.as_deref()));

    // Filter to `WaitingV2::Action` turns so `initHands`/`initActives`/death-switch/prompt
    // transitions never fabricate blunder deltas on Seat 0 from mulligan or R1 dice RNG.
    let action_turns: Vec<&HydratedTurn> = replay
        .turns
        .iter()
        .filter(|t| matches!(t.game.state.waiting, WaitingV2::Action { .. }))
        .collect();
    let mut rows = Vec::with_capacity(action_turns.len());
    let mut seat_turns = [0usize; 2];
    let mut seat_blunders = [0usize; 2];
    let mut seat_missed_lethals = [0usize; 2];
    let mut seat_loss_sum = [0.0f32; 2];

    for (ti, turn) in action_turns.iter().enumerate() {
        let who = turn.actor as usize;
        seat_turns[who] += 1;
        let p_before = eval_opt.as_ref().map(|ev| ev.eval_pwin(&turn.game));
        let p_after = if let Some(next_turn) = action_turns.get(ti + 1) {
            eval_opt.as_ref().map(|ev| {
                let p_next = ev.eval_pwin(&next_turn.game);
                if next_turn.actor == turn.actor {
                    p_next
                } else {
                    1.0 - p_next
                }
            })
        } else {
            replay.final_winner.map(|w| {
                if w == turn.actor {
                    1.0
                } else if w == 255 {
                    0.5
                } else {
                    0.0
                }
            })
        };
        let delta = match (p_before, p_after) {
            (Some(b), Some(a)) => Some(a - b),
            _ => None,
        };
        let is_blunder = delta.is_some_and(|d| d <= -blunder_thresh);
        if is_blunder {
            seat_blunders[who] += 1;
        }
        if let Some(d) = delta
            && d < 0.0
        {
            seat_loss_sum[who] += -d;
        }
        let lethal = find_forced_lethal_line(
            &REGISTRY_V2,
            &turn.game,
            turn.actor,
            max_lethal_depth,
            1024,
            15,
        );
        let missed = lethal
            .as_ref()
            .filter(|_| turn.closed_out_winner != Some(turn.actor));
        if missed.is_some() {
            seat_missed_lethals[who] += 1;
        }
        rows.push(AnalyzeTurnRow {
            log_idx: turn.log_idx,
            round: turn.round,
            actor: turn.actor,
            p_win_before: p_before,
            p_win_after: p_after,
            delta_pwin: delta,
            is_blunder,
            missed_lethal_plies: missed.map(|(d, _)| *d),
            lethal_actions: missed.map(|(_, pv)| pv.clone()),
            lethal_names: missed.map(|(_, pv)| pv.iter().map(|&a| action_label(a)).collect()),
        });
    }

    let report = AnalyzeReport {
        source_hash: replay.source_hash.clone(),
        hydrated_turns: action_turns.len(),
        skipped_entries: replay.skipped_entries,
        final_winner: replay.final_winner,
        blunder_thresh,
        seats: [
            AnalyzeSeatSummary {
                turns: seat_turns[0],
                blunders: seat_blunders[0],
                missed_lethals: seat_missed_lethals[0],
                mean_pwin_loss: if seat_turns[0] > 0 {
                    seat_loss_sum[0] / seat_turns[0] as f32
                } else {
                    0.0
                },
            },
            AnalyzeSeatSummary {
                turns: seat_turns[1],
                blunders: seat_blunders[1],
                missed_lethals: seat_missed_lethals[1],
                mean_pwin_loss: if seat_turns[1] > 0 {
                    seat_loss_sum[1] / seat_turns[1] as f32
                } else {
                    0.0
                },
            },
        ],
        turns: rows,
    };

    println!(
        "[Analyze] hash={} hydrated={} skipped={} winner={:?} | S0: turns={} blunders={} missed_lethal={} mean_loss={:.3} | S1: turns={} blunders={} missed_lethal={} mean_loss={:.3}",
        report.source_hash,
        report.hydrated_turns,
        report.skipped_entries,
        report.final_winner,
        report.seats[0].turns,
        report.seats[0].blunders,
        report.seats[0].missed_lethals,
        report.seats[0].mean_pwin_loss,
        report.seats[1].turns,
        report.seats[1].blunders,
        report.seats[1].missed_lethals,
        report.seats[1].mean_pwin_loss,
    );

    if let Some(op) = out_path {
        if let Some(parent) = op.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir failed: {e}"));
        }
        let body =
            serde_json::to_string_pretty(&report.to_json()).expect("serialize analyze report");
        fs::write(&op, body).unwrap_or_else(|e| panic!("write failed: {e}"));
        println!("[Analyze] Wrote sanitized report to {}", op.display());
    }
}

fn collect_json_files_filtered(
    target: &Path,
    max_files: usize,
    newest_first: bool,
    date_from: Option<&str>,
) -> Vec<PathBuf> {
    if max_files == 0 {
        return Vec::new();
    }
    if fs::symlink_metadata(target).is_ok_and(|m| m.is_file()) {
        return vec![target.to_path_buf()];
    }
    let prefix_filter = date_from.filter(|s| !s.is_empty());
    let mut files = Vec::new();
    let Ok(rd) = fs::read_dir(target) else {
        return files;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if fs::symlink_metadata(&p).is_ok_and(|m| m.is_file())
            && p.extension().is_some_and(|e| e == "json")
        {
            if let Some(prefix) = prefix_filter {
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !name.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    continue;
                }
                let nb = name.as_bytes();
                let pb = prefix.as_bytes();
                if nb.len() < pb.len() || &nb[..pb.len()] < pb {
                    continue;
                }
            }
            files.push(p);
        }
    }
    if newest_first {
        files.sort_by(|a, b| b.cmp(a));
    } else {
        files.sort();
    }
    files.truncate(max_files);
    files
}

fn collect_json_files(target: &Path, max_files: usize) -> Vec<PathBuf> {
    collect_json_files_filtered(target, max_files, false, None)
}

pub fn run_puzzle_mine_cli(args: &[String]) {
    if crate::has_help_flag(args) {
        println!(
            "Usage: retaim-ai puzzle-mine <file_or_dir> [--min-plies 2] [--max-plies 9] [--max-files 200] [--missed-only] [--out <jsonl>] [--md-out <md>] [--names-json <path>]"
        );
        return;
    }
    let value_flags = [
        "--min-plies",
        "--max-plies",
        "--max-files",
        "--out",
        "--md-out",
        "--names-json",
    ];
    let bool_flags = ["--missed-only"];
    let (target_str, flag_args) = split_positional_and_flags(args, &value_flags).unwrap_or_else(|e| {
        eprintln!(
            "Usage: retaim-ai puzzle-mine <file_or_dir> [--min-plies 2] [--max-plies 9] [--max-files 200] [--missed-only] [--out <jsonl>] [--md-out <md>] [--names-json <path>]\nError: {e}"
        );
        std::process::exit(1);
    });
    validate_cli_flags("puzzle-mine", &flag_args, &value_flags, &bool_flags);
    let target = PathBuf::from(&target_str);
    let full_args: Vec<String> = std::iter::once("retaim-ai".to_string())
        .chain(std::iter::once("puzzle-mine".to_string()))
        .chain(flag_args.iter().cloned())
        .collect();
    let min_plies: usize = parse_arg(&full_args, "--min-plies").unwrap_or(2);
    let max_plies: usize = parse_arg(&full_args, "--max-plies").unwrap_or(9);
    let max_files: usize = parse_arg(&full_args, "--max-files").unwrap_or(200);
    let missed_only = flag_args.iter().any(|a| a == "--missed-only");
    let out_path = arg_val(&full_args, "--out").map(PathBuf::from);
    let md_out_path = arg_val(&full_args, "--md-out").map(PathBuf::from);
    let names_json_path = arg_val(&full_args, "--names-json").map(PathBuf::from);
    let chs_names = load_chs_names_u32(names_json_path.as_deref());

    let files = collect_json_files(&target, max_files);
    let mut writer = out_path.as_ref().map(|op| {
        if let Some(parent) = op.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir failed: {e}"));
        }
        BufWriter::new(File::create(op).unwrap_or_else(|e| panic!("create failed: {e}")))
    });
    let mut md_writer = md_out_path.as_ref().map(|mp| {
        if let Some(parent) = mp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir failed: {e}"));
        }
        let mut w =
            BufWriter::new(File::create(mp).unwrap_or_else(|e| panic!("create failed: {e}")));
        writeln!(w, "# 七圣召唤必杀残局题库（确定性验证，零个人信息）\n")
            .unwrap_or_else(|e| panic!("write failed: {e}"));
        w
    });

    let mut seen_hashes = HashSet::new();
    let mut scanned_files = 0usize;
    let mut hydrated_turns = 0usize;
    let mut puzzles = 0usize;
    let mut skipped_non_log = 0usize;

    for path in &files {
        let Ok(raw) = fs::read_to_string(path) else {
            skipped_non_log += 1;
            continue;
        };
        if !raw.contains("\"store\"") || !raw.contains("\"log\"") {
            skipped_non_log += 1;
            continue;
        }
        let Ok(replay) = hydrate_serialized_log(&REGISTRY_V2, &raw) else {
            skipped_non_log += 1;
            continue;
        };
        scanned_files += 1;
        hydrated_turns += replay.turns.len();
        for turn in &replay.turns {
            if !matches!(turn.game.state.waiting, WaitingV2::Action { .. }) {
                continue;
            }
            let Some((plies, pv)) = find_forced_lethal_line_with_sub(
                &REGISTRY_V2,
                &turn.game,
                turn.actor,
                max_plies,
                1024,
                15,
            ) else {
                continue;
            };
            if plies < min_plies {
                continue;
            }
            let missed_in_game = turn.closed_out_winner != Some(turn.actor);
            if missed_only && !missed_in_game {
                continue;
            }
            let phash = canonical_puzzle_hash(turn);
            if !seen_hashes.insert(phash) {
                continue;
            }
            let me = turn.actor as usize;
            let opp = me ^ 1;
            let p_me = &turn.game.state.players[me];
            let p_opp = &turn.game.state.players[opp];
            let chars_me = [
                REGISTRY_V2.characters[p_me.characters[0].def_idx as usize].official_id,
                REGISTRY_V2.characters[p_me.characters[1].def_idx as usize].official_id,
                REGISTRY_V2.characters[p_me.characters[2].def_idx as usize].official_id,
            ];
            let chars_opp = [
                REGISTRY_V2.characters[p_opp.characters[0].def_idx as usize].official_id,
                REGISTRY_V2.characters[p_opp.characters[1].def_idx as usize].official_id,
                REGISTRY_V2.characters[p_opp.characters[2].def_idx as usize].official_id,
            ];
            let solution_steps_chs =
                replay_pv_steps_chs(&REGISTRY_V2, &turn.game, turn.actor, &pv, &chs_names);
            let row = PuzzleRow {
                puzzle_id: format!("{phash:016x}"),
                source_hash: replay.source_hash.clone(),
                log_idx: turn.log_idx,
                round: turn.round,
                actor: turn.actor,
                plies,
                solution_names: pv.iter().map(|&(a, _)| action_label(a)).collect(),
                solution_steps_chs,
                opp_declared_end: p_opp.declared_end,
                solution_actions: pv.iter().map(|&(a, _)| a).collect(),
                missed_in_game,
                chars_me,
                chars_opp,
                hp_me: [
                    p_me.characters[0].hp,
                    p_me.characters[1].hp,
                    p_me.characters[2].hp,
                ],
                hp_opp: [
                    p_opp.characters[0].hp,
                    p_opp.characters[1].hp,
                    p_opp.characters[2].hp,
                ],
                dice_me: p_me
                    .dice
                    .to_sorted_vec(p_me.useful_elem_mask(&REGISTRY_V2))
                    .as_slice()
                    .iter()
                    .map(|d| *d as u8)
                    .collect(),
                hand_oids: p_me
                    .hands
                    .as_slice()
                    .iter()
                    .map(|c| REGISTRY_V2.entities[c.def_idx as usize].official_id)
                    .collect(),
            };
            let line = serde_json::to_string(&row.to_json()).expect("serialize puzzle row");
            if let Some(w) = writer.as_mut() {
                writeln!(w, "{line}").unwrap_or_else(|e| panic!("write failed: {e}"));
            } else if md_writer.is_none() {
                println!("{line}");
            }
            if let Some(mw) = md_writer.as_mut() {
                let me_lines = render_side_board_chs(&REGISTRY_V2, p_me, true, &chs_names);
                let opp_lines = render_side_board_chs(&REGISTRY_V2, p_opp, false, &chs_names);
                let card = render_puzzle_card_md(puzzles + 1, &row, &me_lines, &opp_lines);
                writeln!(mw, "{card}").unwrap_or_else(|e| panic!("write failed: {e}"));
            }
            puzzles += 1;
        }
    }
    if let Some(mut w) = writer {
        w.flush().unwrap_or_else(|e| panic!("flush failed: {e}"));
    }
    if let Some(mut mw) = md_writer {
        mw.flush().unwrap_or_else(|e| panic!("flush failed: {e}"));
    }
    println!(
        "[PuzzleMine] scanned={} skipped_non_log={} hydrated_turns={} puzzles={}",
        scanned_files, skipped_non_log, hydrated_turns, puzzles
    );
}

#[derive(Default)]
struct CalibrationAccum {
    n: usize,
    y_sum: f64,
    brier_sum: f64,
    log_loss_sum: f64,
    bin_n: [usize; 10],
    bin_p_sum: [f64; 10],
    bin_y_sum: [f64; 10],
    inferred_actions: usize,
    top1_hits: usize,
    top3_hits: usize,
}

impl CalibrationAccum {
    fn add_value(&mut self, p_raw: f32, y: f64) {
        if !p_raw.is_finite() {
            return;
        }
        let p = f64::from(p_raw).clamp(0.0, 1.0);
        self.n += 1;
        self.y_sum += y;
        let diff = p - y;
        self.brier_sum += diff * diff;
        let pc = p.clamp(1e-6, 1.0 - 1e-6);
        self.log_loss_sum += -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln());
        let bi = ((p * 10.0).floor() as usize).min(9);
        self.bin_n[bi] += 1;
        self.bin_p_sum[bi] += p;
        self.bin_y_sum[bi] += y;
    }

    fn add_action(&mut self, lp: &[f32; ACTION_SPACE_SIZE], legal_bits: u128, target_idx: usize) {
        if target_idx >= ACTION_SPACE_SIZE || ((legal_bits >> target_idx) & 1) == 0 {
            return;
        }
        let mut ranked: Vec<(usize, f32)> = Vec::new();
        let mut bits = legal_bits;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let score = lp[idx];
            if score.is_finite() {
                ranked.push((idx, score));
            }
        }
        if ranked.is_empty() {
            return;
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.inferred_actions += 1;
        if ranked[0].0 == target_idx {
            self.top1_hits += 1;
        }
        if ranked.iter().take(3).any(|&(i, _)| i == target_idx) {
            self.top3_hits += 1;
        }
    }

    fn to_json(&self) -> Value {
        let nf = self.n.max(1) as f64;
        let mean_y = if self.n > 0 { self.y_sum / nf } else { 0.5 };
        let brier = if self.n > 0 { self.brier_sum / nf } else { 0.0 };
        let clim = mean_y * (1.0 - mean_y);
        let bss = if self.n > 0 && clim > 1e-9 {
            1.0 - brier / clim
        } else {
            0.0
        };
        let log_loss = if self.n > 0 {
            self.log_loss_sum / nf
        } else {
            0.0
        };
        let mut ece = 0.0f64;
        let mut bins = Vec::with_capacity(10);
        for b in 0..10 {
            let bn = self.bin_n[b];
            let mp = if bn > 0 {
                self.bin_p_sum[b] / bn as f64
            } else {
                0.0
            };
            let my = if bn > 0 {
                self.bin_y_sum[b] / bn as f64
            } else {
                0.0
            };
            if bn > 0 && self.n > 0 {
                ece += (bn as f64 / nf) * (mp - my).abs();
            }
            bins.push(json!({
                "lo": (b as f64) * 0.1,
                "hi": ((b + 1) as f64) * 0.1,
                "n": bn,
                "mean_pred": mp,
                "mean_y": my,
            }));
        }
        let inf_f = self.inferred_actions.max(1) as f64;
        json!({
            "n_turns": self.n,
            "mean_y": mean_y,
            "brier_score": brier,
            "brier_climatology": clim,
            "brier_skill_score": bss,
            "log_loss": log_loss,
            "ece_10bin": ece,
            "bins": bins,
            "inferred_actions": self.inferred_actions,
            "top1_agreement": if self.inferred_actions > 0 { self.top1_hits as f64 / inf_f } else { 0.0 },
            "top3_agreement": if self.inferred_actions > 0 { self.top3_hits as f64 / inf_f } else { 0.0 },
        })
    }
}

fn eval_replays_on_paths(
    files: &[PathBuf],
    eval_fn: &dyn Fn(&GameV2) -> ([f32; ACTION_SPACE_SIZE], f32, u128),
    ckpt_stem_name: &str,
    min_round: u8,
    sort_order: &str,
    date_from: Option<&str>,
) -> Value {
    let mut scanned = 0usize;
    let mut skipped_non_log = 0usize;
    let mut skipped_undecided = 0usize;
    let mut unresolved_ko_no_sidecar = 0usize;
    let mut resolved_via_log_winner = 0usize;
    let mut resolved_via_think_sidecar = 0usize;
    let mut decisive_games_with_turns = 0usize;
    let mut decisive_r0_no_turns = 0usize;
    let mut decisive_ko_games = 0usize;
    let mut decisive_concede_games = 0usize;
    let mut decisive_unknown_end_games = 0usize;
    let mut r12_behind_games = 0usize;
    let mut r5p_games = 0usize;
    let mut round_end_declare_end_inferred = 0usize;
    let mut phase_counts = HydratedPhaseCounts::default();
    let mut all_acc = CalibrationAccum::default();
    let mut r12_acc = CalibrationAccum::default();
    let mut r12_behind_acc = CalibrationAccum::default();
    let mut r3p_acc = CalibrationAccum::default();
    let mut r5p_acc = CalibrationAccum::default();
    let mut phase_action_acc = CalibrationAccum::default();
    let mut phase_init_hands_acc = CalibrationAccum::default();
    let mut phase_init_actives_acc = CalibrationAccum::default();
    let mut phase_death_switch_acc = CalibrationAccum::default();
    let mut phase_reroll_acc = CalibrationAccum::default();
    let mut phase_select_card_acc = CalibrationAccum::default();
    let mut phase_select_option_acc = CalibrationAccum::default();

    for path in files {
        let Ok(raw) = fs::read_to_string(path) else {
            skipped_non_log += 1;
            continue;
        };
        if !raw.contains("\"store\"") || !raw.contains("\"log\"") {
            skipped_non_log += 1;
            continue;
        }
        let Ok(replay) = hydrate_replay_file(&REGISTRY_V2, path, &raw) else {
            skipped_non_log += 1;
            continue;
        };
        scanned += 1;
        let Some(winner) = replay.final_winner.filter(|&w| w == 0 || w == 1) else {
            skipped_undecided += 1;
            if replay.final_winner.is_none() && replay.looks_like_ko_without_winner {
                unresolved_ko_no_sidecar += 1;
            }
            continue;
        };
        phase_counts.skipped_incomplete_prompts += replay.phase_counts.skipped_incomplete_prompts;

        let mut saw_init_hands = [false; 2];
        let mut saw_init_actives = [false; 2];
        if min_round == 0 {
            for t in &replay.turns {
                match t.game.state.waiting {
                    WaitingV2::SwitchHands { who } if who <= 1 => {
                        saw_init_hands[who as usize] = true;
                    }
                    WaitingV2::ChooseActive { who, is_init: true } if who <= 1 => {
                        saw_init_actives[who as usize] = true;
                    }
                    _ => {}
                }
            }
        }

        let mut game_had_turn = false;
        let mut game_had_r12_behind = false;
        let mut game_had_r5p = false;
        for (ti, turn) in replay.turns.iter().enumerate() {
            if turn.round < min_round {
                continue;
            }
            // Build 1-or-2 evaluations (when `--min-round 0`, emit both seats `[0, 1]`
            // on clean simultaneous `initHands` / `initActives` snapshots).
            let mut eval_items: Vec<(HydratedTurn, bool)> = vec![(turn.clone(), false)];
            if min_round == 0 {
                match turn.game.state.waiting {
                    WaitingV2::SwitchHands { who } if who <= 1 => {
                        let other = who ^ 1;
                        let st = &turn.game.state;
                        if !saw_init_hands[other as usize]
                            && !st.players[0].hands.is_empty()
                            && !st.players[1].hands.is_empty()
                            && st.players[0].active_char_uid.is_none()
                            && st.players[1].active_char_uid.is_none()
                        {
                            saw_init_hands[other as usize] = true;
                            let mut peer_game = turn.game;
                            peer_game.state.current_turn = other;
                            peer_game.state.waiting = WaitingV2::SwitchHands { who: other };
                            eval_items.push((
                                HydratedTurn {
                                    actor: other,
                                    game: peer_game,
                                    closed_out_winner: None,
                                    ended_round_by_declare_end: false,
                                    ..turn.clone()
                                },
                                true,
                            ));
                        }
                    }
                    WaitingV2::ChooseActive { who, is_init: true } if who <= 1 => {
                        let other = who ^ 1;
                        let st = &turn.game.state;
                        if !saw_init_actives[other as usize]
                            && st.players[who as usize].active_char_uid.is_none()
                            && st.players[other as usize].active_char_uid.is_none()
                            && st.players[other as usize]
                                .characters
                                .iter()
                                .any(|c| c.alive)
                        {
                            saw_init_actives[other as usize] = true;
                            let mut peer_game = turn.game;
                            peer_game.state.current_turn = other;
                            peer_game.state.waiting = WaitingV2::ChooseActive {
                                who: other,
                                is_init: true,
                            };
                            eval_items.push((
                                HydratedTurn {
                                    actor: other,
                                    game: peer_game,
                                    closed_out_winner: None,
                                    ended_round_by_declare_end: false,
                                    ..turn.clone()
                                },
                                true,
                            ));
                        }
                    }
                    _ => {}
                }
            }

            for (item_turn, is_synth_peer) in eval_items {
                let phase_acc = match item_turn.game.state.waiting {
                    WaitingV2::Action { .. } => &mut phase_action_acc,
                    WaitingV2::SwitchHands { .. } => &mut phase_init_hands_acc,
                    WaitingV2::ChooseActive { is_init: true, .. } => &mut phase_init_actives_acc,
                    WaitingV2::ChooseActive { is_init: false, .. } => &mut phase_death_switch_acc,
                    WaitingV2::RerollDice { .. } => &mut phase_reroll_acc,
                    WaitingV2::SelectCard { .. } => &mut phase_select_card_acc,
                    WaitingV2::SelectOption { .. } => &mut phase_select_option_acc,
                    WaitingV2::GameOver => continue,
                };
                game_had_turn = true;
                phase_counts.record_waiting(item_turn.game.state.waiting);
                let y = if winner == item_turn.actor { 1.0 } else { 0.0 };
                let (lp, p_win, bits) = eval_fn(&item_turn.game);
                all_acc.add_value(p_win, y);
                phase_acc.add_value(p_win, y);
                let is_r12_behind = item_turn.round <= 2 && p_win < 0.4;
                if is_r12_behind {
                    game_had_r12_behind = true;
                    r12_behind_acc.add_value(p_win, y);
                }
                if item_turn.round >= 5 {
                    game_had_r5p = true;
                    r5p_acc.add_value(p_win, y);
                }
                let bucket = if item_turn.round <= 2 {
                    &mut r12_acc
                } else {
                    &mut r3p_acc
                };
                bucket.add_value(p_win, y);
                let inferred = if is_synth_peer {
                    None
                } else if item_turn.ended_round_by_declare_end
                    && matches!(item_turn.game.state.waiting, WaitingV2::Action { .. })
                    && ((bits >> IDX_DECLARE_END) & 1) != 0
                {
                    round_end_declare_end_inferred += 1;
                    Some((IDX_DECLARE_END, true))
                } else if let Some(next_turn) = replay.turns.get(ti + 1) {
                    infer_played_action(&REGISTRY_V2, &item_turn.game, &next_turn.game)
                } else {
                    None
                };
                if let Some((act_idx, true)) = inferred {
                    all_acc.add_action(&lp, bits, act_idx);
                    bucket.add_action(&lp, bits, act_idx);
                    phase_acc.add_action(&lp, bits, act_idx);
                    if is_r12_behind {
                        r12_behind_acc.add_action(&lp, bits, act_idx);
                    }
                    if item_turn.round >= 5 {
                        r5p_acc.add_action(&lp, bits, act_idx);
                    }
                }
            }
        }
        if game_had_turn {
            decisive_games_with_turns += 1;
            match replay.winner_source {
                WinnerSource::StateLog => resolved_via_log_winner += 1,
                WinnerSource::ThinkSidecar => resolved_via_think_sidecar += 1,
                WinnerSource::None => {}
            }
            match replay.ended_by_ko {
                Some(true) => decisive_ko_games += 1,
                Some(false) => decisive_concede_games += 1,
                None => decisive_unknown_end_games += 1,
            }
            if game_had_r12_behind {
                r12_behind_games += 1;
            }
            if game_had_r5p {
                r5p_games += 1;
            }
        } else {
            decisive_r0_no_turns += 1;
        }
    }

    let r5p_low_sample = r5p_games < 15;
    let selection_bias_note = if unresolved_ko_no_sidecar > 0 {
        format!(
            "Resolved {resolved_via_log_winner} via stateLog winner and {resolved_via_think_sidecar} via fail-closed .think.jsonl sidecar; excludes {skipped_undecided} undecided/draw/truncated logs (incl. {unresolved_ko_no_sidecar} unresolved KO logs lacking sidecar), which may bias toward concedes or shorter matches."
        )
    } else if resolved_via_think_sidecar > 0 {
        format!(
            "Resolved {resolved_via_log_winner} via stateLog winner and {resolved_via_think_sidecar} via fail-closed .think.jsonl sidecar; excludes {skipped_undecided} undecided/draw/truncated logs."
        )
    } else {
        format!(
            "Resolved {resolved_via_log_winner} via stateLog winner (0 sidecar fallbacks); excludes {skipped_undecided} undecided/draw/truncated logs (winner=None)."
        )
    };
    json!({
        "checkpoint_name": ckpt_stem_name,
        "min_round": min_round,
        "sort_order": sort_order,
        "date_from": date_from,
        "scanned_logs": scanned,
        "skipped_non_log": skipped_non_log,
        "skipped_undecided": skipped_undecided,
        "resolved_via_log_winner": resolved_via_log_winner,
        "resolved_via_think_sidecar": resolved_via_think_sidecar,
        "unresolved_ko_no_sidecar": unresolved_ko_no_sidecar,
        "decisive_games": decisive_games_with_turns,
        "decisive_ko_games": decisive_ko_games,
        "decisive_concede_games": decisive_concede_games,
        "decisive_unknown_end_games": decisive_unknown_end_games,
        "decisive_r0_no_turns": decisive_r0_no_turns,
        "r1_2_behind_games": r12_behind_games,
        "r5p_games": r5p_games,
        "r5p_low_sample": r5p_low_sample,
        "round_end_declare_end_inferred": round_end_declare_end_inferred,
        "phase_counts": phase_counts.to_json(),
        "selection_bias_note": selection_bias_note,
        "overall": all_acc.to_json(),
        "r1_2": r12_acc.to_json(),
        "r1_2_behind": r12_behind_acc.to_json(),
        "r3p": r3p_acc.to_json(),
        "r5p": r5p_acc.to_json(),
        "phases": {
            "action": phase_action_acc.to_json(),
            "init_hands": phase_init_hands_acc.to_json(),
            "init_actives": phase_init_actives_acc.to_json(),
            "death_switch": phase_death_switch_acc.to_json(),
            "reroll_dice": phase_reroll_acc.to_json(),
            "select_card": phase_select_card_acc.to_json(),
            "select_option": phase_select_option_acc.to_json(),
        },
    })
}

pub fn run_eval_replays_cli(args: &[String]) {
    if crate::has_help_flag(args) {
        println!(
            "Usage: retaim-ai eval-replays <file_or_dir> --checkpoint <path> [--native-metal] [--precision <f16|bf16|f32>] [--max-files 200] [--min-round 1] [--date-from YYYYMMDD] [--oldest-first] [--out <json>]"
        );
        return;
    }
    let value_flags = [
        "--checkpoint",
        "--precision",
        "--max-files",
        "--min-round",
        "--date-from",
        "--out",
    ];
    let bool_flags = ["--native-metal", "--oldest-first"];
    let (target_str, flag_args) = split_positional_and_flags(args, &value_flags).unwrap_or_else(|e| {
        eprintln!(
            "Usage: retaim-ai eval-replays <file_or_dir> --checkpoint <path> [--native-metal] [--precision <f16|bf16|f32>] [--max-files 200] [--min-round 1] [--date-from YYYYMMDD] [--oldest-first] [--out <json>]\nError: {e}"
        );
        std::process::exit(1);
    });
    validate_cli_flags("eval-replays", &flag_args, &value_flags, &bool_flags);
    let full_args: Vec<String> = std::iter::once("retaim-ai".to_string())
        .chain(std::iter::once("eval-replays".to_string()))
        .chain(flag_args.iter().cloned())
        .collect();
    let ckpt = arg_val(&full_args, "--checkpoint").unwrap_or_else(|| {
        eprintln!("eval-replays requires --checkpoint <path>");
        std::process::exit(1);
    });
    let native_metal = flag_args.iter().any(|a| a == "--native-metal");
    let oldest_first = flag_args.iter().any(|a| a == "--oldest-first");
    let precision = arg_val(&full_args, "--precision");
    let max_files: usize = parse_arg(&full_args, "--max-files").unwrap_or(200);
    let min_round: u8 = parse_arg(&full_args, "--min-round").unwrap_or(1);
    let date_from = arg_val(&full_args, "--date-from");
    let out_path = arg_val(&full_args, "--out").map(PathBuf::from);

    let eval = load_eval_for_analyze(&ckpt, native_metal, precision.as_deref());
    let files = collect_json_files_filtered(
        Path::new(&target_str),
        max_files,
        !oldest_first,
        date_from.as_deref(),
    );
    let sort_order = if oldest_first {
        "oldest_first"
    } else {
        "newest_first"
    };
    let ckpt_stem_name = Path::new(&ckpt)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let report = eval_replays_on_paths(
        &files,
        &|g| eval.eval_policy_and_pwin(g),
        &ckpt_stem_name,
        min_round,
        sort_order,
        date_from.as_deref(),
    );
    let decisive_games_with_turns = report["decisive_games"].as_u64().unwrap_or(0);
    let decisive_ko_games = report["decisive_ko_games"].as_u64().unwrap_or(0);
    let decisive_concede_games = report["decisive_concede_games"].as_u64().unwrap_or(0);
    let decisive_unknown_end_games = report["decisive_unknown_end_games"].as_u64().unwrap_or(0);
    let decisive_r0_no_turns = report["decisive_r0_no_turns"].as_u64().unwrap_or(0);
    let skipped_undecided = report["skipped_undecided"].as_u64().unwrap_or(0);
    let skipped_non_log = report["skipped_non_log"].as_u64().unwrap_or(0);
    let r12_behind_games = report["r1_2_behind_games"].as_u64().unwrap_or(0);
    let r5p_games = report["r5p_games"].as_u64().unwrap_or(0);
    let r5p_low_sample = report["r5p_low_sample"].as_bool().unwrap_or(false);
    let ov = &report["overall"];
    let r12 = &report["r1_2"];
    let r12b = &report["r1_2_behind"];
    let r3p = &report["r3p"];
    let r5p = &report["r5p"];
    println!(
        "[EvalReplays] ckpt={} order={} games={} (ko={} concede={} unk={} r0_no_turns={}, undecided={}, non_log={}) turns={} | brier={:.4} BSS={:+.4} logloss={:.4} ECE={:.4} | unique_inferred={}/{} top1={:.2}% top3={:.2}%",
        ckpt_stem_name,
        sort_order,
        decisive_games_with_turns,
        decisive_ko_games,
        decisive_concede_games,
        decisive_unknown_end_games,
        decisive_r0_no_turns,
        skipped_undecided,
        skipped_non_log,
        ov["n_turns"].as_u64().unwrap_or(0),
        ov["brier_score"].as_f64().unwrap_or(0.0),
        ov["brier_skill_score"].as_f64().unwrap_or(0.0),
        ov["log_loss"].as_f64().unwrap_or(0.0),
        ov["ece_10bin"].as_f64().unwrap_or(0.0),
        ov["inferred_actions"].as_u64().unwrap_or(0),
        ov["n_turns"].as_u64().unwrap_or(0),
        ov["top1_agreement"].as_f64().unwrap_or(0.0) * 100.0,
        ov["top3_agreement"].as_f64().unwrap_or(0.0) * 100.0,
    );
    if r12["n_turns"].as_u64().unwrap_or(0) > 0
        || r12b["n_turns"].as_u64().unwrap_or(0) > 0
        || r3p["n_turns"].as_u64().unwrap_or(0) > 0
        || r5p["n_turns"].as_u64().unwrap_or(0) > 0
    {
        let r5p_tag = if r5p_low_sample { " [LOW_SAMPLE]" } else { "" };
        println!(
            "[EvalReplays] slices: r1_2 n={} brier={:.4} ECE={:.4} | r1_2_behind(p<0.4) games={} n={} mean_y={:.3} brier={:.4} ECE={:.4} | r3p n={} brier={:.4} ECE={:.4} | r5p games={}{} n={} mean_y={:.3} brier={:.4} ECE={:.4}",
            r12["n_turns"].as_u64().unwrap_or(0),
            r12["brier_score"].as_f64().unwrap_or(0.0),
            r12["ece_10bin"].as_f64().unwrap_or(0.0),
            r12_behind_games,
            r12b["n_turns"].as_u64().unwrap_or(0),
            r12b["mean_y"].as_f64().unwrap_or(0.0),
            r12b["brier_score"].as_f64().unwrap_or(0.0),
            r12b["ece_10bin"].as_f64().unwrap_or(0.0),
            r3p["n_turns"].as_u64().unwrap_or(0),
            r3p["brier_score"].as_f64().unwrap_or(0.0),
            r3p["ece_10bin"].as_f64().unwrap_or(0.0),
            r5p_games,
            r5p_tag,
            r5p["n_turns"].as_u64().unwrap_or(0),
            r5p["mean_y"].as_f64().unwrap_or(0.0),
            r5p["brier_score"].as_f64().unwrap_or(0.0),
            r5p["ece_10bin"].as_f64().unwrap_or(0.0),
        );
    }
    if let Some(op) = out_path {
        if let Some(parent) = op.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).unwrap_or_else(|e| {
                eprintln!("mkdir failed: {e}");
                std::process::exit(1);
            });
        }
        let body = serde_json::to_string_pretty(&report).expect("serialize eval-replays report");
        fs::write(&op, body).unwrap_or_else(|e| {
            eprintln!("write failed: {e}");
            std::process::exit(1);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dag_bomb_and_cycle_rejected_cleanly() {
        let cyclic = r#"{"store":[{"$":0}],"log":[{"s":{"$":0},"e":[],"r":true}]}"#;
        let err = hydrate_serialized_log(&REGISTRY_V2, cyclic).unwrap_err();
        assert!(err.contains("cyclic"), "unexpected err: {err}");

        let mut store = vec![serde_json::json!({"a": 1})];
        for i in 0..70usize {
            store.push(serde_json::json!({"$": i}));
        }
        let deep = serde_json::json!({
            "store": store,
            "log": [{"s": {"$": 70}, "e": [], "r": true}]
        })
        .to_string();
        let err2 = hydrate_serialized_log(&REGISTRY_V2, &deep).unwrap_err();
        assert!(err2.contains("depth exceeded"), "unexpected err: {err2}");
    }

    #[test]
    fn synthetic_serialized_log_hydrates_and_strips_pii() {
        let sample = serde_json::json!({
            "profile": {"name": "SECRET_PLAYER_HANDLE", "uid": "guest-999999"},
            "store": [],
            "log": [{
                "s": {
                    "phase": "action",
                    "prevPhase": "roll",
                    "roundNumber": 2,
                    "currentTurn": 0,
                    "winner": null,
                    "iterators": {"random": 12345, "id": -500020},
                    "extensions": [
                        {"definition": {"$$": "extensions", "id": 50332024}, "state": {"first": [false, true]}}
                    ],
                    "players": [
                        {
                            "who": 0,
                            "activeCharacterId": -500001,
                            "dice": [8, 1, 1, 2],
                            "declaredEnd": false,
                            "hasDefeated": false,
                            "canCharged": true,
                            "plungingStatus": 1,
                            "legendUsed": false,
                            "skipNextTurn": false,
                            "defeatedSwitching": false,
                            "characters": [
                                {"id": -500001, "definition": {"$$": "characters", "id": 1101}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 1, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                {"id": -500002, "definition": {"$$": "characters", "id": 1201}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 2}, "entities": []},
                                {"id": -500003, "definition": {"$$": "characters", "id": 1301}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 3, "alive": 1, "aura": 0}, "entities": []}
                            ],
                            "combatStatuses": [],
                            "summons": [],
                            "supports": [{"id": -500010, "definition": {"$$": "entities", "id": 331006}, "entryStatus": 0, "variables": {}, "attachments": []}],
                            "hands": [
                                {"id": -500011, "definition": {"$$": "entities", "id": 332004}, "entryStatus": 0, "variables": {}, "attachments": []},
                                {"id": -500012, "definition": {"$$": "entities", "id": 332005}, "entryStatus": 0, "variables": {}, "attachments": []}
                            ],
                            "pile": [],
                            "initialPile": [{"$$": "entities", "id": 332004}],
                            "removedEntities": []
                        },
                        {
                            "who": 1,
                            "activeCharacterId": -500004,
                            "dice": [3, 3],
                            "declaredEnd": false,
                            "hasDefeated": false,
                            "canCharged": true,
                            "plungingStatus": 0,
                            "legendUsed": false,
                            "skipNextTurn": false,
                            "defeatedSwitching": false,
                            "characters": [
                                {"id": -500004, "definition": {"$$": "characters", "id": 1401}, "entryStatus": 0, "variables": {"health": 8, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                {"id": -500005, "definition": {"$$": "characters", "id": 1501}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                {"id": -500006, "definition": {"$$": "characters", "id": 1601}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []}
                            ],
                            "combatStatuses": [],
                            "summons": [],
                            "supports": [],
                            "hands": [],
                            "pile": [],
                            "initialPile": [],
                            "removedEntities": []
                        }
                    ]
                },
                "e": [],
                "r": true
            }]
        })
        .to_string();
        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate valid replay");
        assert_eq!(rep.turns.len(), 1);
        let t = &rep.turns[0];
        assert_eq!(t.round, 2);
        assert_eq!(t.actor, 0);
        assert_eq!(t.game.state.players[0].dice.total(), 4);
        assert_eq!(t.game.state.players[0].hands.len(), 2);
        assert!(!t.game.state.players[0].hands.as_slice()[0].not_initial);
        assert!(t.game.state.players[0].hands.as_slice()[1].not_initial);
        assert_eq!(t.game.state.players[0].supports.len(), 1);
        assert_eq!(t.game.state.extensions.lyresong_is_first, [false, true]);
        assert!(t.game.legal_action_bits(&REGISTRY_V2) != 0);

        let report = AnalyzeReport {
            source_hash: rep.source_hash.clone(),
            hydrated_turns: 1,
            skipped_entries: 0,
            final_winner: None,
            blunder_thresh: 0.15,
            seats: [
                AnalyzeSeatSummary {
                    turns: 1,
                    blunders: 0,
                    missed_lethals: 0,
                    mean_pwin_loss: 0.0,
                },
                AnalyzeSeatSummary {
                    turns: 0,
                    blunders: 0,
                    missed_lethals: 0,
                    mean_pwin_loss: 0.0,
                },
            ],
            turns: vec![],
        };
        let serialized = serde_json::to_string(&report.to_json()).unwrap();
        assert!(!serialized.contains("SECRET_PLAYER_HANDLE"));
        assert!(!serialized.contains("guest-999999"));
    }

    #[test]
    fn split_positional_and_flags_handles_ordering_and_errors() {
        let vf = ["--checkpoint", "--out"];
        let (p1, f1) = split_positional_and_flags(
            &[
                "--checkpoint".into(),
                "m.safetensors".into(),
                "replay.json".into(),
                "--native-metal".into(),
            ],
            &vf,
        )
        .unwrap();
        assert_eq!(p1, "replay.json");
        assert_eq!(f1, vec!["--checkpoint", "m.safetensors", "--native-metal"]);

        let (p2, f2) = split_positional_and_flags(
            &["logs".into(), "--out".into(), "puzzles.jsonl".into()],
            &vf,
        )
        .unwrap();
        assert_eq!(p2, "logs");
        assert_eq!(f2, vec!["--out", "puzzles.jsonl"]);

        assert!(split_positional_and_flags(&["--out".into(), "a".into()], &vf).is_err());
        assert!(split_positional_and_flags(&["a".into(), "b".into()], &vf).is_err());
    }

    #[test]
    fn dice_cap_and_extensions_defaults_dedup_and_defeated_switching_closeout() {
        let many_dice: Vec<u8> = vec![7; 300];
        let sample = serde_json::json!({
            "store": [],
            "log": [
                {
                    "s": {
                        "phase": "action", "prevPhase": "roll", "roundNumber": 3, "currentTurn": 0,
                        "winner": null, "iterators": {"random": 123, "id": -500020},
                        "extensions": [
                            {"definition": {"$$": "extensions", "id": 50332024}, "state": {"first": [false]}},
                            {"definition": {"$$": "extensions", "id": 50002602}, "state": {"absorbed": [[1, 1, 9, 2], []]}}
                        ],
                        "players": [
                            {
                                "who": 0, "activeCharacterId": -500001, "dice": many_dice,
                                "declaredEnd": false, "defeatedSwitching": false,
                                "characters": [
                                    {"id": -500001, "definition": {"$$": "characters", "id": 1101}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                    {"id": -500002, "definition": {"$$": "characters", "id": 1201}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                    {"id": -500003, "definition": {"$$": "characters", "id": 1301}, "entryStatus": 0, "variables": {"health": 10, "maxHealth": 10, "energy": 0, "maxEnergy": 3, "alive": 1, "aura": 0}, "entities": []}
                                ],
                                "combatStatuses": [], "summons": [], "supports": [], "hands": [], "pile": [], "initialPile": [], "removedEntities": []
                            },
                            {
                                "who": 1, "activeCharacterId": -500004, "dice": [],
                                "declaredEnd": false, "defeatedSwitching": false,
                                "characters": [
                                    {"id": -500004, "definition": {"$$": "characters", "id": 1401}, "entryStatus": 0, "variables": {"health": 2, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                    {"id": -500005, "definition": {"$$": "characters", "id": 1501}, "entryStatus": 0, "variables": {"health": 1, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 1, "aura": 0}, "entities": []},
                                    {"id": -500006, "definition": {"$$": "characters", "id": 1601}, "entryStatus": 0, "variables": {"health": 0, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": 0, "aura": 0}, "entities": []}
                                ],
                                "combatStatuses": [], "summons": [], "supports": [], "hands": [], "pile": [], "initialPile": [], "removedEntities": []
                            }
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "roundNumber": 3, "currentTurn": 1, "winner": null,
                        "players": [{"defeatedSwitching": false}, {"defeatedSwitching": true}]
                    }, "e": [], "r": true
                },
                {
                    "s": {"phase": "gameEnd", "roundNumber": 3, "currentTurn": 0, "winner": 0, "players": [{}, {}]},
                    "e": [], "r": false
                }
            ]
        }).to_string();
        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate");
        assert_eq!(rep.turns.len(), 1);
        let t = &rep.turns[0];
        assert!(t.game.state.players[0].dice.total() <= retaim_core::v2::state::MAX_DICE);
        assert_eq!(t.game.state.extensions.lyresong_is_first, [false, true]);
        assert_eq!(t.game.state.extensions.absorbed[0].as_slice(), &[1, 2]);
        assert_eq!(t.closed_out_winner, Some(0));
        assert!(
            find_forced_lethal_line(&REGISTRY_V2, &t.game, 0, 0, 128, 10).is_none(),
            "max_depth == 0 must disable lethal DFS"
        );
    }

    #[test]
    fn calibration_accum_bss_ece_logloss_and_topk_agreement() {
        let mut acc = CalibrationAccum::default();
        // Perfect-ish predictions vs climatology (2 wins, 2 losses -> clim = 0.25).
        acc.add_value(0.95, 1.0);
        acc.add_value(0.85, 1.0);
        acc.add_value(0.15, 0.0);
        acc.add_value(0.05, 0.0);
        // Log-loss clamp test on extreme 0.0/1.0 wrong predictions must stay finite.
        let mut acc_clamp = CalibrationAccum::default();
        acc_clamp.add_value(0.0, 1.0);
        acc_clamp.add_value(1.0, 0.0);
        let c_js = acc_clamp.to_json();
        assert!(c_js["log_loss"].as_f64().unwrap().is_finite());

        // Action top-1 / top-3 agreement (legal bits: 0, 1, 2, 3, 4).
        let bits = 0b1_1111u128;
        let mut lp = [f32::NEG_INFINITY; ACTION_SPACE_SIZE];
        lp[0] = -0.1;
        lp[1] = -0.5;
        lp[2] = -1.0;
        lp[3] = -2.0;
        lp[4] = -3.0;
        acc.add_action(&lp, bits, 0); // top1 + top3
        acc.add_action(&lp, bits, 2); // top3 only
        acc.add_action(&lp, bits, 4); // miss
        // Illegal action must be ignored.
        acc.add_action(&lp, bits, 67);

        let js = acc.to_json();
        assert_eq!(js["n_turns"], 4);
        assert!((js["brier_climatology"].as_f64().unwrap() - 0.25).abs() < 1e-9);
        assert!((js["brier_score"].as_f64().unwrap() - 0.0125).abs() < 1e-6);
        assert!((js["brier_skill_score"].as_f64().unwrap() - 0.95).abs() < 1e-5);
        assert!((js["ece_10bin"].as_f64().unwrap() - 0.10).abs() < 1e-5);
        assert_eq!(js["inferred_actions"], 3);
        assert!((js["top1_agreement"].as_f64().unwrap() - 1.0 / 3.0).abs() < 1e-9);
        assert!((js["top3_agreement"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn puzzle_mine_chs_renderer_has_no_raw_enums_or_opp_hand_leak() {
        let mut names = HashMap::new();
        names.insert(1101, "甘雨".to_string());
        names.insert(11012, "山泽麟迹".to_string());
        names.insert(1201, "芭芭拉".to_string());
        names.insert(1401, "菲谢尔".to_string());
        names.insert(332004, "运筹帷幄".to_string());
        names.insert(331101, "元素共鸣：交织之冰".to_string());

        let deck = [332004u32; 30];
        let mut game = GameV2::new_game(
            &REGISTRY_V2,
            [1101, 1201, 1401],
            &deck,
            [1401, 1101, 1201],
            &deck,
            GameConfigV2::default(),
            42,
        )
        .unwrap();
        game.state.phase = PhaseKind::Action;
        game.state.waiting = WaitingV2::Action { who: 0 };
        game.state.players[0].active_char_uid = game.state.players[0].characters[0].uid;
        game.state.players[1].active_char_uid = game.state.players[1].characters[0].uid;
        game.state.players[1].declared_end = true;
        game.state.players[0].dice = retaim_core::v2::state::DicePoolV2::EMPTY;
        game.state.players[0].dice.add(DiceKind::Geo, 1);
        game.state.players[0].dice.add(DiceKind::Cryo, 1);
        game.state.players[0].dice.add(DiceKind::Anemo, 1);
        game.state.players[0].invalidate_listen();
        // Ensure opponent has a hidden hand card whose name must NEVER appear in opponent board.
        let secret_def = REGISTRY_V2.find_entity(331101).expect("331101");
        game.state.players[1].hands.clear();
        game.state.players[1].hands.push(CardInst {
            uid: Uid(60_001),
            def_idx: secret_def,
            entry_status: EntryStatusKind::Settled,
            not_initial: false,
            uninit_vars: false,
            is_revealed: false,
            vars: [0; 4],
        });
        let me_def = REGISTRY_V2.find_entity(332004).expect("332004");
        game.state.players[0].hands.clear();
        game.state.players[0].hands.push(CardInst {
            uid: Uid(60_002),
            def_idx: me_def,
            entry_status: EntryStatusKind::Settled,
            not_initial: false,
            uninit_vars: false,
            is_revealed: false,
            vars: [0; 4],
        });

        let pv = vec![Action::UseSkill(1).to_index().unwrap(), IDX_DECLARE_END];
        let pv_sub: Vec<(usize, u8)> = pv.iter().map(|&a| (a, 0)).collect();
        let steps = replay_pv_steps_chs(&REGISTRY_V2, &game, 0, &pv_sub, &names);
        assert_eq!(steps.len(), 2);
        let row = PuzzleRow {
            puzzle_id: "0123456789abcdef".to_string(),
            source_hash: "deadbeef".to_string(),
            log_idx: 0,
            round: 3,
            actor: 0,
            plies: 2,
            solution_actions: pv,
            solution_names: vec!["UseSkill(1)".to_string(), "DeclareEnd".to_string()],
            solution_steps_chs: steps,
            opp_declared_end: false,
            missed_in_game: true,
            chars_me: [1101, 1201, 1401],
            chars_opp: [1401, 1101, 1201],
            hp_me: [10, 10, 10],
            hp_opp: [10, 10, 10],
            dice_me: vec![6, 1, 5],
            hand_oids: vec![332004],
        };
        let me_lines = render_side_board_chs(&REGISTRY_V2, &game.state.players[0], true, &names);
        let opp_lines = render_side_board_chs(&REGISTRY_V2, &game.state.players[1], false, &names);
        let md = render_puzzle_card_md(1, &row, &me_lines, &opp_lines);

        assert!(
            md.contains("1冰 + 1风 + 1岩"),
            "expected Chinese dice in: {md}"
        );
        assert!(md.contains("甘雨"), "expected Chinese char name in: {md}");
        assert!(
            md.contains("运筹帷幄"),
            "expected own hand card name in: {md}"
        );
        assert!(
            md.contains("宣布结束回合"),
            "expected Chinese DeclareEnd in: {md}"
        );
        assert!(
            !md.contains("元素共鸣：交织之冰"),
            "opponent hidden hand card leaked! {md}"
        );
        assert!(!md.contains("UseSkill("));
        assert!(!md.contains("SwitchActive("));
        assert!(!md.contains("PlayCard {"));
        assert!(!md.contains("ElementalTuning {"));
        assert!(!md.contains("[6, 1, 5]"));

        // Verify visible_var lookup: 111011 (冰灵珠) has hintIcon at vars[0]=1 and usage at vars[1]=2;
        // 211031 (冷血之剑) has visible_var=255 and internal usagePerRound at vars[0]=1.
        names.insert(111011, "冰灵珠".to_string());
        names.insert(211031, "冷血之剑".to_string());
        let orb_def = REGISTRY_V2.find_entity(111011).expect("111011");
        assert_eq!(
            describe_entity_chs(&REGISTRY_V2, orb_def, &[1, 2, 0, 0], &names),
            "「冰灵珠(2)」"
        );
        let sword_def = REGISTRY_V2.find_entity(211031).expect("211031");
        assert_eq!(
            describe_entity_chs(&REGISTRY_V2, sword_def, &[1, 0, 0], &names),
            "「冷血之剑」"
        );

        // Verify non-equip target_bank resolution: 332012 (快快缝补术, MY_SUMMONS).
        names.insert(332012, "快快缝补术".to_string());
        let knit_def = REGISTRY_V2.find_entity(332012).expect("332012");
        game.state.players[0].summons.clear();
        game.state.players[0].summons.push(SummonInst {
            uid: Uid(60_003),
            def_idx: orb_def,
            entry_status: EntryStatusKind::Settled,
            vars: [1, 2, 0, 0],
        });
        game.state.players[0].hands.clear();
        game.state.players[0].hands.push(CardInst {
            uid: Uid(60_004),
            def_idx: knit_def,
            entry_status: EntryStatusKind::Settled,
            not_initial: false,
            uninit_vars: false,
            is_revealed: false,
            vars: [0; 4],
        });
        let knit_desc = describe_action_chs(
            &REGISTRY_V2,
            &game.state,
            0,
            Action::PlayCard {
                hand_idx: 0,
                target_slot: 1,
            },
            &names,
        );
        assert_eq!(
            knit_desc,
            "打出「快快缝补术」（目标：我方召唤物「冰灵珠」）"
        );
    }

    #[test]
    fn collect_json_files_filtered_orders_and_filters_date_prefix() {
        let dir =
            std::env::temp_dir().join(format!("retaim_eval_replays_filter_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for name in [
            "20261219-010000_room1.json",
            "20261224-020000_room2.json",
            "20261226-030000_room3.json",
            "2026122中.json",
            "notes_20261226.json",
            "ignore.txt",
        ] {
            fs::write(dir.join(name), "{}").unwrap();
        }
        let newest = collect_json_files_filtered(&dir, 10, true, Some("20261224"));
        let newest_names: Vec<_> = newest
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            newest_names,
            vec![
                "2026122中.json",
                "20261226-030000_room3.json",
                "20261224-020000_room2.json",
            ]
        );

        let oldest = collect_json_files_filtered(&dir, 2, false, None);
        let oldest_names: Vec<_> = oldest
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            oldest_names,
            vec!["20261219-010000_room1.json", "20261224-020000_room2.json"]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hydrate_distinguishes_ko_from_concede() {
        let make_log = |loser_alive: i32| {
            serde_json::json!({
                "store": [],
                "log": [{
                    "s": {
                        "phase": "gameEnd",
                        "roundNumber": 3,
                        "currentTurn": 0,
                        "winner": 0,
                        "players": [
                            {
                                "who": 0,
                                "characters": [
                                    {"id": -1, "definition": {"$$": "characters", "id": 1101}, "variables": {"alive": 1, "health": 5}}
                                ]
                            },
                            {
                                "who": 1,
                                "characters": [
                                    {"id": -2, "definition": {"$$": "characters", "id": 1401}, "variables": {"alive": loser_alive, "health": if loser_alive == 0 { 0 } else { 8 }}}
                                ]
                            }
                        ]
                    },
                    "e": [],
                    "r": false
                }]
            })
            .to_string()
        };
        let ko = hydrate_serialized_log(&REGISTRY_V2, &make_log(0)).expect("hydrate ko");
        assert_eq!(ko.final_winner, Some(0));
        assert_eq!(ko.ended_by_ko, Some(true));

        let concede = hydrate_serialized_log(&REGISTRY_V2, &make_log(1)).expect("hydrate concede");
        assert_eq!(concede.final_winner, Some(0));
        assert_eq!(concede.ended_by_ko, Some(false));

        let draw_log = serde_json::json!({
            "store": [],
            "log": [{"s": {"phase": "gameEnd", "roundNumber": 3, "currentTurn": 0, "winner": 2, "players": []}, "e": [], "r": false}]
        })
        .to_string();
        assert_eq!(
            hydrate_serialized_log(&REGISTRY_V2, &draw_log)
                .unwrap()
                .ended_by_ko,
            None
        );

        let missing_vars = serde_json::json!({
            "store": [],
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": 3,
                    "currentTurn": 0,
                    "winner": 0,
                    "players": [
                        {"who": 0, "characters": [{"id": -1, "definition": {"$$": "characters", "id": 1101}, "variables": {"alive": 1}}]},
                        {"who": 1, "characters": [{"id": -2, "definition": {"$$": "characters", "id": 1401}}]}
                    ]
                },
                "e": [],
                "r": false
            }]
        })
        .to_string();
        assert_eq!(
            hydrate_serialized_log(&REGISTRY_V2, &missing_vars)
                .unwrap()
                .ended_by_ko,
            None
        );
    }

    fn base_test_player(
        who: u8,
        active_id: i64,
        char_ids: [(i64, u32, i32, i32); 3],
        dice: Vec<u8>,
        hands: Vec<(i64, u32)>,
        declared_end: bool,
        defeated_switching: bool,
        skip_next_turn: bool,
    ) -> Value {
        let characters: Vec<Value> = char_ids
            .iter()
            .map(|&(id, oid, hp, alive)| {
                json!({
                    "id": id,
                    "definition": {"$$": "characters", "id": oid},
                    "entryStatus": 0,
                    "variables": {"health": hp, "maxHealth": 10, "energy": 0, "maxEnergy": 2, "alive": alive, "aura": 0},
                    "entities": []
                })
            })
            .collect();
        let hand_objs: Vec<Value> = hands
            .iter()
            .map(|&(id, oid)| {
                json!({
                    "id": id,
                    "definition": {"$$": "entities", "id": oid},
                    "entryStatus": 0,
                    "variables": {},
                    "attachments": []
                })
            })
            .collect();
        json!({
            "who": who,
            "activeCharacterId": active_id,
            "dice": dice,
            "declaredEnd": declared_end,
            "hasDefeated": false,
            "canCharged": true,
            "plungingStatus": 0,
            "legendUsed": false,
            "skipNextTurn": skip_next_turn,
            "defeatedSwitching": defeated_switching,
            "characters": characters,
            "combatStatuses": [],
            "summons": [],
            "supports": [],
            "hands": hand_objs,
            "pile": [],
            "initialPile": [],
            "removedEntities": []
        })
    }

    #[test]
    fn round_ending_second_player_declare_end_and_ghost_turn_handling() {
        let p0_chars = [(-1, 1101, 10, 1), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p1_chars = [(-4, 1401, 10, 1), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let sample = json!({
            "store": [],
            "log": [
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 0,
                        "winner": null, "iterators": {"random": 11},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], true, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 1,
                        "winner": null, "iterators": {"random": 12},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], true, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, true),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 1,
                        "winner": null, "iterators": {"random": 13},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], true, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "end", "prevPhase": "action", "roundNumber": 1, "currentTurn": 0,
                        "winner": null, "iterators": {"random": 14},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], false, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "roll", "roundNumber": 2, "currentTurn": 0,
                        "winner": null, "iterators": {"random": 15},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![8, 1], vec![], false, false, false),
                            base_test_player(1, -4, p1_chars, vec![8, 3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 2, "currentTurn": 1,
                        "winner": null, "iterators": {"random": 16},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![8, 1], vec![], true, false, false),
                            base_test_player(1, -4, p1_chars, vec![8, 3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 2, "currentTurn": 0,
                        "winner": null, "iterators": {"random": 17},
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![8, 1], vec![], true, false, false),
                            base_test_player(1, -4, p1_chars, vec![8, 3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {"phase": "gameEnd", "roundNumber": 2, "currentTurn": 0, "winner": 1, "players": [{}, {}]},
                    "e": [], "r": false
                }
            ]
        })
        .to_string();

        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate");
        assert_eq!(rep.phase_counts.action, 3);
        assert_eq!(rep.turns.len(), 3);
        // Ghost declaredEnd (idx 0) and skipNextTurn (idx 1) were skipped.
        assert_eq!(rep.turns[0].log_idx, 2);
        assert_eq!(rep.turns[0].round, 1);
        assert_eq!(rep.turns[0].actor, 1);
        assert!(rep.turns[0].ended_round_by_declare_end);
        assert!(
            ((rep.turns[0].game.legal_action_bits(&REGISTRY_V2) >> IDX_DECLARE_END) & 1) != 0,
            "DeclareEnd must be legal on round-ending turn"
        );
        assert_eq!(rep.turns[1].log_idx, 4);
        assert!(!rep.turns[1].ended_round_by_declare_end);
        // Ghost turn at idx 6 must NOT clobber closed_out_winner=Some(1) for idx 5.
        assert_eq!(rep.turns[2].log_idx, 5);
        assert_eq!(rep.turns[2].closed_out_winner, Some(1));
    }

    #[test]
    fn hydrates_non_action_phases_and_verifies_legal_action_bits() {
        let p0_chars = [(-1, 1101, 10, 1), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p1_chars = [(-4, 1401, 10, 1), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let p1_dead_active = [(-4, 1401, 0, 0), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let p1_all_dead = [(-4, 1401, 0, 0), (-5, 1501, 0, 0), (-6, 1601, 0, 0)];
        let hands0 = vec![
            (-10, 332004),
            (-11, 332005),
            (-12, 332004),
            (-13, 332005),
            (-14, 332004),
        ];
        let hands1 = vec![
            (-20, 332004),
            (-21, 332005),
            (-22, 332004),
            (-23, 332005),
            (-24, 332004),
        ];
        let sample = json!({
            "store": [],
            "log": [
                // 0: pre-draw initHands (r=true, empty hands) -> MUST skip fail-closed
                {
                    "s": {
                        "phase": "initHands", "prevPhase": null, "roundNumber": 0, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, 0, p0_chars, vec![], vec![], false, false, false),
                            base_test_player(1, 0, p1_chars, vec![], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                // 1: post-draw initHands (r=false, dealt opening hands) -> MUST hydrate SwitchHands
                {
                    "s": {
                        "phase": "initHands", "prevPhase": null, "roundNumber": 0, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, 0, p0_chars, vec![], hands0.clone(), false, false, false),
                            base_test_player(1, 0, p1_chars, vec![], hands1.clone(), false, false, false),
                        ]
                    }, "e": [], "r": false
                },
                // 2: initActives (r=true, active=0) -> MUST hydrate ChooseActive { is_init: true }
                {
                    "s": {
                        "phase": "initActives", "prevPhase": "initHands", "roundNumber": 0, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, 0, p0_chars, vec![], hands0.clone(), false, false, false),
                            base_test_player(1, 0, p1_chars, vec![], hands1.clone(), false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                // 3: roll WITHOUT pendingRequest (leftover dice) -> MUST skip fail-closed
                {
                    "s": {
                        "phase": "roll", "prevPhase": "end", "roundNumber": 2, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1, 2], hands0.clone(), false, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], hands1.clone(), false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                // 4: roll WITH complete pendingRequest and non-empty dice -> MUST hydrate RerollDice
                {
                    "s": {
                        "phase": "roll", "prevPhase": "initActives", "roundNumber": 1, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![8, 1, 1, 2, 3, 4, 5, 6], hands0.clone(), false, false, false),
                            base_test_player(1, -4, p1_chars, vec![8, 2, 2, 3, 4, 5, 6, 7], hands1.clone(), false, false, false),
                        ]
                    },
                    "pendingRequest": {"type": "rerollDice", "who": 0, "remaining": 1},
                    "e": [], "r": true
                },
                // 5: death-switch with dead active and alive bench -> MUST hydrate ChooseActive { is_init: false }
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 1, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], hands0.clone(), false, false, false),
                            base_test_player(1, -4, p1_dead_active, vec![3], hands1.clone(), false, true, false),
                        ]
                    }, "e": [], "r": true
                },
                // 6: death-switch with ALL dead -> MUST skip fail-closed
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 1, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], hands0.clone(), false, false, false),
                            base_test_player(1, -4, p1_all_dead, vec![3], hands1.clone(), false, true, false),
                        ]
                    }, "e": [], "r": true
                },
                // 7: death-switch with active still alive -> MUST skip fail-closed
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 1, "currentTurn": 1, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], hands0, false, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], hands1, false, true, false),
                        ]
                    }, "e": [], "r": true
                }
            ]
        })
        .to_string();

        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate");
        assert_eq!(rep.phase_counts.init_hands, 1);
        assert_eq!(rep.phase_counts.init_actives, 1);
        assert_eq!(rep.phase_counts.reroll_dice, 1);
        assert_eq!(rep.phase_counts.death_switch, 1);
        assert_eq!(rep.phase_counts.skipped_incomplete_prompts, 4);
        assert_eq!(rep.turns.len(), 4);

        // SwitchHands
        assert_eq!(
            rep.turns[0].game.state.waiting,
            WaitingV2::SwitchHands { who: 0 }
        );
        assert_eq!(
            rep.turns[0]
                .game
                .legal_action_bits(&REGISTRY_V2)
                .count_ones(),
            32
        );

        // InitActives
        assert_eq!(
            rep.turns[1].game.state.waiting,
            WaitingV2::ChooseActive {
                who: 0,
                is_init: true
            }
        );
        assert_eq!(rep.turns[1].game.legal_action_bits(&REGISTRY_V2), 0b111);

        // RerollDice
        assert_eq!(
            rep.turns[2].game.state.waiting,
            WaitingV2::RerollDice {
                who: 0,
                remaining: 1
            }
        );
        assert_eq!(
            rep.turns[2].game.stack.pending_request,
            Some(PendingRequestCtx::Reroll {
                who: 0,
                remaining: 1
            })
        );
        assert_eq!(
            rep.turns[2]
                .game
                .legal_action_bits(&REGISTRY_V2)
                .count_ones(),
            16
        );

        // Death-switch
        assert_eq!(
            rep.turns[3].game.state.waiting,
            WaitingV2::ChooseActive {
                who: 1,
                is_init: false
            }
        );
        assert_eq!(rep.turns[3].game.legal_action_bits(&REGISTRY_V2), 0b110);

        // infer_played_action must refuse non-Action states.
        assert!(
            infer_played_action(&REGISTRY_V2, &rep.turns[2].game, &rep.turns[3].game).is_none()
        );
    }

    #[test]
    fn select_card_and_select_option_complete_vs_fail_closed() {
        let ganyu_def = &REGISTRY_V2.characters[REGISTRY_V2.find_char(1101).unwrap() as usize];
        let skill_oid = REGISTRY_V2.skills[ganyu_def.declared_skills[0] as usize].official_id;
        let p0_chars = [(-1, 1101, 10, 1), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p1_chars = [(-4, 1401, 10, 1), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let make_entry = |pr: Value| {
            json!({
                "s": {
                    "phase": "action", "prevPhase": "action", "roundNumber": 2, "currentTurn": 0, "winner": null,
                    "players": [
                        base_test_player(0, -1, p0_chars, vec![1, 1], vec![], false, false, false),
                        base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, false),
                    ]
                },
                "pendingRequest": pr,
                "e": [], "r": true
            })
        };
        let sample = json!({
            "store": [],
            "log": [
                // 0: complete selectCard -> HYDRATE
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 2, "kind": 1,
                    "candidates": [332004, 332005],
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 1: missing via -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 2, "kind": 1,
                    "candidates": [332004, 332005]
                })),
                // 2: missing candidates -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 2, "kind": 1,
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 3: count != candidates.len() -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 3, "kind": 1,
                    "candidates": [332004, 332005],
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 4: missing kind -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 1,
                    "candidates": [332004],
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 5: kind=2 (playCard) missing targetMode -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 1, "kind": 2,
                    "candidates": [332004],
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 6: unknown candidate entity -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 1, "kind": 1,
                    "candidates": [999999999],
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 7: unknown callerId -> SKIP
                make_entry(json!({
                    "type": "selectCard", "who": 0, "count": 1, "kind": 1,
                    "candidates": [332004],
                    "via": {"skillId": skill_oid, "callerId": -9999}
                })),
                // 8: complete selectOption -> HYDRATE
                make_entry(json!({
                    "type": "selectOption", "who": 0, "count": 3,
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
                // 9: selectOption missing via -> SKIP
                make_entry(json!({
                    "type": "selectOption", "who": 0, "count": 2
                })),
                // 10: selectOption count out of range -> SKIP
                make_entry(json!({
                    "type": "selectOption", "who": 0, "count": 6,
                    "via": {"skillId": skill_oid, "callerId": -1}
                })),
            ]
        })
        .to_string();

        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate");
        assert_eq!(rep.phase_counts.select_card, 1);
        assert_eq!(rep.phase_counts.select_option, 1);
        assert_eq!(rep.phase_counts.skipped_incomplete_prompts, 9);
        assert_eq!(rep.turns.len(), 2);

        assert!(matches!(
            rep.turns[0].game.state.waiting,
            WaitingV2::SelectCard {
                who: 0,
                count: 2,
                kind: 1,
                candidates,
            } if candidates[2] == INVALID_DEF
                && candidates[3] == INVALID_DEF
                && candidates[4] == INVALID_DEF
        ));
        assert!(matches!(
            rep.turns[0].game.stack.pending_request,
            Some(PendingRequestCtx::SelectCard {
                who: 0,
                count: 2,
                kind: 1,
                candidates,
                ..
            }) if candidates[2] == INVALID_DEF
                && candidates[3] == INVALID_DEF
                && candidates[4] == INVALID_DEF
        ));
        assert_eq!(
            rep.turns[0]
                .game
                .legal_action_bits(&REGISTRY_V2)
                .count_ones(),
            2
        );

        assert_eq!(
            rep.turns[1].game.state.waiting,
            WaitingV2::SelectOption { who: 0, count: 3 }
        );
        assert!(matches!(
            rep.turns[1].game.stack.pending_request,
            Some(PendingRequestCtx::SelectOption { who: 0, .. })
        ));
        assert_eq!(
            rep.turns[1]
                .game
                .legal_action_bits(&REGISTRY_V2)
                .count_ones(),
            3
        );
    }

    #[test]
    fn opponent_seat_defeated_switching_and_double_ko_fail_closed() {
        let p0_chars = [(-1, 1101, 10, 1), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p0_dead_active = [(-1, 1101, 0, 0), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p1_dead_active = [(-4, 1401, 0, 0), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let p1_chars = [(-4, 1401, 10, 1), (-5, 1501, 10, 1), (-6, 1601, 10, 1)];
        let sample = json!({
            "store": [],
            "log": [
                // 0: P0 normal action turn before KOing P1
                {
                    "s": {
                        "phase": "action", "prevPhase": "roll", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1, 1], vec![], false, false, false),
                            base_test_player(1, -4, p1_chars, vec![3], vec![], false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                // 1: currentTurn is still 0, but ONLY opponent (seat 1) has defeatedSwitching=true
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], false, false, false),
                            base_test_player(1, -4, p1_dead_active, vec![3], vec![], false, true, false),
                        ]
                    }, "e": [], "r": true
                },
                // 2: simultaneous double-KO defeatedSwitching on both seats -> MUST skip fail-closed
                {
                    "s": {
                        "phase": "action", "prevPhase": "action", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_dead_active, vec![1], vec![], false, true, false),
                            base_test_player(1, -4, p1_dead_active, vec![3], vec![], false, true, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {"phase": "gameEnd", "roundNumber": 3, "currentTurn": 0, "winner": 0, "players": [{}, {}]},
                    "e": [], "r": false
                }
            ]
        })
        .to_string();

        let rep = hydrate_serialized_log(&REGISTRY_V2, &sample).expect("hydrate");
        assert_eq!(rep.phase_counts.action, 1);
        assert_eq!(rep.phase_counts.death_switch, 1);
        assert_eq!(rep.phase_counts.skipped_incomplete_prompts, 1);
        assert_eq!(rep.turns.len(), 2);

        // Neither opponent death-switch (idx 1) nor double-KO (idx 2) clobbered P0's closeout.
        assert_eq!(rep.turns[0].log_idx, 0);
        assert_eq!(rep.turns[0].closed_out_winner, Some(0));

        // idx 1 hydrated as Seat 1 death-switch, NOT Seat 0 Action.
        assert_eq!(rep.turns[1].log_idx, 1);
        assert_eq!(rep.turns[1].actor, 1);
        assert_eq!(
            rep.turns[1].game.state.waiting,
            WaitingV2::ChooseActive {
                who: 1,
                is_init: false
            }
        );
        assert_eq!(rep.turns[1].game.legal_action_bits(&REGISTRY_V2), 0b110);
    }

    #[test]
    fn sidecar_ko_fallback_standalone_ko_and_rejections() {
        let dir =
            std::env::temp_dir().join(format!("retaim_replay_sidecar_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p0_chars = [(-1, 1101, 10, 1), (-2, 1201, 10, 1), (-3, 1301, 10, 1)];
        let p1_alive_low = [(-4, 1401, 1, 1), (-5, 1501, 0, 0), (-6, 1601, 0, 0)];
        let p1_dead = [(-4, 1401, 0, 0), (-5, 1501, 0, 0), (-6, 1601, 0, 0)];
        let hands0 = vec![(-10, 332004), (-11, 332005)];
        let hands1 = vec![(-20, 332004), (-21, 332005)];

        let ko_replay = json!({
            "store": [],
            "log": [
                {
                    "s": {
                        "phase": "initHands", "prevPhase": null, "roundNumber": 0, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, 0, p0_chars, vec![], hands0.clone(), false, false, false),
                            base_test_player(1, 0, p1_alive_low, vec![], hands1.clone(), false, false, false),
                        ]
                    }, "e": [], "r": false
                },
                {
                    "s": {
                        "phase": "initActives", "prevPhase": "initHands", "roundNumber": 0, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, 0, p0_chars, vec![], hands0.clone(), false, false, false),
                            base_test_player(1, 0, p1_alive_low, vec![], hands1.clone(), false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "action", "prevPhase": "roll", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![8, 8, 8, 8], hands0, false, false, false),
                            base_test_player(1, -4, p1_alive_low, vec![], hands1, false, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "gameEnd", "prevPhase": "action", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![], vec![], false, false, false),
                            base_test_player(1, -4, p1_dead, vec![], vec![], false, false, false),
                        ]
                    }, "e": [], "r": false
                }
            ]
        })
        .to_string();

        // (a) Matching sidecar resolves winner=0, KO=true, closes out final action turn (so an
        // executed KO lethal is NOT flagged as missed_lethal), and emits both seats [0, 1] on
        // initHands/initActives when min_round=0.
        let p_a = dir.join("20261229-010000_room4242.json");
        let s_a = dir.join("20261229-010000_room4242.think.jsonl");
        fs::write(&p_a, &ko_replay).unwrap();
        fs::write(
            &s_a,
            "{\"type\":\"match_start\",\"room_id\":4242,\"my_who\":0}\n\
             {\"type\":\"match_end\",\"room_id\":4242,\"my_who\":0,\"winner\":0,\"outcome\":\"WIN\",\"end_reason\":\"normal\",\"my_alive_chars\":3,\"opp_alive_chars\":0}\n",
        )
        .unwrap();
        let rep_a = hydrate_replay_file(&REGISTRY_V2, &p_a, &ko_replay).unwrap();
        assert_eq!(rep_a.final_winner, Some(0));
        assert_eq!(rep_a.winner_source, WinnerSource::ThinkSidecar);
        assert_eq!(rep_a.ended_by_ko, Some(true));
        let action_turn = rep_a
            .turns
            .iter()
            .find(|t| matches!(t.game.state.waiting, WaitingV2::Action { .. }))
            .unwrap();
        let lethal = find_forced_lethal_line(&REGISTRY_V2, &action_turn.game, 0, 9, 1024, 15);
        assert!(lethal.is_some(), "fixture must be a forced KO lethal");
        assert_eq!(action_turn.closed_out_winner, Some(0));
        assert!(
            lethal
                .as_ref()
                .filter(|_| action_turn.closed_out_winner != Some(action_turn.actor))
                .is_none(),
            "executed KO lethal must NOT be marked missed_lethal"
        );
        let eval_stub = |g: &GameV2| {
            (
                [0.0f32; ACTION_SPACE_SIZE],
                0.5f32,
                g.legal_action_bits(&REGISTRY_V2),
            )
        };
        let ev_a = eval_replays_on_paths(
            std::slice::from_ref(&p_a),
            &eval_stub,
            "mock",
            0,
            "newest_first",
            None,
        );
        assert_eq!(ev_a["decisive_ko_games"], 1);
        assert_eq!(ev_a["resolved_via_think_sidecar"], 1);
        assert_eq!(ev_a["resolved_via_log_winner"], 0);
        assert_eq!(ev_a["unresolved_ko_no_sidecar"], 0);
        assert_eq!(ev_a["phase_counts"]["init_hands"], 2);
        assert_eq!(ev_a["phase_counts"]["init_actives"], 2);

        // (b) Standalone KO log without sidecar fails closed cleanly.
        let p_b = dir.join("20261229-020000_room5151.json");
        fs::write(&p_b, &ko_replay).unwrap();
        let ev_b = eval_replays_on_paths(
            std::slice::from_ref(&p_b),
            &eval_stub,
            "mock",
            1,
            "newest_first",
            None,
        );
        assert_eq!(ev_b["decisive_games"], 0);
        assert_eq!(ev_b["unresolved_ko_no_sidecar"], 1);
        assert!(
            ev_b["selection_bias_note"]
                .as_str()
                .unwrap()
                .contains("unresolved KO logs")
        );

        // (c) Mismatched room_id, multi-match_start, and UNKNOWN outcome are rejected.
        let p_c1 = dir.join("20261229-030000_room6001.json");
        fs::write(&p_c1, &ko_replay).unwrap();
        fs::write(
            dir.join("20261229-030000_room6001.think.jsonl"),
            "{\"type\":\"match_start\",\"room_id\":9999,\"my_who\":0}\n\
             {\"type\":\"match_end\",\"room_id\":9999,\"my_who\":0,\"winner\":0,\"outcome\":\"WIN\",\"end_reason\":\"normal\"}\n",
        )
        .unwrap();
        assert_eq!(
            hydrate_replay_file(&REGISTRY_V2, &p_c1, &ko_replay)
                .unwrap()
                .final_winner,
            None
        );

        let p_c2 = dir.join("20261229-030000_room6002.json");
        fs::write(&p_c2, &ko_replay).unwrap();
        fs::write(
            dir.join("20261229-030000_room6002.think.jsonl"),
            "{\"type\":\"match_start\",\"room_id\":6002,\"my_who\":0}\n\
             {\"type\":\"match_start\",\"room_id\":6002,\"my_who\":0}\n\
             {\"type\":\"match_end\",\"room_id\":6002,\"my_who\":0,\"winner\":0,\"outcome\":\"WIN\",\"end_reason\":\"normal\"}\n",
        )
        .unwrap();
        assert_eq!(
            hydrate_replay_file(&REGISTRY_V2, &p_c2, &ko_replay)
                .unwrap()
                .final_winner,
            None
        );

        let p_c3 = dir.join("20261229-030000_room6003.json");
        fs::write(&p_c3, &ko_replay).unwrap();
        fs::write(
            dir.join("20261229-030000_room6003.think.jsonl"),
            "{\"type\":\"match_start\",\"room_id\":6003,\"my_who\":0}\n\
             {\"type\":\"match_end\",\"room_id\":6003,\"my_who\":0,\"outcome\":\"DRAW/UNKNOWN\"}\n",
        )
        .unwrap();
        assert_eq!(
            hydrate_replay_file(&REGISTRY_V2, &p_c3, &ko_replay)
                .unwrap()
                .final_winner,
            None
        );

        let p_c4 = dir.join("20261229-030000_room6004.json");
        fs::write(&p_c4, &ko_replay).unwrap();
        fs::write(
            dir.join("20261229-030000_room6004.think.jsonl"),
            "{\"type\":\"match_start\",\"room_id\":6004,\"my_who\":0}\n\
             {\"type\":\"match_end\",\"room_id\":6004,\"my_who\":0,\"outcome\":\"DRAW\"}\n",
        )
        .unwrap();
        assert_eq!(
            hydrate_replay_file(&REGISTRY_V2, &p_c4, &ko_replay)
                .unwrap()
                .final_winner,
            Some(255)
        );

        // End-phase summon KO must NOT credit prior action turn in closed_out_winner.
        let end_ko = json!({
            "store": [],
            "log": [
                {
                    "s": {
                        "phase": "action", "prevPhase": "roll", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![1], vec![], false, false, false),
                            base_test_player(1, -4, p1_alive_low, vec![], vec![], true, false, false),
                        ]
                    }, "e": [], "r": true
                },
                {
                    "s": {
                        "phase": "end", "prevPhase": "action", "roundNumber": 3, "currentTurn": 0, "winner": null,
                        "players": [
                            base_test_player(0, -1, p0_chars, vec![], vec![], false, false, false),
                            base_test_player(1, -4, p1_dead, vec![], vec![], false, false, false),
                        ]
                    }, "e": [], "r": false
                }
            ]
        })
        .to_string();
        let end_rep = hydrate_serialized_log_with_hints(
            &REGISTRY_V2,
            &end_ko,
            HydrateHints {
                sidecar_winner: Some(0),
                sidecar_ended_by_ko: true,
            },
        )
        .unwrap();
        assert_eq!(end_rep.final_winner, Some(0));
        assert_eq!(end_rep.turns[0].closed_out_winner, None);

        let _ = fs::remove_dir_all(&dir);
    }
}
