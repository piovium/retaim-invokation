// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Official `piovium/genius-invokation` Bot API service runner (`retaim-ai bot-service`).
//
// Connects to `POST /api/bots/:id/poll` (long-poll), exposes preset decks and strength
// variants in the upstream room creation UI, accepts/rejects invitations, and plays
// concurrent matches over the shared `InferenceServer` using `bot-*` JWT credentials.
//
// Runs strictly alongside the legacy guest-room `retaim-ai koth` / `retaim-ai bot` modes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::{DeckPool, verify_deck_parts};
use retaim_core::share_code::{decode_share_code, encode_share_code};
use retaim_env::decks::try_resolve_deck_pool;
use retaim_proto::bot_api::{
    BotConfig, BotDeckRequest, BotPresetDeckConfig, BotVariantConfig, InvitationActionOutcome,
    OfficialBotApiClient, PollOutcome, validate_invitation_id,
};
use retaim_proto::bridge::choose_heuristic_response;
use retaim_proto::client::{DeckPayload, ServerBotClient};
use retaim_search::generated_cli;
use serde_json::{Value, json};

#[cfg(feature = "burn-infer")]
use crate::checkpoint::assert_fast_leaf_ckpt_compatible;
use crate::checkpoint::{PresetConfig, try_load_meta_net_cfg};
#[cfg(feature = "burn-infer")]
use crate::inference::try_load_checkpoint_on_device;
use crate::inference::{InferenceClient, InferenceServer};
#[cfg(feature = "burn-infer")]
use crate::init_optimal_device;
use crate::koth_core::{self, ExtractHints, KothDecision, SlotDeckConfig, SlotLockGuard};
use crate::{LiveMatchOutcome, LiveRoomConfig, run_live_client_match};
use retaim_search::search_nn::BeliefSearchConfig;

const DEFAULT_SERVER_URL: &str = "https://play.piovium.org";
const DEFAULT_PROFILE_ID: &str = "official/v7.3.0";
const DEFAULT_RUNS_DIR: &str = "runs";
const DEFAULT_MAX_ROOMS: usize = 4;
const DEFAULT_MAX_DUP_TRIOS: usize = 1;
const HANDOVER_LOCK_TIMEOUT: Duration = Duration::from_secs(20);
const HANDOVER_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(200);
const MAX_SEEN_INVITATIONS: usize = 4096;
const CONFIG_HISTORY_TTL: Duration = Duration::from_secs(90);
const MAX_CONFIG_HISTORY: usize = 256;
const MAX_TRANSIENT_INV_RETRIES: u8 = 3;
const PENDING_NO_PROGRESS_SLEEP: Duration = Duration::from_millis(500);
const BACKOFF_SECS: [u64; 5] = [1, 2, 4, 8, 15];

#[derive(Clone, Debug, PartialEq, Eq)]
struct VariantSpec {
    id: String,
    name: String,
    worlds: usize,
    sims: usize,
    max_actions: usize,
}

impl VariantSpec {
    fn to_wire(&self) -> BotVariantConfig {
        BotVariantConfig {
            id: self.id.clone(),
            name: self.name.clone(),
        }
    }

    fn apply_to_search(&self, mut base: BeliefSearchConfig) -> BeliefSearchConfig {
        base.num_worlds = self.worlds;
        base.sims_per_world = self.sims;
        base.max_considered_actions = self.max_actions;
        base
    }
}

fn default_variants() -> Vec<VariantSpec> {
    vec![
        VariantSpec {
            id: "fast".to_string(),
            name: "极速".to_string(),
            worlds: 8,
            sims: 16,
            max_actions: 12,
        },
        VariantSpec {
            id: "standard".to_string(),
            name: "标准".to_string(),
            worlds: 16,
            sims: 64,
            max_actions: 16,
        },
        VariantSpec {
            id: "master".to_string(),
            name: "大师".to_string(),
            worlds: 32,
            sims: 128,
            max_actions: 24,
        },
    ]
}

fn parse_variants_spec(raw: &str) -> Result<Vec<VariantSpec>, String> {
    let mut out = Vec::new();
    let mut seen_ids = HashSet::new();
    for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() != 5 {
            return Err(format!(
                "invalid variant `{entry}` (expected `id:name:worlds:sims:max_actions`)"
            ));
        }
        let id = parts[0].trim();
        let name = parts[1].trim();
        if id.is_empty() || name.is_empty() {
            return Err(format!("variant id/name cannot be empty in `{entry}`"));
        }
        if !seen_ids.insert(id.to_string()) {
            return Err(format!("duplicate variant id `{id}`"));
        }
        let worlds = parts[2]
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid worlds in `{entry}`: {e}"))?;
        let sims = parts[3]
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid sims in `{entry}`: {e}"))?;
        let max_actions = parts[4]
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("invalid max_actions in `{entry}`: {e}"))?;
        if worlds == 0 || max_actions == 0 {
            return Err(format!(
                "variant `{id}` must have worlds >= 1 and max_actions >= 1"
            ));
        }
        out.push(VariantSpec {
            id: id.to_string(),
            name: name.to_string(),
            worlds,
            sims,
            max_actions,
        });
    }
    if out.is_empty() {
        return Err("at least one variant is required".to_string());
    }
    Ok(out)
}

fn validate_share_code_deck(code: &str, label: &str) -> Result<(), String> {
    let code = code.trim();
    if code.len() != 68 {
        return Err(format!(
            "{label} share code must be 68 chars, got {}",
            code.len()
        ));
    }
    let (chars, cards) = decode_share_code(&REGISTRY_V2, code)
        .map_err(|e| format!("invalid {label} share code: {e}"))?;
    verify_deck_parts(&REGISTRY_V2, &chars, &cards)
        .map_err(|e| format!("illegal {label} deck: {e}"))?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KothSort {
    Streak,
    Slot,
}

impl KothSort {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "streak" => Ok(Self::Streak),
            "slot" => Ok(Self::Slot),
            other => Err(format!(
                "invalid --koth-sort `{other}` (expected `streak` or `slot`)"
            )),
        }
    }
}

/// Deterministic, restart-safe content-hash preset ID derived from `slot` and `share_code`.
///
/// Remains stable across streak-only `name` updates (avoiding spurious HTTP 400s when a
/// defender wins), yet changes immediately when the deck changes (preventing silent
/// bait-and-switch from stale `BotDialog` views, even across process restarts).
fn koth_preset_id(slot: usize, share_code: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in share_code.trim().as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    let folded = (h ^ (h >> 32)) as u32;
    format!("koth-{slot}@{folded:08x}")
}

/// Emoji-only KOTH preset label (never truncated by `chars()`, preserving `⚔\u{FE0F}`).
fn format_koth_preset_name(slot: usize, win_streak: u32, is_forge: bool) -> String {
    let badge = if is_forge { " ⚡" } else { "" };
    match win_streak {
        0 => format!("#{slot} ⚔\u{FE0F}{badge}"),
        1..=2 => format!("#{slot} 🔥{win_streak}{badge}"),
        3..=5 => format!("#{slot} 🏆{win_streak}{badge}"),
        6..=9 => format!("#{slot} 👑{win_streak}{badge}"),
        _ => format!("#{slot} 🔥👑{win_streak}{badge}"),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KothMatchBinding {
    slot: usize,
    played_share_code: String,
}

#[derive(Clone, Debug)]
struct ConfigSnapshot {
    config: BotConfig,
    /// Maps `koth-<slot>@<hash8>` preset IDs to the exact `(slot, share_code)` frozen at snapshot time.
    koth_bindings: HashMap<String, KothMatchBinding>,
}

struct DynamicBotState {
    /// Monotonic local version; incremented on every KOTH streak/deck or live-config mutation.
    config_version: u64,
    /// Authoritative latest configuration & KOTH preset bindings.
    current: ConfigSnapshot,
    /// `(server_config_hash, version)` last confirmed by the main poll loop.
    confirmed_hash: Option<(String, u64)>,
    /// Most recent server `config_hash` observed across any poll (retained across `publish_config`
    /// so hash-only wake kicks can break the server's 20s long-poll without ever uploading full config).
    last_server_hash: Option<String>,
    /// Recent server `config_hash` -> exact `ConfigSnapshot`, retained for at least `CONFIG_HISTORY_TTL`.
    config_history: Vec<(Instant, String, ConfigSnapshot)>,
}

impl DynamicBotState {
    fn new(config: BotConfig, koth_bindings: HashMap<String, KothMatchBinding>) -> Self {
        Self {
            config_version: 0,
            current: ConfigSnapshot {
                config,
                koth_bindings,
            },
            confirmed_hash: None,
            last_server_hash: None,
            config_history: Vec::new(),
        }
    }

    fn publish_config(
        &mut self,
        config: BotConfig,
        koth_bindings: HashMap<String, KothMatchBinding>,
    ) -> u64 {
        self.current = ConfigSnapshot {
            config,
            koth_bindings,
        };
        self.config_version = self.config_version.saturating_add(1);
        self.confirmed_hash = None;
        self.config_version
    }

    fn record_server_hash(
        &mut self,
        now: Instant,
        server_hash: String,
        sent_version: u64,
        sent_snapshot: ConfigSnapshot,
    ) {
        self.last_server_hash = Some(server_hash.clone());
        self.config_history.retain(|(ts, h, _)| {
            h != &server_hash && now.saturating_duration_since(*ts) <= CONFIG_HISTORY_TTL
        });
        self.config_history
            .push((now, server_hash.clone(), sent_snapshot));
        while self.config_history.len() > MAX_CONFIG_HISTORY {
            self.config_history.remove(0);
        }
        // Only mark `confirmed_hash` when no newer config committed while the poll was in flight.
        if sent_version == self.config_version {
            self.confirmed_hash = Some((server_hash, sent_version));
        }
    }

    fn snapshot_for_hash(&self, server_hash: &str) -> Option<ConfigSnapshot> {
        self.config_history
            .iter()
            .rev()
            .find(|(_, h, _)| h == server_hash)
            .map(|(_, _, snap)| snap.clone())
    }

    fn current_confirmed_hash(&self) -> Option<String> {
        self.confirmed_hash
            .as_ref()
            .filter(|(_, ver)| *ver == self.config_version)
            .map(|(h, _)| h.clone())
    }

    fn last_server_hash(&self) -> Option<String> {
        self.last_server_hash.clone()
    }

    fn clear_confirmed_hash(&mut self) {
        self.confirmed_hash = None;
    }

    fn poll_plan(&self) -> (u64, ConfigSnapshot, Option<String>) {
        let confirmed = self.current_confirmed_hash();
        (self.config_version, self.current.clone(), confirmed)
    }
}

/// Strictly hash-only poll wake that breaks the server's 20s long-poll (`previous?.finishPoll?.()`)
/// so pending KOTH / live-config updates push in `< 200ms`. NEVER sends full `BotConfig` (`hash = None`).
fn spawn_hash_only_poll_wake(
    api_client: &Arc<OfficialBotApiClient>,
    dynamic_state: &Arc<Mutex<DynamicBotState>>,
    active_matches: &Arc<AtomicUsize>,
    max_rooms: &Arc<AtomicUsize>,
    shutdown: &Arc<ShutdownSignal>,
) {
    if shutdown.is_stopping() {
        return;
    }
    let (cfg, hash_opt) = {
        let g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
        (g.current.config.clone(), g.last_server_hash())
    };
    let Some(hash) = hash_opt else {
        return;
    };
    let api = Arc::clone(api_client);
    let active = Arc::clone(active_matches);
    let max_r = Arc::clone(max_rooms);
    let sd = Arc::clone(shutdown);
    let _ = thread::Builder::new()
        .name("retaim-bot-wake".to_string())
        .spawn(move || {
            if sd.is_stopping() {
                return;
            }
            let assignable =
                !sd.is_stopping() && active.load(Ordering::SeqCst) < max_r.load(Ordering::SeqCst);
            api.kick_poll_state(assignable, Some(&hash), &cfg);
        });
}

#[derive(Debug, Clone)]
struct LiveVariantEntry {
    id: String,
    name: String,
    worlds: usize,
    sims: usize,
    max_actions: usize,
}

#[derive(Debug, Clone, Default)]
struct LiveBotOverrides {
    variants: Option<Vec<LiveVariantEntry>>,
    koth_sort: Option<String>,
    koth_variants: Option<Vec<String>>,
    accept_custom_deck: Option<bool>,
    max_rooms: Option<usize>,
    max_dup_trios: Option<usize>,
}

fn parse_live_bot_overrides(raw_json: &str) -> Result<LiveBotOverrides, String> {
    let root: Value =
        serde_json::from_str(raw_json).map_err(|e| format!("invalid live config JSON: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "live config JSON must be an object".to_string())?;
    let mut out = LiveBotOverrides::default();
    for (k, v) in obj {
        match k.as_str() {
            "variants" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "`variants` must be an array".to_string())?;
                let mut list = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let o = item
                        .as_object()
                        .ok_or_else(|| format!("`variants[{idx}]` must be an object"))?;
                    for vk in o.keys() {
                        if !matches!(
                            vk.as_str(),
                            "id" | "name" | "worlds" | "sims" | "max_actions"
                        ) {
                            return Err(format!("unknown field `variants[{idx}].{vk}`"));
                        }
                    }
                    let req_str = |field: &str| -> Result<String, String> {
                        o.get(field)
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .ok_or_else(|| format!("`variants[{idx}].{field}` must be a string"))
                    };
                    let req_usize = |field: &str| -> Result<usize, String> {
                        let n = o.get(field).and_then(Value::as_u64).ok_or_else(|| {
                            format!("`variants[{idx}].{field}` must be a non-negative integer")
                        })?;
                        usize::try_from(n)
                            .map_err(|_| format!("`variants[{idx}].{field}` overflows usize"))
                    };
                    list.push(LiveVariantEntry {
                        id: req_str("id")?,
                        name: req_str("name")?,
                        worlds: req_usize("worlds")?,
                        sims: req_usize("sims")?,
                        max_actions: req_usize("max_actions")?,
                    });
                }
                out.variants = Some(list);
            }
            "koth_sort" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "`koth_sort` must be a string".to_string())?;
                out.koth_sort = Some(s.to_string());
            }
            "koth_variants" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "`koth_variants` must be an array".to_string())?;
                let mut list = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let s = item
                        .as_str()
                        .ok_or_else(|| format!("`koth_variants[{idx}]` must be a string"))?;
                    list.push(s.to_string());
                }
                out.koth_variants = Some(list);
            }
            "accept_custom_deck" => {
                out.accept_custom_deck = Some(
                    v.as_bool()
                        .ok_or_else(|| "`accept_custom_deck` must be a bool".to_string())?,
                );
            }
            "max_rooms" => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| "`max_rooms` must be a non-negative integer".to_string())?;
                out.max_rooms = Some(
                    usize::try_from(n).map_err(|_| "`max_rooms` overflows usize".to_string())?,
                );
            }
            "max_dup_trios" => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| "`max_dup_trios` must be a non-negative integer".to_string())?;
                out.max_dup_trios = Some(
                    usize::try_from(n)
                        .map_err(|_| "`max_dup_trios` overflows usize".to_string())?,
                );
            }
            other => return Err(format!("unknown live config field `{other}`")),
        }
    }
    Ok(out)
}

fn validate_live_variants(entries: &[LiveVariantEntry]) -> Result<Vec<VariantSpec>, String> {
    if entries.is_empty() {
        return Err("`variants` cannot be empty".to_string());
    }
    let mut out = Vec::with_capacity(entries.len());
    let mut seen_ids = HashSet::new();
    for entry in entries {
        let id = entry.id.trim();
        let name = entry.name.trim();
        if id.is_empty() || name.is_empty() {
            return Err("variant `id` and `name` cannot be empty".to_string());
        }
        if !seen_ids.insert(id.to_string()) {
            return Err(format!("duplicate variant id `{id}`"));
        }
        if entry.worlds == 0 || entry.max_actions == 0 {
            return Err(format!(
                "variant `{id}` must have worlds >= 1 and max_actions >= 1"
            ));
        }
        out.push(VariantSpec {
            id: id.to_string(),
            name: name.to_string(),
            worlds: entry.worlds,
            sims: entry.sims,
            max_actions: entry.max_actions,
        });
    }
    Ok(out)
}

/// Fail-closed atomic live config applicator (`--live-config-file`).
/// Validates every field BEFORE mutating any shared state. Returns `Ok(true)` iff `BotConfig`
/// changed and should be pushed to the server immediately.
fn apply_live_config_json(
    raw_json: &str,
    variants_state: &Mutex<Vec<VariantSpec>>,
    max_rooms_state: &AtomicUsize,
    active_matches: &AtomicUsize,
    koth_mgr: Option<&KothManager>,
    dynamic_state: &Mutex<DynamicBotState>,
) -> Result<bool, String> {
    let parsed = parse_live_bot_overrides(raw_json)?;

    let next_variants = match parsed.variants {
        Some(ref list) => Some(validate_live_variants(list)?),
        None => None,
    };
    let next_sort = match parsed.koth_sort {
        Some(ref s) => Some(KothSort::parse(s)?),
        None => None,
    };
    if let Some(mr) = parsed.max_rooms
        && mr == 0
    {
        return Err("`max_rooms` must be >= 1".to_string());
    }

    let current_variants = variants_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let effective_variants = next_variants.as_ref().unwrap_or(&current_variants);

    let next_koth_variants: Option<HashSet<String>> = match parsed.koth_variants {
        Some(ref list) => {
            if list.is_empty() {
                return Err("`koth_variants` cannot be empty".to_string());
            }
            let valid_ids: HashSet<&str> =
                effective_variants.iter().map(|v| v.id.as_str()).collect();
            let mut set = HashSet::with_capacity(list.len());
            for item in list {
                let id = item.trim();
                if !valid_ids.contains(id) {
                    return Err(format!(
                        "`koth_variants` entry `{id}` is not present in effective `variants`"
                    ));
                }
                set.insert(id.to_string());
            }
            Some(set)
        }
        None => None,
    };

    if let Some(mgr) = koth_mgr {
        let mut inner = mgr.inner.lock().unwrap_or_else(|e| e.into_inner());
        let valid_ids: HashSet<&str> = effective_variants.iter().map(|v| v.id.as_str()).collect();
        if next_koth_variants.is_none()
            && next_variants.is_some()
            && inner
                .eligible_variants
                .iter()
                .any(|id| !valid_ids.contains(id.as_str()))
        {
            return Err(
                "new `variants` drops an active `koth_variants` entry; specify `koth_variants` alongside `variants`"
                    .to_string(),
            );
        }

        let prev_cfg_wire = mgr.build_config_locked(&inner).0;
        let next_accept = parsed
            .accept_custom_deck
            .unwrap_or(inner.accept_custom_deck);
        let next_wire_variants: Vec<BotVariantConfig> = effective_variants
            .iter()
            .map(VariantSpec::to_wire)
            .collect();
        let mut candidate_cfg = prev_cfg_wire.clone();
        candidate_cfg.variants = next_wire_variants.clone();
        candidate_cfg.accept_custom_deck = next_accept;
        validate_bot_config(&candidate_cfg)?;

        if let Some(ref nv) = next_variants {
            inner.variants = next_wire_variants;
            *variants_state.lock().unwrap_or_else(|e| e.into_inner()) = nv.clone();
        }
        if let Some(ns) = next_sort {
            inner.sort = ns;
        }
        if let Some(nkv) = next_koth_variants {
            inner.eligible_variants = nkv;
        }
        if let Some(mdt) = parsed.max_dup_trios {
            inner.max_dup_trios = mdt;
        }
        inner.accept_custom_deck = next_accept;
        let mut capacity_flipped = false;
        if let Some(mr) = parsed.max_rooms {
            let active = active_matches.load(Ordering::SeqCst);
            let old_mr = max_rooms_state.swap(mr, Ordering::SeqCst);
            capacity_flipped = (old_mr > active) != (mr > active);
        }

        let (next_bot_cfg, next_bindings) = mgr.build_config_locked(&inner);
        let changed = next_bot_cfg != prev_cfg_wire;
        if changed {
            let mut dyn_g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
            let new_ver = dyn_g.publish_config(next_bot_cfg, next_bindings);
            println!(
                "[RetaimAI bot-service] Live config hot-reloaded (config_ver={new_ver}, max_rooms={})",
                max_rooms_state.load(Ordering::SeqCst)
            );
        } else {
            println!(
                "[RetaimAI bot-service] Live config policy updated (max_rooms={})",
                max_rooms_state.load(Ordering::SeqCst)
            );
        }
        Ok(changed || capacity_flipped)
    } else {
        let mut dyn_g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cfg = dyn_g.current.config.clone();
        let mut next_cfg = prev_cfg.clone();
        if next_variants.is_some() {
            next_cfg.variants = effective_variants
                .iter()
                .map(VariantSpec::to_wire)
                .collect();
        }
        if let Some(ac) = parsed.accept_custom_deck {
            next_cfg.accept_custom_deck = ac;
        }
        validate_bot_config(&next_cfg)?;

        if let Some(ref nv) = next_variants {
            *variants_state.lock().unwrap_or_else(|e| e.into_inner()) = nv.clone();
        }
        let mut capacity_flipped = false;
        if let Some(mr) = parsed.max_rooms {
            let active = active_matches.load(Ordering::SeqCst);
            let old_mr = max_rooms_state.swap(mr, Ordering::SeqCst);
            capacity_flipped = (old_mr > active) != (mr > active);
        }
        let changed = next_cfg != prev_cfg;
        if changed {
            let bindings = dyn_g.current.koth_bindings.clone();
            let new_ver = dyn_g.publish_config(next_cfg, bindings);
            println!(
                "[RetaimAI bot-service] Live config hot-reloaded (config_ver={new_ver}, max_rooms={})",
                max_rooms_state.load(Ordering::SeqCst)
            );
        }
        Ok(changed || capacity_flipped)
    }
}

struct KothSlotState {
    slot: usize,
    deck_cfg: SlotDeckConfig,
    chars: [u32; 3],
    last_mtime: Option<SystemTime>,
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

fn lock_koth_state(koth_dir: &Path) -> Result<File, String> {
    let lock_path = koth_dir.join("koth_state.lock");
    let f = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
    f.lock()
        .map_err(|e| format!("failed to lock {}: {e}", lock_path.display()))?;
    Ok(f)
}

fn acquire_poll_lock_with_wait(
    runs_dir: &Path,
    shutdown: &ShutdownSignal,
    max_wait: Duration,
) -> Result<Option<File>, String> {
    fs::create_dir_all(runs_dir)
        .map_err(|e| format!("failed to create {}: {e}", runs_dir.display()))?;
    let lock_path = runs_dir.join("bot_service_poll.lock");
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
    let deadline = Instant::now() + max_wait;
    let mut waited = false;
    loop {
        match file.try_lock() {
            Ok(()) => {
                if waited {
                    println!(
                        "[RetaimAI bot-service] Acquired poll handover lock ({})",
                        lock_path.display()
                    );
                }
                return Ok(Some(file));
            }
            Err(fs::TryLockError::WouldBlock) => {
                if shutdown.is_stopping() {
                    return Ok(None);
                }
                if Instant::now() >= deadline {
                    return Err(format!(
                        "timed out waiting for poll lock {} after {}s",
                        lock_path.display(),
                        max_wait.as_secs()
                    ));
                }
                if !waited {
                    waited = true;
                    println!(
                        "[RetaimAI bot-service] Waiting for outgoing instance to release poll lock..."
                    );
                    let _ = std::io::stdout().flush();
                }
                shutdown.sleep_interruptible(HANDOVER_LOCK_POLL_INTERVAL);
            }
            Err(fs::TryLockError::Error(e)) => {
                return Err(format!("failed to lock {}: {e}", lock_path.display()));
            }
        }
    }
}

struct KothInitConfig {
    koth_dir: PathBuf,
    slots: Vec<usize>,
    eligible_variants: HashSet<String>,
    sort: KothSort,
    seed_deck: Option<String>,
    forge_decks: Option<PathBuf>,
    max_dup_trios: usize,
    refresh_stale_forge: bool,
    names_json: Option<PathBuf>,
    share_id_json: Option<PathBuf>,
    profile_ids: Vec<String>,
    variants: Vec<BotVariantConfig>,
    static_presets: Vec<BotPresetDeckConfig>,
    accept_custom_deck: bool,
}

struct KothInner {
    slots: HashMap<usize, KothSlotState>,
    eligible_variants: HashSet<String>,
    sort: KothSort,
    max_dup_trios: usize,
    variants: Vec<BotVariantConfig>,
    accept_custom_deck: bool,
}

struct KothManager {
    koth_dir: PathBuf,
    slots_order: Vec<usize>,
    forge_decks: Option<PathBuf>,
    names_map: HashMap<String, String>,
    share_id_map: Option<HashMap<u32, u16>>,
    profile_ids: Vec<String>,
    static_presets: Vec<BotPresetDeckConfig>,
    inner: Mutex<KothInner>,
    stolen_lock: Mutex<()>,
    forge_lock: Mutex<()>,
    /// Held while this instance owns the `/poll` lease; released immediately on SIGTERM drain
    /// so an incoming Blue-Green instance can take over traffic with zero downtime.
    slot_locks: Mutex<Vec<SlotLockGuard>>,
}

struct KothSettleContext<'a> {
    binding: &'a KothMatchBinding,
    variant_id: &'a str,
    player_id: &'a str,
    bot_id: u64,
    outcome: &'a LiveMatchOutcome,
    checkpoint: Option<&'a str>,
    arch: Option<&'a str>,
    tag: &'a str,
}

impl KothManager {
    fn init(
        cfg: KothInitConfig,
        shutdown: Option<&ShutdownSignal>,
    ) -> Result<(Self, BotConfig, HashMap<String, KothMatchBinding>), String> {
        fs::create_dir_all(&cfg.koth_dir).map_err(|e| {
            format!(
                "failed to create --koth-dir {}: {e}",
                cfg.koth_dir.display()
            )
        })?;

        let names_path = cfg
            .names_json
            .as_deref()
            .unwrap_or_else(|| Path::new(koth_core::DEFAULT_CHS_NAMES_REL));
        let names_map = koth_core::load_names_map(names_path);

        let share_id_path = cfg
            .share_id_json
            .as_deref()
            .unwrap_or_else(|| Path::new(koth_core::DEFAULT_SHARE_ID_REL));
        let share_id_map = match koth_core::load_share_id_map(share_id_path) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!(
                    "[RetaimAI bot-service] WARN: failed to load {} ({e}); using compiled share_id table",
                    share_id_path.display()
                );
                None
            }
        };

        let forge_lock = Mutex::new(());
        let mut slot_locks = Vec::with_capacity(cfg.slots.len());
        let mut slots_map = HashMap::with_capacity(cfg.slots.len());

        // Acquire per-slot flocks (waiting briefly for any draining Blue-Green predecessor).
        for &slot in &cfg.slots {
            let deadline = Instant::now() + HANDOVER_LOCK_TIMEOUT;
            let mut waited = false;
            let guard = loop {
                match koth_core::try_acquire_slot_lock(&cfg.koth_dir, slot)? {
                    Some(g) => {
                        if waited {
                            println!(
                                "[RetaimAI bot-service] Acquired KOTH slot #{slot} handover lock"
                            );
                        }
                        break g;
                    }
                    None => {
                        if shutdown.is_some_and(ShutdownSignal::is_stopping) {
                            return Err("shutdown signaled while waiting for slot lock".to_string());
                        }
                        if Instant::now() >= deadline {
                            return Err(format!(
                                "slot {slot} in {} is already locked by another process after {}s (stop legacy `retaim-ai koth` or wait for drain)",
                                cfg.koth_dir.display(),
                                HANDOVER_LOCK_TIMEOUT.as_secs()
                            ));
                        }
                        if !waited {
                            waited = true;
                            println!(
                                "[RetaimAI bot-service] Waiting for KOTH slot #{slot} lock handover..."
                            );
                            let _ = std::io::stdout().flush();
                        }
                        if let Some(sd) = shutdown {
                            sd.sleep_interruptible(HANDOVER_LOCK_POLL_INTERVAL);
                        } else {
                            thread::sleep(HANDOVER_LOCK_POLL_INTERVAL);
                        }
                    }
                }
            };
            slot_locks.push(guard);
        }

        let default_pool = DeckPool::builtin_v73();
        for (idx, &slot) in cfg.slots.iter().enumerate() {
            let slot_deck_path = cfg.koth_dir.join(format!("slot{slot}_deck.json"));
            let fallback_seed = match cfg.seed_deck.as_deref() {
                Some(code) => {
                    let trimmed = code.trim();
                    validate_share_code_deck(trimmed, "--koth-seed-deck")?;
                    Some(trimmed.to_string())
                }
                None => default_pool
                    .decks
                    .get(idx % default_pool.decks.len())
                    .and_then(|d| encode_share_code(&d.characters, &d.cards).ok()),
            };

            let loaded_cfg = if slot_deck_path.exists() {
                koth_core::read_slot_deck(&slot_deck_path)?
            } else {
                let seed_code = fallback_seed.as_deref().ok_or_else(|| {
                    format!(
                        "missing {} and no valid seed deck available for slot {slot}",
                        slot_deck_path.display()
                    )
                })?;
                validate_share_code_deck(seed_code, &format!("seed deck for slot {slot}"))?;
                let seed_cfg = SlotDeckConfig {
                    share_code: seed_code.to_string(),
                    label: Some("种子卡组".to_string()),
                    win_streak: 0,
                    deck_source: "seed".to_string(),
                    deck_age_matches: 0,
                    parent_room_id: None,
                    source_room: None,
                    source_opp: None,
                    updated_at: Some(koth_core::iso_timestamp_now()),
                };
                koth_core::write_slot_deck_atomic(&slot_deck_path, &seed_cfg)?;
                seed_cfg
            };

            let (deck_cfg, chars, _cards, note) = koth_core::maybe_refresh_or_repair_slot_deck(
                &cfg.koth_dir,
                &cfg.slots,
                slot,
                &slot_deck_path,
                loaded_cfg,
                cfg.forge_decks.as_deref(),
                fallback_seed.as_deref(),
                Some("种子卡组"),
                cfg.refresh_stale_forge,
                &names_map,
                &forge_lock,
            )?;
            if let Some(msg) = note {
                println!("[RetaimAI bot-service] KOTH slot {slot}: {msg}");
            }
            validate_share_code_deck(&deck_cfg.share_code, &format!("KOTH slot {slot}"))?;
            let last_mtime = file_mtime(&slot_deck_path);
            slots_map.insert(
                slot,
                KothSlotState {
                    slot,
                    deck_cfg,
                    chars,
                    last_mtime,
                },
            );
        }

        let mgr = Self {
            koth_dir: cfg.koth_dir,
            slots_order: cfg.slots,
            forge_decks: cfg.forge_decks,
            names_map,
            share_id_map,
            profile_ids: cfg.profile_ids,
            static_presets: cfg.static_presets,
            inner: Mutex::new(KothInner {
                slots: slots_map,
                eligible_variants: cfg.eligible_variants,
                sort: cfg.sort,
                max_dup_trios: cfg.max_dup_trios,
                variants: cfg.variants,
                accept_custom_deck: cfg.accept_custom_deck,
            }),
            stolen_lock: Mutex::new(()),
            forge_lock,
            slot_locks: Mutex::new(slot_locks),
        };
        let (bot_cfg, bindings) = {
            let guard = mgr.inner.lock().unwrap_or_else(|e| e.into_inner());
            mgr.build_config_locked(&guard)
        };
        Ok((mgr, bot_cfg, bindings))
    }

    fn release_slot_locks(&self) {
        let mut locks = self.slot_locks.lock().unwrap_or_else(|e| e.into_inner());
        locks.clear();
    }

    /// Hot-syncs any `slot<N>_deck.json` modified on disk by a draining Blue-Green predecessor.
    /// Fast path is one `stat()` per slot (~0.05ms total); acquires `koth_state.lock` only on mtime change.
    /// Returns `true` iff `BotConfig` changed and should wake the blocked long-poll.
    fn sync_from_disk_if_changed(&self, dynamic_state: &Mutex<DynamicBotState>) -> bool {
        let dirty_slots: Vec<usize> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            self.slots_order
                .iter()
                .copied()
                .filter(|&slot| {
                    let path = self.koth_dir.join(format!("slot{slot}_deck.json"));
                    let disk_mtime = file_mtime(&path);
                    disk_mtime.is_some()
                        && inner.slots.get(&slot).and_then(|s| s.last_mtime) != disk_mtime
                })
                .collect()
        };
        if dirty_slots.is_empty() {
            return false;
        }

        let _state_flock = match lock_koth_state(&self.koth_dir) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("[RetaimAI bot-service] KOTH disk sync lock warning: {e}");
                return false;
            }
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        for slot in dirty_slots {
            let path = self.koth_dir.join(format!("slot{slot}_deck.json"));
            let disk_mtime = file_mtime(&path);
            let Ok(disk_cfg) = koth_core::read_slot_deck(&path) else {
                continue;
            };
            if validate_share_code_deck(&disk_cfg.share_code, &format!("disk sync slot {slot}"))
                .is_err()
            {
                continue;
            }
            let Ok((chars, _)) = decode_share_code(&REGISTRY_V2, &disk_cfg.share_code) else {
                continue;
            };
            if let Some(st) = inner.slots.get_mut(&slot) {
                if st.deck_cfg != disk_cfg {
                    st.deck_cfg = disk_cfg;
                    st.chars = chars;
                    changed = true;
                }
                st.last_mtime = disk_mtime;
            }
        }
        if changed {
            let (next_bot_cfg, next_bindings) = self.build_config_locked(&inner);
            let mut dyn_g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
            let new_ver = dyn_g.publish_config(next_bot_cfg, next_bindings);
            println!(
                "[RetaimAI bot-service] KOTH synced updated slot state from disk (config_ver={new_ver})"
            );
        }
        changed
    }

    fn build_config_locked(
        &self,
        inner: &KothInner,
    ) -> (BotConfig, HashMap<String, KothMatchBinding>) {
        let mut entries: Vec<&KothSlotState> = self
            .slots_order
            .iter()
            .filter_map(|s| inner.slots.get(s))
            .collect();
        match inner.sort {
            KothSort::Streak => {
                entries.sort_by(|a, b| {
                    b.deck_cfg
                        .win_streak
                        .cmp(&a.deck_cfg.win_streak)
                        .then_with(|| a.slot.cmp(&b.slot))
                });
            }
            KothSort::Slot => {
                entries.sort_by_key(|a| a.slot);
            }
        }

        let mut presets = Vec::with_capacity(entries.len() + self.static_presets.len());
        let mut bindings = HashMap::with_capacity(entries.len());
        for st in entries {
            let code = st.deck_cfg.share_code.trim().to_string();
            let id = koth_preset_id(st.slot, &code);
            let name = format_koth_preset_name(
                st.slot,
                st.deck_cfg.win_streak,
                st.deck_cfg.deck_source == "forge",
            );
            bindings.insert(
                id.clone(),
                KothMatchBinding {
                    slot: st.slot,
                    played_share_code: code.clone(),
                },
            );
            presets.push(BotPresetDeckConfig {
                id,
                name: Some(name),
                code,
            });
        }
        presets.extend(self.static_presets.iter().cloned());

        let cfg = BotConfig {
            profile_ids: self.profile_ids.clone(),
            variants: inner.variants.clone(),
            preset_decks: presets,
            accept_custom_deck: inner.accept_custom_deck,
        };
        (cfg, bindings)
    }

    fn is_variant_eligible(&self, variant_id: &str) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .eligible_variants
            .contains(variant_id)
    }

    fn deck_source_for_slot(&self, slot: usize) -> String {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .slots
            .get(&slot)
            .map(|s| {
                if s.deck_cfg.deck_source.is_empty() {
                    "seed".to_string()
                } else {
                    s.deck_cfg.deck_source.clone()
                }
            })
            .unwrap_or_else(|| "seed".to_string())
    }

    /// Settles a completed KOTH match and returns `true` iff the authoritative `BotConfig` changed.
    fn settle_match(
        &self,
        ctx: &KothSettleContext<'_>,
        dynamic_state: &Mutex<DynamicBotState>,
    ) -> bool {
        if !self.is_variant_eligible(ctx.variant_id) {
            return false;
        }
        let Some(room_id) = ctx.outcome.room_id else {
            return false;
        };
        let Some(gamelog_json) = ctx.outcome.game_log_json.as_deref() else {
            eprintln!(
                "[RetaimAI bot-service] KOTH slot #{} room #{room_id}: missing gameLog JSON; skipping settlement",
                ctx.binding.slot
            );
            return false;
        };

        let outcome_hint = match ctx.outcome.outcome {
            crate::MatchOutcome::Win => Some("WIN"),
            crate::MatchOutcome::Loss => Some("LOSS"),
            crate::MatchOutcome::Draw => Some("DRAW"),
            crate::MatchOutcome::Unknown => None,
        };
        let hints = ExtractHints {
            my_who: ctx.outcome.my_who,
            player_id: Some(ctx.player_id),
            bot_id: Some(ctx.bot_id),
            outcome: outcome_hint,
            final_round: ctx.outcome.final_round.map(|r| r as i64),
            rpc_count: Some(ctx.outcome.rpc_count),
            opp_alive_chars: ctx.outcome.opp_alive_chars,
            bot_prefix: None,
            share_id_map: self.share_id_map.as_ref(),
            names_map: Some(&self.names_map),
        };
        let extracted = match koth_core::extract_opponent_deck_from_gamelog_json(
            gamelog_json,
            &hints,
        ) {
            Ok(e) => e,
            Err(e) => {
                eprintln!(
                    "[RetaimAI bot-service] KOTH slot #{} room #{room_id}: deck extraction failed: {e}",
                    ctx.binding.slot
                );
                return false;
            }
        };

        // Pre-validate candidate challenger deck outside locks to never poison BotConfig (HTTP 400).
        let extracted_valid_err =
            validate_share_code_deck(&extracted.share_code, "extracted opponent deck").err();
        let now_iso = koth_core::iso_timestamp_now();
        let slot = ctx.binding.slot;
        let slot_deck_path = self.koth_dir.join(format!("slot{slot}_deck.json"));
        let stolen_path = self.koth_dir.join("stolen_decks.jsonl");
        let game_log_name = ctx
            .outcome
            .game_log_path
            .as_deref()
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let ckpt_basename = ctx
            .checkpoint
            .and_then(|p| Path::new(p).file_name())
            .map(|n| n.to_string_lossy().into_owned());
        let checkpoint_upd = ctx
            .checkpoint
            .and_then(|p| koth_core::parse_upd_from_filename(Path::new(p)));

        // Lock order: `koth_state.lock` (cross-process) -> `self.inner` -> `dynamic_state`.
        let _state_flock = match lock_koth_state(&self.koth_dir) {
            Ok(f) => f,
            Err(e) => {
                eprintln!(
                    "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: failed to acquire state lock: {e}"
                );
                return false;
            }
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let max_dup_trios = inner.max_dup_trios;
        let Some(st) = inner.slots.get(&slot) else {
            return false;
        };
        // Re-read authoritative on-disk state so draining Blue-Green matches see updates from the active instance.
        let (prev_cfg, prev_chars) = match koth_core::read_slot_deck(&slot_deck_path) {
            Ok(disk_cfg) => {
                let chars = decode_share_code(&REGISTRY_V2, &disk_cfg.share_code)
                    .map(|(c, _)| c)
                    .unwrap_or(st.chars);
                (disk_cfg, chars)
            }
            Err(_) => (st.deck_cfg.clone(), st.chars),
        };
        let base_label = prev_cfg.label.clone().unwrap_or_else(|| "擂主".to_string());
        let decision_source = if prev_cfg.deck_source.is_empty() {
            "seed".to_string()
        } else {
            prev_cfg.deck_source.clone()
        };

        // Concurrent-generation check: only settle if slot still holds the defender we faced.
        if prev_cfg.share_code.trim() != ctx.binding.played_share_code.trim() {
            drop(inner);
            let rec = json!({
                "ts": now_iso,
                "slot": slot,
                "room_id": room_id,
                "parent_room_id": prev_cfg.parent_room_id,
                "deck_source": decision_source,
                "deck_age_matches": prev_cfg.deck_age_matches,
                "opp_name": extracted.opp_name,
                "label": extracted.label,
                "characters": extracted.characters,
                "share_code": extracted.share_code,
                "checkpoint": ckpt_basename,
                "arch": ctx.arch,
                "tag": ctx.tag,
                "checkpoint_upd": checkpoint_upd,
                "game_log": game_log_name,
                "outcome": extracted.outcome,
                "final_round": extracted.final_round,
                "rpc_count": extracted.rpc_count,
                "is_instant_forfeit": extracted.is_instant_forfeit,
                "swapped": false,
                "forge_substituted": false,
                "persisted_share_code": prev_cfg.share_code,
                "persisted_label": base_label,
                "decision": "stale_gen_ignored",
                "stale_generation": true,
                "variant_id": ctx.variant_id,
                "win_streak": prev_cfg.win_streak,
            });
            if let Err(e) =
                koth_core::append_stolen_jsonl_locked(&stolen_path, &self.stolen_lock, &rec)
            {
                eprintln!("[RetaimAI bot-service] {e}");
            }
            println!(
                "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: stale generation ignored (outcome={}, opp={})",
                extracted.outcome, extracted.opp_name
            );
            return false;
        }

        // Official Bot API allows custom decks directly, so instant concedes never swap defenders.
        let tr = koth_core::decide_koth_transition(
            &prev_cfg,
            &base_label,
            &extracted,
            room_id,
            true,
            &now_iso,
        );

        let mut persist_ok = true;
        let mut forge_sub: Option<koth_core::ForgeSubOutcome> = None;
        let mut aborted_invalid_swap = false;

        if let Some(next_cfg) = tr.persist {
            if tr.swapped {
                if let Some(ref err) = extracted_valid_err {
                    persist_ok = false;
                    aborted_invalid_swap = true;
                    eprintln!(
                        "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: aborting swap due to invalid challenger deck: {err}"
                    );
                } else {
                    match koth_core::persist_swap_with_forge_dedup(
                        &self.koth_dir,
                        &self.slots_order,
                        slot,
                        &slot_deck_path,
                        Some(koth_core::canonical_trio(&prev_chars)),
                        next_cfg,
                        room_id,
                        self.forge_decks.as_deref(),
                        max_dup_trios,
                        false,
                        &self.names_map,
                        &self.forge_lock,
                    ) {
                        Ok(out) => {
                            if let Some(ref w) = out.pool_warning {
                                eprintln!("[RetaimAI bot-service] KOTH forge dedup warning: {w}");
                            }
                            if let Err(ve) = validate_share_code_deck(
                                &out.persisted.share_code,
                                "persisted KOTH deck",
                            ) {
                                eprintln!(
                                    "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: persisted deck failed validation ({ve}); keeping prior in-memory deck"
                                );
                                persist_ok = false;
                            } else {
                                forge_sub = Some(out);
                            }
                        }
                        Err(e) => {
                            persist_ok = false;
                            eprintln!(
                                "[RetaimAI bot-service] KOTH failed to persist {}: {e}",
                                slot_deck_path.display()
                            );
                        }
                    }
                }
            } else {
                match koth_core::write_slot_deck_atomic(&slot_deck_path, &next_cfg) {
                    Ok(()) => {
                        forge_sub = Some(koth_core::ForgeSubOutcome {
                            persisted: next_cfg,
                            substituted: false,
                            dup_count: 0,
                            picked_name: None,
                            pool_warning: None,
                        });
                    }
                    Err(e) => {
                        persist_ok = false;
                        eprintln!(
                            "[RetaimAI bot-service] KOTH failed to persist {}: {e}",
                            slot_deck_path.display()
                        );
                    }
                }
            }
        }

        let forge_substituted = forge_sub.as_ref().is_some_and(|s| s.substituted);
        let recorded_swapped = tr.swapped && persist_ok;
        let recorded_streak = if tr.swapped && !persist_ok {
            prev_cfg.win_streak
        } else if persist_ok {
            tr.resulting_streak
        } else {
            prev_cfg.win_streak
        };
        let effective_next_code = forge_sub
            .as_ref()
            .map(|s| s.persisted.share_code.clone())
            .unwrap_or_else(|| prev_cfg.share_code.clone());
        let effective_next_label = forge_sub
            .as_ref()
            .and_then(|s| s.persisted.label.clone())
            .unwrap_or_else(|| base_label.clone());

        let mut config_updated = false;
        let new_mtime = file_mtime(&slot_deck_path);
        if let Some(sub) = forge_sub
            && persist_ok
            && let Ok((new_chars, _)) = decode_share_code(&REGISTRY_V2, &sub.persisted.share_code)
            && let Some(slot_mut) = inner.slots.get_mut(&slot)
        {
            slot_mut.deck_cfg = sub.persisted;
            slot_mut.chars = new_chars;
            slot_mut.last_mtime = new_mtime;
            config_updated = true;
        }

        if config_updated {
            let (next_bot_cfg, next_bindings) = self.build_config_locked(&inner);
            let mut dyn_g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
            let new_ver = dyn_g.publish_config(next_bot_cfg, next_bindings);
            drop(dyn_g);
            let next_label_display = format_koth_preset_name(
                slot,
                recorded_streak,
                inner
                    .slots
                    .get(&slot)
                    .is_some_and(|s| s.deck_cfg.deck_source == "forge"),
            );
            println!(
                "[RetaimAI bot-service] KOTH updated slot #{slot} -> {next_label_display} (decision={}, swapped={recorded_swapped}, forge_sub={forge_substituted}, config_ver={new_ver}, room=#{room_id})",
                tr.decision.as_str()
            );
        } else if aborted_invalid_swap {
            println!(
                "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: kept defender (invalid challenger deck)"
            );
        } else if matches!(
            tr.decision,
            KothDecision::KeepForfeit | KothDecision::KeepUnknown
        ) {
            println!(
                "[RetaimAI bot-service] KOTH slot #{slot} room #{room_id}: {} (streak={})",
                tr.decision.as_str(),
                prev_cfg.win_streak
            );
        }
        drop(inner);

        let rec = json!({
            "ts": now_iso,
            "slot": slot,
            "room_id": room_id,
            "parent_room_id": prev_cfg.parent_room_id,
            "deck_source": decision_source,
            "deck_age_matches": prev_cfg.deck_age_matches,
            "opp_name": extracted.opp_name,
            "label": extracted.label,
            "characters": extracted.characters,
            "share_code": extracted.share_code,
            "checkpoint": ckpt_basename,
            "arch": ctx.arch,
            "tag": ctx.tag,
            "checkpoint_upd": checkpoint_upd,
            "game_log": game_log_name,
            "outcome": extracted.outcome,
            "final_round": extracted.final_round,
            "rpc_count": extracted.rpc_count,
            "is_instant_forfeit": extracted.is_instant_forfeit,
            "swapped": recorded_swapped,
            "forge_substituted": forge_substituted,
            "persisted_share_code": effective_next_code,
            "persisted_label": effective_next_label,
            "decision": tr.decision.as_str(),
            "variant_id": ctx.variant_id,
            "win_streak": recorded_streak,
        });
        if let Err(e) = koth_core::append_stolen_jsonl_locked(&stolen_path, &self.stolen_lock, &rec)
        {
            eprintln!("[RetaimAI bot-service] {e}");
        }
        config_updated
    }
}

fn build_preset_decks(
    decks_arg: Option<&str>,
    explicit_codes: &[String],
    include_default_pool: bool,
) -> Result<Vec<BotPresetDeckConfig>, String> {
    let mut presets = Vec::new();
    let mut seen_ids = HashSet::new();

    let include_pool = decks_arg.is_some() || (include_default_pool && explicit_codes.is_empty());
    if include_pool {
        let pool = try_resolve_deck_pool(decks_arg)?;
        for (idx, d) in pool.decks.iter().enumerate() {
            let code = encode_share_code(&d.characters, &d.cards)
                .map_err(|e| format!("failed to encode pool deck `{}`: {e}", d.name))?;
            validate_share_code_deck(&code, &format!("pool deck `{}`", d.name))?;
            let id = format!("preset-{idx}");
            if seen_ids.insert(id.clone()) {
                presets.push(BotPresetDeckConfig {
                    id,
                    name: Some(d.name.clone()),
                    code,
                });
            }
        }
    }

    for (idx, raw_code) in explicit_codes.iter().enumerate() {
        let code = raw_code.trim();
        validate_share_code_deck(code, &format!("--deck-code[{idx}]"))?;
        let id = format!("custom-preset-{idx}");
        if seen_ids.insert(id.clone()) {
            presets.push(BotPresetDeckConfig {
                id,
                name: None,
                code: code.to_string(),
            });
        }
    }

    Ok(presets)
}

fn validate_bot_config(cfg: &BotConfig) -> Result<(), String> {
    if cfg.profile_ids.is_empty() {
        return Err("at least one --profile-id is required".to_string());
    }
    if cfg.variants.is_empty() {
        return Err("at least one variant is required".to_string());
    }
    let mut var_ids = HashSet::new();
    for v in &cfg.variants {
        if !var_ids.insert(v.id.as_str()) {
            return Err(format!("duplicate variant id `{}`", v.id));
        }
    }
    if !cfg.accept_custom_deck && cfg.preset_decks.is_empty() {
        return Err(
            "at least one preset deck is required when --no-custom-deck is set".to_string(),
        );
    }
    let mut deck_ids = HashSet::new();
    for d in &cfg.preset_decks {
        if !deck_ids.insert(d.id.as_str()) {
            return Err(format!("duplicate preset deck id `{}`", d.id));
        }
        validate_share_code_deck(&d.code, &format!("preset deck `{}`", d.id))?;
    }
    Ok(())
}

fn resolve_invitation_deck(
    req: &BotDeckRequest,
    cfg: &BotConfig,
) -> Result<(DeckPayload, String), String> {
    let (code, label) = match req {
        BotDeckRequest::Preset { preset_id } => {
            let preset = cfg
                .preset_decks
                .iter()
                .find(|p| p.id == *preset_id)
                .ok_or_else(|| format!("unknown preset deck id `{preset_id}`"))?;
            let lbl = preset.name.clone().unwrap_or_else(|| preset.id.clone());
            (preset.code.as_str(), lbl)
        }
        BotDeckRequest::Custom { code } => {
            if !cfg.accept_custom_deck {
                return Err("custom decks are disabled on this bot".to_string());
            }
            (code.as_str(), "custom-deck".to_string())
        }
    };
    let (chars, cards) =
        decode_share_code(&REGISTRY_V2, code).map_err(|e| format!("invalid deck code: {e}"))?;
    verify_deck_parts(&REGISTRY_V2, &chars, &cards).map_err(|e| format!("illegal deck: {e}"))?;
    Ok((
        DeckPayload {
            characters: chars.to_vec(),
            cards: cards.to_vec(),
        },
        label,
    ))
}

struct SeenInvitations {
    set: HashSet<String>,
    order: VecDeque<String>,
    cap: usize,
}

impl SeenInvitations {
    fn new(cap: usize) -> Self {
        Self {
            set: HashSet::new(),
            order: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    fn contains(&self, id: &str) -> bool {
        self.set.contains(id)
    }

    fn insert(&mut self, id: String) {
        if self.set.insert(id.clone()) {
            self.order.push_back(id);
            while self.order.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.set.remove(&old);
                }
            }
        }
    }
}

struct ActiveRoomGuard {
    active: Arc<AtomicUsize>,
    max_rooms: Arc<AtomicUsize>,
    infer: Option<InferenceClient>,
    api_client: Arc<OfficialBotApiClient>,
    dynamic_state: Arc<Mutex<DynamicBotState>>,
    shutdown: Arc<ShutdownSignal>,
}

impl ActiveRoomGuard {
    fn acquire(
        active: Arc<AtomicUsize>,
        max_rooms: Arc<AtomicUsize>,
        infer: Option<InferenceClient>,
        api_client: Arc<OfficialBotApiClient>,
        dynamic_state: Arc<Mutex<DynamicBotState>>,
        shutdown: Arc<ShutdownSignal>,
    ) -> Self {
        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(ref c) = infer {
            c.set_active_rooms(now.max(1));
        }
        Self {
            active,
            max_rooms,
            infer,
            api_client,
            dynamic_state,
            shutdown,
        }
    }
}

impl Drop for ActiveRoomGuard {
    fn drop(&mut self) {
        let prev = self.active.fetch_sub(1, Ordering::SeqCst);
        let now = prev.saturating_sub(1);
        if let Some(ref c) = self.infer {
            c.set_active_rooms(now.max(1));
        }
        let max_now = self.max_rooms.load(Ordering::SeqCst);
        // Sole-writer invariant: workers NEVER send full `BotConfig` (`hash = None`) over
        // `kick_poll_state`. Only send a hash-matched wake when dropping from >= capacity
        // while still below `max_rooms`, not stopping, and no newer config upload is pending.
        if prev >= max_now && now < max_now && !self.shutdown.is_stopping() {
            let api = Arc::clone(&self.api_client);
            let dyn_state = Arc::clone(&self.dynamic_state);
            let active = Arc::clone(&self.active);
            let max_rooms = Arc::clone(&self.max_rooms);
            let shutdown = Arc::clone(&self.shutdown);
            let _ = thread::Builder::new()
                .name("retaim-bot-kick-up".to_string())
                .spawn(move || {
                    if shutdown.is_stopping()
                        || active.load(Ordering::SeqCst) >= max_rooms.load(Ordering::SeqCst)
                    {
                        return;
                    }
                    let (cfg, hash_opt) = {
                        let g = dyn_state.lock().unwrap_or_else(|e| e.into_inner());
                        (g.current.config.clone(), g.current_confirmed_hash())
                    };
                    if let Some(hash) = hash_opt {
                        api.kick_poll_state(true, Some(&hash), &cfg);
                    }
                });
        }
    }
}

struct ShutdownSignal {
    stopping: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl ShutdownSignal {
    fn new() -> Self {
        Self {
            stopping: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::SeqCst)
    }

    /// Marks stopping. Returns `true` if shutdown was already triggered.
    fn trigger(&self) -> bool {
        let was = self.stopping.swap(true, Ordering::SeqCst);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
        was
    }

    fn sleep_interruptible(&self, dur: Duration) {
        if self.is_stopping() {
            return;
        }
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .cv
            .wait_timeout_while(guard, dur, |_| !self.is_stopping());
    }
}

#[derive(Clone)]
enum BotEvaluator {
    Heuristic,
    Neural(InferenceClient),
}

struct BotServiceCli {
    bot_id: u64,
    api_key: String,
    server_url: String,
    profile_ids: Vec<String>,
    preset_decks: Vec<BotPresetDeckConfig>,
    accept_custom_deck: bool,
    variants: Vec<VariantSpec>,
    base_search_cfg: BeliefSearchConfig,
    max_rooms: usize,
    checkpoint: Option<String>,
    fast_leaf_ckpt: Option<String>,
    preset: PresetConfig,
    d_model_arg: Option<usize>,
    n_heads_arg: Option<usize>,
    n_layers_arg: Option<usize>,
    ffn_mult_arg: Option<usize>,
    actor_h3_arg: Option<usize>,
    critic_h3_arg: Option<usize>,
    relu_sq_flag: bool,
    #[cfg_attr(not(feature = "burn-infer"), allow(dead_code))]
    precision: Option<String>,
    native_metal: bool,
    heuristic: bool,
    tag: String,
    runs_dir: PathBuf,
    no_match_logs: bool,
    koth_slots: Option<Vec<usize>>,
    koth_dir: Option<PathBuf>,
    koth_variants: Option<HashSet<String>>,
    koth_sort: KothSort,
    koth_seed_deck: Option<String>,
    forge_decks: Option<PathBuf>,
    max_dup_trios: usize,
    refresh_stale_forge: bool,
    names_json: Option<PathBuf>,
    share_id_json: Option<PathBuf>,
    live_config_file: Option<PathBuf>,
}

fn print_help() {
    println!(
        "\
Official `piovium/genius-invokation` Bot API service runner.

Usage: retaim-ai bot-service [OPTIONS]

Required (via flag or env):
  --bot-id <u64>                 Bot ID (env: RETAIM_BOT_ID)
  --api-key-file <path>          Read Bot API key `sk-pio-...` from file (preferred, chmod 600)
  --api-key <str>                Bot API key (env: RETAIM_BOT_API_KEY; avoid CLI flag on shared hosts — visible in `ps`)
  --checkpoint <path>            Model `.safetensors` checkpoint (unless --heuristic)

Options:
  --server <url>                 Server base URL (default: {DEFAULT_SERVER_URL})
  --profile-id <id>              Supported profile ID (repeatable or comma-sep; default: {DEFAULT_PROFILE_ID})
  --decks <pool_or_toml>         Preset deck pool: meta/v7.3/classic/v6 or TOML (default: v7.3)
  --deck-code <68-char>          Extra preset share code (repeatable, validated by verify_deck_parts)
  --no-custom-deck               Disallow custom player-chosen decks for the bot
  --variants <spec>              Comma-sep `id:name:worlds:sims:max_actions`
                                 (default: fast:极速:8:16:12,standard:标准:16:64:16,master:大师:32:128:24)
                                 Note: per-variant budgets override search size; do not pass --search-{{worlds,sims,max-actions}}.
  --max-rooms <n>                Max concurrent matches (default: {DEFAULT_MAX_ROOMS})
  --fast-leaf-ckpt <path>        Optional fast-leaf checkpoint
  --preset <m4|m4-pro|l4|cpu>    Fallback arch preset (default: m4)
  --precision <f16|bf16|f32>     Inference precision
  --native-metal                 Use native Apple Silicon Metal FP16 backend
  --heuristic                    Use real `choose_heuristic_response` (for API smoke tests)
  --tag <str>                    Optional display tag for logs
  --runs-dir <dir>               Log directory (default: {DEFAULT_RUNS_DIR})
  --no-match-logs                Disable saving match thought & official gameLog JSON
  --koth-slots <spec>            Enable dynamic KOTH slots (e.g. `1..10`, `1,3,5`) with emoji-only names
  --koth-dir <dir>               Directory for `slot<N>_deck.json` / `stolen_decks.jsonl` (default: --runs-dir)
  --koth-variants <id,...>       Variant IDs allowed to mutate KOTH state (default: all configured variants)
  --koth-sort <streak|slot>      Preset sort order in `BotDialog` (default: streak)
  --koth-seed-deck <68-char>     Seed deck for missing/corrupt KOTH slots
  --forge-decks <path.toml>      Optional AI-forged TOML pool for duplicate-trio substitution
  --max-dup-trios <n>            Max other slots holding same trio before forge sub (default: {DEFAULT_MAX_DUP_TRIOS})
  --refresh-stale-forge          Refresh stale `forge` slots even when `win_streak > 0`
  --names-json <path>            Optional CHS `names.json` path for `stolen_decks.jsonl` labels
  --share-id-json <path>         Optional `share_id.json` path for gameLog extraction
  --live-config-file <path.json> Optional JSON file watched every 1s for fail-closed hot-reload of
                                 variants, koth_sort, koth_variants, max_rooms,
                                 max_dup_trios, and accept_custom_deck (zero restart required)
  --d-model / --heads / --layers / --ffn-mult / --actor-h3-blocks / --critic-h3-blocks / --relu-sq
  Shared search flags from schema/model_spec.toml (except --search-{{worlds,sims,max-actions}}) are also accepted.
  -h, --help                     Print this help message"
    );
}

fn parse_cli(args: &[String]) -> Result<BotServiceCli, String> {
    let mut val_flags = vec![
        "--bot-id",
        "--api-key",
        "--api-key-file",
        "--server",
        "--profile-id",
        "--decks",
        "--deck-code",
        "--variants",
        "--max-rooms",
        "--checkpoint",
        "--fast-leaf-ckpt",
        "--preset",
        "--precision",
        "--tag",
        "--runs-dir",
        "--koth-slots",
        "--koth-dir",
        "--koth-variants",
        "--koth-sort",
        "--koth-seed-deck",
        "--forge-decks",
        "--max-dup-trios",
        "--names-json",
        "--share-id-json",
        "--live-config-file",
        "--d-model",
        "--heads",
        "--layers",
        "--ffn-mult",
        "--actor-h3-blocks",
        "--critic-h3-blocks",
    ];
    val_flags.extend_from_slice(generated_cli::SEARCH_VALUE_FLAGS);
    let mut bool_flags = vec![
        "--no-custom-deck",
        "--native-metal",
        "--heuristic",
        "--no-match-logs",
        "--refresh-stale-forge",
        "--relu-sq",
    ];
    bool_flags.extend_from_slice(generated_cli::SEARCH_BOOL_FLAGS);

    let mut bot_id: Option<u64> = None;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<String> = None;
    let mut server_url = DEFAULT_SERVER_URL.to_string();
    let mut profile_ids: Vec<String> = Vec::new();
    let mut decks_arg: Option<String> = None;
    let mut explicit_codes: Vec<String> = Vec::new();
    let mut no_custom_deck = false;
    let mut variants_raw: Option<String> = None;
    let mut max_rooms = DEFAULT_MAX_ROOMS;
    let mut checkpoint: Option<String> = None;
    let mut fast_leaf_ckpt: Option<String> = None;
    let mut preset_name: Option<String> = None;
    let mut precision: Option<String> = None;
    let mut native_metal = false;
    let mut heuristic = false;
    let mut tag: Option<String> = None;
    let mut runs_dir = PathBuf::from(DEFAULT_RUNS_DIR);
    let mut no_match_logs = false;
    let mut koth_slots: Option<Vec<usize>> = None;
    let mut koth_dir: Option<PathBuf> = None;
    let mut koth_variants_raw: Option<String> = None;
    let mut koth_sort = KothSort::Streak;
    let mut koth_seed_deck: Option<String> = None;
    let mut forge_decks: Option<PathBuf> = None;
    let mut max_dup_trios = DEFAULT_MAX_DUP_TRIOS;
    let mut max_dup_trios_set = false;
    let mut koth_sort_set = false;
    let mut refresh_stale_forge = false;
    let mut names_json: Option<PathBuf> = None;
    let mut share_id_json: Option<PathBuf> = None;
    let mut live_config_file: Option<PathBuf> = None;
    let mut d_model_arg: Option<usize> = None;
    let mut n_heads_arg: Option<usize> = None;
    let mut n_layers_arg: Option<usize> = None;
    let mut ffn_mult_arg: Option<usize> = None;
    let mut actor_h3_arg: Option<usize> = None;
    let mut critic_h3_arg: Option<usize> = None;
    let mut relu_sq_flag = false;
    let mut base_search_cfg = BeliefSearchConfig {
        blind_opp_deck: true,
        ..BeliefSearchConfig::default()
    };

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if matches!(
            flag,
            "--search-worlds" | "--search-sims" | "--search-max-actions"
        ) {
            return Err(format!(
                "`{flag}` is overridden per variant in bot-service; configure budgets via `--variants id:name:worlds:sims:max_actions`"
            ));
        }
        if val_flags.contains(&flag) {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("flag `{flag}` requires a value"))?;
            if generated_cli::SEARCH_VALUE_FLAGS.contains(&flag) {
                generated_cli::apply_search_flag(&mut base_search_cfg, flag, "", Some(val))?;
            } else {
                match flag {
                    "--bot-id" => {
                        bot_id = Some(
                            val.parse::<u64>()
                                .map_err(|e| format!("invalid --bot-id `{val}`: {e}"))?,
                        );
                    }
                    "--api-key" => api_key = Some(val.clone()),
                    "--api-key-file" => api_key_file = Some(val.clone()),
                    "--server" => server_url = val.clone(),
                    "--profile-id" => {
                        for p in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            if !profile_ids.contains(&p.to_string()) {
                                profile_ids.push(p.to_string());
                            }
                        }
                    }
                    "--decks" => decks_arg = Some(val.clone()),
                    "--deck-code" => explicit_codes.push(val.clone()),
                    "--variants" => variants_raw = Some(val.clone()),
                    "--max-rooms" => {
                        max_rooms = val
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --max-rooms `{val}`: {e}"))?;
                    }
                    "--checkpoint" => checkpoint = Some(val.clone()),
                    "--fast-leaf-ckpt" => fast_leaf_ckpt = Some(val.clone()),
                    "--preset" => preset_name = Some(val.clone()),
                    "--precision" => precision = Some(val.clone()),
                    "--tag" => tag = Some(val.clone()),
                    "--runs-dir" => runs_dir = PathBuf::from(val),
                    "--koth-slots" => {
                        koth_slots = Some(koth_core::parse_slots_spec(val)?);
                    }
                    "--koth-dir" => koth_dir = Some(PathBuf::from(val)),
                    "--koth-variants" => koth_variants_raw = Some(val.clone()),
                    "--koth-sort" => {
                        koth_sort = KothSort::parse(val)?;
                        koth_sort_set = true;
                    }
                    "--koth-seed-deck" => koth_seed_deck = Some(val.clone()),
                    "--forge-decks" => forge_decks = Some(PathBuf::from(val)),
                    "--max-dup-trios" => {
                        max_dup_trios = val
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --max-dup-trios `{val}`: {e}"))?;
                        max_dup_trios_set = true;
                    }
                    "--names-json" => names_json = Some(PathBuf::from(val)),
                    "--share-id-json" => share_id_json = Some(PathBuf::from(val)),
                    "--live-config-file" => live_config_file = Some(PathBuf::from(val)),
                    "--d-model" => {
                        d_model_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --d-model `{val}`: {e}"))?,
                        );
                    }
                    "--heads" => {
                        n_heads_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --heads `{val}`: {e}"))?,
                        );
                    }
                    "--layers" => {
                        n_layers_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --layers `{val}`: {e}"))?,
                        );
                    }
                    "--ffn-mult" => {
                        ffn_mult_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --ffn-mult `{val}`: {e}"))?,
                        );
                    }
                    "--actor-h3-blocks" => {
                        actor_h3_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --actor-h3-blocks `{val}`: {e}"))?,
                        );
                    }
                    "--critic-h3-blocks" => {
                        critic_h3_arg = Some(
                            val.parse::<usize>()
                                .map_err(|e| format!("invalid --critic-h3-blocks `{val}`: {e}"))?,
                        );
                    }
                    _ => return Err(format!("unhandled flag `{flag}`")),
                }
            }
            i += 2;
        } else if bool_flags.contains(&flag) {
            if generated_cli::SEARCH_BOOL_FLAGS.contains(&flag) {
                generated_cli::apply_search_flag(&mut base_search_cfg, flag, "", None)?;
            } else {
                match flag {
                    "--no-custom-deck" => no_custom_deck = true,
                    "--native-metal" => native_metal = true,
                    "--heuristic" => heuristic = true,
                    "--no-match-logs" => no_match_logs = true,
                    "--refresh-stale-forge" => refresh_stale_forge = true,
                    "--relu-sq" => relu_sq_flag = true,
                    _ => return Err(format!("unhandled flag `{flag}`")),
                }
            }
            i += 1;
        } else {
            return Err(format!("unknown flag `{flag}` (use --help for usage)"));
        }
    }

    // Live bot-service must never peek hidden opponent decks.
    base_search_cfg.blind_opp_deck = true;

    if let Some(ref p) = base_search_cfg.mps_prior_path {
        retaim_search::mps_prior::validate_mps_prior_path(p)?;
    } else if base_search_cfg.mps_prior_weight > 0.0 {
        retaim_search::mps_prior::validate_default_mps_prior()?;
    }

    let bot_id = match bot_id {
        Some(id) => id,
        None => env::var("RETAIM_BOT_ID")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .ok_or_else(|| "missing --bot-id (or env RETAIM_BOT_ID)".to_string())?,
    };
    if bot_id == 0 {
        return Err("--bot-id must be > 0".to_string());
    }

    let api_key = if let Some(k) = api_key {
        k
    } else if let Some(path) = api_key_file {
        fs::read_to_string(&path)
            .map_err(|e| format!("failed to read --api-key-file `{path}`: {e}"))?
    } else {
        env::var("RETAIM_BOT_API_KEY").map_err(|_| {
            "missing --api-key-file / --api-key (or env RETAIM_BOT_API_KEY)".to_string()
        })?
    };
    let api_key = api_key.trim().to_string();
    if api_key.is_empty() {
        return Err("bot API key cannot be empty".to_string());
    }

    if max_rooms == 0 {
        return Err("--max-rooms must be >= 1".to_string());
    }
    if !heuristic && checkpoint.is_none() {
        return Err("missing --checkpoint (or pass --heuristic for smoke testing)".to_string());
    }
    if native_metal
        && let Some(p) = precision.as_deref()
        && p != "f16"
    {
        return Err(format!(
            "--native-metal only supports fp16 (`--precision f16`), got `{p}`"
        ));
    }

    if profile_ids.is_empty() {
        profile_ids.push(DEFAULT_PROFILE_ID.to_string());
    }
    let variants = match variants_raw.as_deref() {
        Some(raw) => parse_variants_spec(raw)?,
        None => default_variants(),
    };
    let koth_enabled = koth_slots.is_some();
    if !koth_enabled {
        let mut stray = Vec::new();
        if koth_dir.is_some() {
            stray.push("--koth-dir");
        }
        if koth_variants_raw.is_some() {
            stray.push("--koth-variants");
        }
        if koth_sort_set {
            stray.push("--koth-sort");
        }
        if koth_seed_deck.is_some() {
            stray.push("--koth-seed-deck");
        }
        if forge_decks.is_some() {
            stray.push("--forge-decks");
        }
        if max_dup_trios_set {
            stray.push("--max-dup-trios");
        }
        if refresh_stale_forge {
            stray.push("--refresh-stale-forge");
        }
        if names_json.is_some() {
            stray.push("--names-json");
        }
        if share_id_json.is_some() {
            stray.push("--share-id-json");
        }
        if !stray.is_empty() {
            return Err(format!(
                "KOTH flag(s) {stray:?} require --koth-slots to be set"
            ));
        }
    }
    if koth_enabled && no_match_logs {
        return Err(
            "--no-match-logs cannot be combined with --koth-slots (KOTH requires gameLog JSON)"
                .to_string(),
        );
    }
    if koth_enabled && heuristic {
        return Err(
            "--heuristic cannot be combined with --koth-slots (heuristic path skips gameLog extraction)"
                .to_string(),
        );
    }
    let koth_variants = if koth_enabled {
        let mut set = HashSet::new();
        if let Some(raw) = koth_variants_raw.as_deref() {
            let valid_ids: HashSet<&str> = variants.iter().map(|v| v.id.as_str()).collect();
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !valid_ids.contains(part) {
                    return Err(format!(
                        "--koth-variants entry `{part}` is not present in --variants"
                    ));
                }
                set.insert(part.to_string());
            }
            if set.is_empty() {
                return Err("--koth-variants cannot be empty".to_string());
            }
        } else {
            for v in &variants {
                set.insert(v.id.clone());
            }
        }
        Some(set)
    } else {
        None
    };
    let preset_decks = build_preset_decks(decks_arg.as_deref(), &explicit_codes, !koth_enabled)?;
    let preset = PresetConfig::from_preset(preset_name.as_deref().unwrap_or("m4"));
    let tag = tag.unwrap_or_else(|| {
        if heuristic {
            "heuristic".to_string()
        } else {
            checkpoint
                .as_deref()
                .and_then(|p| Path::new(p).file_stem())
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "bot-service".to_string())
        }
    });

    Ok(BotServiceCli {
        bot_id,
        api_key,
        server_url,
        profile_ids,
        preset_decks,
        accept_custom_deck: !no_custom_deck,
        variants,
        base_search_cfg,
        max_rooms,
        checkpoint,
        fast_leaf_ckpt,
        preset,
        d_model_arg,
        n_heads_arg,
        n_layers_arg,
        ffn_mult_arg,
        actor_h3_arg,
        critic_h3_arg,
        relu_sq_flag,
        precision,
        native_metal,
        heuristic,
        tag,
        runs_dir,
        no_match_logs,
        koth_slots,
        koth_dir,
        koth_variants,
        koth_sort,
        koth_seed_deck,
        forge_decks,
        max_dup_trios,
        refresh_stale_forge,
        names_json,
        share_id_json,
        live_config_file,
    })
}

fn validate_arch_args_against_meta(
    ckpt_path: &str,
    cli: &BotServiceCli,
) -> Result<(usize, usize, usize, bool), String> {
    if let Some(meta) = try_load_meta_net_cfg(ckpt_path)? {
        if let Some(v) = cli.d_model_arg
            && v != meta.d_model
        {
            return Err(format!(
                "--d-model ({v}) mismatches checkpoint metadata ({})",
                meta.d_model
            ));
        }
        if let Some(v) = cli.n_heads_arg
            && v != meta.n_heads
        {
            return Err(format!(
                "--heads ({v}) mismatches checkpoint metadata ({})",
                meta.n_heads
            ));
        }
        if let Some(v) = cli.n_layers_arg
            && v != meta.n_layers
        {
            return Err(format!(
                "--layers ({v}) mismatches checkpoint metadata ({})",
                meta.n_layers
            ));
        }
        if let Some(v) = cli.ffn_mult_arg
            && v != meta.ffn_mult
        {
            return Err(format!(
                "--ffn-mult ({v}) mismatches checkpoint metadata ({})",
                meta.ffn_mult
            ));
        }
        if let Some(v) = cli.actor_h3_arg
            && v != meta.actor_h3_blocks
        {
            return Err(format!(
                "--actor-h3-blocks ({v}) mismatches checkpoint metadata ({})",
                meta.actor_h3_blocks
            ));
        }
        if let Some(v) = cli.critic_h3_arg
            && v != meta.critic_h3_blocks
        {
            return Err(format!(
                "--critic-h3-blocks ({v}) mismatches checkpoint metadata ({})",
                meta.critic_h3_blocks
            ));
        }
        if cli.relu_sq_flag && !meta.use_relu_sq {
            return Err("--relu-sq mismatches checkpoint metadata (use_relu_sq=false)".to_string());
        }
        Ok((meta.d_model, meta.n_heads, meta.n_layers, meta.use_relu_sq))
    } else {
        Ok((
            cli.d_model_arg.unwrap_or(cli.preset.d_model),
            cli.n_heads_arg.unwrap_or(cli.preset.n_heads),
            cli.n_layers_arg.unwrap_or(cli.preset.n_layers),
            cli.relu_sq_flag || cli.preset.use_relu_sq,
        ))
    }
}

fn reap_finished(workers: &mut Vec<JoinHandle<()>>) {
    let mut i = 0;
    while i < workers.len() {
        if workers[i].is_finished() {
            let jh = workers.swap_remove(i);
            let _ = jh.join();
        } else {
            i += 1;
        }
    }
}

pub fn run_bot_service(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return;
    }

    let cli = match parse_cli(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[RetaimAI bot-service] {e}");
            std::process::exit(1);
        }
    };

    let shutdown = Arc::new(ShutdownSignal::new());
    let skip_shutdown_kick = Arc::new(AtomicBool::new(false));
    let kick_down_handle: Arc<Mutex<Option<JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let kick_target: Arc<OnceLock<(Arc<OfficialBotApiClient>, Arc<Mutex<DynamicBotState>>)>> =
        Arc::new(OnceLock::new());

    // Register SIGTERM/SIGINT handler BEFORE any blocking lock waits or network probes so a
    // queued startup aborts cleanly with exit 0 instead of default signal termination.
    {
        let sig_ref = Arc::clone(&shutdown);
        let sig_skip = Arc::clone(&skip_shutdown_kick);
        let sig_kick = Arc::clone(&kick_down_handle);
        let sig_target = Arc::clone(&kick_target);
        let _ = ctrlc::set_handler(move || {
            if sig_ref.trigger() {
                std::process::exit(130);
            }
            eprintln!(
                "[RetaimAI bot-service] Shutdown signal received; stopping new assignments and handing over poll lock..."
            );
            if !sig_skip.load(Ordering::SeqCst)
                && let Some((api, state)) = sig_target.get()
            {
                let api = Arc::clone(api);
                let (cfg, hash_opt) = {
                    let g = state.lock().unwrap_or_else(|e| e.into_inner());
                    (g.current.config.clone(), g.current_confirmed_hash())
                };
                if let Ok(jh) = thread::Builder::new()
                    .name("retaim-bot-kick-down".to_string())
                    .spawn(move || {
                        api.kick_poll_state(false, hash_opt.as_deref(), &cfg);
                    })
                {
                    *sig_kick.lock().unwrap_or_else(|e| e.into_inner()) = Some(jh);
                }
            }
        });
    }

    let api_client = Arc::new(
        match OfficialBotApiClient::new(&cli.server_url, cli.bot_id, cli.api_key.clone()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[RetaimAI bot-service] {e}");
                std::process::exit(1);
            }
        },
    );

    let poll_lock_opt = match acquire_poll_lock_with_wait(
        &cli.runs_dir,
        &shutdown,
        HANDOVER_LOCK_TIMEOUT,
    ) {
        Ok(Some(f)) => Some(f),
        Ok(None) => {
            println!(
                "[RetaimAI bot-service] Shutdown received before acquiring poll lock; exiting 0."
            );
            return;
        }
        Err(e) => {
            eprintln!("[RetaimAI bot-service] {e}");
            std::process::exit(1);
        }
    };

    let (koth_mgr, initial_bot_cfg, initial_bindings) = if let Some(ref slots) = cli.koth_slots {
        let koth_dir = cli.koth_dir.clone().unwrap_or_else(|| cli.runs_dir.clone());
        let eligible_variants = cli
            .koth_variants
            .clone()
            .unwrap_or_else(|| cli.variants.iter().map(|v| v.id.clone()).collect());
        let init_cfg = KothInitConfig {
            koth_dir,
            slots: slots.clone(),
            eligible_variants,
            sort: cli.koth_sort,
            seed_deck: cli.koth_seed_deck.clone(),
            forge_decks: cli.forge_decks.clone(),
            max_dup_trios: cli.max_dup_trios,
            refresh_stale_forge: cli.refresh_stale_forge,
            names_json: cli.names_json.clone(),
            share_id_json: cli.share_id_json.clone(),
            profile_ids: cli.profile_ids.clone(),
            variants: cli.variants.iter().map(VariantSpec::to_wire).collect(),
            static_presets: cli.preset_decks.clone(),
            accept_custom_deck: cli.accept_custom_deck,
        };
        match KothManager::init(init_cfg, Some(&shutdown)) {
            Ok((mgr, cfg, bindings)) => (Some(Arc::new(mgr)), cfg, bindings),
            Err(e) => {
                eprintln!("[RetaimAI bot-service] KOTH init failed: {e}");
                std::process::exit(1);
            }
        }
    } else {
        let cfg = BotConfig {
            profile_ids: cli.profile_ids.clone(),
            variants: cli.variants.iter().map(VariantSpec::to_wire).collect(),
            preset_decks: cli.preset_decks.clone(),
            accept_custom_deck: cli.accept_custom_deck,
        };
        (None, cfg, HashMap::new())
    };
    if let Err(e) = validate_bot_config(&initial_bot_cfg) {
        eprintln!("[RetaimAI bot-service] invalid BotConfig: {e}");
        std::process::exit(1);
    }
    let dynamic_state = Arc::new(Mutex::new(DynamicBotState::new(
        initial_bot_cfg.clone(),
        initial_bindings,
    )));
    let variants_state = Arc::new(Mutex::new(cli.variants.clone()));
    let max_rooms_state = Arc::new(AtomicUsize::new(cli.max_rooms));
    let active_matches = Arc::new(AtomicUsize::new(0));

    let _ = kick_target.set((Arc::clone(&api_client), Arc::clone(&dynamic_state)));

    // Apply initial `--live-config-file` overrides before advertising to the server (fail-closed).
    let mut last_live_cfg_mtime: Option<SystemTime> = None;
    if let Some(ref cfg_path) = cli.live_config_file
        && cfg_path.exists()
    {
        last_live_cfg_mtime = file_mtime(cfg_path);
        match fs::read_to_string(cfg_path) {
            Ok(raw) => {
                if let Err(e) = apply_live_config_json(
                    &raw,
                    &variants_state,
                    &max_rooms_state,
                    &active_matches,
                    koth_mgr.as_deref(),
                    &dynamic_state,
                ) {
                    eprintln!(
                        "[RetaimAI bot-service] WARN: ignoring invalid live config {} ({e})",
                        cfg_path.display()
                    );
                }
            }
            Err(e) => {
                eprintln!(
                    "[RetaimAI bot-service] WARN: failed to read live config {} ({e})",
                    cfg_path.display()
                );
            }
        }
    }
    let startup_bot_cfg = dynamic_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .current
        .config
        .clone();

    // Fail-fast if configured profile IDs are absent on the server; warn on transient probe errors.
    match api_client.fetch_supported_profiles() {
        Ok(supported) => {
            let missing: Vec<&str> = initial_bot_cfg
                .profile_ids
                .iter()
                .filter(|id| !supported.contains(id))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                eprintln!(
                    "[RetaimAI bot-service] server does not support configured profile(s): {missing:?} (server supports: {supported:?})"
                );
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!(
                "[RetaimAI bot-service] WARN: profile probe failed ({e}); continuing to poll loop"
            );
        }
    }

    let (_infer_server, evaluator, ckpt_arch): (
        Option<InferenceServer>,
        BotEvaluator,
        Option<String>,
    ) = if cli.heuristic {
        println!("[RetaimAI bot-service] Running in --heuristic mode (choose_heuristic_response).");
        (None, BotEvaluator::Heuristic, Some("heuristic".to_string()))
    } else {
        let ckpt_path = cli.checkpoint.clone().expect("validated checkpoint");
        let arch = match validate_arch_args_against_meta(&ckpt_path, &cli) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("[RetaimAI bot-service] {e}");
                std::process::exit(1);
            }
        };
        let warm_oracle =
            cli.base_search_cfg.use_opp_oracle_leaf || cli.base_search_cfg.use_sym_oracle_leaf;
        let fatal_sd = Arc::clone(&shutdown);
        let on_fatal: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            fatal_sd.trigger();
        });
        let spawned = if cli.native_metal {
            InferenceServer::spawn_native_metal_with_fast_leaf(
                ckpt_path,
                cli.fast_leaf_ckpt.clone(),
                warm_oracle,
                Some(on_fatal),
            )
        } else {
            #[cfg(feature = "burn-infer")]
            {
                let init_prec = cli.precision.clone();
                let init_fast_leaf = cli.fast_leaf_ckpt.clone();
                InferenceServer::spawn_with_init_fast_leaf(warm_oracle, Some(on_fatal), move || {
                    let device = init_optimal_device();
                    let net = try_load_checkpoint_on_device(
                        &ckpt_path,
                        arch.0,
                        arch.1,
                        arch.2,
                        arch.3,
                        init_prec.as_deref(),
                        &device,
                    )?;
                    let fast_net = if let Some(ref fl_path) = init_fast_leaf {
                        assert_fast_leaf_ckpt_compatible(&ckpt_path, fl_path)?;
                        let meta = try_load_meta_net_cfg(fl_path)?.ok_or_else(|| {
                            format!("fast-leaf checkpoint {fl_path} missing safetensors metadata")
                        })?;
                        Some(try_load_checkpoint_on_device(
                            fl_path,
                            meta.d_model,
                            meta.n_heads,
                            meta.n_layers,
                            meta.use_relu_sq,
                            init_prec.as_deref(),
                            &device,
                        )?)
                    } else {
                        None
                    };
                    Ok((device, net, fast_net))
                })
            }
            #[cfg(not(feature = "burn-infer"))]
            {
                let _ = (arch, warm_oracle, on_fatal);
                Err("Burn backend disabled in this native-metal build; pass --native-metal or rebuild with --features flex|amx|metal|cuda|wgpu.".to_string())
            }
        };
        match spawned {
            Ok((srv, client)) => {
                let arch_str = client.model_arch().to_string();
                (Some(srv), BotEvaluator::Neural(client), Some(arch_str))
            }
            Err(e) => {
                eprintln!("[RetaimAI bot-service] failed to start inference server: {e}");
                std::process::exit(1);
            }
        }
    };

    let matches_dir = (!cli.no_match_logs).then(|| cli.runs_dir.join("matches"));
    if let Some(ref dir) = matches_dir
        && let Err(e) = fs::create_dir_all(dir)
    {
        eprintln!(
            "[RetaimAI bot-service] WARN: failed to create log dir {}: {e}",
            dir.display()
        );
    }

    println!(
        "[RetaimAI bot-service] Ready (bot_id={}, server={}, profiles={:?}, variants={}, presets={}, custom_deck={}, koth_slots={:?}, max_rooms={}, live_cfg={:?}, tag={})",
        cli.bot_id,
        cli.server_url,
        startup_bot_cfg.profile_ids,
        startup_bot_cfg.variants.len(),
        startup_bot_cfg.preset_decks.len(),
        startup_bot_cfg.accept_custom_deck,
        cli.koth_slots,
        max_rooms_state.load(Ordering::SeqCst),
        cli.live_config_file,
        cli.tag
    );
    let _ = std::io::stdout().flush();

    // Lightweight 1s watcher for both predecessor KOTH disk sync and `--live-config-file` hot-reload.
    let watcher_jh: Option<JoinHandle<()>> = if koth_mgr.is_some() || cli.live_config_file.is_some()
    {
        let w_sd = Arc::clone(&shutdown);
        let w_koth = koth_mgr.clone();
        let w_dyn = Arc::clone(&dynamic_state);
        let w_api = Arc::clone(&api_client);
        let w_active = Arc::clone(&active_matches);
        let w_max_rooms = Arc::clone(&max_rooms_state);
        let w_variants = Arc::clone(&variants_state);
        let w_live_path = cli.live_config_file.clone();
        thread::Builder::new()
            .name("retaim-bot-watcher".to_string())
            .spawn(move || {
                let mut seen_mtime = last_live_cfg_mtime;
                while !w_sd.is_stopping() {
                    w_sd.sleep_interruptible(Duration::from_secs(1));
                    if w_sd.is_stopping() {
                        break;
                    }
                    let mut should_wake = false;
                    if let Some(ref mgr) = w_koth
                        && mgr.sync_from_disk_if_changed(&w_dyn)
                    {
                        should_wake = true;
                    }
                    if let Some(ref path) = w_live_path {
                        let mtime = file_mtime(path);
                        if mtime.is_some() && mtime != seen_mtime {
                            seen_mtime = mtime;
                            match fs::read_to_string(path) {
                                Ok(raw) => match apply_live_config_json(
                                    &raw,
                                    &w_variants,
                                    &w_max_rooms,
                                    &w_active,
                                    w_koth.as_deref(),
                                    &w_dyn,
                                ) {
                                    Ok(changed) => {
                                        if changed {
                                            should_wake = true;
                                        }
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "[RetaimAI bot-service] WARN: live config reload rejected ({e}); keeping prior settings"
                                        );
                                    }
                                },
                                Err(e) => {
                                    eprintln!(
                                        "[RetaimAI bot-service] WARN: failed to read live config {} ({e})",
                                        path.display()
                                    );
                                }
                            }
                        }
                    }
                    if should_wake {
                        spawn_hash_only_poll_wake(&w_api, &w_dyn, &w_active, &w_max_rooms, &w_sd);
                    }
                }
            })
            .ok()
    } else {
        None
    };

    let mut seen = SeenInvitations::new(MAX_SEEN_INVITATIONS);
    let mut retries: HashMap<String, u8> = HashMap::new();
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    let mut consecutive_errs = 0usize;
    let mut match_seq = 0usize;
    let mut exit_code = 0i32;

    while !shutdown.is_stopping() {
        reap_finished(&mut workers);
        if let BotEvaluator::Neural(ref c) = evaluator
            && !c.is_alive()
        {
            eprintln!("[RetaimAI bot-service] inference server exited unexpectedly; draining");
            exit_code = 1;
            shutdown.trigger();
            break;
        }

        if let Some(ref mgr) = koth_mgr {
            let _ = mgr.sync_from_disk_if_changed(&dynamic_state);
        }

        let assignable = !shutdown.is_stopping()
            && active_matches.load(Ordering::SeqCst) < max_rooms_state.load(Ordering::SeqCst);
        let (sent_version, sent_snapshot, cached_hash_opt) = dynamic_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll_plan();
        let poll_res = match cached_hash_opt.as_deref() {
            Some(hash) => api_client.poll_with_hash(assignable, hash),
            None => api_client.poll_with_config(assignable, &sent_snapshot.config),
        };

        match poll_res {
            Ok(PollOutcome::Ok(resp)) => {
                consecutive_errs = 0;
                dynamic_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_server_hash(
                        Instant::now(),
                        resp.config_hash.clone(),
                        sent_version,
                        sent_snapshot.clone(),
                    );
                let saw_invitations = !resp.invitations.is_empty();
                let mut settled_any = false;
                let mut had_transient_inv_err = false;

                for inv in resp.invitations {
                    if seen.contains(&inv.id) {
                        continue;
                    }
                    if let Err(e) = validate_invitation_id(&inv.id) {
                        eprintln!("[RetaimAI bot-service] skipping malformed invitation id: {e}");
                        seen.insert(inv.id);
                        continue;
                    }

                    // Match `inv.config_hash` against our recent history so in-flight invitations
                    // from seconds ago play the exact deck the server froze at creation time.
                    let matched_snapshot = if inv.config_hash == resp.config_hash {
                        Some(sent_snapshot.clone())
                    } else {
                        dynamic_state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .snapshot_for_hash(&inv.config_hash)
                    };

                    // Helper to reject cleanly without spinning infinitely on transient errors.
                    let active_variants = variants_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let max_rooms_now = max_rooms_state.load(Ordering::SeqCst);
                    let reject_reason: Option<&str> = if shutdown.is_stopping() {
                        Some("Bot is shutting down")
                    } else if matched_snapshot.is_none() {
                        Some("Bot configuration changed")
                    } else if active_matches.load(Ordering::SeqCst) >= max_rooms_now {
                        Some("Bot is at max room capacity")
                    } else if let Some(ref snap) = matched_snapshot
                        && !snap.config.profile_ids.contains(&inv.profile_id)
                    {
                        Some("Unsupported profile")
                    } else if !active_variants.iter().any(|v| v.id == inv.variant_id) {
                        Some("Unknown bot variant")
                    } else {
                        None
                    };

                    if let Some(reason) = reject_reason {
                        match api_client.reject_invitation(&inv.id, Some(reason)) {
                            Ok(InvitationActionOutcome::Unauthorized) => {
                                eprintln!(
                                    "[RetaimAI bot-service] reject {} unauthorized (API key revoked?)",
                                    inv.id
                                );
                                skip_shutdown_kick.store(true, Ordering::SeqCst);
                                exit_code = 1;
                                shutdown.trigger();
                                break;
                            }
                            Ok(_) => {
                                settled_any = true;
                                retries.remove(&inv.id);
                                seen.insert(inv.id);
                            }
                            Err(e) => {
                                had_transient_inv_err = true;
                                let cnt = retries.entry(inv.id.clone()).or_insert(0);
                                *cnt = cnt.saturating_add(1);
                                eprintln!(
                                    "[RetaimAI bot-service] reject {} failed (#{cnt}): {e}",
                                    inv.id
                                );
                                if *cnt >= MAX_TRANSIENT_INV_RETRIES {
                                    retries.remove(&inv.id);
                                    seen.insert(inv.id);
                                }
                            }
                        }
                        continue;
                    }

                    let matched_snapshot = matched_snapshot.expect("checked above");
                    let variant = active_variants
                        .iter()
                        .find(|v| v.id == inv.variant_id)
                        .cloned()
                        .expect("validated variant");
                    let koth_binding = match &inv.deck {
                        BotDeckRequest::Preset { preset_id } => {
                            matched_snapshot.koth_bindings.get(preset_id).cloned()
                        }
                        BotDeckRequest::Custom { .. } => None,
                    };
                    let (deck, deck_label) =
                        match resolve_invitation_deck(&inv.deck, &matched_snapshot.config) {
                            Ok(pair) => pair,
                            Err(reason) => {
                                match api_client.reject_invitation(&inv.id, Some(&reason)) {
                                    Ok(InvitationActionOutcome::Unauthorized) => {
                                        skip_shutdown_kick.store(true, Ordering::SeqCst);
                                        exit_code = 1;
                                        shutdown.trigger();
                                        break;
                                    }
                                    Ok(_) => {
                                        settled_any = true;
                                        retries.remove(&inv.id);
                                        seen.insert(inv.id);
                                    }
                                    Err(e) => {
                                        had_transient_inv_err = true;
                                        let cnt = retries.entry(inv.id.clone()).or_insert(0);
                                        *cnt = cnt.saturating_add(1);
                                        eprintln!(
                                            "[RetaimAI bot-service] reject {} failed (#{cnt}): {e}",
                                            inv.id
                                        );
                                        if *cnt >= MAX_TRANSIENT_INV_RETRIES {
                                            retries.remove(&inv.id);
                                            seen.insert(inv.id);
                                        }
                                    }
                                }
                                continue;
                            }
                        };

                    // Re-check shutdown right before synchronous accept so we never accept mid-SIGTERM.
                    if shutdown.is_stopping() {
                        let _ = api_client.reject_invitation(&inv.id, Some("Bot is shutting down"));
                        seen.insert(inv.id);
                        continue;
                    }

                    // Accept SYNCHRONOUSLY on the poll loop so the invitation settles on the server
                    // before the next `poll()` call (eliminates 0ms busy-loop / scryptAsync DoS).
                    let accept = match api_client.accept_invitation(&inv.id) {
                        Ok(InvitationActionOutcome::Ok(s)) => {
                            settled_any = true;
                            retries.remove(&inv.id);
                            seen.insert(inv.id.clone());
                            s
                        }
                        Ok(InvitationActionOutcome::NotFound) => {
                            settled_any = true;
                            retries.remove(&inv.id);
                            seen.insert(inv.id.clone());
                            println!(
                                "[RetaimAI bot-service] invitation {} (room #{}) expired or not found",
                                inv.id, inv.room_id
                            );
                            continue;
                        }
                        Ok(InvitationActionOutcome::Conflict(msg)) => {
                            settled_any = true;
                            retries.remove(&inv.id);
                            seen.insert(inv.id.clone());
                            println!(
                                "[RetaimAI bot-service] invitation {} (room #{}) conflict: {msg}",
                                inv.id, inv.room_id
                            );
                            continue;
                        }
                        Ok(InvitationActionOutcome::Unauthorized) => {
                            eprintln!(
                                "[RetaimAI bot-service] accept {} unauthorized (API key revoked?)",
                                inv.id
                            );
                            skip_shutdown_kick.store(true, Ordering::SeqCst);
                            exit_code = 1;
                            shutdown.trigger();
                            break;
                        }
                        Err(e) => {
                            had_transient_inv_err = true;
                            let cnt = retries.entry(inv.id.clone()).or_insert(0);
                            *cnt = cnt.saturating_add(1);
                            eprintln!(
                                "[RetaimAI bot-service] accept {} failed (#{cnt}): {e}",
                                inv.id
                            );
                            if *cnt >= MAX_TRANSIENT_INV_RETRIES {
                                retries.remove(&inv.id);
                                seen.insert(inv.id);
                            }
                            continue;
                        }
                    };

                    let room_id = inv.room_id;
                    let player_id_w = accept.player_id.clone();
                    let client = match ServerBotClient::from_bot_session(
                        &cli.server_url,
                        room_id,
                        accept.player_id,
                        accept.access_token,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            eprintln!(
                                "[RetaimAI bot-service] room #{room_id} client init failed: {e}"
                            );
                            continue;
                        }
                    };

                    match_seq += 1;
                    let my_seq = match_seq;
                    let infer_opt = match evaluator {
                        BotEvaluator::Neural(ref c) => Some(c.clone()),
                        BotEvaluator::Heuristic => None,
                    };
                    let guard = ActiveRoomGuard::acquire(
                        Arc::clone(&active_matches),
                        Arc::clone(&max_rooms_state),
                        infer_opt,
                        Arc::clone(&api_client),
                        Arc::clone(&dynamic_state),
                        Arc::clone(&shutdown),
                    );
                    let eval_w = evaluator.clone();
                    let sd_w = Arc::clone(&shutdown);
                    let server_url_w = cli.server_url.clone();
                    let ckpt_w = cli.checkpoint.clone();
                    let arch_w = ckpt_arch.clone();
                    let tag_w = cli.tag.clone();
                    let matches_dir_w = matches_dir.clone();
                    let base_search_w = cli.base_search_cfg.clone();
                    let bot_name_w = format!("retaim-bot-{}", cli.bot_id);
                    let bot_id_w = cli.bot_id;
                    let koth_mgr_w = koth_mgr.clone();
                    let dyn_state_w = Arc::clone(&dynamic_state);
                    let api_w = Arc::clone(&api_client);
                    let active_w = Arc::clone(&active_matches);
                    let max_rooms_w = Arc::clone(&max_rooms_state);
                    let deck_source_w = match (&koth_mgr_w, &koth_binding) {
                        (Some(mgr), Some(b)) => mgr.deck_source_for_slot(b.slot),
                        _ => deck_label.clone(),
                    };

                    let spawn_res = thread::Builder::new()
                        .name(format!("retaim-bot-room-{room_id}"))
                        .spawn(move || {
                            let _active_guard = guard;
                            let res = catch_unwind(AssertUnwindSafe(|| match eval_w {
                                BotEvaluator::Heuristic => {
                                    let outcome = client.run_match_full(
                                        |st, who, req, _| choose_heuristic_response(st, who, req),
                                        |_, _| {},
                                    );
                                    println!(
                                        "[RetaimAI bot-service] room #{room_id} done (heuristic) | winner={outcome:?} | variant={} | deck={}",
                                        variant.id, deck_label
                                    );
                                }
                                BotEvaluator::Neural(ref ic) => {
                                    let search_cfg = Some(variant.apply_to_search(base_search_w));
                                    let prefix = format!("[bot:room={room_id}:{}]", variant.id);
                                    let in_match = AtomicBool::new(false);
                                    let live_cfg = LiveRoomConfig {
                                        server_url: &server_url_w,
                                        room_id: Some(room_id),
                                        name: &bot_name_w,
                                        deck: &deck,
                                        search_cfg,
                                        checkpoint: ckpt_w.as_deref(),
                                        checkpoint_arch: arch_w.as_deref(),
                                        checkpoint_update: None,
                                        deck_source: Some(&deck_source_w),
                                        tag: Some(&tag_w),
                                        is_private: false,
                                        log_dir: matches_dir_w.as_deref(),
                                        match_no: my_seq,
                                        log_prefix: Some(&prefix),
                                    };
                                    let outcome = run_live_client_match(
                                        ic,
                                        client,
                                        &live_cfg,
                                        &in_match,
                                        &sd_w.stopping,
                                        || {},
                                    );
                                    println!(
                                        "[RetaimAI bot-service] room #{room_id} done | outcome={} | variant={} | deck={} | rpcs={} | round={:?} | err={:?}",
                                        outcome.outcome,
                                        variant.id,
                                        deck_label,
                                        outcome.rpc_count,
                                        outcome.final_round,
                                        outcome.error
                                    );
                                    if let Some(ref mgr) = koth_mgr_w
                                        && let Some(ref binding) = koth_binding
                                    {
                                        let ctx = KothSettleContext {
                                            binding,
                                            variant_id: &variant.id,
                                            player_id: &player_id_w,
                                            bot_id: bot_id_w,
                                            outcome: &outcome,
                                            checkpoint: ckpt_w.as_deref(),
                                            arch: arch_w.as_deref(),
                                            tag: &tag_w,
                                        };
                                        if mgr.settle_match(&ctx, &dyn_state_w) {
                                            spawn_hash_only_poll_wake(
                                                &api_w,
                                                &dyn_state_w,
                                                &active_w,
                                                &max_rooms_w,
                                                &sd_w,
                                            );
                                        }
                                    }
                                }
                            }));
                            if res.is_err() {
                                eprintln!(
                                    "[RetaimAI bot-service] PANIC in room #{room_id} worker (slot reclaimed)"
                                );
                            }
                            let _ = std::io::stdout().flush();
                        });

                    match spawn_res {
                        Ok(jh) => workers.push(jh),
                        Err(e) => {
                            eprintln!(
                                "[RetaimAI bot-service] failed to spawn worker for room #{room_id}: {e}"
                            );
                        }
                    }
                }

                // Prevent any 0ms busy-loop if the server returned pending invitations we could not settle.
                if saw_invitations
                    && (!settled_any || had_transient_inv_err)
                    && !shutdown.is_stopping()
                {
                    shutdown.sleep_interruptible(PENDING_NO_PROGRESS_SLEEP);
                }
            }
            Ok(PollOutcome::ResubmitConfig) => {
                dynamic_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear_confirmed_hash();
                continue;
            }
            Ok(PollOutcome::Unauthorized) => {
                eprintln!(
                    "[RetaimAI bot-service] HTTP 401 from poll endpoint — check --bot-id and API key (draining active matches)"
                );
                skip_shutdown_kick.store(true, Ordering::SeqCst);
                exit_code = 1;
                shutdown.trigger();
                break;
            }
            Ok(PollOutcome::BadRequest(msg)) => {
                eprintln!(
                    "[RetaimAI bot-service] HTTP 400 from poll endpoint — invalid BotConfig: {msg} (draining active matches)"
                );
                skip_shutdown_kick.store(true, Ordering::SeqCst);
                exit_code = 1;
                shutdown.trigger();
                break;
            }
            Err(e) => {
                consecutive_errs += 1;
                if consecutive_errs >= 2 {
                    dynamic_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear_confirmed_hash();
                }
                let delay_s = BACKOFF_SECS[(consecutive_errs - 1).min(BACKOFF_SECS.len() - 1)];
                eprintln!(
                    "[RetaimAI bot-service] poll error (#{consecutive_errs}): {e}; retrying in {delay_s}s"
                );
                shutdown.sleep_interruptible(Duration::from_secs(delay_s));
            }
        }
    }

    // Ensure the server knows we stopped polling BEFORE releasing handover locks so the incoming
    // Blue-Green instance cleanly takes over `/poll` with zero race or downtime.
    let kicked_jh = kick_down_handle
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(jh) = kicked_jh {
        let _ = jh.join();
    } else if !skip_shutdown_kick.load(Ordering::SeqCst) {
        let (cfg, hash_opt) = {
            let g = dynamic_state.lock().unwrap_or_else(|e| e.into_inner());
            (g.current.config.clone(), g.current_confirmed_hash())
        };
        api_client.kick_poll_state(false, hash_opt.as_deref(), &cfg);
    }

    // Release poll & KOTH slot locks NOW so `green`/`blue` can immediately accept new rooms
    // while our active match workers finish and settle through `koth_state.lock`.
    drop(poll_lock_opt);
    if let Some(ref mgr) = koth_mgr {
        mgr.release_slot_locks();
    }
    if let Some(wjh) = watcher_jh {
        let _ = wjh.join();
    }

    if !workers.is_empty() {
        println!(
            "[RetaimAI bot-service] Released poll & KOTH handover locks; draining {} active match worker(s)...",
            workers.len()
        );
        let _ = std::io::stdout().flush();
        for jh in workers {
            let _ = jh.join();
        }
    }
    println!("[RetaimAI bot-service] Exited cleanly (code={exit_code}).");
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_variants_default_and_custom_and_rejects_dups() {
        let defs = default_variants();
        assert_eq!(defs.len(), 3);
        assert_eq!(defs[0].id, "fast");
        assert_eq!(defs[1].id, "standard");
        assert_eq!(defs[2].id, "master");

        let custom = parse_variants_spec("lite:轻量:4:8:10,pro:进阶:24:96:20").unwrap();
        assert_eq!(custom.len(), 2);
        assert_eq!(custom[1].worlds, 24);
        assert_eq!(custom[1].sims, 96);
        assert_eq!(custom[1].max_actions, 20);

        assert!(parse_variants_spec("a:A:4:8:10,a:Dup:4:8:10").is_err());
        assert!(parse_variants_spec("bad:spec").is_err());
        assert!(parse_variants_spec("zero:Z:0:8:10").is_err());
    }

    #[test]
    fn cli_rejects_overridden_search_budget_flags() {
        for flag in ["--search-worlds", "--search-sims", "--search-max-actions"] {
            let args = vec![
                "--bot-id".to_string(),
                "1".to_string(),
                "--api-key".to_string(),
                "sk-pio-test".to_string(),
                "--heuristic".to_string(),
                flag.to_string(),
                "8".to_string(),
            ];
            let err = parse_cli(&args).err().expect("should reject flag");
            assert!(err.contains("--variants"), "unexpected err: {err}");
        }
    }

    #[test]
    fn build_preset_decks_emits_valid_68char_share_codes_and_rejects_illegal() {
        let presets =
            build_preset_decks(Some("meta"), &[], true).expect("meta pool encodes cleanly");
        assert!(!presets.is_empty());
        for p in &presets {
            assert_eq!(p.code.len(), 68);
            assert!(validate_share_code_deck(&p.code, "test").is_ok());
            assert!(validate_share_code_deck(&format!("  {} \n", p.code), "trim").is_ok());
        }

        // Duplicate character deck must fail `verify_deck_parts` even if IDs exist.
        let (_, cards) = decode_share_code(&REGISTRY_V2, &presets[0].code).unwrap();
        let dup_chars = [1114u32, 1114, 1711];
        let dup_code = encode_share_code(&dup_chars, &cards).unwrap();
        assert!(validate_share_code_deck(&dup_code, "dup").is_err());
    }

    #[test]
    fn resolve_invitation_deck_handles_preset_custom_and_rejections() {
        let presets = build_preset_decks(Some("meta"), &[], true).unwrap();
        let first_id = presets[0].id.clone();
        let first_code = presets[0].code.clone();

        let cfg_allow = BotConfig {
            profile_ids: vec![DEFAULT_PROFILE_ID.to_string()],
            variants: vec![BotVariantConfig {
                id: "standard".to_string(),
                name: "标准".to_string(),
            }],
            preset_decks: presets,
            accept_custom_deck: true,
        };
        let (p_deck, p_lbl) = resolve_invitation_deck(
            &BotDeckRequest::Preset {
                preset_id: first_id,
            },
            &cfg_allow,
        )
        .unwrap();
        assert_eq!(p_deck.characters.len(), 3);
        assert_eq!(p_deck.cards.len(), 30);
        assert!(!p_lbl.is_empty());

        let (c_deck, c_lbl) = resolve_invitation_deck(
            &BotDeckRequest::Custom {
                code: first_code.clone(),
            },
            &cfg_allow,
        )
        .unwrap();
        assert_eq!(c_deck.characters, p_deck.characters);
        assert_eq!(c_lbl, "custom-deck");

        assert!(
            resolve_invitation_deck(
                &BotDeckRequest::Preset {
                    preset_id: "missing".to_string()
                },
                &cfg_allow
            )
            .is_err()
        );

        let cfg_deny = BotConfig {
            accept_custom_deck: false,
            ..cfg_allow
        };
        assert!(
            resolve_invitation_deck(&BotDeckRequest::Custom { code: first_code }, &cfg_deny)
                .is_err()
        );
    }

    fn test_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "retaim_bot_koth_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_test_gamelog(
        deck_bot: &retaim_core::deck_pool::OwnedDeckSpec,
        deck_opp: &retaim_core::deck_pool::OwnedDeckSpec,
        winner: usize,
        round: i64,
        opp_hp: i64,
    ) -> String {
        let mut store: Vec<serde_json::Value> = Vec::new();
        let mut push = |v: serde_json::Value| -> serde_json::Value {
            let idx = store.len();
            store.push(v);
            json!({ "$": idx })
        };
        let make_player = |push: &mut dyn FnMut(serde_json::Value) -> serde_json::Value,
                           chars: &[u32; 3],
                           cards: &[u32; 30],
                           hp: i64|
         -> serde_json::Value {
            let c_refs: Vec<serde_json::Value> = chars
                .iter()
                .map(|&id| {
                    let def = push(json!({ "$$": "characters", "id": id }));
                    let vars = push(json!({
                        "alive": if hp > 0 { 1 } else { 0 },
                        "health": hp,
                        "maxHealth": 10
                    }));
                    push(json!({ "definition": def, "variables": vars }))
                })
                .collect();
            let p_refs: Vec<serde_json::Value> = cards
                .iter()
                .map(|&id| push(json!({ "$$": "entities", "id": id })))
                .collect();
            let c_arr = push(serde_json::Value::Array(c_refs));
            let p_arr = push(serde_json::Value::Array(p_refs));
            push(json!({ "characters": c_arr, "initialPile": p_arr }))
        };
        let p0 = make_player(&mut push, &deck_bot.characters, &deck_bot.cards, 10);
        let p1 = make_player(&mut push, &deck_opp.characters, &deck_opp.cards, opp_hp);
        let players_arr = push(serde_json::Value::Array(vec![p0, p1]));
        json!({
            "v": "7.3.0",
            "m": {
                "players": [
                    { "who": 0, "kind": "bot", "id": "bot-me-1", "name": "RenamedBot", "botId": 4 },
                    { "who": 1, "kind": "user", "id": "usr-opp-1", "name": "Challenger" }
                ]
            },
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": round,
                    "round": round,
                    "winner": winner,
                    "players": players_arr
                }
            }]
        })
        .to_string()
    }

    fn make_live_outcome(
        room_id: i64,
        outcome: crate::MatchOutcome,
        final_round: i32,
        rpc_count: usize,
        opp_alive_chars: usize,
        game_log_json: String,
    ) -> LiveMatchOutcome {
        LiveMatchOutcome {
            room_id: Some(room_id),
            outcome,
            my_who: Some(0),
            rpc_count,
            final_round: Some(final_round),
            opp_alive_chars: Some(opp_alive_chars),
            saw_conflict_409: false,
            was_in_match: true,
            exit_ok: true,
            game_log_path: Some(PathBuf::from(format!("match_room{room_id}.json"))),
            game_log_json: Some(game_log_json),
            error: None,
        }
    }

    #[test]
    fn emoji_names_and_content_hash_preset_ids() {
        assert_eq!(format_koth_preset_name(1, 0, false), "#1 ⚔\u{FE0F}");
        assert_eq!(format_koth_preset_name(3, 0, true), "#3 ⚔\u{FE0F} ⚡");
        assert_eq!(format_koth_preset_name(2, 1, false), "#2 🔥1");
        assert_eq!(format_koth_preset_name(4, 2, true), "#4 🔥2 ⚡");
        assert_eq!(format_koth_preset_name(5, 3, false), "#5 🏆3");
        assert_eq!(format_koth_preset_name(6, 5, false), "#6 🏆5");
        assert_eq!(format_koth_preset_name(7, 6, false), "#7 👑6");
        assert_eq!(format_koth_preset_name(8, 9, true), "#8 👑9 ⚡");
        assert_eq!(format_koth_preset_name(10, 12, true), "#10 🔥👑12 ⚡");

        let pool = DeckPool::builtin_v73();
        let c0 = encode_share_code(&pool.decks[0].characters, &pool.decks[0].cards).unwrap();
        let c1 = encode_share_code(&pool.decks[1].characters, &pool.decks[1].cards).unwrap();
        let id0a = koth_preset_id(1, &c0);
        let id0b = koth_preset_id(1, &format!(" {c0} "));
        let id1 = koth_preset_id(1, &c1);
        assert_eq!(id0a, id0b);
        assert_ne!(id0a, id1);
        assert!(id0a.starts_with("koth-1@"));
        assert_eq!(id0a.len(), "koth-1@".len() + 8);
    }

    #[test]
    fn dynamic_bot_state_history_ttl_and_sent_version_guard() {
        let pool = DeckPool::builtin_v73();
        let c0 = encode_share_code(&pool.decks[0].characters, &pool.decks[0].cards).unwrap();
        let c1 = encode_share_code(&pool.decks[1].characters, &pool.decks[1].cards).unwrap();
        let id0 = koth_preset_id(1, &c0);
        let id1 = koth_preset_id(1, &c1);
        let mk_cfg = |id: &str, name: &str, code: &str| BotConfig {
            profile_ids: vec![DEFAULT_PROFILE_ID.to_string()],
            variants: vec![BotVariantConfig {
                id: "master".to_string(),
                name: "大师".to_string(),
            }],
            preset_decks: vec![BotPresetDeckConfig {
                id: id.to_string(),
                name: Some(name.to_string()),
                code: code.to_string(),
            }],
            accept_custom_deck: true,
        };
        let mut b0 = HashMap::new();
        b0.insert(
            id0.clone(),
            KothMatchBinding {
                slot: 1,
                played_share_code: c0.clone(),
            },
        );
        let mut st = DynamicBotState::new(mk_cfg(&id0, "#1 ⚔\u{FE0F}", &c0), b0);
        let (v0, snap0, h0) = st.poll_plan();
        assert_eq!(v0, 0);
        assert!(h0.is_none());

        // Simulate v1 committing while v0 poll is still in flight.
        let mut b1 = HashMap::new();
        b1.insert(
            id1.clone(),
            KothMatchBinding {
                slot: 1,
                played_share_code: c1.clone(),
            },
        );
        let v1 = st.publish_config(mk_cfg(&id1, "#1 ⚔\u{FE0F}", &c1), b1);
        assert_eq!(v1, 1);

        let now = Instant::now();
        // Late v0 response MUST be recorded in history, yet MUST NOT set confirmed_hash for v1.
        st.record_server_hash(now, "hash-v0".to_string(), v0, snap0);
        assert!(st.current_confirmed_hash().is_none());
        let old = st.snapshot_for_hash("hash-v0").expect("v0 cached");
        assert_eq!(old.config.preset_decks[0].code, c0);
        assert_eq!(old.koth_bindings[&id0].played_share_code, c0);

        // Now v1 response arrives and confirms hash-v1.
        let (pv1, snap1, ph1) = st.poll_plan();
        assert_eq!(pv1, 1);
        assert!(ph1.is_none());
        st.record_server_hash(now, "hash-v1".to_string(), pv1, snap1);
        assert_eq!(st.current_confirmed_hash().as_deref(), Some("hash-v1"));

        // TTL eviction clears entries older than CONFIG_HISTORY_TTL on next record.
        let later = now + CONFIG_HISTORY_TTL + Duration::from_secs(1);
        st.record_server_hash(later, "hash-v1".to_string(), pv1, st.current.clone());
        assert!(st.snapshot_for_hash("hash-v0").is_none());
        assert!(st.snapshot_for_hash("hash-v1").is_some());
    }

    #[test]
    fn koth_manager_concurrent_settlement_variant_gate_forfeit_and_forge_dedup() {
        let dir = test_temp_dir("mgr");
        let pool = DeckPool::builtin_v73();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let d2 = &pool.decks[2];
        let d3 = &pool.decks[3];
        let c0 = encode_share_code(&d0.characters, &d0.cards).unwrap();
        let c1 = encode_share_code(&d1.characters, &d1.cards).unwrap();
        let c3 = encode_share_code(&d3.characters, &d3.cards).unwrap();

        let forge_path = dir.join("forge.toml");
        fs::write(
            &forge_path,
            format!("[[deck]]\nname = \"ForgeTest\"\nshare_code = \"{c3}\"\n"),
        )
        .unwrap();

        // Seed slot 1 with d0, slot 2 with d1 so a d1 challenger into slot 1 triggers forge dedup.
        for (slot, code) in [(1usize, &c0), (2usize, &c1)] {
            koth_core::write_slot_deck_atomic(
                &dir.join(format!("slot{slot}_deck.json")),
                &SlotDeckConfig {
                    share_code: code.clone(),
                    label: Some(format!("seed-{slot}")),
                    win_streak: 0,
                    deck_source: "seed".to_string(),
                    deck_age_matches: 0,
                    parent_room_id: None,
                    source_room: None,
                    source_opp: None,
                    updated_at: None,
                },
            )
            .unwrap();
        }

        let mut eligible = HashSet::new();
        eligible.insert("master".to_string());
        let (mgr, init_cfg, init_bindings) = KothManager::init(
            KothInitConfig {
                koth_dir: dir.clone(),
                slots: vec![1, 2],
                eligible_variants: eligible,
                sort: KothSort::Streak,
                seed_deck: None,
                forge_decks: Some(forge_path),
                max_dup_trios: 1,
                refresh_stale_forge: false,
                names_json: None,
                share_id_json: None,
                profile_ids: vec![DEFAULT_PROFILE_ID.to_string()],
                variants: vec![
                    BotVariantConfig {
                        id: "master".to_string(),
                        name: "大师".to_string(),
                    },
                    BotVariantConfig {
                        id: "fast".to_string(),
                        name: "极速".to_string(),
                    },
                ],
                static_presets: Vec::new(),
                accept_custom_deck: true,
            },
            None,
        )
        .unwrap();
        assert_eq!(init_cfg.preset_decks.len(), 2);
        let dyn_state = Mutex::new(DynamicBotState::new(init_cfg, init_bindings));
        let binding_s1_c0 = KothMatchBinding {
            slot: 1,
            played_share_code: c0.clone(),
        };

        // 1. Ineligible variant (`fast`) leaves slot 1 untouched.
        let win_log = make_test_gamelog(d0, d2, 0, 3, 0);
        let fast_out = make_live_outcome(101, crate::MatchOutcome::Win, 3, 20, 0, win_log.clone());
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c0,
                variant_id: "fast",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &fast_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        assert_eq!(
            koth_core::read_slot_deck(&dir.join("slot1_deck.json"))
                .unwrap()
                .win_streak,
            0
        );

        // 2. Instant forfeit with keep_forfeit=true leaves slot 1 untouched.
        let forfeit_log = make_test_gamelog(d0, d2, 0, 1, 10);
        let forfeit_out = make_live_outcome(102, crate::MatchOutcome::Win, 1, 4, 3, forfeit_log);
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c0,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &forfeit_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        assert_eq!(
            koth_core::read_slot_deck(&dir.join("slot1_deck.json"))
                .unwrap()
                .win_streak,
            0
        );

        // 3. Real win on `master`: streak -> 1, slot 1 sorts first with 🔥1.
        let win_out = make_live_outcome(103, crate::MatchOutcome::Win, 3, 25, 0, win_log);
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c0,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &win_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        assert_eq!(
            koth_core::read_slot_deck(&dir.join("slot1_deck.json"))
                .unwrap()
                .win_streak,
            1
        );
        {
            let g = dyn_state.lock().unwrap();
            assert_eq!(
                g.current.config.preset_decks[0].name.as_deref(),
                Some("#1 🔥1")
            );
        }

        // 4. Loss to d1 (which already occupies slot 2) -> forge dedup substitutes d3 (⚡)!
        let loss_dup_log = make_test_gamelog(d0, d1, 1, 4, 8);
        let loss_out = make_live_outcome(104, crate::MatchOutcome::Loss, 4, 30, 3, loss_dup_log);
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c0,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &loss_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        let after_swap = koth_core::read_slot_deck(&dir.join("slot1_deck.json")).unwrap();
        assert_eq!(after_swap.share_code, c3);
        assert_eq!(after_swap.deck_source, "forge");
        assert_eq!(after_swap.win_streak, 0);
        {
            let g = dyn_state.lock().unwrap();
            let p1 = g
                .current
                .config
                .preset_decks
                .iter()
                .find(|p| p.code == c3)
                .expect("forge deck published");
            assert_eq!(p1.name.as_deref(), Some("#1 ⚔\u{FE0F} ⚡"));
        }

        // 5. Stale concurrent loss/win referencing old c0 MUST NOT clobber or inflate c3.
        let stale_loss_log = make_test_gamelog(d0, d2, 1, 3, 7);
        let stale_loss_out =
            make_live_outcome(105, crate::MatchOutcome::Loss, 3, 25, 3, stale_loss_log);
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c0,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &stale_loss_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        let stale_check = koth_core::read_slot_deck(&dir.join("slot1_deck.json")).unwrap();
        assert_eq!(stale_check.share_code, c3);
        assert_eq!(stale_check.win_streak, 0);

        // 6. Invalid challenger deck (duplicate char IDs) aborts swap safely.
        let mut bad_deck = d2.clone();
        bad_deck.characters[1] = bad_deck.characters[0];
        let bad_loss_log = make_test_gamelog(&d3.clone(), &bad_deck, 1, 3, 7);
        let bad_loss_out =
            make_live_outcome(106, crate::MatchOutcome::Loss, 3, 25, 3, bad_loss_log);
        let binding_s1_c3 = KothMatchBinding {
            slot: 1,
            played_share_code: c3.clone(),
        };
        mgr.settle_match(
            &KothSettleContext {
                binding: &binding_s1_c3,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &bad_loss_out,
                checkpoint: None,
                arch: None,
                tag: "test",
            },
            &dyn_state,
        );
        assert_eq!(
            koth_core::read_slot_deck(&dir.join("slot1_deck.json"))
                .unwrap()
                .share_code,
            c3
        );

        let stolen_text = fs::read_to_string(dir.join("stolen_decks.jsonl")).unwrap();
        assert!(stolen_text.contains("\"stale_gen_ignored\""));
        assert!(stolen_text.contains("\"variant_id\":\"master\""));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_koth_validation_and_defaults() {
        let base = |extra: &[&str]| {
            let mut v = vec![
                "--bot-id".to_string(),
                "4".to_string(),
                "--api-key".to_string(),
                "sk-pio-test".to_string(),
                "--checkpoint".to_string(),
                "dummy.safetensors".to_string(),
                "--koth-slots".to_string(),
                "1..4".to_string(),
            ];
            for e in extra {
                v.push((*e).to_string());
            }
            v
        };
        assert!(parse_cli(&base(&["--no-match-logs"])).is_err());
        assert!(parse_cli(&base(&["--heuristic"])).is_err());
        assert!(parse_cli(&base(&["--koth-variants", "nonexistent"])).is_err());
        assert!(parse_cli(&base(&["--koth-sort", "random"])).is_err());

        // Stray KOTH flags without `--koth-slots` must fail closed.
        assert!(
            parse_cli(&[
                "--bot-id".to_string(),
                "4".to_string(),
                "--api-key".to_string(),
                "sk-pio-test".to_string(),
                "--checkpoint".to_string(),
                "dummy.safetensors".to_string(),
                "--koth-sort".to_string(),
                "slot".to_string(),
            ])
            .is_err()
        );
        // Removed instant-forfeit override flags must be rejected.
        assert!(parse_cli(&base(&["--swap-forfeit"])).is_err());

        let ok = parse_cli(&base(&["--koth-variants", "master", "--koth-sort", "slot"]))
            .expect("valid koth cli");
        assert_eq!(ok.koth_slots, Some(vec![1, 2, 3, 4]));
        assert!(ok.preset_decks.is_empty());
        assert_eq!(ok.koth_sort, KothSort::Slot);
        assert_eq!(
            ok.koth_variants.as_ref().map(|s| s.contains("master")),
            Some(true)
        );
    }

    #[test]
    fn blue_green_handover_poll_lock_and_koth_disk_sync() {
        let dir = test_temp_dir("bg_handover");
        let pool = DeckPool::builtin_v73();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let c0 = encode_share_code(&d0.characters, &d0.cards).unwrap();

        koth_core::write_slot_deck_atomic(
            &dir.join("slot1_deck.json"),
            &SlotDeckConfig {
                share_code: c0.clone(),
                label: Some("seed-1".to_string()),
                win_streak: 0,
                deck_source: "seed".to_string(),
                deck_age_matches: 0,
                parent_room_id: None,
                source_room: None,
                source_opp: None,
                updated_at: None,
            },
        )
        .unwrap();

        let mk_init = || {
            let mut eligible = HashSet::new();
            eligible.insert("master".to_string());
            KothInitConfig {
                koth_dir: dir.clone(),
                slots: vec![1],
                eligible_variants: eligible,
                sort: KothSort::Streak,
                seed_deck: None,
                forge_decks: None,
                max_dup_trios: 0,
                refresh_stale_forge: false,
                names_json: None,
                share_id_json: None,
                profile_ids: vec![DEFAULT_PROFILE_ID.to_string()],
                variants: vec![BotVariantConfig {
                    id: "master".to_string(),
                    name: "超大杯".to_string(),
                }],
                static_presets: Vec::new(),
                accept_custom_deck: true,
            }
        };

        // 1. Poll lock wait succeeds once outgoing holder drops the flock.
        let sd = Arc::new(ShutdownSignal::new());
        let held = acquire_poll_lock_with_wait(&dir, &sd, Duration::from_secs(2))
            .unwrap()
            .expect("acquired");
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(250));
            drop(held);
        });
        let taken = acquire_poll_lock_with_wait(&dir, &sd, Duration::from_secs(5))
            .unwrap()
            .expect("acquired after release");
        releaser.join().unwrap();
        drop(taken);

        // 2. Blue releases slot locks while draining; Green starts immediately and syncs Blue's win.
        let (blue_mgr, blue_cfg, blue_bindings) = KothManager::init(mk_init(), None).unwrap();
        let blue_state = Mutex::new(DynamicBotState::new(blue_cfg, blue_bindings));
        blue_mgr.release_slot_locks();

        let (green_mgr, green_cfg, green_bindings) = KothManager::init(mk_init(), None).unwrap();
        let green_state = Mutex::new(DynamicBotState::new(green_cfg, green_bindings));
        assert_eq!(
            green_state.lock().unwrap().current.config.preset_decks[0]
                .name
                .as_deref(),
            Some("#1 ⚔\u{FE0F}")
        );

        // Draining Blue settles a win on disk (ensure mtime advances on coarse FS).
        thread::sleep(Duration::from_millis(20));
        let win_log = make_test_gamelog(d0, d1, 0, 3, 0);
        let win_out = make_live_outcome(201, crate::MatchOutcome::Win, 3, 20, 0, win_log);
        let binding = KothMatchBinding {
            slot: 1,
            played_share_code: c0,
        };
        blue_mgr.settle_match(
            &KothSettleContext {
                binding: &binding,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &win_out,
                checkpoint: None,
                arch: None,
                tag: "blue",
            },
            &blue_state,
        );

        green_mgr.sync_from_disk_if_changed(&green_state);
        let g = green_state.lock().unwrap();
        assert_eq!(g.config_version, 1);
        assert_eq!(
            g.current.config.preset_decks[0].name.as_deref(),
            Some("#1 🔥1")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_config_hot_reload_last_server_hash_and_checkpoint_basename() {
        let dir = test_temp_dir("live_cfg");
        let pool = DeckPool::builtin_v73();
        let d0 = &pool.decks[0];
        let d1 = &pool.decks[1];
        let c0 = encode_share_code(&d0.characters, &d0.cards).unwrap();
        let c1 = encode_share_code(&d1.characters, &d1.cards).unwrap();

        for (slot, code, streak) in [(1usize, &c0, 0u32), (2usize, &c1, 3u32)] {
            koth_core::write_slot_deck_atomic(
                &dir.join(format!("slot{slot}_deck.json")),
                &SlotDeckConfig {
                    share_code: code.clone(),
                    label: Some(format!("seed-{slot}")),
                    win_streak: streak,
                    deck_source: "seed".to_string(),
                    deck_age_matches: 0,
                    parent_room_id: None,
                    source_room: None,
                    source_opp: None,
                    updated_at: None,
                },
            )
            .unwrap();
        }

        let mut eligible = HashSet::new();
        eligible.insert("master".to_string());
        let init_vars = vec![VariantSpec {
            id: "master".to_string(),
            name: "超大杯".to_string(),
            worlds: 32,
            sims: 192,
            max_actions: 24,
        }];
        let (mgr, cfg, bindings) = KothManager::init(
            KothInitConfig {
                koth_dir: dir.clone(),
                slots: vec![1, 2],
                eligible_variants: eligible,
                sort: KothSort::Slot,
                seed_deck: None,
                forge_decks: None,
                max_dup_trios: 2,
                refresh_stale_forge: false,
                names_json: None,
                share_id_json: None,
                profile_ids: vec![DEFAULT_PROFILE_ID.to_string()],
                variants: init_vars.iter().map(VariantSpec::to_wire).collect(),
                static_presets: Vec::new(),
                accept_custom_deck: true,
            },
            None,
        )
        .unwrap();
        let dyn_state = Mutex::new(DynamicBotState::new(cfg, bindings));
        let vars_state = Mutex::new(init_vars);
        let max_rooms_state = AtomicUsize::new(10);

        // `last_server_hash` persists across `publish_config` while `current_confirmed_hash` clears.
        {
            let mut g = dyn_state.lock().unwrap();
            let (sv, snap, _) = g.poll_plan();
            g.record_server_hash(Instant::now(), "srv-hash-1".to_string(), sv, snap);
            assert_eq!(g.current_confirmed_hash().as_deref(), Some("srv-hash-1"));
            assert_eq!(g.last_server_hash().as_deref(), Some("srv-hash-1"));
        }

        // Valid live reload switches sort `slot -> streak`, renames variants, updates max_rooms & policies.
        let active_matches = AtomicUsize::new(6);
        let valid_json = json!({
            "variants": [
                { "id": "master", "name": "🏆 超大杯 Venti · 打擂 KOTH", "worlds": 32, "sims": 192, "max_actions": 24 },
                { "id": "fast", "name": "⚡ 中杯 Tall · 极速 Fast", "worlds": 8, "sims": 16, "max_actions": 12 }
            ],
            "koth_sort": "streak",
            "koth_variants": ["master"],
            "accept_custom_deck": true,
            "max_rooms": 6,
            "max_dup_trios": 1
        })
        .to_string();
        assert!(
            apply_live_config_json(
                &valid_json,
                &vars_state,
                &max_rooms_state,
                &active_matches,
                Some(&mgr),
                &dyn_state,
            )
            .unwrap()
        );
        assert_eq!(max_rooms_state.load(Ordering::SeqCst), 6);
        assert_eq!(vars_state.lock().unwrap().len(), 2);
        // Raising `max_rooms` from 6 -> 8 while `active_matches == 6` crosses capacity -> must wake!
        assert!(
            apply_live_config_json(
                r#"{ "max_rooms": 8 }"#,
                &vars_state,
                &max_rooms_state,
                &active_matches,
                Some(&mgr),
                &dyn_state,
            )
            .unwrap()
        );
        // Raising `max_rooms` 8 -> 10 while already below capacity -> no wake needed.
        assert!(
            !apply_live_config_json(
                r#"{ "max_rooms": 10 }"#,
                &vars_state,
                &max_rooms_state,
                &active_matches,
                Some(&mgr),
                &dyn_state,
            )
            .unwrap()
        );
        assert_eq!(max_rooms_state.load(Ordering::SeqCst), 10);
        {
            let g = dyn_state.lock().unwrap();
            assert_eq!(g.config_version, 1);
            assert!(g.current_confirmed_hash().is_none());
            assert_eq!(g.last_server_hash().as_deref(), Some("srv-hash-1"));
            // Streak sort puts slot #2 (streak=3) before slot #1 (streak=0).
            assert_eq!(
                g.current.config.preset_decks[0].name.as_deref(),
                Some("#2 🏆3")
            );
            assert_eq!(
                g.current.config.variants[0].name,
                "🏆 超大杯 Venti · 打擂 KOTH"
            );
        }

        // Fail-closed rejections leave state completely untouched (incl. removed `keep_forfeit`).
        for bad in [
            r#"{ invalid json"#,
            r#"{ "unknown_typo_field": 123 }"#,
            r#"{ "keep_forfeit": false }"#,
            r#"{ "max_rooms": 0 }"#,
            r#"{ "koth_sort": "bogus" }"#,
            r#"{ "koth_variants": ["missing"] }"#,
            r#"{ "variants": [{ "id": "a", "name": "A", "worlds": 4, "sims": 8, "max_actions": 8 }, { "id": "a", "name": "Dup", "worlds": 4, "sims": 8, "max_actions": 8 }] }"#,
        ] {
            assert!(
                apply_live_config_json(
                    bad,
                    &vars_state,
                    &max_rooms_state,
                    &active_matches,
                    Some(&mgr),
                    &dyn_state,
                )
                .is_err(),
                "expected rejection for {bad}"
            );
        }
        assert_eq!(max_rooms_state.load(Ordering::SeqCst), 10);
        assert_eq!(dyn_state.lock().unwrap().config_version, 1);

        // Basename-only checkpoint written to `stolen_decks.jsonl` (no absolute host path).
        let win_log = make_test_gamelog(d0, d1, 0, 3, 0);
        let win_out = make_live_outcome(301, crate::MatchOutcome::Win, 3, 20, 0, win_log);
        let binding = KothMatchBinding {
            slot: 1,
            played_share_code: c0,
        };
        assert!(mgr.settle_match(
            &KothSettleContext {
                binding: &binding,
                variant_id: "master",
                player_id: "bot-me-1",
                bot_id: 4,
                outcome: &win_out,
                checkpoint: Some(
                    "/Users/someone/secret/checkpoints/v12_final_s2_u900.ema.safetensors"
                ),
                arch: Some("v9.0-gts-core"),
                tag: "v12-final",
            },
            &dyn_state,
        ));
        let stolen_text = fs::read_to_string(dir.join("stolen_decks.jsonl")).unwrap();
        assert!(stolen_text.contains("\"checkpoint\":\"v12_final_s2_u900.ema.safetensors\""));
        assert!(stolen_text.contains("\"checkpoint_upd\":900"));
        assert!(!stolen_text.contains("/Users/"));

        let _ = fs::remove_dir_all(&dir);
    }
}
