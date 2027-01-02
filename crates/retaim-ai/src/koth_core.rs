// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Shared King-of-the-Hill ("擂台") core primitives reused by both the production
// official Bot API runner (`bot_service.rs`) and the deprecated legacy guest-room
// supervisor (`koth.rs`):
// - Per-slot flock guards and atomic JSON persistence (`slot<N>_deck.json`, `stolen_decks.jsonl`)
// - Pure state-transition rules (`decide_koth_transition`, `is_instant_forfeit`)
// - DAG-bomb-safe `SerializedLog` opponent deck extractor (`extract_opponent_deck_from_gamelog_json`)
// - Cross-slot trio deduplication and AI-forged deck substitution/repair

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::verify_deck_parts;
use retaim_core::share_code::{decode_share_code, encode_raw_share_ids_clean, encode_share_code};
use serde_json::{Value, json};

use crate::civil_from_days;

pub(crate) struct SlotLockGuard {
    _file: File,
}

pub(crate) fn try_acquire_slot_lock(
    runs_dir: &Path,
    slot: usize,
) -> Result<Option<SlotLockGuard>, String> {
    let lock_path = runs_dir.join(format!("slot{slot}.lock"));
    // Never truncate or unlink the lockfile so competing processes lock the exact same inode.
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(SlotLockGuard { _file: file })),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => {
            Err(format!("failed to lock {}: {e}", lock_path.display()))
        }
    }
}

pub(crate) fn write_json_atomic(path: &Path, body: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let serialized = serde_json::to_string_pretty(body)
        .map_err(|e| format!("failed to serialize JSON for {}: {e}", path.display()))?;
    {
        let mut f = File::create(&tmp)
            .map_err(|e| format!("failed to create temp file {}: {e}", tmp.display()))?;
        f.write_all(serialized.as_bytes())
            .and_then(|()| f.write_all(b"\n"))
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("failed to write temp file {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        format!(
            "failed to rename {} -> {}: {e}",
            tmp.display(),
            path.display()
        )
    })
}

pub(crate) const DEFAULT_SHARE_ID_REL: &str =
    "vendor/genius-invokation/packages/assets-manager/src/data/share_id.json";
pub(crate) const DEFAULT_CHS_NAMES_REL: &str =
    "vendor/genius-invokation/packages/assets-manager/src/data/CHS/names.json";

const MAX_DEREF_DEPTH: usize = 64;

/// Extracted opponent initial 3+30 deck and match-end forfeit telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedDeck {
    pub opp_who: usize,
    pub opp_name: String,
    pub characters: [u32; 3],
    pub cards: [u32; 30],
    pub share_code: String,
    pub label: String,
    pub outcome: String,
    pub final_round: i64,
    pub rpc_count: usize,
    pub opp_conceded: bool,
    pub opp_alive_count: usize,
    pub opp_total_hp: i64,
    pub is_instant_forfeit: bool,
}

/// Optional hints passed from live match execution into [`extract_opponent_deck_from_gamelog_json`].
#[derive(Debug, Clone, Default)]
pub struct ExtractHints<'a> {
    pub my_who: Option<usize>,
    /// Official Bot API player ID (`"bot-..."`) for exact seat matching when `my_who` is `None`.
    pub player_id: Option<&'a str>,
    /// Official Bot API numeric `botId` for exact seat matching when `my_who` is `None`.
    pub bot_id: Option<u64>,
    pub outcome: Option<&'a str>,
    pub final_round: Option<i64>,
    pub rpc_count: Option<usize>,
    /// Live opponent alive character count at `GameEnd` (overrides pre-lethal `log[last].s` snapshot).
    pub opp_alive_chars: Option<usize>,
    pub bot_prefix: Option<&'a str>,
    pub share_id_map: Option<&'a HashMap<u32, u16>>,
    pub names_map: Option<&'a HashMap<String, String>>,
}

/// Persistent per-slot deck metadata stored in `<runs-dir>/slot<N>_deck.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotDeckConfig {
    pub share_code: String,
    pub label: Option<String>,
    pub win_streak: u32,
    pub deck_source: String,
    pub deck_age_matches: u32,
    pub parent_room_id: Option<i64>,
    pub source_room: Option<i64>,
    pub source_opp: Option<String>,
    pub updated_at: Option<String>,
}

impl SlotDeckConfig {
    fn from_json(v: &Value) -> Result<Self, String> {
        let share_code = v
            .get("share_code")
            .and_then(Value::as_str)
            .ok_or_else(|| "slot deck JSON missing string `share_code`".to_string())?
            .to_string();
        let label = v.get("label").and_then(Value::as_str).map(str::to_string);
        let win_streak = v.get("win_streak").and_then(Value::as_u64).unwrap_or(0) as u32;
        let deck_source = v
            .get("deck_source")
            .and_then(Value::as_str)
            .unwrap_or("seed")
            .to_string();
        let deck_age_matches = v
            .get("deck_age_matches")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let parent_room_id = v.get("parent_room_id").and_then(Value::as_i64);
        let source_room = v.get("source_room").and_then(Value::as_i64);
        let source_opp = v
            .get("source_opp")
            .and_then(Value::as_str)
            .map(str::to_string);
        let updated_at = v
            .get("updated_at")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(Self {
            share_code,
            label,
            win_streak,
            deck_source,
            deck_age_matches,
            parent_room_id,
            source_room,
            source_opp,
            updated_at,
        })
    }

    fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("share_code".to_string(), json!(self.share_code));
        if let Some(ref l) = self.label {
            obj.insert("label".to_string(), json!(l));
        }
        obj.insert("win_streak".to_string(), json!(self.win_streak));
        obj.insert("deck_source".to_string(), json!(self.deck_source));
        obj.insert("deck_age_matches".to_string(), json!(self.deck_age_matches));
        if let Some(p) = self.parent_room_id {
            obj.insert("parent_room_id".to_string(), json!(p));
        }
        if let Some(s) = self.source_room {
            obj.insert("source_room".to_string(), json!(s));
        }
        if let Some(ref o) = self.source_opp {
            obj.insert("source_opp".to_string(), json!(o));
        }
        if let Some(ref ts) = self.updated_at {
            obj.insert("updated_at".to_string(), json!(ts));
        }
        Value::Object(obj)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KothDecision {
    KeepForfeit,
    SwapForfeit,
    KeepWin,
    SwapLoss,
    KeepUnknown,
}

impl KothDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepForfeit => "keep_forfeit",
            Self::SwapForfeit => "swap_forfeit",
            Self::KeepWin => "keep_win",
            Self::SwapLoss => "swap_loss",
            Self::KeepUnknown => "keep_unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionOutcome {
    pub decision: KothDecision,
    pub swapped: bool,
    pub resulting_streak: u32,
    pub resulting_age: u32,
    pub persist: Option<SlotDeckConfig>,
}

pub fn decide_koth_transition(
    prev: &SlotDeckConfig,
    base_label: &str,
    extracted: &ExtractedDeck,
    room_id: i64,
    keep_forfeit: bool,
    now_iso: &str,
) -> TransitionOutcome {
    let streak = prev.win_streak;
    let prev_age = prev.deck_age_matches;
    let decision_source = if prev.deck_source.is_empty() {
        "seed".to_string()
    } else {
        prev.deck_source.clone()
    };

    if extracted.is_instant_forfeit {
        if keep_forfeit {
            TransitionOutcome {
                decision: KothDecision::KeepForfeit,
                swapped: false,
                resulting_streak: streak,
                resulting_age: prev_age,
                persist: None,
            }
        } else {
            TransitionOutcome {
                decision: KothDecision::SwapForfeit,
                swapped: true,
                resulting_streak: 0,
                resulting_age: 0,
                persist: Some(SlotDeckConfig {
                    share_code: extracted.share_code.clone(),
                    label: Some(extracted.label.clone()),
                    win_streak: 0,
                    deck_source: "stolen".to_string(),
                    deck_age_matches: 0,
                    parent_room_id: Some(room_id),
                    source_room: Some(room_id),
                    source_opp: Some(extracted.opp_name.clone()),
                    updated_at: Some(now_iso.to_string()),
                }),
            }
        }
    } else if extracted.outcome == "WIN" {
        let next_streak = streak.saturating_add(1);
        let next_age = prev_age.saturating_add(1);
        TransitionOutcome {
            decision: KothDecision::KeepWin,
            swapped: false,
            resulting_streak: next_streak,
            resulting_age: next_age,
            persist: Some(SlotDeckConfig {
                share_code: prev.share_code.clone(),
                label: Some(base_label.to_string()),
                win_streak: next_streak,
                deck_source: decision_source,
                deck_age_matches: next_age,
                parent_room_id: prev.parent_room_id,
                source_room: prev.source_room,
                source_opp: prev.source_opp.clone(),
                updated_at: Some(now_iso.to_string()),
            }),
        }
    } else if extracted.outcome == "LOSS" || extracted.outcome == "DRAW" {
        TransitionOutcome {
            decision: KothDecision::SwapLoss,
            swapped: true,
            resulting_streak: 0,
            resulting_age: 0,
            persist: Some(SlotDeckConfig {
                share_code: extracted.share_code.clone(),
                label: Some(extracted.label.clone()),
                win_streak: 0,
                deck_source: "stolen".to_string(),
                deck_age_matches: 0,
                parent_room_id: Some(room_id),
                source_room: Some(room_id),
                source_opp: Some(extracted.opp_name.clone()),
                updated_at: Some(now_iso.to_string()),
            }),
        }
    } else {
        TransitionOutcome {
            decision: KothDecision::KeepUnknown,
            swapped: false,
            resulting_streak: streak,
            resulting_age: prev_age.saturating_add(1),
            persist: None,
        }
    }
}

/// ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn iso_timestamp_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let rem = total_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

/// Strip corner/book quotes from display deck labels (e.g. `「女士」` -> `女士`).
pub fn clean_deck_label(base_label: &str) -> String {
    base_label
        .chars()
        .filter(|ch| !matches!(ch, '「' | '」' | '『' | '』'))
        .collect()
}

pub(crate) fn is_compact_koth_bot_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('#') else {
        return false;
    };
    rest.starts_with(|c: char| c.is_ascii_digit())
        && rest
            .as_bytes()
            .windows(2)
            .any(|w| w[0] == b'v' && w[1].is_ascii_digit())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ForgeDeckEntry {
    name: String,
    share_code: String,
    chars: [u32; 3],
    cards: [u32; 30],
    trio: [u32; 3],
}

#[inline]
pub(crate) fn canonical_trio(chars: &[u32; 3]) -> [u32; 3] {
    let mut t = *chars;
    t.sort_unstable();
    t
}

fn format_trio_label(
    chars: &[u32; 3],
    fallback_name: &str,
    names_map: &HashMap<String, String>,
) -> String {
    let mut parts = Vec::with_capacity(3);
    for &cid in chars {
        if let Some(name) = names_map.get(&cid.to_string())
            && !name.trim().is_empty()
        {
            parts.push(name.trim().to_string());
        }
    }
    if parts.len() == 3 {
        parts.join("/")
    } else {
        fallback_name.to_string()
    }
}

fn strip_toml_comment_line(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

/// Returns true iff `slot<N>.lock` exists and is currently held by a live KOTH slot thread/process.
fn is_slot_lock_held(runs_dir: &Path, slot: usize) -> bool {
    let lock_path = runs_dir.join(format!("slot{slot}.lock"));
    let Ok(file) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
        return false;
    };
    matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

/// Load and verify `[[deck]]` entries from a TOML forge pool, skipping malformed entries fail-safe.
fn load_forge_deck_entries(path: &Path) -> Result<Vec<ForgeDeckEntry>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read forge pool {}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_code: Option<String> = None;
    let mut in_deck = false;

    let flush =
        |out: &mut Vec<ForgeDeckEntry>, name: &mut Option<String>, code: &mut Option<String>| {
            if let Some(sc) = code.take() {
                let trimmed = sc.trim();
                let deck_name = name
                    .take()
                    .unwrap_or_else(|| format!("Forge-{}", out.len() + 1));
                if let Ok((chars, cards)) = decode_share_code(&REGISTRY_V2, trimmed)
                    && verify_deck_parts(&REGISTRY_V2, &chars, &cards).is_ok()
                {
                    out.push(ForgeDeckEntry {
                        name: deck_name,
                        share_code: trimmed.to_string(),
                        chars,
                        cards,
                        trio: canonical_trio(&chars),
                    });
                }
            }
            *name = None;
        };

    for raw_line in content.lines() {
        let line = strip_toml_comment_line(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[deck]]" {
            if in_deck {
                flush(&mut out, &mut cur_name, &mut cur_code);
            }
            in_deck = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if in_deck {
                flush(&mut out, &mut cur_name, &mut cur_code);
            }
            in_deck = false;
            continue;
        }
        if !in_deck {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').to_string();
            match key {
                "name" => cur_name = Some(val),
                "share_code" => cur_code = Some(val),
                _ => {}
            }
        }
    }
    if in_deck {
        flush(&mut out, &mut cur_name, &mut cur_code);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub(crate) struct ForgeSubOutcome {
    pub(crate) persisted: SlotDeckConfig,
    pub(crate) substituted: bool,
    pub(crate) dup_count: usize,
    pub(crate) picked_name: Option<String>,
    pub(crate) pool_warning: Option<String>,
}

/// Enumerate `candidate_slots` unioned with all `slot<N>.lock` files in `runs_dir` so disjoint
/// fleets observe each other's active trios and share codes under `forge_dedup.lock`.
fn collect_active_counts_for_dedup(
    runs_dir: &Path,
    candidate_slots: &[usize],
    self_slot: usize,
    only_live_slots: bool,
) -> (HashMap<[u32; 3], usize>, HashMap<String, usize>) {
    let mut all_slots: BTreeSet<usize> = candidate_slots
        .iter()
        .copied()
        .filter(|&s| s != self_slot)
        .collect();
    if let Ok(entries) = fs::read_dir(runs_dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if let Some(num_str) = name
                .strip_prefix("slot")
                .and_then(|s| s.strip_suffix(".lock"))
                && let Ok(other) = num_str.parse::<usize>()
                && other > 0
                && other != self_slot
            {
                all_slots.insert(other);
            }
        }
    }
    let mut active_trios: HashMap<[u32; 3], usize> = HashMap::new();
    let mut active_codes: HashMap<String, usize> = HashMap::new();
    for other in all_slots {
        if only_live_slots && !is_slot_lock_held(runs_dir, other) {
            continue;
        }
        let other_path = runs_dir.join(format!("slot{other}_deck.json"));
        if let Ok(other_cfg) = read_slot_deck(&other_path)
            && let Ok((other_chars, _)) = decode_share_code(&REGISTRY_V2, &other_cfg.share_code)
        {
            *active_trios
                .entry(canonical_trio(&other_chars))
                .or_insert(0) += 1;
            *active_codes.entry(other_cfg.share_code).or_insert(0) += 1;
        }
    }
    (active_trios, active_codes)
}

fn pick_forge_entry<'a>(
    entries: &'a [ForgeDeckEntry],
    active_trios: &HashMap<[u32; 3], usize>,
    active_codes: &HashMap<String, usize>,
    prev_trio: Option<[u32; 3]>,
    rotation_seed: usize,
    max_allowed_dup: Option<usize>,
) -> Option<&'a ForgeDeckEntry> {
    let n = entries.len();
    if n == 0 {
        return None;
    }
    let start = rotation_seed % n;
    let ordered = || (0..n).map(|offset| &entries[(start + offset) % n]);
    ordered()
        .find(|e| !active_trios.contains_key(&e.trio) && Some(e.trio) != prev_trio)
        .or_else(|| ordered().find(|e| !active_trios.contains_key(&e.trio)))
        .or_else(|| {
            ordered()
                .filter(|e| {
                    let active = active_trios.get(&e.trio).copied().unwrap_or(0);
                    max_allowed_dup.is_none_or(|cap| active < cap)
                })
                .min_by_key(|e| {
                    (
                        active_trios.get(&e.trio).copied().unwrap_or(0),
                        active_codes.get(&e.share_code).copied().unwrap_or(0),
                        usize::from(Some(e.trio) == prev_trio),
                    )
                })
        })
}

/// Atomically check cross-slot trio duplicates (filtering strictly to live flock-held slots when
/// `only_live_slots` is true) and persist `next_cfg`, substituting an unused AI-forged deck when
/// `dup_count >= max_dup_trios`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn persist_swap_with_forge_dedup(
    runs_dir: &Path,
    candidate_slots: &[usize],
    slot: usize,
    slot_deck_path: &Path,
    prev_trio: Option<[u32; 3]>,
    mut next_cfg: SlotDeckConfig,
    room_id: i64,
    forge_decks_path: Option<&Path>,
    max_dup_trios: usize,
    only_live_slots: bool,
    names_map: &HashMap<String, String>,
    forge_lock: &Mutex<()>,
) -> Result<ForgeSubOutcome, String> {
    let Some(pool_path) = forge_decks_path.filter(|_| max_dup_trios > 0) else {
        write_slot_deck_atomic(slot_deck_path, &next_cfg)?;
        return Ok(ForgeSubOutcome {
            persisted: next_cfg,
            substituted: false,
            dup_count: 0,
            picked_name: None,
            pool_warning: None,
        });
    };

    let _in_proc = forge_lock.lock().unwrap_or_else(|e| e.into_inner());
    let lock_path = runs_dir.join("forge_dedup.lock");
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
    lock_file
        .lock()
        .map_err(|e| format!("failed to lock {}: {e}", lock_path.display()))?;

    let (active_trios, active_codes) =
        collect_active_counts_for_dedup(runs_dir, candidate_slots, slot, only_live_slots);

    let cand_trio = decode_share_code(&REGISTRY_V2, &next_cfg.share_code)
        .ok()
        .map(|(c, _)| canonical_trio(&c));
    let dup_count = cand_trio
        .and_then(|t| active_trios.get(&t).copied())
        .unwrap_or(0);

    let mut substituted = false;
    let mut picked_name = None;
    let mut pool_warning = None;

    if dup_count >= max_dup_trios {
        match load_forge_deck_entries(pool_path) {
            Ok(entries) if !entries.is_empty() => {
                let cap = max_dup_trios.min(dup_count);
                let chosen = pick_forge_entry(
                    &entries,
                    &active_trios,
                    &active_codes,
                    prev_trio,
                    (room_id.unsigned_abs() as usize).wrapping_add(slot),
                    Some(cap),
                );

                if let Some(pick) = chosen {
                    next_cfg.share_code = pick.share_code.clone();
                    next_cfg.label = Some(format_trio_label(&pick.chars, &pick.name, names_map));
                    next_cfg.deck_source = "forge".to_string();
                    next_cfg.source_opp = Some(pick.name.clone());
                    substituted = true;
                    picked_name = Some(pick.name.clone());
                }
            }
            Ok(_) => {
                pool_warning = Some(format!(
                    "forge pool {} has 0 valid decks; keeping challenger deck",
                    pool_path.display()
                ));
            }
            Err(e) => {
                pool_warning = Some(format!("{e}; keeping challenger deck"));
            }
        }
    }

    write_slot_deck_atomic(slot_deck_path, &next_cfg)?;
    Ok(ForgeSubOutcome {
        persisted: next_cfg,
        substituted,
        dup_count,
        picked_name,
        pool_warning,
    })
}

/// Parse `--slots` spec (`"1..8"`, `"1..=8"`, `"1,2,3"`, or `"3"`).
pub fn parse_slots_spec(raw: &str) -> Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty --slots specification".to_string());
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let seg = part.trim();
        if seg.is_empty() {
            return Err(format!("empty segment in --slots `{raw}`"));
        }
        if let Some((start_s, end_s)) = seg.split_once("..=").or_else(|| seg.split_once("..")) {
            let start: usize = start_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid range start in --slots `{seg}`"))?;
            let end: usize = end_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid range end in --slots `{seg}`"))?;
            if start == 0 || end == 0 || start > end {
                return Err(format!(
                    "invalid range in --slots `{seg}` (must be 1..=N with start <= end)"
                ));
            }
            for s in start..=end {
                if seen.insert(s) {
                    out.push(s);
                }
            }
        } else {
            let n: usize = seg
                .parse()
                .map_err(|_| format!("invalid slot number `{seg}` in --slots"))?;
            if n == 0 {
                return Err("slot numbers must be positive integers (>= 1)".to_string());
            }
            if seen.insert(n) {
                out.push(n);
            }
        }
    }
    if out.is_empty() {
        return Err("no slots parsed from --slots".to_string());
    }
    Ok(out)
}

/// Exact instant-forfeit predicate (R0 concede, R1 <= 8 RPCs with 3 alive & >= 24 HP, or R1 0-damage).
pub fn is_instant_forfeit(
    outcome: &str,
    opp_conceded: bool,
    final_round: i64,
    rpc_count: usize,
    opp_alive_count: usize,
    opp_total_hp: i64,
    opp_max_hp: i64,
) -> bool {
    outcome == "WIN"
        && opp_conceded
        && (final_round == 0
            || (final_round == 1
                && opp_alive_count == 3
                && ((rpc_count <= 8 && opp_total_hp >= 24)
                    || (opp_max_hp > 0 && opp_total_hp >= opp_max_hp))))
}

/// Load `share_id.json` (`{ "<share_id>": <official_id> }`) inverted to `official_id -> share_id`.
pub fn load_share_id_map(path: &Path) -> Result<HashMap<u32, u16>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read share_id map {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse share_id map {}: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("share_id map {} must be a JSON object", path.display()))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (sid_str, oid_val) in obj {
        let sid: u16 = sid_str
            .parse()
            .map_err(|_| format!("invalid share_id key `{sid_str}` in {}", path.display()))?;
        let oid = oid_val.as_u64().ok_or_else(|| {
            format!(
                "invalid official_id value for key `{sid_str}` in {}",
                path.display()
            )
        })? as u32;
        map.insert(oid, sid);
    }
    Ok(map)
}

/// Load optional CHS names map (`{ "<id>": "<name>" }`), returning an empty map if absent.
pub fn load_names_map(path: &Path) -> HashMap<String, String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return HashMap::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return HashMap::new();
    };
    let Some(obj) = val.as_object() else {
        return HashMap::new();
    };
    obj.iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
        .collect()
}

/// Follow `{"$": idx}` reference hops in `store` without cloning JSON subtrees.
/// Guards against cycles and chains deeper than `MAX_DEREF_DEPTH`.
fn deref_ref<'a>(store: &'a [Value], mut v: &'a Value) -> Option<&'a Value> {
    let mut visited = [0usize; MAX_DEREF_DEPTH];
    let mut hops = 0usize;
    loop {
        let Some(obj) = v.as_object() else {
            return Some(v);
        };
        if obj.len() != 1 {
            return Some(v);
        }
        let Some(idx_u64) = obj.get("$").and_then(Value::as_u64) else {
            return Some(v);
        };
        let idx = idx_u64 as usize;
        if hops >= MAX_DEREF_DEPTH || visited[..hops].contains(&idx) {
            return None;
        }
        visited[hops] = idx;
        hops += 1;
        v = store.get(idx)?;
    }
}

fn get_field_ref<'a>(store: &'a [Value], v: &'a Value, key: &str) -> Option<&'a Value> {
    let raw = deref_ref(store, v)?.as_object()?.get(key)?;
    deref_ref(store, raw)
}

fn get_array_ref<'a>(store: &'a [Value], v: &'a Value) -> Option<&'a [Value]> {
    deref_ref(store, v)?.as_array().map(Vec::as_slice)
}

fn get_def_id_ref(store: &[Value], v: &Value) -> Option<u32> {
    let obj = deref_ref(store, v)?.as_object()?;
    if let Some(def_raw) = obj.get("definition")
        && let Some(def_obj) = deref_ref(store, def_raw).and_then(Value::as_object)
        && let Some(id) = def_obj.get("id").and_then(Value::as_u64)
    {
        return Some(id as u32);
    }
    if let Some(id) = obj.get("definitionId").and_then(Value::as_u64) {
        return Some(id as u32);
    }
    obj.get("id").and_then(Value::as_u64).map(|id| id as u32)
}

fn char_display_label(
    characters: &[u32; 3],
    names_map: Option<&HashMap<String, String>>,
) -> String {
    characters
        .iter()
        .map(|id| {
            let key = id.to_string();
            let raw = names_map
                .and_then(|m| m.get(&key))
                .map(String::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&key);
            clean_deck_label(raw)
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_deck_clean(
    characters: &[u32; 3],
    cards: &[u32; 30],
    share_id_map: Option<&HashMap<u32, u16>>,
) -> Result<String, String> {
    if let Some(map) = share_id_map {
        let mut raw_ids = [0u16; 33];
        for (dst, &oid) in raw_ids[..3].iter_mut().zip(characters.iter()) {
            *dst = *map
                .get(&oid)
                .ok_or_else(|| format!("official ID {oid} missing from share_id.json"))?;
        }
        for (dst, &oid) in raw_ids[3..33].iter_mut().zip(cards.iter()) {
            *dst = *map
                .get(&oid)
                .ok_or_else(|| format!("official ID {oid} missing from share_id.json"))?;
        }
        encode_raw_share_ids_clean(&raw_ids)
    } else {
        encode_share_code(characters, cards)
    }
}

/// Extract the opponent's initial 3+30 deck, outcome, and instant-forfeit flags directly
/// from an official `genius-invokation` `SerializedLog` JSON string.
pub fn extract_opponent_deck_from_gamelog_json(
    gamelog_json: &str,
    hints: &ExtractHints<'_>,
) -> Result<ExtractedDeck, String> {
    let root: Value =
        serde_json::from_str(gamelog_json).map_err(|e| format!("invalid gameLog JSON: {e}"))?;
    let store = root
        .get("store")
        .and_then(Value::as_array)
        .ok_or_else(|| "invalid gameLog JSON: missing `store` array".to_string())?;
    let log = root
        .get("log")
        .and_then(Value::as_array)
        .ok_or_else(|| "invalid gameLog JSON: missing `log` array".to_string())?;
    if log.is_empty() {
        return Err("invalid gameLog JSON: empty `log` array".to_string());
    }
    let first_s = log[0]
        .get("s")
        .ok_or_else(|| "invalid gameLog JSON: missing log[0].s".to_string())?;
    let last_s = log[log.len() - 1]
        .get("s")
        .ok_or_else(|| "invalid gameLog JSON: missing log[last].s".to_string())?;

    let players_meta = root
        .get("m")
        .and_then(|m| m.get("players"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let bot_prefix = hints.bot_prefix.unwrap_or("Retaim");
    let seat_of = |p: &Value| p.get("who").and_then(Value::as_u64).map(|w| w as usize);
    let my_who = hints.my_who.or_else(|| {
        if let Some(pid) = hints.player_id
            && let Some(who) = players_meta
                .iter()
                .find(|p| p.get("id").and_then(Value::as_str) == Some(pid))
                .and_then(seat_of)
        {
            return Some(who);
        }
        if let Some(bid) = hints.bot_id {
            let matches: Vec<usize> = players_meta
                .iter()
                .filter(|p| {
                    p.get("kind").and_then(Value::as_str) == Some("bot")
                        && p.get("botId").and_then(Value::as_u64) == Some(bid)
                })
                .filter_map(seat_of)
                .collect();
            if matches.len() == 1 {
                return Some(matches[0]);
            }
        }
        let bot_seats: Vec<usize> = players_meta
            .iter()
            .filter(|p| p.get("kind").and_then(Value::as_str) == Some("bot"))
            .filter_map(seat_of)
            .collect();
        if bot_seats.len() == 1 {
            return Some(bot_seats[0]);
        }
        players_meta.iter().find_map(|p| {
            let name = p.get("name")?.as_str()?;
            if name.contains(bot_prefix) || name.starts_with('🤖') || is_compact_koth_bot_name(name)
            {
                seat_of(p)
            } else {
                None
            }
        })
    });
    let my_who = match my_who {
        Some(w @ (0 | 1)) => w,
        other => return Err(format!("could not determine bot seat (my_who={other:?})")),
    };
    let opp_who = 1 - my_who;
    let opp_name = players_meta
        .iter()
        .find(|p| p.get("who").and_then(Value::as_u64) == Some(opp_who as u64))
        .and_then(|p| p.get("name").and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| format!("player{opp_who}"));

    let opp0 = get_field_ref(store, first_s, "players")
        .and_then(|v| get_array_ref(store, v))
        .and_then(|ps| ps.get(opp_who))
        .and_then(|p| deref_ref(store, p))
        .ok_or_else(|| format!("missing state.players[{opp_who}] in log[0]"))?;

    let chars_vec: Vec<u32> = get_field_ref(store, opp0, "characters")
        .and_then(|v| get_array_ref(store, v))
        .map(|arr| {
            arr.iter()
                .filter_map(|c| get_def_id_ref(store, c))
                .collect()
        })
        .unwrap_or_default();
    let mut cards_vec: Vec<u32> = get_field_ref(store, opp0, "initialPile")
        .and_then(|v| get_array_ref(store, v))
        .filter(|arr| arr.len() == 30)
        .map(|arr| {
            arr.iter()
                .filter_map(|c| get_def_id_ref(store, c))
                .collect()
        })
        .unwrap_or_default();
    if cards_vec.len() != 30 {
        let mut combined = Vec::with_capacity(30);
        if let Some(pile) = get_field_ref(store, opp0, "pile").and_then(|v| get_array_ref(store, v))
        {
            combined.extend(pile.iter().filter_map(|c| get_def_id_ref(store, c)));
        }
        if let Some(hands) =
            get_field_ref(store, opp0, "hands").and_then(|v| get_array_ref(store, v))
        {
            combined.extend(hands.iter().filter_map(|c| get_def_id_ref(store, c)));
        }
        if combined.len() == 30 {
            cards_vec = combined;
        }
    }
    let characters: [u32; 3] = chars_vec.as_slice().try_into().map_err(|_| {
        format!(
            "invalid extracted deck size: chars={}, cards={}",
            chars_vec.len(),
            cards_vec.len()
        )
    })?;
    let cards: [u32; 30] = cards_vec.as_slice().try_into().map_err(|_| {
        format!(
            "invalid extracted deck size: chars={}, cards={}",
            characters.len(),
            cards_vec.len()
        )
    })?;

    let last_phase = get_field_ref(store, last_s, "phase").and_then(Value::as_str);
    let last_winner = get_field_ref(store, last_s, "winner").and_then(Value::as_i64);
    let last_round = get_field_ref(store, last_s, "roundNumber").and_then(Value::as_i64);

    let opp_max_hp: i64 = get_field_ref(store, opp0, "characters")
        .and_then(|v| get_array_ref(store, v))
        .map(|arr| {
            arr.iter()
                .filter_map(|ch| {
                    let vars = get_field_ref(store, ch, "variables")?;
                    get_field_ref(store, vars, "maxHealth")
                        .or_else(|| get_field_ref(store, vars, "health"))
                        .and_then(|h| h.as_i64().or_else(|| h.as_f64().map(|f| f as i64)))
                        .filter(|&hp| hp > 0)
                })
                .sum()
        })
        .unwrap_or(0);
    let mut opp_alive_count = 0usize;
    let mut opp_total_hp = 0i64;
    if let Some(opp_chars) = get_field_ref(store, last_s, "players")
        .and_then(|v| get_array_ref(store, v))
        .and_then(|ps| ps.get(opp_who))
        .and_then(|p| get_field_ref(store, p, "characters"))
        .and_then(|v| get_array_ref(store, v))
    {
        for ch in opp_chars {
            let vars = get_field_ref(store, ch, "variables");
            let alive = vars
                .and_then(|v| get_field_ref(store, v, "alive"))
                .and_then(Value::as_i64)
                == Some(1);
            let hp = vars
                .and_then(|v| get_field_ref(store, v, "health"))
                .and_then(|h| h.as_i64().or_else(|| h.as_f64().map(|f| f as i64)));
            if alive
                && let Some(hp_val) = hp
                && hp_val > 0
            {
                opp_alive_count += 1;
                opp_total_hp += hp_val;
            }
        }
    }

    let outcome = match hints.outcome {
        Some(o @ ("WIN" | "LOSS" | "DRAW")) => o.to_string(),
        _ => match last_winner {
            Some(w) if w == my_who as i64 => "WIN".to_string(),
            Some(w) if w == opp_who as i64 => "LOSS".to_string(),
            None if last_phase == Some("gameEnd") => "DRAW".to_string(),
            _ => "UNKNOWN".to_string(),
        },
    };
    let final_round = hints.final_round.or(last_round).unwrap_or(0);
    let rpc_count = hints.rpc_count.unwrap_or(0);
    // Upstream `game.ts:479-493` skips appending a final `phase="gameEnd"` snapshot on normal
    // lethal KOs, leaving `log[last].s` at the pre-lethal `action`/`end` state where the defeated
    // side still shows `alive=1`. Prefer live `hints.opp_alive_chars` when available, otherwise
    // require `last_phase == Some("gameEnd")` before classifying `opp_alive_count > 0` as concede.
    let opp_conceded = if let Some(live_alive) = hints.opp_alive_chars {
        if live_alive == 0 {
            opp_alive_count = 0;
            opp_total_hp = 0;
        }
        outcome == "WIN" && live_alive > 0
    } else {
        outcome == "WIN" && last_phase == Some("gameEnd") && opp_alive_count > 0
    };
    let instant_forfeit = is_instant_forfeit(
        &outcome,
        opp_conceded,
        final_round,
        rpc_count,
        opp_alive_count,
        opp_total_hp,
        opp_max_hp,
    );

    let share_code = encode_deck_clean(&characters, &cards, hints.share_id_map)?;
    let label = char_display_label(&characters, hints.names_map);

    Ok(ExtractedDeck {
        opp_who,
        opp_name,
        characters,
        cards,
        share_code,
        label,
        outcome,
        final_round,
        rpc_count,
        opp_conceded,
        opp_alive_count,
        opp_total_hp,
        is_instant_forfeit: instant_forfeit,
    })
}

/// Atomically write JSON to `path` by writing `<path>.<pid>.tmp`, flushing, and renaming.
pub fn write_slot_deck_atomic(path: &Path, data: &SlotDeckConfig) -> Result<(), String> {
    write_json_atomic(path, &data.to_json())
}

pub(crate) fn read_slot_deck(path: &Path) -> Result<SlotDeckConfig, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    SlotDeckConfig::from_json(&val)
}

pub(crate) fn parse_upd_from_filename(path: &Path) -> Option<u64> {
    let fname = path.file_name()?.to_string_lossy();
    let idx = fname.rfind("_u")?;
    let rest = &fname[idx + 2..];
    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return None;
    }
    rest[..digits_len].parse::<u64>().ok()
}

/// Validate a loaded slot deck with `verify_deck_parts`, repairing invalid decks fail-safe from
/// `--forge-decks` or the fallback seed `--deck-code`, and optionally refreshing stale
/// `deck_source == "forge"` entries (under `forge_dedup.lock`) only when `win_streak == 0` or
/// `refresh_stale_forge` is explicitly opted in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn maybe_refresh_or_repair_slot_deck(
    runs_dir: &Path,
    candidate_slots: &[usize],
    slot: usize,
    slot_deck_path: &Path,
    deck_cfg: SlotDeckConfig,
    forge_decks_path: Option<&Path>,
    seed_deck_code: Option<&str>,
    seed_deck_label: Option<&str>,
    refresh_stale_forge: bool,
    names_map: &HashMap<String, String>,
    forge_lock: &Mutex<()>,
) -> Result<(SlotDeckConfig, [u32; 3], [u32; 30], Option<String>), String> {
    type RefreshedForgeDeck = (SlotDeckConfig, [u32; 3], [u32; 30], String);
    let pick_and_persist_forge = |pool_path: &Path,
                                  prev_trio: Option<[u32; 3]>,
                                  reason: &str|
     -> Result<Option<RefreshedForgeDeck>, String> {
        let _in_proc = forge_lock.lock().unwrap_or_else(|e| e.into_inner());
        let lock_path = runs_dir.join("forge_dedup.lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
        lock_file
            .lock()
            .map_err(|e| format!("failed to lock {}: {e}", lock_path.display()))?;
        let entries = load_forge_deck_entries(pool_path)?;
        if entries.is_empty() {
            return Ok(None);
        }
        let (active_trios, active_codes) =
            collect_active_counts_for_dedup(runs_dir, candidate_slots, slot, true);
        let Some(pick) = pick_forge_entry(
            &entries,
            &active_trios,
            &active_codes,
            prev_trio,
            slot,
            None,
        ) else {
            return Ok(None);
        };
        let next_cfg = SlotDeckConfig {
            share_code: pick.share_code.clone(),
            label: Some(format_trio_label(&pick.chars, &pick.name, names_map)),
            win_streak: 0,
            deck_source: "forge".to_string(),
            deck_age_matches: 0,
            parent_room_id: None,
            source_room: None,
            source_opp: Some(pick.name.clone()),
            updated_at: Some(iso_timestamp_now()),
        };
        write_slot_deck_atomic(slot_deck_path, &next_cfg)?;
        let msg = format!(
            "{reason} -> replaced with active forge deck {} ({})",
            pick.name, pick.share_code
        );
        Ok(Some((next_cfg, pick.chars, pick.cards, msg)))
    };

    let decoded = decode_share_code(&REGISTRY_V2, &deck_cfg.share_code).and_then(|(ch, ca)| {
        verify_deck_parts(&REGISTRY_V2, &ch, &ca).map_err(|e| format!("{e}"))?;
        Ok((ch, ca))
    });

    match decoded {
        Ok((chars, cards)) => {
            let should_check_stale = deck_cfg.deck_source == "forge"
                && (deck_cfg.win_streak == 0 || refresh_stale_forge);
            if should_check_stale && let Some(pool_path) = forge_decks_path {
                match load_forge_deck_entries(pool_path) {
                    Ok(entries) if !entries.is_empty() => {
                        let in_pool = entries.iter().any(|e| e.share_code == deck_cfg.share_code);
                        if !in_pool {
                            let reason = format!(
                                "Stale forge deck `{}` (streak={}) not in {}",
                                deck_cfg.share_code,
                                deck_cfg.win_streak,
                                pool_path.display()
                            );
                            match pick_and_persist_forge(
                                pool_path,
                                Some(canonical_trio(&chars)),
                                &reason,
                            ) {
                                Ok(Some((next_cfg, nc, nca, msg))) => {
                                    return Ok((next_cfg, nc, nca, Some(msg)));
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    return Ok((
                                        deck_cfg,
                                        chars,
                                        cards,
                                        Some(format!("Stale forge refresh warning: {e}")),
                                    ));
                                }
                            }
                        }
                    }
                    Ok(_) => {
                        return Ok((
                            deck_cfg,
                            chars,
                            cards,
                            Some(format!(
                                "Stale forge check warning: {} has 0 valid decks",
                                pool_path.display()
                            )),
                        ));
                    }
                    Err(e) => {
                        return Ok((
                            deck_cfg,
                            chars,
                            cards,
                            Some(format!("Stale forge check warning: {e}")),
                        ));
                    }
                }
            }
            Ok((deck_cfg, chars, cards, None))
        }
        Err(invalid_err) => {
            if let Some(pool_path) = forge_decks_path
                && let Ok(Some((next_cfg, nc, nca, msg))) = pick_and_persist_forge(
                    pool_path,
                    None,
                    &format!(
                        "Invalid slot{slot} deck `{}` ({invalid_err})",
                        deck_cfg.share_code
                    ),
                )
            {
                return Ok((next_cfg, nc, nca, Some(msg)));
            }
            if let Some(seed_code) = seed_deck_code
                && let Ok((sc, sca)) = decode_share_code(&REGISTRY_V2, seed_code)
                && verify_deck_parts(&REGISTRY_V2, &sc, &sca).is_ok()
            {
                let next_cfg = SlotDeckConfig {
                    share_code: seed_code.to_string(),
                    label: Some(seed_deck_label.unwrap_or("种子卡组").to_string()),
                    win_streak: 0,
                    deck_source: "seed".to_string(),
                    deck_age_matches: 0,
                    parent_room_id: None,
                    source_room: None,
                    source_opp: None,
                    updated_at: Some(iso_timestamp_now()),
                };
                write_slot_deck_atomic(slot_deck_path, &next_cfg)?;
                let msg = format!(
                    "Invalid slot{slot} deck `{}` ({invalid_err}) -> replaced with fallback seed deck ({seed_code})",
                    deck_cfg.share_code
                );
                return Ok((next_cfg, sc, sca, Some(msg)));
            }
            Err(format!(
                "Invalid share_code `{}` in slot{slot}_deck.json ({invalid_err}) and no valid forge/seed replacement available",
                deck_cfg.share_code
            ))
        }
    }
}

pub(crate) fn append_stolen_jsonl_locked(
    stolen_path: &Path,
    stolen_lock: &Mutex<()>,
    rec: &Value,
) -> Result<(), String> {
    let _guard = stolen_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(stolen_path)
        .map_err(|e| format!("Failed to open {}: {e}", stolen_path.display()))?;
    f.lock()
        .map_err(|e| format!("Failed to lock {}: {e}", stolen_path.display()))?;
    let line = format!("{rec}\n");
    f.write_all(line.as_bytes())
        .and_then(|()| f.flush())
        .map_err(|e| format!("Failed to append {}: {e}", stolen_path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::koth::{format_room_title_for_slot, parse_koth_args};
    use retaim_core::share_code::decode_raw_share_ids;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn parse_slots_spec_handles_ranges_lists_singles_and_errors() {
        assert_eq!(
            parse_slots_spec("1..8").unwrap(),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert_eq!(parse_slots_spec("1..=3").unwrap(), vec![1, 2, 3]);
        assert_eq!(parse_slots_spec("1,3,5").unwrap(), vec![1, 3, 5]);
        assert_eq!(parse_slots_spec("3").unwrap(), vec![3]);
        assert_eq!(parse_slots_spec("2, 1..3, 4").unwrap(), vec![2, 1, 3, 4]);
        assert!(parse_slots_spec("").is_err());
        assert!(parse_slots_spec("0").is_err());
        assert!(parse_slots_spec("0..4").is_err());
        assert!(parse_slots_spec("5..2").is_err());
        assert!(parse_slots_spec("1,,2").is_err());
        assert!(parse_slots_spec("abc").is_err());
    }

    #[test]
    fn stolen_decks_concurrent_flock_appends_zero_corruption() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_stolen_flock_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = Arc::new(dir.join("stolen_decks.jsonl"));
        let lock = Arc::new(Mutex::new(()));
        let mut threads = Vec::new();
        for tid in 0..8usize {
            let p = Arc::clone(&path);
            let l = Arc::clone(&lock);
            threads.push(thread::spawn(move || {
                for seq in 0..40usize {
                    let rec = json!({ "tid": tid, "seq": seq, "payload": "x".repeat(64) });
                    append_stolen_jsonl_locked(&p, &l, &rec).unwrap();
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        let content = fs::read_to_string(&*path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 320);
        for line in lines {
            let v: Value = serde_json::from_str(line).expect("valid JSON line");
            assert!(v.get("tid").is_some() && v.get("seq").is_some());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn instant_forfeit_edge_cases() {
        // R0 forfeit
        assert!(is_instant_forfeit("WIN", true, 0, 0, 3, 30, 30));
        // R1 boundary: rpc<=8, opp alive==3, HP>=24
        assert!(is_instant_forfeit("WIN", true, 1, 8, 3, 24, 30));
        assert!(is_instant_forfeit("WIN", true, 1, 2, 3, 30, 30));
        // R1 0-damage forfeit even past rpc=8 (e.g. #8293 with 32/32 HP at rpc=10)
        assert!(is_instant_forfeit("WIN", true, 1, 10, 3, 32, 32));
        // R1 rejects: rpc==9 with damage taken, HP==23, alive==2
        assert!(!is_instant_forfeit("WIN", true, 1, 9, 3, 29, 30));
        assert!(!is_instant_forfeit("WIN", true, 1, 5, 3, 23, 30));
        assert!(!is_instant_forfeit("WIN", true, 1, 5, 2, 24, 30));
        // Normal R2/R3 win (even full HP) or non-concede or loss
        assert!(!is_instant_forfeit("WIN", true, 2, 5, 3, 30, 30));
        assert!(!is_instant_forfeit("WIN", true, 3, 5, 3, 30, 30));
        assert!(!is_instant_forfeit("WIN", false, 0, 0, 3, 30, 30));
        assert!(!is_instant_forfeit("LOSS", true, 0, 0, 3, 30, 30));
    }

    #[test]
    fn koth_state_transitions_match_ts_supervisor() {
        let seed = SlotDeckConfig {
            share_code: "SEED_CODE".to_string(),
            label: Some("种子".to_string()),
            win_streak: 2,
            deck_source: "seed".to_string(),
            deck_age_matches: 3,
            parent_room_id: None,
            source_room: None,
            source_opp: None,
            updated_at: None,
        };
        let mk_ext = |outcome: &str, forfeit: bool| ExtractedDeck {
            opp_who: 1,
            opp_name: "Alice".to_string(),
            characters: [1417, 1418, 1217],
            cards: [211011; 30],
            share_code: "OPP_CODE".to_string(),
            label: "菲/伊/哥".to_string(),
            outcome: outcome.to_string(),
            final_round: if forfeit { 0 } else { 4 },
            rpc_count: 10,
            opp_conceded: forfeit,
            opp_alive_count: 3,
            opp_total_hp: 30,
            is_instant_forfeit: forfeit,
        };

        // swap_forfeit
        let tr = decide_koth_transition(&seed, "种子", &mk_ext("WIN", true), 42, false, "t");
        assert_eq!(tr.decision, KothDecision::SwapForfeit);
        assert!(tr.swapped);
        assert_eq!(tr.resulting_streak, 0);
        assert_eq!(tr.resulting_age, 0);
        assert_eq!(tr.persist.as_ref().unwrap().share_code, "OPP_CODE");
        assert_eq!(tr.persist.as_ref().unwrap().deck_source, "stolen");

        // keep_forfeit
        let tr = decide_koth_transition(&seed, "种子", &mk_ext("WIN", true), 42, true, "t");
        assert_eq!(tr.decision, KothDecision::KeepForfeit);
        assert!(!tr.swapped);
        assert_eq!(tr.resulting_streak, 2);
        assert_eq!(tr.resulting_age, 3);
        assert!(tr.persist.is_none());

        // keep_win
        let tr = decide_koth_transition(&seed, "种子", &mk_ext("WIN", false), 42, false, "t");
        assert_eq!(tr.decision, KothDecision::KeepWin);
        assert!(!tr.swapped);
        assert_eq!(tr.resulting_streak, 3);
        assert_eq!(tr.resulting_age, 4);
        assert_eq!(tr.persist.as_ref().unwrap().share_code, "SEED_CODE");

        // swap_loss & draw
        let tr = decide_koth_transition(&seed, "种子", &mk_ext("LOSS", false), 42, false, "t");
        assert_eq!(tr.decision, KothDecision::SwapLoss);
        assert!(tr.swapped);
        assert_eq!(tr.resulting_streak, 0);
        assert_eq!(tr.persist.as_ref().unwrap().share_code, "OPP_CODE");

        let tr = decide_koth_transition(&seed, "种子", &mk_ext("DRAW", false), 42, false, "t");
        assert_eq!(tr.decision, KothDecision::SwapLoss);
        assert!(tr.swapped);

        // keep_unknown
        let tr = decide_koth_transition(&seed, "种子", &mk_ext("UNKNOWN", false), 42, false, "t");
        assert_eq!(tr.decision, KothDecision::KeepUnknown);
        assert!(!tr.swapped);
        assert_eq!(tr.resulting_streak, 2);
        assert_eq!(tr.resulting_age, 4);
        assert!(tr.persist.is_none());
    }

    #[test]
    fn extract_opponent_deck_synthetic_log_roundtrip() {
        let code = "J0Hiim0YHaHhuuEbJ6LyA38gCTJxBLkgDEKgBsogDWKQONkkIXLSR0UmJKJQavQkD0AA";
        let (chars, cards) = decode_share_code(&REGISTRY_V2, code).expect("valid v7.3 share code");
        let orig_raw = decode_raw_share_ids(code).unwrap();

        let mut store: Vec<Value> = vec![
            json!({ "$$": "characters", "id": chars[0] }),
            json!({ "$$": "characters", "id": chars[1] }),
            json!({ "$$": "characters", "id": chars[2] }),
            json!({ "definition": { "$": 0 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 1 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 2 }, "variables": { "alive": 1, "health": 10 } }),
            json!([{ "$": 3 }, { "$": 4 }, { "$": 5 }]),
        ];
        let mut card_refs = Vec::with_capacity(30);
        for &cid in &cards {
            let def_idx = store.len();
            store.push(json!({ "$$": "entities", "id": cid }));
            let ent_idx = store.len();
            store.push(json!({ "definition": { "$": def_idx } }));
            card_refs.push(json!({ "$": ent_idx }));
        }
        let init_pile_idx = store.len();
        store.push(Value::Array(card_refs));

        let fake_log = json!({
            "v": "7.3.0",
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": 0,
                    "winner": 0,
                    "extraMap": { "__type": "map", "entries": [["k", { "$": 0 }]] },
                    "extraSet": { "__type": "set", "values": [{ "$": 1 }] },
                    "players": [
                        { "characters": [], "initialPile": [] },
                        { "characters": { "$": 6 }, "initialPile": { "$": init_pile_idx } }
                    ]
                },
                "e": [],
                "r": true
            }],
            "m": {
                "roomId": 9999,
                "players": [
                    { "who": 0, "id": 1, "name": "🤖🔥2 菲法哥 · Retaim v5-u4700 菲林斯/法尔伽/哥伦比娅" },
                    { "who": 1, "id": 2, "name": "TestPlayer" }
                ]
            }
        });

        let extracted = extract_opponent_deck_from_gamelog_json(
            &fake_log.to_string(),
            &ExtractHints::default(),
        )
        .expect("synthetic log extraction");
        assert_eq!(extracted.opp_who, 1);
        assert_eq!(extracted.opp_name, "TestPlayer");
        assert_eq!(extracted.characters, chars);
        assert_eq!(extracted.cards, cards);
        assert_eq!(extracted.outcome, "WIN");
        assert!(extracted.is_instant_forfeit);
        assert_eq!(extracted.opp_alive_count, 3);
        assert_eq!(extracted.opp_total_hp, 30);
        assert_eq!(
            decode_raw_share_ids(&extracted.share_code).unwrap(),
            orig_raw
        );
    }

    #[test]
    fn atomic_slot_deck_persistence_roundtrip() {
        let dir = std::env::temp_dir().join(format!("retaim_koth_test_{}", std::process::id()));
        let path = dir.join("slot1_deck.json");
        let cfg = SlotDeckConfig {
            share_code: "J0Hiim0YHaHhuuEbJ6LyA38gCTJxBLkgDEKgBsogDWKQONkkIXLSR0UmJKJQavQkD0AA"
                .to_string(),
            label: Some("菲林斯/法尔伽/哥伦比娅".to_string()),
            win_streak: 4,
            deck_source: "stolen".to_string(),
            deck_age_matches: 7,
            parent_room_id: Some(123),
            source_room: Some(123),
            source_opp: Some("Challenger".to_string()),
            updated_at: Some("2026-12-21T00:00:00.000Z".to_string()),
        };
        write_slot_deck_atomic(&path, &cfg).expect("atomic write");
        assert!(!dir.join("slot1_deck.json.tmp").exists());
        let loaded = read_slot_deck(&path).expect("read back");
        assert_eq!(loaded, cfg);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_opponent_deck_ignores_exponential_dag_bomb() {
        let code = "J0Hiim0YHaHhuuEbJ6LyA38gCTJxBLkgDEKgBsogDWKQONkkIXLSR0UmJKJQavQkD0AA";
        let (chars, cards) = decode_share_code(&REGISTRY_V2, code).expect("valid v7.3 share code");

        let mut store: Vec<Value> = vec![
            json!({ "$$": "characters", "id": chars[0] }),
            json!({ "$$": "characters", "id": chars[1] }),
            json!({ "$$": "characters", "id": chars[2] }),
            json!({ "definition": { "$": 0 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 1 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 2 }, "variables": { "alive": 1, "health": 10 } }),
            json!([{ "$": 3 }, { "$": 4 }, { "$": 5 }]),
        ];
        let mut card_refs = Vec::with_capacity(30);
        for &cid in &cards {
            let def_idx = store.len();
            store.push(json!({ "$$": "entities", "id": cid }));
            let ent_idx = store.len();
            store.push(json!({ "definition": { "$": def_idx } }));
            card_refs.push(json!({ "$": ent_idx }));
        }
        let init_pile_idx = store.len();
        store.push(Value::Array(card_refs));

        // Construct a depth-20 binary DAG (2^20 = 1,048,576 paths) in `store`.
        let mut prev_idx = store.len();
        store.push(json!({ "leaf": 1 }));
        for _ in 0..20 {
            let next_idx = store.len();
            store.push(json!({ "l": { "$": prev_idx }, "r": { "$": prev_idx } }));
            prev_idx = next_idx;
        }
        // Also add a self-referential cycle node.
        let cycle_idx = store.len();
        store.push(json!({ "$": cycle_idx }));

        let fake_log = json!({
            "v": "7.3.0",
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": 3,
                    "winner": 1,
                    "dagBomb": { "$": prev_idx },
                    "cycleBomb": { "$": cycle_idx },
                    "players": [
                        { "characters": [], "initialPile": [] },
                        { "characters": { "$": 6 }, "initialPile": { "$": init_pile_idx } }
                    ]
                },
                "e": [],
                "r": true
            }],
            "m": {
                "roomId": 7777,
                "players": [
                    { "who": 0, "id": 1, "name": "Retaim v5" },
                    { "who": 1, "id": 2, "name": "DagTester" }
                ]
            }
        });

        let payload = fake_log.to_string();
        let t0 = Instant::now();
        let extracted = extract_opponent_deck_from_gamelog_json(&payload, &ExtractHints::default())
            .expect("DAG bomb must not blow up extraction");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(100),
            "DAG bomb extraction too slow: {elapsed:?}"
        );
        assert_eq!(extracted.characters, chars);
        assert_eq!(extracted.cards, cards);
        assert_eq!(extracted.outcome, "LOSS");
    }

    #[test]
    fn extract_opponent_deck_detects_compact_koth_bot_name() {
        let code = "J0Hiim0YHaHhuuEbJ6LyA38gCTJxBLkgDEKgBsogDWKQONkkIXLSR0UmJKJQavQkD0AA";
        let (chars, cards) = decode_share_code(&REGISTRY_V2, code).expect("valid v7.3 share code");
        let mut store: Vec<Value> = vec![
            json!({ "$$": "characters", "id": chars[0] }),
            json!({ "$$": "characters", "id": chars[1] }),
            json!({ "$$": "characters", "id": chars[2] }),
            json!({ "definition": { "$": 0 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 1 }, "variables": { "alive": 1, "health": 10 } }),
            json!({ "definition": { "$": 2 }, "variables": { "alive": 1, "health": 10 } }),
            json!([{ "$": 3 }, { "$": 4 }, { "$": 5 }]),
        ];
        let mut card_refs = Vec::with_capacity(30);
        for &cid in &cards {
            let def_idx = store.len();
            store.push(json!({ "$$": "entities", "id": cid }));
            let ent_idx = store.len();
            store.push(json!({ "definition": { "$": def_idx } }));
            card_refs.push(json!({ "$": ent_idx }));
        }
        let init_pile_idx = store.len();
        store.push(Value::Array(card_refs));
        let fake_log = json!({
            "v": "7.3.0",
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": 3,
                    "winner": 0,
                    "players": [
                        { "characters": [], "initialPile": [] },
                        { "characters": { "$": 6 }, "initialPile": { "$": init_pile_idx } }
                    ]
                },
                "e": [],
                "r": true
            }],
            "m": {
                "roomId": 8888,
                "players": [
                    { "who": 0, "id": 1, "name": "#1🔥1刻雷甘v6u2000" },
                    { "who": 1, "id": 2, "name": "Challenger" }
                ]
            }
        });
        let extracted = extract_opponent_deck_from_gamelog_json(
            &fake_log.to_string(),
            &ExtractHints::default(),
        )
        .expect("must detect compact KOTH bot seat without my_who");
        assert_eq!(extracted.outcome, "WIN");
        assert_eq!(extracted.characters, chars);
        assert_eq!(extracted.cards, cards);
    }

    #[test]
    fn extract_gamelog_handles_pre_lethal_ko_and_standalone_draw() {
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        let chars = pool.decks[0].characters;
        let cards = pool.decks[0].cards;
        let mut store: Vec<Value> = vec![
            json!({ "$$": "characters", "id": chars[0] }),
            json!({ "$$": "characters", "id": chars[1] }),
            json!({ "$$": "characters", "id": chars[2] }),
            json!({ "definition": { "$": 0 }, "variables": { "alive": 1, "health": 5 } }),
            json!({ "definition": { "$": 1 }, "variables": { "alive": 0, "health": 0 } }),
            json!({ "definition": { "$": 2 }, "variables": { "alive": 0, "health": 0 } }),
            json!([{ "$": 3 }, { "$": 4 }, { "$": 5 }]),
        ];
        let mut card_refs = Vec::with_capacity(30);
        for &cid in &cards {
            let def_idx = store.len();
            store.push(json!({ "$$": "entities", "id": cid }));
            let ent_idx = store.len();
            store.push(json!({ "definition": { "$": def_idx } }));
            card_refs.push(json!({ "$": ent_idx }));
        }
        let init_pile_idx = store.len();
        store.push(Value::Array(card_refs));

        // 1. Pre-lethal normal KO snapshot (`phase: "action"`, `winner: null`, opp still alive=1):
        // must NOT classify as `opp_conceded` (with or without `opp_alive_chars: Some(0)`).
        let ko_log = json!({
            "v": "7.3.0",
            "store": store,
            "log": [{
                "s": {
                    "phase": "action",
                    "roundNumber": 3,
                    "winner": null,
                    "players": [
                        { "characters": [], "initialPile": [] },
                        { "characters": { "$": 6 }, "initialPile": { "$": init_pile_idx } }
                    ]
                },
                "e": [],
                "r": true
            }],
            "m": {
                "roomId": 8889,
                "players": [
                    { "who": 0, "id": 1, "name": "#1🔥1刻雷甘v6.0" },
                    { "who": 1, "id": 2, "name": "Challenger" }
                ]
            }
        });
        let ko_no_alive = extract_opponent_deck_from_gamelog_json(
            &ko_log.to_string(),
            &ExtractHints {
                outcome: Some("WIN"),
                ..ExtractHints::default()
            },
        )
        .expect("pre-lethal KO snapshot should parse");
        assert!(!ko_no_alive.opp_conceded);
        let ko_live_zero = extract_opponent_deck_from_gamelog_json(
            &ko_log.to_string(),
            &ExtractHints {
                outcome: Some("WIN"),
                opp_alive_chars: Some(0),
                ..ExtractHints::default()
            },
        )
        .expect("pre-lethal KO with live opp_alive=0 should parse");
        assert!(!ko_live_zero.opp_conceded);
        assert_eq!(ko_live_zero.opp_alive_count, 0);
        assert_eq!(ko_live_zero.opp_total_hp, 0);

        // 2. Standalone R15 draw (`phase: "gameEnd"`, `winner: null`): must map to `"DRAW"`.
        let draw_log = json!({
            "v": "7.3.0",
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "roundNumber": 15,
                    "winner": null,
                    "players": [
                        { "characters": [], "initialPile": [] },
                        { "characters": { "$": 6 }, "initialPile": { "$": init_pile_idx } }
                    ]
                },
                "e": [],
                "r": false
            }],
            "m": {
                "roomId": 8890,
                "players": [
                    { "who": 0, "id": 1, "name": "#1刻雷甘v6.0" },
                    { "who": 1, "id": 2, "name": "Challenger" }
                ]
            }
        });
        let draw_ext = extract_opponent_deck_from_gamelog_json(
            &draw_log.to_string(),
            &ExtractHints::default(),
        )
        .expect("standalone R15 draw should parse");
        assert_eq!(draw_ext.outcome, "DRAW");
        assert!(!draw_ext.opp_conceded);
    }

    #[test]
    fn forge_dedup_substitutes_unused_ai_deck_and_preserves_unique_swaps() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_koth_forge_dedup_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        let pool = retaim_core::deck_pool::DeckPool::builtin_meta();
        assert!(pool.decks.len() >= 4, "builtin_meta must have >= 4 decks");
        let code_of = |idx: usize| -> String {
            let d = &pool.decks[idx];
            encode_share_code(&d.characters, &d.cards).expect("encode meta deck")
        };
        let c0 = code_of(0);
        let c1 = code_of(1);
        let c2 = code_of(2);
        let c3 = code_of(3);
        let t0 = canonical_trio(&pool.decks[0].characters);
        let t1 = canonical_trio(&pool.decks[1].characters);
        let t2 = canonical_trio(&pool.decks[2].characters);
        let t3 = canonical_trio(&pool.decks[3].characters);
        assert_ne!(t0, t1);
        assert_ne!(t1, t2);
        assert_ne!(t2, t3);

        // Write a 2-deck forge pool containing decks [2] and [3], including a `#` inside quotes
        // and a trailing non-[[deck]] table to exercise quote-aware parsing.
        let forge_path = dir.join("forge_pool.toml");
        fs::write(
            &forge_path,
            format!(
                "[[deck]]\nname = \"Forge #A\" # inline comment\nshare_code = \"{c2}\"\n\n[[deck]]\nname = \"Forge #B\"\nshare_code = \"{c3}\"\n\n[meta]\nshare_code = \"{c0}\"\n"
            ),
        )
        .expect("write forge pool");

        // Slot 2 already defends deck[0] (live lock held); slot 3 defends deck[2] (live lock held);
        // slot 4 defends deck[1] on disk but is INACTIVE (no lock held).
        let mk_cfg = |code: &str, src: &str| SlotDeckConfig {
            share_code: code.to_string(),
            label: Some("seed".to_string()),
            win_streak: 0,
            deck_source: src.to_string(),
            deck_age_matches: 0,
            parent_room_id: None,
            source_room: Some(100),
            source_opp: Some("challenger".to_string()),
            updated_at: Some("2026-12-27T00:00:00Z".to_string()),
        };
        let _lock2 = try_acquire_slot_lock(&dir, 2)
            .expect("lock2 ok")
            .expect("lock2 acquired");
        let _lock3 = try_acquire_slot_lock(&dir, 3)
            .expect("lock3 ok")
            .expect("lock3 acquired");
        write_slot_deck_atomic(&dir.join("slot2_deck.json"), &mk_cfg(&c0, "opponent")).unwrap();
        write_slot_deck_atomic(&dir.join("slot3_deck.json"), &mk_cfg(&c2, "opponent")).unwrap();
        write_slot_deck_atomic(&dir.join("slot4_deck.json"), &mk_cfg(&c1, "opponent")).unwrap();

        let names_map = HashMap::new();
        let lock = Mutex::new(());
        let slot1_path = dir.join("slot1_deck.json");

        // Case 1: Challenger brings deck[1] (present ONLY on inactive slot4, not live) -> keep challenger deck!
        let out1 = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3, 4],
            1,
            &slot1_path,
            None,
            mk_cfg(&c1, "opponent"),
            42,
            Some(&forge_path),
            1,
            true,
            &names_map,
            &lock,
        )
        .expect("unique swap ok");
        assert!(!out1.substituted);
        assert_eq!(out1.persisted.share_code, c1);
        assert_eq!(out1.persisted.deck_source, "opponent");

        // Case 2: Challenger brings deck[0] (duplicated on live slot2) -> must substitute Forge #B (c3),
        // skipping Forge #A (c2) because live slot3 already defends c2!
        let out2 = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3, 4],
            1,
            &slot1_path,
            Some(t1),
            mk_cfg(&c0, "opponent"),
            43,
            Some(&forge_path),
            1,
            true,
            &names_map,
            &lock,
        )
        .expect("dup swap ok");
        assert!(out2.substituted);
        assert_eq!(out2.dup_count, 1);
        assert_eq!(out2.persisted.share_code, c3);
        assert_eq!(out2.persisted.deck_source, "forge");
        assert_eq!(out2.picked_name.as_deref(), Some("Forge #B"));
        assert!(out2.pool_warning.is_none());
        let persisted = read_slot_deck(&slot1_path).expect("load persisted slot1");
        assert_eq!(persisted.share_code, c3);
        assert_eq!(persisted.deck_source, "forge");

        // Case 3: max_dup_trios=0 disables substitution even when duplicated.
        let out3 = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3, 4],
            1,
            &slot1_path,
            Some(t3),
            mk_cfg(&c0, "opponent"),
            44,
            Some(&forge_path),
            0,
            true,
            &names_map,
            &lock,
        )
        .expect("disabled dedup ok");
        assert!(!out3.substituted);
        assert_eq!(out3.persisted.share_code, c0);
        assert_eq!(out3.persisted.deck_source, "opponent");

        // Case 3b: Missing forge pool surfaces a warning and fails safe to challenger deck.
        let out_missing = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3, 4],
            1,
            &slot1_path,
            Some(t3),
            mk_cfg(&c0, "opponent"),
            45,
            Some(&dir.join("does_not_exist.toml")),
            1,
            true,
            &names_map,
            &lock,
        )
        .expect("missing pool fails safe");
        assert!(!out_missing.substituted);
        assert!(out_missing.pool_warning.is_some());
        assert_eq!(out_missing.persisted.share_code, c0);

        // Case 4: Forge room title badge shown when revealed, hidden when blind-box.
        let title_forge = format_room_title_for_slot(
            4,
            &pool.decks[3].characters,
            "甲/乙/丙",
            2,
            "v9-final",
            true,
            true,
            &names_map,
        );
        assert!(
            title_forge.contains("⚡"),
            "expected ⚡ badge in {title_forge}"
        );
        assert!(is_compact_koth_bot_name(&title_forge));
        let title_blind = format_room_title_for_slot(
            4,
            &pool.decks[3].characters,
            "甲/乙/丙",
            6,
            "v9-final",
            false,
            true,
            &names_map,
        );
        assert!(
            !title_blind.contains("⚡"),
            "blind-box must hide ⚡ badge: {title_blind}"
        );
        assert_eq!(title_blind, "#4🔥6v9final");

        // Case 5: CLI flag parsing.
        let parsed = parse_koth_args(&[
            "--forge-decks".to_string(),
            forge_path.to_string_lossy().to_string(),
            "--max-dup-trios".to_string(),
            "2".to_string(),
        ])
        .expect("parse args")
        .expect("config");
        assert_eq!(parsed.forge_decks, Some(forge_path));
        assert_eq!(parsed.max_dup_trios, 2);
        assert!(!parsed.refresh_stale_forge);

        let parsed_refresh = parse_koth_args(&["--refresh-stale-forge".to_string()])
            .expect("parse refresh flag")
            .expect("config");
        assert!(parsed_refresh.refresh_stale_forge);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_swap_respects_max_dup_trios_code_tiebreak_source_opp_and_disjoint_fleet() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_forge_dedup_ext_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        let code_of = |i: usize| {
            let d = &pool.decks[i];
            encode_share_code(&d.characters, &d.cards).expect("encode meta deck")
        };
        let c0 = code_of(0);
        let c2 = code_of(2);
        // Same trio as deck[2] with a distinct valid 30-card list.
        let mut alt_cards = pool.decks[2].cards;
        let mut alt_code = None;
        for j in 0..pool.decks.len() {
            if j == 2 {
                continue;
            }
            for &cand_card in &pool.decks[j].cards {
                if alt_cards.iter().filter(|&&c| c == cand_card).count() == 0 {
                    alt_cards[0] = cand_card;
                    if verify_deck_parts(&REGISTRY_V2, &pool.decks[2].characters, &alt_cards)
                        .is_ok()
                        && let Ok(sc) = encode_share_code(&pool.decks[2].characters, &alt_cards)
                        && sc != c2
                    {
                        alt_code = Some(sc);
                        break;
                    }
                    alt_cards[0] = pool.decks[2].cards[0];
                }
            }
            if alt_code.is_some() {
                break;
            }
        }
        let c2_alt = alt_code.expect("construct alternate valid share code for same trio");

        let forge_path = dir.join("forge_pool.toml");
        fs::write(
            &forge_path,
            format!(
                "[[deck]]\nname = \"Forge-C2\"\nshare_code = \"{c2}\"\n\n[[deck]]\nname = \"Forge-C2-Alt\"\nshare_code = \"{c2_alt}\"\n"
            ),
        )
        .unwrap();

        let mk_cfg = |code: &str, src: &str, opp: &str| SlotDeckConfig {
            share_code: code.to_string(),
            label: Some("lbl".to_string()),
            win_streak: 0,
            deck_source: src.to_string(),
            deck_age_matches: 0,
            parent_room_id: None,
            source_room: Some(50),
            source_opp: Some(opp.to_string()),
            updated_at: Some("2026-12-27T00:00:00Z".to_string()),
        };
        let names_map = HashMap::new();
        let lock = Mutex::new(());
        let slot1_path = dir.join("slot1_deck.json");

        // Live slots 2 & 3 hold c0 (dup_count=2); disjoint slot 9 (not in candidate_slots!) holds c2.
        let _l2 = try_acquire_slot_lock(&dir, 2).unwrap().unwrap();
        let _l3 = try_acquire_slot_lock(&dir, 3).unwrap().unwrap();
        let _l9 = try_acquire_slot_lock(&dir, 9).unwrap().unwrap();
        write_slot_deck_atomic(&dir.join("slot2_deck.json"), &mk_cfg(&c0, "opponent", "a"))
            .unwrap();
        write_slot_deck_atomic(&dir.join("slot3_deck.json"), &mk_cfg(&c0, "opponent", "b"))
            .unwrap();
        write_slot_deck_atomic(&dir.join("slot9_deck.json"), &mk_cfg(&c2, "forge", "f9")).unwrap();

        // max_dup_trios=2: both forge entries have trio_count=1 < 2, so substitution fires and
        // share-code tie-break MUST pick Forge-C2-Alt (code_count=0 over Forge-C2's code_count=1)
        // AND clear challenger source_opp to picked name.
        let out_tiebreak = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3],
            1,
            &slot1_path,
            None,
            mk_cfg(&c0, "opponent", "challenger_xyz"),
            10,
            Some(&forge_path),
            2,
            true,
            &names_map,
            &lock,
        )
        .unwrap();
        assert!(out_tiebreak.substituted);
        assert_eq!(out_tiebreak.persisted.share_code, c2_alt);
        assert_eq!(
            out_tiebreak.persisted.source_opp.as_deref(),
            Some("Forge-C2-Alt")
        );

        // max_dup_trios=1: every forge entry already has trio_count=1 >= max_dup_trios(1),
        // so 3rd fallback MUST NOT bypass max_dup_trios (even when dup_count=2 > 1).
        let out_capped = persist_swap_with_forge_dedup(
            &dir,
            &[1, 2, 3],
            1,
            &slot1_path,
            None,
            mk_cfg(&c0, "opponent", "challenger_cap"),
            11,
            Some(&forge_path),
            1,
            true,
            &names_map,
            &lock,
        )
        .unwrap();
        assert!(!out_capped.substituted);
        assert_eq!(out_capped.persisted.share_code, c0);
        assert_eq!(
            out_capped.persisted.source_opp.as_deref(),
            Some("challenger_cap")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_forge_refresh_respects_win_streak_and_repairs_invalid_deck() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_stale_forge_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let pool = retaim_core::deck_pool::DeckPool::builtin_v73();
        let c0 = encode_share_code(&pool.decks[0].characters, &pool.decks[0].cards).unwrap();
        let c1 = encode_share_code(&pool.decks[1].characters, &pool.decks[1].cards).unwrap();
        let forge_path = dir.join("forge_pool.toml");
        fs::write(
            &forge_path,
            format!("[[deck]]\nname = \"Active-Forge\"\nshare_code = \"{c1}\"\n"),
        )
        .unwrap();
        let names_map = HashMap::new();
        let lock = Mutex::new(());
        let slot1_path = dir.join("slot1_deck.json");

        let stale_boss = SlotDeckConfig {
            share_code: c0.clone(),
            label: Some("old".to_string()),
            win_streak: 4,
            deck_source: "forge".to_string(),
            deck_age_matches: 4,
            parent_room_id: None,
            source_room: None,
            source_opp: Some("Old-Forge".to_string()),
            updated_at: None,
        };
        // win_streak > 0 without flag MUST preserve stale boss deck.
        let (kept, _, _, note) = maybe_refresh_or_repair_slot_deck(
            &dir,
            &[1],
            1,
            &slot1_path,
            stale_boss.clone(),
            Some(&forge_path),
            Some(&c0),
            None,
            false,
            &names_map,
            &lock,
        )
        .unwrap();
        assert_eq!(kept.share_code, c0);
        assert_eq!(kept.win_streak, 4);
        assert!(note.is_none());

        // win_streak == 0 refreshes automatically.
        let mut stale_zero = stale_boss.clone();
        stale_zero.win_streak = 0;
        let (refreshed, _, _, note0) = maybe_refresh_or_repair_slot_deck(
            &dir,
            &[1],
            1,
            &slot1_path,
            stale_zero,
            Some(&forge_path),
            Some(&c0),
            None,
            false,
            &names_map,
            &lock,
        )
        .unwrap();
        assert_eq!(refreshed.share_code, c1);
        assert_eq!(refreshed.source_opp.as_deref(), Some("Active-Forge"));
        assert!(note0.is_some());

        // win_streak > 0 WITH --refresh-stale-forge refreshes explicitly.
        let (forced, _, _, note_f) = maybe_refresh_or_repair_slot_deck(
            &dir,
            &[1],
            1,
            &slot1_path,
            stale_boss,
            Some(&forge_path),
            Some(&c0),
            None,
            true,
            &names_map,
            &lock,
        )
        .unwrap();
        assert_eq!(forced.share_code, c1);
        assert!(note_f.is_some());

        // Invalid share code is repaired fail-safe from active forge pool.
        let bad = SlotDeckConfig {
            share_code: "INVALID_CODE".to_string(),
            label: None,
            win_streak: 2,
            deck_source: "stolen".to_string(),
            deck_age_matches: 2,
            parent_room_id: None,
            source_room: None,
            source_opp: Some("bad".to_string()),
            updated_at: None,
        };
        let (repaired, _, _, note_r) = maybe_refresh_or_repair_slot_deck(
            &dir,
            &[1],
            1,
            &slot1_path,
            bad,
            Some(&forge_path),
            Some(&c0),
            None,
            false,
            &names_map,
            &lock,
        )
        .unwrap();
        assert_eq!(repaired.share_code, c1);
        assert_eq!(repaired.win_streak, 0);
        assert_eq!(repaired.deck_source, "forge");
        assert!(note_r.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_opponent_deck_matches_official_bot_player_id_and_bot_id() {
        let deck_a = retaim_core::deck_pool::DeckPool::builtin_v73().decks[0].clone();
        let deck_b = retaim_core::deck_pool::DeckPool::builtin_v73().decks[1].clone();
        let mut store: Vec<Value> = Vec::new();
        let mut push = |v: Value| -> Value {
            let idx = store.len();
            store.push(v);
            json!({ "$": idx })
        };
        let make_player =
            |push: &mut dyn FnMut(Value) -> Value, chars: &[u32; 3], cards: &[u32; 30]| -> Value {
                let c_refs: Vec<Value> = chars
                    .iter()
                    .map(|&id| {
                        let def = push(json!({ "$$": "characters", "id": id }));
                        push(json!({ "definition": def, "hp": 10 }))
                    })
                    .collect();
                let p_refs: Vec<Value> = cards
                    .iter()
                    .map(|&id| push(json!({ "$$": "entities", "id": id })))
                    .collect();
                let c_arr = push(Value::Array(c_refs));
                let p_arr = push(Value::Array(p_refs));
                push(json!({ "characters": c_arr, "initialPile": p_arr }))
            };
        let p0 = make_player(&mut push, &deck_a.characters, &deck_a.cards);
        let p1 = make_player(&mut push, &deck_b.characters, &deck_b.cards);
        let players_arr = push(Value::Array(vec![p0, p1]));

        // Both players are bots with the same botId=4 (self-play / bot-vs-bot log), arbitrary names.
        let log_json = json!({
            "v": "7.3.0",
            "m": {
                "players": [
                    { "who": 0, "kind": "bot", "id": "bot-me-xyz", "name": "TotallyRenamed", "botId": 4 },
                    { "who": 1, "kind": "bot", "id": "bot-opp-abc", "name": "OtherBot", "botId": 4 }
                ]
            },
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "round": 3,
                    "winner": 0,
                    "players": players_arr
                }
            }]
        })
        .to_string();

        let by_pid = extract_opponent_deck_from_gamelog_json(
            &log_json,
            &ExtractHints {
                player_id: Some("bot-me-xyz"),
                bot_id: Some(4),
                outcome: Some("WIN"),
                ..ExtractHints::default()
            },
        )
        .expect("should match exact player_id");
        assert_eq!(by_pid.opp_who, 1);
        assert_eq!(by_pid.opp_name, "OtherBot");
        assert_eq!(by_pid.characters, deck_b.characters);

        // Single bot vs human with spoofed human name containing "Retaim" at seat 0.
        let spoof_json = json!({
            "v": "7.3.0",
            "m": {
                "players": [
                    { "who": 0, "kind": "user", "id": "usr-human", "name": "RetaimFan" },
                    { "who": 1, "kind": "bot", "id": "bot-real", "name": "ArbitraryName", "botId": 9 }
                ]
            },
            "store": store,
            "log": [{
                "s": {
                    "phase": "gameEnd",
                    "round": 2,
                    "winner": 1,
                    "players": players_arr
                }
            }]
        })
        .to_string();
        let by_bid = extract_opponent_deck_from_gamelog_json(
            &spoof_json,
            &ExtractHints {
                bot_id: Some(9),
                outcome: Some("WIN"),
                ..ExtractHints::default()
            },
        )
        .expect("should match botId over human name heuristic");
        assert_eq!(by_bid.opp_who, 0);
        assert_eq!(by_bid.opp_name, "RetaimFan");
        assert_eq!(by_bid.characters, deck_a.characters);
    }
}
