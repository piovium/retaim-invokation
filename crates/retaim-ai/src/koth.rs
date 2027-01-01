// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Immutable single-weight dynamic-slot King-of-the-Hill ("擂台") server (`retaim-ai koth`)
// backed by a centralized micro-batching `InferenceServer`, plus a pure-Rust
// opponent deck extractor reading official gameLog JSON files.
//
// On-disk format compatibility:
// - `<runs-dir>/slot<N>_deck.json` (atomic `.<pid>.tmp` + rename)
// - `<runs-dir>/stolen_decks.jsonl` (cross-process `flock`-serialized `O_APPEND`)
// - `<runs-dir>/matches/*` (shared `MatchThoughtLogger` + official gameLog JSON)
// - `<runs-dir>/bot_room<N>.log` (includes `Live room active: #<id> (<room_name>)`)
// - `<runs-dir>/current_deployed_upd.txt` (optional one-shot startup fallback when `--checkpoint` omitted)
// - `<runs-dir>/koth_pid_<pid>.{lock,json}` (live fleet status & kernel-verified liveness)
// - `<runs-dir>/blind_box_seats.{lock,json}` (cross-process global blind-box cap with 30s handover)

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use retaim_core::REGISTRY_V2;
use retaim_core::deck_pool::verify_deck_parts;
use retaim_core::share_code::{decode_share_code, encode_raw_share_ids_clean, encode_share_code};
use retaim_proto::client::{DeckPayload, DeleteRoomOutcome, RoomCleanupHandle, ServerBotClient};
use serde_json::{Value, json};

use crate::checkpoint::{PresetConfig, try_load_meta_arch_cfg};
use crate::inference::{InferenceClient, InferenceServer, try_load_checkpoint_on_device};
use crate::search_nn::BeliefSearchConfig;
use crate::{LiveRoomConfig, civil_from_days, init_optimal_device, run_live_room_once};

const DEFAULT_SERVER_URL: &str = "https://play.piovium.org";
#[cfg(test)]
const SLOT_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(500);
const RECONCILE_POLL_INTERVAL: Duration = Duration::from_secs(2);
const CAPS_FAIL_LOG_COOLDOWN: Duration = Duration::from_secs(30);
const SLOT_CRASH_COOLDOWN: Duration = Duration::from_secs(15);
const SLOT_FAST_EXIT_SECS: u64 = 5;
const BLIND_BOX_HANDOVER_TTL_MS: u64 = 30_000;

struct SlotLockGuard {
    _file: File,
}

fn try_acquire_slot_lock(runs_dir: &Path, slot: usize) -> Result<Option<SlotLockGuard>, String> {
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

#[cfg(test)]
fn acquire_slot_lock_or_stop(
    runs_dir: &Path,
    slot: usize,
    shared: &SharedState,
    is_alive: impl Fn() -> bool,
    logger: Option<&SlotLogger>,
) -> Result<Option<SlotLockGuard>, String> {
    let mut waited = false;
    while !shared.is_stopping() && is_alive() {
        match try_acquire_slot_lock(runs_dir, slot)? {
            Some(guard) => {
                if waited && let Some(log) = logger {
                    log.log("Acquired slot lock; taking over slot for rolling handover.");
                }
                return Ok(Some(guard));
            }
            None => {
                if !waited {
                    waited = true;
                    if let Some(log) = logger {
                        log.log(
                            "Slot lock held by another koth process; waiting for rolling handover...",
                        );
                    }
                }
                let _ = shared.sleep_interruptible(SLOT_LOCK_POLL_INTERVAL);
            }
        }
    }
    Ok(None)
}

struct PidLockGuard {
    runs_dir: PathBuf,
    pid: u32,
    _file: File,
}

impl PidLockGuard {
    fn acquire(runs_dir: &Path) -> Result<Self, String> {
        let pid = std::process::id();
        let lock_path = runs_dir.join(format!("koth_pid_{pid}.lock"));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
        file.lock()
            .map_err(|e| format!("failed to lock {}: {e}", lock_path.display()))?;
        Ok(Self {
            runs_dir: runs_dir.to_path_buf(),
            pid,
            _file: file,
        })
    }
}

impl Drop for PidLockGuard {
    fn drop(&mut self) {
        let status_path = self.runs_dir.join(format!("koth_pid_{}.json", self.pid));
        let _ = fs::remove_file(status_path);
    }
}

fn is_pid_lock_alive(runs_dir: &Path, pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    let lock_path = runs_dir.join(format!("koth_pid_{pid}.lock"));
    let Ok(file) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
        return false;
    };
    matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock))
}

fn write_json_atomic(path: &Path, body: &Value) -> Result<(), String> {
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

fn write_pid_status_atomic(
    runs_dir: &Path,
    model: &ImmutableModel,
    target_rooms: usize,
    held_slots: &[usize],
) {
    let pid = std::process::id();
    let status_path = runs_dir.join(format!("koth_pid_{pid}.json"));
    let body = json!({
        "pid": pid,
        "tag": model.tag,
        "checkpoint": model.ckpt_path,
        "arch": model.arch,
        "target_rooms": target_rooms,
        "held_slots": held_slots,
        "updated_at": iso_timestamp_now(),
    });
    if let Err(e) = write_json_atomic(&status_path, &body) {
        eprintln!(
            "[RetaimAI koth] failed to update {}: {e}",
            status_path.display()
        );
    }
}

const DEFAULT_CHECKPOINT_TEMPLATE: &str = "checkpoints/pt_bw_d384_l6_univ_u{upd}.ema.safetensors";
const DEFAULT_SHARE_ID_REL: &str =
    "vendor/genius-invokation/packages/assets-manager/src/data/share_id.json";
const DEFAULT_CHS_NAMES_REL: &str =
    "vendor/genius-invokation/packages/assets-manager/src/data/CHS/names.json";

const BACKOFF_BASE_MS: u64 = 15_000;
const BACKOFF_MAX_MS: u64 = 60_000;
const BACKOFF_JITTER_MS: u64 = 3_000;
const SERVER_RETRY_SECS: u64 = 15;
const HEALTHY_SESSION_SECS: u64 = 60;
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

/// Pure KOTH state-transition logic (defend/swap/instant-forfeit rules).
#[inline]
fn should_release_blind_box_after_match(
    reveal_deck: bool,
    explicit_hide_slot: bool,
    streak_blind_threshold: u32,
    recorded_streak: u32,
) -> bool {
    reveal_deck
        && !explicit_hide_slot
        && (streak_blind_threshold == 0 || recorded_streak < streak_blind_threshold)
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

/// Truncate `s` to at most `max_chars` Unicode scalar values.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let mut out = String::with_capacity(s.len().min(max_chars * 4));
    for _ in 0..max_chars {
        match chars.next() {
            Some(ch) => out.push(ch),
            None => break,
        }
    }
    out
}

fn is_title_quote_or_bracket(ch: char) -> bool {
    matches!(
        ch,
        '「' | '」'
            | '『'
            | '』'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '"'
            | '\''
            | '（'
            | '）'
            | '('
            | ')'
            | '【'
            | '】'
            | '['
            | ']'
            | '《'
            | '》'
    )
}

/// Strip corner/book quotes from display deck labels (e.g. `「女士」` -> `女士`).
pub fn clean_deck_label(base_label: &str) -> String {
    base_label
        .chars()
        .filter(|ch| !matches!(ch, '「' | '」' | '『' | '』'))
        .collect()
}

/// Community 50-character single-glyph alias table keyed by official character ID.
/// Using official IDs avoids legacy 5-char truncation collisions (e.g. `黑蛇骑士·` 2504 vs 2604).
pub fn char_short_alias_by_id(char_id: u32) -> Option<&'static str> {
    Some(match char_id {
        1102 => "猫", // 迪奥娜
        1107 => "鹤", // 申鹤
        1204 => "公", // 达达利亚
        1205 => "心", // 珊瑚宫心海
        1210 => "龙", // 那维莱特
        1217 => "少", // 哥伦比娅
        1301 => "卢", // 迪卢克
        1314 => "仆", // 阿蕾奇诺
        1401 => "皇", // 菲谢尔
        1402 => "狼", // 雷泽
        1417 => "机", // 伊涅芙
        1418 => "灯", // 菲林斯
        1505 => "万", // 枫原万叶
        1506 => "散", // 流浪者
        1605 => "斗", // 荒泷一斗
        1703 => "草", // 纳西妲
        1706 => "海", // 艾尔海森
        1707 => "猫", // 绮良良
        1710 => "调", // 艾梅莉埃
        1711 => "鹿", // 菈乌玛
        2101 => "萤", // 愚人众·冰萤术士
        2102 => "女", // 「女士」
        2104 => "霜", // 愚人众·霜役人
        2202 => "镜", // 愚人众·藏镜仕女
        2203 => "水", // 深渊使徒·激流
        2204 => "鲸", // 吞星之鲸
        2207 => "鳄", // 圣骸角鳄
        2208 => "水", // 无相之水
        2301 => "债", // 愚人众·火之债务处理人
        2302 => "渊", // 深渊咏者·渊火
        2303 => "炽", // 镀金旅团·炽沙叙事人
        2304 => "蟹", // 铁甲熔火帝皇
        2305 => "火", // 蚀灭的源焰之主
        2401 => "拳", // 无相之雷
        2402 => "权", // 雷音权现
        2403 => "马", // 千年珍珠骏麟
        2404 => "萤", // 愚人众·雷萤术士
        2405 => "蝎", // 圣骸毒蝎
        2406 => "雷", // 深渊咏者·紫电
        2501 => "剑", // 魔偶剑鬼
        2502 => "特", // 特瓦林
        2503 => "蛇", // 圣骸飞蛇
        2504 => "斩", // 黑蛇骑士·斩风之剑
        2602 => "龙", // 若陀龙王
        2603 => "狗", // 黄金王兽
        2604 => "摧", // 黑蛇骑士·摧岩之钺
        2701 => "鸡", // 翠翎恐蕈
        2703 => "叶", // 镀金旅团·叶轮舞者
        2704 => "山", // 贪食匿叶龙山王
        2705 => "虎", // 圣骸牙兽
        1409 => "莎", // 丽莎
        2103 => "冰", // 无相之冰
        1105 => "绫", // 神里绫华
        1206 => "绫", // 神里绫人
        1712 => "蛇", // 奈芙尔
        2201 => "水", // 纯水精灵·洛蒂娅
        _ => return None,
    })
}

/// Community 50-character single-glyph alias table keyed by full CHS name
/// (plus unambiguous legacy 5-char truncated prefixes from earlier `slot*_deck.json` files).
pub fn char_short_alias_by_name(raw: &str) -> Option<&'static str> {
    let cleaned = clean_deck_label(raw.trim());
    Some(match cleaned.as_str() {
        "迪奥娜" => "猫",
        "申鹤" => "鹤",
        "达达利亚" => "公",
        "珊瑚宫心海" => "心",
        "那维莱特" => "龙",
        "哥伦比娅" => "少",
        "迪卢克" => "卢",
        "阿蕾奇诺" => "仆",
        "菲谢尔" => "皇",
        "雷泽" => "狼",
        "伊涅芙" => "机",
        "菲林斯" => "灯",
        "枫原万叶" => "万",
        "流浪者" => "散",
        "荒泷一斗" => "斗",
        "纳西妲" => "草",
        "艾尔海森" => "海",
        "绮良良" => "猫",
        "艾梅莉埃" => "调",
        "菈乌玛" => "鹿",
        "愚人众·冰萤术士" | "愚人众·冰" => "萤",
        "女士" => "女",
        "愚人众·霜役人" | "愚人众·霜" => "霜",
        "愚人众·藏镜仕女" | "愚人众·藏" => "镜",
        "深渊使徒·激流" | "深渊使徒·" => "水",
        "吞星之鲸" => "鲸",
        "圣骸角鳄" => "鳄",
        "无相之水" => "水",
        "愚人众·火之债务处理人" | "愚人众·火" => "债",
        "深渊咏者·渊火" | "深渊咏者·渊" => "渊",
        "镀金旅团·炽沙叙事人" | "镀金旅团·炽" => "炽",
        "铁甲熔火帝皇" | "铁甲熔火帝" => "蟹",
        "蚀灭的源焰之主" | "蚀灭的源焰" => "火",
        "无相之雷" => "拳",
        "雷音权现" => "权",
        "千年珍珠骏麟" | "千年珍珠骏" => "马",
        "愚人众·雷萤术士" | "愚人众·雷" => "萤",
        "圣骸毒蝎" => "蝎",
        "深渊咏者·紫电" | "深渊咏者·紫" => "雷",
        "魔偶剑鬼" => "剑",
        "特瓦林" => "特",
        "圣骸飞蛇" => "蛇",
        "黑蛇骑士·斩风之剑" => "斩",
        "若陀龙王" => "龙",
        "黄金王兽" => "狗",
        "黑蛇骑士·摧岩之钺" => "摧",
        "翠翎恐蕈" => "鸡",
        "镀金旅团·叶轮舞者" | "镀金旅团·叶" => "叶",
        "贪食匿叶龙山王" | "贪食匿叶龙" => "山",
        "圣骸牙兽" => "虎",
        "丽莎" => "莎",
        "无相之冰" => "冰",
        "神里绫华" => "绫",
        "神里绫人" => "绫",
        "奈芙尔" => "蛇",
        "纯水精灵·洛蒂娅" | "纯水精灵·" => "水",
        _ => return None,
    })
}

fn first_clean_glyph(part: &str) -> Option<char> {
    part.chars()
        .find(|ch| !ch.is_whitespace() && !is_title_quote_or_bracket(*ch) && *ch != '·')
        .or_else(|| part.chars().next())
}

/// Derive short slash-initials tag using the community single-glyph alias table.
pub fn short_deck_tag(base_label: &str) -> String {
    let parts: Vec<&str> = base_label
        .split('/')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() >= 2 {
        let mut out = String::new();
        for p in parts {
            if let Some(alias) = char_short_alias_by_name(p) {
                out.push_str(alias);
            } else if let Some(ch) = first_clean_glyph(p) {
                out.push(ch);
            }
        }
        out
    } else if let Some(alias) = char_short_alias_by_name(base_label) {
        alias.to_string()
    } else {
        let cleaned: String = base_label
            .chars()
            .filter(|ch| !is_title_quote_or_bracket(*ch))
            .collect();
        truncate_chars(&cleaned, 3)
    }
}

/// Derive short deck tag preferring exact official character IDs (immune to legacy truncation).
pub fn short_deck_tag_for_chars(
    chars: &[u32; 3],
    base_label: &str,
    names_map: &HashMap<String, String>,
) -> String {
    let label_parts: Vec<&str> = base_label
        .split('/')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    let mut out = String::new();
    for (idx, &cid) in chars.iter().enumerate() {
        if let Some(alias) = char_short_alias_by_id(cid) {
            out.push_str(alias);
            continue;
        }
        let cid_key = cid.to_string();
        if let Some(name) = names_map.get(&cid_key).map(String::as_str)
            && !name.is_empty()
        {
            if let Some(alias) = char_short_alias_by_name(name) {
                out.push_str(alias);
            } else if let Some(ch) = first_clean_glyph(name) {
                out.push(ch);
            }
            continue;
        }
        if let Some(part) = label_parts.get(idx) {
            if let Some(alias) = char_short_alias_by_name(part) {
                out.push_str(alias);
            } else if let Some(ch) = first_clean_glyph(part) {
                out.push(ch);
            }
        }
    }
    if out.is_empty() {
        short_deck_tag(base_label)
    } else {
        out
    }
}

/// Strip hyphens and whitespace from a version tag (e.g. `v6-u2000` -> `v6u2000`).
pub fn compact_version_tag(tag: &str) -> String {
    tag.chars()
        .filter(|ch| !ch.is_whitespace() && *ch != '-')
        .collect()
}

fn is_compact_koth_bot_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('#') else {
        return false;
    };
    rest.starts_with(|c: char| c.is_ascii_digit())
        && rest
            .as_bytes()
            .windows(2)
            .any(|w| w[0] == b'v' && w[1].is_ascii_digit())
}

/// Build the public KOTH room title capped at 60 Unicode scalar values.
#[cfg(test)]
pub fn format_room_title(
    slot: usize,
    base_label: &str,
    streak: u32,
    tag: &str,
    reveal_deck: bool,
) -> String {
    let cleaned_label = clean_deck_label(base_label);
    let version = compact_version_tag(tag);
    let prefix = if streak >= 1 {
        format!("#{slot}🔥{streak}")
    } else {
        format!("#{slot}")
    };
    let raw = if reveal_deck {
        let short_tag = short_deck_tag(&cleaned_label);
        format!("{prefix}{short_tag}{version}")
    } else {
        format!("{prefix}{version}")
    };
    truncate_chars(&raw, 60)
}

/// Build the public KOTH room title preferring official character IDs for single-glyph aliases.
#[cfg(test)]
pub fn format_room_title_for_chars(
    slot: usize,
    chars: &[u32; 3],
    base_label: &str,
    streak: u32,
    tag: &str,
    reveal_deck: bool,
    names_map: &HashMap<String, String>,
) -> String {
    format_room_title_for_slot(
        slot,
        chars,
        base_label,
        streak,
        tag,
        reveal_deck,
        false,
        names_map,
    )
}

/// Build the public KOTH room title with an optional `⚡` badge for AI-forged decks (hidden under blind-box).
#[allow(clippy::too_many_arguments)]
pub fn format_room_title_for_slot(
    slot: usize,
    chars: &[u32; 3],
    base_label: &str,
    streak: u32,
    tag: &str,
    reveal_deck: bool,
    is_forge: bool,
    names_map: &HashMap<String, String>,
) -> String {
    let cleaned_label = clean_deck_label(base_label);
    let version = compact_version_tag(tag);
    let prefix = if streak >= 1 {
        format!("#{slot}🔥{streak}")
    } else {
        format!("#{slot}")
    };
    let raw = if reveal_deck {
        let short_tag = short_deck_tag_for_chars(chars, &cleaned_label, names_map);
        let badge = if is_forge { "⚡" } else { "" };
        format!("{prefix}{badge}{short_tag}{version}")
    } else {
        format!("{prefix}{version}")
    };
    truncate_chars(&raw, 60)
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
fn canonical_trio(chars: &[u32; 3]) -> [u32; 3] {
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
struct ForgeSubOutcome {
    persisted: SlotDeckConfig,
    substituted: bool,
    dup_count: usize,
    picked_name: Option<String>,
    pool_warning: Option<String>,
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
fn persist_swap_with_forge_dedup(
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
    let my_who = hints.my_who.or_else(|| {
        players_meta.iter().find_map(|p| {
            let name = p.get("name")?.as_str()?;
            if name.contains(bot_prefix) || name.starts_with('🤖') || is_compact_koth_bot_name(name)
            {
                p.get("who").and_then(Value::as_u64).map(|w| w as usize)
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

fn read_slot_deck(path: &Path) -> Result<SlotDeckConfig, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    SlotDeckConfig::from_json(&val)
}

#[derive(Debug, Clone)]
struct KothConfig {
    slots: Vec<usize>,
    max_rooms: Option<usize>,
    caps_file: Option<PathBuf>,
    instance: Option<String>,
    keep_alive_at_zero: bool,
    checkpoint: Option<PathBuf>,
    checkpoint_template: PathBuf,
    tag: Option<String>,
    deck_code: Option<String>,
    deck_label: Option<String>,
    server_url: String,
    runs_dir: PathBuf,
    search_worlds: usize,
    search_sims: usize,
    search_max_actions: usize,
    preset: Option<String>,
    precision: Option<String>,
    native_metal: bool,
    fast_leaf_ckpt: Option<String>,
    reveal_deck: bool,
    keep_forfeit: bool,
    streak_blind_threshold: u32,
    max_blind_box_rooms: usize,
    hide_deck_slots: HashSet<usize>,
    opp_oracle_leaf: bool,
    ood_tail_threshold: f32,
    root_min_keep: usize,
    opp_burst_tilt: f32,
    opp_tech_floor: f32,
    adaptive_budget: bool,
    belief_hand_order: bool,
    weight_opp_templates: bool,
    meucci_ep: bool,
    rpo_mcts: bool,
    dro_beta: f32,
    mg_round_cutoff: bool,
    na_st_mpc_rho: f32,
    quantal_eps_pool: f32,
    mps_prior_weight: f32,
    mps_prior_path: Option<String>,
    public_obs_merge: bool,
    stratified_roll_crn: bool,
    use_sym_oracle_leaf: bool,
    names_json: Option<PathBuf>,
    share_id_json: Option<PathBuf>,
    forge_decks: Option<PathBuf>,
    max_dup_trios: usize,
    refresh_stale_forge: bool,
}

fn print_usage() {
    println!(
        "\
Usage: retaim-ai koth [OPTIONS]

Options:
  --slots <spec>               Candidate room slots (e.g. 1..8, 1..=8, 1,2,3; default: 1)
  --slot <N>                   Single room slot number (alias for --slots <N>)
  --max-rooms <N>              Max concurrent rooms to hold from --slots (default: all slots in --slots)
  --caps-file <path>           Optional JSON map {{ \"<instance|tag>\": <max_rooms> }} polled every 2s (opt-in)
  --instance <name>            Optional instance key override for --caps-file (default: compact tag)
  --keep-alive-at-zero         Stay alive at 0 rooms instead of exiting cleanly when target reaches 0
  --checkpoint <path>          Direct immutable checkpoint path (overrides template & current_deployed_upd.txt)
  --checkpoint-template <path> Template with {{upd}} placeholder read once at startup (default: {DEFAULT_CHECKPOINT_TEMPLATE})
  --tag <str>                  Room label tag (e.g. v5-u5725; auto-derived from checkpoint if omitted)
  --deck-code <68-char>        Seed share code used when slot<N>_deck.json does not exist yet
  --deck-label <str>           Label for the seed deck (default: 种子卡组)
  --server <url>               Game server URL (default: {DEFAULT_SERVER_URL})
  --runs-dir <path>            State/log directory (default: runs)
  --preset <name>              Optional preset fallback for model dims
  --precision <f16|bf16|f32>   Optional inference precision override
  --native-metal               Use native Apple Silicon Metal engine (zero Burn dispatch overhead)
  --fast-leaf-ckpt <path>      Optional distilled FastLeaf checkpoint routed for d >= 2 leaves
  --hide-deck                  Omit deck character names from public room title
  --hide-deck-slots <spec>     Slot spec permanently run as blind-box (hidden deck + keep_forfeit)
  --reveal-deck                Include deck character names in public room title (default)
  --streak-blind-threshold <N> Turn rooms blind-box & keep_forfeit at win streak >= N (default: 6; 0 disables)
  --max-blind-box-rooms <N>    Cap simultaneous blind-box rooms (default: 4; 0 unlimited)
  --keep-forfeit               Keep current deck and streak on instant forfeit (default: swap_forfeit)
  Search flags (KOTH defaults: worlds=32, sims=128, max-actions=24):
{}  --names-json <path>          Path to CHS names.json (default: {DEFAULT_CHS_NAMES_REL})
  --share-id-json <path>       Optional path to share_id.json override
  --forge-decks <path.toml>    Optional TOML pool of AI-forged decks substituted on duplicate-trio swaps (reloaded dynamically)
  --max-dup-trios <N>          Max other slots allowed to hold the same trio before substituting a forge deck (default: 1; 0 disables)
  --refresh-stale-forge        Allow auto-refreshing stale forge decks even when win_streak > 0 (default: win_streak == 0 only)
  -h, --help                   Show this help message and exit",
        retaim_search::generated_cli::SEARCH_USAGE_LINES
    );
}

fn require_flag_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    let val = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    if val.is_empty() {
        return Err(format!("empty value for {flag}"));
    }
    *i += 1;
    Ok(val.clone())
}

fn parse_koth_args(args: &[String]) -> Result<Option<KothConfig>, String> {
    let mut cfg = KothConfig {
        slots: vec![1],
        max_rooms: None,
        caps_file: None,
        instance: None,
        keep_alive_at_zero: false,
        checkpoint: None,
        checkpoint_template: PathBuf::from(DEFAULT_CHECKPOINT_TEMPLATE),
        tag: None,
        deck_code: None,
        deck_label: None,
        server_url: DEFAULT_SERVER_URL.to_string(),
        runs_dir: PathBuf::from("runs"),
        search_worlds: 32,
        search_sims: 128,
        search_max_actions: 24,
        preset: None,
        precision: None,
        native_metal: false,
        fast_leaf_ckpt: None,
        reveal_deck: true,
        keep_forfeit: false,
        streak_blind_threshold: 6,
        max_blind_box_rooms: 4,
        hide_deck_slots: HashSet::new(),
        opp_oracle_leaf: false,
        ood_tail_threshold: BeliefSearchConfig::default().ood_tail_threshold,
        root_min_keep: BeliefSearchConfig::default().root_min_keep,
        opp_burst_tilt: BeliefSearchConfig::default().opp_burst_tilt,
        opp_tech_floor: BeliefSearchConfig::default().opp_tech_floor,
        adaptive_budget: BeliefSearchConfig::default().adaptive_budget,
        belief_hand_order: BeliefSearchConfig::default().belief_hand_order,
        weight_opp_templates: BeliefSearchConfig::default().weight_opp_templates,
        meucci_ep: BeliefSearchConfig::default().meucci_ep,
        rpo_mcts: BeliefSearchConfig::default().rpo_mcts,
        dro_beta: BeliefSearchConfig::default().dro_beta,
        mg_round_cutoff: BeliefSearchConfig::default().mg_round_cutoff,
        na_st_mpc_rho: BeliefSearchConfig::default().na_st_mpc_rho,
        quantal_eps_pool: BeliefSearchConfig::default().quantal_eps_pool,
        mps_prior_weight: BeliefSearchConfig::default().mps_prior_weight,
        mps_prior_path: BeliefSearchConfig::default().mps_prior_path,
        public_obs_merge: BeliefSearchConfig::default().public_obs_merge,
        stratified_roll_crn: BeliefSearchConfig::default().stratified_roll_crn,
        use_sym_oracle_leaf: BeliefSearchConfig::default().use_sym_oracle_leaf,
        names_json: None,
        share_id_json: None,
        forge_decks: None,
        max_dup_trios: 1,
        refresh_stale_forge: false,
    };

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--slots" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.slots = parse_slots_spec(&raw)?;
            }
            "--slot" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                let n: usize = raw
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid value for --slot: `{raw}`"))?;
                cfg.slots = vec![n];
            }
            "--max-rooms" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                let n: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --max-rooms: `{raw}`"))?;
                cfg.max_rooms = Some(n);
            }
            "--caps-file" => {
                cfg.caps_file = Some(PathBuf::from(require_flag_val(args, &mut i, arg)?));
            }
            "--instance" => {
                cfg.instance = Some(require_flag_val(args, &mut i, arg)?);
            }
            "--keep-alive-at-zero" => cfg.keep_alive_at_zero = true,
            "--checkpoint" => {
                cfg.checkpoint = Some(PathBuf::from(require_flag_val(args, &mut i, arg)?));
            }
            "--checkpoint-template" => {
                cfg.checkpoint_template = PathBuf::from(require_flag_val(args, &mut i, arg)?);
            }
            "--tag" => {
                cfg.tag = Some(require_flag_val(args, &mut i, arg)?);
            }
            "--deck-code" => {
                cfg.deck_code = Some(require_flag_val(args, &mut i, arg)?.trim().to_string());
            }
            "--deck-label" => {
                cfg.deck_label = Some(require_flag_val(args, &mut i, arg)?);
            }
            "--server" => {
                cfg.server_url = require_flag_val(args, &mut i, arg)?
                    .trim_end_matches('/')
                    .to_string();
            }
            "--runs-dir" => {
                cfg.runs_dir = PathBuf::from(require_flag_val(args, &mut i, arg)?);
            }
            "--search-worlds" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.search_worlds = raw
                    .parse()
                    .ok()
                    .filter(|&n| (1..=crate::search_nn::MAX_PARTICLES).contains(&n))
                    .ok_or_else(|| {
                        format!(
                            "invalid --search-worlds: `{raw}` (expected 1..={})",
                            crate::search_nn::MAX_PARTICLES
                        )
                    })?;
            }
            "--search-sims" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.search_sims = raw
                    .parse()
                    .map_err(|_| format!("invalid --search-sims: `{raw}`"))?;
            }
            "--search-max-actions" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.search_max_actions = raw
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --search-max-actions: `{raw}`"))?;
            }
            "--preset" => {
                cfg.preset = Some(require_flag_val(args, &mut i, arg)?);
            }
            "--precision" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                let parsed: crate::checkpoint::InferPrecision = raw.parse()?;
                cfg.precision = Some(parsed.as_str().to_string());
            }
            "--native-metal" => cfg.native_metal = true,
            "--fast-leaf-ckpt" => {
                cfg.fast_leaf_ckpt = Some(require_flag_val(args, &mut i, arg)?);
            }
            "--hide-deck" => cfg.reveal_deck = false,
            "--hide-deck-slots" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.hide_deck_slots = parse_slots_spec(&raw)?.into_iter().collect();
            }
            "--reveal-deck" => cfg.reveal_deck = true,
            "--streak-blind-threshold" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.streak_blind_threshold = raw
                    .parse()
                    .map_err(|_| format!("invalid --streak-blind-threshold: `{raw}`"))?;
            }
            "--max-blind-box-rooms" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.max_blind_box_rooms = raw
                    .parse()
                    .map_err(|_| format!("invalid --max-blind-box-rooms: `{raw}`"))?;
            }
            "--keep-forfeit" => cfg.keep_forfeit = true,
            "--names-json" => {
                cfg.names_json = Some(PathBuf::from(require_flag_val(args, &mut i, arg)?));
            }
            "--share-id-json" => {
                cfg.share_id_json = Some(PathBuf::from(require_flag_val(args, &mut i, arg)?));
            }
            "--forge-decks" => {
                cfg.forge_decks = Some(PathBuf::from(require_flag_val(args, &mut i, arg)?));
            }
            "--max-dup-trios" => {
                let raw = require_flag_val(args, &mut i, arg)?;
                cfg.max_dup_trios = raw
                    .parse()
                    .map_err(|_| format!("invalid --max-dup-trios: `{raw}`"))?;
            }
            "--refresh-stale-forge" => cfg.refresh_stale_forge = true,
            other => {
                let mut tmp_scfg = BeliefSearchConfig {
                    num_worlds: cfg.search_worlds,
                    sims_per_world: cfg.search_sims,
                    max_considered_actions: cfg.search_max_actions,
                    use_opp_oracle_leaf: cfg.opp_oracle_leaf,
                    ood_tail_threshold: cfg.ood_tail_threshold,
                    root_min_keep: cfg.root_min_keep,
                    opp_burst_tilt: cfg.opp_burst_tilt,
                    opp_tech_floor: cfg.opp_tech_floor,
                    adaptive_budget: cfg.adaptive_budget,
                    belief_hand_order: cfg.belief_hand_order,
                    weight_opp_templates: cfg.weight_opp_templates,
                    meucci_ep: cfg.meucci_ep,
                    rpo_mcts: cfg.rpo_mcts,
                    dro_beta: cfg.dro_beta,
                    mg_round_cutoff: cfg.mg_round_cutoff,
                    na_st_mpc_rho: cfg.na_st_mpc_rho,
                    quantal_eps_pool: cfg.quantal_eps_pool,
                    mps_prior_weight: cfg.mps_prior_weight,
                    mps_prior_path: cfg.mps_prior_path.clone(),
                    public_obs_merge: cfg.public_obs_merge,
                    stratified_roll_crn: cfg.stratified_roll_crn,
                    use_sym_oracle_leaf: cfg.use_sym_oracle_leaf,
                    ..BeliefSearchConfig::default()
                };
                let val_opt = if retaim_search::generated_cli::SEARCH_VALUE_FLAGS.contains(&other) {
                    Some(require_flag_val(args, &mut i, other)?)
                } else {
                    None
                };
                if retaim_search::generated_cli::apply_search_flag(
                    &mut tmp_scfg,
                    other,
                    "",
                    val_opt.as_deref(),
                )? {
                    cfg.search_worlds = tmp_scfg.num_worlds;
                    cfg.search_sims = tmp_scfg.sims_per_world;
                    cfg.search_max_actions = tmp_scfg.max_considered_actions;
                    cfg.opp_oracle_leaf = tmp_scfg.use_opp_oracle_leaf;
                    cfg.ood_tail_threshold = tmp_scfg.ood_tail_threshold;
                    cfg.root_min_keep = tmp_scfg.root_min_keep;
                    cfg.opp_burst_tilt = tmp_scfg.opp_burst_tilt;
                    cfg.opp_tech_floor = tmp_scfg.opp_tech_floor;
                    cfg.adaptive_budget = tmp_scfg.adaptive_budget;
                    cfg.belief_hand_order = tmp_scfg.belief_hand_order;
                    cfg.weight_opp_templates = tmp_scfg.weight_opp_templates;
                    cfg.meucci_ep = tmp_scfg.meucci_ep;
                    cfg.rpo_mcts = tmp_scfg.rpo_mcts;
                    cfg.dro_beta = tmp_scfg.dro_beta;
                    cfg.mg_round_cutoff = tmp_scfg.mg_round_cutoff;
                    cfg.na_st_mpc_rho = tmp_scfg.na_st_mpc_rho;
                    cfg.quantal_eps_pool = tmp_scfg.quantal_eps_pool;
                    cfg.mps_prior_weight = tmp_scfg.mps_prior_weight;
                    cfg.mps_prior_path = tmp_scfg.mps_prior_path;
                    cfg.public_obs_merge = tmp_scfg.public_obs_merge;
                    cfg.stratified_roll_crn = tmp_scfg.stratified_roll_crn;
                    cfg.use_sym_oracle_leaf = tmp_scfg.use_sym_oracle_leaf;
                } else {
                    return Err(format!("unknown option `{other}`"));
                }
            }
        }
        i += 1;
    }
    Ok(Some(cfg))
}

#[derive(Debug, Clone)]
struct ResolvedModel {
    ckpt_path: String,
    tag: String,
    upd_num: Option<u64>,
}

fn parse_upd_from_filename(path: &Path) -> Option<u64> {
    let fname = path.file_name()?.to_string_lossy();
    let idx = fname.rfind("_u")?;
    let rest = &fname[idx + 2..];
    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return None;
    }
    rest[..digits_len].parse::<u64>().ok()
}

fn default_tag_prefix(ckpt_path: &Path) -> &'static str {
    if let Some(fname) = ckpt_path
        .file_name()
        .map(|f| f.to_string_lossy().to_ascii_lowercase())
    {
        if fname.contains("_v9") || fname.contains("-v9") || fname.contains("v9_") {
            return "v9";
        }
        if fname.contains("_v8") || fname.contains("-v8") || fname.contains("v8_") {
            return "v8";
        }
    }
    let arch_hdr = ckpt_path
        .exists()
        .then(|| {
            crate::model::read_safetensors_header(ckpt_path)
                .ok()
                .and_then(|hdr| crate::model::safetensors_metadata(&hdr).remove("arch"))
        })
        .flatten();
    if arch_hdr
        .as_deref()
        .is_some_and(|a| a == crate::model_v9::ARCH_V9_NAME)
    {
        return "v9";
    }
    if arch_hdr
        .as_deref()
        .is_some_and(|a| a == crate::model_v7::ARCH_V7_NAME)
    {
        "v7"
    } else {
        "v6"
    }
}

fn resolve_checkpoint_and_tag(cfg: &KothConfig, upd_path: &Path) -> Result<ResolvedModel, String> {
    if let Some(ref direct) = cfg.checkpoint {
        let upd_num = parse_upd_from_filename(direct);
        let prefix = default_tag_prefix(direct);
        let tag = cfg.tag.clone().unwrap_or_else(|| {
            upd_num.map_or_else(|| prefix.to_string(), |u| format!("{prefix}-u{u}"))
        });
        return Ok(ResolvedModel {
            ckpt_path: direct.to_string_lossy().to_string(),
            tag,
            upd_num,
        });
    }
    let upd_raw = fs::read_to_string(upd_path)
        .map_err(|_| format!("neither --checkpoint nor {} exists", upd_path.display()))?;
    let upd = upd_raw.trim();
    if upd.is_empty() {
        return Err(format!("{} is empty", upd_path.display()));
    }
    let tmpl = cfg.checkpoint_template.to_string_lossy();
    let ckpt_path = tmpl.replace("{upd}", upd);
    let upd_num = upd.parse::<u64>().ok();
    let prefix = default_tag_prefix(Path::new(&ckpt_path));
    let tag = cfg.tag.clone().unwrap_or_else(|| {
        if upd_num.is_some() {
            format!("{prefix}-u{upd}")
        } else {
            format!("{prefix}-{upd}")
        }
    });
    Ok(ResolvedModel {
        ckpt_path,
        tag,
        upd_num,
    })
}

fn resolve_arch_for_checkpoint(
    ckpt_path: &str,
    preset_cfg: &PresetConfig,
) -> Result<(usize, usize, usize, bool), String> {
    let saved = try_load_meta_arch_cfg(ckpt_path)?;
    let d_model = saved.map_or(preset_cfg.d_model, |a| a.0);
    let n_heads = saved.map_or(preset_cfg.n_heads, |a| a.1);
    let n_layers = saved.map_or(preset_cfg.n_layers, |a| a.2);
    let use_relu_sq = saved.map_or(preset_cfg.use_relu_sq, |a| a.3);
    if d_model == 0 || n_heads == 0 || n_layers == 0 || !d_model.is_multiple_of(n_heads) {
        return Err(format!(
            "invalid model dimensions for {ckpt_path}: d_model={d_model} n_heads={n_heads} n_layers={n_layers}"
        ));
    }
    Ok((d_model, n_heads, n_layers, use_relu_sq))
}

struct SlotLogger {
    slot: usize,
    file: Mutex<File>,
}

impl SlotLogger {
    fn open(slot: usize, path: &Path) -> Result<Self, String> {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        Ok(Self {
            slot,
            file: Mutex::new(f),
        })
    }

    fn log(&self, line: &str) {
        let msg = format!("[{}] [slot{}] {line}\n", iso_timestamp_now(), self.slot);
        if let Ok(mut f) = self.file.lock() {
            let _ = f.write_all(msg.as_bytes());
            let _ = f.flush();
        }
        print!("{msg}");
        let _ = std::io::stdout().flush();
    }
}

#[derive(Debug, Clone)]
struct ImmutableModel {
    ckpt_path: String,
    ckpt_name: String,
    tag: String,
    upd_num: Option<u64>,
    arch: String,
}

fn resolve_target_rooms_from_caps_file(
    path: &Path,
    keys: &[&str],
    default_cap: usize,
) -> Result<usize, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("caps file {} must be a JSON object", path.display()))?;
    for (k, v) in obj {
        if v.as_u64().is_none() {
            return Err(format!(
                "caps file {} entry `{k}` must be a non-negative integer",
                path.display()
            ));
        }
    }
    for &key in keys {
        if let Some(cap) = obj.get(key).and_then(Value::as_u64) {
            return Ok(cap as usize);
        }
    }
    // Omitted key keeps CLI default so a typo never drains/kills a live server.
    Ok(default_cap)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BlindSeatEntry {
    pid: u32,
    handover_until_ms: Option<u64>,
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn open_and_lock_blind_store(runs_dir: &Path) -> Result<File, String> {
    let lock_path = runs_dir.join("blind_box_seats.lock");
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("failed to lock {}: {e}", lock_path.display()))?;
    Ok(file)
}

fn load_blind_seats(runs_dir: &Path) -> BTreeMap<usize, BlindSeatEntry> {
    let path = runs_dir.join("blind_box_seats.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return BTreeMap::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return BTreeMap::new();
    };
    let Some(obj) = val.get("slots").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let Ok(slot) = k.parse::<usize>() else {
            continue;
        };
        let Some(pid) = v.get("pid").and_then(Value::as_u64).map(|p| p as u32) else {
            continue;
        };
        let handover_until_ms = v.get("handover_until_ms").and_then(Value::as_u64);
        out.insert(
            slot,
            BlindSeatEntry {
                pid,
                handover_until_ms,
            },
        );
    }
    out
}

fn save_blind_seats(runs_dir: &Path, slots: &BTreeMap<usize, BlindSeatEntry>) {
    let path = runs_dir.join("blind_box_seats.json");
    let mut map = serde_json::Map::with_capacity(slots.len());
    for (&slot, entry) in slots {
        map.insert(
            slot.to_string(),
            json!({
                "pid": entry.pid,
                "handover_until_ms": entry.handover_until_ms,
            }),
        );
    }
    let body = json!({ "slots": Value::Object(map) });
    if let Err(e) = write_json_atomic(&path, &body) {
        eprintln!("[RetaimAI koth] failed to write {}: {e}", path.display());
    }
}

fn prune_blind_seats(slots: &mut BTreeMap<usize, BlindSeatEntry>, runs_dir: &Path, now_ms: u64) {
    slots.retain(|_, entry| match entry.handover_until_ms {
        Some(until) => now_ms < until,
        None => is_pid_lock_alive(runs_dir, entry.pid),
    });
}

#[allow(clippy::too_many_arguments)]
fn claim_or_release_blind_box_with_pid(
    runs_dir: &Path,
    slot: usize,
    my_pid: u32,
    now_ms: u64,
    global_hide: bool,
    explicit_hide_slot: bool,
    qualifies_streak: bool,
    max_blind_box_rooms: usize,
) -> (bool, usize) {
    let _guard = match open_and_lock_blind_store(runs_dir) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[RetaimAI koth] blind-box lock error: {e}");
            return (global_hide || explicit_hide_slot, 0);
        }
    };
    let mut slots = load_blind_seats(runs_dir);
    prune_blind_seats(&mut slots, runs_dir, now_ms);
    if global_hide {
        return (true, slots.len());
    }
    let is_blind = if explicit_hide_slot {
        slots.insert(
            slot,
            BlindSeatEntry {
                pid: my_pid,
                handover_until_ms: None,
            },
        );
        true
    } else if !qualifies_streak {
        if slots
            .get(&slot)
            .is_some_and(|e| e.pid == my_pid || e.handover_until_ms.is_some())
        {
            slots.remove(&slot);
        }
        false
    } else if (slots.contains_key(&slot)
        && (max_blind_box_rooms == 0 || slots.len() <= max_blind_box_rooms))
        || max_blind_box_rooms == 0
        || slots.len() < max_blind_box_rooms
    {
        slots.insert(
            slot,
            BlindSeatEntry {
                pid: my_pid,
                handover_until_ms: None,
            },
        );
        true
    } else {
        if slots
            .get(&slot)
            .is_some_and(|e| e.pid == my_pid || e.handover_until_ms.is_some())
        {
            slots.remove(&slot);
        }
        false
    };
    save_blind_seats(runs_dir, &slots);
    (is_blind, slots.len())
}

fn release_blind_box_with_pid(
    runs_dir: &Path,
    slot: usize,
    my_pid: u32,
    now_ms: u64,
    global_hide: bool,
    _explicit_hide_slot: bool,
    preserve_for_handover: bool,
) {
    if global_hide {
        return;
    }
    let _guard = match open_and_lock_blind_store(runs_dir) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[RetaimAI koth] blind-box lock error on release: {e}");
            return;
        }
    };
    let mut slots = load_blind_seats(runs_dir);
    prune_blind_seats(&mut slots, runs_dir, now_ms);
    // Never delete or overwrite a live successor PID's blind-box lease during blue-green handover.
    if slots.get(&slot).is_some_and(|e| e.pid != my_pid) {
        return;
    }
    if preserve_for_handover {
        if let Some(entry) = slots.get_mut(&slot)
            && entry.pid == my_pid
        {
            entry.handover_until_ms = Some(now_ms.saturating_add(BLIND_BOX_HANDOVER_TTL_MS));
        }
    } else if slots.get(&slot).is_some_and(|e| e.pid == my_pid) {
        slots.remove(&slot);
    }
    save_blind_seats(runs_dir, &slots);
}

fn rank_slots_for_shrink(candidates: &[(usize, bool, bool, u32)]) -> Vec<usize> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by_key(|&(slot, in_match, is_blind, streak)| {
        (in_match, is_blind, streak, Reverse(slot))
    });
    sorted.into_iter().map(|(slot, ..)| slot).collect()
}

struct ActiveRoomEntry {
    slot: usize,
    handle: RoomCleanupHandle,
    in_match: Arc<AtomicBool>,
    slot_stop: Arc<AtomicBool>,
}

struct SharedState {
    shutdown: AtomicBool,
    shutdown_lock: Mutex<()>,
    shutdown_cv: Condvar,
    slot_stops: Mutex<HashMap<usize, Arc<AtomicBool>>>,
    active_rooms: Mutex<HashMap<i64, ActiveRoomEntry>>,
    retry_rooms: Mutex<Vec<(usize, RoomCleanupHandle)>>,
    reclaim_handle: Mutex<Option<thread::JoinHandle<()>>>,
    stolen_lock: Mutex<()>,
    forge_lock: Mutex<()>,
}

impl SharedState {
    /// Atomically mark shutdown and flip every registered `slot_stop` while holding
    /// `shutdown_lock` so `shutdown_cv` never suffers a lost wakeup.
    fn trigger_shutdown(&self) -> bool {
        let _guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        let already = self.shutdown.swap(true, Ordering::SeqCst);
        let stops = self.slot_stops.lock().unwrap_or_else(|e| e.into_inner());
        for stop in stops.values() {
            stop.store(true, Ordering::SeqCst);
        }
        drop(stops);
        self.shutdown_cv.notify_all();
        already
    }

    fn register_slot_stop(&self, slot: usize, stop: Arc<AtomicBool>) {
        let _guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.shutdown.load(Ordering::SeqCst) {
            stop.store(true, Ordering::SeqCst);
        }
        self.slot_stops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(slot, stop);
    }

    fn unregister_slot_stop(&self, slot: usize) {
        self.slot_stops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&slot);
    }

    fn notify_reconciler(&self) {
        let _guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shutdown_cv.notify_all();
    }

    fn wait_reconciler(&self, dur: Duration) {
        if self.shutdown.load(Ordering::SeqCst) || dur.is_zero() {
            return;
        }
        let guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.shutdown.load(Ordering::SeqCst) {
            return;
        }
        let _ = self
            .shutdown_cv
            .wait_timeout(guard, dur)
            .unwrap_or_else(|e| e.into_inner());
    }

    #[cfg(test)]
    fn sleep_interruptible(&self, dur: Duration) -> bool {
        let dummy = AtomicBool::new(false);
        self.sleep_slot_interruptible(&dummy, dur)
    }

    fn sleep_slot_interruptible(&self, slot_stop: &AtomicBool, dur: Duration) -> bool {
        if self.shutdown.load(Ordering::SeqCst) || slot_stop.load(Ordering::SeqCst) {
            return false;
        }
        if dur.is_zero() {
            return true;
        }
        let deadline = Instant::now() + dur;
        let mut guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.shutdown.load(Ordering::SeqCst) || slot_stop.load(Ordering::SeqCst) {
                return false;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return true;
            };
            if remaining.is_zero() {
                return true;
            }
            let (next_guard, _) = self
                .shutdown_cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    fn is_stopping(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    fn reclaim_stopped_idle_rooms(&self, reason: &str) {
        let max_passes = if self.is_stopping() { 3 } else { 1 };
        let global_stop = self.is_stopping();
        for pass in 0..max_passes {
            let mut drained: Vec<(usize, RoomCleanupHandle)> = {
                let mut rooms = self.active_rooms.lock().unwrap_or_else(|e| e.into_inner());
                let target_rids: Vec<i64> = rooms
                    .iter()
                    .filter(|(_, entry)| {
                        (global_stop || entry.slot_stop.load(Ordering::SeqCst))
                            && !entry.in_match.load(Ordering::SeqCst)
                    })
                    .map(|(&rid, _)| rid)
                    .collect();
                target_rids
                    .into_iter()
                    .filter_map(|rid| rooms.remove(&rid).map(|e| (e.slot, e.handle)))
                    .collect()
            };
            {
                let mut retries = self.retry_rooms.lock().unwrap_or_else(|e| e.into_inner());
                drained.append(&mut *retries);
            }
            if drained.is_empty() {
                break;
            }
            let failed_mutex = Mutex::new(Vec::<(usize, RoomCleanupHandle)>::new());
            std::thread::scope(|s| {
                for (slot, handle) in drained {
                    let failed_ref = &failed_mutex;
                    s.spawn(move || {
                        let rid = handle.room_id();
                        match handle.delete_if_waiting() {
                            Ok(DeleteRoomOutcome::Deleted) => {
                                println!(
                                    "[RetaimAI] [slot{slot}] {reason}; deleted idle room #{rid}."
                                );
                            }
                            Ok(DeleteRoomOutcome::NotFound) => {
                                println!(
                                    "[RetaimAI] [slot{slot}] {reason}; room #{rid} already closed."
                                );
                            }
                            Ok(DeleteRoomOutcome::NotWaiting) => {
                                println!(
                                    "[RetaimAI] [slot{slot}] {reason}; room #{rid} already playing; letting match finish."
                                );
                            }
                            Err(e) => {
                                println!(
                                    "[RetaimAI] [slot{slot}] {reason}; failed to delete room #{rid}: {e}"
                                );
                                failed_ref
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .push((slot, handle));
                            }
                        }
                    });
                }
            });
            let mut failed = failed_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
            if !failed.is_empty() {
                let mut retries = self.retry_rooms.lock().unwrap_or_else(|e| e.into_inner());
                retries.append(&mut failed);
                drop(retries);
                if pass + 1 < max_passes {
                    std::thread::sleep(Duration::from_secs(1));
                }
            } else {
                break;
            }
        }
        let _ = std::io::stdout().flush();
    }

    fn remove_and_delete_room_by_id(&self, slot: usize, room_id: i64, reason: &str) {
        let stale = self
            .active_rooms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&room_id);
        if let Some(entry) = stale {
            let rid = entry.handle.room_id();
            if let Err(e) = entry.handle.delete_if_waiting() {
                println!("[RetaimAI] [slot{slot}] {reason}; failed to delete room #{rid}: {e}");
                self.retry_rooms
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((slot, entry.handle));
            }
        }
    }
}

fn jitter_ms(slot: usize, attempt: u32) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let mut x = nanos ^ ((slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (attempt as u64);
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x % (BACKOFF_JITTER_MS + 1)
}

fn wait_for_server(
    server_url: &str,
    shared: &SharedState,
    slot_stop: &AtomicBool,
    logger: &SlotLogger,
) -> bool {
    while !shared.is_stopping() && !slot_stop.load(Ordering::SeqCst) {
        match ServerBotClient::probe_server(server_url) {
            Ok(()) => return true,
            Err(e) => {
                if shared.is_stopping() || slot_stop.load(Ordering::SeqCst) {
                    return false;
                }
                logger.log(&format!(
                    "Server unreachable ({e}); retrying in {SERVER_RETRY_SECS}s (zero GPU churn)..."
                ));
                if !shared
                    .sleep_slot_interruptible(slot_stop, Duration::from_secs(SERVER_RETRY_SECS))
                {
                    return false;
                }
            }
        }
    }
    false
}

fn ensure_seed_deck(cfg: &KothConfig, slot: usize, slot_deck_path: &Path) -> Result<(), String> {
    if slot_deck_path.exists() {
        return Ok(());
    }
    let Some(ref code) = cfg.deck_code else {
        return Err(format!(
            "missing {} and no --deck-code provided to seed slot {slot}",
            slot_deck_path.display()
        ));
    };
    let (chars, cards) = decode_share_code(&REGISTRY_V2, code)
        .map_err(|e| format!("invalid seed --deck-code `{code}` for slot {slot}: {e}"))?;
    verify_deck_parts(&REGISTRY_V2, &chars, &cards)
        .map_err(|e| format!("illegal seed --deck-code `{code}` for slot {slot}: {e}"))?;
    let seed = SlotDeckConfig {
        share_code: code.clone(),
        label: Some(
            cfg.deck_label
                .clone()
                .unwrap_or_else(|| "种子卡组".to_string()),
        ),
        win_streak: 0,
        deck_source: "seed".to_string(),
        deck_age_matches: 0,
        parent_room_id: None,
        source_room: None,
        source_opp: None,
        updated_at: Some(iso_timestamp_now()),
    };
    write_slot_deck_atomic(slot_deck_path, &seed)
}

/// Validate a loaded slot deck with `verify_deck_parts`, repairing invalid decks fail-safe from
/// `--forge-decks` or the fallback seed `--deck-code`, and optionally refreshing stale
/// `deck_source == "forge"` entries (under `forge_dedup.lock`) only when `win_streak == 0` or
/// `refresh_stale_forge` is explicitly opted in.
#[allow(clippy::too_many_arguments)]
fn maybe_refresh_or_repair_slot_deck(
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

#[allow(clippy::too_many_arguments)]
fn run_slot_loop(
    slot: usize,
    cfg: &KothConfig,
    model: &ImmutableModel,
    shared: &Arc<SharedState>,
    client: &InferenceClient,
    slot_stop: &Arc<AtomicBool>,
    in_match: &Arc<AtomicBool>,
    is_blind_flag: &Arc<AtomicBool>,
    win_streak_flag: &Arc<AtomicU32>,
    panic_room_id: &Arc<Mutex<Option<i64>>>,
    names_map: &HashMap<String, String>,
    share_id_map: Option<&HashMap<u32, u16>>,
    logger: &SlotLogger,
) {
    let matches_dir = cfg.runs_dir.join("matches");
    let slot_deck_path = cfg.runs_dir.join(format!("slot{slot}_deck.json"));
    let stolen_path = cfg.runs_dir.join("stolen_decks.jsonl");
    let my_pid = std::process::id();
    let explicit_hide_slot = cfg.hide_deck_slots.contains(&slot);
    let mut last_streak = 0u32;

    let search_cfg = (cfg.search_sims > 0).then_some(BeliefSearchConfig {
        num_worlds: cfg.search_worlds,
        sims_per_world: cfg.search_sims,
        max_considered_actions: cfg.search_max_actions,
        use_opp_oracle_leaf: cfg.opp_oracle_leaf,
        ood_tail_threshold: cfg.ood_tail_threshold,
        root_min_keep: cfg.root_min_keep,
        opp_burst_tilt: cfg.opp_burst_tilt,
        opp_tech_floor: cfg.opp_tech_floor,
        adaptive_budget: cfg.adaptive_budget,
        belief_hand_order: cfg.belief_hand_order,
        weight_opp_templates: cfg.weight_opp_templates,
        meucci_ep: cfg.meucci_ep,
        rpo_mcts: cfg.rpo_mcts,
        dro_beta: cfg.dro_beta,
        mg_round_cutoff: cfg.mg_round_cutoff,
        na_st_mpc_rho: cfg.na_st_mpc_rho,
        quantal_eps_pool: cfg.quantal_eps_pool,
        mps_prior_weight: cfg.mps_prior_weight,
        mps_prior_path: cfg.mps_prior_path.clone(),
        public_obs_merge: cfg.public_obs_merge,
        stratified_roll_crn: cfg.stratified_roll_crn,
        use_sym_oracle_leaf: cfg.use_sym_oracle_leaf,
        ..BeliefSearchConfig::default()
    });

    if let Err(e) = ensure_seed_deck(cfg, slot, &slot_deck_path) {
        logger.log(&format!("FATAL: {e}"));
        return;
    }

    let mut no_room_backoff_attempts = 0u32;
    let mut match_no = 0usize;

    while !shared.is_stopping() && !slot_stop.load(Ordering::SeqCst) && client.is_alive() {
        if !wait_for_server(&cfg.server_url, shared, slot_stop, logger) {
            break;
        }
        if !client.is_alive() {
            logger.log("FATAL: inference worker died; shutting down KOTH and reclaiming rooms.");
            shared.trigger_shutdown();
            shared.reclaim_stopped_idle_rooms("Fatal GPU worker exit");
            break;
        }
        let deck_cfg = match read_slot_deck(&slot_deck_path) {
            Ok(d) => d,
            Err(e) => {
                logger.log(&format!(
                    "Failed to read {}: {e}; retrying in 15s...",
                    slot_deck_path.display()
                ));
                if !shared.sleep_slot_interruptible(slot_stop, Duration::from_secs(15)) {
                    break;
                }
                continue;
            }
        };
        let (deck_cfg, chars, cards, deck_note) = match maybe_refresh_or_repair_slot_deck(
            &cfg.runs_dir,
            &cfg.slots,
            slot,
            &slot_deck_path,
            deck_cfg,
            cfg.forge_decks.as_deref(),
            cfg.deck_code.as_deref(),
            cfg.deck_label.as_deref(),
            cfg.refresh_stale_forge,
            names_map,
            &shared.forge_lock,
        ) {
            Ok(res) => res,
            Err(e) => {
                logger.log(&format!("{e}; retrying in 15s..."));
                if !shared.sleep_slot_interruptible(slot_stop, Duration::from_secs(15)) {
                    break;
                }
                continue;
            }
        };
        if let Some(msg) = deck_note {
            logger.log(&msg);
        }
        let deck_payload = DeckPayload {
            characters: chars.to_vec(),
            cards: cards.to_vec(),
        };

        let raw_label = deck_cfg.label.as_deref().unwrap_or("通用");
        let base_label = raw_label.strip_prefix("克隆:").unwrap_or(raw_label);
        let streak = deck_cfg.win_streak;
        last_streak = streak;
        win_streak_flag.store(streak, Ordering::SeqCst);
        let qualifies_streak =
            cfg.streak_blind_threshold > 0 && streak >= cfg.streak_blind_threshold;
        let (is_blind_box, blind_active) = claim_or_release_blind_box_with_pid(
            &cfg.runs_dir,
            slot,
            my_pid,
            unix_now_ms(),
            !cfg.reveal_deck,
            explicit_hide_slot,
            qualifies_streak,
            cfg.max_blind_box_rooms,
        );
        is_blind_flag.store(is_blind_box, Ordering::SeqCst);
        let effective_reveal = !is_blind_box;
        let effective_keep_forfeit = cfg.keep_forfeit || is_blind_box || qualifies_streak;
        let is_forge_deck = deck_cfg.deck_source == "forge";
        let room_name = format_room_title_for_slot(
            slot,
            &chars,
            base_label,
            streak,
            &model.tag,
            effective_reveal,
            is_forge_deck,
            names_map,
        );
        let blind_cap = if cfg.max_blind_box_rooms == 0 {
            "inf".to_string()
        } else {
            cfg.max_blind_box_rooms.to_string()
        };
        logger.log(&format!(
            "Opening room: {room_name} (ckpt={}, arch={}, label={base_label}, streak={streak}, reveal_deck={effective_reveal}, blind_box={is_blind_box}, blind_active={blind_active}/{blind_cap}, keep_forfeit={effective_keep_forfeit}, deck={})",
            model.ckpt_name, model.arch, deck_cfg.share_code
        ));

        match_no += 1;
        let slot_active_room = Arc::clone(shared);
        let room_cfg = LiveRoomConfig {
            server_url: &cfg.server_url,
            room_id: None,
            name: &room_name,
            deck: &deck_payload,
            search_cfg: search_cfg.clone(),
            checkpoint: Some(&model.ckpt_path),
            checkpoint_arch: Some(&model.arch),
            checkpoint_update: model.upd_num,
            deck_source: Some(deck_cfg.deck_source.as_str()),
            tag: Some(model.tag.as_str()),
            is_private: false,
            log_dir: Some(&matches_dir),
            match_no,
            log_prefix: Some(&format!("[slot{slot}]")),
        };

        if shared.is_stopping() || slot_stop.load(Ordering::SeqCst) || !client.is_alive() {
            break;
        }
        let session_started = Instant::now();
        let created_rid_cell = std::cell::Cell::new(None::<i64>);
        let outcome = run_live_room_once(
            client,
            &room_cfg,
            in_match,
            slot_stop,
            |handle, rid| {
                created_rid_cell.set(Some(rid));
                *panic_room_id.lock().unwrap_or_else(|e| e.into_inner()) = Some(rid);
                let entry = ActiveRoomEntry {
                    slot,
                    handle,
                    in_match: Arc::clone(in_match),
                    slot_stop: Arc::clone(slot_stop),
                };
                slot_active_room
                    .active_rooms
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(rid, entry);
                if !slot_active_room.is_stopping() && !slot_stop.load(Ordering::SeqCst) {
                    logger.log(&format!("Live room active: #{rid} ({room_name})"));
                }
            },
            || {
                if let Some(rid) = created_rid_cell.get() {
                    slot_active_room
                        .active_rooms
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&rid);
                }
                *panic_room_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
            },
        );
        // Ghost-room guard: if `delete_if_waiting()` failed transiently and skipped `on_room_done`,
        // move the orphaned handle into `retry_rooms` so the reconciler retries unconditionally.
        if let Some(rid) = created_rid_cell.get() {
            let orphan = slot_active_room
                .active_rooms
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&rid);
            if let Some(entry) = orphan {
                slot_active_room
                    .retry_rooms
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((entry.slot, entry.handle));
            }
            *panic_room_id.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        let session_duration = session_started.elapsed();

        let mut extracted_ok = false;
        if let Some(ref gamelog_json) = outcome.game_log_json
            && let Some(room_id) = outcome.room_id
        {
            let outcome_hint = match outcome.outcome {
                crate::MatchOutcome::Win => Some("WIN"),
                crate::MatchOutcome::Loss => Some("LOSS"),
                crate::MatchOutcome::Draw => Some("DRAW"),
                crate::MatchOutcome::Unknown => None,
            };
            let hints = ExtractHints {
                my_who: outcome.my_who,
                outcome: outcome_hint,
                final_round: outcome.final_round.map(|r| r as i64),
                rpc_count: Some(outcome.rpc_count),
                opp_alive_chars: outcome.opp_alive_chars,
                bot_prefix: Some(room_name.as_str()),
                share_id_map,
                names_map: Some(names_map),
            };
            match extract_opponent_deck_from_gamelog_json(gamelog_json, &hints) {
                Ok(extracted) => {
                    extracted_ok = true;
                    let now_iso = iso_timestamp_now();
                    let tr = decide_koth_transition(
                        &deck_cfg,
                        base_label,
                        &extracted,
                        room_id,
                        effective_keep_forfeit,
                        &now_iso,
                    );
                    let mut persist_ok = true;
                    let mut forge_sub: Option<ForgeSubOutcome> = None;
                    if let Some(next_cfg) = tr.persist {
                        let res = if tr.swapped {
                            persist_swap_with_forge_dedup(
                                &cfg.runs_dir,
                                &cfg.slots,
                                slot,
                                &slot_deck_path,
                                Some(canonical_trio(&chars)),
                                next_cfg,
                                room_id,
                                cfg.forge_decks.as_deref(),
                                cfg.max_dup_trios,
                                true,
                                names_map,
                                &shared.forge_lock,
                            )
                        } else {
                            write_slot_deck_atomic(&slot_deck_path, &next_cfg).map(|()| {
                                ForgeSubOutcome {
                                    persisted: next_cfg,
                                    substituted: false,
                                    dup_count: 0,
                                    picked_name: None,
                                    pool_warning: None,
                                }
                            })
                        };
                        match res {
                            Ok(out) => {
                                if let Some(ref w) = out.pool_warning {
                                    logger.log(&format!("Forge dedup warning: {w}"));
                                }
                                forge_sub = Some(out);
                            }
                            Err(e) => {
                                persist_ok = false;
                                logger.log(&format!(
                                    "Failed to persist {}: {e}",
                                    slot_deck_path.display()
                                ));
                            }
                        }
                    }
                    let forge_substituted = forge_sub.as_ref().is_some_and(|s| s.substituted);
                    let effective_next_label = forge_sub
                        .as_ref()
                        .and_then(|s| s.persisted.label.as_deref())
                        .unwrap_or(base_label);
                    let effective_next_code = forge_sub
                        .as_ref()
                        .map(|s| s.persisted.share_code.as_str())
                        .unwrap_or(deck_cfg.share_code.as_str());
                    let recorded_swapped = tr.swapped && persist_ok;
                    let game_log_name = outcome
                        .game_log_path
                        .as_deref()
                        .and_then(Path::file_name)
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let decision_source = if deck_cfg.deck_source.is_empty() {
                        "seed"
                    } else {
                        deck_cfg.deck_source.as_str()
                    };
                    let recorded_streak = if persist_ok {
                        tr.resulting_streak
                    } else {
                        streak
                    };
                    last_streak = recorded_streak;
                    win_streak_flag.store(recorded_streak, Ordering::SeqCst);
                    if should_release_blind_box_after_match(
                        cfg.reveal_deck,
                        explicit_hide_slot,
                        cfg.streak_blind_threshold,
                        recorded_streak,
                    ) {
                        release_blind_box_with_pid(
                            &cfg.runs_dir,
                            slot,
                            my_pid,
                            unix_now_ms(),
                            !cfg.reveal_deck,
                            explicit_hide_slot,
                            false,
                        );
                        is_blind_flag.store(false, Ordering::SeqCst);
                    }
                    let rec = json!({
                        "ts": now_iso,
                        "slot": slot,
                        "room_id": room_id,
                        "parent_room_id": deck_cfg.parent_room_id,
                        "deck_source": decision_source,
                        "deck_age_matches": deck_cfg.deck_age_matches,
                        "opp_name": extracted.opp_name,
                        "label": extracted.label,
                        "characters": extracted.characters,
                        "share_code": extracted.share_code,
                        "checkpoint": model.ckpt_name,
                        "arch": model.arch,
                        "tag": model.tag,
                        "checkpoint_upd": model.upd_num,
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
                        "win_streak": recorded_streak,
                    });
                    if let Err(e) =
                        append_stolen_jsonl_locked(&stolen_path, &shared.stolen_lock, &rec)
                    {
                        logger.log(&e);
                    }
                    if forge_substituted && let Some(ref sub) = forge_sub {
                        logger.log(&format!(
                            "Duplicate trio ({}) already on {} other slot(s) (limit={}) -> substituted AI-forged deck {} ({}, pool_entry={})",
                            extracted.label,
                            sub.dup_count,
                            cfg.max_dup_trios,
                            effective_next_label,
                            effective_next_code,
                            sub.picked_name.as_deref().unwrap_or("forge")
                        ));
                    }
                    if tr.swapped && !persist_ok {
                        logger.log(&format!(
                            "Swap NOT persisted for room #{room_id} ({} -> {}); recorded swapped=false.",
                            base_label, extracted.label
                        ));
                    } else {
                        match tr.decision {
                            KothDecision::KeepForfeit => logger.log(&format!(
                                "Instant forfeit (R{}, rpc={}, opp={}c/{}hp) from {} -> keep_forfeit, keeping {base_label} (streak={})",
                                extracted.final_round,
                                extracted.rpc_count,
                                extracted.opp_alive_count,
                                extracted.opp_total_hp,
                                extracted.opp_name,
                                tr.resulting_streak
                            )),
                            KothDecision::SwapForfeit => logger.log(&format!(
                                "Instant forfeit (R{}, rpc={}, opp={}c/{}hp) from {} -> swap_forfeit, swapped to {} ({})",
                                extracted.final_round,
                                extracted.rpc_count,
                                extracted.opp_alive_count,
                                extracted.opp_total_hp,
                                extracted.opp_name,
                                effective_next_label,
                                effective_next_code
                            )),
                            KothDecision::KeepWin => logger.log(&format!(
                                "Defended title (WIN R{}, rpc={}, streak={}) vs {} ({}) -> keeping {base_label}",
                                extracted.final_round,
                                extracted.rpc_count,
                                tr.resulting_streak,
                                extracted.opp_name,
                                extracted.label
                            )),
                            KothDecision::SwapLoss => logger.log(&format!(
                                "Dethroned ({} R{}, rpc={}) by {} -> swapped to {} ({})",
                                extracted.outcome,
                                extracted.final_round,
                                extracted.rpc_count,
                                extracted.opp_name,
                                effective_next_label,
                                effective_next_code
                            )),
                            KothDecision::KeepUnknown => logger.log(&format!(
                                "Unknown outcome (R{}, rpc={}) vs {} -> keeping {base_label}",
                                extracted.final_round, extracted.rpc_count, extracted.opp_name
                            )),
                        }
                    }
                }
                Err(e) => {
                    logger.log(&format!(
                        "Deck extraction skipped/failed for room #{room_id}: {e}"
                    ));
                }
            }
        } else if let Some(room_id) = outcome.room_id
            && outcome.was_in_match
        {
            logger.log(&format!(
                "fetch_game_log skipped/unavailable for room #{room_id} (outcome={}, exit_ok={}, err={:?})",
                outcome.outcome, outcome.exit_ok, outcome.error
            ));
        } else if !outcome.was_in_match
            && !outcome.exit_ok
            && !slot_stop.load(Ordering::SeqCst)
            && (!is_not_found_404(outcome.error.as_deref())
                || session_duration < Duration::from_secs(HEALTHY_SESSION_SECS))
        {
            logger.log(&format!(
                "Pre-match SSE disconnect (room={:?}, dur={:.1}s, err={:?})",
                outcome.room_id,
                session_duration.as_secs_f64(),
                outcome.error
            ));
        }

        if shared.is_stopping() || slot_stop.load(Ordering::SeqCst) || !client.is_alive() {
            break;
        }

        let rapid_pre_match_err = is_rapid_pre_match_error(
            outcome.was_in_match,
            outcome.exit_ok,
            session_duration,
            outcome.error.as_deref(),
        );
        let healthy = outcome.room_id.is_some()
            && (extracted_ok
                || (!outcome.saw_conflict_409
                    && outcome.exit_ok
                    && session_duration >= Duration::from_secs(HEALTHY_SESSION_SECS)));
        let had_room_failure = outcome.room_id.is_none()
            || (outcome.saw_conflict_409 && !extracted_ok && !outcome.exit_ok)
            || rapid_pre_match_err;

        if healthy {
            no_room_backoff_attempts = 0;
            let delay = if outcome.exit_ok {
                Duration::from_millis(1500)
            } else {
                Duration::from_secs(3)
            };
            if !shared.sleep_slot_interruptible(slot_stop, delay) {
                break;
            }
        } else if had_room_failure {
            let exp = no_room_backoff_attempts.min(2);
            let base_ms = (BACKOFF_BASE_MS * (1u64 << exp)).min(BACKOFF_MAX_MS);
            let delay_ms = base_ms + jitter_ms(slot, no_room_backoff_attempts);
            no_room_backoff_attempts = no_room_backoff_attempts.saturating_add(1);
            let reason = if outcome.saw_conflict_409 {
                "409 Conflict"
            } else {
                outcome.error.as_deref().unwrap_or("no room created")
            };
            logger.log(&format!(
                "Backing off {:.1}s ({reason}, attempt={no_room_backoff_attempts})",
                delay_ms as f64 / 1000.0
            ));
            if !shared.sleep_slot_interruptible(slot_stop, Duration::from_millis(delay_ms)) {
                break;
            }
        } else {
            let delay = if outcome.exit_ok {
                Duration::from_millis(1500)
            } else {
                Duration::from_secs(3)
            };
            if !shared.sleep_slot_interruptible(slot_stop, delay) {
                break;
            }
        }
    }
    let preserve_for_handover = explicit_hide_slot
        || !cfg.reveal_deck
        || (cfg.streak_blind_threshold > 0 && last_streak >= cfg.streak_blind_threshold);
    release_blind_box_with_pid(
        &cfg.runs_dir,
        slot,
        my_pid,
        unix_now_ms(),
        !cfg.reveal_deck,
        explicit_hide_slot,
        preserve_for_handover,
    );
}

fn append_stolen_jsonl_locked(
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

struct ManagedSlot {
    stop: Arc<AtomicBool>,
    in_match: Arc<AtomicBool>,
    is_blind: Arc<AtomicBool>,
    win_streak: Arc<AtomicU32>,
    exited: Arc<AtomicBool>,
    started_at: Instant,
    handle: thread::JoinHandle<()>,
}

fn is_not_found_404(err: Option<&str>) -> bool {
    err.is_some_and(|e| {
        let lower = e.to_ascii_lowercase();
        lower.contains("404") || lower.contains("not found")
    })
}

fn is_rapid_pre_match_error(
    was_in_match: bool,
    exit_ok: bool,
    session_duration: Duration,
    err: Option<&str>,
) -> bool {
    !was_in_match
        && !exit_ok
        && session_duration < Duration::from_secs(HEALTHY_SESSION_SECS)
        && !is_not_found_404(err)
}

/// Entry point for `retaim-ai koth [OPTIONS]`.
pub fn run_koth_server(args: &[String]) {
    let cfg = match parse_koth_args(args) {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            eprintln!("[RetaimAI koth] {e}");
            print_usage();
            std::process::exit(1);
        }
    };
    if let Some(ref p) = cfg.mps_prior_path {
        if let Err(e) = retaim_search::mps_prior::validate_mps_prior_path(p) {
            eprintln!("[RetaimAI koth] {e}");
            std::process::exit(1);
        }
    } else if cfg.mps_prior_weight > 0.0
        && let Err(e) = retaim_search::mps_prior::validate_default_mps_prior()
    {
        eprintln!("[RetaimAI koth] {e}");
        std::process::exit(1);
    }

    let matches_dir = cfg.runs_dir.join("matches");
    if let Err(e) = fs::create_dir_all(&matches_dir) {
        eprintln!(
            "[RetaimAI koth] failed to create {}: {e}",
            matches_dir.display()
        );
        std::process::exit(1);
    }

    let upd_path = cfg.runs_dir.join("current_deployed_upd.txt");
    let initial_model = match resolve_checkpoint_and_tag(&cfg, &upd_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[RetaimAI koth] {e}");
            std::process::exit(1);
        }
    };
    let preset_cfg = match cfg.preset.as_deref() {
        Some(p) => PresetConfig::from_preset(p),
        None => PresetConfig::default(),
    };
    let init_arch = match resolve_arch_for_checkpoint(&initial_model.ckpt_path, &preset_cfg) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[RetaimAI koth] {e}");
            std::process::exit(1);
        }
    };

    let names_path = cfg
        .names_json
        .clone()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CHS_NAMES_REL));
    let names_map = Arc::new(load_names_map(&names_path));

    let share_id_map: Option<Arc<HashMap<u32, u16>>> = if let Some(ref p) = cfg.share_id_json {
        match load_share_id_map(p) {
            Ok(m) => Some(Arc::new(m)),
            Err(e) => {
                eprintln!("[RetaimAI koth] {e}");
                std::process::exit(1);
            }
        }
    } else {
        let default_p = Path::new(DEFAULT_SHARE_ID_REL);
        default_p
            .exists()
            .then(|| load_share_id_map(default_p).ok().map(Arc::new))
            .flatten()
    };

    let _pid_guard = match PidLockGuard::acquire(&cfg.runs_dir) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[RetaimAI koth] {e}");
            std::process::exit(1);
        }
    };

    let shared = Arc::new(SharedState {
        shutdown: AtomicBool::new(false),
        shutdown_lock: Mutex::new(()),
        shutdown_cv: Condvar::new(),
        slot_stops: Mutex::new(HashMap::new()),
        active_rooms: Mutex::new(HashMap::new()),
        retry_rooms: Mutex::new(Vec::new()),
        reclaim_handle: Mutex::new(None),
        stolen_lock: Mutex::new(()),
        forge_lock: Mutex::new(()),
    });

    // Start the single-device inference server strictly inside its own worker thread.
    let init_ckpt = initial_model.ckpt_path.clone();
    let init_prec = cfg.precision.clone();
    let fatal_shared = Arc::clone(&shared);
    let on_fatal: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        fatal_shared.trigger_shutdown();
        fatal_shared.reclaim_stopped_idle_rooms("Fatal inference worker exit");
    });
    let (infer_server, infer_client) = if cfg.native_metal {
        if let Some(p) = init_prec.as_deref()
            && p != "f16"
        {
            eprintln!(
                "[RetaimAI koth] --native-metal only supports fp16 (`--precision f16`), got `{p}`"
            );
            std::process::exit(1);
        }
        println!(
            "[RetaimAI koth] Using native Apple Silicon Metal backend (zero Burn dispatch overhead, fast_leaf={}).",
            cfg.fast_leaf_ckpt.is_some()
        );
        match InferenceServer::spawn_native_metal_with_fast_leaf(
            init_ckpt,
            cfg.fast_leaf_ckpt.clone(),
            cfg.opp_oracle_leaf || cfg.use_sym_oracle_leaf,
            Some(on_fatal),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("[RetaimAI koth] failed to start native Metal inference server: {e}");
                std::process::exit(1);
            }
        }
    } else {
        let init_fast_leaf = cfg.fast_leaf_ckpt.clone();
        match InferenceServer::spawn_with_init_fast_leaf(
            cfg.opp_oracle_leaf || cfg.use_sym_oracle_leaf,
            Some(on_fatal),
            move || {
                let device = init_optimal_device();
                let net = try_load_checkpoint_on_device(
                    &init_ckpt,
                    init_arch.0,
                    init_arch.1,
                    init_arch.2,
                    init_arch.3,
                    init_prec.as_deref(),
                    &device,
                )?;
                let fast_net = if let Some(ref fl_path) = init_fast_leaf {
                    crate::checkpoint::assert_fast_leaf_ckpt_compatible(&init_ckpt, fl_path)?;
                    let meta =
                        crate::checkpoint::try_load_meta_net_cfg(fl_path)?.ok_or_else(|| {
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
            },
        ) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("[RetaimAI koth] failed to start inference server: {e}");
                std::process::exit(1);
            }
        }
    };

    let ckpt_name = Path::new(&initial_model.ckpt_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| initial_model.ckpt_path.clone());
    let model = Arc::new(ImmutableModel {
        ckpt_path: initial_model.ckpt_path,
        ckpt_name,
        tag: initial_model.tag,
        upd_num: initial_model.upd_num,
        arch: infer_client.model_arch().to_string(),
    });
    let default_cap = cfg
        .max_rooms
        .unwrap_or(cfg.slots.len())
        .min(cfg.slots.len());
    infer_client.set_active_rooms(default_cap.max(1));
    let compact_tag = compact_version_tag(&model.tag);
    let mut cap_keys: Vec<String> = Vec::with_capacity(3);
    if let Some(ref inst) = cfg.instance {
        cap_keys.push(inst.clone());
    }
    if !cap_keys.contains(&compact_tag) {
        cap_keys.push(compact_tag);
    }
    if !cap_keys.contains(&model.tag) {
        cap_keys.push(model.tag.clone());
    }
    let cap_key_refs: Vec<&str> = cap_keys.iter().map(String::as_str).collect();

    // Unified SIGINT/SIGTERM handler: atomically marks every slot stopping and deletes idle rooms
    // while allowing active matches to finish naturally.
    let sig_shared = Arc::clone(&shared);
    let _ = ctrlc::set_handler(move || {
        if sig_shared.trigger_shutdown() {
            std::process::exit(130);
        }
        let reclaim_shared = Arc::clone(&sig_shared);
        if let Ok(jh) = std::thread::Builder::new()
            .name("retaim-reclaim".to_string())
            .spawn(move || reclaim_shared.reclaim_stopped_idle_rooms("Shutdown signal received"))
        {
            *sig_shared
                .reclaim_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(jh);
        }
    });

    println!(
        "[RetaimAI koth] Immutable single-weight KOTH server started (pid={}, tag={}, arch={}, ckpt={}, slots={:?}, default_max_rooms={}, caps_file={:?}, reveal_deck={}, keep_forfeit={}, streak_blind_threshold={}, max_blind_box_rooms={})",
        std::process::id(),
        model.tag,
        model.arch,
        model.ckpt_name,
        cfg.slots,
        default_cap,
        cfg.caps_file,
        cfg.reveal_deck,
        cfg.keep_forfeit,
        cfg.streak_blind_threshold,
        cfg.max_blind_box_rooms
    );
    let _ = std::io::stdout().flush();

    let mut workers: HashMap<usize, ManagedSlot> = HashMap::new();
    let mut slot_cooldowns: HashMap<usize, Instant> = HashMap::new();
    let mut last_target = default_cap;
    let mut last_caps_err_at: Option<Instant> = None;
    let mut last_status_sig: Option<(usize, Vec<usize>)> = None;
    let mut logged_missing_deck: HashSet<usize> = HashSet::new();

    loop {
        if !infer_client.is_alive() {
            eprintln!(
                "[RetaimAI koth] FATAL: GPU inference worker died; shutting down and reclaiming idle rooms."
            );
            shared.trigger_shutdown();
            shared.reclaim_stopped_idle_rooms("Fatal GPU worker exit");
        }

        // 1. Reap exited slot workers first so their locks are free before re-evaluating capacity.
        let finished_slots: Vec<usize> = workers
            .iter()
            .filter(|(_, w)| w.exited.load(Ordering::SeqCst))
            .map(|(&s, _)| s)
            .collect();
        for slot in finished_slots {
            if let Some(w) = workers.remove(&slot) {
                let was_stopped = shared.is_stopping() || w.stop.load(Ordering::SeqCst);
                let lived = w.started_at.elapsed();
                shared.unregister_slot_stop(slot);
                let _ = w.handle.join();
                if !was_stopped && lived < Duration::from_secs(SLOT_FAST_EXIT_SECS) {
                    slot_cooldowns.insert(slot, Instant::now() + SLOT_CRASH_COOLDOWN);
                }
            }
        }

        // 2. Refresh desired room cap from opt-in --caps-file (fail-closed, keeps last_target).
        let target = if let Some(ref caps_path) = cfg.caps_file {
            match resolve_target_rooms_from_caps_file(caps_path, &cap_key_refs, default_cap) {
                Ok(cap) => {
                    let clamped = cap.min(cfg.slots.len());
                    if clamped != last_target {
                        println!(
                            "[{}] [reconcile] Target rooms updated: {} -> {} (keys={:?})",
                            iso_timestamp_now(),
                            last_target,
                            clamped,
                            cap_keys
                        );
                        let _ = std::io::stdout().flush();
                        infer_client.set_active_rooms(clamped.max(1));
                        last_target = clamped;
                    }
                    last_caps_err_at = None;
                    clamped
                }
                Err(e) => {
                    let should_log =
                        last_caps_err_at.is_none_or(|t| t.elapsed() >= CAPS_FAIL_LOG_COOLDOWN);
                    if should_log {
                        eprintln!(
                            "[{}] [reconcile] Caps file error ({e}); keeping target={last_target}",
                            iso_timestamp_now()
                        );
                        last_caps_err_at = Some(Instant::now());
                    }
                    last_target
                }
            }
        } else {
            default_cap
        };

        // 3. Periodically retry failed deletes and reclaim any idle rooms marked stopping.
        shared.reclaim_stopped_idle_rooms("Dynamic slot shrink / retry");

        // 4. Reconcile active slots when not globally shutting down.
        if !shared.is_stopping() && infer_client.is_alive() {
            let mut active_non_stopping = workers
                .values()
                .filter(|w| !w.stop.load(Ordering::SeqCst))
                .count();

            // If target grew back up, un-mark stopping in-match slots before claiming new locks.
            if active_non_stopping < target {
                let mut reclaimable_in_match: Vec<(usize, bool, u32)> = workers
                    .iter()
                    .filter(|(_, w)| {
                        w.stop.load(Ordering::SeqCst) && w.in_match.load(Ordering::SeqCst)
                    })
                    .map(|(&s, w)| {
                        (
                            s,
                            w.is_blind.load(Ordering::SeqCst),
                            w.win_streak.load(Ordering::SeqCst),
                        )
                    })
                    .collect();
                reclaimable_in_match.sort_by_key(|&(slot, is_blind, streak)| {
                    (Reverse(is_blind), Reverse(streak), slot)
                });
                for (slot, ..) in reclaimable_in_match {
                    if active_non_stopping >= target {
                        break;
                    }
                    if let Some(w) = workers.get(&slot) {
                        w.stop.store(false, Ordering::SeqCst);
                        active_non_stopping += 1;
                    }
                }
            }

            // Shrink: idle low-streak revealed rooms first, active high-streak blind-box bosses last.
            if active_non_stopping > target {
                let excess = active_non_stopping - target;
                let candidates: Vec<(usize, bool, bool, u32)> = workers
                    .iter()
                    .filter(|(_, w)| !w.stop.load(Ordering::SeqCst))
                    .map(|(&s, w)| {
                        (
                            s,
                            w.in_match.load(Ordering::SeqCst),
                            w.is_blind.load(Ordering::SeqCst),
                            w.win_streak.load(Ordering::SeqCst),
                        )
                    })
                    .collect();
                for slot in rank_slots_for_shrink(&candidates).into_iter().take(excess) {
                    if let Some(w) = workers.get(&slot) {
                        w.stop.store(true, Ordering::SeqCst);
                    }
                }
                shared.notify_reconciler();
                shared.reclaim_stopped_idle_rooms("Dynamic slot shrink");
            }

            // Expand / auto-fill vacant slots via non-blocking `try_lock`.
            if workers.len() < target {
                let now = Instant::now();
                for &slot in &cfg.slots {
                    if workers.len() >= target || shared.is_stopping() {
                        break;
                    }
                    if workers.contains_key(&slot) {
                        continue;
                    }
                    if slot_cooldowns.get(&slot).is_some_and(|&until| now < until) {
                        continue;
                    }
                    let slot_deck_path = cfg.runs_dir.join(format!("slot{slot}_deck.json"));
                    if !slot_deck_path.exists() && cfg.deck_code.is_none() {
                        if logged_missing_deck.insert(slot) {
                            eprintln!(
                                "[RetaimAI koth] skipping slot {slot}: missing {} and no --deck-code provided",
                                slot_deck_path.display()
                            );
                        }
                        continue;
                    }
                    let lock_guard = match try_acquire_slot_lock(&cfg.runs_dir, slot) {
                        Ok(Some(g)) => g,
                        Ok(None) => continue,
                        Err(e) => {
                            eprintln!("[RetaimAI koth] [slot{slot}] {e}");
                            slot_cooldowns.insert(slot, Instant::now() + SLOT_CRASH_COOLDOWN);
                            continue;
                        }
                    };
                    let slot_stop = Arc::new(AtomicBool::new(false));
                    let in_match = Arc::new(AtomicBool::new(false));
                    let is_blind = Arc::new(AtomicBool::new(false));
                    let win_streak = Arc::new(AtomicU32::new(0));
                    let exited = Arc::new(AtomicBool::new(false));
                    shared.register_slot_stop(slot, Arc::clone(&slot_stop));

                    let cfg_c = cfg.clone();
                    let model_c = Arc::clone(&model);
                    let shared_c = Arc::clone(&shared);
                    let client_c = infer_client.clone();
                    let stop_c = Arc::clone(&slot_stop);
                    let in_match_c = Arc::clone(&in_match);
                    let is_blind_c = Arc::clone(&is_blind);
                    let streak_c = Arc::clone(&win_streak);
                    let exited_c = Arc::clone(&exited);
                    let names_c = Arc::clone(&names_map);
                    let share_c = share_id_map.clone();
                    let log_path = cfg.runs_dir.join(format!("bot_room{slot}.log"));

                    let handle = thread::Builder::new()
                        .name(format!("koth-slot-{slot}"))
                        .spawn(move || {
                            // Hold `_slot_lock` strictly outside `SlotLogger` so logs flush before unlock.
                            let _slot_lock = lock_guard;
                            let logger = match SlotLogger::open(slot, &log_path) {
                                Ok(l) => l,
                                Err(e) => {
                                    eprintln!("[RetaimAI koth] [slot{slot}] {e}");
                                    exited_c.store(true, Ordering::SeqCst);
                                    shared_c.notify_reconciler();
                                    return;
                                }
                            };
                            logger.log(&format!(
                                "King-of-the-Hill room slot started (tag={}, arch={}, pid={}).",
                                model_c.tag,
                                model_c.arch,
                                std::process::id()
                            ));
                            let panic_room_id = Arc::new(Mutex::new(None::<i64>));
                            let res = catch_unwind(AssertUnwindSafe(|| {
                                run_slot_loop(
                                    slot,
                                    &cfg_c,
                                    &model_c,
                                    &shared_c,
                                    &client_c,
                                    &stop_c,
                                    &in_match_c,
                                    &is_blind_c,
                                    &streak_c,
                                    &panic_room_id,
                                    &names_c,
                                    share_c.as_deref(),
                                    &logger,
                                );
                            }));
                            if let Err(payload) = res {
                                let msg = payload
                                    .downcast_ref::<&str>()
                                    .copied()
                                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                                    .unwrap_or("unknown panic");
                                in_match_c.store(false, Ordering::SeqCst);
                                if let Some(rid) = *panic_room_id.lock().unwrap_or_else(|e| e.into_inner()) {
                                    shared_c.remove_and_delete_room_by_id(
                                        slot,
                                        rid,
                                        "Slot panic cleanup",
                                    );
                                }
                                release_blind_box_with_pid(
                                    &cfg_c.runs_dir,
                                    slot,
                                    std::process::id(),
                                    unix_now_ms(),
                                    !cfg_c.reveal_deck,
                                    cfg_c.hide_deck_slots.contains(&slot),
                                    false,
                                );
                                if !client_c.is_alive() {
                                    logger.log(&format!(
                                        "FATAL: GPU inference worker died ({msg}); shutting down KOTH."
                                    ));
                                    shared_c.trigger_shutdown();
                                    shared_c.reclaim_stopped_idle_rooms("Fatal GPU worker exit");
                                } else {
                                    logger.log(&format!(
                                        "Slot thread panicked ({msg}); releasing slot {slot} for reconciler."
                                    ));
                                }
                            } else {
                                logger.log("King-of-the-Hill room slot exited cleanly.");
                            }
                            drop(logger);
                            exited_c.store(true, Ordering::SeqCst);
                            shared_c.notify_reconciler();
                        })
                        .expect("failed to spawn KOTH slot thread");

                    workers.insert(
                        slot,
                        ManagedSlot {
                            stop: slot_stop,
                            in_match,
                            is_blind,
                            win_streak,
                            exited,
                            started_at: Instant::now(),
                            handle,
                        },
                    );
                }
            }
        }

        // 5. Update fleet visibility status file whenever target or held slots change.
        let mut held_slots: Vec<usize> = workers.keys().copied().collect();
        held_slots.sort_unstable();
        let sig = (target, held_slots.clone());
        if last_status_sig.as_ref() != Some(&sig) {
            write_pid_status_atomic(&cfg.runs_dir, &model, target, &held_slots);
            last_status_sig = Some(sig);
        }

        // 6. Clean exit on global shutdown OR dynamic shrink to 0 (unless --keep-alive-at-zero).
        if (shared.is_stopping() || (target == 0 && !cfg.keep_alive_at_zero)) && workers.is_empty()
        {
            break;
        }
        shared.wait_reconciler(RECONCILE_POLL_INTERVAL);
    }

    for (slot, w) in workers {
        shared.unregister_slot_stop(slot);
        let _ = w.handle.join();
    }
    if let Some(jh) = shared
        .reclaim_handle
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        let _ = jh.join();
    }
    shared.reclaim_stopped_idle_rooms("Final cleanup");
    infer_server.shutdown();
    if !infer_client.is_alive() {
        eprintln!("[RetaimAI koth] FATAL: inference worker died; exiting with status 1.");
        std::process::exit(1);
    }
    println!("[RetaimAI koth] All slots exited and inference server stopped cleanly.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use retaim_core::share_code::decode_raw_share_ids;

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
    fn room_title_truncation_and_short_deck_tag() {
        assert_eq!(short_deck_tag("菲林斯/法尔伽/哥伦比娅"), "灯法少");
        assert_eq!(short_deck_tag("单卡组长名字"), "单卡组");
        assert_eq!(compact_version_tag("v6-u2000"), "v6u2000");
        assert_eq!(compact_version_tag("v6u2000"), "v6u2000");
        assert_eq!(
            format_room_title(1, "刻晴/雷电将军/甘雨", 1, "v6-u2000", true),
            "#1🔥1刻雷甘v6u2000"
        );
        assert_eq!(
            format_room_title(1, "菲林斯/法尔伽/哥伦比娅", 3, "v5-u5725", true),
            "#1🔥3灯法少v5u5725"
        );
        assert_eq!(
            format_room_title(4, "菲林斯/法尔伽/哥伦比娅", 0, "v5-u5725", true),
            "#4灯法少v5u5725"
        );

        let long_tag = "v".to_string() + &"6".repeat(70);
        let truncated = format_room_title(8, "菲林斯/法尔伽/哥伦比娅", 12, &long_tag, true);
        assert_eq!(truncated.chars().count(), 60);

        let hidden = format_room_title(2, "菲林斯/法尔伽/哥伦比娅", 0, "v5-u5725", false);
        assert_eq!(hidden, "#2v5u5725");

        let hidden_streak = format_room_title(3, "菲林斯/法尔伽/哥伦比娅", 5, "v5-u5725", false);
        assert_eq!(hidden_streak, "#3🔥5v5u5725");

        // Blind-box boss at streak >= 6 hides deck characters while preserving slot number.
        let blind_boss = format_room_title(7, "莉奈娅/芙宁娜/叶洛亚", 6, "v7-final", false);
        assert_eq!(blind_boss, "#7🔥6v7final");
    }

    #[test]
    fn blind_box_policy_and_tag_resolution() {
        let eval_slot = |reveal_deck: bool,
                         hide_slots: &[usize],
                         threshold: u32,
                         keep_forfeit: bool,
                         slot: usize,
                         streak: u32| {
            let hide_set: HashSet<usize> = hide_slots.iter().copied().collect();
            let is_blind =
                !reveal_deck || hide_set.contains(&slot) || (threshold > 0 && streak >= threshold);
            (is_blind, !is_blind, keep_forfeit || is_blind)
        };
        // Normal revealed room at streak 5: still revealed, swap_forfeit allowed.
        assert_eq!(eval_slot(true, &[], 6, false, 7, 5), (false, true, false));
        // Streak 6 transitions into blind-box: hidden title + keep_forfeit protection.
        assert_eq!(eval_slot(true, &[], 6, false, 7, 6), (true, false, true));
        // Explicit --hide-deck-slots overrides streak < 6.
        assert_eq!(
            eval_slot(true, &[9, 10], 6, false, 9, 0),
            (true, false, true)
        );
        assert_eq!(
            eval_slot(true, &[9, 10], 6, false, 8, 0),
            (false, true, false)
        );
        // Threshold 0 disables automatic streak blind-box.
        assert_eq!(eval_slot(true, &[], 0, false, 7, 12), (false, true, false));

        // resolve_checkpoint_and_tag handles numeric vs non-numeric upd values.
        let tmp_dir = std::env::temp_dir().join(format!("retaim_koth_tag_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);
        let upd_path = tmp_dir.join("current_deployed_upd.txt");
        let args = vec![
            "--checkpoint-template".to_string(),
            "checkpoints/pt_bw_d384_l6_v7_{upd}.ema.safetensors".to_string(),
        ];
        let cfg = parse_koth_args(&args).unwrap().unwrap();
        assert_eq!(cfg.streak_blind_threshold, 6);
        assert_eq!(cfg.max_blind_box_rooms, 4);
        let custom_cap_args = vec!["--max-blind-box-rooms".to_string(), "2".to_string()];
        assert_eq!(
            parse_koth_args(&custom_cap_args)
                .unwrap()
                .unwrap()
                .max_blind_box_rooms,
            2
        );
        let unlimited_cap_args = vec!["--max-blind-box-rooms".to_string(), "0".to_string()];
        assert_eq!(
            parse_koth_args(&unlimited_cap_args)
                .unwrap()
                .unwrap()
                .max_blind_box_rooms,
            0
        );
        assert!(
            parse_koth_args(&["--max-blind-box-rooms".to_string(), "bad".to_string()]).is_err()
        );
        fs::write(&upd_path, "3750\n").unwrap();
        assert_eq!(
            resolve_checkpoint_and_tag(&cfg, &upd_path).unwrap().tag,
            "v6-u3750"
        );
        fs::write(&upd_path, "final\n").unwrap();
        assert_eq!(
            resolve_checkpoint_and_tag(&cfg, &upd_path).unwrap().tag,
            "v6-final"
        );
        fs::write(&upd_path, "u3750\n").unwrap();
        assert_eq!(
            resolve_checkpoint_and_tag(&cfg, &upd_path).unwrap().tag,
            "v6-u3750"
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn blind_box_cross_process_cap4_handover_ttl_and_dead_pid_pruning() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_blind_box_xproc_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let make_live = |pid: u32| {
            let p = dir.join(format!("koth_pid_{pid}.lock"));
            let f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(p)
                .unwrap();
            f.lock().unwrap();
            f
        };
        let pid_a = 900_001;
        let pid_b = 900_002;
        let lock_a = make_live(pid_a);
        let lock_b = make_live(pid_b);
        let t0 = 1_000_000u64;

        // First 4 qualifying slots claim seats across 2 simulated processes.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 1, pid_a, t0, false, false, true, 4),
            (true, 1)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_a, t0, false, false, true, 4),
            (true, 2)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 3, pid_b, t0, false, false, true, 4),
            (true, 3)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 4, pid_b, t0, false, false, true, 4),
            (true, 4)
        );
        // 5th qualifying slot is capped out.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 5, pid_b, t0, false, false, true, 4),
            (false, 4)
        );

        // Voluntary handover of slot 2 preserves its seat for 30s so slot 5 cannot steal it.
        release_blind_box_with_pid(&dir, 2, pid_a, t0 + 1_000, false, false, true);
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 5, pid_b, t0 + 2_000, false, false, true, 4),
            (false, 4)
        );
        // Incoming owner (pid_b) claims slot 2 seamlessly inside the 30s handover TTL.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_b, t0 + 5_000, false, false, true, 4),
            (true, 4)
        );
        // Exiting old PID (pid_a) MUST NOT evict or overwrite pid_b's active blind-box lease.
        release_blind_box_with_pid(&dir, 2, pid_a, t0 + 5_100, false, false, false);
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_a, t0 + 5_200, false, false, false, 4),
            (false, 4)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 5, pid_b, t0 + 5_300, false, false, true, 4),
            (false, 4),
            "slot 2 must remain leased by pid_b so slot 5 stays capped at 4"
        );

        // Handover reservation expires cleanly after TTL.
        release_blind_box_with_pid(&dir, 2, pid_b, t0 + 6_000, false, false, true);
        assert_eq!(
            claim_or_release_blind_box_with_pid(
                &dir,
                5,
                pid_b,
                t0 + 6_000 + BLIND_BOX_HANDOVER_TTL_MS,
                false,
                false,
                true,
                4
            ),
            (true, 4)
        );

        // Crash of pid_a prunes slot 1 immediately via kernel flock check on koth_pid_<pid>.lock.
        drop(lock_a);
        assert_eq!(
            claim_or_release_blind_box_with_pid(
                &dir,
                6,
                pid_b,
                t0 + 6_000 + BLIND_BOX_HANDOVER_TTL_MS + 100,
                false,
                false,
                true,
                4
            ),
            (true, 4)
        );

        drop(lock_b);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn caps_file_parsing_typo_safety_and_fail_closed() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_caps_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("koth_caps.json");

        assert!(resolve_target_rooms_from_caps_file(&path, &["v7u4500"], 10).is_err());
        fs::write(&path, r#"{"v7u4500": 5, "v7final": 0}"#).unwrap();
        assert_eq!(
            resolve_target_rooms_from_caps_file(&path, &["v7u4500"], 10).unwrap(),
            5
        );
        assert_eq!(
            resolve_target_rooms_from_caps_file(&path, &["v7final"], 10).unwrap(),
            0
        );
        // Omitted key keeps CLI default (typo-safe).
        assert_eq!(
            resolve_target_rooms_from_caps_file(&path, &["typo_key"], 7).unwrap(),
            7
        );
        // Non-integer value or malformed JSON fails closed.
        fs::write(&path, r#"{"v7u4500": -1}"#).unwrap();
        assert!(resolve_target_rooms_from_caps_file(&path, &["v7u4500"], 10).is_err());
        fs::write(&path, r#"{"v7u4500": "five"}"#).unwrap();
        assert!(resolve_target_rooms_from_caps_file(&path, &["v7u4500"], 10).is_err());
        fs::write(&path, r#"{broken"#).unwrap();
        assert!(resolve_target_rooms_from_caps_file(&path, &["v7u4500"], 10).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shrink_priority_ranks_idle_low_streak_revealed_before_active_bosses() {
        let cands = vec![
            (1, true, true, 9),   // active blind-box boss (keep last)
            (2, true, false, 1),  // active revealed
            (3, false, true, 7),  // idle blind-box boss
            (4, false, false, 2), // idle revealed streak=2
            (5, false, false, 0), // idle revealed streak=0 (evict #2)
            (8, false, false, 0), // idle revealed streak=0 higher slot (evict #1)
        ];
        assert_eq!(rank_slots_for_shrink(&cands), vec![8, 5, 4, 3, 2, 1]);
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

    fn test_shared_state() -> Arc<SharedState> {
        Arc::new(SharedState {
            shutdown: AtomicBool::new(false),
            shutdown_lock: Mutex::new(()),
            shutdown_cv: Condvar::new(),
            slot_stops: Mutex::new(HashMap::new()),
            active_rooms: Mutex::new(HashMap::new()),
            retry_rooms: Mutex::new(Vec::new()),
            reclaim_handle: Mutex::new(None),
            stolen_lock: Mutex::new(()),
            forge_lock: Mutex::new(()),
        })
    }

    #[test]
    fn slot_lock_rolling_handover_transfers_exclusively_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_koth_lock_handover_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let shared = test_shared_state();
        let guard_a = acquire_slot_lock_or_stop(&dir, 1, &shared, || true, None)
            .expect("lock a ok")
            .expect("lock a acquired");

        let acquired_b = Arc::new(AtomicBool::new(false));
        let acquired_b_tx = Arc::clone(&acquired_b);
        let dir_b = dir.clone();
        let shared_b = Arc::clone(&shared);
        let handle_b = thread::spawn(move || {
            let guard_b = acquire_slot_lock_or_stop(&dir_b, 1, &shared_b, || true, None)
                .expect("lock b ok")
                .expect("lock b acquired");
            acquired_b_tx.store(true, Ordering::SeqCst);
            drop(guard_b);
        });

        thread::sleep(Duration::from_millis(200));
        assert!(
            !acquired_b.load(Ordering::SeqCst),
            "slot lock must remain exclusive while owner holds it"
        );

        let drop_at = Instant::now();
        drop(guard_a);
        handle_b.join().expect("thread b join");
        assert!(acquired_b.load(Ordering::SeqCst));
        assert!(
            drop_at.elapsed() < Duration::from_secs(2),
            "rolling handover should acquire promptly after release"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slot_lock_wait_aborts_immediately_on_shutdown() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_koth_lock_shutdown_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let shared = test_shared_state();
        let _guard_a = acquire_slot_lock_or_stop(&dir, 2, &shared, || true, None)
            .expect("lock a ok")
            .expect("lock a acquired");

        let dir_b = dir.clone();
        let shared_b = Arc::clone(&shared);
        let handle_b = thread::spawn(move || {
            acquire_slot_lock_or_stop(&dir_b, 2, &shared_b, || true, None).expect("wait ok")
        });

        thread::sleep(Duration::from_millis(120));
        let stop_at = Instant::now();
        shared.trigger_shutdown();
        let res = handle_b.join().expect("thread b join");
        assert!(res.is_none(), "shutdown must abort slot lock wait cleanly");
        assert!(
            stop_at.elapsed() < Duration::from_secs(1),
            "shutdown wakeup must not wait full poll interval"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sleep_slot_interruptible_wakes_on_slot_stop_and_global_shutdown() {
        let shared = test_shared_state();
        let slot_stop = Arc::new(AtomicBool::new(false));
        shared.register_slot_stop(1, Arc::clone(&slot_stop));
        let shared_w = Arc::clone(&shared);
        let stop_w = Arc::clone(&slot_stop);
        let started = Instant::now();
        let waiter = thread::spawn(move || {
            shared_w.sleep_slot_interruptible(&stop_w, Duration::from_secs(10))
        });
        thread::sleep(Duration::from_millis(80));
        slot_stop.store(true, Ordering::SeqCst);
        shared.notify_reconciler();
        assert!(!waiter.join().unwrap());
        assert!(started.elapsed() < Duration::from_secs(1));

        // Global trigger_shutdown flips registered slot_stop and wakes sleeper immediately.
        let slot_stop2 = Arc::new(AtomicBool::new(false));
        shared.register_slot_stop(2, Arc::clone(&slot_stop2));
        let shared_w2 = Arc::clone(&shared);
        let stop_w2 = Arc::clone(&slot_stop2);
        let started2 = Instant::now();
        let waiter2 = thread::spawn(move || {
            shared_w2.sleep_slot_interruptible(&stop_w2, Duration::from_secs(10))
        });
        thread::sleep(Duration::from_millis(80));
        shared.trigger_shutdown();
        assert!(slot_stop2.load(Ordering::SeqCst));
        assert!(!waiter2.join().unwrap());
        assert!(started2.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn short_deck_tag_and_room_title_strip_corner_quotes() {
        let raw_label = "愚人众·霜/「女士」/雷电将军";
        assert_eq!(short_deck_tag(raw_label), "霜女雷");
        assert_eq!(short_deck_tag("「女士」"), "女");
        let title = format_room_title(4, raw_label, 0, "v6-u2000", true);
        assert_eq!(title, "#4霜女雷v6u2000");
        assert!(!title.contains('「') && !title.contains('」'));
        assert!(!title.contains(char::is_whitespace));
    }

    #[test]
    fn char_short_alias_covers_all_50_entries_and_disambiguates_black_serpent_knights() {
        let table: &[(u32, &str, &str)] = &[
            (1102, "迪奥娜", "猫"),
            (1107, "申鹤", "鹤"),
            (1204, "达达利亚", "公"),
            (1205, "珊瑚宫心海", "心"),
            (1210, "那维莱特", "龙"),
            (1217, "哥伦比娅", "少"),
            (1301, "迪卢克", "卢"),
            (1314, "阿蕾奇诺", "仆"),
            (1401, "菲谢尔", "皇"),
            (1402, "雷泽", "狼"),
            (1417, "伊涅芙", "机"),
            (1418, "菲林斯", "灯"),
            (1505, "枫原万叶", "万"),
            (1506, "流浪者", "散"),
            (1605, "荒泷一斗", "斗"),
            (1703, "纳西妲", "草"),
            (1706, "艾尔海森", "海"),
            (1707, "绮良良", "猫"),
            (1710, "艾梅莉埃", "调"),
            (1711, "菈乌玛", "鹿"),
            (2101, "愚人众·冰萤术士", "萤"),
            (2102, "「女士」", "女"),
            (2104, "愚人众·霜役人", "霜"),
            (2202, "愚人众·藏镜仕女", "镜"),
            (2203, "深渊使徒·激流", "水"),
            (2204, "吞星之鲸", "鲸"),
            (2207, "圣骸角鳄", "鳄"),
            (2208, "无相之水", "水"),
            (2301, "愚人众·火之债务处理人", "债"),
            (2302, "深渊咏者·渊火", "渊"),
            (2303, "镀金旅团·炽沙叙事人", "炽"),
            (2304, "铁甲熔火帝皇", "蟹"),
            (2305, "蚀灭的源焰之主", "火"),
            (2401, "无相之雷", "拳"),
            (2402, "雷音权现", "权"),
            (2403, "千年珍珠骏麟", "马"),
            (2404, "愚人众·雷萤术士", "萤"),
            (2405, "圣骸毒蝎", "蝎"),
            (2406, "深渊咏者·紫电", "雷"),
            (2501, "魔偶剑鬼", "剑"),
            (2502, "特瓦林", "特"),
            (2503, "圣骸飞蛇", "蛇"),
            (2504, "黑蛇骑士·斩风之剑", "斩"),
            (2602, "若陀龙王", "龙"),
            (2603, "黄金王兽", "狗"),
            (2604, "黑蛇骑士·摧岩之钺", "摧"),
            (2701, "翠翎恐蕈", "鸡"),
            (2703, "镀金旅团·叶轮舞者", "叶"),
            (2704, "贪食匿叶龙山王", "山"),
            (2705, "圣骸牙兽", "虎"),
            (1409, "丽莎", "莎"),
            (2103, "无相之冰", "冰"),
            (1105, "神里绫华", "绫"),
            (1206, "神里绫人", "绫"),
            (1712, "奈芙尔", "蛇"),
            (2201, "纯水精灵·洛蒂娅", "水"),
        ];
        assert_eq!(table.len(), 56);
        for &(id, name, expected) in table {
            assert_eq!(char_short_alias_by_id(id), Some(expected), "id={id}");
            assert_eq!(
                char_short_alias_by_name(name),
                Some(expected),
                "name={name}"
            );
        }
        let empty_names = HashMap::new();
        assert_eq!(
            format_room_title_for_chars(
                1,
                &[2504, 2604, 2301],
                "黑蛇骑士·/黑蛇骑士·/愚人众·火",
                0,
                "v6-u2000",
                true,
                &empty_names,
            ),
            "#1斩摧债v6u2000"
        );
        // Uniform 3 single-char titles (no team archetype overrides).
        assert_eq!(
            format_room_title_for_chars(
                2,
                &[1517, 1217, 1418],
                "法尔伽/哥伦比娅/菲林斯",
                3,
                "v6-u2000",
                true,
                &empty_names,
            ),
            "#2🔥3法少灯v6u2000"
        );
        assert_eq!(
            format_room_title_for_chars(
                3,
                &[1712, 1117, 1711],
                "奈芙尔/米卡/菈乌玛",
                0,
                "v6-u2000",
                true,
                &empty_names,
            ),
            "#3蛇米鹿v6u2000"
        );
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
    fn rapid_pre_match_error_excludes_normal_404_and_long_sessions() {
        assert!(is_not_found_404(Some(
            "HTTP status client error (404 Not Found)"
        )));
        assert!(is_not_found_404(Some("room not found")));
        assert!(!is_not_found_404(Some("502 Bad Gateway")));
        assert!(!is_not_found_404(None));

        // Rapid non-404 pre-match disconnect triggers backoff.
        assert!(is_rapid_pre_match_error(
            false,
            false,
            Duration::from_secs(5),
            Some("502 Bad Gateway")
        ));
        // Normal 5-min 404 expiry never triggers backoff.
        assert!(!is_rapid_pre_match_error(
            false,
            false,
            Duration::from_secs(304),
            Some("HTTP 404 Not Found")
        ));
        // Young 404 or long non-404 or clean exit never triggers backoff.
        assert!(!is_rapid_pre_match_error(
            false,
            false,
            Duration::from_secs(10),
            Some("404 Not Found")
        ));
        assert!(!is_rapid_pre_match_error(
            false,
            false,
            Duration::from_secs(120),
            Some("idle timeout")
        ));
        assert!(!is_rapid_pre_match_error(
            true,
            false,
            Duration::from_secs(5),
            Some("502 Bad Gateway")
        ));
    }

    #[test]
    fn koth_version_detection_and_streak_forfeit_protection() {
        assert!(is_compact_koth_bot_name("#1abc-v5u1"));
        assert!(is_compact_koth_bot_name("#2xyz-v8u4200"));
        assert!(is_compact_koth_bot_name("#3xyz-v9u100"));
        assert!(is_compact_koth_bot_name("#10xyz-v10final"));
        assert!(!is_compact_koth_bot_name("regular_player"));
        assert!(!is_compact_koth_bot_name("#1no-version"));

        assert_eq!(
            default_tag_prefix(Path::new(
                "checkpoints/pt_bw_d384_l6_v8_clean_u4200.ema.safetensors"
            )),
            "v8"
        );
        assert_eq!(
            default_tag_prefix(Path::new("checkpoints/pt_bw_d384_l6_v9-s1.ema.safetensors")),
            "v9"
        );
        assert_eq!(
            default_tag_prefix(Path::new("checkpoints/missing_generic.safetensors")),
            "v6"
        );

        // Decoupled invariant: streak >= threshold preserves keep_forfeit even when cap-4 blind-box is full.
        let keep_forfeit_fn = |cfg_keep: bool, is_blind: bool, qualifies_streak: bool| {
            cfg_keep || is_blind || qualifies_streak
        };
        assert!(keep_forfeit_fn(false, false, true));
        assert!(keep_forfeit_fn(false, true, false));
        assert!(!keep_forfeit_fn(false, false, false));

        // Permanent --hide-deck (`!reveal_deck`) or --hide-deck-slots must never vacate blind-box seat between matches.
        assert!(!should_release_blind_box_after_match(false, false, 6, 0));
        assert!(!should_release_blind_box_after_match(true, true, 6, 0));
        assert!(!should_release_blind_box_after_match(true, false, 6, 6));
        assert!(should_release_blind_box_after_match(true, false, 6, 5));
        assert!(should_release_blind_box_after_match(true, false, 0, 10));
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
    fn blind_box_stale_handover_lowered_cap_and_global_hide_isolation() {
        let dir = std::env::temp_dir().join(format!(
            "retaim_blind_box_quota_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let make_live = |pid: u32| {
            let p = dir.join(format!("koth_pid_{pid}.lock"));
            let f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(p)
                .unwrap();
            f.lock().unwrap();
            f
        };
        let pid_a = 910_001;
        let pid_b = 910_002;
        let lock_a = make_live(pid_a);
        let lock_b = make_live(pid_b);
        let t0 = 2_000_000u64;

        // global_hide must NOT insert into blind_box_seats.json on claim or release.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 1, pid_a, t0, true, false, false, 4),
            (true, 0)
        );
        release_blind_box_with_pid(&dir, 1, pid_a, t0 + 100, true, false, true);
        assert!(load_blind_seats(&dir).is_empty());

        // Never-opened explicit_hide_slot release must NOT insert a handover tombstone.
        release_blind_box_with_pid(&dir, 2, pid_a, t0 + 200, false, true, true);
        assert!(load_blind_seats(&dir).is_empty());

        // Active explicit_hide_slot still writes a handover tombstone on voluntary release.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_a, t0 + 300, false, true, false, 4),
            (true, 1)
        );
        release_blind_box_with_pid(&dir, 2, pid_a, t0 + 400, false, true, true);
        assert!(
            load_blind_seats(&dir)
                .get(&2)
                .is_some_and(|e| e.handover_until_ms.is_some())
        );

        // Another PID with !qualifies_streak cleans up a stale handover tombstone on slot 2.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_b, t0 + 500, false, false, false, 4),
            (false, 0)
        );
        assert!(!load_blind_seats(&dir).contains_key(&2));

        // Lowered cap (3 -> 2): excess slot drops cleanly on renewal while remaining 2 keep seats.
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 1, pid_a, t0 + 600, false, false, true, 3),
            (true, 1)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_a, t0 + 600, false, false, true, 3),
            (true, 2)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 3, pid_b, t0 + 600, false, false, true, 3),
            (true, 3)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 1, pid_a, t0 + 700, false, false, true, 2),
            (false, 2)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 2, pid_a, t0 + 700, false, false, true, 2),
            (true, 2)
        );
        assert_eq!(
            claim_or_release_blind_box_with_pid(&dir, 3, pid_b, t0 + 700, false, false, true, 2),
            (true, 2)
        );

        drop(lock_a);
        drop(lock_b);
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
}
